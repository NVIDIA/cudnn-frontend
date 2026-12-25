# Copyright 2026 Cursor Research
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Derived from Mixture-of-Kittens (https://github.com/cursor/mixture-of-kittens, commit 22fc95ae);
# ported to CuTe DSL and modified by NVIDIA.

"""The MXFP8 backward megakernel: dispatch, MLP, SwiGLU and combine backward in one persistent kernel.

The routed experts run on e4m3 operands with e8m0 scales; the shared expert runs either BF16 (legacy path) or
block-scaled MXFP8 (``SHARED_MXFP8 = True``, FC2 output ``d_x_shared`` remains BF16).  Two Gate / Up context
variants: ``E4M3_CONTEXT = True`` reads e4m3 tiles with scales (``gate_up_context="mxfp8"``); ``E4M3_CONTEXT = False``
reads BF16 (``gate_up_context="bf16"``).  In **both** contexts, both routed and shared SwiGLU backward run fused
inside the Down dgrad epilogues (``store_acc_dswiglu`` for MXFP8, ``_store_acc_shared_dswiglu`` for BF16 shared):
dH is never stored to HBM, there are no active CTA-local SwiGLU or ``REPLAY_SWIGLU`` tasks, and ``sync_before``
stays 0.

* The routed buffers are a ring of macrobatch / minibatch (mpm) minibatch slots: minibatch g uses slot g % mpm, and
  its pulls start once minibatch g - mpm has retired the slot -- its routed tasks (``routed_buffers_done[g - mpm]``)
  and the Wgrad of every segment overlapping it (``wgrad_read_consumed``) are done reading it -- so the next
  macrobatch's communication overlaps the previous one's Wgrad. The Down dgrad epilogue and Gate / Up dgrad of g
  wait for the pushes of g - mpm (``reverse_dispatch_done``) before overwriting router partials and dX rows.
* Communication CTAs run one dynamic task stream over every minibatch (``_backward_stream``, the forward stream's
  loop; order ``_backward_stream_task``): the reverse-combine of dY, for every replayed minibatch the replay
  dispatch of x, and the reverse-dispatch of dX.
* The first column block of each dY pull copies one router weight per ring row from the token owner.
  With the BF16 Gate / Up context it enters in the fused routed Down dgrad epilogue (``w * dH``, unscaled ``dH * h`` router partial, and
  ``w * Hidden`` transposed for Wgrad-down).  With the e4m3 context it enters in the reverse-combine of dY (each row
  scaled in place before quantization), and the fused Down dgrad epilogue uses ``inverse_router_weight`` for the
  router-weight partial while reusing forward's ``hidden_fp8_t`` on macrobatch 0 (and writing unscaled ``hidden_t``
  inline on replayed macrobatches, eliminating ``REPLAY_SWIGLU``).
* ``recompute_forward_context`` (a compile-time variant flag): macrobatch 0 is a replayed macrobatch as well -- its
  stream pulls x, its minibatches run REPLAY_GATE / REPLAY_UP, and the fused Down dgrad epilogue computes both
  ``d_gate``/``d_up`` and ``hidden_t`` from the replayed Gate/Up context. With ``recompute_shared_context``,
  shared Gate and Up run before shared Down dgrad, whose epilogue also rebuilds Hidden.
* Compute tasks run minibatch by minibatch (``_stream_spec``, decoded by ``_task_stream.stream_decode``): its replay, its routed backward, then the Wgrad
  of the expert x macrobatch segments whose last row it holds -- the decoder metadata of the BF16 backward's builder
  (``_persistent_bf16_bwd_metadata``, launched before the mega when there is more than one macrobatch), so there
  is no Wgrad task for an expert outside a macrobatch and a segment's Wgrad runs as soon as its rows are done (one
  macrobatch without replay: every expert one segment after the last minibatch, the dense order, with no metadata
  read at all; _task_stream.stream_reads_metadata). A routed Wgrad task's K range stops at its expert's last valid
  row (its valid token count), rounded up to the K tile, instead of the 256-padded range. The skipped tiles hold
  only dispatch-zeroed rows, so the two ranges give the same dW up to the sign of a zero (a -0 partial sum that the
  extra +0 tiles would turn into +0).
* An expert's routed dW tile is written by one Wgrad segment per macrobatch the expert has rows in: segment 0
  stores, segment k > 0 reduce-adds once the k earlier segments published on ``wgrad_segment_done`` (per tile, as
  the BF16 backward), so the sum keeps macrobatch order whatever order the tasks run in.

All sizes (tokens, hiddens, intermediate, experts, top-k, batch sizes, comm SMs) are runtime values; the
compile-time variant flags of the kernel class select code.

This module holds the device side -- task decode and geometry first, then the routed GEMMs, the SwiGLU
tasks and the communication prefix -- and the host half (``_launch``, the argument builder and the
compile entry).  A backward is up to three launches on the stream: the decoder-metadata builder (only with more
than one macrobatch), a one-warp prologue (``_write_tensormaps``) that copies the routed GEMMs' TMA descriptors into
the state's ``tensormaps`` buffer, and the mega, whose producer warps read them from global memory
(``ROUTED_TMA_POSITIONS``) instead of the kernel parameters; ``_zero_empty_routed_wgrads`` follows for the experts
without rows.

Named barriers (ids 0 and 3 are the CuTe pipelines' / cluster's): 1 the GEMM epilogue's 128 threads,
2 the TMEM allocator's 256 threads, 4 the D-store tail's 128 (``_persistent_mxfp8_fwd_gemm`` holds the
table).  The SwiGLU tasks and their quantization use block syncs only; the routed and shared SwiGLU backwards of the
BF16 context run inside the Down dgrad epilogues (``_mxfp8_bwd_swiglu.store_acc_dswiglu``,
``_mxfp8_bwd_base._store_acc_shared_dswiglu``) and use barrier 1 and warp syncs.
"""

import enum
import inspect
from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Float8E4M3FN, Float8E8M0FNU, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import LayoutEnum, TensorMapManager, TensorMapUpdateMode

from ._compat.pipeline import PipelineTmaUmma, PipelineUmmaAsync

from . import _comm_stream, _task_stream
from . import _mxfp8_bwd_swiglu as swiglu_bwd
from . import _mxfp8_gemm_base as gemm
from . import routed_descriptors as routed_descriptors_pkg
from . import _persistent_mxfp8_fwd_gemm as mxgemm
from ._bwd_device_helpers import (
    _ceil_div_i32,
    _counter_poll_gpu,
    _counter_wait_gpu,
    _fence_acquire_gpu,
    _peer_address,
    _store_peer_float,
    named_barrier_sync_unaligned,
)
from ._task_stream import swizzled_tile
from ._arch import COMPILE_OPTIONS
from ._host_common import peer_address_table, row_major_view
from ._task_claim_device import ClaimPipeline, claim_and_broadcast, claim_role, first_claiming_role, read_claim
from .task_stream_spec import Section, StreamSpec
from ._mxfp8_bwd_base import (
    AB_TMA_PRODUCER_WARP,
    BF16_IDLE_WARP,
    SCHEDULER_WARP,
    EPILOGUE_WARP_LAST,
    REPLAY_GATE,
    REPLAY_SHARED_GATE,
    REPLAY_SHARED_UP,
    REPLAY_UP,
    ROUTED_DOWN_DGRAD,
    ROUTED_GATE_UP_DGRAD,
    ROUTED_SWIGLU_BWD,
    ROUTED_WGRAD_DOWN,
    ROUTED_WGRAD_GATE,
    ROUTED_WGRAD_UP,
    SHARED_DOWN_DGRAD,
    SHARED_GATE_UP_DGRAD,
    SHARED_SWIGLU_BWD,
    SHARED_WGRAD_DOWN,
    SHARED_WGRAD_GATE,
    SHARED_WGRAD_UP,
    THREADS_PER_CTA,
    UMMA_PRODUCER_WARP,
    _Mxfp8BwdBase,
    _zero_empty_routed_wgrads,
)
from ._mxfp8_fwd_base import DYNAMIC_SHARED_MEMORY_BYTES
from ._mxfp8_quant import _load_shared_v4, _store_shared_v4_words, cvt_bf16x2
from ._persistent_bf16_bwd_mega import _epilog_gmem_copy_fn
from ._comm_stream import (
    STREAM_BUFFERS,
    STREAM_COLUMNS,
    STREAM_PULL,
    STREAM_PUSH,
    STREAM_ROWS,
    STREAM_WARP_BYTES,
    STREAM_WARPS,
    _divide_u32,
    _fence_proxy_async_global,
    _reciprocal_u32,
    _red_release_add_gpu,
)
from ._persistent_mxfp8_fwd_mega import _counter_arrive_release_gpu, _PersistentMxfp8FwdMega
from .persistent_bf16_fwd_contract import EXPERT_TABLE_CAP, MLP_TILE_ROWS, TaskDecode
from .persistent_bf16_fwd_contract import THREADS_PER_CTA as _FWD_THREADS_PER_CTA
from .persistent_mxfp8_bwd import ROUTED_TENSORMAPS, TENSORMAP_BYTES
from ._persistent_bf16_fwd_mega import (
    _routed_descriptors_or_placeholder,
    _routed_tables_or_placeholder,
    routed_weight_view,
)
from .persistent_mxfp8_fwd import dynamic_layout_tensor

# The kind the base module leaves free: replayed forward SwiGLU, quantizing
# Hidden into the e4m3 context Wgrad-down reads.
REPLAY_SWIGLU = 8
SF_PRODUCER_WARP = BF16_IDLE_WARP  # issues the routed GEMMs' scale loads
MLP_TILE_M = 256  # GEMM tile rows
# The routed GEMM tasks decode their expert with the shared expert cursors (_task_stream), whose row block is
# every megakernel's: the backward's row tile and CTA size must be the forward's.
assert MLP_TILE_M == MLP_TILE_ROWS
assert THREADS_PER_CTA == _FWD_THREADS_PER_CTA
MLP_TILE_N = 256  # GEMM tile columns
FP8_K_TILE = 128  # K tile of the e4m3 GEMMs
# Decoded-task records, as the BF16 backward's (_persistent_bf16_bwd_mega, TASK_INFO_*): each CTA's scheduler warp reads
# the claim response, decodes the task once (the decode cursor, the kind, the GEMM geometry), waits for a routed Wgrad's
# operands, and publishes the record through a two-stage shared-memory pipeline; the other seven warps read the record
# (one elected arrival each) and run the task.  After publishing task N the scheduler warp waits until every consumer has
# taken record N - 1 (the stage N + 1 reuses), then requests task N + 1 (claim depth 1, one query in flight): the
# AB / SF producers find task N + 1 decoded and its Wgrad operands ready while the epilogue still writes N - 1.
# Unlike the BF16 backward's scheduler warp, with the e4m3 context this one also runs the CTA-local tasks (the SwiGLU tasks:
# their bodies use all 256 threads and CTA barriers), so it loses its lead only around them.  ``sync_before``: a cluster
# task right after a CTA-local one, which every thread of the cluster first meets at a cluster barrier.  The BF16
# context has no CTA-local work (both SwiGLU backwards run in the Down dgrad epilogues, the REPLAY_SWIGLU tasks do
# nothing) and no such barrier.
TASK_INFO_STAGES = 2
TASK_INFO_FIELDS = (
    "active",
    "needs_drain",
    "kind",
    "macro",
    "generation",
    "local",
    "sync_before",
    "valid",
    "expert",
    "row",
    "column",
    "k_start",
    "k_end",
    "first",
    "wgrad_begin",
    "wgrad_end",
    "padded_end",
)
TASK_INFO_WORDS = 20  # 80 B per stage, 16-byte aligned
TASK_INFO_CONSUMER_WARPS = THREADS_PER_CTA // 32 - 1  # every warp but the scheduler warp
assert len(TASK_INFO_FIELDS) == len(set(TASK_INFO_FIELDS)) <= TASK_INFO_WORDS
SWIGLU_TILE = 128  # SwiGLU tile rows and columns
SWIGLU_FWD_STAGES = 3  # tiles per CTA of a replayed forward SwiGLU task
SWIGLU_BWD_STAGES = 2  # tiles per CTA of a SwiGLU backward task
CLUSTER_SIZE = 2
SF_TILE_BYTES = 512  # one 128 x 128 tile's e8m0 scales
FP8_TILE_BYTES = SWIGLU_TILE * SWIGLU_TILE
BF16_TILE_BYTES = 2 * FP8_TILE_BYTES
assert 2 * FP8_TILE_BYTES == BF16_TILE_BYTES
# gate_up_context="mxfp8" (the e4m3 / scale Gate / Up context): the routed SwiGLU backward's shared memory:
# d_hidden[2] (BF16) | gate[2] | up[2] (e4m3) | gate_sc[2] | up_sc[2] | d_up BF16 staging | d_t[2] (e4m3) |
# d_t_sc[2] | router partials[2][128].
E4M3_CONTEXT_SWIGLU_BWD_D_HIDDEN = 0
E4M3_CONTEXT_SWIGLU_BWD_GATE = E4M3_CONTEXT_SWIGLU_BWD_D_HIDDEN + 2 * BF16_TILE_BYTES
E4M3_CONTEXT_SWIGLU_BWD_UP = E4M3_CONTEXT_SWIGLU_BWD_GATE + 2 * FP8_TILE_BYTES
E4M3_CONTEXT_SWIGLU_BWD_GATE_SC = E4M3_CONTEXT_SWIGLU_BWD_UP + 2 * FP8_TILE_BYTES
E4M3_CONTEXT_SWIGLU_BWD_UP_SC = E4M3_CONTEXT_SWIGLU_BWD_GATE_SC + 2 * SF_TILE_BYTES
E4M3_CONTEXT_SWIGLU_BWD_D_UP = E4M3_CONTEXT_SWIGLU_BWD_UP_SC + 2 * SF_TILE_BYTES
E4M3_CONTEXT_SWIGLU_BWD_D_T = E4M3_CONTEXT_SWIGLU_BWD_D_UP + BF16_TILE_BYTES
E4M3_CONTEXT_SWIGLU_BWD_D_T_SC = E4M3_CONTEXT_SWIGLU_BWD_D_T + 2 * FP8_TILE_BYTES
E4M3_CONTEXT_SWIGLU_BWD_ROUTER = E4M3_CONTEXT_SWIGLU_BWD_D_T_SC + 2 * SF_TILE_BYTES
E4M3_CONTEXT_SWIGLU_BWD_BYTES = E4M3_CONTEXT_SWIGLU_BWD_ROUTER + 2 * SWIGLU_TILE * 4
E4M3_CONTEXT_SWIGLU_BWD_TRANSACTION_BYTES = BF16_TILE_BYTES + 2 * FP8_TILE_BYTES + 2 * SF_TILE_BYTES
assert E4M3_CONTEXT_SWIGLU_BWD_BYTES <= mxgemm.MXFP8_ARENA_BYTES and E4M3_CONTEXT_SWIGLU_BWD_D_UP % 1024 == 0


# The backward stream's third queue (the forward's two are STREAM_PULL / STREAM_PUSH): a replayed macrobatch's
# pull of x, the forward's dispatch pull (no row scaling), quantized into the replayed-x buffers.
STREAM_PULL_X = 2
assert STREAM_PULL_X not in (STREAM_PULL, STREAM_PUSH)
assert STREAM_WARPS * STREAM_WARP_BYTES <= mxgemm.MXFP8_ARENA_BYTES  # the stream warps' buffers fit the arena


class _B(enum.IntEnum):
    """Positions in the kernel's ``atoms`` / ``tensors`` lists (each atom with its TMA tensor).

    ``SH_*``: the shared expert's BF16 GEMM (ABt dgrad, AtB Wgrad) and SwiGLU-backward
    operands.  ``A_*`` / ``B_*``: the routed e4m3 operands (K-major),
    ``SFA_*`` / ``SFB_*`` their scales at the same offsets, ``D_*`` the routed BF16 outputs
    (``*_ADD``: reduce-add for later Wgrad contributions), ``T_*`` e4m3 tile stores and
    ``L_*`` tile loads (SwiGLU-backward and the replay SwiGLU).
    """

    SH_A_D_Y = 0
    SH_A_D_GATE = 1
    SH_A_D_UP = 2
    SH_B_DOWN = 3
    SH_B_GATE = 4
    SH_B_UP = 5
    SH_D_D_HIDDEN = 6
    SH_D_D_X = 7
    SH_WA_D_Y = 8
    SH_WA_D_GATE = 9
    SH_WA_D_UP = 10
    SH_WB_HIDDEN = 11
    SH_WB_X = 12
    SH_WD_DOWN = 13
    SH_WD_GATE = 14
    SH_WD_UP = 15
    SH_L_GATE = 16
    SH_L_UP = 17
    SH_L_D_HIDDEN = 18
    SH_T_D_GATE = 19
    SH_T_D_UP = 20
    A_X = 21
    A_D_Y = 22
    A_D_GATE = 23
    A_D_UP = 24
    A_D_Y_T = 25
    A_D_GATE_T = 26
    A_D_UP_T = 27
    B_GATE = 28
    B_UP = 29
    B_DOWN_T = 30
    B_GATE_T = 31
    B_UP_T = 32
    B_HIDDEN_T = 33
    B_X_T = 34
    SFA_X = 35
    SFB_GATE = 42
    D_D_HIDDEN = 49
    D_D_X = 50
    D_GATE = 51
    D_UP = 52
    D_W_DOWN = 53
    D_W_GATE = 54
    D_W_UP = 55
    D_W_DOWN_ADD = 56
    D_W_GATE_ADD = 57
    D_W_UP_ADD = 58
    T_HIDDEN = 59
    T_HIDDEN_T = 60
    T_D_GATE_T = 61
    T_D_UP_T = 62
    L_D_HIDDEN = 63
    L_GATE = 64
    L_UP = 65
    L_REPLAY_GATE = 66
    L_REPLAY_UP = 67
    # The shared weight gradients' reduce-add atoms, used instead of the plain stores when the
    # gradients accumulate into main_grad -- the routed ones' *_ADD, for the shared expert.  After
    # every other position: only the accumulate_wgrad variant's lists carry them.
    SH_WD_DOWN_ADD = 68
    SH_WD_GATE_ADD = 69
    SH_WD_UP_ADD = 70
    COUNT = 71


# SFA / SFB of a routed operand: ``_B.SFA_X + (operand - _B.A_X)``, ``_B.SFB_GATE + (operand - _B.B_GATE)``.
SFA_OF = _B.SFA_X - _B.A_X
SFB_OF = _B.SFB_GATE - _B.B_GATE

#: Which row of the split address table -- and so which descriptor array -- a routed weight
#: operand reads.  The five the dgrad needs, then their five scales, in the order
#: ``functional.backward`` hands them over: Gate, Up, Gate transposed, Up transposed, Down
#: transposed.  (These positions are the same in ``_BE4m3Context``.)
SPLIT_ROWS = {
    _B.B_GATE: 0,
    _B.B_UP: 1,
    _B.B_GATE_T: 2,
    _B.B_UP_T: 3,
    _B.B_DOWN_T: 4,
    _B.SFB_GATE: 5,
    _B.SFB_GATE + (_B.B_UP - _B.B_GATE): 6,
    _B.SFB_GATE + (_B.B_GATE_T - _B.B_GATE): 7,
    _B.SFB_GATE + (_B.B_UP_T - _B.B_GATE): 8,
    _B.SFB_GATE + (_B.B_DOWN_T - _B.B_GATE): 9,
}
#: How many descriptor arrays the split backward builds, and so how many rows its table has.
SPLIT_OPERANDS = len(SPLIT_ROWS)
#: The same operands in table-row order, which is the order the descriptor arrays are built in.
SPLIT_ORDER = tuple(sorted(SPLIT_ROWS, key=SPLIT_ROWS.__getitem__))

#: Which row of the address table a split main_grad buffer's reduce-add atom reads, after the
#: ten the dgrad needs.  Down, Gate, Up, as ``functional.backward`` hands the tables over.
MAIN_GRAD_ROWS = {
    _B.D_W_DOWN_ADD: SPLIT_OPERANDS,
    _B.D_W_GATE_ADD: SPLIT_OPERANDS + 1,
    _B.D_W_UP_ADD: SPLIT_OPERANDS + 2,
}
#: Every operand with a descriptor array when both the weights and the main_grads are split.
SPLIT_WITH_MAIN_GRADS = SPLIT_OPERANDS + len(MAIN_GRAD_ROWS)
assert _B.SFA_X + (_B.A_D_UP_T - _B.A_X) < _B.SFB_GATE and _B.SFB_GATE + (_B.B_X_T - _B.B_GATE) < _B.D_D_HIDDEN
# The routed GEMMs' TMA descriptors -- the e4m3 A / B operands and their scales, atom positions A_X .. B_X_T and
# SFA_X .. SFB_X_T -- live in the state's ``tensormaps`` buffer for the duration of a call (slot = position - A_X):
# ``_write_tensormaps`` (one warp, launched right before the mega) copies them there from the kernel-parameter
# atoms, and the producer warps' K loops pass each descriptor's global address to every bulk tensor copy.
# With the descriptors read from the kernel parameters, ptxas re-forms the parameter-space address of the
# tensormap before every TMA issue in the producer K loops (PTX ``cvta.param``: a constant load and two adds), on a
# single-thread issue path that already fills most of the K-tile period.  One loop-invariant global pointer per
# descriptor keeps the issue path short.
# The slot of a position is the same for both context variants: the position-agreement assert below
# ``_BE4m3Context`` covers every position under ``T_HIDDEN``, which includes all of ``ROUTED_TMA_POSITIONS``.
# Visibility: the prologue launch releases the descriptors to the tensormap proxy, but the tensormap proxy is not
# acquired from the generic proxy at kernel start (PTX ISA, memory consistency model, API synchronization), so
# stream order alone does not make the writes visible to the TMA unit.  Each producer warp therefore issues
# ``fence.proxy.tensormap::generic.acquire`` for its 14 descriptors once per CTA before its task loop: the fence is
# per thread block and must precede the block's first use of the map, and the elected lane that issues it is the
# lane that issues every TMA of that warp, so the warp sync after it is only for the lanes that never touch the
# descriptors.  Once per CTA, not once per task: a per-task acquire invalidates the TMA unit's descriptor cache
# before every task.
AB_TMA_POSITIONS = tuple(range(_B.A_X, _B.B_X_T + 1))  # the A / B operands: the AB producer warp's descriptors
SF_TMA_POSITIONS = tuple(range(_B.SFA_X, _B.SFB_GATE + (_B.B_X_T - _B.B_GATE) + 1))  # their scales: the SF producer's
D_TMA_POSITIONS = tuple(range(_B.D_D_HIDDEN, _B.D_W_UP_ADD + 1))  # routed D store / reduce-add: warp 0's descriptors
ROUTED_TMA_POSITIONS = AB_TMA_POSITIONS + SF_TMA_POSITIONS + D_TMA_POSITIONS
assert (
    len(ROUTED_TMA_POSITIONS) == ROUTED_TENSORMAPS
), "the routed atom positions changed: update persistent_mxfp8_bwd.ROUTED_TENSORMAPS (it sizes the state buffer)"
assert ROUTED_TMA_POSITIONS == tuple(range(_B.A_X, _B.D_W_UP_ADD + 1))  # one contiguous slot range
_TENSORMAP_MANAGER = TensorMapManager(TensorMapUpdateMode.GMEM, TENSORMAP_BYTES)


@cute.jit
def _tensormap_ptr(tensormaps: cute.Tensor, position, address_space: cutlass.Constexpr = cute.AddressSpace.generic) -> cute.Pointer:
    """The global copy of the TMA descriptor of atom position ``position`` (one of ``ROUTED_TMA_POSITIONS``): the
    generic pointer the bulk tensor copies take, or with ``address_space`` gmem the pointer ``copy_tensormap``
    writes through.  ``position`` may be a compile-time int or a runtime Int32."""
    if cutlass.const_expr(isinstance(position, int)):
        return _TENSORMAP_MANAGER.get_tensormap_ptr(tensormaps.iterator + (position - _B.A_X) * TENSORMAP_BYTES, address_space)
    return _TENSORMAP_MANAGER.get_tensormap_ptr(tensormaps.iterator + Int64(position - Int32(_B.A_X)) * Int64(TENSORMAP_BYTES), address_space)


class _ShTm(enum.IntEnum):
    """Shared-MXFP8 global TMA descriptor slots (offset ``ROUTED_TENSORMAPS`` in ``tensormaps``)."""

    A_D_Y = 0
    A_D_GATE = 1
    A_D_UP = 2
    B_DOWN = 3
    B_GATE = 4
    B_UP = 5
    WA_D_Y = 6
    WA_D_GATE = 7
    WA_D_UP = 8
    WB_HIDDEN = 9
    WB_X = 10
    SFA_D_Y = 11
    SFA_D_GATE = 12
    SFA_D_UP = 13
    SFB_DOWN = 14
    SFB_GATE = 15
    SFB_UP = 16
    SFA_D_Y_T = 17
    SFA_D_GATE_T = 18
    SFA_D_UP_T = 19
    SFB_HIDDEN_T = 20
    SFB_X_T = 21
    D_D_HIDDEN = 22
    D_D_X = 23
    WD_DOWN = 24
    WD_GATE = 25
    WD_UP = 26
    WD_DOWN_ADD = 27
    WD_GATE_ADD = 28
    WD_UP_ADD = 29
    COUNT = 30
    # Shared FC1 recompute descriptors (recompute_shared_context=True only).
    A_X_SH = 30
    B_GATE_SH = 31
    B_UP_SH = 32
    SFA_X_SH = 33
    SFB_GATE_SH = 34
    SFB_UP_SH = 35
    D_GATE_SH = 36
    D_UP_SH = 37
    COUNT_RECOMPUTE = 38


SHARED_TENSORMAPS = int(_ShTm.COUNT)
SHARED_TENSORMAPS_RECOMPUTE = int(_ShTm.COUNT_RECOMPUTE)
SH_AB_SLOTS = tuple(range(_ShTm.A_D_Y, _ShTm.WB_X + 1))
SH_SF_SLOTS = tuple(range(_ShTm.SFA_D_Y, _ShTm.SFB_X_T + 1))
SH_D_SLOTS = tuple(range(_ShTm.D_D_HIDDEN, _ShTm.WD_UP_ADD + 1))
SH_REPLAY_AB_SLOTS = (_ShTm.A_X_SH, _ShTm.B_GATE_SH, _ShTm.B_UP_SH)
SH_REPLAY_SF_SLOTS = (_ShTm.SFA_X_SH, _ShTm.SFB_GATE_SH, _ShTm.SFB_UP_SH)
SH_REPLAY_D_SLOTS = (_ShTm.D_GATE_SH, _ShTm.D_UP_SH)


@cute.jit
def _sh_tensormap_ptr(tensormaps: cute.Tensor, slot, address_space: cutlass.Constexpr = cute.AddressSpace.generic) -> cute.Pointer:
    """Global TMA descriptor pointer for MXFP8 shared slot ``slot`` (0..SHARED_TENSORMAPS-1)."""
    if cutlass.const_expr(isinstance(slot, int)):
        return _TENSORMAP_MANAGER.get_tensormap_ptr(tensormaps.iterator + (ROUTED_TENSORMAPS + slot) * TENSORMAP_BYTES, address_space)
    return _TENSORMAP_MANAGER.get_tensormap_ptr(tensormaps.iterator + Int64(Int32(ROUTED_TENSORMAPS) + slot) * Int64(TENSORMAP_BYTES), address_space)


class _S(enum.IntEnum):
    """Positions in the kernel's ``scales`` list: 512 B e8m0 tiles moved by bulk copies, then the e4m3
    d_gate / d_up the routed SwiGLU backward stores from registers (addressed by pointer), then the plain e4m3
    dY and replayed-x outputs (normal, transposed) the stream's per-warp quantization stores to directly, then the
    BF16 Gate / Up context the routed Down dgrad epilogue reads per thread (``swiglu_bwd.store_acc_dswiglu``), then
    the shared expert's BF16 Gate / Up context and d_gate / d_up its Down dgrad epilogue reads and writes per thread
    (``_mxfp8_bwd_base._store_acc_shared_dswiglu``)."""

    D_Y = 0
    D_Y_T = 1
    X = 2
    X_T = 3
    HIDDEN = 4
    HIDDEN_T = 5
    D_GATE = 6
    D_UP = 7
    D_GATE_T = 8
    D_UP_T = 9
    D_GATE_FP8 = 10
    D_UP_FP8 = 11
    D_Y_FP8 = 12
    D_Y_FP8_T = 13
    X_FP8 = 14
    X_FP8_T = 15
    D_GATE_FP8_T = 16
    D_UP_FP8_T = 17
    HIDDEN_FP8_T = 18
    GATE_BF16 = 19
    UP_BF16 = 20
    GATE_SHARED = 21
    UP_SHARED = 22
    D_GATE_SHARED = 23
    D_UP_SHARED = 24
    COUNT = 25


class _BE4m3Context(enum.IntEnum):
    """``gate_up_context="mxfp8"`` (the e4m3 / scale Gate / Up context): positions in the kernel's
    ``atoms`` / ``tensors`` lists (each atom with its TMA tensor).  The groups are ``_B``'s; the e4m3
    Gate / Up context adds the ``T_GATE`` / ``T_UP`` and ``T_D_GATE`` / ``T_D_UP`` tile stores.
    """

    SH_A_D_Y = 0
    SH_A_D_GATE = 1
    SH_A_D_UP = 2
    SH_B_DOWN = 3
    SH_B_GATE = 4
    SH_B_UP = 5
    SH_D_D_HIDDEN = 6
    SH_D_D_X = 7
    SH_WA_D_Y = 8
    SH_WA_D_GATE = 9
    SH_WA_D_UP = 10
    SH_WB_HIDDEN = 11
    SH_WB_X = 12
    SH_WD_DOWN = 13
    SH_WD_GATE = 14
    SH_WD_UP = 15
    SH_L_GATE = 16
    SH_L_UP = 17
    SH_L_D_HIDDEN = 18
    SH_T_D_GATE = 19
    SH_T_D_UP = 20
    A_X = 21
    A_D_Y = 22
    A_D_GATE = 23
    A_D_UP = 24
    A_D_Y_T = 25
    A_D_GATE_T = 26
    A_D_UP_T = 27
    B_GATE = 28
    B_UP = 29
    B_DOWN_T = 30
    B_GATE_T = 31
    B_UP_T = 32
    B_HIDDEN_T = 33
    B_X_T = 34
    SFA_X = 35
    SFB_GATE = 42
    D_D_HIDDEN = 49
    D_D_X = 50
    D_GATE = 51
    D_UP = 52
    D_W_DOWN = 53
    D_W_GATE = 54
    D_W_UP = 55
    D_W_DOWN_ADD = 56
    D_W_GATE_ADD = 57
    D_W_UP_ADD = 58
    T_GATE = 59
    T_UP = 60
    T_HIDDEN = 61
    T_HIDDEN_T = 62
    T_D_GATE = 63
    T_D_UP = 64
    T_D_GATE_T = 65
    T_D_UP_T = 66
    L_D_HIDDEN = 67
    L_GATE = 68
    L_UP = 69
    L_REPLAY_GATE = 70
    L_REPLAY_UP = 71
    # The shared weight gradients' reduce-add atoms, as in ``_B``: only the accumulate_wgrad variant's lists
    # carry them.
    SH_WD_DOWN_ADD = 72
    SH_WD_GATE_ADD = 73
    SH_WD_UP_ADD = 74
    COUNT = 75


class _SE4m3Context(enum.IntEnum):
    """``gate_up_context="mxfp8"``: positions in the kernel's ``scales`` list: 512 B e8m0 tiles moved by bulk
    copies, then the plain e4m3 dY and replayed-x outputs (normal, transposed) the stream's per-warp quantization
    stores to directly."""

    D_Y = 0
    D_Y_T = 1
    X = 2
    X_T = 3
    GATE = 4
    UP = 5
    HIDDEN = 6
    HIDDEN_T = 7
    D_GATE = 8
    D_UP = 9
    D_GATE_T = 10
    D_UP_T = 11
    D_Y_FP8 = 12
    D_Y_FP8_T = 13
    X_FP8 = 14
    X_FP8_T = 15
    D_GATE_FP8 = 16
    D_UP_FP8 = 17
    D_GATE_FP8_T = 18
    D_UP_FP8_T = 19
    HIDDEN_FP8_T = 20
    GATE_BF16 = 21
    UP_BF16 = 22
    GATE_SHARED = 23
    UP_SHARED = 24
    D_GATE_SHARED = 25
    D_UP_SHARED = 26
    REPLAY_GATE_BF16 = 27
    REPLAY_UP_BF16 = 28
    COUNT = 29


# The positions below ``_B.T_HIDDEN`` (operands, scales, epilogues) are the same in both context variants.
assert all(_B[name] == _BE4m3Context[name] for name in _B.__members__ if _B[name] < _B.T_HIDDEN)


# Expert-cursor slots (_stream_spec): the replayed Gate and Up, the Down and Gate+Up dgrad, the Wgrad-down and the
# Wgrad-gate / -up sections, each with its own cursor in the scheduler warp's bank.
_REPLAY_GATE_CURSOR, _REPLAY_UP_CURSOR, _DOWN_DGRAD_CURSOR, _GATE_UP_DGRAD_CURSOR, _WGRAD_DOWN_CURSOR, _WGRAD_GATE_UP_CURSOR = range(6)
_CURSOR_BANK_WORDS = 6 * _task_stream.CURSOR_WORDS


@cute.struct
class _Mxfp8BwdSharedStorage:
    claim_mbarriers: cute.struct.MemRange[cutlass.Int64, 2]
    claim_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
    claim_role_slot: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1], 4]
    task_info_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * TASK_INFO_STAGES]
    task_info: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, TASK_INFO_STAGES * TASK_INFO_WORDS], 16]
    # One word per warp: the sum of the record words the warp loaded, stored before it releases the stage
    # (_load_task_record).  Written only.
    task_info_taken: cute.struct.MemRange[cutlass.Int32, THREADS_PER_CTA // 32]
    ab_full: cute.struct.MemRange[cutlass.Int64, gemm.AB_STAGES]
    ab_empty: cute.struct.MemRange[cutlass.Int64, gemm.AB_STAGES]
    sf_full: cute.struct.MemRange[cutlass.Int64, gemm.AB_STAGES]  # the routed scales' own ring
    sf_empty: cute.struct.MemRange[cutlass.Int64, gemm.AB_STAGES]
    acc_full: cutlass.Int64
    acc_empty: cutlass.Int64
    swiglu_fwd_mbarriers: cute.struct.MemRange[cutlass.Int64, SWIGLU_FWD_STAGES]
    swiglu_bwd_mbarriers: cute.struct.MemRange[cutlass.Int64, SWIGLU_BWD_STAGES]
    stream_mbarriers: cute.struct.MemRange[cutlass.Int64, STREAM_WARPS * STREAM_BUFFERS]  # one per stream buffer
    tmem_dealloc: cutlass.Int64
    tmem_address: cutlass.Int32
    # The scheduler warp's expert cursors (_task_stream cursor bank: one per section that looks experts up).
    cursor_bank: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, _CURSOR_BANK_WORDS], 16]
    # The expert table the scheduler warp's cursors search (_task_stream.expert_table_build), when the local experts
    # fit it (TaskDecode.SMEM_BINARY); otherwise the cursors read the global counts.
    expert_table: cute.struct.MemRange[cutlass.Int32, EXPERT_TABLE_CAP]
    # The task arena (1024-aligned): every task's staging lives in it.
    arena: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, mxgemm.MXFP8_ARENA_BYTES], 1024]


MXFP8_BWD_SHARED_MEMORY_BYTES = _Mxfp8BwdSharedStorage.size_in_bytes()
# The fields before the arena fit in its 1024 B alignment padding, so the struct is the arena plus one padded
# kilobyte block; the assert is the whole budget.
assert MXFP8_BWD_SHARED_MEMORY_BYTES <= DYNAMIC_SHARED_MEMORY_BYTES
# The fused SwiGLU backward of the routed Down dgrad epilogue (BF16 context): its warps' staging tiles fill the D
# stages, and its dH staging columns in TMEM lie outside the accumulator and every stage's scale slots.
assert 4 * swiglu_bwd.DSWIGLU_STAGING_BYTES <= gemm.D_BYTES
assert (
    mxgemm.SFA_TMEM_COLUMN + gemm.AB_STAGES * mxgemm.SFA_TMEM_STAGE_COLUMNS <= swiglu_bwd.DSWIGLU_STAGE_TMEM_COLUMN
    and swiglu_bwd.DSWIGLU_STAGE_TMEM_COLUMN + 64 <= mxgemm.SFB_TMEM_COLUMN
    and mxgemm.SFB_TMEM_COLUMN + gemm.AB_STAGES * mxgemm.SFB_TMEM_STAGE_COLUMNS <= swiglu_bwd.DSWIGLU_STAGE_TMEM_COLUMN + 64 + swiglu_bwd.DSWIGLU_STAGE_TMEM_GAP
    and swiglu_bwd.DSWIGLU_STAGE_TMEM_COLUMN + 128 + swiglu_bwd.DSWIGLU_STAGE_TMEM_GAP <= mxgemm.MXFP8_TMEM_COLUMNS
)


@cute.jit
def _store_task_record(
    s_task_info: cute.Tensor,
    stage: Int32,
    active: Int32,
    needs_drain: Int32,
    kind: Int32,
    macro: Int32,
    generation: Int32,
    local: Int32,
    sync_before: Int32,
    valid: Int32,
    expert: Int32,
    row: Int32,
    column: Int32,
    k_start: Int32,
    k_end: Int32,
    first: Int32,
    wgrad_begin: Int32,
    wgrad_end: Int32,
    padded_end: Int32,
) -> None:
    """Write one decoded-task record (TASK_INFO_FIELDS order) into stage ``stage``; one thread."""
    base = stage * Int32(TASK_INFO_WORDS)
    s_task_info[base + Int32(0)] = active
    s_task_info[base + Int32(1)] = needs_drain
    s_task_info[base + Int32(2)] = kind
    s_task_info[base + Int32(3)] = macro
    s_task_info[base + Int32(4)] = generation
    s_task_info[base + Int32(5)] = local
    s_task_info[base + Int32(6)] = sync_before
    s_task_info[base + Int32(7)] = valid
    s_task_info[base + Int32(8)] = expert
    s_task_info[base + Int32(9)] = row
    s_task_info[base + Int32(10)] = column
    s_task_info[base + Int32(11)] = k_start
    s_task_info[base + Int32(12)] = k_end
    s_task_info[base + Int32(13)] = first
    s_task_info[base + Int32(14)] = wgrad_begin
    s_task_info[base + Int32(15)] = wgrad_end
    s_task_info[base + Int32(16)] = padded_end


@cute.jit
def _load_task_record(s_task_info: cute.Tensor, stage: Int32, s_task_taken: cute.Tensor, warp: Int32):
    """Read the record of stage ``stage`` (TASK_INFO_FIELDS order); whole warp, every word warp-uniform.  The sum of
    the words is stored to this warp's ``s_task_taken`` word: the caller releases the stage right after this call and
    uses the values after the release, and the store (which needs every load, and stays in front of the mbarrier
    arrive that follows it) keeps the loads in front of the release (as the BF16 backward's _load_task_info)."""
    base = stage * Int32(TASK_INFO_WORDS)
    words = [s_task_info[base + index] for index in range(len(TASK_INFO_FIELDS))]
    s_task_taken[warp] = sum(words[1:], words[0])
    return tuple([cute.arch.make_warp_uniform(word) for word in words])


@cute.jit
def _backward_stream_task(
    task: Int32,
    generations: Int32,
    tiles: Int32,
    last_tiles: Int32,
    saved: Int32,
    lag: Int32,
    reciprocal_tiles: Int32,
    reciprocal_2tiles: Int32,
    reciprocal_3tiles: Int32,
    reciprocal_lag: Int32,
) -> tuple[Int32, Int32, Int32]:
    """Task ``task`` of the backward's one communication stream -> (queue, minibatch g, 32-row tile of g).  Every
    minibatch has ``tiles`` tiles, the last one ``last_tiles``; minibatch g sits in ring slot g % mpm.  In order:

      the dY pulls of the ``saved`` minibatches (the first macrobatch, whose x is the forward's; 0 with
      ``recompute_forward_context``), tile by tile;
      with later minibatches: the pushes of minibatches 0 .. saved - lag - 1 (none with lag = mpm); then per minibatch
      g >= saved one step, its x and dY pulls tile by tile (the replay's Gate / Up read x first) and, when g >= lag,
      the pushes of g - lag: for the first minibatch of a macrobatch the pushes, then the pulls; for the others each
      tile's pair followed by the same tile's push (the triples (x pull t, dY pull t, push t)); in the last step the
      pulls, then the pushes;
      the pushes of the minibatches not placed yet (the last lag ones; all of them with one macrobatch).

    ``lag`` = mpm (the host's).  Pushes and pulls interleave so that every part of a step carries both: with a
    step's pulls first, its first two thirds are remote reads from every stream warp at once, and once the compute
    keeps up with the stream (the ring slots retire before the pulls reach them) these reads pile up -- their latency
    rises and the pulled bytes per second fall -- while a push (local read, remote write) beside them hardly slows
    them.  The pushes of g ride in the step of g + mpm: a push of g needs g's Gate / Up dgrad, which needs every pull
    of g and the pushes of g - mpm (it overwrites the dX rows and router partials they read), so next to the first
    pulls of g + 1 a push of g would wait in place for a dgrad still running (with mpm 2 the step of g + 1 is the one
    after g).  The pushes of g - mpm are what the Gate / Up dgrad of g waits for, and interleaved they finish with the
    pulls of g, which that dgrad waits for as well.  The first minibatch of a macrobatch is the exception: its slot
    is that of the previous macrobatch's first minibatch, whose retirement waits for the Wgrad of every expert segment
    overlapping it, and those run once the previous macrobatch's rows that hold them are done, up to its last
    minibatch -- so nothing of the minibatch can be pulled ahead, and when the compute is the slower side it waits
    for these pulls.  Pushes among them would only slow them; placed before them, the pushes (ready since their Gate /
    Up dgrad, before that retirement) go while the pulls wait.  A pull of g >= mpm waits for slot g - mpm to retire,
    whose readers need nothing later in the stream, so the smallest unfinished task is always ready.  The
    ``reciprocal_*`` are ``_reciprocal_u32`` of tiles, 2 x tiles, 3 x tiles and lag: no division."""
    queue = Int32(STREAM_PUSH)
    generation = Int32(0)
    tile = Int32(0)
    # Section sizes, in stream order.
    saved_pulls = Int32(0)
    if saved > Int32(0):
        saved_pulls = (saved - Int32(1)) * tiles + tiles
        if saved == generations:
            saved_pulls = (saved - Int32(1)) * tiles + last_tiles
    steps = generations > saved
    early_pushes = Int32(0)
    tail_first = Int32(0)
    first_push_step = cutlass.max(saved, cutlass.min(lag, generations))  # the first step that carries pushes
    plain_steps = Int32(0)  # full steps without pushes (recompute_forward_context, g < lag), the last one excluded
    push_steps = Int32(0)  # full steps with pushes, the last minibatch excluded
    last_pulls = Int32(0)
    last_pushes = Int32(0)
    if steps:
        early_pushes = cutlass.max(Int32(0), saved - lag) * tiles
        plain_steps = cutlass.max(Int32(0), cutlass.min(first_push_step, generations - Int32(1)) - saved)
        push_steps = cutlass.max(Int32(0), generations - Int32(1) - first_push_step)
        last_pulls = Int32(2) * last_tiles
        if generations - Int32(1) >= lag:
            last_pushes = tiles
        tail_first = cutlass.max(Int32(0), generations - lag)
    index = task
    if index < saved_pulls:
        queue = Int32(STREAM_PULL)
        generation = _divide_u32(index, tiles, reciprocal_tiles)
        tile = index - generation * tiles
    else:
        index = index - saved_pulls
        if index < early_pushes:
            generation = _divide_u32(index, tiles, reciprocal_tiles)
            tile = index - generation * tiles
        else:
            index = index - early_pushes
            if index < plain_steps * Int32(2) * tiles:
                step = _divide_u32(index, Int32(2) * tiles, reciprocal_2tiles)
                pull = index - step * Int32(2) * tiles
                generation = saved + step
                queue = Int32(STREAM_PULL_X)
                if (pull & Int32(1)) != Int32(0):
                    queue = Int32(STREAM_PULL)
                tile = pull >> Int32(1)
            else:
                index = index - plain_steps * Int32(2) * tiles
                if index < push_steps * Int32(3) * tiles:
                    step = _divide_u32(index, Int32(3) * tiles, reciprocal_3tiles)
                    position = index - step * Int32(3) * tiles
                    generation = first_push_step + step
                    # (x pull t, dY pull t, push t) triples (0x55555555 = _reciprocal_u32(3)); a macrobatch's first
                    # minibatch: the pushes, then the pulls
                    tile = _divide_u32(position, Int32(3), Int32(0x55555555))
                    third = position - tile * Int32(3)
                    if generation == _divide_u32(generation, lag, reciprocal_lag) * lag:
                        third = Int32(2)
                        tile = position
                        if position >= tiles:
                            tile = (position - tiles) >> Int32(1)
                            third = (position - tiles) & Int32(1)
                    if third == Int32(2):
                        generation = generation - lag
                    else:
                        queue = Int32(STREAM_PULL_X)
                        if third == Int32(1):
                            queue = Int32(STREAM_PULL)
                else:
                    index = index - push_steps * Int32(3) * tiles
                    if index < last_pulls:
                        generation = generations - Int32(1)
                        queue = Int32(STREAM_PULL_X)
                        if (index & Int32(1)) != Int32(0):
                            queue = Int32(STREAM_PULL)
                        tile = index >> Int32(1)
                    else:
                        index = index - last_pulls
                        if index < last_pushes:
                            generation = generations - Int32(1) - lag
                            tile = index
                        else:
                            index = index - last_pushes
                            step = _divide_u32(index, tiles, reciprocal_tiles)
                            generation = tail_first + step
                            tile = index - step * tiles
    return queue, generation, tile


@enum.unique
class _Bs(enum.IntEnum):
    """Positions in the backward stream hooks' operand list (``_backward_stream`` builds it once,
    ``_run_stream`` hands it to every hook)."""

    D_Y_ROUTED_READY = 0
    REPLAYED_X_ROUTED_READY = 1
    D_X_ROUTED_READY = 2
    ROUTER_WEIGHTS = 3
    D_X_ROUTED = 4
    D_ROUTER_PARTIALS = 5
    D_Y_PEER_TABLE = 6
    X_PEER_TABLE = 7
    D_X_PEER_TABLE = 8
    D_ROUTER_PEER_TABLE = 9
    D_Y_BASE = 10
    D_Y_T_BASE = 11
    D_Y_SC_BASE = 12
    D_Y_SC_T_BASE = 13
    X_BASE = 14
    X_T_BASE = 15
    X_SC_BASE = 16
    X_SC_T_BASE = 17
    NUM_TOKENS = 18
    HIDDEN_SIZE = 19
    TOPK = 20
    MACROBATCH_SIZE = 21
    MINIBATCH_SIZE = 22
    GENERATIONS = 23
    MINI_TILES = 24
    LAST_TILES = 25
    SAVED = 26
    LAG = 27
    RECIPROCAL_MINI = 28
    RECIPROCAL_TOPK = 29
    HIDDEN_BLOCKS = 30
    SWIGLU_COLUMNS = 31
    MPM = 32
    RECIPROCAL_MPM = 33
    RECIPROCAL_TILES = 34
    RECIPROCAL_2TILES = 35
    RECIPROCAL_3TILES = 36
    ROUTED_BUFFERS_DONE = 37
    WGRAD_READ_CONSUMED = 38
    REVERSE_DISPATCH_DONE = 39
    SLOT_ROUTED_REQUIRED = 40
    WGRAD_PER_EXPERT = 41
    MINIBATCH_EXPERT_OFFSETS = 42
    ROUTER_PEER_TABLE = 43
    COUNT = 44


@cute.jit
def _wgrad_segment(macro: Int32, expert_begin: Int32, expert_end: Int32, macrobatch_size: Int32, num_tokens: Int32) -> tuple[Int32, Int32, Int32, Int32, Int32]:
    """``(k_start, k_end, first, segment, has_next)`` of one expert's routed Wgrad in macrobatch ``macro``: the K range
    (global token rows, empty when the expert has no row in the macrobatch), whether it holds the expert's first row,
    the segment index k (macrobatches since the expert's first one), and whether a later macrobatch has a segment
    of the expert.  ``expert_end`` is the end the K ranges use (the valid end), so ``has_next`` agrees with the next
    macrobatch's K range being non-empty.

    The per-tile order of the BF16 backward (``wgrad_segment_done``): segment 0 stores the dW tile, segment k > 0
    reduce-adds after the k earlier segments published, so the sum has one order whatever order the tasks run in."""
    k_start = cutlass.max(expert_begin, macro * Int32(macrobatch_size))
    k_end = cutlass.min(expert_end, cutlass.min((macro + Int32(1)) * Int32(macrobatch_size), num_tokens))
    first = Int32(k_start == expert_begin)
    segment = Int32(0)
    if k_start < k_end and first == Int32(0):
        # The only runtime division, on the rare path: rows are expert-sorted, so a macrobatch boundary splits at most
        # one expert (plus an expert longer than a macrobatch).  Every warp decodes every Wgrad task, the empty ones of
        # experts outside the macrobatch included, so a division per task would sit on the producer warps' path.
        segment = macro - expert_begin // Int32(macrobatch_size)
    has_next = Int32(expert_end > (macro + Int32(1)) * Int32(macrobatch_size))
    return k_start, k_end, first, segment, has_next


@cute.jit
def _slot_reused(generation: Int32, num_tokens: Int32, minibatch_size: Int32, macrobatch_size: Int32) -> Int32:
    """1 when minibatch ``generation + mpm`` exists: it pulls into the same ring slot, so the readers of
    ``generation`` must retire it (otherwise nobody waits and they skip the arrival)."""
    return Int32(generation * Int32(minibatch_size) + Int32(macrobatch_size) < num_tokens)


@cute.jit
def _segment_minibatches(
    macro: Int32, expert_begin: Int32, expert_end: Int32, macrobatch_size: Int32, minibatch_size: Int32, num_tokens: Int32
) -> tuple[Int32, Int32]:
    """``(first, last)`` minibatch the rows of one expert x macrobatch segment fall in (padded rows: the decoder
    metadata's overlap; ``last < first`` for an expert without rows).  The segment's Wgrad reads those ring slots."""
    lo = cutlass.max(expert_begin, macro * Int32(macrobatch_size))
    hi = cutlass.min(expert_end, cutlass.min((macro + Int32(1)) * Int32(macrobatch_size), num_tokens))
    first = lo // Int32(minibatch_size)
    last = first - Int32(1)
    if hi > lo:
        last = (hi - Int32(1)) // Int32(minibatch_size)
    return first, last


@cute.jit
def _retire_wgrad_reads(
    wgrad_read_consumed: cute.Tensor, macro: Int32, expert_begin: Int32, expert_end: Int32, num_tokens: Int32, minibatch_size: Int32, macrobatch_size: Int32
) -> None:
    """One segment's Wgrad task (empty or not) is done reading the ring: one arrival on ``wgrad_read_consumed`` for
    each minibatch its rows overlap whose slot a later minibatch reuses.  A minibatch's count is then (the experts
    overlapping it) x 3 x weight tiles, which the pull of the minibatch mpm later waits for (``_stream_ready_lane0``,
    from the decoder metadata).  The last macrobatch's slots are not reused: nothing to do there (no division)."""
    if (macro + Int32(1)) * Int32(macrobatch_size) < num_tokens:
        first, last = _segment_minibatches(macro, expert_begin, expert_end, macrobatch_size, minibatch_size, num_tokens)
        generation = first
        while generation <= last:
            if _slot_reused(generation, num_tokens, minibatch_size, macrobatch_size) != Int32(0):
                _counter_arrive_release_gpu(wgrad_read_consumed, generation)
            generation = generation + Int32(1)


@cute.jit
def _wgrad_counter_index(matrix: Int32, expert: Int32, row: Int32, column: Int32, col_blocks: Int32, num_local_experts: Int32, weight_tiles: Int32) -> Int32:
    """The ``wgrad_segment_done`` word of one routed dW tile: matrix (0 Down, 1 Gate, 2 Up), expert, then the tile
    ``(row, column)`` of the matrix's ``(row blocks, col_blocks)`` grid (Down: H x I blocks, Gate / Up: I x H)."""
    return (matrix * num_local_experts + expert) * weight_tiles + row * col_blocks + column


@cute.jit
def _is_cta_local(kind: Int32) -> Int32:
    """1 for the SwiGLU tasks, which need no cluster peer."""
    result = Int32(0)
    if kind == Int32(SHARED_SWIGLU_BWD) or kind == Int32(REPLAY_SWIGLU) or kind == Int32(ROUTED_SWIGLU_BWD):
        result = Int32(1)
    return result


def _stream_arrivals(generation: Int32, num_tokens: Int32, minibatch_size: Int32, hidden_size: Int32) -> Int32:
    """Both operand loads and router-weight consumers wait for all blocks of the same minibatch."""
    rows = cutlass.min(Int32(minibatch_size), num_tokens - generation * Int32(minibatch_size))
    return _ceil_div_i32(rows, Int32(STREAM_ROWS)) * _ceil_div_i32(hidden_size, Int32(STREAM_COLUMNS))


def _tile_blocks(size: Int32, has_tail: bool) -> Int32:
    """The 256-wide tiles of an H / I extent.  ``has_tail`` (compile time): the extent may end in a
    128-wide tail, which is one more tile."""
    if has_tail:
        return _ceil_div_i32(size, Int32(MLP_TILE_N))
    return size // Int32(MLP_TILE_N)


def _d_tile_coord(row: Int32, cta_rank: Int32, column: Int32, row_tile_offset=None):
    """The D tile this CTA stores of cluster tile ``(row, column)``.  ``row_tile_offset`` (CTA tiles, None
    without one): the Up half of a combined FC1 main_grad."""
    cta_row = row * Int32(2) + cta_rank
    if row_tile_offset is not None:
        cta_row = cta_row + row_tile_offset
    return (cta_row, column, Int32(0), Int32(0))


def _wgrad_add_copy(collective, atom, tensor, epi_tile, sD, coord, desc_ptr=None):
    """A Wgrad's reduce-add of one D tile: the collective's own partition, or -- ``desc_ptr``, a split
    main_grad buffer -- the same partition through that expert's descriptor."""
    if desc_ptr is None:
        return gemm._Bf16Gemm.epilog_gmem_copy_and_partition(collective, atom, tensor, collective.cta_tile_shape_mnk[:2], epi_tile, sD, coord)[0]
    return _epilog_gmem_copy_fn(collective, atom, tensor, collective.cta_tile_shape_mnk[:2], epi_tile, sD, coord, tma_desc_ptr=desc_ptr)[0]


def _task_counts(
    num_local_tokens: Int32,
    shared_hidden_size: Int32,
    routed_hidden_size: Int32,
    intermediate_size: Int32,
    num_local_experts: Int32,
    minibatch_size: Int32,
    has_shared: bool = True,
    has_tail: bool = False,
    swiglu_bwd_tasks: bool = True,
    recompute_shared: bool = False,
):
    """The task counts (runtime Int32), as a tuple a jit function unpacks at its top level -- a
    Python object referenced inside a dynamic region would be flattened.

    ``has_shared=False`` (a routed-only layer): no shared task at all -- the kernel then passes
    0 shared rows, and the three shared Wgrad grids are dropped here.
    ``has_tail`` (compile time): the H / I tile counts include a 128-wide tail tile (``_tile_blocks``).

    ``(shared_down, shared_swiglu, shared_gate_up, shared, routed_down, routed_swiglu,
    routed_gate_up, routed, replay_gate_up, replay, weight_tiles, wgrad_matrix, wgrad)``

    ``shared_hidden_size`` is the shared expert's hidden (its Gate / Up dgrad tiles and ``weight_tiles``, the shared
    Wgrad matrices), ``routed_hidden_size`` the routed chain's (the routed Gate / Up dgrad tiles and the routed
    Wgrad matrices); the ordinary MoE passes the same value for both.
    ``swiglu_bwd_tasks``: the e4m3 context's SwiGLU-backward tasks, routed and shared; with the BF16 context the
    Down dgrad epilogues run them and there are none (as in the BF16 backward).
    """
    intermediate_blocks = _tile_blocks(intermediate_size, has_tail)
    shared_hidden_blocks = _tile_blocks(shared_hidden_size, has_tail)
    routed_hidden_blocks = _tile_blocks(routed_hidden_size, has_tail)
    swiglu_columns = intermediate_size // Int32(SWIGLU_TILE)
    weight_tiles = intermediate_blocks * shared_hidden_blocks
    routed_weight_tiles = intermediate_blocks * routed_hidden_blocks
    shared_row_blocks = num_local_tokens // Int32(MLP_TILE_M)
    minibatch_row_blocks = minibatch_size // Int32(MLP_TILE_M)
    minibatch_swiglu_tiles = minibatch_size // Int32(SWIGLU_TILE) * swiglu_columns
    shared_down = shared_row_blocks * intermediate_blocks
    shared_swiglu = Int32(0)
    if swiglu_bwd_tasks:
        shared_swiglu = _ceil_div_i32(num_local_tokens // Int32(SWIGLU_TILE) * swiglu_columns, Int32(CLUSTER_SIZE * SWIGLU_BWD_STAGES))
    shared_gate_up = shared_row_blocks * shared_hidden_blocks
    shared = shared_down + shared_swiglu + shared_gate_up + Int32(3) * weight_tiles
    if recompute_shared:
        shared = shared + Int32(2) * shared_down
    if not has_shared:
        shared_down = Int32(0)
        shared_swiglu = Int32(0)
        shared_gate_up = Int32(0)
        shared = Int32(0)
    routed_down = minibatch_row_blocks * intermediate_blocks
    routed_swiglu = Int32(0)
    if swiglu_bwd_tasks:
        routed_swiglu = _ceil_div_i32(minibatch_swiglu_tiles, Int32(CLUSTER_SIZE * SWIGLU_BWD_STAGES))
    routed_gate_up = minibatch_row_blocks * routed_hidden_blocks
    routed = routed_down + routed_swiglu + routed_gate_up
    replay_gate_up = minibatch_row_blocks * intermediate_blocks
    # A replayed minibatch's Gate and Up tiles only: its SwiGLU runs in the Down dgrad epilogues (both contexts), so
    # it has no task of its own (it had no-op tasks, each still a claim, a decode and a record).
    replay = Int32(2) * replay_gate_up
    wgrad_matrix = num_local_experts * routed_weight_tiles
    return (
        shared_down,
        shared_swiglu,
        shared_gate_up,
        shared,
        routed_down,
        routed_swiglu,
        routed_gate_up,
        routed,
        replay_gate_up,
        replay,
        weight_tiles,
        wgrad_matrix,
        Int32(3) * wgrad_matrix,
    )


class _PersistentMxfp8BwdMega(_Mxfp8BwdBase):
    """The MXFP8 backward: shared GEMM tasks from the base class, routed tasks on e4m3."""

    # The forward's routed SwiGLU stage, reused by the replay.
    _swiglu_stage = _PersistentMxfp8FwdMega._swiglu_stage
    # All of the backward's communication runs on the forward's stream loop (``_run_stream``, called once by
    # ``_backward_stream``, its one stream covering every macrobatch) with this class's hooks (_stream_decode / _stream_schedule_row / _stream_ready_lane0
    # / _stream_issue / _stream_arrival / _stream_process; a third queue, STREAM_PULL_X), and reuses the forward's
    # pull of one block row per lane and per-warp quantization of a pulled block.
    _run_stream = _comm_stream.run_stream
    _stream_block = _comm_stream.block_shape(STREAM_ROWS, STREAM_COLUMNS, 2)  # the quantization's 32 x 256 blocks
    _stream_pull = _PersistentMxfp8FwdMega._stream_pull
    _stream_quantize = _PersistentMxfp8FwdMega._stream_quantize
    # Form the pulled-block quantization store offsets in 32 bits before widening (same as the forward): with the
    # scheduler-warp task-record schedule (3a5a97be3), keeping 16 registers of 64-bit lane offsets live across the stream
    # loop pushed uniform-register usage in the comm path to 73/74 and doubled IMAD.X in the quantization inner loops;
    # True recovers -2.0..-2.5% comm-only and beats the pre-record baseline across all comm-SM counts.
    stream_lane_terms_in_32bit = True
    _quantize_hidden_tile = _PersistentMxfp8FwdMega._quantize_hidden_tile
    _store_hidden_bf16 = _PersistentMxfp8FwdMega._store_hidden_bf16
    # The routed Gate / Up context: BF16 here; e4m3 / scale pairs in _PersistentMxfp8BwdMegaE4m3Context,
    # whose kernel lists and scale list use the _BE4m3Context / _SE4m3Context positions.
    E4M3_CONTEXT = False
    SHARED_MXFP8 = False
    # The communication clusters claim compute tasks once their stream is done (_task_claim_device.first_claiming_role):
    # the backward's Wgrad outlasts the communication.
    COMM_CLUSTERS_CLAIM = True
    POSITIONS = (_B, _S)

    def __init__(
        self,
        *,
        is_clamped: bool,
        task_decode: TaskDecode,
        native_columnwise: bool = False,
        split_weights: bool = False,
        accumulate_wgrad: bool = False,
        bf16_main_grad: bool = False,
        split_main_grads: bool = False,
        is_situ: bool = False,
        has_shared: bool = True,
        has_tail: bool = False,
        recompute_forward_context: bool = False,
        recompute_shared_context: bool = False,
    ) -> None:
        super().__init__(is_clamped=is_clamped)
        # H or I has a 128-wide tail (size % 256 != 0): one more tile in every count over it.
        # Compile time because H and I are model parameters and the flag only selects whether the tail code is
        # generated: an aligned model runs loops without predicates or tail branches.  It doubles this kernel's
        # executors (one for every aligned shape, one for every shape with a tail) as one more entry of the
        # executor key, which a model keeps for its whole run.  The values of H and I stay runtime arguments:
        # nothing is specialised on a size.
        self.has_tail = bool(has_tail)
        # Macrobatch 0 is replayed like every later macrobatch instead of read from the forward's routed context
        # (x, Gate, Up, Hidden), which is then uninitialized scratch on entry.  What a previous occupant of a ring
        # slot decides (the retirement waits and counts) is unchanged: macrobatch 0 still has none.
        self.recompute_forward_context = bool(recompute_forward_context)
        # False for a routed-only layer, whose shared tensors are placeholders the kernel builds
        # atoms over and never touches -- there are no shared tasks.
        self.has_shared = bool(has_shared)
        # Recompute shared Gate / Up (and Hidden inline in SHARED_DOWN_DGRAD) inside this launch.
        self.recompute_shared_context = bool(recompute_shared_context)
        if self.recompute_shared_context and not (self.has_shared and self.recompute_forward_context):
            raise ValueError("recompute_shared_context requires has_shared=True and recompute_forward_context=True")
        self.shared_replay = gemm._Bf16Gemm() if (self.recompute_shared_context and not self.SHARED_MXFP8) else None
        # SiTU-GLU instead of SwiGLU: the replay's forward activation and both backward ones; the
        # betas are runtime arguments.  Never with a clamp.
        self.is_situ = bool(is_situ)
        if self.is_situ and self.is_clamped:
            raise ValueError("SiTU cannot be combined with swiglu_limit")
        # Task -> expert decode, a compile-time attribute as in the BF16 forward (contract TaskDecode).
        self.task_decode = TaskDecode(task_decode)
        # The two hiddens are runtime tensor extents, as in the BF16 backward: the shared chain (x_shared,
        # d_y_shared, d_x_shared, the shared Wgrads) works in x_shared's width, the routed chain -- the dY /
        # replayed-x dispatch rows and their quantized layouts, the dX rows pushed back, the routed GEMMs' K / N,
        # the routed Wgrad matrices -- in d_x_routed's (equal for an ordinary MoE, different for the latent MoE of
        # functional.backward_latent_layer).  One compiled kernel serves both.
        self.routed = mxgemm._Mxfp8Gemm()
        # The routed dgrads read the weights transposed.  MOK's own quantizer transposes the payload,
        # so that operand is K-major; TransformerEngine leaves its columnwise payload in the
        # parameter's [E, M, K] order, so the same operand is MN-major instead.  A second collective
        # supplies the MN-major B's shared-memory layout, MMA atom and TMA atoms; everything else
        # (the A/B ring, the transaction count, the scales) is shared.
        self.native_columnwise = bool(native_columnwise)
        # The routed experts are independent per-expert allocations instead of one grouped
        # parameter.  The dgrad then reads one expert's own matrix and scale, each named by a TMA
        # descriptor, instead of slicing an [E, ...] parameter's L mode -- ten operands,
        # SPLIT_ROWS.  Compile-time: it changes their rank.
        self.split_weights = bool(split_weights)
        # As in the BF16 backward: the weight gradients go straight into the caller's main_grad
        # (float32, or BF16 with bf16_main_grad; per-expert buffers with split_main_grads), which
        # already holds earlier microbatches, so every tile is additive and an expert without rows
        # is left alone.
        self.accumulate_wgrad = bool(accumulate_wgrad)
        self.bf16_main_grad = bool(bf16_main_grad)
        self.split_main_grads = bool(split_main_grads)
        if (self.bf16_main_grad or self.split_main_grads) and not self.accumulate_wgrad:
            raise ValueError("a main_grad destination only exists for fused accumulation")
        self.fp32_main_grad = self.accumulate_wgrad and not self.bf16_main_grad
        if self.fp32_main_grad:
            self.atb = gemm._Bf16GemmFp32D()
        self.routed_mn = mxgemm._Mxfp8Gemm() if self.native_columnwise else self.routed

    @cute.jit
    def _stream_decode(self, operands: list, task: Int32) -> tuple[Int32, Int32, Int32]:
        """``_run_stream``'s decode hook: stream task -> (queue, macrobatch, 32-row tile of the macrobatch), from
        ``_backward_stream_task``'s (queue, minibatch, tile of the minibatch)."""
        queue, generation, tile = _backward_stream_task(
            task,
            operands[_Bs.GENERATIONS],
            operands[_Bs.MINI_TILES],
            operands[_Bs.LAST_TILES],
            operands[_Bs.SAVED],
            operands[_Bs.LAG],
            operands[_Bs.RECIPROCAL_TILES],
            operands[_Bs.RECIPROCAL_2TILES],
            operands[_Bs.RECIPROCAL_3TILES],
            operands[_Bs.RECIPROCAL_MPM],
        )  # lag = mpm
        macro = _divide_u32(generation, operands[_Bs.MPM], operands[_Bs.RECIPROCAL_MPM])
        return queue, macro, (generation - macro * operands[_Bs.MPM]) * operands[_Bs.MINI_TILES] + tile

    @cute.jit
    def _stream_schedule_row(self, operands: list, macro: Int32, row: Int32) -> Int32:
        """``_run_stream``'s schedule-row hook: the macrobatch's first row plus ``row`` (macrobatch-local, which is
        the ring row)."""
        return macro * operands[_Bs.MACROBATCH_SIZE] + row

    @cute.jit
    def _stream_ready_lane0(self, operands: list, queue: Int32, macro: Int32, row: Int32) -> Int32:
        """``_run_stream``'s readiness hook, lane 0's answer whether a block waits for nothing more (the other
        lanes return 1): a dX push of minibatch g for g's Gate / Up dgrad epilogues (``d_x_routed_ready``); a pull of
        dY or x of g >= mpm for ring slot g % mpm, i.e. minibatch g - mpm, to retire -- its routed tasks
        (``routed_buffers_done``) and the Wgrad of every expert x macrobatch segment overlapping it
        (``wgrad_read_consumed``, the decoder metadata's overlapping experts x 3 x weight tiles) are done reading
        it; the earlier minibatches of the first macrobatch never wait."""
        ready = Int32(1)
        if cute.arch.lane_idx() == Int32(0):
            minibatch_size = operands[_Bs.MINIBATCH_SIZE]
            mini = _divide_u32(self._stream_schedule_row(operands, macro, row), minibatch_size, operands[_Bs.RECIPROCAL_MINI])
            if queue == Int32(STREAM_PUSH):
                mini_rows = cutlass.min(Int32(minibatch_size), operands[_Bs.NUM_TOKENS] - mini * minibatch_size)
                required = _ceil_div_i32(mini_rows, Int32(256)) * (operands[_Bs.HIDDEN_BLOCKS] * Int32(2))
                if cute.arch.load(operands[_Bs.D_X_ROUTED_READY].iterator + mini, Int32, sem="acquire", scope="gpu") < required:
                    ready = Int32(0)
            elif mini >= operands[_Bs.MPM]:
                previous = mini - operands[_Bs.MPM]
                if (
                    cute.arch.load(operands[_Bs.ROUTED_BUFFERS_DONE].iterator + previous, Int32, sem="acquire", scope="gpu")
                    < operands[_Bs.SLOT_ROUTED_REQUIRED]
                ):
                    ready = Int32(0)
                else:
                    # Every Wgrad segment overlapping the slot's minibatch: one per expert its rows overlap.
                    offsets = operands[_Bs.MINIBATCH_EXPERT_OFFSETS]
                    experts = Int32(offsets[previous + Int32(1)]) - Int32(offsets[previous])
                    if (
                        cute.arch.load(operands[_Bs.WGRAD_READ_CONSUMED].iterator + previous, Int32, sem="acquire", scope="gpu")
                        < experts * operands[_Bs.WGRAD_PER_EXPERT]
                    ):
                        ready = Int32(0)
        return ready

    @cute.jit
    def _stream_issue(
        self, operands: list, queue: Int32, row: Int32, column_tile: Int32, buffer: cute.Pointer, mbarrier: cute.Pointer, lane: Int32, peer: Int32, route: Int32
    ) -> Float32:
        """``_run_stream``'s issue hook: a block into ``buffer`` on ``mbarrier`` (STREAM_ROWS arrivals per phase)
        with the lane's schedule entries (``peer``, ``route`` of the block's row ``lane``) already read.  A pull is
        the forward's (``_stream_pull``: one bulk copy of the peer's row ``route / topk`` per lane, a padding lane
        zero-filling its row) from the peer's dY buffer (STREAM_PULL) or x buffer (STREAM_PULL_X).  A push: the
        local dX row ``row + lane`` (``row`` macrobatch-local) by one bulk copy per valid lane; a padding lane
        arrives with no bytes.  Column block 0 of a dY pull
        starts the route's 4 B peer load here, before the row's bulk copy, and returns it as the block's carry (an exact
        zero for a padding row), as the BF16 backward's issue hook: ``_stream_process`` consumes it once the block
        landed, so the load overlaps the block's copy instead of stalling the warp here."""
        hidden_size = operands[_Bs.HIDDEN_SIZE]
        score = Float32(0.0)  # the carry: the row's router weight (an exact zero for a padding row or no copy)
        if queue == Int32(STREAM_PUSH):
            _comm_stream.load_local_row(buffer, mbarrier, lane, operands[_Bs.D_X_ROUTED].iterator.toint(), row, column_tile, peer, hidden_size, self.has_tail)
        else:
            peer_buffer = Int64(0)  # a padding lane's (peer -1) is never read
            if peer >= Int32(0):
                if queue == Int32(STREAM_PULL):
                    peer_buffer = Int64(operands[_Bs.D_Y_PEER_TABLE][peer])
                    score = _comm_stream.load_router_weight(column_tile, operands[_Bs.ROUTER_PEER_TABLE], peer, route)
                else:
                    peer_buffer = Int64(operands[_Bs.X_PEER_TABLE][peer])
            # A padding lane's route is -1, outside _divide_u32's domain; its quotient is unused.
            self._stream_pull(
                buffer, mbarrier, lane, column_tile, peer, _divide_u32(route, operands[_Bs.TOPK], operands[_Bs.RECIPROCAL_TOPK]), hidden_size, peer_buffer
            )
        return score

    @cute.jit
    def _stream_arrival(self, operands: list, queue: Int32, macro: Int32, row: Int32) -> Int64:
        """``_run_stream``'s arrival-word hook: ``d_y_routed_ready[minibatch]`` (dY pull),
        ``replayed_x_routed_ready[minibatch]`` (x pull), ``reverse_dispatch_done[minibatch]`` for a push whose ring
        slot a later minibatch reuses (0 otherwise: nobody waits)."""
        minibatch_size = operands[_Bs.MINIBATCH_SIZE]
        schedule_row = self._stream_schedule_row(operands, macro, row)
        mini = _divide_u32(schedule_row, minibatch_size, operands[_Bs.RECIPROCAL_MINI])
        address = Int64(0)
        if queue == Int32(STREAM_PUSH):
            if mini * minibatch_size + operands[_Bs.MACROBATCH_SIZE] < operands[_Bs.NUM_TOKENS]:
                address = (operands[_Bs.REVERSE_DISPATCH_DONE].iterator + mini).toint()
        elif queue == Int32(STREAM_PULL):
            address = (operands[_Bs.D_Y_ROUTED_READY].iterator + mini).toint()
        else:
            address = (operands[_Bs.REPLAYED_X_ROUTED_READY].iterator + mini).toint()
        return address

    @cute.jit
    def _stream_drain(self, operands: list, queue: Int32) -> None:
        """``_run_stream``'s drain hook, before pending arrivals are released: nothing to complete (a pull block's
        quantized output is plain stores, fenced by the loop; a push block's buffer was read before it was counted)."""
        pass

    @cute.jit
    def _stream_process(
        self,
        operands: list,
        queue: Int32,
        macro: Int32,
        row: Int32,
        column: Int32,
        buffer: cute.Pointer,
        lane: Int32,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        carry: Float32,
    ) -> None:
        """``_run_stream``'s process hook, the block's bytes landed in ``buffer``.  A dY pull block that brings its
        rows' router weights stores the one its issue loaded (``carry``) into ``router_weights[row + lane]`` (the ring
        row, per row: the next block's copy never overwrites one still in use; rewritten only once its slot retired,
        after the Down dgrad that read it), released with the block's arrival on ``d_y_routed_ready``, which the routed
        Down dgrad epilogue waits for.  A push block: one bulk store per
        lane to the peer's dX row ``route`` (column block 0 also sums the row's router-weight partials into the
        peer's d_router entry), the buffer free after ``wait_group read``.  A dY pull block: with the e4m3 context the
        lane's row scaled in place by its router weight (``bf16(x * w)``), then the forward's per-warp quantization
        (``_stream_quantize``, direct global stores into the dY tiles).  An x pull block: the quantization alone,
        into the replayed-x tiles."""
        hidden_size = operands[_Bs.HIDDEN_SIZE]
        macrobatch_size = operands[_Bs.MACROBATCH_SIZE]
        if queue == Int32(STREAM_PUSH):
            schedule_row = self._stream_schedule_row(operands, macro, row) + lane
            peer = schedule_peer_rank[schedule_row]
            if peer >= Int32(0):
                route = schedule_peer_token_idx[schedule_row]
                _comm_stream.store_row(
                    buffer,
                    lane,
                    _peer_address(operands[_Bs.D_X_PEER_TABLE], peer) + Int64(route) * Int64(hidden_size) * Int64(2),
                    column,
                    hidden_size,
                    self.has_tail,
                )
                if column == Int32(0):
                    d_router_partials = operands[_Bs.D_ROUTER_PARTIALS]
                    d_router = Float32(0.0)
                    for partial in cutlass.range(operands[_Bs.SWIGLU_COLUMNS]):
                        d_router = d_router + Float32(d_router_partials[row + lane, partial])
                    _store_peer_float(operands[_Bs.D_ROUTER_PEER_TABLE], peer, route, d_router)
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        else:
            if queue == Int32(STREAM_PULL):
                _comm_stream.store_router_weight(column, operands[_Bs.ROUTER_WEIGHTS], row + lane, carry)
                # The BF16 context applies the router weight after the dgrad GEMM (the routed SwiGLU backward): its
                # dY is quantized unscaled.  The e4m3 context keeps CUDA's placement, dY scaled here.
                if cutlass.const_expr(self.E4M3_CONTEXT):
                    # The lane's row times its router weight, in place (rounded to BF16: bf16(x * w)); the 16 B
                    # chunks staggered by lane so the 512 B row stride stays conflict-free.  Eight chunks are
                    # loaded before any of them is scaled and stored: the shared-memory accessors are ordered
                    # asm, so a load-scale-store chain per chunk would serialize on the load latency.
                    weight = carry
                    row_address = buffer.toint() + lane * Int32(STREAM_COLUMNS * 2)
                    for batch in cutlass.range_constexpr(STREAM_COLUMNS * 2 // 16 // 8):
                        loaded = []
                        for j in cutlass.range_constexpr(8):
                            chunk = (Int32(batch * 8 + j) + lane) & Int32(STREAM_COLUMNS * 2 // 16 - 1)
                            loaded.append(_load_shared_v4(row_address + chunk * Int32(16)))
                        for j in cutlass.range_constexpr(8):
                            chunk = (Int32(batch * 8 + j) + lane) & Int32(STREAM_COLUMNS * 2 // 16 - 1)
                            scaled = [
                                cvt_bf16x2((w_ << Uint32(16)).bitcast(Float32) * weight, (w_ & Uint32(0xFFFF0000)).bitcast(Float32) * weight)
                                for w_ in loaded[j]
                            ]
                            _store_shared_v4_words(row_address + chunk * Int32(16), scaled)
                    # Generic stores into a buffer the warp's next issue refills by bulk copy (async proxy): the
                    # proxy fence the zero-filled rows get (_stream_pull).
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                if cutlass.const_expr(self.has_tail):
                    # One branch per block, the same for the whole warp: the last column block of a hidden with
                    # a 128-wide tail quantizes its 128 columns, every full block all STREAM_COLUMNS (as the
                    # forward's stream, and for the x pull below).
                    if (column + Int32(1)) * Int32(STREAM_COLUMNS) > hidden_size:
                        self._stream_quantize(
                            buffer,
                            lane,
                            row // Int32(STREAM_ROWS),
                            column,
                            hidden_size,
                            macrobatch_size,
                            [operands[_Bs.D_Y_BASE], operands[_Bs.D_Y_T_BASE], operands[_Bs.D_Y_SC_BASE], operands[_Bs.D_Y_SC_T_BASE]],
                            tail=True,
                        )
                    else:
                        self._stream_quantize(
                            buffer,
                            lane,
                            row // Int32(STREAM_ROWS),
                            column,
                            hidden_size,
                            macrobatch_size,
                            [operands[_Bs.D_Y_BASE], operands[_Bs.D_Y_T_BASE], operands[_Bs.D_Y_SC_BASE], operands[_Bs.D_Y_SC_T_BASE]],
                        )
                else:
                    self._stream_quantize(
                        buffer,
                        lane,
                        row // Int32(STREAM_ROWS),
                        column,
                        hidden_size,
                        macrobatch_size,
                        [operands[_Bs.D_Y_BASE], operands[_Bs.D_Y_T_BASE], operands[_Bs.D_Y_SC_BASE], operands[_Bs.D_Y_SC_T_BASE]],
                    )
            else:
                if cutlass.const_expr(self.has_tail):
                    if (column + Int32(1)) * Int32(STREAM_COLUMNS) > hidden_size:
                        self._stream_quantize(
                            buffer,
                            lane,
                            row // Int32(STREAM_ROWS),
                            column,
                            hidden_size,
                            macrobatch_size,
                            [operands[_Bs.X_BASE], operands[_Bs.X_T_BASE], operands[_Bs.X_SC_BASE], operands[_Bs.X_SC_T_BASE]],
                            tail=True,
                        )
                    else:
                        self._stream_quantize(
                            buffer,
                            lane,
                            row // Int32(STREAM_ROWS),
                            column,
                            hidden_size,
                            macrobatch_size,
                            [operands[_Bs.X_BASE], operands[_Bs.X_T_BASE], operands[_Bs.X_SC_BASE], operands[_Bs.X_SC_T_BASE]],
                        )
                else:
                    self._stream_quantize(
                        buffer,
                        lane,
                        row // Int32(STREAM_ROWS),
                        column,
                        hidden_size,
                        macrobatch_size,
                        [operands[_Bs.X_BASE], operands[_Bs.X_T_BASE], operands[_Bs.X_SC_BASE], operands[_Bs.X_SC_T_BASE]],
                    )

    @cute.jit
    def _backward_stream(
        self,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        d_y_routed_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        reverse_dispatch_done: cute.Tensor,
        router_weights: cute.Tensor,
        d_x_routed: cute.Tensor,
        d_router_partials: cute.Tensor,
        d_y_peer_table: cute.Tensor,
        x_peer_table: cute.Tensor,
        d_x_peer_table: cute.Tensor,
        router_peer_table: cute.Tensor,
        d_router_peer_table: cute.Tensor,
        arena: cute.Pointer,
        stream_mbarriers: cute.Pointer,
        num_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        topk: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        d_y_bases: list,
        x_bases: list,
        slot_routed_required: Int32,
        wgrad_per_expert: Int32,
        minibatch_expert_offsets: cute.Tensor,
    ) -> None:
        """The backward's communication -- the reverse-combine of dY, the replay dispatch of x for every replayed
        minibatch, and the reverse-dispatch of dX (with the router-weight gradient) -- as one stream over every
        minibatch (``_backward_stream_task``) on the forward's stream loop (``_run_stream``) with the backward's hooks.

        The routed buffers are a ring of mpm = macrobatch / minibatch minibatch slots (macrobatch-local rows):
        minibatch g pulls into slot g % mpm once minibatch g - mpm has retired it (``_stream_ready_lane0``:
        ``slot_routed_required`` = CLUSTER_SIZE x the routed tasks of a minibatch on ``routed_buffers_done``,
        ``wgrad_per_expert`` = 3 x weight tiles per expert overlapping it, from ``minibatch_expert_offsets``, on
        ``wgrad_read_consumed``), so the pulls of the next macrobatch overlap the Wgrad of the previous one.  A dY pull
        block arrives on ``d_y_routed_ready[minibatch]``, an x pull block on ``replayed_x_routed_ready[minibatch]``, a
        push block on ``reverse_dispatch_done[minibatch]`` while a later minibatch reuses the slot (the Gate / Up dgrad
        and the SwiGLU backward of g + mpm overwrite the dX rows and router partials the push read).  The stream's
        head is the last extra word of ``d_y_routed_ready`` (zero at launch)."""
        generations = _ceil_div_i32(num_tokens, Int32(minibatch_size))
        mpm = Int32(macrobatch_size) // Int32(minibatch_size)
        mini_tiles = Int32(minibatch_size) // Int32(STREAM_ROWS)
        # num_tokens and the minibatch are multiples of STREAM_ROWS (the schedule pads every expert to 256 rows, the
        # minibatch is a multiple of 256), so the floors here and the consumers' ceils agree.
        last_tiles = (num_tokens - (generations - Int32(1)) * Int32(minibatch_size)) // Int32(STREAM_ROWS)
        saved = cutlass.min(mpm, generations)  # the first macrobatch's minibatches: x is the forward's
        saved_rows = cutlass.min(num_tokens, Int32(macrobatch_size))
        if cutlass.const_expr(self.recompute_forward_context):
            saved = Int32(0)
            saved_rows = Int32(0)
        lag = mpm  # the pushes of g ride in the step of g + mpm; _stream_decode passes RECIPROCAL_MPM as lag's
        tiles = num_tokens // Int32(STREAM_ROWS)
        tasks = Int32(2) * tiles + (num_tokens - saved_rows) // Int32(STREAM_ROWS)  # dY pulls, pushes, x pulls
        column_blocks = _ceil_div_i32(hidden_size, Int32(STREAM_COLUMNS))
        head = cute.make_ptr(Int32, (d_y_routed_ready.iterator + (d_y_routed_ready.shape[0] - Int32(1))).toint(), cute.AddressSpace.gmem, assumed_align=4)
        operands = [None] * _Bs.COUNT  # the hooks' operands, by position
        operands[_Bs.D_Y_ROUTED_READY] = d_y_routed_ready
        operands[_Bs.REPLAYED_X_ROUTED_READY] = replayed_x_routed_ready
        operands[_Bs.D_X_ROUTED_READY] = d_x_routed_ready
        operands[_Bs.ROUTER_WEIGHTS] = router_weights
        operands[_Bs.D_X_ROUTED] = d_x_routed
        operands[_Bs.D_ROUTER_PARTIALS] = d_router_partials
        operands[_Bs.D_Y_PEER_TABLE] = d_y_peer_table
        operands[_Bs.X_PEER_TABLE] = x_peer_table
        operands[_Bs.D_X_PEER_TABLE] = d_x_peer_table
        operands[_Bs.D_ROUTER_PEER_TABLE] = d_router_peer_table
        operands[_Bs.ROUTER_PEER_TABLE] = router_peer_table
        operands[_Bs.D_Y_BASE], operands[_Bs.D_Y_T_BASE], operands[_Bs.D_Y_SC_BASE], operands[_Bs.D_Y_SC_T_BASE] = d_y_bases
        operands[_Bs.X_BASE], operands[_Bs.X_T_BASE], operands[_Bs.X_SC_BASE], operands[_Bs.X_SC_T_BASE] = x_bases
        operands[_Bs.NUM_TOKENS] = num_tokens
        operands[_Bs.HIDDEN_SIZE] = hidden_size
        operands[_Bs.TOPK] = topk
        operands[_Bs.MACROBATCH_SIZE] = macrobatch_size
        operands[_Bs.MINIBATCH_SIZE] = minibatch_size
        operands[_Bs.GENERATIONS] = generations
        operands[_Bs.MINI_TILES] = mini_tiles
        operands[_Bs.LAST_TILES] = last_tiles
        operands[_Bs.SAVED] = saved
        operands[_Bs.LAG] = lag
        operands[_Bs.RECIPROCAL_MINI] = _reciprocal_u32(minibatch_size)
        operands[_Bs.RECIPROCAL_TOPK] = _reciprocal_u32(topk)
        operands[_Bs.HIDDEN_BLOCKS] = _tile_blocks(hidden_size, self.has_tail)  # a dX push waits for an H tail tile too
        operands[_Bs.SWIGLU_COLUMNS] = intermediate_size // Int32(128)
        operands[_Bs.MPM] = mpm
        operands[_Bs.RECIPROCAL_MPM] = _reciprocal_u32(mpm)
        operands[_Bs.RECIPROCAL_TILES] = _reciprocal_u32(mini_tiles)
        operands[_Bs.RECIPROCAL_2TILES] = _reciprocal_u32(Int32(2) * mini_tiles)
        operands[_Bs.RECIPROCAL_3TILES] = _reciprocal_u32(Int32(3) * mini_tiles)
        operands[_Bs.ROUTED_BUFFERS_DONE] = routed_buffers_done
        operands[_Bs.WGRAD_READ_CONSUMED] = wgrad_read_consumed
        operands[_Bs.REVERSE_DISPATCH_DONE] = reverse_dispatch_done
        operands[_Bs.SLOT_ROUTED_REQUIRED] = slot_routed_required
        operands[_Bs.WGRAD_PER_EXPERT] = wgrad_per_expert
        operands[_Bs.MINIBATCH_EXPERT_OFFSETS] = minibatch_expert_offsets
        assert all(operand is not None for operand in operands)
        self._run_stream(operands, schedule_peer_rank, schedule_peer_token_idx, head, arena, stream_mbarriers, tasks, column_blocks, Int32(0))

    @cute.jit
    def _run_mxfp8_comm_prefix(
        self,
        x_peer_table: cute.Tensor,
        d_y_peer_table: cute.Tensor,
        d_x_peer_table: cute.Tensor,
        router_peer_table: cute.Tensor,
        d_router_peer_table: cute.Tensor,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        num_tokens: Int32,
        router_weights: cute.Tensor,
        d_x_routed: cute.Tensor,
        d_router_partials: cute.Tensor,
        d_y_routed_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        reverse_dispatch_done: cute.Tensor,
        minibatch_expert_offsets: cute.Tensor,
        arena: cute.Pointer,
        stream_mbarriers: cute.Pointer,
        d_y_quant: list,
        x_quant: list,
        num_local_tokens: Int32,
        shared_hidden_size: Int32,
        routed_hidden_size: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        topk: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
    ) -> None:
        """The communication CTAs' branch of the kernel: the backward's one stream (``_backward_stream``: the
        reverse-combine of dY, the replay dispatch of x and the reverse-dispatch of dX).  Every row moved here is a
        routed-chain row (``routed_hidden_size`` columns); ``shared_hidden_size`` only sizes the shared task counts.
        ``d_y_quant`` / ``x_quant``: the plain row-major e4m3 outputs (normal, transposed) and the two scale tensors
        of dY / of the replayed x."""
        _, _, _, _, _, _, _, routed, _, _, _, _, _ = _task_counts(
            num_local_tokens,
            shared_hidden_size,
            routed_hidden_size,
            intermediate_size,
            num_local_experts,
            minibatch_size,
            self.has_shared,
            self.has_tail,
            False,
        )
        wgrad_per_expert = Int32(3) * (_tile_blocks(intermediate_size, self.has_tail) * _tile_blocks(routed_hidden_size, self.has_tail))
        _comm_stream.init_stream_mbarriers(stream_mbarriers, STREAM_WARPS * STREAM_BUFFERS)
        # The first dY block copies the tile's router weights. The same warp processes all later columns,
        # and the dY arrivals publish the weights to the Down dgrad epilogue.
        # A ring slot retires when its minibatch's routed tasks (CLUSTER_SIZE arrivals each) and the Wgrad of every
        # segment overlapping it (the leader CTA's arrival each) are done with it.
        self._backward_stream(
            schedule_peer_rank,
            schedule_peer_token_idx,
            d_y_routed_ready,
            replayed_x_routed_ready,
            d_x_routed_ready,
            routed_buffers_done,
            wgrad_read_consumed,
            reverse_dispatch_done,
            router_weights,
            d_x_routed,
            d_router_partials,
            d_y_peer_table,
            x_peer_table,
            d_x_peer_table,
            router_peer_table,
            d_router_peer_table,
            arena,
            stream_mbarriers,
            num_tokens,
            routed_hidden_size,
            intermediate_size,
            topk,
            macrobatch_size,
            minibatch_size,
            [tensor.iterator.toint() for tensor in d_y_quant],
            [tensor.iterator.toint() for tensor in x_quant],
            Int32(CLUSTER_SIZE) * routed,
            wgrad_per_expert,
            minibatch_expert_offsets,
        )

    @cute.jit
    def _true_clusters(
        self,
        comm_clusters: Int32,
        num_tokens: Int32,
        num_local_tokens: Int32,
        shared_hidden_size: Int32,
        routed_hidden_size: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        completed_segments: cute.Tensor,
    ) -> Int32:
        """The clusters that have work for the actual token count (comm + shared + every minibatch's routed and
        replay tasks + the Wgrad of every expert x macrobatch segment: ``_task_stream.stream_total_tasks``); the launch
        grid is sized for the schedule's capacity.  ``completed_segments``: the decoder metadata's per-minibatch
        segment prefix."""
        table = self._task_table(
            num_tokens, num_local_tokens, shared_hidden_size, routed_hidden_size, intermediate_size, num_local_experts, macrobatch_size, minibatch_size
        )
        spec = self._stream_spec()
        counts = self._stream_counts(*table)
        shape = _task_stream.stream_shape(spec, counts, num_tokens, Int32(macrobatch_size), Int32(minibatch_size), table[11], num_local_experts)
        return comm_clusters + _task_stream.stream_total_tasks(spec, counts, shape, completed_segments)

    @cute.jit
    def _task_table(
        self,
        num_tokens: Int32,
        num_local_tokens: Int32,
        shared_hidden_size: Int32,
        routed_hidden_size: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
    ):
        """The per-launch constants of the task table, computed once per CTA before the task loop: the task counts
        of ``_task_counts``, the routed weight tiles of one Wgrad matrix (per segment), the minibatches per
        macrobatch, the saved minibatches (the first macrobatch's, whose x / Gate / Up are the forward's; none
        with ``recompute_forward_context``), the minibatches, the last macrobatch's first one and the experts."""
        shared_down, shared_swiglu, _, shared, routed_down, routed_swiglu, _, routed, replay_gate_up, replay, weight_tiles, _, _ = _task_counts(
            num_local_tokens,
            shared_hidden_size,
            routed_hidden_size,
            intermediate_size,
            num_local_experts,
            minibatch_size,
            self.has_shared,
            self.has_tail,
            False,
            self.recompute_shared_context,
        )
        routed_weight_tiles = _tile_blocks(intermediate_size, self.has_tail) * _tile_blocks(routed_hidden_size, self.has_tail)
        minibatches_per_macrobatch = macrobatch_size // minibatch_size
        minibatches = _ceil_div_i32(num_tokens, Int32(minibatch_size))
        saved = cutlass.min(minibatches, minibatches_per_macrobatch)
        if cutlass.const_expr(self.recompute_forward_context):
            saved = Int32(0)
        last_first = cutlass.max(minibatches - Int32(1), Int32(0)) // minibatches_per_macrobatch * minibatches_per_macrobatch
        return (
            shared_down,
            shared_swiglu,
            shared,
            routed_down,
            routed_swiglu,
            routed,
            replay_gate_up,
            replay,
            weight_tiles,
            routed_weight_tiles,
            minibatches_per_macrobatch,
            saved,
            minibatches,
            last_first,
            num_local_experts,
        )

    def _stream_spec(self) -> StreamSpec:
        """The compute task stream (task_stream_spec; the BF16 backward's spec has the same structure): the shared
        tasks (Down dgrad, SwiGLU-backward with the e4m3 context, Gate+Up dgrad, the three Wgrad grids); then per
        minibatch its replay (Gate, Up, SwiGLU; from minibatch ``saved`` on), its routed backward (Down dgrad,
        SwiGLU-backward with the e4m3 context, Gate+Up dgrad) and the Wgrad of the expert x macrobatch segments
        scheduled there (Down tiles of every segment, then Gate and Up tile t next to each other); one macrobatch
        without replay or SwiGLU tasks runs Down(g + 1) ahead of Gate+Up(g)."""
        return StreamSpec(
            prefix=(
                *((Section(REPLAY_SHARED_GATE, "shared_replay"), Section(REPLAY_SHARED_UP, "shared_replay")) if self.recompute_shared_context else ()),
                Section(SHARED_DOWN_DGRAD, "shared_down"),
                Section(SHARED_SWIGLU_BWD, "shared_swiglu"),
                Section(SHARED_GATE_UP_DGRAD, "shared_gate_up"),
                Section(SHARED_WGRAD_DOWN, "shared_weight"),
                Section(SHARED_WGRAD_GATE, "shared_weight"),
                Section(SHARED_WGRAD_UP, "shared_weight"),
            ),
            generation=(
                Section(REPLAY_GATE, "replay_gate_up", replayed_only=True, cursor=_REPLAY_GATE_CURSOR),
                Section(REPLAY_UP, "replay_gate_up", replayed_only=True, cursor=_REPLAY_UP_CURSOR),
                Section(ROUTED_DOWN_DGRAD, "routed_down", cursor=_DOWN_DGRAD_CURSOR),
                Section(ROUTED_SWIGLU_BWD, "routed_swiglu"),
                Section(ROUTED_GATE_UP_DGRAD, "routed_gate_up", cursor=_GATE_UP_DGRAD_CURSOR),
                Section(ROUTED_WGRAD_DOWN, "routed_weight", per_segment=True, cursor=_WGRAD_DOWN_CURSOR),
                Section(ROUTED_WGRAD_GATE, "routed_weight_pairs", per_segment=True, paired=True, cursor=_WGRAD_GATE_UP_CURSOR),
            ),
            down_ahead=(ROUTED_DOWN_DGRAD, ROUTED_GATE_UP_DGRAD),
        )

    @cute.jit
    def _stream_counts(
        self,
        shared_down: Int32,
        shared_swiglu: Int32,
        shared: Int32,
        routed_down: Int32,
        routed_swiglu: Int32,
        routed: Int32,
        replay_gate_up: Int32,
        replay: Int32,
        weight_tiles: Int32,
        routed_weight_tiles: Int32,
        minibatches_per_macrobatch: Int32,
        saved: Int32,
        minibatches: Int32,
        last_first: Int32,
        experts: Int32,
    ):
        """``_task_table``'s constants as the stream's section counts (``_stream_spec().count_names`` order)."""
        shared_weight = weight_tiles
        if cutlass.const_expr(not self.has_shared):
            shared_weight = Int32(0)
        shared_down_factor = Int32(3) if cutlass.const_expr(self.recompute_shared_context) else Int32(1)
        count = dict(
            shared_replay=shared_down,
            shared_down=shared_down,
            shared_swiglu=shared_swiglu,
            shared_gate_up=shared - shared_down_factor * shared_down - shared_swiglu - Int32(3) * shared_weight,
            shared_weight=shared_weight,
            replay_gate_up=replay_gate_up,
            routed_down=routed_down,
            routed_swiglu=routed_swiglu,
            routed_gate_up=routed - routed_down - routed_swiglu,
            routed_weight=routed_weight_tiles,
            routed_weight_pairs=Int32(2) * routed_weight_tiles,
        )
        return tuple(count[name] for name in self._stream_spec().count_names)

    @cute.jit
    def _routed_gemm_geometry(
        self,
        kind: Int32,
        macro: Int32,
        generation: Int32,
        local: Int32,
        num_tokens: Int32,
        tokens_per_expert: cute.Tensor,
        valid_tokens_per_expert: cute.Tensor,
        cursor_bank: cute.Tensor,
        expert_table,
        hidden_size: Int32,
        intermediate_size: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        segment_base: Int32,
        segment_experts: cute.Tensor,
        reads_metadata: Int32,
    ):
        """``(valid, expert, row, column, k_start, k_end, first, expert_begin, expert_end, padded_end)`` of a routed
        GEMM task (the last three: a Wgrad's expert K bounds, for its segment order in the epilogue,
        ``_wgrad_segment``, and the padded end of its rows, for its ring-slot retirement).

        Whole warp (the scheduler warp).  Every lookup moves the expert cursor of the task's section in
        ``cursor_bank`` (_task_stream).  Replay / dgrad tasks: the minibatch's row blocks
        that fall in each expert, in order, each a swizzled (row, column) grid (_task_stream.routed_tile); ``row``
        is macrobatch-local.  Wgrad: ``local`` = segment lane x (row_blocks x col_blocks), the segment
        ``segment_base`` + lane of the decoder metadata (``segment_experts`` names its expert when the stream reads
        the metadata, ``reads_metadata`` = ``_task_stream.stream_reads_metadata``; otherwise the lane is the expert);
        K is the expert's
        token rows inside this macrobatch (the expert's rows from _task_stream.expert_cursor_find) -- the padded
        range, cut at the expert's valid end (its valid token count, rounded up to the K tile: whole K tiles of
        zero padding rows; a non-empty expert keeps at least one tile); the first macrobatch an expert appears in
        stores, later ones accumulate in macrobatch order.
        """
        intermediate_blocks = _tile_blocks(intermediate_size, self.has_tail)
        hidden_blocks = _tile_blocks(hidden_size, self.has_tail)
        valid = Int32(0)
        expert = Int32(-1)
        row = Int32(0)
        column = Int32(0)
        k_start = Int32(0)
        k_end = Int32(0)
        first = Int32(0)
        wgrad_begin = Int32(0)
        wgrad_end = Int32(0)
        padded_end = Int32(0)
        if kind >= Int32(ROUTED_WGRAD_DOWN):
            # Wgrad-down: M = hidden, N = intermediate; Wgrad-gate / -up: M = intermediate, N = hidden.
            row_blocks = intermediate_blocks
            col_blocks = hidden_blocks
            if kind == Int32(ROUTED_WGRAD_DOWN):
                row_blocks = hidden_blocks
                col_blocks = intermediate_blocks
            lane = local // (row_blocks * col_blocks)
            # The decoder metadata names the segment's expert when the stream reads it; otherwise (one macrobatch
            # without replay) every expert is one segment and the lane is the expert.
            expert = lane
            if reads_metadata != Int32(0):
                expert = Int32(segment_experts[segment_base + lane])
            slot = _task_stream.stream_cursor_slot(self._stream_spec(), kind)
            cursor_expert, cursor_begin, cursor_rows, cursor_valid = _task_stream.cursor_pick(cursor_bank, slot)
            cursor_expert, cursor_begin, cursor_rows, cursor_valid = _task_stream.expert_cursor_find(
                cursor_expert, cursor_begin, cursor_rows, cursor_valid, expert, tokens_per_expert, valid_tokens_per_expert, MLP_TILE_M, expert_table
            )
            if cursor_rows > Int32(0):
                # An empty expert's segment (no routed row: its zero dW) leaves the cursor where it was, so the
                # section's segment experts it sees only grow (_task_stream.expert_cursor_find).
                _task_stream.cursor_store(cursor_bank, slot, cursor_expert, cursor_begin, cursor_rows, cursor_valid)
            expert_begin = cursor_begin * Int32(MLP_TILE_M)
            expert_end = expert_begin + cursor_rows * Int32(MLP_TILE_M)
            padded_end = expert_end
            # The K range ends at the expert's last valid row rounded up to the K tile.  The padding rows skipped
            # are dispatch-zeroed, so the sum differs from the padded range's only on signed zero (a -0 partial
            # sum stays -0 where the +0 tiles would turn it into +0).  The min keeps one K tile for a non-empty
            # expert; the round-up already guarantees it (defensive).
            valid_end = (expert_begin + cursor_valid + Int32(FP8_K_TILE - 1)) // Int32(FP8_K_TILE) * Int32(FP8_K_TILE)
            expert_end = cutlass.max(valid_end, cutlass.min(expert_begin + Int32(FP8_K_TILE), expert_end))
            k_start = cutlass.max(expert_begin, macro * Int32(macrobatch_size))
            k_end = cutlass.min(expert_end, cutlass.min((macro + Int32(1)) * Int32(macrobatch_size), num_tokens))
            first = Int32(k_start == expert_begin)
            wgrad_begin = expert_begin
            wgrad_end = expert_end
            if k_start < k_end:
                valid = Int32(1)
                tile_row, tile_column = swizzled_tile(row_blocks, col_blocks, local - lane * (row_blocks * col_blocks))
                row = tile_row
                column = tile_column
        else:
            col_blocks = intermediate_blocks
            if kind == Int32(ROUTED_GATE_UP_DGRAD):
                col_blocks = hidden_blocks
            mini_rows = Int32(minibatch_size // MLP_TILE_M)
            slot = _task_stream.stream_cursor_slot(self._stream_spec(), kind)
            cursor_expert, cursor_begin, cursor_rows, cursor_valid = _task_stream.cursor_pick(cursor_bank, slot)
            owned, owner, row_block, tile_column, _, _, cursor_expert, cursor_begin, cursor_rows, cursor_valid = _task_stream.routed_tile(
                cursor_expert,
                cursor_begin,
                cursor_rows,
                cursor_valid,
                generation * mini_rows,
                mini_rows,
                col_blocks,
                local,
                tokens_per_expert,
                None,
                MLP_TILE_M,
                expert_table,
            )
            _task_stream.cursor_store(cursor_bank, slot, cursor_expert, cursor_begin, cursor_rows, cursor_valid)
            if owned != Int32(0):
                valid = Int32(1)
                expert = owner
                row = row_block - macro * Int32(macrobatch_size // MLP_TILE_M)
                column = tile_column
        return valid, expert, row, column, k_start, k_end, first, wgrad_begin, wgrad_end, padded_end

    @cute.jit
    def _wait_routed_wgrad_inputs(
        self,
        kind: Int32,
        macro: Int32,
        k_start: Int32,
        k_end: Int32,
        num_tokens: Int32,
        d_y_routed_ready: cute.Tensor,
        d_gate_up_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        replayed_hidden_ready: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        num_local_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        minibatch_size: Int32,
    ) -> None:
        """Whole warp (the scheduler warp, before it publishes a routed Wgrad record): wait for every operand of the task's K
        range ``k_start`` .. ``k_end`` (global token rows) -- with the BF16 context, as the BF16 backward: every row
        block's Down dgrad epilogues (the fused SwiGLU backward: d_gate, d_up and w * Hidden, ``d_gate_up_ready``),
        and dY's minibatches (Wgrad-down) or, in a replayed macrobatch, the replayed x's (Wgrad-gate / -up); with the
        e4m3 context, Wgrad-down: dY's minibatches and the replayed Hidden's row blocks in a replayed macrobatch,
        Wgrad-gate / -up: the minibatches' SwiGLU-backward words and, in a replayed macrobatch, the replayed x.  With
        ``recompute_forward_context`` macrobatch 0 is a replayed macrobatch.  Lane l polls row blocks / minibatches
        first + l, first + l + 32, ... (relaxed); every lane then fences (acquire) and the warp barrier orders the
        fences before the record's release (the BF16 backward's _wait_routed_wgrad_inputs).  Done one task ahead of
        the producer warps instead of an elected poll + acquire fence on both of them before every K tile that entered
        a row block or a minibatch (reducing idle spin time in routed Wgrad tasks)."""
        swiglu_columns = intermediate_size // Int32(SWIGLU_TILE)
        lane = cute.arch.lane_idx()
        row_block = k_start // Int32(MLP_TILE_M) + lane
        wait_d_gate_up = Int32(1)
        if cutlass.const_expr(self.E4M3_CONTEXT):
            if kind == Int32(ROUTED_WGRAD_DOWN):
                # Under E4M3 context, macrobatch 0's hidden_t already came from forward unless recomputing context;
                # replayed macrobatches write hidden_t inside the fused ROUTED_DOWN_DGRAD epilogue before arriving on
                # d_gate_up_ready.
                if cutlass.const_expr(not self.recompute_forward_context):
                    wait_d_gate_up = Int32(macro > Int32(0))
        if wait_d_gate_up != Int32(0):
            while row_block <= (k_end - Int32(1)) // Int32(MLP_TILE_M):
                _counter_poll_gpu(d_gate_up_ready, Int32(num_local_tokens // MLP_TILE_M) + row_block, swiglu_columns * Int32(2))
                row_block = row_block + Int32(cute.arch.WARP_SIZE)
        mini = k_start // Int32(minibatch_size) + lane
        while mini <= (k_end - Int32(1)) // Int32(minibatch_size):
            # dY and the replayed x arrive once per STREAM_ROWS x STREAM_COLUMNS block of the stream.
            required = _stream_arrivals(mini, num_tokens, minibatch_size, hidden_size)
            if kind == Int32(ROUTED_WGRAD_DOWN):
                _counter_poll_gpu(d_y_routed_ready, mini, required)
            elif cutlass.const_expr(self.recompute_forward_context):
                _counter_poll_gpu(replayed_x_routed_ready, mini, required)
            elif macro > Int32(0):
                _counter_poll_gpu(replayed_x_routed_ready, mini, required)
            mini = mini + Int32(cute.arch.WARP_SIZE)
        _fence_acquire_gpu()
        cute.arch.sync_warp()

    @cute.jit
    def _wait_task_operands(
        self,
        kind: Int32,
        macro: Int32,
        generation: Int32,
        row: Int32,
        num_tokens: Int32,
        d_y_ready,
        d_gate_up_ready,
        replayed_x_ready,
        *,
        num_local_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
    ):
        """The base class's ``_wait_task_operands`` with one difference: dY (ROUTED_DOWN_DGRAD) and the replayed x
        (REPLAY_GATE / REPLAY_UP) arrive once per STREAM_ROWS x STREAM_COLUMNS block of the backward stream, not per
        128 x 512 dispatch task; every other case is the base method's."""
        if kind == Int32(ROUTED_DOWN_DGRAD) or kind == Int32(REPLAY_GATE) or kind == Int32(REPLAY_UP):
            required = _stream_arrivals(generation, num_tokens, minibatch_size, hidden_size)
            if kind == Int32(ROUTED_DOWN_DGRAD):
                _counter_wait_gpu(d_y_ready, generation, required)
            else:
                _counter_wait_gpu(replayed_x_ready, generation, required)
        else:
            _Mxfp8BwdBase._wait_task_operands(
                self,
                kind,
                macro,
                generation,
                row,
                num_tokens,
                d_y_ready,
                d_gate_up_ready,
                replayed_x_ready,
                num_local_tokens=num_local_tokens,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                macrobatch_size=macrobatch_size,
                minibatch_size=minibatch_size,
            )

    @cute.jit
    def _routed_operand_waits(
        self,
        kind: Int32,
        macro: Int32,
        generation: Int32,
        row: Int32,
        num_tokens: Int32,
        d_y_routed_ready,
        d_gate_up_ready,
        replayed_x_routed_ready,
        num_local_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
    ):
        """The waits before the first K tile of a routed dgrad / replay task, on one lane (both producer warps):
        every operand.  A routed Wgrad's waits ran in the scheduler warp before it published the task
        (``_wait_routed_wgrad_inputs``)."""
        self._wait_task_operands(
            kind,
            macro,
            generation,
            row,
            num_tokens,
            d_y_routed_ready,
            d_gate_up_ready,
            replayed_x_routed_ready,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            macrobatch_size=macrobatch_size,
            minibatch_size=minibatch_size,
        )

    @cute.jit
    def _wait_wgrad_segment(self, warp: Int32, wgrad_segment_done: cute.Tensor, wgrad_counter: Int32, wgrad_segment: Int32) -> None:
        """Segment k > 0 of a routed dW tile waits until the k earlier segments published (k x CLUSTER_SIZE
        arrivals: both cluster CTAs store their half), so the stores and reduce-adds land in macrobatch order
        (deterministic sum).  The store warp (warp 0, ``gemm._is_store_warp``) waits: it issues every D store.
        Segment 0 waits for nothing (its store, or with main_grad its first add, comes first).  Called before the
        epilogue reads the accumulator, so the wait (rarely blocking: a macrobatch boundary splits at most one expert)
        precedes every TMEM read of the task; the MMAs of the task may still be filling the accumulator meanwhile."""
        if warp == Int32(0):
            if wgrad_segment > Int32(0):
                with cute.arch.elect_one():
                    _counter_wait_gpu(wgrad_segment_done, wgrad_counter, wgrad_segment * Int32(CLUSTER_SIZE))
            cute.arch.sync_warp()

    @cute.jit
    def _run_routed_gemm(
        self,
        epi_tiled_mma: cute.TiledMma,
        routed_mma: cute.TiledMma,
        b_mma: cute.TiledMma,
        routed_mma_sfb: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_atom: cute.CopyAtom,
        a_tensor: cute.Tensor,
        b_atom: cute.CopyAtom,
        b_tensor: cute.Tensor,
        sfa_atom: cute.CopyAtom,
        sfa: cute.Tensor,
        sfb_atom: cute.CopyAtom,
        sfb: cute.Tensor,
        a2_atom: cute.CopyAtom,
        a2_tensor: cute.Tensor,
        b2_atom: cute.CopyAtom,
        b2_tensor: cute.Tensor,
        sfa2_atom: cute.CopyAtom,
        sfa2: cute.Tensor,
        sfb2_atom: cute.CopyAtom,
        sfb2: cute.Tensor,
        d_atom: cute.CopyAtom,
        d_tensor: cute.Tensor,
        quant: Optional[list[object]],
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sD: cute.Tensor,
        epi_tile: cute.Tile,
        arena: cute.Pointer,
        acc_ptr: cute.Pointer,
        ab_pipeline,
        sf_pipeline,
        acc_pipeline,
        ab_producer_state,
        ab_consumer_state,
        sf_producer_state,
        sf_consumer_state,
        acc_producer_state,
        acc_consumer_state,
        thread: Int32,
        warp: Int32,
        cta_rank: Int32,
        kind: Int32,
        macro: Int32,
        generation: Int32,
        row: Int32,
        column: Int32,
        k_start: Int32,
        k_end: Int32,
        first: Int32,
        num_tokens: Int32,
        d_y_routed_ready: cute.Tensor,
        d_gate_up_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        replayed_hidden_ready: cute.Tensor,
        d_hidden_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        replayed_gate_up_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        num_local_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        is_wgrad: cutlass.Constexpr[bool],
        second: cutlass.Constexpr[bool],
        tensormaps: cute.Tensor,
        a_position,
        b_position,
        a2_position: cutlass.Constexpr[int],
        b2_position: cutlass.Constexpr[int],
        d_add_atom: Optional[cute.CopyAtom] = None,
        d_add_tensor: Optional[cute.Tensor] = None,
        b_mn_major: cutlass.Constexpr[bool] = False,
        b_desc_ptr=None,
        sfb_desc_ptr=None,
        b2_desc_ptr=None,
        sfb2_desc_ptr=None,
        d_desc_ptr=None,
        d_store_desc_ptr=None,
        d_row_tile_offset=None,
        wgrad_segment_done: Optional[cute.Tensor] = None,
        wgrad_read_consumed: Optional[cute.Tensor] = None,
        wgrad_expert: Int32 = Int32(0),
        wgrad_begin: Int32 = Int32(0),
        wgrad_end: Int32 = Int32(0),
        wgrad_padded_end: Int32 = Int32(0),
        wgrad_experts: Int32 = Int32(0),
        dswiglu: Optional[list] = None,
    ):
        """One routed MXFP8 GEMM task.

        The AB producer warp loads A / B (128-K e4m3 tiles), the SF producer warp the scales (its
        own ring), the UMMA warp of the leader CTA issues the block-scaled MMAs, the epilogue
        warps store D: in the e4m3-context kernel the Gate / Up replay goes through the MXFP8
        epilogue (BF16 ring + e4m3 context, ``quant``); otherwise D is a plain BF16 store (the Gate
        / Up replay into the BF16 context; Wgrad stores its first contribution and accumulates the
        rest).
        ``second``: dgrad Gate+Up, whose second operand pair continues the same accumulator.  Wgrad K runs over the
        expert's token rows of this macrobatch (``k_start`` .. ``k_end``, global rows).

        ``b_mma`` partitions B and ``sB`` is its stage: for an MN-major B (``b_mn_major``) both come
        from the second collective, while A, the scales and the ring bytes are the shared ones.
        ``*_desc_ptr``: a split operand's own descriptor, None for the global tensormap slot.
        ``d_row_tile_offset`` (Int32 CTA tiles, None without one): the Up half of a combined FC1 main_grad.
        ``dswiglu`` (routed Down dgrad with the BF16 context): the fused SwiGLU backward's operands
        (``_mxfp8_bwd_swiglu.store_acc_dswiglu``'s outputs, router weights, schedule peers, router partials, the
        activation's limit and SiTU betas, the ring wait); dH is then never stored and the task arrives on
        ``d_gate_up_ready`` for its row block, which the Gate / Up dgrad and the routed Wgrads wait for.
        Wgrad: the epilogue orders the contributions to this dW tile on its ``wgrad_segment_done`` word
        (``_wgrad_counter_index``; ``wgrad_experts`` local experts): the segment of expert ``wgrad_expert`` (K bounds
        ``wgrad_begin`` .. ``wgrad_end``, ``_wgrad_segment``) stores or reduce-adds only after the earlier segments
        published, and publishes itself when a later segment follows.
        """
        intermediate_blocks = _tile_blocks(intermediate_size, self.has_tail)
        k_tiles = Int32(cute.size(a_tensor, mode=[1])) // Int32(FP8_K_TILE)
        first_tiles = k_tiles
        if cutlass.const_expr(second):
            k_tiles = k_tiles * Int32(2)
        k_offset = Int32(0)
        if cutlass.const_expr(is_wgrad):
            k_tiles = (k_end - k_start) // Int32(FP8_K_TILE)
            k_offset = k_start - macro * Int32(macrobatch_size)
        #
        # A / B operand TMA producer warp
        #
        if warp == Int32(AB_TMA_PRODUCER_WARP):
            thr_mma = routed_mma.get_slice(cta_rank)
            thr_b_mma = thr_mma
            if cutlass.const_expr(b_mn_major):
                thr_b_mma = b_mma.get_slice(cta_rank)
            a_tile = cute.local_tile(cute.domain_offset((Int32(0), k_offset), a_tensor), (MLP_TILE_M, FP8_K_TILE), (row, None))
            b_tile = cute.local_tile(cute.domain_offset((Int32(0), k_offset), b_tensor), (MLP_TILE_N, FP8_K_TILE), (column, None))
            copy_A = gemm._make_tma_block_load_fn(a_atom, thr_mma.partition_A(a_tile), sA)
            copy_B = gemm._make_tma_block_load_fn(b_atom, thr_b_mma.partition_B(b_tile), sB, tma_desc_ptr=b_desc_ptr)
            copy_A2 = copy_A
            copy_B2 = copy_B
            if cutlass.const_expr(second):
                copy_A2 = gemm._make_tma_block_load_fn(a2_atom, thr_mma.partition_A(cute.local_tile(a2_tensor, (MLP_TILE_M, FP8_K_TILE), (row, None))), sA)
                copy_B2 = gemm._make_tma_block_load_fn(
                    b2_atom, thr_b_mma.partition_B(cute.local_tile(b2_tensor, (MLP_TILE_N, FP8_K_TILE), (column, None))), sB, tma_desc_ptr=b2_desc_ptr
                )
            # The descriptors' global copies (written by the prologue launch, acquired once per CTA at the kernel's
            # start); the K loop passes them to every load.
            a_desc = _tensormap_ptr(tensormaps, a_position)
            b_desc = _tensormap_ptr(tensormaps, b_position)
            if cutlass.const_expr(b_desc_ptr is not None):  # split weights: this expert's own descriptor
                b_desc = b_desc_ptr
            a2_desc = a_desc
            b2_desc = b_desc
            if cutlass.const_expr(second):
                a2_desc = _tensormap_ptr(tensormaps, a2_position)
                b2_desc = _tensormap_ptr(tensormaps, b2_position)
                if cutlass.const_expr(b2_desc_ptr is not None):
                    b2_desc = b2_desc_ptr
            if cutlass.const_expr(not is_wgrad):
                if k_tiles > Int32(0):
                    with cute.arch.elect_one():
                        self._routed_operand_waits(
                            kind,
                            macro,
                            generation,
                            row,
                            num_tokens,
                            d_y_routed_ready,
                            d_gate_up_ready,
                            replayed_x_routed_ready,
                            num_local_tokens,
                            hidden_size,
                            intermediate_size,
                            macrobatch_size,
                            minibatch_size,
                        )
                    cute.arch.sync_warp()
            for k in cutlass.range(k_tiles, unroll=1):
                ab_pipeline.producer_acquire(ab_producer_state)
                tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                stage = ab_producer_state.index
                if cutlass.const_expr(second):
                    if k < first_tiles:
                        copy_A(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=a_desc)
                        copy_B(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=b_desc)
                    else:
                        copy_A2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=a2_desc)
                        copy_B2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=b2_desc)
                else:
                    copy_A(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=a_desc)
                    copy_B(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=b_desc)
                ab_pipeline.producer_commit(ab_producer_state)
                ab_producer_state.advance()
        #
        # Scale-factor TMA producer warp
        #
        elif warp == Int32(SF_PRODUCER_WARP):
            copy_sfa, copy_sfb = mxgemm.make_sf_load_fns(
                self.routed,
                routed_mma,
                routed_mma_sfb,
                cluster_layout_vmnk,
                cluster_layout_sfb_vmnk,
                sfa_atom,
                cute.domain_offset((Int32(0), k_offset), sfa),
                sfb_atom,
                cute.domain_offset((Int32(0), k_offset), sfb),
                sSFA,
                sSFB,
                row,
                column,
                cta_rank,
            )
            copy_sfa2 = copy_sfa
            copy_sfb2 = copy_sfb
            if cutlass.const_expr(second):
                copy_sfa2, copy_sfb2 = mxgemm.make_sf_load_fns(
                    self.routed,
                    routed_mma,
                    routed_mma_sfb,
                    cluster_layout_vmnk,
                    cluster_layout_sfb_vmnk,
                    sfa2_atom,
                    sfa2,
                    sfb2_atom,
                    sfb2,
                    sSFA,
                    sSFB,
                    row,
                    column,
                    cta_rank,
                )
            sfa_desc = _tensormap_ptr(tensormaps, a_position + SFA_OF)
            sfb_desc = _tensormap_ptr(tensormaps, b_position + SFB_OF)
            if cutlass.const_expr(sfb_desc_ptr is not None):  # split weights: this expert's own scale descriptor
                sfb_desc = sfb_desc_ptr
            sfa2_desc = sfa_desc
            sfb2_desc = sfb_desc
            if cutlass.const_expr(second):
                sfa2_desc = _tensormap_ptr(tensormaps, a2_position + SFA_OF)
                sfb2_desc = _tensormap_ptr(tensormaps, b2_position + SFB_OF)
                if cutlass.const_expr(sfb2_desc_ptr is not None):
                    sfb2_desc = sfb2_desc_ptr
            if cutlass.const_expr(not is_wgrad):
                if k_tiles > Int32(0):
                    with cute.arch.elect_one():
                        self._routed_operand_waits(
                            kind,
                            macro,
                            generation,
                            row,
                            num_tokens,
                            d_y_routed_ready,
                            d_gate_up_ready,
                            replayed_x_routed_ready,
                            num_local_tokens,
                            hidden_size,
                            intermediate_size,
                            macrobatch_size,
                            minibatch_size,
                        )
                    cute.arch.sync_warp()
            for k in cutlass.range(k_tiles, unroll=1):
                sf_pipeline.producer_acquire(sf_producer_state)
                tma_bar_ptr = sf_pipeline.producer_get_barrier(sf_producer_state)
                stage = sf_producer_state.index
                if cutlass.const_expr(second):
                    if k < first_tiles:
                        copy_sfa(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfa_desc)
                        copy_sfb(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfb_desc)
                    else:
                        copy_sfa2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfa2_desc)
                        copy_sfb2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfb2_desc)
                else:
                    copy_sfa(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfa_desc)
                    copy_sfb(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfb_desc)
                sf_pipeline.producer_commit(sf_producer_state)
                sf_producer_state.advance()
        #
        # UMMA issuing warp (cluster leader)
        #
        elif warp == Int32(UMMA_PRODUCER_WARP) and cta_rank == Int32(0):
            ab_consumer_state, sf_consumer_state, acc_producer_state = mxgemm.mma_blockscaled(
                ab_pipeline, sf_pipeline, acc_pipeline, ab_consumer_state, sf_consumer_state, acc_producer_state, arena, acc_ptr, k_tiles, b_mn_major=b_mn_major
            )
        #
        # Epilogue warpgroup: TMEM -> registers -> quantize / store
        #
        elif warp <= Int32(EPILOGUE_WARP_LAST):
            wgrad_counter = Int32(0)
            wgrad_has_next = Int32(0)
            if cutlass.const_expr(is_wgrad):
                # The segment order first, before the accumulator is taken, so that the store code below stays the
                # one of a kernel without it (the wait almost never blocks: a macrobatch boundary splits at most one
                # expert).  row / column are the tile's coordinates in the matrix's grid.  With one macrobatch every
                # expert is one segment (segment 0, no next one): nothing to order.
                if num_tokens > Int32(macrobatch_size):
                    _, _, _, wgrad_segment, wgrad_has_next = _wgrad_segment(macro, wgrad_begin, wgrad_end, macrobatch_size, num_tokens)
                    hidden_blocks = _tile_blocks(hidden_size, self.has_tail)
                    col_blocks = hidden_blocks
                    if kind == Int32(ROUTED_WGRAD_DOWN):
                        col_blocks = intermediate_blocks
                    wgrad_counter = _wgrad_counter_index(
                        kind - Int32(ROUTED_WGRAD_DOWN), wgrad_expert, row, column, col_blocks, wgrad_experts, intermediate_blocks * hidden_blocks
                    )
                    self._wait_wgrad_segment(warp, wgrad_segment_done, wgrad_counter, wgrad_segment)
            # The BF16 ABt collective's epilogue partitions: the same 2-CTA 256 x 256 FP32
            # accumulator and BF16 D tile as every routed task.  A Wgrad accumulating into main_grad
            # partitions with the Wgrad collective instead, the one that owns its D atoms there: FP32
            # with one staging tile for a float32 main_grad, which never rounds the accumulator.
            collective = self.atb if is_wgrad and self.accumulate_wgrad else self.abt
            fake = epi_tiled_mma.make_fragment_C(cute.append(epi_tiled_mma.partition_shape_C(collective.mma_tiler[:2]), 1))
            acc_tensor = cute.make_tensor(acc_ptr, fake.layout)
            t2r, acc_partition, r_acc = gemm._Bf16Gemm.epilog_tmem_copy_and_partition(collective, thread, acc_tensor, epi_tile, True)
            acc_partition = cute.group_modes(acc_partition[None, None, None, None, None, 0], 3, 5)
            if cutlass.const_expr(dswiglu is not None):
                dswiglu_outputs, router_weights, schedule_peer_rank, d_router_partials, swiglu_limit, situ_beta1, situ_beta2, ring_wait = dswiglu
                local_row0 = (row * Int32(2) + cta_rank) * Int32(gemm.CTA_M)
                # A replayed macrobatch's Gate / Up context is its replay's (recompute_forward_context: macrobatch 0's
                # too): this 256 x 256 block's replayed Gate and Up epilogues, both CTAs each.
                context_is_replay = Int32(1)
                if cutlass.const_expr(not self.recompute_forward_context):
                    context_is_replay = Int32(macro > Int32(0))
                # Router weights are plain global loads in the epilogue. Acquire the dY publication in
                # each CTA, including generation zero, and share the fence and barrier with Gate/Up replay.
                if thread == Int32(0):
                    required = _stream_arrivals(generation, num_tokens, minibatch_size, hidden_size)
                    _counter_poll_gpu(d_y_routed_ready, generation, required)
                    if context_is_replay != Int32(0):
                        context_index = (macro * Int32(macrobatch_size // MLP_TILE_M) + row) * intermediate_blocks + column
                        _counter_poll_gpu(replayed_gate_up_ready, context_index, Int32(4))
                    _fence_acquire_gpu()
                named_barrier_sync_unaligned(collective.epilogue_barrier)
                acc_consumer_state = swiglu_bwd.store_acc_dswiglu(
                    t2r,
                    acc_partition,
                    r_acc,
                    acc_pipeline,
                    acc_consumer_state,
                    Int32(acc_ptr.toint()),
                    thread,
                    collective.epilogue_barrier,
                    arena + mxgemm.MXFP8_D_OFFSET,
                    local_row0,
                    macro * Int32(macrobatch_size) + local_row0,
                    column,
                    intermediate_size,
                    macrobatch_size,
                    dswiglu_outputs,
                    router_weights,
                    schedule_peer_rank,
                    d_router_partials,
                    [context_is_replay] + ring_wait,
                    swiglu_limit,
                    self.is_clamped,
                    self.is_situ,
                    situ_beta1,
                    situ_beta2,
                    e4m3_context=self.E4M3_CONTEXT,
                )
            else:
                r_d = cute.make_rmem_tensor(r_acc.shape, Float32)
                # The destination's dtype comes from the collective: BFloat16, or Float32 for that main_grad.
                d_dtype = collective.d_dtype_expected
                r2s, r_d_partition, s_d_partition = gemm._Bf16Gemm.epilog_smem_store_and_partition(
                    collective, t2r, collective.d_layout, d_dtype, r_d, sD, thread
                )
                if cutlass.const_expr(d_store_desc_ptr is not None):
                    copy_D = _wgrad_add_copy(
                        collective, d_atom, d_tensor, epi_tile, sD, _d_tile_coord(row, cta_rank, column, d_row_tile_offset), d_store_desc_ptr
                    )
                else:
                    copy_D, _, _ = gemm._Bf16Gemm.epilog_gmem_copy_and_partition(
                        collective, d_atom, d_tensor, collective.cta_tile_shape_mnk[:2], epi_tile, sD, _d_tile_coord(row, cta_rank, column, d_row_tile_offset)
                    )
                if cutlass.const_expr(quant is not None):
                    # Replay Gate / Up: BF16 ring for the replayed SwiGLU plus the e4m3 context
                    # (gate / up fp8 + scales) dgrad Gate+Up reads; D stage 2 stages the e4m3 tile.
                    fp8_atom, fp8_tensor, scales = quant
                    acc_consumer_state = mxgemm.store_acc_mxfp8(
                        collective,
                        t2r,
                        r2s,
                        acc_partition,
                        r_acc,
                        r_d_partition,
                        s_d_partition,
                        copy_D,
                        fp8_atom,
                        fp8_tensor,
                        scales.iterator,
                        intermediate_size // Int32(SWIGLU_TILE),
                        arena + mxgemm.MXFP8_D_OFFSET + 2 * gemm.CTA_M * gemm.EPILOGUE_N * 2,
                        row * Int32(2) + cta_rank,
                        column,
                        acc_pipeline,
                        acc_consumer_state,
                        thread,
                        has_tail=self.has_tail,
                    )
                else:
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    if cutlass.const_expr(d_dtype is Float32):
                        # Straight from the accumulator into main_grad, one subtile live at a time.
                        assert d_add_atom is not None, "a float32 D is a main_grad, always accumulated"
                        copy_D_add = _wgrad_add_copy(
                            collective, d_add_atom, d_add_tensor, epi_tile, sD, _d_tile_coord(row, cta_rank, column, d_row_tile_offset), d_desc_ptr
                        )
                        gemm.store_acc_fp32(
                            collective, t2r, r2s, acc_partition, r_acc, r_d_partition, s_d_partition, copy_D_add, thread, acc_pipeline, acc_consumer_state
                        )
                        acc_consumer_state.advance()
                    else:
                        registers = cute.make_rmem_tensor(cute.append(r_d_partition.shape, 8), d_dtype)
                        for subtile in cutlass.range_constexpr(8):
                            collective.epi_load_acc_subtile(t2r, r2s, acc_partition, r_acc, r_d_partition, (0, subtile), acc_pipeline, acc_consumer_state, 7)
                            registers[None, None, None, subtile].store(r_d_partition.load().to(d_dtype))
                        acc_consumer_state.advance()
                        if cutlass.const_expr(d_add_atom is not None):
                            copy_D_add = _wgrad_add_copy(
                                collective, d_add_atom, d_add_tensor, epi_tile, sD, _d_tile_coord(row, cta_rank, column, d_row_tile_offset), d_desc_ptr
                            )
                            # Accumulating into main_grad makes even the first contribution additive.
                            contribution = Int32(0) if cutlass.const_expr(self.accumulate_wgrad) else first
                            gemm.store_acc_all(
                                collective, registers, r2s, s_d_partition, copy_D, thread, copy_D_add=copy_D_add, first_contribution=contribution
                            )
                        else:
                            gemm.store_acc_all(collective, registers, r2s, s_d_partition, copy_D, thread)
            # Publish the task's readiness arrivals only after its stores complete.
            # The routed dgrad tasks retire their share of the ring slot of their minibatch (when a later minibatch
            # reuses it); a Wgrad task, which reads the slots of its whole macrobatch, arrives on wgrad_read_consumed.
            retires = Int32(0)
            if cutlass.const_expr(not is_wgrad):
                if kind >= Int32(ROUTED_DOWN_DGRAD):
                    retires = _slot_reused(generation, num_tokens, minibatch_size, macrobatch_size)
            if cutlass.const_expr(d_add_atom is not None):
                if warp == Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                    cute.arch.sync_warp()
            elif cutlass.const_expr(dswiglu is None):
                gemm.finish_store(thread)
            if thread == Int32(0):
                if cutlass.const_expr(not is_wgrad):
                    global_row = macro * Int32(macrobatch_size // MLP_TILE_M) + row
                    if kind == Int32(ROUTED_DOWN_DGRAD):
                        if cutlass.const_expr(dswiglu is not None):
                            # The fused SwiGLU backward's 128 x 128 blocks of this CTA (two, one in a tail tile): one
                            # arrival per block on the row block, which the Gate / Up dgrad and the routed Wgrads wait for
                            # (as the BF16 backward's d_gate_up_ready).
                            blocks = Int32(2)
                            if (column * Int32(2) + Int32(1)) * Int32(SWIGLU_TILE) >= intermediate_size:
                                blocks = Int32(1)
                            _red_release_add_gpu((d_gate_up_ready.iterator + Int32(num_local_tokens // MLP_TILE_M) + global_row).toint(), blocks)
                        else:
                            _counter_arrive_release_gpu(
                                d_hidden_ready, Int32(num_local_tokens // MLP_TILE_M) * intermediate_blocks + global_row * intermediate_blocks + column
                            )
                    elif kind == Int32(ROUTED_GATE_UP_DGRAD):
                        _counter_arrive_release_gpu(d_x_routed_ready, generation)
                    elif kind == Int32(REPLAY_GATE) or kind == Int32(REPLAY_UP):
                        # The fused Down dgrad epilogue reads this replayed context with generic loads; the TMA
                        # stores above (async proxy, complete after finish_store) are ordered before the release.
                        _fence_proxy_async_global()
                        _counter_arrive_release_gpu(replayed_gate_up_ready, global_row * intermediate_blocks + column)
                if cutlass.const_expr(is_wgrad):
                    # This CTA's half of the dW tile has landed (the wait_group above): the expert's next segment
                    # may add to it.  One arrival per CTA, so k segments are k x CLUSTER_SIZE arrivals.
                    if wgrad_has_next != Int32(0):
                        _counter_arrive_release_gpu(wgrad_segment_done, wgrad_counter)
                    # The MMAs read both CTAs' operands before the accumulator was handed over: the leader speaks for
                    # the cluster.
                    if cta_rank == Int32(0):
                        _retire_wgrad_reads(wgrad_read_consumed, macro, wgrad_begin, wgrad_padded_end, num_tokens, minibatch_size, macrobatch_size)
                if retires != Int32(0):
                    _counter_arrive_release_gpu(routed_buffers_done, generation)
        return (ab_producer_state, ab_consumer_state, sf_producer_state, sf_consumer_state, acc_producer_state, acc_consumer_state)

    @cute.jit
    def _wait_shared_mxfp8_wgrad_inputs(self, kind: Int32, d_gate_up_ready: cute.Tensor, num_local_tokens: Int32, intermediate_size: Int32) -> None:
        """Scheduler-warp readiness wait for MXFP8 shared Wgrad tasks (mirrors ``_wait_routed_wgrad_inputs``).

        Under BF16 Gate/Up context, ``SHARED_DOWN_DGRAD``'s fused SwiGLU epilogue writes ``d_gate_t``,
        ``d_up_t``, AND ``hidden_t``, so all three shared Wgrads wait on ``d_gate_up_ready``.
        Under E4M3 context, ``hidden_t`` comes from forward, so only Gate and Up Wgrads wait.
        """
        needs_wait = Int32(0)
        if cutlass.const_expr(not self.E4M3_CONTEXT or self.recompute_shared_context):
            if kind >= Int32(SHARED_WGRAD_DOWN) and kind <= Int32(SHARED_WGRAD_UP):
                needs_wait = Int32(1)
        else:
            if kind == Int32(SHARED_WGRAD_GATE) or kind == Int32(SHARED_WGRAD_UP):
                needs_wait = Int32(1)
        if needs_wait != Int32(0):
            required = (intermediate_size // Int32(SWIGLU_TILE)) * Int32(2)
            row_blocks = num_local_tokens // Int32(MLP_TILE_M)
            with cute.arch.elect_one():
                for rb in cutlass.range(row_blocks, unroll=1):
                    _counter_wait_gpu(d_gate_up_ready, rb, required)
            cute.arch.sync_warp()

    @cute.jit
    def _run_shared_mxfp8_gemm(
        self,
        epi_tiled_mma: cute.TiledMma,
        routed_mma: cute.TiledMma,
        routed_mma_sfb: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_atom: cute.CopyAtom,
        a_tensor: cute.Tensor,
        b_atom: cute.CopyAtom,
        b_tensor: cute.Tensor,
        sfa_atom: cute.CopyAtom,
        sfa: cute.Tensor,
        sfb_atom: cute.CopyAtom,
        sfb: cute.Tensor,
        a2_atom: cute.CopyAtom,
        a2_tensor: cute.Tensor,
        b2_atom: cute.CopyAtom,
        b2_tensor: cute.Tensor,
        sfa2_atom: cute.CopyAtom,
        sfa2: cute.Tensor,
        sfb2_atom: cute.CopyAtom,
        sfb2: cute.Tensor,
        d_atom: cute.CopyAtom,
        d_tensor: cute.Tensor,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sD: cute.Tensor,
        epi_tile: cute.Tile,
        arena: cute.Pointer,
        acc_ptr: cute.Pointer,
        ab_pipeline,
        sf_pipeline,
        acc_pipeline,
        ab_producer_state,
        ab_consumer_state,
        sf_producer_state,
        sf_consumer_state,
        acc_producer_state,
        acc_consumer_state,
        thread: Int32,
        warp: Int32,
        cta_rank: Int32,
        kind: Int32,
        row: Int32,
        column: Int32,
        d_gate_up_ready: cute.Tensor,
        d_hidden_ready: cute.Tensor,
        num_local_tokens: Int32,
        intermediate_size: Int32,
        is_wgrad: cutlass.Constexpr[bool],
        second: cutlass.Constexpr[bool],
        tensormaps: cute.Tensor,
        a_slot,
        b_slot,
        sfa_slot,
        sfb_slot,
        a2_slot: cutlass.Constexpr[int] = -1,
        b2_slot: cutlass.Constexpr[int] = -1,
        sfa2_slot: cutlass.Constexpr[int] = -1,
        sfb2_slot: cutlass.Constexpr[int] = -1,
        d_store_slot=None,
        d_add_slot=None,
        d_add_atom: Optional[cute.CopyAtom] = None,
        d_add_tensor: Optional[cute.Tensor] = None,
        dswiglu: Optional[list] = None,
        quant=None,
    ):
        """One MXFP8 shared-expert GEMM task (``SHARED_MXFP8 = True``).

        Uses global loop-invariant TMA descriptors in ``tensormaps`` (zero ``cvta.param`` in K-loops and
        3-into-1 deduplication for ``SHARED_WGRAD_DOWN / GATE / UP``), ``mxgemm.mma_blockscaled``,
        fused ``store_acc_dswiglu(..., is_shared=True)``, and ``store_acc_all`` / ``store_acc_fp32``."""
        intermediate_blocks = _tile_blocks(intermediate_size, self.has_tail)
        k_tiles = Int32(cute.size(a_tensor, mode=[1])) // Int32(FP8_K_TILE)
        first_tiles = k_tiles
        if cutlass.const_expr(second):
            k_tiles = k_tiles * Int32(2)
        if cutlass.const_expr(is_wgrad):
            k_tiles = num_local_tokens // Int32(FP8_K_TILE)
        if warp == Int32(AB_TMA_PRODUCER_WARP):
            thr_mma = routed_mma.get_slice(cta_rank)
            a_tile = cute.local_tile(a_tensor, (MLP_TILE_M, FP8_K_TILE), (row, None))
            b_tile = cute.local_tile(b_tensor, (MLP_TILE_N, FP8_K_TILE), (column, None))
            copy_A = gemm._make_tma_block_load_fn(a_atom, thr_mma.partition_A(a_tile), sA)
            copy_B = gemm._make_tma_block_load_fn(b_atom, thr_mma.partition_B(b_tile), sB)
            a_desc = _sh_tensormap_ptr(tensormaps, a_slot)
            b_desc = _sh_tensormap_ptr(tensormaps, b_slot)
            copy_A2 = copy_A
            copy_B2 = copy_B
            a2_desc = a_desc
            b2_desc = b_desc
            if cutlass.const_expr(second):
                copy_A2 = gemm._make_tma_block_load_fn(a2_atom, thr_mma.partition_A(cute.local_tile(a2_tensor, (MLP_TILE_M, FP8_K_TILE), (row, None))), sA)
                copy_B2 = gemm._make_tma_block_load_fn(b2_atom, thr_mma.partition_B(cute.local_tile(b2_tensor, (MLP_TILE_N, FP8_K_TILE), (column, None))), sB)
                a2_desc = _sh_tensormap_ptr(tensormaps, a2_slot)
                b2_desc = _sh_tensormap_ptr(tensormaps, b2_slot)
                with cute.arch.elect_one():
                    _counter_wait_gpu(d_gate_up_ready, row, (intermediate_size // Int32(SWIGLU_TILE)) * Int32(2))
                cute.arch.sync_warp()
            for k in cutlass.range(k_tiles, unroll=1):
                ab_pipeline.producer_acquire(ab_producer_state)
                tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                stage = ab_producer_state.index
                if cutlass.const_expr(second):
                    if k < first_tiles:
                        copy_A(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=a_desc)
                        copy_B(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=b_desc)
                    else:
                        copy_A2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=a2_desc)
                        copy_B2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=b2_desc)
                else:
                    copy_A(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=a_desc)
                    copy_B(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=b_desc)
                ab_pipeline.producer_commit(ab_producer_state)
                ab_producer_state.advance()
        elif warp == Int32(SF_PRODUCER_WARP):
            copy_sfa, copy_sfb = mxgemm.make_sf_load_fns(
                self.routed,
                routed_mma,
                routed_mma_sfb,
                cluster_layout_vmnk,
                cluster_layout_sfb_vmnk,
                sfa_atom,
                sfa,
                sfb_atom,
                sfb,
                sSFA,
                sSFB,
                row,
                column,
                cta_rank,
            )
            sfa_desc = _sh_tensormap_ptr(tensormaps, sfa_slot)
            sfb_desc = _sh_tensormap_ptr(tensormaps, sfb_slot)
            copy_sfa2 = copy_sfa
            copy_sfb2 = copy_sfb
            sfa2_desc = sfa_desc
            sfb2_desc = sfb_desc
            if cutlass.const_expr(second):
                copy_sfa2, copy_sfb2 = mxgemm.make_sf_load_fns(
                    self.routed,
                    routed_mma,
                    routed_mma_sfb,
                    cluster_layout_vmnk,
                    cluster_layout_sfb_vmnk,
                    sfa2_atom,
                    sfa2,
                    sfb2_atom,
                    sfb2,
                    sSFA,
                    sSFB,
                    row,
                    column,
                    cta_rank,
                )
                sfa2_desc = _sh_tensormap_ptr(tensormaps, sfa2_slot)
                sfb2_desc = _sh_tensormap_ptr(tensormaps, sfb2_slot)
                with cute.arch.elect_one():
                    _counter_wait_gpu(d_gate_up_ready, row, (intermediate_size // Int32(SWIGLU_TILE)) * Int32(2))
                cute.arch.sync_warp()
            for k in cutlass.range(k_tiles, unroll=1):
                sf_pipeline.producer_acquire(sf_producer_state)
                tma_bar_ptr = sf_pipeline.producer_get_barrier(sf_producer_state)
                stage = sf_producer_state.index
                if cutlass.const_expr(second):
                    if k < first_tiles:
                        copy_sfa(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfa_desc)
                        copy_sfb(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfb_desc)
                    else:
                        copy_sfa2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfa2_desc)
                        copy_sfb2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfb2_desc)
                else:
                    copy_sfa(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfa_desc)
                    copy_sfb(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr, tma_desc_ptr=sfb_desc)
                sf_pipeline.producer_commit(sf_producer_state)
                sf_producer_state.advance()
        elif warp == Int32(UMMA_PRODUCER_WARP) and cta_rank == Int32(0):
            ab_consumer_state, sf_consumer_state, acc_producer_state = mxgemm.mma_blockscaled(
                ab_pipeline, sf_pipeline, acc_pipeline, ab_consumer_state, sf_consumer_state, acc_producer_state, arena, acc_ptr, k_tiles
            )
        elif warp <= Int32(EPILOGUE_WARP_LAST):
            collective = self.atb if is_wgrad and self.accumulate_wgrad else self.abt
            fake = epi_tiled_mma.make_fragment_C(cute.append(epi_tiled_mma.partition_shape_C(collective.mma_tiler[:2]), 1))
            acc_tensor = cute.make_tensor(acc_ptr, fake.layout)
            t2r, acc_partition, r_acc = gemm._Bf16Gemm.epilog_tmem_copy_and_partition(collective, thread, acc_tensor, epi_tile, True)
            acc_partition = cute.group_modes(acc_partition[None, None, None, None, None, 0], 3, 5)
            if cutlass.const_expr(dswiglu is not None):
                dswiglu_outputs, router_weights, schedule_peer_rank, d_router_partials, swiglu_limit, situ_beta1, situ_beta2, ring_wait = dswiglu
                local_row0 = (row * Int32(2) + cta_rank) * Int32(gemm.CTA_M)
                context_is_replay = Int32(1) if cutlass.const_expr(self.recompute_shared_context) else Int32(0)
                if cutlass.const_expr(self.recompute_shared_context):
                    if thread == Int32(0):
                        _counter_poll_gpu(d_hidden_ready, row * intermediate_blocks + column, Int32(4))
                        _fence_acquire_gpu()
                    named_barrier_sync_unaligned(collective.epilogue_barrier)
                acc_consumer_state = swiglu_bwd.store_acc_dswiglu(
                    t2r,
                    acc_partition,
                    r_acc,
                    acc_pipeline,
                    acc_consumer_state,
                    Int32(acc_ptr.toint()),
                    thread,
                    collective.epilogue_barrier,
                    arena + mxgemm.MXFP8_D_OFFSET,
                    local_row0,
                    local_row0,
                    column,
                    intermediate_size,
                    num_local_tokens,
                    dswiglu_outputs,
                    router_weights,
                    schedule_peer_rank,
                    d_router_partials,
                    [context_is_replay] + ring_wait,
                    swiglu_limit,
                    self.is_clamped,
                    self.is_situ,
                    situ_beta1,
                    situ_beta2,
                    is_shared=True,
                    e4m3_context=self.E4M3_CONTEXT,
                    recompute_shared=self.recompute_shared_context,
                )
            else:
                r_d = cute.make_rmem_tensor(r_acc.shape, Float32)
                d_dtype = collective.d_dtype_expected
                r2s, r_d_partition, s_d_partition = gemm._Bf16Gemm.epilog_smem_store_and_partition(
                    collective, t2r, collective.d_layout, d_dtype, r_d, sD, thread
                )
                d_store_desc = _sh_tensormap_ptr(tensormaps, d_store_slot) if cutlass.const_expr(d_store_slot is not None) else None
                copy_D = _wgrad_add_copy(collective, d_atom, d_tensor, epi_tile, sD, _d_tile_coord(row, cta_rank, column, None), d_store_desc)
                if cutlass.const_expr(quant is not None):
                    fp8_atom, fp8_tensor, scales_t = quant
                    acc_consumer_state = mxgemm.store_acc_mxfp8(
                        collective,
                        t2r,
                        r2s,
                        acc_partition,
                        r_acc,
                        r_d_partition,
                        s_d_partition,
                        copy_D,
                        fp8_atom,
                        fp8_tensor,
                        scales_t.iterator,
                        intermediate_size // Int32(SWIGLU_TILE),
                        arena + mxgemm.MXFP8_D_OFFSET + 2 * gemm.CTA_M * gemm.EPILOGUE_N * 2,
                        row * Int32(2) + cta_rank,
                        column,
                        acc_pipeline,
                        acc_consumer_state,
                        thread,
                        has_tail=self.has_tail,
                    )
                else:
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    if cutlass.const_expr(d_dtype is Float32):
                        assert d_add_atom is not None, "float32 shared D is a main_grad, always accumulated"
                        d_add_desc = _sh_tensormap_ptr(tensormaps, d_add_slot) if cutlass.const_expr(d_add_slot is not None) else None
                        copy_D_add = _wgrad_add_copy(collective, d_add_atom, d_add_tensor, epi_tile, sD, _d_tile_coord(row, cta_rank, column, None), d_add_desc)
                        gemm.store_acc_fp32(
                            collective, t2r, r2s, acc_partition, r_acc, r_d_partition, s_d_partition, copy_D_add, thread, acc_pipeline, acc_consumer_state
                        )
                        acc_consumer_state.advance()
                    else:
                        registers = cute.make_rmem_tensor(cute.append(r_d_partition.shape, 8), d_dtype)
                        for subtile in cutlass.range_constexpr(8):
                            collective.epi_load_acc_subtile(t2r, r2s, acc_partition, r_acc, r_d_partition, (0, subtile), acc_pipeline, acc_consumer_state, 7)
                            registers[None, None, None, subtile].store(r_d_partition.load().to(d_dtype))
                        acc_consumer_state.advance()
                        if cutlass.const_expr(d_add_atom is not None):
                            d_add_desc = _sh_tensormap_ptr(tensormaps, d_add_slot) if cutlass.const_expr(d_add_slot is not None) else None
                            copy_D_add = _wgrad_add_copy(
                                collective, d_add_atom, d_add_tensor, epi_tile, sD, _d_tile_coord(row, cta_rank, column, None), d_add_desc
                            )
                            gemm.store_acc_all(collective, registers, r2s, s_d_partition, copy_D, thread, copy_D_add=copy_D_add, first_contribution=Int32(0))
                        else:
                            gemm.store_acc_all(collective, registers, r2s, s_d_partition, copy_D, thread)
            if cutlass.const_expr(d_add_atom is not None):
                if warp == Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                    cute.arch.sync_warp()
            elif cutlass.const_expr(dswiglu is None):
                gemm.finish_store(thread)
            if thread == Int32(0):
                if cutlass.const_expr(not is_wgrad):
                    if kind == Int32(SHARED_DOWN_DGRAD):
                        if cutlass.const_expr(dswiglu is not None):
                            blocks = Int32(2)
                            if (column * Int32(2) + Int32(1)) * Int32(SWIGLU_TILE) >= intermediate_size:
                                blocks = Int32(1)
                            _red_release_add_gpu((d_gate_up_ready.iterator + row).toint(), blocks)
                        else:
                            _counter_arrive_release_gpu(d_hidden_ready, row * intermediate_blocks + column)
                    elif cutlass.const_expr(self.recompute_shared_context):
                        if kind == Int32(REPLAY_SHARED_GATE) or kind == Int32(REPLAY_SHARED_UP):
                            _fence_proxy_async_global()
                            _counter_arrive_release_gpu(d_hidden_ready, row * intermediate_blocks + column)
        return (ab_producer_state, ab_consumer_state, sf_producer_state, sf_consumer_state, acc_producer_state, acc_consumer_state)

    @cute.jit
    def __call__(
        self,
        x_peer_table: cute.Tensor,  # int64 (ep_size,): every rank's x buffer
        d_y_peer_table: cute.Tensor,  # int64 (ep_size,): dY buffers
        d_x_peer_table: cute.Tensor,  # int64 (ep_size,): routed dX buffers
        router_peer_table: cute.Tensor,  # int64 (ep_size,): router weights
        d_router_peer_table: cute.Tensor,  # int64 (ep_size,): router-weight gradient partials
        schedule_peer_rank: cute.Tensor,  # int32 (capacity,)
        schedule_peer_token_idx: cute.Tensor,  # int32 (capacity,)
        num_tokens: cute.Tensor,  # int32 (1,)
        tokens_per_expert: cute.Tensor,  # int32 (E,)
        valid_tokens_per_expert: cute.Tensor,  # int32 (E,): each expert's unpadded rows
        x_shared: cute.Tensor,  # bf16 (T, H)
        x_shared_ht: cute.Tensor,  # bf16 (H, T) view of x_shared
        d_y_shared: cute.Tensor,  # bf16 (T, H)
        d_y_shared_ht: cute.Tensor,  # bf16 (H, T) view of d_y_shared
        gate_shared: cute.Tensor,  # bf16 (T, I) context
        up_shared: cute.Tensor,  # bf16 (T, I) context
        hidden_shared_it: cute.Tensor,  # bf16 (I, T) view of the Hidden context
        w_shared_gate_hi: cute.Tensor,  # bf16 (H, I) view of the (I, H) weight
        w_shared_up_hi: cute.Tensor,  # bf16 (H, I) view of the (I, H) weight
        w_shared_down_ih: cute.Tensor,  # bf16 (I, H) view of the (H, I) weight
        d_hidden_shared: cute.Tensor,  # bf16 (T, I), not written (dH stays in the shared Down dgrad epilogue)
        d_gate_shared: cute.Tensor,  # bf16 (T, I) out
        d_up_shared: cute.Tensor,  # bf16 (T, I) out
        d_gate_shared_it: cute.Tensor,  # bf16 (I, T) view of d_gate_shared
        d_up_shared_it: cute.Tensor,  # bf16 (I, T) view of d_up_shared
        d_x_shared: cute.Tensor,  # bf16 (T, H) out
        d_w_shared_gate: cute.Tensor,  # bf16 (I, H) out
        d_w_shared_up: cute.Tensor,  # bf16 (I, H) out
        d_w_shared_down: cute.Tensor,  # bf16 (H, I) out
        w_routed_gate: cute.Tensor,  # e4m3 (I, H, E) view of the (E, I, H) Gate weights
        w_routed_gate_sc: cute.Tensor,  # e8m0 scales of the Gate weights
        w_routed_up: cute.Tensor,  # e4m3 (I, H, E) view of the (E, I, H) Up weights
        w_routed_up_sc: cute.Tensor,  # e8m0 scales of the Up weights
        w_routed_gate_t: cute.Tensor,  # e4m3 (H, I, E) view of the (E, H, I) transposed Gate weights
        w_routed_gate_t_sc: cute.Tensor,  # e8m0 scales of the transposed Gate weights
        w_routed_up_t: cute.Tensor,  # e4m3 (H, I, E) view of the (E, H, I) transposed Up weights
        w_routed_up_t_sc: cute.Tensor,  # e8m0 scales of the transposed Up weights
        w_routed_down_t: cute.Tensor,  # e4m3 (I, H, E) view of the (E, I, H) transposed Down weights
        w_routed_down_t_sc: cute.Tensor,  # e8m0 scales of the transposed Down weights
        x_fp8_routed: cute.Tensor,  # e4m3 (M, H) replay dispatch out
        x_sc_routed: cute.Tensor,  # e8m0 scales of x_fp8_routed
        x_fp8_t_routed: cute.Tensor,  # e4m3 (H, M) context; a replayed macrobatch's stream rewrites it in place
        x_sc_t_routed: cute.Tensor,  # e8m0 scales of x_fp8_t_routed
        gate_routed: cute.Tensor,  # bf16 (M, I) Gate context (the forward's; each replay overwrites it)
        up_routed: cute.Tensor,  # bf16 (M, I) Up context (the forward's; each replay overwrites it)
        hidden_fp8_routed: cute.Tensor,  # e4m3 (M, I) replay SwiGLU out
        hidden_sc_routed: cute.Tensor,  # e8m0 scales of hidden_fp8_routed
        hidden_fp8_t_routed: cute.Tensor,  # e4m3 (I, M) context
        hidden_sc_t_routed: cute.Tensor,  # e8m0 scales of hidden_fp8_t_routed
        d_y_fp8_routed: cute.Tensor,  # e4m3 (M, H) reverse-combine out
        d_y_sc_routed: cute.Tensor,  # e8m0 scales of d_y_fp8_routed
        d_y_fp8_t_routed: cute.Tensor,  # e4m3 (H, M)
        d_y_sc_t_routed: cute.Tensor,  # e8m0 scales of d_y_fp8_t_routed
        d_hidden_routed: cute.Tensor,  # bf16 (M, I), not written (dH stays in the Down dgrad epilogue)
        d_x_routed: cute.Tensor,  # bf16 (M, H) out
        d_gate_fp8_routed: cute.Tensor,  # e4m3 (M, I) out
        d_gate_sc_routed: cute.Tensor,  # e8m0 scales of d_gate_fp8_routed
        d_gate_fp8_t_routed: cute.Tensor,  # e4m3 (I, M)
        d_gate_sc_t_routed: cute.Tensor,  # e8m0 scales of d_gate_fp8_t_routed
        d_up_fp8_routed: cute.Tensor,  # e4m3 (M, I) out
        d_up_sc_routed: cute.Tensor,  # e8m0 scales of d_up_fp8_routed
        d_up_fp8_t_routed: cute.Tensor,  # e4m3 (I, M)
        d_up_sc_t_routed: cute.Tensor,  # e8m0 scales of d_up_fp8_t_routed
        d_w_routed_gate: cute.Tensor,  # bf16 (I, H, E) view of the (E, I, H) out
        d_w_routed_up: cute.Tensor,  # bf16 (I, H, E) view of the (E, I, H) out
        d_w_routed_down: cute.Tensor,  # bf16 (H, I, E) view of the (E, H, I) out
        router_weights: cute.Tensor,  # f32 (schedule capacity,): the macrobatch ring rows' router weights (the
        # first macrobatch_size entries; the dY pulls write them)
        d_router_weight_partials: cute.Tensor,  # f32 (M, I / 128)
        # int32 counter (macrobatches,): unused by this kernel (no router-weight preload); the C++ backend uses
        # one word per macrobatch
        router_weights_ready: cute.Tensor,
        d_y_routed_ready: cute.Tensor,  # int32 counter (minibatches + macrobatches,): + the stream's head words
        d_hidden_ready: cute.Tensor,  # int32 counter (row blocks x column blocks,)
        d_gate_up_ready: cute.Tensor,  # int32 counter (row blocks,)
        d_x_routed_ready: cute.Tensor,  # int32 counter (minibatches,)
        replayed_x_routed_ready: cute.Tensor,  # int32 counter (minibatches,)
        replayed_gate_up_ready: cute.Tensor,  # int32 counter (routed row blocks x column blocks,)
        replayed_hidden_ready: cute.Tensor,  # int32 counter (routed row blocks,)
        routed_buffers_done: cute.Tensor,  # int32 counter (minibatches,): ring slot g's routed readers
        wgrad_segment_done: cute.Tensor,  # int32 counter (3 x E x routed weight tiles,): the per-tile Wgrad order
        wgrad_read_consumed: cute.Tensor,  # int32 counter (2 x minibatches,): slot g's Wgrad readers, SwiGLU words
        reverse_dispatch_done: cute.Tensor,  # int32 counter (minibatches,): ring slot g's dX rows pushed
        # The decoder metadata (the BF16 backward's builder, launched before the mega): per minibatch the experts
        # its rows overlap and the expert x macrobatch segments completed in it (prefixes), the segments' experts;
        # the builder's task owner buckets (BF16 task counts) are not read.
        minibatch_expert_offsets: cute.Tensor,
        completed_segment_offsets: cute.Tensor,
        completed_segment_experts: cute.Tensor,
        task_owner_buckets: cute.Tensor,
        tensormaps: cute.Tensor,  # uint8 (ROUTED_TENSORMAPS x 128,): the routed TMA descriptors (_write_tensormaps)
        schedule_capacity: Int32,
        num_local_tokens: Int32,  # T
        intermediate_size: Int32,  # I
        num_local_experts: Int32,  # E
        topk: Int32,
        macrobatch_size: Int32,  # M
        minibatch_size: Int32,
        num_comm_sms: Int32,
        swiglu_limit: Float32,  # clamp limit, 0 when unclamped
        # SiTU-GLU's two betas; unread unless is_situ.
        situ_beta1: Float32,
        situ_beta2: Float32,
        # The Up half's first row when Gate and Up are one combined FC1 passed whole (payloads
        # and scales), 0 otherwise.
        up_row_offset: Int32,
        # (10, num_local_experts) int64 base addresses -- the five weights the dgrad reads
        # (Gate, Up, Gate transposed, Up transposed, Down transposed) and then their five
        # scales -- and the bytes their descriptors live in.  One-element placeholders unless
        # split_weights is set.
        routed_storage_tables: cute.Tensor,
        routed_descriptors: cute.Tensor,
        # Nonzero when routed_descriptors has to be built by this launch: once per set of
        # address tables (persistent_bf16_fwd.RoutedDescriptors).
        build_descriptors: Int32,
        # The Up half's first row inside a combined FC1 weight-gradient buffer -- the caller's
        # main_grad, or this call's own -- 0 when Gate and Up have separate buffers.
        main_grad_up_row_offset: Int32,
        # Resident cluster capacity of the launch stream's partition (_task_claim.resident_clusters).
        max_clusters: Int32,
        stream: cuda.CUstream,
    ) -> None:
        """The backward's launches on ``stream``: the tensormap prologue, the split-weight descriptor
        build when asked for, the mega kernel, then the zeroing of empty experts' weight gradients
        (skipped when accumulating into main_grad).

        Arguments, in groups (``make_mega_args_mxfp8_bwd`` builds them in this order; T / I / E / M
        are the local tokens, intermediate, local experts and macrobatch size, H the shared hidden and
        Hr the routed hidden -- both read from the tensors, not arguments -- "view" a torch view of the
        named buffer, "out" an output):

        * the five peer address tables (int64 ``(ep_size,)``) of x, dY, routed dX, the router
          weights and their gradient partials, then the schedule (``peer_rank``,
          ``peer_token_idx``, ``num_tokens``, ``tokens_per_expert``);
        * the shared expert: x and dY with their transposes, the context's Gate / Up / Hidden,
          the three BF16 weights, the six BF16 outputs (d_hidden / d_gate / d_up with the two
          transposed gradient views, d_x) and the three weight gradients;
        * the routed weights: Gate / Up e4m3 with scales, their transposes, the transposed Down;
        * the routed MXFP8 context and scratch (x, Gate, Up, Hidden, dY in e4m3 + e8m0, normal and
          transposed), d_hidden / d_x, the quantized d_gate / d_up and the three weight gradients;
        * the router weights of the macrobatch and the router-weight partials;
        * the twelve counters and the four decoder-metadata arrays (``persistent_mxfp8_bwd._COUNTERS`` order) and
          the tensormap buffer;
        * the runtime scalars (schedule capacity, geometry, batch sizes, comm SMs, clamp limit, the
          SiTU betas, the combined-FC1 row offsets), the split-weight tables and descriptors, and
          the stream.
        """
        self._launch(
            x_peer_table,
            d_y_peer_table,
            d_x_peer_table,
            router_peer_table,
            d_router_peer_table,
            schedule_peer_rank,
            schedule_peer_token_idx,
            num_tokens,
            tokens_per_expert,
            valid_tokens_per_expert,
            x_shared,
            x_shared_ht,
            d_y_shared,
            d_y_shared_ht,
            gate_shared,
            up_shared,
            hidden_shared_it,
            w_shared_gate_hi,
            w_shared_up_hi,
            w_shared_down_ih,
            d_hidden_shared,
            d_gate_shared,
            d_up_shared,
            d_gate_shared_it,
            d_up_shared_it,
            d_x_shared,
            d_w_shared_gate,
            d_w_shared_up,
            d_w_shared_down,
            w_routed_gate,
            w_routed_gate_sc,
            w_routed_up,
            w_routed_up_sc,
            w_routed_gate_t,
            w_routed_gate_t_sc,
            w_routed_up_t,
            w_routed_up_t_sc,
            w_routed_down_t,
            w_routed_down_t_sc,
            x_fp8_routed,
            x_sc_routed,
            x_fp8_t_routed,
            x_sc_t_routed,
            gate_routed,
            up_routed,
            hidden_fp8_routed,
            hidden_sc_routed,
            hidden_fp8_t_routed,
            hidden_sc_t_routed,
            d_y_fp8_routed,
            d_y_sc_routed,
            d_y_fp8_t_routed,
            d_y_sc_t_routed,
            d_hidden_routed,
            d_x_routed,
            d_gate_fp8_routed,
            d_gate_sc_routed,
            d_gate_fp8_t_routed,
            d_gate_sc_t_routed,
            d_up_fp8_routed,
            d_up_sc_routed,
            d_up_fp8_t_routed,
            d_up_sc_t_routed,
            d_w_routed_gate,
            d_w_routed_up,
            d_w_routed_down,
            router_weights,
            d_router_weight_partials,
            router_weights_ready,
            d_y_routed_ready,
            d_hidden_ready,
            d_gate_up_ready,
            d_x_routed_ready,
            replayed_x_routed_ready,
            replayed_gate_up_ready,
            replayed_hidden_ready,
            routed_buffers_done,
            wgrad_segment_done,
            wgrad_read_consumed,
            reverse_dispatch_done,
            minibatch_expert_offsets,
            completed_segment_offsets,
            completed_segment_experts,
            task_owner_buckets,
            tensormaps,
            schedule_capacity,
            num_local_tokens,
            intermediate_size,
            num_local_experts,
            topk,
            macrobatch_size,
            minibatch_size,
            num_comm_sms,
            swiglu_limit,
            situ_beta1,
            situ_beta2,
            up_row_offset,
            routed_storage_tables,
            routed_descriptors,
            build_descriptors,
            main_grad_up_row_offset,
            max_clusters,
            stream,
        )

    def _launch(
        self,
        x_peer_table: cute.Tensor,
        d_y_peer_table: cute.Tensor,
        d_x_peer_table: cute.Tensor,
        router_peer_table: cute.Tensor,
        d_router_peer_table: cute.Tensor,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        num_tokens: cute.Tensor,
        tokens_per_expert: cute.Tensor,
        valid_tokens_per_expert: cute.Tensor,
        x_shared: cute.Tensor,
        x_shared_ht: cute.Tensor,
        d_y_shared: cute.Tensor,
        d_y_shared_ht: cute.Tensor,
        gate_shared: cute.Tensor,
        up_shared: cute.Tensor,
        hidden_shared_it: cute.Tensor,
        w_shared_gate_hi: cute.Tensor,
        w_shared_up_hi: cute.Tensor,
        w_shared_down_ih: cute.Tensor,
        d_hidden_shared: cute.Tensor,
        d_gate_shared: cute.Tensor,
        d_up_shared: cute.Tensor,
        d_gate_shared_it: cute.Tensor,
        d_up_shared_it: cute.Tensor,
        d_x_shared: cute.Tensor,
        d_w_shared_gate: cute.Tensor,
        d_w_shared_up: cute.Tensor,
        d_w_shared_down: cute.Tensor,
        w_routed_gate: cute.Tensor,
        w_routed_gate_sc: cute.Tensor,
        w_routed_up: cute.Tensor,
        w_routed_up_sc: cute.Tensor,
        w_routed_gate_t: cute.Tensor,
        w_routed_gate_t_sc: cute.Tensor,
        w_routed_up_t: cute.Tensor,
        w_routed_up_t_sc: cute.Tensor,
        w_routed_down_t: cute.Tensor,
        w_routed_down_t_sc: cute.Tensor,
        x_fp8_routed: cute.Tensor,
        x_sc_routed: cute.Tensor,
        x_fp8_t_routed: cute.Tensor,
        x_sc_t_routed: cute.Tensor,
        gate_routed: cute.Tensor,
        up_routed: cute.Tensor,
        hidden_fp8_routed: cute.Tensor,
        hidden_sc_routed: cute.Tensor,
        hidden_fp8_t_routed: cute.Tensor,
        hidden_sc_t_routed: cute.Tensor,
        d_y_fp8_routed: cute.Tensor,
        d_y_sc_routed: cute.Tensor,
        d_y_fp8_t_routed: cute.Tensor,
        d_y_sc_t_routed: cute.Tensor,
        d_hidden_routed: cute.Tensor,
        d_x_routed: cute.Tensor,
        d_gate_fp8_routed: cute.Tensor,
        d_gate_sc_routed: cute.Tensor,
        d_gate_fp8_t_routed: cute.Tensor,
        d_gate_sc_t_routed: cute.Tensor,
        d_up_fp8_routed: cute.Tensor,
        d_up_sc_routed: cute.Tensor,
        d_up_fp8_t_routed: cute.Tensor,
        d_up_sc_t_routed: cute.Tensor,
        d_w_routed_gate: cute.Tensor,
        d_w_routed_up: cute.Tensor,
        d_w_routed_down: cute.Tensor,
        router_weights: cute.Tensor,
        d_router_weight_partials: cute.Tensor,
        router_weights_ready: cute.Tensor,
        d_y_routed_ready: cute.Tensor,
        d_hidden_ready: cute.Tensor,
        d_gate_up_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        replayed_gate_up_ready: cute.Tensor,
        replayed_hidden_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        wgrad_segment_done: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        reverse_dispatch_done: cute.Tensor,
        minibatch_expert_offsets: cute.Tensor,
        completed_segment_offsets: cute.Tensor,
        completed_segment_experts: cute.Tensor,
        task_owner_buckets: cute.Tensor,
        tensormaps: cute.Tensor,
        schedule_capacity: Int32,
        num_local_tokens: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        topk: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        num_comm_sms: Int32,
        swiglu_limit: Float32,
        situ_beta1: Float32,
        situ_beta2: Float32,
        up_row_offset: Int32,
        routed_storage_tables: cute.Tensor,
        routed_descriptors: cute.Tensor,
        build_descriptors: Int32,
        main_grad_up_row_offset: Int32,
        max_clusters: Int32,
        stream: cuda.CUstream,
        e4m3_context: Optional[tuple] = None,
        shared_mxfp8_extras: Optional[tuple] = None,
    ) -> None:
        """Host half: collectives, TMA atoms (``_B`` / ``_S`` lists), the capacity grid, the launches.

        ``e4m3_context``: ``(gate_e4m3, gate_scales, up_e4m3, up_scales)`` in the e4m3-context variant (whose
        ``gate_routed`` / ``up_routed`` are the BF16 replay ring), ``None`` with the BF16 context.

        Shared-expert views are BF16 (``*_ht`` / ``*_it``: transposed views, ``*_hi``
        / ``*_ih``: the weights as its B operands); routed weights and Wgrads are ``(N, K, E)``
        / ``(M, N, E)`` views of the ``(E, ., .)`` tensors; scales are 512 B tiles.

        A combined FC1 hands Gate and Up the same scale tensors and tells them apart by offset.
        The halves sit on the rowwise scale's M-block axis, as in the forward, but on the
        transposed scale's K-block axis -- transposing the weight makes the combined 2I the
        contraction dimension -- so the two scales take different offsets.
        """
        _B, _S = self.POSITIONS
        abt, atb, routed = self.abt, self.atb, self.routed
        if cutlass.const_expr(not self.has_shared):
            # The kernel reads num_local_tokens as the shared expert's rows alone: its task counts
            # and the readiness counters' offset past the shared row blocks.  A routed-only layer
            # has none.
            num_local_tokens = Int32(0)
        if cutlass.const_expr(self.SHARED_MXFP8):
            abt.configure(d_x_shared, d_x_shared, d_hidden_shared)
            atb.configure(d_x_shared, d_x_shared, d_w_shared_down)
        else:
            abt.configure(d_y_shared, w_shared_down_ih, d_hidden_shared)
            atb.configure(d_y_shared_ht, hidden_shared_it, d_w_shared_down)
        # w_routed_gate is the rowwise weight, K-major whichever layout the transposed ones are in.
        # One expert's matrix: split allocations are that already, grouped ones slice the L mode.
        gate_one = w_routed_gate
        down_t_one = w_routed_down_t
        if cutlass.const_expr(not self.split_weights):
            gate_one = w_routed_gate[None, None, 0]
            down_t_one = w_routed_down_t[None, None, 0]
        routed.configure(d_y_fp8_routed, gate_one, d_hidden_routed)
        if cutlass.const_expr(self.native_columnwise):
            self.routed_mn.configure(d_y_fp8_routed, down_t_one, d_hidden_routed)
        abt_a_layout = cute.slice_(abt.a_smem_layout_staged, (None, None, None, 0))
        abt_b_layout = cute.slice_(abt.b_smem_layout_staged, (None, None, None, 0))
        atb_a_layout = cute.slice_(atb.a_smem_layout_staged, (None, None, None, 0))
        atb_b_layout = cute.slice_(atb.b_smem_layout_staged, (None, None, None, 0))
        abt.num_tma_load_bytes = (cute.size_in_bytes(BFloat16, abt_a_layout) + cute.size_in_bytes(BFloat16, abt_b_layout)) * CLUSTER_SIZE
        atb.num_tma_load_bytes = (cute.size_in_bytes(BFloat16, atb_a_layout) + cute.size_in_bytes(BFloat16, atb_b_layout)) * CLUSTER_SIZE
        # One A/B ring, one transaction count: BF16 64-K and e4m3 128-K tiles are both 16 KiB.
        assert abt.num_tma_load_bytes == atb.num_tma_load_bytes == routed.num_tma_load_bytes
        assert abt.num_tmem_alloc_cols == atb.num_tmem_alloc_cols
        # The shared reduce-add positions are the lists' tail, in the accumulating variant only.
        pairs = [None] * (_B.COUNT if self.accumulate_wgrad else _B.SH_WD_DOWN_ADD)

        def a_pair(collective, layout, tensor):
            return cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(collective.cta_group),
                tensor,
                layout,
                collective.mma_tiler,
                collective.tiled_mma,
                collective.cluster_layout_vmnk.shape,
            )

        def b_pair(collective, layout, tensor):
            return cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(collective.cta_group),
                tensor,
                layout,
                collective.mma_tiler,
                collective.tiled_mma,
                collective.cluster_layout_vmnk.shape,
            )

        def epi_pair(collective, tensor, op_type):
            return collective._make_tma_epi_atoms_and_tensors(tensor, collective.epi_smem_layout_staged, collective.epi_tile, op_type=op_type)

        def tile_pair(op, tensor, columns):
            return cpasync.make_tiled_tma_atom(op, tensor, cute.make_layout((SWIGLU_TILE, columns), stride=(columns, 1)), (SWIGLU_TILE, columns))

        routed_a_layout = cute.slice_(routed.a_smem_layout_staged, (None, None, None, 0))
        routed_b_layout = cute.slice_(routed.b_smem_layout_staged, (None, None, None, 0))
        sfa_layout = cute.slice_(routed.sfa_smem_layout_staged, (None, None, None, 0))
        sfb_layout = cute.slice_(routed.sfb_smem_layout_staged, (None, None, None, 0))
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(routed.cluster_shape_mnk, routed.tiled_mma.thr_id)
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(routed.cluster_shape_mnk, routed.tiled_mma.thr_id)

        sh_sf_atoms = None
        sh_sf_tensors = None
        sh_extra_tensors = None
        sh_swiglu_t_atoms = None
        sh_swiglu_t_tensors = None
        sh_replay_ctx = None
        sh_replay_tm_atoms = ()
        if cutlass.const_expr(self.SHARED_MXFP8):
            for position, tensor in (
                (_B.SH_A_D_Y, d_y_shared),
                (_B.SH_A_D_GATE, d_gate_shared),
                (_B.SH_A_D_UP, d_up_shared),
                (_B.SH_WA_D_Y, d_y_shared_ht),
                (_B.SH_WA_D_GATE, d_gate_shared_it),
                (_B.SH_WA_D_UP, d_up_shared_it),
            ):
                pairs[position] = a_pair(routed, routed_a_layout, tensor)
            for position, tensor in (
                (_B.SH_B_DOWN, w_shared_down_ih),
                (_B.SH_B_GATE, w_shared_gate_hi),
                (_B.SH_B_UP, w_shared_up_hi),
                (_B.SH_WB_HIDDEN, hidden_shared_it),
                (_B.SH_WB_X, x_shared_ht),
            ):
                pairs[position] = b_pair(routed, routed_b_layout, tensor)
            pairs[_B.SH_D_D_HIDDEN] = epi_pair(abt, d_hidden_shared, "store")
            pairs[_B.SH_D_D_X] = epi_pair(abt, d_x_shared, "store")
            for position, tensor in ((_B.SH_WD_DOWN, d_w_shared_down), (_B.SH_WD_GATE, d_w_shared_gate), (_B.SH_WD_UP, d_w_shared_up)):
                pairs[position] = epi_pair(atb if self.accumulate_wgrad else abt, tensor, "store")
            if self.accumulate_wgrad:
                for position, tensor in ((_B.SH_WD_DOWN_ADD, d_w_shared_down), (_B.SH_WD_GATE_ADD, d_w_shared_gate), (_B.SH_WD_UP_ADD, d_w_shared_up)):
                    pairs[position] = epi_pair(atb, tensor, "add")
            store_op, load_op = cpasync.CopyBulkTensorTileS2GOp(), cpasync.CopyBulkTensorTileG2SOp()
            if cutlass.const_expr(self.E4M3_CONTEXT):
                for position, op, tensor in (
                    (_B.SH_L_GATE, load_op, gate_shared),
                    (_B.SH_L_UP, load_op, up_shared),
                    (_B.SH_L_D_HIDDEN, load_op, d_hidden_shared),
                    (_B.SH_T_D_GATE, store_op, d_gate_shared),
                    (_B.SH_T_D_UP, store_op, d_up_shared),
                ):
                    pairs[position] = tile_pair(op, tensor, SWIGLU_TILE)
                t_gate_pair = tile_pair(store_op, d_gate_shared_it, SWIGLU_TILE)
                t_up_pair = tile_pair(store_op, d_up_shared_it, SWIGLU_TILE)
                sh_swiglu_t_atoms = [t_gate_pair[0], t_up_pair[0]]
                sh_swiglu_t_tensors = [t_gate_pair[1], t_up_pair[1]]
            else:
                # Unused under BF16 context (fused SHARED_DOWN_DGRAD epilogue); keep valid placeholder atoms.
                for position, op in (
                    (_B.SH_L_GATE, load_op),
                    (_B.SH_L_UP, load_op),
                    (_B.SH_L_D_HIDDEN, load_op),
                    (_B.SH_T_D_GATE, store_op),
                    (_B.SH_T_D_UP, store_op),
                ):
                    pairs[position] = tile_pair(op, d_hidden_shared, SWIGLU_TILE)
            (
                d_y_sc_sh,
                d_y_sc_t_sh,
                x_sc_t_sh,
                hidden_sc_t_sh,
                w_sh_down_t_sc,
                w_sh_gate_t_sc,
                w_sh_up_t_sc,
                d_gate_sc_sh,
                d_gate_sc_t_sh,
                d_up_sc_sh,
                d_up_sc_t_sh,
            ) = shared_mxfp8_extras[:11]
            sf_pairs = (
                [
                    cute.nvgpu.make_tiled_tma_atom_A(
                        sfa_op,
                        mxgemm.scale_operand(sc, t.shape),
                        sfa_layout,
                        routed.mma_tiler,
                        routed.tiled_mma,
                        routed.cluster_layout_vmnk.shape,
                        internal_type=cutlass.Int16,
                    )
                    for sc, t in ((d_y_sc_sh, d_y_shared), (d_gate_sc_sh, d_gate_shared), (d_up_sc_sh, d_up_shared))
                ]
                + [
                    cute.nvgpu.make_tiled_tma_atom_B(
                        sfb_op,
                        mxgemm.scale_operand(sc, t.shape),
                        sfb_layout,
                        routed.mma_tiler_sfb,
                        routed.tiled_mma_sfb,
                        routed.cluster_layout_sfb_vmnk.shape,
                        internal_type=cutlass.Int16,
                    )
                    for sc, t in ((w_sh_down_t_sc, w_shared_down_ih), (w_sh_gate_t_sc, w_shared_gate_hi), (w_sh_up_t_sc, w_shared_up_hi))
                ]
                + [
                    cute.nvgpu.make_tiled_tma_atom_A(
                        sfa_op,
                        mxgemm.scale_operand(sc, t.shape),
                        sfa_layout,
                        routed.mma_tiler,
                        routed.tiled_mma,
                        routed.cluster_layout_vmnk.shape,
                        internal_type=cutlass.Int16,
                    )
                    for sc, t in ((d_y_sc_t_sh, d_y_shared_ht), (d_gate_sc_t_sh, d_gate_shared_it), (d_up_sc_t_sh, d_up_shared_it))
                ]
                + [
                    cute.nvgpu.make_tiled_tma_atom_B(
                        sfb_op,
                        mxgemm.scale_operand(sc, t.shape),
                        sfb_layout,
                        routed.mma_tiler_sfb,
                        routed.tiled_mma_sfb,
                        routed.cluster_layout_sfb_vmnk.shape,
                        internal_type=cutlass.Int16,
                    )
                    for sc, t in ((hidden_sc_t_sh, hidden_shared_it), (x_sc_t_sh, x_shared_ht))
                ]
            )
            sh_sf_atoms = [p[0] for p in sf_pairs]
            sh_sf_tensors = [p[1] for p in sf_pairs]
            replay_gate_sh_bf16 = gate_shared
            replay_up_sh_bf16 = up_shared
            if cutlass.const_expr(self.recompute_shared_context):
                replay_base = 13 if self.E4M3_CONTEXT else 11
                x_fp8_sh, x_sc_sh, w_sh_gate, w_sh_gate_sc, w_sh_up, w_sh_up_sc = shared_mxfp8_extras[replay_base : replay_base + 6]
                if cutlass.const_expr(self.E4M3_CONTEXT):
                    replay_gate_sh_bf16 = shared_mxfp8_extras[replay_base + 6]
                    replay_up_sh_bf16 = shared_mxfp8_extras[replay_base + 7]
                a_x_sh_pair = a_pair(routed, routed_a_layout, x_fp8_sh)
                b_gate_sh_pair = b_pair(routed, routed_b_layout, w_sh_gate)
                b_up_sh_pair = b_pair(routed, routed_b_layout, w_sh_up)
                sfa_x_sh_pair = cute.nvgpu.make_tiled_tma_atom_A(
                    sfa_op,
                    mxgemm.scale_operand(x_sc_sh, x_fp8_sh.shape),
                    sfa_layout,
                    routed.mma_tiler,
                    routed.tiled_mma,
                    routed.cluster_layout_vmnk.shape,
                    internal_type=cutlass.Int16,
                )
                sfb_gate_sh_pair = cute.nvgpu.make_tiled_tma_atom_B(
                    sfb_op,
                    mxgemm.scale_operand(w_sh_gate_sc, w_sh_gate.shape),
                    sfb_layout,
                    routed.mma_tiler_sfb,
                    routed.tiled_mma_sfb,
                    routed.cluster_layout_sfb_vmnk.shape,
                    internal_type=cutlass.Int16,
                )
                sfb_up_sh_pair = cute.nvgpu.make_tiled_tma_atom_B(
                    sfb_op,
                    mxgemm.scale_operand(w_sh_up_sc, w_sh_up.shape),
                    sfb_layout,
                    routed.mma_tiler_sfb,
                    routed.tiled_mma_sfb,
                    routed.cluster_layout_sfb_vmnk.shape,
                    internal_type=cutlass.Int16,
                )
                d_gate_sh_pair = epi_pair(abt, replay_gate_sh_bf16, "store")
                d_up_sh_pair = epi_pair(abt, replay_up_sh_bf16, "store")
                sh_replay_tm_atoms = (
                    a_x_sh_pair[0],
                    b_gate_sh_pair[0],
                    b_up_sh_pair[0],
                    sfa_x_sh_pair[0],
                    sfb_gate_sh_pair[0],
                    sfb_up_sh_pair[0],
                    d_gate_sh_pair[0],
                    d_up_sh_pair[0],
                )
                sh_replay_ctx = [
                    a_x_sh_pair[0],
                    a_x_sh_pair[1],
                    b_gate_sh_pair[0],
                    b_gate_sh_pair[1],
                    sfa_x_sh_pair[0],
                    sfa_x_sh_pair[1],
                    sfb_gate_sh_pair[0],
                    sfb_gate_sh_pair[1],
                    d_gate_sh_pair[0],
                    d_gate_sh_pair[1],
                ]
                if cutlass.const_expr(self.E4M3_CONTEXT):
                    t_gate_sh_pair = tile_pair(store_op, gate_shared, gemm.EPILOGUE_N)
                    t_up_sh_pair = tile_pair(store_op, up_shared, gemm.EPILOGUE_N)
                    sh_replay_ctx = sh_replay_ctx + [
                        t_gate_sh_pair[0],
                        t_gate_sh_pair[1],
                        shared_mxfp8_extras[11],
                        t_up_sh_pair[0],
                        t_up_sh_pair[1],
                        shared_mxfp8_extras[12],
                    ]
            if cutlass.const_expr(self.E4M3_CONTEXT):
                gate_sc_sh, up_sc_sh = shared_mxfp8_extras[11], shared_mxfp8_extras[12]
                sh_extra_tensors = [
                    d_gate_shared,
                    d_up_shared,
                    d_gate_sc_sh,
                    d_up_sc_sh,
                    d_gate_shared_it,
                    d_up_shared_it,
                    hidden_shared_it,
                    d_gate_sc_t_sh,
                    d_up_sc_t_sh,
                    hidden_sc_t_sh,
                    gate_shared,
                    up_shared,
                    gate_sc_sh,
                    up_sc_sh,
                    replay_gate_sh_bf16,
                    replay_up_sh_bf16,
                ]
            else:
                sh_extra_tensors = [
                    d_gate_shared,
                    d_up_shared,
                    d_gate_sc_sh,
                    d_up_sc_sh,
                    d_gate_shared_it,
                    d_up_shared_it,
                    hidden_shared_it,
                    d_gate_sc_t_sh,
                    d_up_sc_t_sh,
                    hidden_sc_t_sh,
                    gate_shared,
                    up_shared,
                ]
        else:
            for position, tensor in ((_B.SH_A_D_Y, d_y_shared), (_B.SH_A_D_GATE, d_gate_shared), (_B.SH_A_D_UP, d_up_shared)):
                pairs[position] = a_pair(abt, abt_a_layout, tensor)
            for position, tensor in ((_B.SH_B_DOWN, w_shared_down_ih), (_B.SH_B_GATE, w_shared_gate_hi), (_B.SH_B_UP, w_shared_up_hi)):
                pairs[position] = b_pair(abt, abt_b_layout, tensor)
            pairs[_B.SH_D_D_HIDDEN] = epi_pair(abt, d_hidden_shared, "store")
            pairs[_B.SH_D_D_X] = epi_pair(abt, d_x_shared, "store")
            for position, tensor in ((_B.SH_WA_D_Y, d_y_shared_ht), (_B.SH_WA_D_GATE, d_gate_shared_it), (_B.SH_WA_D_UP, d_up_shared_it)):
                pairs[position] = a_pair(atb, atb_a_layout, tensor)
            pairs[_B.SH_WB_HIDDEN] = b_pair(atb, atb_b_layout, hidden_shared_it)
            pairs[_B.SH_WB_X] = b_pair(atb, atb_b_layout, x_shared_ht)
            for position, tensor in ((_B.SH_WD_DOWN, d_w_shared_down), (_B.SH_WD_GATE, d_w_shared_gate), (_B.SH_WD_UP, d_w_shared_up)):
                pairs[position] = epi_pair(atb, tensor, "store")
            if self.accumulate_wgrad:
                for position, tensor in ((_B.SH_WD_DOWN_ADD, d_w_shared_down), (_B.SH_WD_GATE_ADD, d_w_shared_gate), (_B.SH_WD_UP_ADD, d_w_shared_up)):
                    pairs[position] = epi_pair(atb, tensor, "add")
            if cutlass.const_expr(self.recompute_shared_context):
                w_sh_gate_ih = cute.make_tensor(
                    w_shared_gate_hi.iterator,
                    cute.make_layout((w_shared_gate_hi.shape[1], w_shared_gate_hi.shape[0]), stride=(w_shared_gate_hi.stride[1], w_shared_gate_hi.stride[0])),
                )
                w_sh_up_ih = cute.make_tensor(
                    w_shared_up_hi.iterator,
                    cute.make_layout((w_shared_up_hi.shape[1], w_shared_up_hi.shape[0]), stride=(w_shared_up_hi.stride[1], w_shared_up_hi.stride[0])),
                )
                hidden_shared_ti = cute.make_tensor(
                    hidden_shared_it.iterator,
                    cute.make_layout((hidden_shared_it.shape[1], hidden_shared_it.shape[0]), stride=(hidden_shared_it.stride[1], hidden_shared_it.stride[0])),
                )
                sr = self.shared_replay
                sr.configure(x_shared, w_sh_gate_ih, gate_shared)
                sr_a_layout = cute.slice_(sr.a_smem_layout_staged, (None, None, None, 0))
                sr_b_layout = cute.slice_(sr.b_smem_layout_staged, (None, None, None, 0))
                sr.num_tma_load_bytes = (cute.size_in_bytes(BFloat16, sr_a_layout) + cute.size_in_bytes(BFloat16, sr_b_layout)) * CLUSTER_SIZE
                assert sr.num_tma_load_bytes == abt.num_tma_load_bytes
                assert sr.epi_tile == abt.epi_tile
                sr_pairs = (
                    a_pair(sr, sr_a_layout, x_shared),
                    b_pair(sr, sr_b_layout, w_sh_gate_ih),
                    b_pair(sr, sr_b_layout, w_sh_up_ih),
                    epi_pair(sr, gate_shared, "store"),
                    epi_pair(sr, up_shared, "store"),
                )
                sh_replay_ctx = [
                    sr.tiled_mma,
                    sr.a_smem_layout_staged,
                    sr.b_smem_layout_staged,
                    [p[0] for p in sr_pairs],
                    [p[1] for p in sr_pairs],
                    hidden_shared_ti,
                ]
            # The SwiGLU-backward tiles (swizzled 128 x 128, two stages).
            swiglu_bwd_layout = utils.make_smem_layout_epi(BFloat16, LayoutEnum.ROW_MAJOR, (SWIGLU_TILE, SWIGLU_TILE), SWIGLU_BWD_STAGES)
            swiglu_tile_layout = cute.select(swiglu_bwd_layout, mode=[0, 1])
            for position, tensor, op in (
                (_B.SH_L_GATE, gate_shared, cpasync.CopyBulkTensorTileG2SOp()),
                (_B.SH_L_UP, up_shared, cpasync.CopyBulkTensorTileG2SOp()),
                (_B.SH_L_D_HIDDEN, d_hidden_shared, cpasync.CopyBulkTensorTileG2SOp()),
                (_B.SH_T_D_GATE, d_gate_shared, cpasync.CopyBulkTensorTileS2GOp()),
                (_B.SH_T_D_UP, d_up_shared, cpasync.CopyBulkTensorTileS2GOp()),
            ):
                pairs[position] = cpasync.make_tiled_tma_atom(op, tensor, swiglu_tile_layout, (SWIGLU_TILE, SWIGLU_TILE))
        # The forward's swizzled SwiGLU tiles (three stages) for the replayed Gate / Up ring.
        swiglu_fwd_layout = utils.make_smem_layout_epi(BFloat16, LayoutEnum.ROW_MAJOR, (SWIGLU_TILE, SWIGLU_TILE), SWIGLU_FWD_STAGES)
        for position, tensor in ((_B.L_REPLAY_GATE, gate_routed), (_B.L_REPLAY_UP, up_routed)):
            pairs[position] = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), tensor, cute.select(swiglu_fwd_layout, mode=[0, 1]), (SWIGLU_TILE, SWIGLU_TILE)
            )
        # Routed e4m3 operands (K-major) and their scales.
        for position, tensor, scales in (
            (_B.A_X, x_fp8_routed, x_sc_routed),
            (_B.A_D_Y, d_y_fp8_routed, d_y_sc_routed),
            (_B.A_D_GATE, d_gate_fp8_routed, d_gate_sc_routed),
            (_B.A_D_UP, d_up_fp8_routed, d_up_sc_routed),
            (_B.A_D_Y_T, d_y_fp8_t_routed, d_y_sc_t_routed),
            (_B.A_D_GATE_T, d_gate_fp8_t_routed, d_gate_sc_t_routed),
            (_B.A_D_UP_T, d_up_fp8_t_routed, d_up_sc_t_routed),
        ):
            pairs[position] = a_pair(routed, routed_a_layout, tensor)
            pairs[position + SFA_OF] = cute.nvgpu.make_tiled_tma_atom_A(
                sfa_op,
                mxgemm.scale_operand(scales, tensor.shape),
                sfa_layout,
                routed.mma_tiler,
                routed.tiled_mma,
                routed.cluster_layout_vmnk.shape,
                internal_type=cutlass.Int16,
            )
        # The transposed weights are the MN-major operands when the columnwise payload is native;
        # the scales are the same either way, so only the data atom changes collective.
        routed_mn_b_layout = routed_b_layout
        if cutlass.const_expr(self.native_columnwise):
            routed_mn_b_layout = cute.slice_(self.routed_mn.b_smem_layout_staged, (None, None, None, 0))
        transposed_weights = (_B.B_DOWN_T, _B.B_GATE_T, _B.B_UP_T)
        for position, tensor, scales in (
            (_B.B_GATE, w_routed_gate, w_routed_gate_sc),
            (_B.B_UP, w_routed_up, w_routed_up_sc),
            (_B.B_DOWN_T, w_routed_down_t, w_routed_down_t_sc),
            (_B.B_GATE_T, w_routed_gate_t, w_routed_gate_t_sc),
            (_B.B_UP_T, w_routed_up_t, w_routed_up_t_sc),
            (_B.B_HIDDEN_T, hidden_fp8_t_routed, hidden_sc_t_routed),
            (_B.B_X_T, x_fp8_t_routed, x_sc_t_routed),
        ):
            # The whole scale: a combined FC1's Up half is a coordinate in the kernel.
            scale_view = mxgemm.scale_operand(scales, tensor.shape)
            if cutlass.const_expr(position == _B.B_UP_T and not self.split_weights):
                # Except the Up weight the dgrad reads transposed, where the combined 2I is the contraction
                # axis and Up starts up_row_offset = I columns along it (0 for separate weights, which keep
                # their shape): payload and scale get Up's own (H, I, E) view here, once per launch, so the
                # dgrad's K loop tiles them from 0 as it tiles separate weights, instead of adding the offset
                # to every K tile's coordinate.  MOK's transposed payload and TransformerEngine's native one
                # alike: the offset runs along the operand's K mode, whatever its stride.  (Split weights
                # have no such view and keep the coordinate, see _routed_gemm.)
                scale_view = mxgemm.scale_operand(scales, tensor.shape, k_offset=up_row_offset)
                tensor = cute.make_tensor(
                    tensor.iterator + Int64(up_row_offset) * Int64(tensor.stride[1]),
                    cute.make_layout((tensor.shape[0], Int32(tensor.shape[1]) - up_row_offset, tensor.shape[2]), stride=tensor.stride),
                )
            if cutlass.const_expr(self.native_columnwise) and position in transposed_weights:
                pairs[position] = b_pair(self.routed_mn, routed_mn_b_layout, tensor)
            else:
                pairs[position] = b_pair(routed, routed_b_layout, tensor)
            pairs[position + SFB_OF] = cute.nvgpu.make_tiled_tma_atom_B(
                sfb_op, scale_view, sfb_layout, routed.mma_tiler_sfb, routed.tiled_mma_sfb, routed.cluster_layout_sfb_vmnk.shape, internal_type=cutlass.Int16
            )
        # Routed BF16 outputs through the ABt collective's D3 epilogue.
        for position, tensor, op_type in (
            (_B.D_D_HIDDEN, d_hidden_routed, "store"),
            (_B.D_D_X, d_x_routed, "store"),
            (_B.D_GATE, gate_routed, "store"),
            (_B.D_UP, up_routed, "store"),
        ):
            pairs[position] = epi_pair(abt, tensor, op_type)
        # The routed weight gradients' destinations.  When they accumulate into main_grad their atoms are
        # built with the Wgrad collective, as the shared ones are: its D follows the destination, so a
        # float32 main_grad gets an FP32 epilogue instead of a bfloat16 one.
        w_gate_dst, w_up_dst = d_w_routed_gate, d_w_routed_up
        if cutlass.const_expr(not self.accumulate_wgrad):
            # Fresh gradients of one combined FC1 buffer (Up main_grad_up_row_offset = I rows down; 0 for
            # separate Gate and Up buffers, which keep their shapes): each half gets its own I-row view, so
            # a tail tile's TMA store is clipped at its half instead of running into the next one (Gate's
            # last tile would otherwise overwrite Up's first rows).  Accumulating keeps the whole buffer
            # and the row tile offset: its main_grad is the caller's, and I has to be a multiple of the
            # tile there.
            fc1_rows = Int32(d_w_routed_gate.shape[0]) - main_grad_up_row_offset
            w_gate_dst = cute.make_tensor(d_w_routed_gate.iterator, cute.make_layout((fc1_rows, *d_w_routed_gate.shape[1:]), stride=d_w_routed_gate.stride))
            w_up_dst = cute.make_tensor(
                d_w_routed_up.iterator + Int64(main_grad_up_row_offset) * Int64(d_w_routed_up.stride[0]),
                cute.make_layout((fc1_rows, *d_w_routed_up.shape[1:]), stride=d_w_routed_up.stride),
            )
        for position, tensor, op_type in (
            (_B.D_W_DOWN, d_w_routed_down, "store"),
            (_B.D_W_GATE, w_gate_dst, "store"),
            (_B.D_W_UP, w_up_dst, "store"),
            (_B.D_W_DOWN_ADD, d_w_routed_down, "add"),
            (_B.D_W_GATE_ADD, w_gate_dst, "add"),
            (_B.D_W_UP_ADD, w_up_dst, "add"),
        ):
            # The Wgrad collective when accumulating into main_grad; otherwise the ABt collective's
            # bfloat16 tile, as every other routed task.
            pairs[position] = epi_pair(atb if self.accumulate_wgrad else abt, tensor, op_type)
        store, load = cpasync.CopyBulkTensorTileS2GOp(), cpasync.CopyBulkTensorTileG2SOp()
        if self.E4M3_CONTEXT:
            gate_fp8_routed, gate_sc_routed, up_fp8_routed, up_sc_routed = e4m3_context
            # e4m3 tile stores and SwiGLU-backward tile loads.
            for position, op, tensor, columns in (
                (_B.T_GATE, store, gate_fp8_routed, gemm.EPILOGUE_N),
                (_B.T_UP, store, up_fp8_routed, gemm.EPILOGUE_N),
                (_B.T_HIDDEN, store, hidden_fp8_routed, SWIGLU_TILE),
                (_B.T_HIDDEN_T, store, hidden_fp8_t_routed, SWIGLU_TILE),
                (_B.T_D_GATE, store, d_gate_fp8_routed, SWIGLU_TILE),
                (_B.T_D_UP, store, d_up_fp8_routed, SWIGLU_TILE),
                (_B.T_D_GATE_T, store, d_gate_fp8_t_routed, SWIGLU_TILE),
                (_B.T_D_UP_T, store, d_up_fp8_t_routed, SWIGLU_TILE),
                (_B.L_D_HIDDEN, load, d_hidden_routed, SWIGLU_TILE),
                (_B.L_GATE, load, gate_fp8_routed, SWIGLU_TILE),
                (_B.L_UP, load, up_fp8_routed, SWIGLU_TILE),
            ):
                pairs[position] = tile_pair(op, tensor, columns)
        else:
            # e4m3 tile stores and SwiGLU-backward tile loads (the BF16 Gate / Up context).
            for position, op, tensor, columns in (
                (_B.T_HIDDEN, store, hidden_fp8_routed, SWIGLU_TILE),
                (_B.T_HIDDEN_T, store, hidden_fp8_t_routed, SWIGLU_TILE),
                (_B.T_D_GATE_T, store, d_gate_fp8_t_routed, SWIGLU_TILE),
                (_B.T_D_UP_T, store, d_up_fp8_t_routed, SWIGLU_TILE),
                (_B.L_D_HIDDEN, load, d_hidden_routed, SWIGLU_TILE),
                (_B.L_GATE, load, gate_routed, SWIGLU_TILE),
                (_B.L_UP, load, up_routed, SWIGLU_TILE),
            ):
                pairs[position] = tile_pair(op, tensor, columns)
        assert all(pair is not None for pair in pairs)
        scales = [None] * _S.COUNT
        if self.E4M3_CONTEXT:
            for position, tensor in (
                (_S.D_Y, d_y_sc_routed),
                (_S.D_Y_T, d_y_sc_t_routed),
                (_S.X, x_sc_routed),
                (_S.X_T, x_sc_t_routed),
                (_S.GATE, gate_sc_routed),
                (_S.UP, up_sc_routed),
                (_S.HIDDEN, hidden_sc_routed),
                (_S.HIDDEN_T, hidden_sc_t_routed),
                (_S.D_GATE, d_gate_sc_routed),
                (_S.D_UP, d_up_sc_routed),
                (_S.D_GATE_T, d_gate_sc_t_routed),
                (_S.D_UP_T, d_up_sc_t_routed),
                (_S.D_GATE_FP8, d_gate_fp8_routed),
                (_S.D_UP_FP8, d_up_fp8_routed),
                (_S.D_Y_FP8, d_y_fp8_routed),
                (_S.D_Y_FP8_T, d_y_fp8_t_routed),
                (_S.X_FP8, x_fp8_routed),
                (_S.X_FP8_T, x_fp8_t_routed),
                (_S.D_GATE_FP8_T, d_gate_fp8_t_routed),
                (_S.D_UP_FP8_T, d_up_fp8_t_routed),
                (_S.HIDDEN_FP8_T, hidden_fp8_t_routed),
                (_S.GATE_BF16, gate_fp8_routed),
                (_S.UP_BF16, up_fp8_routed),
                (_S.GATE_SHARED, gate_shared),
                (_S.UP_SHARED, up_shared),
                (_S.D_GATE_SHARED, d_gate_shared),
                (_S.D_UP_SHARED, d_up_shared),
                (_S.REPLAY_GATE_BF16, gate_routed),
                (_S.REPLAY_UP_BF16, up_routed),
            ):
                scales[position] = tensor
        else:
            for position, tensor in (
                (_S.D_Y, d_y_sc_routed),
                (_S.D_Y_T, d_y_sc_t_routed),
                (_S.X, x_sc_routed),
                (_S.X_T, x_sc_t_routed),
                (_S.HIDDEN, hidden_sc_routed),
                (_S.HIDDEN_T, hidden_sc_t_routed),
                (_S.D_GATE, d_gate_sc_routed),
                (_S.D_UP, d_up_sc_routed),
                (_S.D_GATE_T, d_gate_sc_t_routed),
                (_S.D_UP_T, d_up_sc_t_routed),
                (_S.D_GATE_FP8, d_gate_fp8_routed),
                (_S.D_UP_FP8, d_up_fp8_routed),
                (_S.D_Y_FP8, d_y_fp8_routed),
                (_S.D_Y_FP8_T, d_y_fp8_t_routed),
                (_S.X_FP8, x_fp8_routed),
                (_S.X_FP8_T, x_fp8_t_routed),
                (_S.D_GATE_FP8_T, d_gate_fp8_t_routed),
                (_S.D_UP_FP8_T, d_up_fp8_t_routed),
                (_S.HIDDEN_FP8_T, hidden_fp8_t_routed),
                (_S.GATE_BF16, gate_routed),
                (_S.UP_BF16, up_routed),
                (_S.GATE_SHARED, gate_shared),
                (_S.UP_SHARED, up_shared),
                (_S.D_GATE_SHARED, d_gate_shared),
                (_S.D_UP_SHARED, d_up_shared),
            ):
                scales[position] = tensor
        # The two hiddens are the shared input's and d_x_routed's widths (the kernel reads the same tensors), the
        # BF16 backward's shared_hidden_size / routed_hidden_size.  The BF16 backward reads the routed one from
        # x_routed; the MXFP8 backward has no BF16-layout x_routed (its routed x is the e4m3 / scale pair, the
        # transposed context), so the routed dX buffer, the same width, stands in.
        shared_hidden_size = Int32(x_shared.shape[1])
        routed_hidden_size = Int32(d_x_routed.shape[1])
        # The capacity: one cluster per task the schedule's capacity can have; the grid holds at most the clusters the
        # device runs at once (_task_claim), the kernel counts the tasks from the actual token count (_true_clusters).
        _, _, _, shared, _, _, _, routed_tasks, _, replay, _, wgrad_matrix, _ = _task_counts(
            num_local_tokens,
            shared_hidden_size,
            routed_hidden_size,
            intermediate_size,
            num_local_experts,
            minibatch_size,
            self.has_shared,
            self.has_tail,
            False,
            self.recompute_shared_context,
        )
        capacity_minibatches = _ceil_div_i32(schedule_capacity, minibatch_size)
        capacity_macrobatches = _ceil_div_i32(schedule_capacity, macrobatch_size)
        # Wgrad: one task per weight tile and matrix of every expert x macrobatch segment, at most one segment per
        # expert plus one per macrobatch boundary (an expert without rows has one, in minibatch 0).
        segment_capacity = capacity_macrobatches + num_local_experts - Int32(1)
        wgrad = Int32(3) * (wgrad_matrix // num_local_experts) * segment_capacity
        if cutlass.const_expr(self.recompute_forward_context):
            # Every minibatch of the capacity runs the replay tasks, macrobatch 0's included.
            capacity_clusters = num_comm_sms // Int32(CLUSTER_SIZE) + shared + capacity_minibatches * (routed_tasks + replay) + wgrad
        else:
            capacity_clusters = (
                num_comm_sms // Int32(CLUSTER_SIZE)
                + shared
                + capacity_minibatches * routed_tasks
                + (capacity_macrobatches - Int32(1)) * (macrobatch_size // minibatch_size) * replay
                + wgrad
            )
        grid_clusters = cutlass.min(capacity_clusters, max_clusters)
        # The routed (and, when SHARED_MXFP8, shared) TMA descriptors into their global slots.
        if cutlass.const_expr(self.SHARED_MXFP8):
            sh_ab_positions = (
                _B.SH_A_D_Y,
                _B.SH_A_D_GATE,
                _B.SH_A_D_UP,
                _B.SH_B_DOWN,
                _B.SH_B_GATE,
                _B.SH_B_UP,
                _B.SH_WA_D_Y,
                _B.SH_WA_D_GATE,
                _B.SH_WA_D_UP,
                _B.SH_WB_HIDDEN,
                _B.SH_WB_X,
            )
            sh_d_positions = (
                _B.SH_D_D_HIDDEN,
                _B.SH_D_D_X,
                _B.SH_WD_DOWN,
                _B.SH_WD_GATE,
                _B.SH_WD_UP,
                *(
                    _B.SH_WD_DOWN_ADD if self.accumulate_wgrad else _B.SH_WD_DOWN,
                    _B.SH_WD_GATE_ADD if self.accumulate_wgrad else _B.SH_WD_GATE,
                    _B.SH_WD_UP_ADD if self.accumulate_wgrad else _B.SH_WD_UP,
                ),
            )
            sh_tm_atoms = [pairs[p][0] for p in sh_ab_positions] + list(sh_sf_atoms) + [pairs[p][0] for p in sh_d_positions] + list(sh_replay_tm_atoms)
            self._write_tensormaps_full([pairs[position][0] for position in ROUTED_TMA_POSITIONS], sh_tm_atoms, tensormaps).launch(
                grid=(1, 1, 1), block=(32, 1, 1), stream=stream
            )
        else:
            self._write_tensormaps([pairs[position][0] for position in ROUTED_TMA_POSITIONS], tensormaps).launch(
                grid=(1, 1, 1), block=(32, 1, 1), stream=stream
            )
        # One descriptor array per routed operand the dgrad reads, filled by its own launch
        # before the mega kernel: that one is persistent, so every CTA would otherwise race to
        # write the same descriptors.
        # The kernel takes the variant-only arguments only in their variants: None is a compile-time constant,
        # not a kernel parameter, so every other variant's kernel is the one without the feature.
        descriptors = None
        kernel_main_grad_up_row_offset = None
        kernel_situ_beta1 = None
        kernel_situ_beta2 = None
        kernel_routed_mn_mma = None
        kernel_routed_mn_b_layout = None
        if cutlass.const_expr(self.accumulate_wgrad):
            kernel_main_grad_up_row_offset = main_grad_up_row_offset
        if cutlass.const_expr(self.is_situ):
            kernel_situ_beta1 = situ_beta1
            kernel_situ_beta2 = situ_beta2
        if cutlass.const_expr(self.native_columnwise):
            kernel_routed_mn_mma = self.routed_mn.tiled_mma
            kernel_routed_mn_b_layout = self.routed_mn.b_smem_layout_staged
        if cutlass.const_expr(self.split_weights):
            descriptors = cute.make_ptr(
                cutlass.Uint8, routed_descriptors.iterator.toint(), cute.AddressSpace.gmem, assumed_align=routed_descriptors_pkg.BYTES_PER_DESCRIPTOR
            )
            # The ten operands the dgrad reads, then -- split main_grads -- the three reduce-add
            # destinations of the Wgrad, rows MAIN_GRAD_ROWS of the address table.
            templates = tuple(pairs[operand][0] for operand in SPLIT_ORDER)
            if cutlass.const_expr(self.split_main_grads):
                templates = templates + tuple(pairs[operand][0] for operand in sorted(MAIN_GRAD_ROWS, key=MAIN_GRAD_ROWS.get))
            # _launch is not rewritten by the DSL: the runtime branch has to be built explicitly.
            routed_descriptors_pkg.build_routed_descriptors_if(
                build_descriptors, templates, routed_storage_tables, descriptors, Int32(cute.size(routed_storage_tables.shape[1])), stream
            )
        self.kernel(
            abt.tiled_mma,
            atb.tiled_mma,
            routed.tiled_mma,
            routed.tiled_mma_sfb,
            abt.cluster_layout_vmnk,
            routed.cluster_layout_sfb_vmnk,
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            scales,
            abt.a_smem_layout_staged,
            abt.b_smem_layout_staged,
            abt.epi_smem_layout_staged,
            abt.epi_tile,
            atb.a_smem_layout_staged,
            atb.b_smem_layout_staged,
            atb.epi_smem_layout_staged,
            atb.epi_tile,
            routed.a_smem_layout_staged,
            routed.b_smem_layout_staged,
            routed.sfa_smem_layout_staged,
            routed.sfb_smem_layout_staged,
            swiglu_fwd_layout,
            grid_clusters,
            x_peer_table,
            d_y_peer_table,
            d_x_peer_table,
            router_peer_table,
            d_router_peer_table,
            schedule_peer_rank,
            schedule_peer_token_idx,
            num_tokens,
            tokens_per_expert,
            valid_tokens_per_expert,
            router_weights,
            d_router_weight_partials,
            d_x_routed,
            router_weights_ready,
            d_y_routed_ready,
            d_hidden_ready,
            d_gate_up_ready,
            d_x_routed_ready,
            replayed_x_routed_ready,
            replayed_gate_up_ready,
            replayed_hidden_ready,
            routed_buffers_done,
            wgrad_segment_done,
            wgrad_read_consumed,
            reverse_dispatch_done,
            minibatch_expert_offsets,
            completed_segment_offsets,
            completed_segment_experts,
            task_owner_buckets,
            tensormaps,
            num_local_tokens,
            shared_hidden_size,
            intermediate_size,
            num_local_experts,
            topk,
            macrobatch_size,
            minibatch_size,
            num_comm_sms,
            swiglu_limit,
            up_row_offset,
            descriptors,
            kernel_main_grad_up_row_offset,
            kernel_situ_beta1,
            kernel_situ_beta2,
            kernel_routed_mn_mma,
            kernel_routed_mn_b_layout,
            sh_sf_atoms,
            sh_sf_tensors,
            sh_extra_tensors,
            sh_swiglu_t_atoms,
            sh_swiglu_t_tensors,
            sh_replay_ctx,
        ).launch(
            grid=(grid_clusters * CLUSTER_SIZE, 1, 1),
            block=(THREADS_PER_CTA, 1, 1),
            cluster=gemm.CLUSTER_SHAPE,
            smem=MXFP8_BWD_SHARED_MEMORY_BYTES,
            stream=stream,
            min_blocks_per_mp=1,
        )
        # Experts without tokens get zero gradients (routed hidden).  Accumulating into main_grad
        # skips it: an expert with no rows contributes nothing, and zeroing would erase the earlier
        # microbatches.
        if cutlass.const_expr(not self.accumulate_wgrad):
            # One combined FC1 buffer under both names has 2I rows per expert.
            _zero_empty_routed_wgrads(
                d_w_routed_gate,
                d_w_routed_up,
                d_w_routed_down,
                tokens_per_expert,
                routed_hidden_size,
                intermediate_size,
                num_local_experts,
                intermediate_size + main_grad_up_row_offset,
            ).launch(grid=(128, num_local_experts, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def _write_tensormaps(self, atoms: list[cute.CopyAtom], tensormaps: cute.Tensor):
        """The prologue launch (one warp, right before the mega on the same stream): copies the routed TMA
        descriptors (``atoms``, in ``ROUTED_TMA_POSITIONS`` order) into their ``tensormaps`` slots and releases them
        to the tensormap proxy; the mega's producer warps acquire them once per CTA before their task loop (see
        ``ROUTED_TMA_POSITIONS``)."""
        with cute.arch.elect_one():  # the launch is one warp
            for slot, position in enumerate(ROUTED_TMA_POSITIONS):
                cpasync.copy_tensormap(atoms[slot], _tensormap_ptr(tensormaps, position, cute.AddressSpace.gmem))
            cpasync.fence_tma_desc_release()

    @cute.kernel
    def _write_tensormaps_full(self, routed_atoms: list[cute.CopyAtom], shared_atoms: list[cute.CopyAtom], tensormaps: cute.Tensor):
        """Prologue launch for ``SHARED_MXFP8 = True``: copies routed (38) and shared (30, or 38 with shared recompute)
        TMA descriptors."""
        with cute.arch.elect_one():
            for slot, position in enumerate(ROUTED_TMA_POSITIONS):
                cpasync.copy_tensormap(routed_atoms[slot], _tensormap_ptr(tensormaps, position, cute.AddressSpace.gmem))
            sh_count = SHARED_TENSORMAPS_RECOMPUTE if self.recompute_shared_context else SHARED_TENSORMAPS
            for slot in cutlass.range_constexpr(sh_count):
                cpasync.copy_tensormap(shared_atoms[slot], _sh_tensormap_ptr(tensormaps, slot, cute.AddressSpace.gmem))
            cpasync.fence_tma_desc_release()

    @cute.jit
    def _routed_operand(self, tensors: list, operand: cutlass.Constexpr[int], descriptors, num_experts: Int32, expert: Int32):
        """One routed operand for one expert: the view to tile, and the descriptor to read it with.
        ``descriptors``: the kernel's ``routed_descriptors``, None unless split_weights.

        Grouped: the L mode is sliced and the atom's own descriptor is used.  Split: the operand
        *is* one expert's allocation, so there is no L mode and the expert is named by its
        descriptor.
        """
        if cutlass.const_expr(self.split_weights and operand in SPLIT_ROWS):
            return tensors[operand], routed_descriptors_pkg.descriptor_argument(
                routed_descriptors_pkg.operand_descriptors(descriptors, num_experts, SPLIT_ROWS[operand]), expert
            )
        return tensors[operand][None, None, expert], None

    @cute.jit
    def _routed_gemm(
        self,
        atoms: list[cute.CopyAtom],
        tensors: list[cute.Tensor],
        a: cutlass.Constexpr[int],
        b: cutlass.Constexpr[int],
        d: cutlass.Constexpr[int],
        expert: Int32,
        ctx: list[object],
        task: list[object],
        states: list[object],
        quant: Optional[list[object]] = None,
        a2: cutlass.Constexpr[int] = -1,
        b2: cutlass.Constexpr[int] = -1,
        d_add: cutlass.Constexpr[int] = -1,
        is_wgrad: cutlass.Constexpr[bool] = False,
        b_weight: cutlass.Constexpr[bool] = False,
        dswiglu: Optional[list] = None,
    ):
        """One routed GEMM call site: operand ``a`` x ``b`` (expert slice when the B operand is a
        weight) into ``d``; ``a2`` / ``b2``: dgrad Gate+Up's second pair; ``d_add``: Wgrad's
        reduce-add for later contributions.  ``ctx``: the kernel's fixed arguments of
        ``_run_routed_gemm``; ``task``: ``(kind, macro, generation, row, column, k_start, k_end,
        first, wgrad_begin, wgrad_end, padded_end)`` (the last three: a Wgrad's expert K bounds and the padded end
        of its rows, for the segment order and the ring-slot retirement); ``states``: the six
        pipeline states, returned advanced.  ``b_weight``: B is a transposed routed weight, so it is MN-major when
        the columnwise payload is TransformerEngine's native one.  ``dswiglu`` (routed Down dgrad with the BF16
        context): the fused SwiGLU backward's operands (``_run_routed_gemm``)."""
        (
            epi_mma,
            routed_mma,
            routed_mma_sfb,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            sA,
            sB,
            sSFA,
            sSFB,
            sD,
            epi_tile,
            arena,
            acc_ptr,
            ab_pipeline,
            sf_pipeline,
            acc_pipeline,
            thread,
            warp,
            cta_rank,
            num_tokens,
            d_y_routed_ready,
            d_gate_up_ready,
            replayed_x_routed_ready,
            replayed_hidden_ready,
            d_hidden_ready,
            d_x_routed_ready,
            replayed_gate_up_ready,
            routed_buffers_done,
            num_local_tokens,
            hidden_size,
            intermediate_size,
            macrobatch_size,
            minibatch_size,
            tensormaps,
            # The variants' own: None wherever the kernel does not take the argument.
            descriptors,
            num_experts,
            atb_mma,
            sD_atb,
            atb_epi_tile,
            up_row_offset,
            main_grad_up_row_offset,
            routed_mn_mma,
            sB_mn,
            wgrad_segment_done,
            wgrad_read_consumed,
        ) = ctx
        kind, macro, generation, row, column, k_start, k_end, first, wgrad_begin, wgrad_end, padded_end = task
        # A Wgrad's segment order and slot retirement are the epilogue's business alone (_run_routed_gemm): it gets
        # the expert and its K bounds, the other warps nothing more than before.
        wgrad_args = {}
        if cutlass.const_expr(is_wgrad):
            wgrad_args = dict(
                wgrad_segment_done=wgrad_segment_done,
                wgrad_read_consumed=wgrad_read_consumed,
                wgrad_expert=expert,
                wgrad_begin=wgrad_begin,
                wgrad_end=wgrad_end,
                wgrad_padded_end=padded_end,
                wgrad_experts=num_experts,
            )
        if cutlass.const_expr(is_wgrad and self.accumulate_wgrad):
            # Accumulating into main_grad: a Wgrad's D belongs to the Wgrad collective, whose atoms
            # the host built, so its epilogue partitions with that one (a float32 main_grad gets an
            # FP32 tile).  Otherwise the ABt collective's bfloat16 tile, as every other routed task.
            epi_mma, sD, epi_tile = atb_mma, sD_atb, atb_epi_tile
        d_tensor = tensors[d]
        b_desc = None
        sfb_desc = None
        if cutlass.const_expr(is_wgrad):
            # A Wgrad's B operand is an activation, never expert-indexed.  Its D is the weight
            # gradient: MOK's own [E, N, K] buffer, or one expert's main_grad when those are
            # split -- in which case only the reduce-add atom is ever used.
            b_tensor = tensors[b]
            sfb = tensors[b + SFB_OF]
            if cutlass.const_expr(not self.split_main_grads):
                d_tensor = d_tensor[None, None, expert]
        else:
            b_tensor, b_desc = self._routed_operand(tensors, b, descriptors, num_experts, expert)
            sfb, sfb_desc = self._routed_operand(tensors, b + SFB_OF, descriptors, num_experts, expert)
            if cutlass.const_expr(b == _B.B_UP):
                # Replay Up of a combined FC1: up_row_offset rows down the rowwise payload and its
                # scale (the scale's coordinates are the operand's rows); 0 for separate weights.  A
                # coordinate, so a retargeted descriptor keeps it.
                b_tensor = cute.domain_offset((up_row_offset, Int32(0)), b_tensor)
                sfb = cute.domain_offset((up_row_offset, Int32(0)), sfb)
        a2_atom, a2_tensor, b2_atom, b2_tensor = atoms[a], tensors[a], atoms[b], b_tensor
        sfa2_atom, sfa2, sfb2_atom, sfb2 = atoms[a + SFA_OF], tensors[a + SFA_OF], atoms[b + SFB_OF], sfb
        b2_desc, sfb2_desc = b_desc, sfb_desc
        if cutlass.const_expr(a2 >= 0):
            a2_atom, a2_tensor = atoms[a2], tensors[a2]
            b2_atom = atoms[b2]
            b2_tensor, b2_desc = self._routed_operand(tensors, b2, descriptors, num_experts, expert)
            sfa2_atom, sfa2 = atoms[a2 + SFA_OF], tensors[a2 + SFA_OF]
            sfb2_atom = atoms[b2 + SFB_OF]
            sfb2, sfb2_desc = self._routed_operand(tensors, b2 + SFB_OF, descriptors, num_experts, expert)
            if cutlass.const_expr(b2 == _B.B_UP_T and self.split_weights):
                # Dgrad Up of a combined FC1: the weight read transposed puts the combined 2I on
                # K, for MOK's transposed payload and TransformerEngine's native one alike (both
                # are (H, 2I) operand views), and on the transposed scale's K blocks.  Split weights
                # only: a retargeted descriptor describes one expert's whole operand, so the half is
                # a coordinate; grouped weights were given Up's own view at the launch.
                b2_tensor = cute.domain_offset((Int32(0), up_row_offset), b2_tensor)
                sfb2 = cute.domain_offset((Int32(0), up_row_offset), sfb2)
        d_add_atom = None
        d_add_tensor = None
        d_desc = None
        d_row_tile_offset = None
        if cutlass.const_expr(d_add >= 0):
            d_add_atom = atoms[d_add]
            if cutlass.const_expr(self.split_main_grads):
                # Split main_grad buffers have no E mode: the expert is named by a descriptor.
                d_add_tensor = tensors[d_add]
                d_desc = routed_descriptors_pkg.descriptor_argument(
                    routed_descriptors_pkg.operand_descriptors(descriptors, num_experts, MAIN_GRAD_ROWS[d_add]), expert
                )
            else:
                d_add_tensor = tensors[d_add][None, None, expert]
            if cutlass.const_expr(d_add == _B.D_W_UP_ADD and self.accumulate_wgrad):
                # A combined FC1's gradient is one buffer whose Up half starts I rows down, grouped
                # or split.  In CTA tiles.  Fresh gradients already address the Up half through its
                # own view (host side).
                d_row_tile_offset = main_grad_up_row_offset // Int32(gemm.CTA_M)
        ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = states
        b_mn_major = b_weight and self.native_columnwise
        b_mma = routed_mn_mma if b_mn_major else routed_mma
        sB_operand = sB_mn if b_mn_major else sB
        d_store_desc = _tensormap_ptr(tensormaps, d) if cutlass.const_expr(dswiglu is None) else None
        return self._run_routed_gemm(
            epi_mma,
            routed_mma,
            b_mma,
            routed_mma_sfb,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            atoms[a],
            tensors[a],
            atoms[b],
            b_tensor,
            atoms[a + SFA_OF],
            tensors[a + SFA_OF],
            atoms[b + SFB_OF],
            sfb,
            a2_atom,
            a2_tensor,
            b2_atom,
            b2_tensor,
            sfa2_atom,
            sfa2,
            sfb2_atom,
            sfb2,
            atoms[d],
            d_tensor,
            quant,
            sA,
            sB_operand,
            sSFA,
            sSFB,
            sD,
            epi_tile,
            arena,
            acc_ptr,
            ab_pipeline,
            sf_pipeline,
            acc_pipeline,
            ab_producer,
            ab_consumer,
            sf_producer,
            sf_consumer,
            acc_producer,
            acc_consumer,
            thread,
            warp,
            cta_rank,
            kind,
            macro,
            generation,
            row,
            column,
            k_start,
            k_end,
            first,
            num_tokens,
            d_y_routed_ready,
            d_gate_up_ready,
            replayed_x_routed_ready,
            replayed_hidden_ready,
            d_hidden_ready,
            d_x_routed_ready,
            replayed_gate_up_ready,
            routed_buffers_done,
            num_local_tokens,
            hidden_size,
            intermediate_size,
            macrobatch_size,
            minibatch_size,
            is_wgrad,
            a2 >= 0,
            tensormaps,
            a,
            b,
            a2,
            b2,
            d_add_atom,
            d_add_tensor,
            b_mn_major,
            b_desc_ptr=b_desc,
            sfb_desc_ptr=sfb_desc,
            b2_desc_ptr=b2_desc,
            sfb2_desc_ptr=sfb2_desc,
            d_desc_ptr=d_desc,
            d_store_desc_ptr=d_store_desc,
            d_row_tile_offset=d_row_tile_offset,
            dswiglu=dswiglu,
            **wgrad_args,
        )

    @cute.jit
    def _routed_wgrad_gemm(
        self, atoms: list[cute.CopyAtom], tensors: list[cute.Tensor], expert: Int32, ctx: list[object], task: list[object], states: list[object]
    ):
        """Unified routed Wgrad call site (Down / Gate / Up share one _run_routed_gemm instantiation).

        All three Wgrad matrices share the exact same tile shapes, SMEM layouts, K-major e4m3 operands,
        scale-factor layouts, and D epilogue schemas; only the global TMA descriptor slots (in ``tensormaps``
        or split ``routed_descriptors``) and combined-FC1 ``d_row_tile_offset`` vary by runtime ``kind``.
        """
        (
            epi_mma,
            routed_mma,
            routed_mma_sfb,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            sA,
            sB,
            sSFA,
            sSFB,
            sD,
            epi_tile,
            arena,
            acc_ptr,
            ab_pipeline,
            sf_pipeline,
            acc_pipeline,
            thread,
            warp,
            cta_rank,
            num_tokens,
            d_y_routed_ready,
            d_gate_up_ready,
            replayed_x_routed_ready,
            replayed_hidden_ready,
            d_hidden_ready,
            d_x_routed_ready,
            replayed_gate_up_ready,
            routed_buffers_done,
            num_local_tokens,
            hidden_size,
            intermediate_size,
            macrobatch_size,
            minibatch_size,
            tensormaps,
            descriptors,
            num_experts,
            atb_mma,
            sD_atb,
            atb_epi_tile,
            up_row_offset,
            main_grad_up_row_offset,
            routed_mn_mma,
            sB_mn,
            wgrad_segment_done,
            wgrad_read_consumed,
        ) = ctx
        kind, macro, generation, row, column, k_start, k_end, first, wgrad_begin, wgrad_end, padded_end = task
        if cutlass.const_expr(self.accumulate_wgrad):
            epi_mma, sD, epi_tile = atb_mma, sD_atb, atb_epi_tile
        wgrad_m = kind - Int32(ROUTED_WGRAD_DOWN)  # 0 = Down, 1 = Gate, 2 = Up
        a_pos = Int32(_B.A_D_Y_T) + wgrad_m
        b_pos = Int32(_B.B_HIDDEN_T) + cutlass.min(wgrad_m, Int32(1))
        d_store_desc = _tensormap_ptr(tensormaps, Int32(_B.D_W_DOWN) + wgrad_m)
        if cutlass.const_expr(self.split_main_grads):
            d_tensor = tensors[_B.D_W_DOWN]
            d_add_tensor = tensors[_B.D_W_DOWN_ADD]
            d_add_desc = routed_descriptors_pkg.descriptor_argument(
                routed_descriptors_pkg.operand_descriptors(descriptors, num_experts, Int32(SPLIT_OPERANDS) + wgrad_m), expert
            )
        else:
            d_tensor = tensors[_B.D_W_DOWN][None, None, expert]
            d_add_tensor = tensors[_B.D_W_DOWN_ADD][None, None, expert]
            d_add_desc = _tensormap_ptr(tensormaps, Int32(_B.D_W_DOWN_ADD) + wgrad_m)
        d_row_tile_offset = None
        if cutlass.const_expr(self.accumulate_wgrad):
            d_row_tile_offset = Int32(kind == Int32(ROUTED_WGRAD_UP)) * (main_grad_up_row_offset // Int32(gemm.CTA_M))
        ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = states
        # Use Down's atoms/tensors as coordinate templates; all TMA copies take runtime tma_desc_ptr.
        a_tpl, b_tpl = _B.A_D_Y_T, _B.B_HIDDEN_T
        return self._run_routed_gemm(
            epi_mma,
            routed_mma,
            routed_mma,
            routed_mma_sfb,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            atoms[a_tpl],
            tensors[a_tpl],
            atoms[b_tpl],
            tensors[b_tpl],
            atoms[a_tpl + SFA_OF],
            tensors[a_tpl + SFA_OF],
            atoms[b_tpl + SFB_OF],
            tensors[b_tpl + SFB_OF],
            atoms[a_tpl],
            tensors[a_tpl],
            atoms[b_tpl],
            tensors[b_tpl],
            atoms[a_tpl + SFA_OF],
            tensors[a_tpl + SFA_OF],
            atoms[b_tpl + SFB_OF],
            tensors[b_tpl + SFB_OF],
            atoms[_B.D_W_DOWN],
            d_tensor,
            None,
            sA,
            sB,
            sSFA,
            sSFB,
            sD,
            epi_tile,
            arena,
            acc_ptr,
            ab_pipeline,
            sf_pipeline,
            acc_pipeline,
            ab_producer,
            ab_consumer,
            sf_producer,
            sf_consumer,
            acc_producer,
            acc_consumer,
            thread,
            warp,
            cta_rank,
            kind,
            macro,
            generation,
            row,
            column,
            k_start,
            k_end,
            first,
            num_tokens,
            d_y_routed_ready,
            d_gate_up_ready,
            replayed_x_routed_ready,
            replayed_hidden_ready,
            d_hidden_ready,
            d_x_routed_ready,
            replayed_gate_up_ready,
            routed_buffers_done,
            num_local_tokens,
            hidden_size,
            intermediate_size,
            macrobatch_size,
            minibatch_size,
            True,
            False,
            tensormaps,
            a_pos,
            b_pos,
            -1,
            -1,
            atoms[_B.D_W_DOWN_ADD],
            d_add_tensor,
            False,
            d_desc_ptr=d_add_desc,
            d_store_desc_ptr=d_store_desc,
            d_row_tile_offset=d_row_tile_offset,
            wgrad_segment_done=wgrad_segment_done,
            wgrad_read_consumed=wgrad_read_consumed,
            wgrad_expert=expert,
            wgrad_begin=wgrad_begin,
            wgrad_end=wgrad_end,
            wgrad_padded_end=padded_end,
            wgrad_experts=num_experts,
        )

    @cute.jit
    def _routed_replay_gemm(
        self, atoms: list[cute.CopyAtom], tensors: list[cute.Tensor], expert: Int32, ctx: list[object], task: list[object], states: list[object]
    ):
        """Unified Replay Gate / Up call site for BF16 Gate/Up context (2-into-1 _run_routed_gemm)."""
        (
            epi_mma,
            routed_mma,
            routed_mma_sfb,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            sA,
            sB,
            sSFA,
            sSFB,
            sD,
            epi_tile,
            arena,
            acc_ptr,
            ab_pipeline,
            sf_pipeline,
            acc_pipeline,
            thread,
            warp,
            cta_rank,
            num_tokens,
            d_y_routed_ready,
            d_gate_up_ready,
            replayed_x_routed_ready,
            replayed_hidden_ready,
            d_hidden_ready,
            d_x_routed_ready,
            replayed_gate_up_ready,
            routed_buffers_done,
            num_local_tokens,
            hidden_size,
            intermediate_size,
            macrobatch_size,
            minibatch_size,
            tensormaps,
            descriptors,
            num_experts,
            atb_mma,
            sD_atb,
            atb_epi_tile,
            up_row_offset,
            main_grad_up_row_offset,
            routed_mn_mma,
            sB_mn,
            wgrad_segment_done,
            wgrad_read_consumed,
        ) = ctx
        kind, macro, generation, row, column, k_start, k_end, first, wgrad_begin, wgrad_end, padded_end = task
        is_up = Int32(kind == Int32(REPLAY_UP))
        b_pos = Int32(_B.B_GATE) + is_up
        d_store_desc = _tensormap_ptr(tensormaps, Int32(_B.D_GATE) + is_up)
        b_desc = None
        sfb_desc = None
        if cutlass.const_expr(self.split_weights):
            b_tensor = tensors[_B.B_GATE]
            sfb = tensors[_B.B_GATE + SFB_OF]
            b_desc = routed_descriptors_pkg.descriptor_argument(routed_descriptors_pkg.operand_descriptors(descriptors, num_experts, is_up), expert)
            sfb_desc = routed_descriptors_pkg.descriptor_argument(
                routed_descriptors_pkg.operand_descriptors(descriptors, num_experts, Int32(5) + is_up), expert
            )
        else:
            b_tensor = tensors[_B.B_GATE][None, None, expert]
            sfb = tensors[_B.B_GATE + SFB_OF][None, None, expert]
        b_row_offset = is_up * up_row_offset
        b_tensor = cute.domain_offset((b_row_offset, Int32(0)), b_tensor)
        sfb = cute.domain_offset((b_row_offset, Int32(0)), sfb)
        ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = states
        a_tpl, b_tpl = _B.A_X, _B.B_GATE
        return self._run_routed_gemm(
            epi_mma,
            routed_mma,
            routed_mma,
            routed_mma_sfb,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            atoms[a_tpl],
            tensors[a_tpl],
            atoms[b_tpl],
            b_tensor,
            atoms[a_tpl + SFA_OF],
            tensors[a_tpl + SFA_OF],
            atoms[b_tpl + SFB_OF],
            sfb,
            atoms[a_tpl],
            tensors[a_tpl],
            atoms[b_tpl],
            b_tensor,
            atoms[a_tpl + SFA_OF],
            tensors[a_tpl + SFA_OF],
            atoms[b_tpl + SFB_OF],
            sfb,
            atoms[_B.D_GATE],
            tensors[_B.D_GATE],
            None,
            sA,
            sB,
            sSFA,
            sSFB,
            sD,
            epi_tile,
            arena,
            acc_ptr,
            ab_pipeline,
            sf_pipeline,
            acc_pipeline,
            ab_producer,
            ab_consumer,
            sf_producer,
            sf_consumer,
            acc_producer,
            acc_consumer,
            thread,
            warp,
            cta_rank,
            kind,
            macro,
            generation,
            row,
            column,
            k_start,
            k_end,
            first,
            num_tokens,
            d_y_routed_ready,
            d_gate_up_ready,
            replayed_x_routed_ready,
            replayed_hidden_ready,
            d_hidden_ready,
            d_x_routed_ready,
            replayed_gate_up_ready,
            routed_buffers_done,
            num_local_tokens,
            hidden_size,
            intermediate_size,
            macrobatch_size,
            minibatch_size,
            False,
            False,
            tensormaps,
            _B.A_X,
            b_pos,
            -1,
            -1,
            None,
            None,
            False,
            b_desc_ptr=b_desc,
            sfb_desc_ptr=sfb_desc,
            d_store_desc_ptr=d_store_desc,
        )

    @cute.kernel
    def kernel(
        self,
        abt_mma: cute.TiledMma,
        atb_mma: cute.TiledMma,
        routed_mma: cute.TiledMma,
        routed_mma_sfb: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        atoms: list[cute.CopyAtom],
        tensors: list[cute.Tensor],
        scales: list[cute.Tensor],
        abt_a_layout: cute.ComposedLayout,
        abt_b_layout: cute.ComposedLayout,
        abt_epi_layout: cute.ComposedLayout,
        abt_epi_tile: cute.Tile,
        atb_a_layout: cute.ComposedLayout,
        atb_b_layout: cute.ComposedLayout,
        atb_epi_layout: cute.ComposedLayout,
        atb_epi_tile: cute.Tile,
        routed_a_layout: cute.ComposedLayout,
        routed_b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        swiglu_fwd_layout: cute.ComposedLayout,
        grid_clusters: Int32,
        x_peer_table: cute.Tensor,
        d_y_peer_table: cute.Tensor,
        d_x_peer_table: cute.Tensor,
        router_peer_table: cute.Tensor,
        d_router_peer_table: cute.Tensor,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        num_tokens_tensor: cute.Tensor,
        tokens_per_expert: cute.Tensor,
        valid_tokens_per_expert: cute.Tensor,
        router_weights: cute.Tensor,
        d_router_weight_partials: cute.Tensor,
        d_x_routed: cute.Tensor,
        router_weights_ready: cute.Tensor,
        d_y_routed_ready: cute.Tensor,
        d_hidden_ready: cute.Tensor,
        d_gate_up_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        replayed_gate_up_ready: cute.Tensor,
        replayed_hidden_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        wgrad_segment_done: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        reverse_dispatch_done: cute.Tensor,
        minibatch_expert_offsets: cute.Tensor,
        completed_segment_offsets: cute.Tensor,
        completed_segment_experts: cute.Tensor,
        task_owner_buckets: cute.Tensor,
        tensormaps: cute.Tensor,
        num_local_tokens: Int32,
        shared_hidden_size: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        topk: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        num_comm_sms: Int32,
        swiglu_limit: Float32,
        # Where Up starts in the tensors passed as the routed Up weight and scale: the rows of Gate when Gate
        # and Up are one combined FC1 parameter, 0 when they are separate weights.
        up_row_offset: Int32,
        # Variant-only arguments, None in every other variant -- hence no annotation: the DSL casts an
        # annotated argument, and None is what keeps them out of the kernel's parameters.
        # routed_descriptors (split_weights): the per-expert TMA descriptors of the routed operands the
        # dgrad reads, one array per operand in SPLIT_ROWS order.  main_grad_up_row_offset
        # (accumulate_wgrad): Int32.  situ_beta1 / situ_beta2 (is_situ): Float32.
        # routed_mn_mma / routed_mn_b_layout (native_columnwise): the MN-major B collective's.
        routed_descriptors,
        main_grad_up_row_offset,
        situ_beta1,
        situ_beta2,
        routed_mn_mma,
        routed_mn_b_layout,
        sh_sf_atoms,
        sh_sf_tensors,
        sh_extra_tensors,
        sh_swiglu_t_atoms,
        sh_swiglu_t_tensors,
        sh_replay_ctx,
    ):
        """The mega kernel.  The clusters whose claimed role is a communication one (``_task_claim_device.claim_role``,
        interleaved with the first compute roles) run the communication prefix (``_run_mxfp8_comm_prefix``); every other
        cluster claims compute tasks in order from the claim counter
        (``_task_claim``, ``_task_stream.stream_decode``) until a claim passes the true task count (``_true_clusters``);
        the grid holds no capacity tail.  Tasks wait on the readiness counters for their operands and
        arrive on them after their stores complete."""
        _B, _S = self.POSITIONS
        thread = cute.arch.thread_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        num_tokens = Int32(num_tokens_tensor[0])
        # d_x_routed's width is the routed chain's hidden (``shared_hidden_size`` the shared chain's); both are runtime.
        routed_hidden_size = Int32(d_x_routed.shape[1])
        comm_clusters = num_comm_sms // Int32(CLUSTER_SIZE)
        true_clusters = self._true_clusters(
            comm_clusters,
            num_tokens,
            num_local_tokens,
            shared_hidden_size,
            routed_hidden_size,
            intermediate_size,
            num_local_experts,
            macrobatch_size,
            minibatch_size,
            completed_segment_offsets,
        )
        # Claim-first (_task_claim): every cluster claims its role from d_y_routed_ready[-3] (per-launch zeroed),
        # and compute tasks 0..true_tasks-1 are claimed monotonically from d_y_routed_ready[-2] (disjoint from
        # role_counter so a communication cluster finishing early never steals an unclaimed communication role).
        true_tasks = true_clusters - comm_clusters
        first_claimer = first_claiming_role(comm_clusters, self.COMM_CLUSTERS_CLAIM)
        storage = utils.SmemAllocator().allocate(_Mxfp8BwdSharedStorage)
        role_counter = Int64((d_y_routed_ready.iterator + (d_y_routed_ready.shape[0] - Int32(3))).toint())
        claim_counter = Int64((d_y_routed_ready.iterator + (d_y_routed_ready.shape[0] - Int32(2))).toint())
        role = claim_role(role_counter, storage.claim_role_slot.data_ptr(), cta_rank, thread, CLUSTER_SIZE, Int32(comm_clusters))
        arena = storage.arena.data_ptr().align(min_align=1024)
        swiglu_fwd_barriers = storage.swiglu_fwd_mbarriers.data_ptr()
        swiglu_bwd_barriers = storage.swiglu_bwd_mbarriers.data_ptr()
        stream_mbarriers = storage.stream_mbarriers.data_ptr()
        # Dynamic regions capture typed pointers, not the Python storage object.
        ab_mbarriers = storage.ab_full.data_ptr()
        acc_mbarriers = storage.acc_full.ptr
        sf_mbarriers = storage.sf_full.data_ptr()
        claim_mbarriers = storage.claim_mbarriers.data_ptr()
        claim_response = storage.claim_response.data_ptr()
        task_info_mbarriers = storage.task_info_mbarriers.data_ptr()
        task_info_ptr = storage.task_info.data_ptr()
        task_taken_ptr = storage.task_info_taken.data_ptr()
        tmem_address = storage.tmem_address.ptr
        tmem_dealloc_mbarrier = storage.tmem_dealloc.ptr
        # The scheduler warp's expert cursors (_task_stream cursor bank): the routed GEMM tasks' owner decode and
        # the Wgrad K ranges move them over tokens_per_expert / valid_tokens_per_expert; no per-CTA table.  The
        # barrier the former table build ended with stays.
        cursor_bank = cute.make_tensor(storage.cursor_bank.data_ptr(), cute.make_layout(_CURSOR_BANK_WORDS))
        expert_table = None
        if cutlass.const_expr(self.task_decode == TaskDecode.SMEM_BINARY):
            # The expert table the cursors search; the scheduler warp fills it before its first decode
            # (_task_stream.decoder_prepare).
            expert_table = cute.make_tensor(storage.expert_table.data_ptr(), cute.make_layout(EXPERT_TABLE_CAP))
        cute.arch.sync_threads()
        if cutlass.const_expr(self.split_weights):
            # Once per CTA, before any task: the routed descriptors are built by the launch that
            # precedes this kernel and do not change while it runs.
            for operand in cutlass.range_constexpr(SPLIT_WITH_MAIN_GRADS if self.split_main_grads else SPLIT_OPERANDS):
                routed_descriptors_pkg.acquire_descriptors(
                    routed_descriptors_pkg.operand_descriptors(routed_descriptors, num_local_experts, operand), num_local_experts
                )
        if role < comm_clusters:
            self._run_mxfp8_comm_prefix(
                x_peer_table,
                d_y_peer_table,
                d_x_peer_table,
                router_peer_table,
                d_router_peer_table,
                schedule_peer_rank,
                schedule_peer_token_idx,
                num_tokens,
                router_weights,
                d_x_routed,
                d_router_weight_partials,
                d_y_routed_ready,
                d_x_routed_ready,
                replayed_x_routed_ready,
                routed_buffers_done,
                wgrad_read_consumed,
                reverse_dispatch_done,
                minibatch_expert_offsets,
                arena,
                stream_mbarriers,
                [scales[_S.D_Y_FP8], scales[_S.D_Y_FP8_T], scales[_S.D_Y], scales[_S.D_Y_T]],
                [scales[_S.X_FP8], scales[_S.X_FP8_T], scales[_S.X], scales[_S.X_T]],
                num_local_tokens,
                shared_hidden_size,
                routed_hidden_size,
                intermediate_size,
                num_local_experts,
                topk,
                macrobatch_size,
                minibatch_size,
            )
            # The stream's buffers in the arena become GEMM staging: order this thread's generic-proxy accesses
            # before the TMA (async-proxy) writes that follow; the cluster barrier after the pipeline setup below
            # is where both CTAs of the cluster are past their stream.
            cute.arch.fence_proxy("async.shared", space="cta")
        if role >= first_claimer and role < true_clusters:
            # Every active claiming cluster runs its roles, a communication cluster (COMM_CLUSTERS_CLAIM) once its
            # stream is done.
            ab_pipeline = PipelineTmaUmma.create(
                num_stages=gemm.AB_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.abt.num_mcast_ctas_a + self.abt.num_mcast_ctas_b - 1),
                tx_count=self.abt.num_tma_load_bytes,
                barrier_storage=ab_mbarriers,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            acc_pipeline = PipelineUmmaAsync.create(
                num_stages=gemm.ACC_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.abt.epilog_warp_id) * CLUSTER_SIZE),
                barrier_storage=acc_mbarriers,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            # The routed scales' own ring.
            sf_pipeline = PipelineTmaUmma.create(
                num_stages=gemm.AB_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.routed.num_sf_load_bytes,
                barrier_storage=sf_mbarriers,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            if thread == Int32(0):
                if cutlass.const_expr(self.E4M3_CONTEXT):
                    for stage in cutlass.range_constexpr(SWIGLU_FWD_STAGES):
                        cute.arch.mbarrier_init(swiglu_fwd_barriers + stage, 1)
                if cutlass.const_expr(self.E4M3_CONTEXT):
                    for stage in cutlass.range_constexpr(SWIGLU_BWD_STAGES):
                        cute.arch.mbarrier_init(swiglu_bwd_barriers + stage, 1)
            claim_layout = cute.make_layout((1, CLUSTER_SIZE, 1, 1))
            # The claim response is read by the scheduler warp of each CTA only (one arrival per CTA on rank 0's empty barrier);
            # it decodes the task and publishes the record to the other warps (task_pipeline).
            claim_pipeline = ClaimPipeline.create(
                barrier_storage=claim_mbarriers,
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, CLUSTER_SIZE),
                tx_count=16,
                cta_layout_vmnk=claim_layout,
                defer_sync=True,
            )
            # Decoded-task records: producer = the scheduler warp (one elected thread writes and commits), consumers = the
            # other seven warps (one elected arrival each).  Per CTA: each CTA's scheduler warp receives the multicast
            # response and decodes the same task itself (nothing in the record depends on the CTA rank).
            task_pipeline = pipeline.PipelineAsync.create(
                barrier_storage=task_info_mbarriers,
                num_stages=TASK_INFO_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, TASK_INFO_CONSUMER_WARPS),
                defer_sync=True,
            )
            s_task_info = cute.make_tensor(task_info_ptr, cute.make_layout(TASK_INFO_STAGES * TASK_INFO_WORDS))
            s_task_taken = cute.make_tensor(task_taken_ptr, cute.make_layout(THREADS_PER_CTA // 32))
            # All of the TMEM columns: the accumulator, then the scale slots.
            tmem = utils.TmemAllocator(
                tmem_address,
                barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=mxgemm.TMEM_ALLOC_BARRIER_ID, num_threads=THREADS_PER_CTA),
                allocator_warp_id=0,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=tmem_dealloc_mbarrier,
            )
            tmem.allocate(mxgemm.MXFP8_TMEM_COLUMNS)
            # The aligned barrier of wait_for_alloc() is valid here: all 256 threads of the CTA reach this
            # instruction (the enclosing condition has one value per cluster), before any warp-role branch.
            tmem.wait_for_alloc()
            acc_ptr = tmem.retrieve_ptr(Float32)
            # Release-acquire cluster barrier when communication clusters join compute, ordering each CTA's prior
            # generic-proxy communication accesses + fence.proxy.async.shared::cta before 2-CTA multicast TMA loads.
            pipeline_init_arrive(cluster_shape_mn=gemm.CLUSTER_SHAPE, is_relaxed=not self.COMM_CLUSTERS_CLAIM)
            pipeline_init_wait(cluster_shape_mn=gemm.CLUSTER_SHAPE)
            # The shared expert's BF16 views of the arena, then the routed e4m3 ones.
            d_offset = mxgemm.MXFP8_D_OFFSET
            sA_abt = cute.make_tensor(cute.recast_ptr(arena, abt_a_layout.inner, dtype=BFloat16), abt_a_layout.outer)
            sB_abt = cute.make_tensor(cute.recast_ptr(arena + gemm.A_BYTES, abt_b_layout.inner, dtype=BFloat16), abt_b_layout.outer)
            sD_abt = cute.make_tensor(cute.recast_ptr(arena + d_offset, abt_epi_layout.inner, dtype=BFloat16), abt_epi_layout.outer)
            sA_atb = cute.make_tensor(cute.recast_ptr(arena, atb_a_layout.inner, dtype=BFloat16), atb_a_layout.outer)
            sB_atb = cute.make_tensor(cute.recast_ptr(arena + gemm.A_BYTES, atb_b_layout.inner, dtype=BFloat16), atb_b_layout.outer)
            # The Wgrad staging tile follows the collective: FP32 straight into a float32
            # main_grad, bfloat16 otherwise.  One FP32 tile fits where the three BF16 ones do.
            atb_d_dtype = Float32 if cutlass.const_expr(self.fp32_main_grad) else BFloat16
            sD_atb = cute.make_tensor(cute.recast_ptr(arena + d_offset, atb_epi_layout.inner, dtype=atb_d_dtype), atb_epi_layout.outer)
            sA = cute.make_tensor(cute.recast_ptr(arena, routed_a_layout.inner, dtype=Float8E4M3FN), routed_a_layout.outer)
            sB = cute.make_tensor(cute.recast_ptr(arena + gemm.A_BYTES, routed_b_layout.inner, dtype=Float8E4M3FN), routed_b_layout.outer)
            # The same ring bytes seen as MN-major stages: the tile, its swizzle and its size are
            # identical, only MN and K swap which one is contiguous.
            sB_mn = sB
            if cutlass.const_expr(self.native_columnwise):
                sB_mn = cute.make_tensor(cute.recast_ptr(arena + gemm.A_BYTES, routed_mn_b_layout.inner, dtype=Float8E4M3FN), routed_mn_b_layout.outer)
            sSFA = cute.make_tensor(cute.recast_ptr(arena + gemm.A_BYTES + gemm.B_BYTES, dtype=Float8E8M0FNU), sfa_layout)
            sSFB = cute.make_tensor(cute.recast_ptr(arena + gemm.A_BYTES + gemm.B_BYTES + mxgemm.SFA_BYTES, dtype=Float8E8M0FNU), sfb_layout)
            # Both BF16 and E4M3 contexts fuse SwiGLU backward into Down dgrad epilogues (no CTA-local SwiGLU tasks).
            if cutlass.const_expr(self.recompute_shared_context and not self.SHARED_MXFP8):
                shared_dswiglu = [
                    scales[_S.GATE_SHARED],
                    scales[_S.UP_SHARED],
                    scales[_S.D_GATE_SHARED],
                    scales[_S.D_UP_SHARED],
                    sh_replay_ctx[5],
                    swiglu_limit,
                    situ_beta1,
                    situ_beta2,
                ]
                sA_sr = cute.make_tensor(cute.recast_ptr(arena, sh_replay_ctx[1].inner, dtype=BFloat16), sh_replay_ctx[1].outer)
                sB_sr = cute.make_tensor(cute.recast_ptr(arena + gemm.A_BYTES, sh_replay_ctx[2].inner, dtype=BFloat16), sh_replay_ctx[2].outer)
            else:
                sA_sr = sB_sr = None
                shared_dswiglu = [
                    scales[_S.GATE_SHARED],
                    scales[_S.UP_SHARED],
                    scales[_S.D_GATE_SHARED],
                    scales[_S.D_UP_SHARED],
                    swiglu_limit,
                    situ_beta1,
                    situ_beta2,
                ]
            # Accumulating: the shared weight gradients are added into main_grad, like the routed
            # ones, so each task carries the reduce-add atom over the same tensor and no
            # contribution ever stores plainly -- there is one contribution per layer, and
            # main_grad already holds the earlier microbatches.
            shared_wgrad_add = [(None, None)] * 3
            shared_wgrad_first = Int32(1)
            if cutlass.const_expr(self.accumulate_wgrad):
                shared_wgrad_add = [(atoms[position], tensors[position]) for position in (_B.SH_WD_DOWN_ADD, _B.SH_WD_GATE_ADD, _B.SH_WD_UP_ADD)]
                shared_wgrad_first = Int32(0)
            routed_ctx = [
                abt_mma,
                routed_mma,
                routed_mma_sfb,
                cluster_layout_vmnk,
                cluster_layout_sfb_vmnk,
                sA,
                sB,
                sSFA,
                sSFB,
                sD_abt,
                abt_epi_tile,
                arena,
                acc_ptr,
                ab_pipeline,
                sf_pipeline,
                acc_pipeline,
                thread,
                warp,
                cta_rank,
                num_tokens,
                d_y_routed_ready,
                d_gate_up_ready,
                replayed_x_routed_ready,
                replayed_hidden_ready,
                d_hidden_ready,
                d_x_routed_ready,
                replayed_gate_up_ready,
                routed_buffers_done,
                num_local_tokens,
                routed_hidden_size,
                intermediate_size,
                macrobatch_size,
                minibatch_size,
                tensormaps,  # the routed tasks' hidden
                routed_descriptors,
                num_local_experts,
                atb_mma,
                sD_atb,
                atb_epi_tile,
                up_row_offset,
                main_grad_up_row_offset,
                routed_mn_mma,
                sB_mn,
                wgrad_segment_done,
                wgrad_read_consumed,
            ]
            claim_consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            claim_producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.ProducerConsumer, 1)
            task_producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, TASK_INFO_STAGES)
            task_consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, TASK_INFO_STAGES)
            ab_producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, gemm.AB_STAGES)
            ab_consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, gemm.AB_STAGES)
            sf_producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, gemm.AB_STAGES)
            sf_consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, gemm.AB_STAGES)
            acc_producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, gemm.ACC_STAGES)
            acc_consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, gemm.ACC_STAGES)
            # The scheduler warp's (the scheduler warp's) task and whether it came from a response still to be released.  The
            # first task is claimed too (_task_claim): rank 0 claims and writes the claim into both CTAs' response slot.
            logical_cluster = Int32(comm_clusters)
            work_valid = Int32(0)
            response_pending = Int32(0)
            if warp == Int32(SCHEDULER_WARP):
                if cta_rank == Int32(0):
                    claim_pipeline.producer_acquire(claim_producer)
                    with cute.arch.elect_one():
                        claim_and_broadcast(claim_counter, claim_response, claim_pipeline.producer_get_barrier(claim_producer), CLUSTER_SIZE)
                    claim_producer.advance()
                # The expert table and the empty cursor bank (one cursor per section that looks experts up,
                # _stream_spec: the warp's claims only grow, so each section's targets do), while the claim is in
                # flight.
                _task_stream.decoder_prepare(
                    cursor_bank, self._stream_spec().cursor_slots, expert_table, tokens_per_expert, valid_tokens_per_expert, MLP_TILE_M, EXPERT_TABLE_CAP
                )
                claim_pipeline.consumer_wait(claim_consumer)
                claim = read_claim(claim_response)
                cute.arch.sync_warp()
                logical_cluster = comm_clusters + claim
                work_valid = Int32(claim < true_tasks)
                response_pending = Int32(1)
            # Ring-slot reuse: a minibatch's slot is the one of the minibatch mpm earlier, whose push blocks (a full
            # minibatch: only the last one is short, and it has no successor) the routed SwiGLU backward and Gate /
            # Up dgrad wait for.
            minibatches_per_macrobatch = Int32(macrobatch_size) // Int32(minibatch_size)
            reverse_dispatch_required = (Int32(minibatch_size) // Int32(STREAM_ROWS)) * _ceil_div_i32(routed_hidden_size, Int32(STREAM_COLUMNS))
            # The task table's constants once per CTA; the per-task decode reads them.
            task_table = self._task_table(
                num_tokens, num_local_tokens, shared_hidden_size, routed_hidden_size, intermediate_size, num_local_experts, macrobatch_size, minibatch_size
            )
            # The task stream (_task_stream): its section counts and generation constants once per CTA, and the decode
            # cursor (position, generation, macrobatch, minibatch, task range, segment range), moved forward per task.
            stream_spec = self._stream_spec()
            stream_counts = self._stream_counts(*task_table)
            stream_shape = _task_stream.stream_shape(
                stream_spec, stream_counts, num_tokens, Int32(macrobatch_size), Int32(minibatch_size), task_table[11], num_local_experts
            )
            cursor_position, cursor_g, cursor_macro, cursor_mini, cursor_begin, cursor_end, cursor_first, cursor_next = _task_stream.stream_cursor(
                stream_spec, stream_counts, stream_shape, completed_segment_offsets
            )
            stream_reads_metadata = _task_stream.stream_reads_metadata(stream_shape)
            # The routed TMA descriptors (the prologue launch's global copies) into the tensormap proxy once per CTA,
            # before this CTA's first use of them: in each producer warp the elected lane, which issues every TMA of
            # the warp, fences the descriptors it issues copies with; the warp syncs after (see ROUTED_TMA_POSITIONS).
            if warp == Int32(AB_TMA_PRODUCER_WARP):
                with cute.arch.elect_one():
                    for position in AB_TMA_POSITIONS:
                        cpasync.fence_tma_desc_acquire(_tensormap_ptr(tensormaps, position))
                    if cutlass.const_expr(self.SHARED_MXFP8):
                        for slot in SH_AB_SLOTS:
                            cpasync.fence_tma_desc_acquire(_sh_tensormap_ptr(tensormaps, slot))
                        if cutlass.const_expr(self.recompute_shared_context):
                            for slot in SH_REPLAY_AB_SLOTS:
                                cpasync.fence_tma_desc_acquire(_sh_tensormap_ptr(tensormaps, slot))
                cute.arch.sync_warp()
            elif warp == Int32(SF_PRODUCER_WARP):
                with cute.arch.elect_one():
                    for position in SF_TMA_POSITIONS:
                        cpasync.fence_tma_desc_acquire(_tensormap_ptr(tensormaps, position))
                    if cutlass.const_expr(self.SHARED_MXFP8):
                        for slot in SH_SF_SLOTS:
                            cpasync.fence_tma_desc_acquire(_sh_tensormap_ptr(tensormaps, slot))
                        if cutlass.const_expr(self.recompute_shared_context):
                            for slot in SH_REPLAY_SF_SLOTS:
                                cpasync.fence_tma_desc_acquire(_sh_tensormap_ptr(tensormaps, slot))
                cute.arch.sync_warp()
            elif warp == Int32(0):
                with cute.arch.elect_one():
                    for position in D_TMA_POSITIONS:
                        cpasync.fence_tma_desc_acquire(_tensormap_ptr(tensormaps, position))
                    if cutlass.const_expr(self.SHARED_MXFP8):
                        for slot in SH_D_SLOTS:
                            cpasync.fence_tma_desc_acquire(_sh_tensormap_ptr(tensormaps, slot))
                        if cutlass.const_expr(self.recompute_shared_context):
                            for slot in SH_REPLAY_D_SLOTS:
                                cpasync.fence_tma_desc_acquire(_sh_tensormap_ptr(tensormaps, slot))
                cute.arch.sync_warp()
            # The record of the current task (TASK_INFO_FIELDS): decoded by the scheduler warp, read back by every other warp.
            # The loop runs until a stop record (active = 0), whose needs_drain is always 0 (no capacity tail is launched).
            active = Int32(1)
            needs_drain = Int32(0)
            kind = Int32(0)
            macro = Int32(0)
            generation = Int32(0)
            local = Int32(0)
            sync_before = Int32(0)
            valid = Int32(0)
            expert = Int32(0)
            row = Int32(0)
            column = Int32(0)
            k_start = Int32(0)
            k_end = Int32(0)
            first = Int32(0)
            wgrad_begin = Int32(0)
            wgrad_end = Int32(0)
            padded_end = Int32(0)
            segment_base = Int32(0)
            while active != Int32(0):
                if warp == Int32(SCHEDULER_WARP):
                    # Scheduler warp of this CTA: decode the work item once (the whole warp runs the decode uniformly),
                    # wait for a routed Wgrad's operands, publish the record.  The claim for the next item is
                    # issued once the stage it will fill is free (every consumer has taken the record before the
                    # current one) and both CTAs have released the response (claim depth 1).
                    active = Int32(work_valid != Int32(0) and logical_cluster >= comm_clusters and logical_cluster < true_clusters)
                    needs_drain = Int32(work_valid != Int32(0) and logical_cluster >= true_clusters)
                    sync_before = Int32(0)  # stop record needs no barrier (cluster barrier follows the loop)
                    if active != Int32(0):
                        (
                            kind,
                            generation,
                            macro,
                            _,
                            local,
                            segment_base,
                            cursor_position,
                            cursor_g,
                            cursor_macro,
                            cursor_mini,
                            cursor_begin,
                            cursor_end,
                            cursor_first,
                            cursor_next,
                        ) = _task_stream.stream_decode(
                            stream_spec,
                            stream_counts,
                            stream_shape,
                            completed_segment_offsets,
                            logical_cluster - comm_clusters,
                            cursor_position,
                            cursor_g,
                            cursor_macro,
                            cursor_mini,
                            cursor_begin,
                            cursor_end,
                            cursor_first,
                            cursor_next,
                        )
                        task_local = _is_cta_local(kind)
                        # Both BF16 and E4M3 contexts fuse SwiGLU backward into Down dgrad epilogues and have no
                        # active CTA-local work (REPLAY_SWIGLU is a no-op): sync_before stays 0.
                        valid = Int32(0)
                        if task_local == Int32(0):
                            if cutlass.const_expr(self.has_shared):
                                is_shared_kind = kind <= Int32(SHARED_WGRAD_UP)
                                if cutlass.const_expr(self.recompute_shared_context):
                                    is_shared_kind = is_shared_kind or (kind >= Int32(REPLAY_SHARED_GATE))
                                if is_shared_kind:
                                    valid, expert, row, column, k_start, k_end, first = self._gemm_geometry(
                                        kind,
                                        macro,
                                        generation,
                                        local,
                                        num_tokens,
                                        tokens_per_expert,
                                        tokens_per_expert,
                                        tokens_per_expert,
                                        Int32(0),
                                        num_local_tokens=num_local_tokens,
                                        hidden_size=shared_hidden_size,
                                        intermediate_size=intermediate_size,
                                        num_local_experts=num_local_experts,
                                        macrobatch_size=macrobatch_size,
                                        minibatch_size=minibatch_size,
                                    )
                                    if cutlass.const_expr(self.SHARED_MXFP8):
                                        if valid != Int32(0):
                                            self._wait_shared_mxfp8_wgrad_inputs(kind, d_gate_up_ready, num_local_tokens, intermediate_size)
                                else:
                                    valid, expert, row, column, k_start, k_end, first, wgrad_begin, wgrad_end, padded_end = self._routed_gemm_geometry(
                                        kind,
                                        macro,
                                        generation,
                                        local,
                                        num_tokens,
                                        tokens_per_expert,
                                        valid_tokens_per_expert,
                                        cursor_bank,
                                        expert_table,
                                        routed_hidden_size,
                                        intermediate_size,
                                        macrobatch_size,
                                        minibatch_size,
                                        segment_base,
                                        completed_segment_experts,
                                        stream_reads_metadata,
                                    )
                                    if kind >= Int32(ROUTED_WGRAD_DOWN):
                                        if valid != Int32(0):
                                            self._wait_routed_wgrad_inputs(
                                                kind,
                                                macro,
                                                k_start,
                                                k_end,
                                                num_tokens,
                                                d_y_routed_ready,
                                                d_gate_up_ready,
                                                replayed_x_routed_ready,
                                                replayed_hidden_ready,
                                                wgrad_read_consumed,
                                                num_local_tokens,
                                                routed_hidden_size,
                                                intermediate_size,
                                                minibatch_size,
                                            )
                            else:
                                valid, expert, row, column, k_start, k_end, first, wgrad_begin, wgrad_end, padded_end = self._routed_gemm_geometry(
                                    kind,
                                    macro,
                                    generation,
                                    local,
                                    num_tokens,
                                    tokens_per_expert,
                                    valid_tokens_per_expert,
                                    cursor_bank,
                                    expert_table,
                                    routed_hidden_size,
                                    intermediate_size,
                                    macrobatch_size,
                                    minibatch_size,
                                    segment_base,
                                    completed_segment_experts,
                                    stream_reads_metadata,
                                )
                                if kind >= Int32(ROUTED_WGRAD_DOWN):
                                    if valid != Int32(0):
                                        self._wait_routed_wgrad_inputs(
                                            kind,
                                            macro,
                                            k_start,
                                            k_end,
                                            num_tokens,
                                            d_y_routed_ready,
                                            d_gate_up_ready,
                                            replayed_x_routed_ready,
                                            replayed_hidden_ready,
                                            wgrad_read_consumed,
                                            num_local_tokens,
                                            routed_hidden_size,
                                            intermediate_size,
                                            minibatch_size,
                                        )
                    task_pipeline.producer_acquire(task_producer)
                    with cute.arch.elect_one():
                        _store_task_record(
                            s_task_info,
                            task_producer.index,
                            active,
                            needs_drain,
                            kind,
                            macro,
                            generation,
                            local,
                            sync_before,
                            valid,
                            expert,
                            row,
                            column,
                            k_start,
                            k_end,
                            first,
                            wgrad_begin,
                            wgrad_end,
                            padded_end,
                        )
                        task_pipeline.producer_commit(task_producer)
                    task_producer.advance()
                    # The stage of the next record is free: every consumer has taken the record before this one.
                    task_pipeline.producer_acquire(task_producer)
                    if response_pending != Int32(0):
                        with cute.arch.elect_one():
                            claim_pipeline.consumer_release(claim_consumer)
                        claim_consumer.advance()
                    if active != Int32(0):
                        if cta_rank == Int32(0):
                            claim_pipeline.producer_acquire(claim_producer)
                            with cute.arch.elect_one():
                                claim_and_broadcast(claim_counter, claim_response, claim_pipeline.producer_get_barrier(claim_producer), CLUSTER_SIZE)
                            claim_producer.advance()
                        claim_pipeline.consumer_wait(claim_consumer)
                        # read_claim ends with fence.proxy.async.shared::cta: every lane's read of the response is
                        # ordered before the next claim's write into it, which the release (next task) admits.
                        claim = read_claim(claim_response)
                        cute.arch.sync_warp()
                        logical_cluster = comm_clusters + claim
                        work_valid = Int32(claim < true_tasks)
                        response_pending = Int32(1)
                else:
                    task_pipeline.consumer_wait(task_consumer)
                    (
                        active,
                        needs_drain,
                        kind,
                        macro,
                        generation,
                        local,
                        sync_before,
                        valid,
                        expert,
                        row,
                        column,
                        k_start,
                        k_end,
                        first,
                        wgrad_begin,
                        wgrad_end,
                        padded_end,
                    ) = _load_task_record(s_task_info, task_consumer.index, s_task_taken, warp)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        task_pipeline.consumer_release(task_consumer)
                    task_consumer.advance()
                # Both BF16 and E4M3 contexts fuse SwiGLU backward into Down dgrad epilogues: no CTA-local tasks and
                # no sync_before cluster barrier; only ROUTED_GATE_UP_DGRAD waits for reverse_dispatch_done here
                # (d_router_partials waits inside store_acc_dswiglu).
                if active != Int32(0) and generation >= minibatches_per_macrobatch:
                    if kind == Int32(ROUTED_GATE_UP_DGRAD) and warp == Int32(0):
                        with cute.arch.elect_one():
                            _counter_wait_gpu(reverse_dispatch_done, generation - minibatches_per_macrobatch, reverse_dispatch_required)
                        cute.arch.sync_warp()
                #
                # Task dispatch: routed WGrad first (highest count, shortest K), then routed dgrad,
                # shared expert (gated on has_shared), and low-frequency Replay last.
                #
                is_routed_kind = kind >= Int32(REPLAY_GATE)
                if cutlass.const_expr(self.recompute_shared_context):
                    is_routed_kind = is_routed_kind and (kind < Int32(REPLAY_SHARED_GATE))
                if active == Int32(0):
                    pass  # the stop record
                elif kind == Int32(SHARED_SWIGLU_BWD) or kind == Int32(ROUTED_SWIGLU_BWD) or kind == Int32(REPLAY_SWIGLU):
                    pass  # fused into Down dgrad epilogues for both BF16 and E4M3 contexts
                elif warp == Int32(SCHEDULER_WARP):
                    pass  # the scheduler warp runs no GEMM task (it decodes the next ones meanwhile)
                elif is_routed_kind:
                    # Routed GEMMs (WGrad first, then dgrad, low-frequency Replay last).
                    if valid == Int32(0):
                        if thread == Int32(0) and kind >= Int32(ROUTED_DOWN_DGRAD):
                            if kind >= Int32(ROUTED_WGRAD_DOWN):
                                if cta_rank == Int32(0):
                                    _retire_wgrad_reads(wgrad_read_consumed, macro, wgrad_begin, padded_end, num_tokens, minibatch_size, macrobatch_size)
                            elif _slot_reused(generation, num_tokens, minibatch_size, macrobatch_size) != Int32(0):
                                _counter_arrive_release_gpu(routed_buffers_done, generation)
                    else:
                        task = [kind, macro, generation, row, column, k_start, k_end, first, wgrad_begin, wgrad_end, padded_end]
                        if kind >= Int32(ROUTED_WGRAD_DOWN):
                            ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._routed_wgrad_gemm(
                                atoms, tensors, expert, routed_ctx, task, [ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer]
                            )
                        elif kind == Int32(ROUTED_DOWN_DGRAD):
                            dswiglu_outputs = [
                                scales[_S.D_GATE_FP8],
                                scales[_S.D_UP_FP8],
                                scales[_S.D_GATE],
                                scales[_S.D_UP],
                                scales[_S.D_GATE_FP8_T],
                                scales[_S.D_UP_FP8_T],
                                scales[_S.HIDDEN_FP8_T],
                                scales[_S.D_GATE_T],
                                scales[_S.D_UP_T],
                                scales[_S.HIDDEN_T],
                                scales[_S.GATE_BF16],
                                scales[_S.UP_BF16],
                            ]
                            if cutlass.const_expr(self.E4M3_CONTEXT):
                                dswiglu_outputs = dswiglu_outputs + [
                                    scales[_S.GATE],
                                    scales[_S.UP],
                                    scales[_S.REPLAY_GATE_BF16],
                                    scales[_S.REPLAY_UP_BF16],
                                ]
                            ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._routed_gemm(
                                atoms,
                                tensors,
                                _B.A_D_Y,
                                _B.B_DOWN_T,
                                _B.D_D_HIDDEN,
                                expert,
                                routed_ctx,
                                task,
                                [ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer],
                                b_weight=True,
                                dswiglu=[
                                    dswiglu_outputs,
                                    router_weights,
                                    schedule_peer_rank,
                                    d_router_weight_partials,
                                    swiglu_limit,
                                    situ_beta1,
                                    situ_beta2,
                                    [reverse_dispatch_done, generation, minibatches_per_macrobatch, reverse_dispatch_required],
                                ],
                            )
                        elif kind == Int32(ROUTED_GATE_UP_DGRAD):
                            ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._routed_gemm(
                                atoms,
                                tensors,
                                _B.A_D_GATE,
                                _B.B_GATE_T,
                                _B.D_D_X,
                                expert,
                                routed_ctx,
                                task,
                                [ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer],
                                a2=_B.A_D_UP,
                                b2=_B.B_UP_T,
                                b_weight=True,
                            )
                        else:  # REPLAY_GATE / REPLAY_UP (low-frequency Replay last)
                            if cutlass.const_expr(self.E4M3_CONTEXT):
                                if kind == Int32(REPLAY_GATE):
                                    ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._routed_gemm(
                                        atoms,
                                        tensors,
                                        _B.A_X,
                                        _B.B_GATE,
                                        _B.D_GATE,
                                        expert,
                                        routed_ctx,
                                        task,
                                        [ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer],
                                        quant=[atoms[_B.T_GATE], tensors[_B.T_GATE], scales[_S.GATE]],
                                    )
                                else:
                                    ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._routed_gemm(
                                        atoms,
                                        tensors,
                                        _B.A_X,
                                        _B.B_UP,
                                        _B.D_UP,
                                        expert,
                                        routed_ctx,
                                        task,
                                        [ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer],
                                        quant=[atoms[_B.T_UP], tensors[_B.T_UP], scales[_S.UP]],
                                    )
                            else:
                                ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._routed_replay_gemm(
                                    atoms, tensors, expert, routed_ctx, task, [ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer]
                                )
                else:
                    # Shared-expert GEMMs (pruned at compile time when has_shared=False).
                    if cutlass.const_expr(self.has_shared):
                        if valid != Int32(0):
                            if cutlass.const_expr(self.SHARED_MXFP8):
                                sh_w_epi_mma = atb_mma if self.accumulate_wgrad else abt_mma
                                sh_w_sD = sD_atb if self.accumulate_wgrad else sD_abt
                                sh_w_epi_tile = atb_epi_tile if self.accumulate_wgrad else abt_epi_tile
                                sh_replay_ran = Int32(0)
                                if cutlass.const_expr(self.recompute_shared_context):
                                    if kind >= Int32(REPLAY_SHARED_GATE):
                                        sh_replay_ran = Int32(1)
                                        sh_replay_idx = kind - Int32(REPLAY_SHARED_GATE)
                                        sh_b_slot = Int32(_ShTm.B_GATE_SH) + sh_replay_idx
                                        sh_sfb_slot = Int32(_ShTm.SFB_GATE_SH) + sh_replay_idx
                                        sh_d_slot = Int32(_ShTm.D_GATE_SH) + sh_replay_idx
                                        if cutlass.const_expr(self.E4M3_CONTEXT):
                                            if kind == Int32(REPLAY_SHARED_GATE):
                                                ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._run_shared_mxfp8_gemm(
                                                    abt_mma,
                                                    routed_mma,
                                                    routed_mma_sfb,
                                                    cluster_layout_vmnk,
                                                    cluster_layout_sfb_vmnk,
                                                    sh_replay_ctx[0],
                                                    sh_replay_ctx[1],
                                                    sh_replay_ctx[2],
                                                    sh_replay_ctx[3],
                                                    sh_replay_ctx[4],
                                                    sh_replay_ctx[5],
                                                    sh_replay_ctx[6],
                                                    sh_replay_ctx[7],
                                                    sh_replay_ctx[0],
                                                    sh_replay_ctx[1],
                                                    sh_replay_ctx[2],
                                                    sh_replay_ctx[3],
                                                    sh_replay_ctx[4],
                                                    sh_replay_ctx[5],
                                                    sh_replay_ctx[6],
                                                    sh_replay_ctx[7],
                                                    sh_replay_ctx[8],
                                                    sh_replay_ctx[9],
                                                    sA,
                                                    sB,
                                                    sSFA,
                                                    sSFB,
                                                    sD_abt,
                                                    abt_epi_tile,
                                                    arena,
                                                    acc_ptr,
                                                    ab_pipeline,
                                                    sf_pipeline,
                                                    acc_pipeline,
                                                    ab_producer,
                                                    ab_consumer,
                                                    sf_producer,
                                                    sf_consumer,
                                                    acc_producer,
                                                    acc_consumer,
                                                    thread,
                                                    warp,
                                                    cta_rank,
                                                    kind,
                                                    row,
                                                    column,
                                                    d_gate_up_ready,
                                                    d_hidden_ready,
                                                    num_local_tokens,
                                                    intermediate_size,
                                                    False,
                                                    False,
                                                    tensormaps,
                                                    int(_ShTm.A_X_SH),
                                                    int(_ShTm.B_GATE_SH),
                                                    int(_ShTm.SFA_X_SH),
                                                    int(_ShTm.SFB_GATE_SH),
                                                    d_store_slot=int(_ShTm.D_GATE_SH),
                                                    quant=[sh_replay_ctx[10], sh_replay_ctx[11], sh_replay_ctx[12]],
                                                )
                                            else:
                                                ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._run_shared_mxfp8_gemm(
                                                    abt_mma,
                                                    routed_mma,
                                                    routed_mma_sfb,
                                                    cluster_layout_vmnk,
                                                    cluster_layout_sfb_vmnk,
                                                    sh_replay_ctx[0],
                                                    sh_replay_ctx[1],
                                                    sh_replay_ctx[2],
                                                    sh_replay_ctx[3],
                                                    sh_replay_ctx[4],
                                                    sh_replay_ctx[5],
                                                    sh_replay_ctx[6],
                                                    sh_replay_ctx[7],
                                                    sh_replay_ctx[0],
                                                    sh_replay_ctx[1],
                                                    sh_replay_ctx[2],
                                                    sh_replay_ctx[3],
                                                    sh_replay_ctx[4],
                                                    sh_replay_ctx[5],
                                                    sh_replay_ctx[6],
                                                    sh_replay_ctx[7],
                                                    sh_replay_ctx[8],
                                                    sh_replay_ctx[9],
                                                    sA,
                                                    sB,
                                                    sSFA,
                                                    sSFB,
                                                    sD_abt,
                                                    abt_epi_tile,
                                                    arena,
                                                    acc_ptr,
                                                    ab_pipeline,
                                                    sf_pipeline,
                                                    acc_pipeline,
                                                    ab_producer,
                                                    ab_consumer,
                                                    sf_producer,
                                                    sf_consumer,
                                                    acc_producer,
                                                    acc_consumer,
                                                    thread,
                                                    warp,
                                                    cta_rank,
                                                    kind,
                                                    row,
                                                    column,
                                                    d_gate_up_ready,
                                                    d_hidden_ready,
                                                    num_local_tokens,
                                                    intermediate_size,
                                                    False,
                                                    False,
                                                    tensormaps,
                                                    int(_ShTm.A_X_SH),
                                                    int(_ShTm.B_UP_SH),
                                                    int(_ShTm.SFA_X_SH),
                                                    int(_ShTm.SFB_UP_SH),
                                                    d_store_slot=int(_ShTm.D_UP_SH),
                                                    quant=[sh_replay_ctx[13], sh_replay_ctx[14], sh_replay_ctx[15]],
                                                )
                                        else:
                                            ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._run_shared_mxfp8_gemm(
                                                abt_mma,
                                                routed_mma,
                                                routed_mma_sfb,
                                                cluster_layout_vmnk,
                                                cluster_layout_sfb_vmnk,
                                                sh_replay_ctx[0],
                                                sh_replay_ctx[1],
                                                sh_replay_ctx[2],
                                                sh_replay_ctx[3],
                                                sh_replay_ctx[4],
                                                sh_replay_ctx[5],
                                                sh_replay_ctx[6],
                                                sh_replay_ctx[7],
                                                sh_replay_ctx[0],
                                                sh_replay_ctx[1],
                                                sh_replay_ctx[2],
                                                sh_replay_ctx[3],
                                                sh_replay_ctx[4],
                                                sh_replay_ctx[5],
                                                sh_replay_ctx[6],
                                                sh_replay_ctx[7],
                                                sh_replay_ctx[8],
                                                sh_replay_ctx[9],
                                                sA,
                                                sB,
                                                sSFA,
                                                sSFB,
                                                sD_abt,
                                                abt_epi_tile,
                                                arena,
                                                acc_ptr,
                                                ab_pipeline,
                                                sf_pipeline,
                                                acc_pipeline,
                                                ab_producer,
                                                ab_consumer,
                                                sf_producer,
                                                sf_consumer,
                                                acc_producer,
                                                acc_consumer,
                                                thread,
                                                warp,
                                                cta_rank,
                                                kind,
                                                row,
                                                column,
                                                d_gate_up_ready,
                                                d_hidden_ready,
                                                num_local_tokens,
                                                intermediate_size,
                                                False,
                                                False,
                                                tensormaps,
                                                int(_ShTm.A_X_SH),
                                                sh_b_slot,
                                                int(_ShTm.SFA_X_SH),
                                                sh_sfb_slot,
                                                d_store_slot=sh_d_slot,
                                            )
                                if sh_replay_ran == Int32(0):
                                    if kind >= Int32(SHARED_WGRAD_DOWN):
                                        # 3-into-1 unified MXFP8 shared Wgrad (Down / Gate / Up share one instantiation).
                                        wgrad_m = kind - Int32(SHARED_WGRAD_DOWN)
                                        sh_a_slot = Int32(_ShTm.WA_D_Y) + wgrad_m
                                        sh_b_slot = Int32(_ShTm.WB_HIDDEN) + cutlass.min(wgrad_m, Int32(1))
                                        sh_sfa_slot = Int32(_ShTm.SFA_D_Y_T) + wgrad_m
                                        sh_sfb_slot = Int32(_ShTm.SFB_HIDDEN_T) + cutlass.min(wgrad_m, Int32(1))
                                        sh_d_slot = Int32(_ShTm.WD_DOWN) + wgrad_m
                                        sh_d_add_slot = Int32(_ShTm.WD_DOWN_ADD) + wgrad_m
                                        ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._run_shared_mxfp8_gemm(
                                            sh_w_epi_mma,
                                            routed_mma,
                                            routed_mma_sfb,
                                            cluster_layout_vmnk,
                                            cluster_layout_sfb_vmnk,
                                            atoms[_B.SH_WA_D_Y],
                                            tensors[_B.SH_WA_D_Y],
                                            atoms[_B.SH_WB_HIDDEN],
                                            tensors[_B.SH_WB_HIDDEN],
                                            sh_sf_atoms[6],
                                            sh_sf_tensors[6],
                                            sh_sf_atoms[9],
                                            sh_sf_tensors[9],
                                            atoms[_B.SH_WA_D_Y],
                                            tensors[_B.SH_WA_D_Y],
                                            atoms[_B.SH_WB_HIDDEN],
                                            tensors[_B.SH_WB_HIDDEN],
                                            sh_sf_atoms[6],
                                            sh_sf_tensors[6],
                                            sh_sf_atoms[9],
                                            sh_sf_tensors[9],
                                            atoms[_B.SH_WD_DOWN],
                                            tensors[_B.SH_WD_DOWN],
                                            sA,
                                            sB,
                                            sSFA,
                                            sSFB,
                                            sh_w_sD,
                                            sh_w_epi_tile,
                                            arena,
                                            acc_ptr,
                                            ab_pipeline,
                                            sf_pipeline,
                                            acc_pipeline,
                                            ab_producer,
                                            ab_consumer,
                                            sf_producer,
                                            sf_consumer,
                                            acc_producer,
                                            acc_consumer,
                                            thread,
                                            warp,
                                            cta_rank,
                                            kind,
                                            row,
                                            column,
                                            d_gate_up_ready,
                                            d_hidden_ready,
                                            num_local_tokens,
                                            intermediate_size,
                                            True,
                                            False,
                                            tensormaps,
                                            sh_a_slot,
                                            sh_b_slot,
                                            sh_sfa_slot,
                                            sh_sfb_slot,
                                            d_store_slot=sh_d_slot,
                                            d_add_slot=sh_d_add_slot,
                                            d_add_atom=shared_wgrad_add[0][0],
                                            d_add_tensor=shared_wgrad_add[0][1],
                                        )
                                    elif kind == Int32(SHARED_DOWN_DGRAD):
                                        sh_mx_dswiglu = [
                                            sh_extra_tensors,
                                            router_weights,
                                            schedule_peer_rank,
                                            d_router_weight_partials,
                                            swiglu_limit,
                                            situ_beta1,
                                            situ_beta2,
                                            [reverse_dispatch_done, Int32(0), Int32(1), Int32(0)],
                                        ]
                                        ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._run_shared_mxfp8_gemm(
                                            abt_mma,
                                            routed_mma,
                                            routed_mma_sfb,
                                            cluster_layout_vmnk,
                                            cluster_layout_sfb_vmnk,
                                            atoms[_B.SH_A_D_Y],
                                            tensors[_B.SH_A_D_Y],
                                            atoms[_B.SH_B_DOWN],
                                            tensors[_B.SH_B_DOWN],
                                            sh_sf_atoms[0],
                                            sh_sf_tensors[0],
                                            sh_sf_atoms[3],
                                            sh_sf_tensors[3],
                                            atoms[_B.SH_A_D_Y],
                                            tensors[_B.SH_A_D_Y],
                                            atoms[_B.SH_B_DOWN],
                                            tensors[_B.SH_B_DOWN],
                                            sh_sf_atoms[0],
                                            sh_sf_tensors[0],
                                            sh_sf_atoms[3],
                                            sh_sf_tensors[3],
                                            atoms[_B.SH_D_D_HIDDEN],
                                            tensors[_B.SH_D_D_HIDDEN],
                                            sA,
                                            sB,
                                            sSFA,
                                            sSFB,
                                            sD_abt,
                                            abt_epi_tile,
                                            arena,
                                            acc_ptr,
                                            ab_pipeline,
                                            sf_pipeline,
                                            acc_pipeline,
                                            ab_producer,
                                            ab_consumer,
                                            sf_producer,
                                            sf_consumer,
                                            acc_producer,
                                            acc_consumer,
                                            thread,
                                            warp,
                                            cta_rank,
                                            kind,
                                            row,
                                            column,
                                            d_gate_up_ready,
                                            d_hidden_ready,
                                            num_local_tokens,
                                            intermediate_size,
                                            False,
                                            False,
                                            tensormaps,
                                            int(_ShTm.A_D_Y),
                                            int(_ShTm.B_DOWN),
                                            int(_ShTm.SFA_D_Y),
                                            int(_ShTm.SFB_DOWN),
                                            d_store_slot=int(_ShTm.D_D_HIDDEN),
                                            dswiglu=sh_mx_dswiglu,
                                        )
                                    else:  # SHARED_GATE_UP_DGRAD
                                        ab_producer, ab_consumer, sf_producer, sf_consumer, acc_producer, acc_consumer = self._run_shared_mxfp8_gemm(
                                            abt_mma,
                                            routed_mma,
                                            routed_mma_sfb,
                                            cluster_layout_vmnk,
                                            cluster_layout_sfb_vmnk,
                                            atoms[_B.SH_A_D_GATE],
                                            tensors[_B.SH_A_D_GATE],
                                            atoms[_B.SH_B_GATE],
                                            tensors[_B.SH_B_GATE],
                                            sh_sf_atoms[1],
                                            sh_sf_tensors[1],
                                            sh_sf_atoms[4],
                                            sh_sf_tensors[4],
                                            atoms[_B.SH_A_D_UP],
                                            tensors[_B.SH_A_D_UP],
                                            atoms[_B.SH_B_UP],
                                            tensors[_B.SH_B_UP],
                                            sh_sf_atoms[2],
                                            sh_sf_tensors[2],
                                            sh_sf_atoms[5],
                                            sh_sf_tensors[5],
                                            atoms[_B.SH_D_D_X],
                                            tensors[_B.SH_D_D_X],
                                            sA,
                                            sB,
                                            sSFA,
                                            sSFB,
                                            sD_abt,
                                            abt_epi_tile,
                                            arena,
                                            acc_ptr,
                                            ab_pipeline,
                                            sf_pipeline,
                                            acc_pipeline,
                                            ab_producer,
                                            ab_consumer,
                                            sf_producer,
                                            sf_consumer,
                                            acc_producer,
                                            acc_consumer,
                                            thread,
                                            warp,
                                            cta_rank,
                                            kind,
                                            row,
                                            column,
                                            d_gate_up_ready,
                                            d_hidden_ready,
                                            num_local_tokens,
                                            intermediate_size,
                                            False,
                                            True,
                                            tensormaps,
                                            int(_ShTm.A_D_GATE),
                                            int(_ShTm.B_GATE),
                                            int(_ShTm.SFA_D_GATE),
                                            int(_ShTm.SFB_GATE),
                                            a2_slot=int(_ShTm.A_D_UP),
                                            b2_slot=int(_ShTm.B_UP),
                                            sfa2_slot=int(_ShTm.SFA_D_UP),
                                            sfb2_slot=int(_ShTm.SFB_UP),
                                            d_store_slot=int(_ShTm.D_D_X),
                                        )
                            else:
                                sh_replay_ran = Int32(0)
                                if cutlass.const_expr(self.recompute_shared_context):
                                    if kind >= Int32(REPLAY_SHARED_GATE):
                                        sh_replay_ran = Int32(1)
                                        sr_mma = sh_replay_ctx[0]
                                        sr_atoms = sh_replay_ctx[3]
                                        sr_tensors = sh_replay_ctx[4]
                                        if kind == Int32(REPLAY_SHARED_GATE):
                                            ab_producer, ab_consumer, acc_producer, acc_consumer = self._run_one_gemm(
                                                self.shared_replay,
                                                sr_mma,
                                                sr_atoms[0],
                                                sr_tensors[0],
                                                sr_atoms[1],
                                                sr_tensors[1],
                                                sr_atoms[0],
                                                sr_tensors[0],
                                                sr_atoms[1],
                                                sr_tensors[1],
                                                sr_atoms[3],
                                                sr_tensors[3],
                                                sA_sr,
                                                sB_sr,
                                                sD_abt,
                                                abt_epi_tile,
                                                acc_ptr,
                                                ab_pipeline,
                                                acc_pipeline,
                                                ab_producer,
                                                ab_consumer,
                                                acc_producer,
                                                acc_consumer,
                                                thread,
                                                warp,
                                                cta_rank,
                                                kind,
                                                macro,
                                                generation,
                                                row,
                                                column,
                                                k_start,
                                                k_end,
                                                num_tokens,
                                                d_y_routed_ready,
                                                d_gate_up_ready,
                                                replayed_x_routed_ready,
                                                d_hidden_ready,
                                                d_x_routed_ready,
                                                replayed_gate_up_ready,
                                                routed_buffers_done,
                                                False,
                                                False,
                                                num_local_tokens=num_local_tokens,
                                                hidden_size=shared_hidden_size,
                                                intermediate_size=intermediate_size,
                                                macrobatch_size=macrobatch_size,
                                                minibatch_size=minibatch_size,
                                            )
                                        else:
                                            ab_producer, ab_consumer, acc_producer, acc_consumer = self._run_one_gemm(
                                                self.shared_replay,
                                                sr_mma,
                                                sr_atoms[0],
                                                sr_tensors[0],
                                                sr_atoms[2],
                                                sr_tensors[2],
                                                sr_atoms[0],
                                                sr_tensors[0],
                                                sr_atoms[2],
                                                sr_tensors[2],
                                                sr_atoms[4],
                                                sr_tensors[4],
                                                sA_sr,
                                                sB_sr,
                                                sD_abt,
                                                abt_epi_tile,
                                                acc_ptr,
                                                ab_pipeline,
                                                acc_pipeline,
                                                ab_producer,
                                                ab_consumer,
                                                acc_producer,
                                                acc_consumer,
                                                thread,
                                                warp,
                                                cta_rank,
                                                kind,
                                                macro,
                                                generation,
                                                row,
                                                column,
                                                k_start,
                                                k_end,
                                                num_tokens,
                                                d_y_routed_ready,
                                                d_gate_up_ready,
                                                replayed_x_routed_ready,
                                                d_hidden_ready,
                                                d_x_routed_ready,
                                                replayed_gate_up_ready,
                                                routed_buffers_done,
                                                False,
                                                False,
                                                num_local_tokens=num_local_tokens,
                                                hidden_size=shared_hidden_size,
                                                intermediate_size=intermediate_size,
                                                macrobatch_size=macrobatch_size,
                                                minibatch_size=minibatch_size,
                                            )
                                if sh_replay_ran == Int32(0):
                                    if kind == Int32(SHARED_DOWN_DGRAD):
                                        ab_producer, ab_consumer, acc_producer, acc_consumer = self._run_one_gemm(
                                            self.abt,
                                            abt_mma,
                                            atoms[_B.SH_A_D_Y],
                                            tensors[_B.SH_A_D_Y],
                                            atoms[_B.SH_B_DOWN],
                                            tensors[_B.SH_B_DOWN],
                                            atoms[_B.SH_A_D_Y],
                                            tensors[_B.SH_A_D_Y],
                                            atoms[_B.SH_B_DOWN],
                                            tensors[_B.SH_B_DOWN],
                                            atoms[_B.SH_D_D_HIDDEN],
                                            tensors[_B.SH_D_D_HIDDEN],
                                            sA_abt,
                                            sB_abt,
                                            sD_abt,
                                            abt_epi_tile,
                                            acc_ptr,
                                            ab_pipeline,
                                            acc_pipeline,
                                            ab_producer,
                                            ab_consumer,
                                            acc_producer,
                                            acc_consumer,
                                            thread,
                                            warp,
                                            cta_rank,
                                            kind,
                                            macro,
                                            generation,
                                            row,
                                            column,
                                            k_start,
                                            k_end,
                                            num_tokens,
                                            d_y_routed_ready,
                                            d_gate_up_ready,
                                            replayed_x_routed_ready,
                                            d_hidden_ready,
                                            d_x_routed_ready,
                                            replayed_gate_up_ready,
                                            routed_buffers_done,
                                            False,
                                            False,
                                            dswiglu=shared_dswiglu,
                                            num_local_tokens=num_local_tokens,
                                            hidden_size=shared_hidden_size,
                                            intermediate_size=intermediate_size,
                                            macrobatch_size=macrobatch_size,
                                            minibatch_size=minibatch_size,
                                        )
                                    elif kind == Int32(SHARED_GATE_UP_DGRAD):
                                        ab_producer, ab_consumer, acc_producer, acc_consumer = self._run_one_gemm(
                                            self.abt,
                                            abt_mma,
                                            atoms[_B.SH_A_D_GATE],
                                            tensors[_B.SH_A_D_GATE],
                                            atoms[_B.SH_B_GATE],
                                            tensors[_B.SH_B_GATE],
                                            atoms[_B.SH_A_D_UP],
                                            tensors[_B.SH_A_D_UP],
                                            atoms[_B.SH_B_UP],
                                            tensors[_B.SH_B_UP],
                                            atoms[_B.SH_D_D_X],
                                            tensors[_B.SH_D_D_X],
                                            sA_abt,
                                            sB_abt,
                                            sD_abt,
                                            abt_epi_tile,
                                            acc_ptr,
                                            ab_pipeline,
                                            acc_pipeline,
                                            ab_producer,
                                            ab_consumer,
                                            acc_producer,
                                            acc_consumer,
                                            thread,
                                            warp,
                                            cta_rank,
                                            kind,
                                            macro,
                                            generation,
                                            row,
                                            column,
                                            k_start,
                                            k_end,
                                            num_tokens,
                                            d_y_routed_ready,
                                            d_gate_up_ready,
                                            replayed_x_routed_ready,
                                            d_hidden_ready,
                                            d_x_routed_ready,
                                            replayed_gate_up_ready,
                                            routed_buffers_done,
                                            False,
                                            True,
                                            num_local_tokens=num_local_tokens,
                                            hidden_size=shared_hidden_size,
                                            intermediate_size=intermediate_size,
                                            macrobatch_size=macrobatch_size,
                                            minibatch_size=minibatch_size,
                                        )
                                    elif kind == Int32(SHARED_WGRAD_DOWN):
                                        ab_producer, ab_consumer, acc_producer, acc_consumer = self._run_one_gemm(
                                            self.atb,
                                            atb_mma,
                                            atoms[_B.SH_WA_D_Y],
                                            tensors[_B.SH_WA_D_Y],
                                            atoms[_B.SH_WB_HIDDEN],
                                            tensors[_B.SH_WB_HIDDEN],
                                            atoms[_B.SH_WA_D_Y],
                                            tensors[_B.SH_WA_D_Y],
                                            atoms[_B.SH_WB_HIDDEN],
                                            tensors[_B.SH_WB_HIDDEN],
                                            atoms[_B.SH_WD_DOWN],
                                            tensors[_B.SH_WD_DOWN],
                                            sA_atb,
                                            sB_atb,
                                            sD_atb,
                                            atb_epi_tile,
                                            acc_ptr,
                                            ab_pipeline,
                                            acc_pipeline,
                                            ab_producer,
                                            ab_consumer,
                                            acc_producer,
                                            acc_consumer,
                                            thread,
                                            warp,
                                            cta_rank,
                                            kind,
                                            macro,
                                            generation,
                                            row,
                                            column,
                                            k_start,
                                            k_end,
                                            num_tokens,
                                            d_y_routed_ready,
                                            d_gate_up_ready,
                                            replayed_x_routed_ready,
                                            d_hidden_ready,
                                            d_x_routed_ready,
                                            replayed_gate_up_ready,
                                            routed_buffers_done,
                                            True,
                                            False,
                                            d_add_atom=shared_wgrad_add[0][0],
                                            d_add_tensor=shared_wgrad_add[0][1],
                                            first_contribution=shared_wgrad_first,
                                            num_local_tokens=num_local_tokens,
                                            hidden_size=shared_hidden_size,
                                            intermediate_size=intermediate_size,
                                            macrobatch_size=macrobatch_size,
                                            minibatch_size=minibatch_size,
                                        )
                                    elif kind == Int32(SHARED_WGRAD_GATE):
                                        ab_producer, ab_consumer, acc_producer, acc_consumer = self._run_one_gemm(
                                            self.atb,
                                            atb_mma,
                                            atoms[_B.SH_WA_D_GATE],
                                            tensors[_B.SH_WA_D_GATE],
                                            atoms[_B.SH_WB_X],
                                            tensors[_B.SH_WB_X],
                                            atoms[_B.SH_WA_D_GATE],
                                            tensors[_B.SH_WA_D_GATE],
                                            atoms[_B.SH_WB_X],
                                            tensors[_B.SH_WB_X],
                                            atoms[_B.SH_WD_GATE],
                                            tensors[_B.SH_WD_GATE],
                                            sA_atb,
                                            sB_atb,
                                            sD_atb,
                                            atb_epi_tile,
                                            acc_ptr,
                                            ab_pipeline,
                                            acc_pipeline,
                                            ab_producer,
                                            ab_consumer,
                                            acc_producer,
                                            acc_consumer,
                                            thread,
                                            warp,
                                            cta_rank,
                                            kind,
                                            macro,
                                            generation,
                                            row,
                                            column,
                                            k_start,
                                            k_end,
                                            num_tokens,
                                            d_y_routed_ready,
                                            d_gate_up_ready,
                                            replayed_x_routed_ready,
                                            d_hidden_ready,
                                            d_x_routed_ready,
                                            replayed_gate_up_ready,
                                            routed_buffers_done,
                                            True,
                                            False,
                                            d_add_atom=shared_wgrad_add[1][0],
                                            d_add_tensor=shared_wgrad_add[1][1],
                                            first_contribution=shared_wgrad_first,
                                            num_local_tokens=num_local_tokens,
                                            hidden_size=shared_hidden_size,
                                            intermediate_size=intermediate_size,
                                            macrobatch_size=macrobatch_size,
                                            minibatch_size=minibatch_size,
                                        )
                                    else:
                                        ab_producer, ab_consumer, acc_producer, acc_consumer = self._run_one_gemm(
                                            self.atb,
                                            atb_mma,
                                            atoms[_B.SH_WA_D_UP],
                                            tensors[_B.SH_WA_D_UP],
                                            atoms[_B.SH_WB_X],
                                            tensors[_B.SH_WB_X],
                                            atoms[_B.SH_WA_D_UP],
                                            tensors[_B.SH_WA_D_UP],
                                            atoms[_B.SH_WB_X],
                                            tensors[_B.SH_WB_X],
                                            atoms[_B.SH_WD_UP],
                                            tensors[_B.SH_WD_UP],
                                            sA_atb,
                                            sB_atb,
                                            sD_atb,
                                            atb_epi_tile,
                                            acc_ptr,
                                            ab_pipeline,
                                            acc_pipeline,
                                            ab_producer,
                                            ab_consumer,
                                            acc_producer,
                                            acc_consumer,
                                            thread,
                                            warp,
                                            cta_rank,
                                            kind,
                                            macro,
                                            generation,
                                            row,
                                            column,
                                            k_start,
                                            k_end,
                                            num_tokens,
                                            d_y_routed_ready,
                                            d_gate_up_ready,
                                            replayed_x_routed_ready,
                                            d_hidden_ready,
                                            d_x_routed_ready,
                                            replayed_gate_up_ready,
                                            routed_buffers_done,
                                            True,
                                            False,
                                            d_add_atom=shared_wgrad_add[2][0],
                                            d_add_tensor=shared_wgrad_add[2][1],
                                            first_contribution=shared_wgrad_first,
                                            num_local_tokens=num_local_tokens,
                                            hidden_size=shared_hidden_size,
                                            intermediate_size=intermediate_size,
                                            macrobatch_size=macrobatch_size,
                                            minibatch_size=minibatch_size,
                                        )
            if warp == Int32(SCHEDULER_WARP) and cta_rank == Int32(0):
                claim_pipeline.producer_tail(claim_producer)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(acc_ptr)


class _PersistentMxfp8BwdMegaE4m3Context(_PersistentMxfp8BwdMega):
    """The backward of a ``gate_up_context="mxfp8"`` forward: the routed Gate / Up context is
    e4m3 with its scale tiles (dequantized by the routed SwiGLU backward, rewritten by the replay through
    ``mxgemm.store_acc_mxfp8`` next to the BF16 replay ring ``gate_routed`` / ``up_routed``).  The context's
    parameters, the ``_BE4m3Context`` / ``_SE4m3Context`` positions, the routed SwiGLU backward's shared
    memory and the replay epilogue differ; the rest of the kernel is shared."""

    E4M3_CONTEXT = True
    POSITIONS = (_BE4m3Context, _SE4m3Context)

    @cute.jit
    def __call__(
        self,
        x_peer_table: cute.Tensor,  # int64 (ep_size,): every rank's x buffer
        d_y_peer_table: cute.Tensor,  # int64 (ep_size,): dY buffers
        d_x_peer_table: cute.Tensor,  # int64 (ep_size,): routed dX buffers
        router_peer_table: cute.Tensor,  # int64 (ep_size,): router weights
        d_router_peer_table: cute.Tensor,  # int64 (ep_size,): router-weight gradient partials
        schedule_peer_rank: cute.Tensor,  # int32 (capacity,)
        schedule_peer_token_idx: cute.Tensor,  # int32 (capacity,)
        num_tokens: cute.Tensor,  # int32 (1,)
        tokens_per_expert: cute.Tensor,  # int32 (E,)
        valid_tokens_per_expert: cute.Tensor,  # int32 (E,): each expert's unpadded rows
        x_shared: cute.Tensor,  # bf16 (T, H)
        x_shared_ht: cute.Tensor,  # bf16 (H, T) view of x_shared
        d_y_shared: cute.Tensor,  # bf16 (T, H)
        d_y_shared_ht: cute.Tensor,  # bf16 (H, T) view of d_y_shared
        gate_shared: cute.Tensor,  # bf16 (T, I) context
        up_shared: cute.Tensor,  # bf16 (T, I) context
        hidden_shared_it: cute.Tensor,  # bf16 (I, T) view of the Hidden context
        w_shared_gate_hi: cute.Tensor,  # bf16 (H, I) view of the (I, H) weight
        w_shared_up_hi: cute.Tensor,  # bf16 (H, I) view of the (I, H) weight
        w_shared_down_ih: cute.Tensor,  # bf16 (I, H) view of the (H, I) weight
        d_hidden_shared: cute.Tensor,  # bf16 (T, I) out
        d_gate_shared: cute.Tensor,  # bf16 (T, I) out
        d_up_shared: cute.Tensor,  # bf16 (T, I) out
        d_gate_shared_it: cute.Tensor,  # bf16 (I, T) view of d_gate_shared
        d_up_shared_it: cute.Tensor,  # bf16 (I, T) view of d_up_shared
        d_x_shared: cute.Tensor,  # bf16 (T, H) out
        d_w_shared_gate: cute.Tensor,  # bf16 (I, H) out
        d_w_shared_up: cute.Tensor,  # bf16 (I, H) out
        d_w_shared_down: cute.Tensor,  # bf16 (H, I) out
        w_routed_gate: cute.Tensor,  # e4m3 (I, H, E) view of the (E, I, H) Gate weights
        w_routed_gate_sc: cute.Tensor,  # e8m0 scales of the Gate weights
        w_routed_up: cute.Tensor,  # e4m3 (I, H, E) view of the (E, I, H) Up weights
        w_routed_up_sc: cute.Tensor,  # e8m0 scales of the Up weights
        w_routed_gate_t: cute.Tensor,  # e4m3 (H, I, E) view of the (E, H, I) transposed Gate weights
        w_routed_gate_t_sc: cute.Tensor,  # e8m0 scales of the transposed Gate weights
        w_routed_up_t: cute.Tensor,  # e4m3 (H, I, E) view of the (E, H, I) transposed Up weights
        w_routed_up_t_sc: cute.Tensor,  # e8m0 scales of the transposed Up weights
        w_routed_down_t: cute.Tensor,  # e4m3 (I, H, E) view of the (E, I, H) transposed Down weights
        w_routed_down_t_sc: cute.Tensor,  # e8m0 scales of the transposed Down weights
        x_fp8_routed: cute.Tensor,  # e4m3 (M, H) replay dispatch out
        x_sc_routed: cute.Tensor,  # e8m0 scales of x_fp8_routed
        x_fp8_t_routed: cute.Tensor,  # e4m3 (H, M) context; a replayed macrobatch's stream rewrites it in place
        x_sc_t_routed: cute.Tensor,  # e8m0 scales of x_fp8_t_routed
        gate_routed: cute.Tensor,  # bf16 (M, I) replay Gate
        up_routed: cute.Tensor,  # bf16 (M, I) replay Up
        gate_fp8_routed: cute.Tensor,  # e4m3 (M, I) context
        gate_sc_routed: cute.Tensor,  # e8m0 scales of gate_fp8_routed
        up_fp8_routed: cute.Tensor,  # e4m3 (M, I) context
        up_sc_routed: cute.Tensor,  # e8m0 scales of up_fp8_routed
        hidden_fp8_routed: cute.Tensor,  # e4m3 (M, I) replay SwiGLU out
        hidden_sc_routed: cute.Tensor,  # e8m0 scales of hidden_fp8_routed
        hidden_fp8_t_routed: cute.Tensor,  # e4m3 (I, M) context
        hidden_sc_t_routed: cute.Tensor,  # e8m0 scales of hidden_fp8_t_routed
        d_y_fp8_routed: cute.Tensor,  # e4m3 (M, H) reverse-combine out
        d_y_sc_routed: cute.Tensor,  # e8m0 scales of d_y_fp8_routed
        d_y_fp8_t_routed: cute.Tensor,  # e4m3 (H, M)
        d_y_sc_t_routed: cute.Tensor,  # e8m0 scales of d_y_fp8_t_routed
        d_hidden_routed: cute.Tensor,  # bf16 (M, I) out
        d_x_routed: cute.Tensor,  # bf16 (M, H) out
        d_gate_fp8_routed: cute.Tensor,  # e4m3 (M, I) out
        d_gate_sc_routed: cute.Tensor,  # e8m0 scales of d_gate_fp8_routed
        d_gate_fp8_t_routed: cute.Tensor,  # e4m3 (I, M)
        d_gate_sc_t_routed: cute.Tensor,  # e8m0 scales of d_gate_fp8_t_routed
        d_up_fp8_routed: cute.Tensor,  # e4m3 (M, I) out
        d_up_sc_routed: cute.Tensor,  # e8m0 scales of d_up_fp8_routed
        d_up_fp8_t_routed: cute.Tensor,  # e4m3 (I, M)
        d_up_sc_t_routed: cute.Tensor,  # e8m0 scales of d_up_fp8_t_routed
        d_w_routed_gate: cute.Tensor,  # bf16 (I, H, E) view of the (E, I, H) out
        d_w_routed_up: cute.Tensor,  # bf16 (I, H, E) view of the (E, I, H) out
        d_w_routed_down: cute.Tensor,  # bf16 (H, I, E) view of the (E, H, I) out
        router_weights: cute.Tensor,  # f32 (schedule capacity,): the macrobatch ring rows' router weights (the
        # first macrobatch_size entries; the dY pulls write them)
        d_router_weight_partials: cute.Tensor,  # f32 (M, I / 128)
        # int32 counter (macrobatches,): unused by this kernel (no router-weight preload); the C++ backend uses
        # one word per macrobatch
        router_weights_ready: cute.Tensor,
        d_y_routed_ready: cute.Tensor,  # int32 counter (minibatches + macrobatches,): + the stream's head words
        d_hidden_ready: cute.Tensor,  # int32 counter (row blocks x column blocks,)
        d_gate_up_ready: cute.Tensor,  # int32 counter (row blocks,)
        d_x_routed_ready: cute.Tensor,  # int32 counter (minibatches,)
        replayed_x_routed_ready: cute.Tensor,  # int32 counter (minibatches,)
        replayed_gate_up_ready: cute.Tensor,  # int32 counter (routed row blocks x column blocks,)
        replayed_hidden_ready: cute.Tensor,  # int32 counter (routed row blocks,)
        routed_buffers_done: cute.Tensor,  # int32 counter (minibatches,): ring slot g's routed readers
        wgrad_segment_done: cute.Tensor,  # int32 counter (3 x E x routed weight tiles,): the per-tile Wgrad order
        wgrad_read_consumed: cute.Tensor,  # int32 counter (2 x minibatches,): slot g's Wgrad readers, SwiGLU words
        reverse_dispatch_done: cute.Tensor,  # int32 counter (minibatches,): ring slot g's dX rows pushed
        # The decoder metadata (the BF16 backward's builder, launched before the mega): per minibatch the experts
        # its rows overlap and the expert x macrobatch segments completed in it (prefixes), the segments' experts;
        # the builder's task owner buckets (BF16 task counts) are not read.
        minibatch_expert_offsets: cute.Tensor,
        completed_segment_offsets: cute.Tensor,
        completed_segment_experts: cute.Tensor,
        task_owner_buckets: cute.Tensor,
        tensormaps: cute.Tensor,  # uint8 (ROUTED_TENSORMAPS x 128,): the routed TMA descriptors (_write_tensormaps)
        schedule_capacity: Int32,
        num_local_tokens: Int32,  # T
        intermediate_size: Int32,  # I
        num_local_experts: Int32,  # E
        topk: Int32,
        macrobatch_size: Int32,  # M
        minibatch_size: Int32,
        num_comm_sms: Int32,
        swiglu_limit: Float32,  # clamp limit, 0 when unclamped
        situ_beta1: Float32,  # SiTU-GLU's betas, as in the base kernel
        situ_beta2: Float32,
        up_row_offset: Int32,  # a combined FC1's Up row offset, as in the base kernel
        routed_storage_tables: cute.Tensor,  # split weights' address tables and descriptor bytes, as in the base
        routed_descriptors: cute.Tensor,
        build_descriptors: Int32,  # 1: this launch builds the split descriptors, as in the base kernel
        main_grad_up_row_offset: Int32,
        max_clusters: Int32,  # resident clusters, as in the base kernel
        stream: cuda.CUstream,
    ) -> None:
        """The base kernel's launches and argument groups (``_PersistentMxfp8BwdMega.__call__``), with
        the e4m3 Gate / Up context: ``gate_routed`` / ``up_routed`` are the BF16 replay ring, and the
        context's e4m3 tiles and scales (``gate_fp8_routed`` ... ``up_sc_routed``) follow them."""
        self._launch(
            x_peer_table,
            d_y_peer_table,
            d_x_peer_table,
            router_peer_table,
            d_router_peer_table,
            schedule_peer_rank,
            schedule_peer_token_idx,
            num_tokens,
            tokens_per_expert,
            valid_tokens_per_expert,
            x_shared,
            x_shared_ht,
            d_y_shared,
            d_y_shared_ht,
            gate_shared,
            up_shared,
            hidden_shared_it,
            w_shared_gate_hi,
            w_shared_up_hi,
            w_shared_down_ih,
            d_hidden_shared,
            d_gate_shared,
            d_up_shared,
            d_gate_shared_it,
            d_up_shared_it,
            d_x_shared,
            d_w_shared_gate,
            d_w_shared_up,
            d_w_shared_down,
            w_routed_gate,
            w_routed_gate_sc,
            w_routed_up,
            w_routed_up_sc,
            w_routed_gate_t,
            w_routed_gate_t_sc,
            w_routed_up_t,
            w_routed_up_t_sc,
            w_routed_down_t,
            w_routed_down_t_sc,
            x_fp8_routed,
            x_sc_routed,
            x_fp8_t_routed,
            x_sc_t_routed,
            gate_routed,
            up_routed,
            hidden_fp8_routed,
            hidden_sc_routed,
            hidden_fp8_t_routed,
            hidden_sc_t_routed,
            d_y_fp8_routed,
            d_y_sc_routed,
            d_y_fp8_t_routed,
            d_y_sc_t_routed,
            d_hidden_routed,
            d_x_routed,
            d_gate_fp8_routed,
            d_gate_sc_routed,
            d_gate_fp8_t_routed,
            d_gate_sc_t_routed,
            d_up_fp8_routed,
            d_up_sc_routed,
            d_up_fp8_t_routed,
            d_up_sc_t_routed,
            d_w_routed_gate,
            d_w_routed_up,
            d_w_routed_down,
            router_weights,
            d_router_weight_partials,
            router_weights_ready,
            d_y_routed_ready,
            d_hidden_ready,
            d_gate_up_ready,
            d_x_routed_ready,
            replayed_x_routed_ready,
            replayed_gate_up_ready,
            replayed_hidden_ready,
            routed_buffers_done,
            wgrad_segment_done,
            wgrad_read_consumed,
            reverse_dispatch_done,
            minibatch_expert_offsets,
            completed_segment_offsets,
            completed_segment_experts,
            task_owner_buckets,
            tensormaps,
            schedule_capacity,
            num_local_tokens,
            intermediate_size,
            num_local_experts,
            topk,
            macrobatch_size,
            minibatch_size,
            num_comm_sms,
            swiglu_limit,
            situ_beta1,
            situ_beta2,
            up_row_offset,
            routed_storage_tables,
            routed_descriptors,
            build_descriptors,
            main_grad_up_row_offset,
            max_clusters,
            stream,
            e4m3_context=(gate_fp8_routed, gate_sc_routed, up_fp8_routed, up_sc_routed),
        )


class _PersistentMxfp8BwdMegaSharedMxfp8(_PersistentMxfp8BwdMega):
    """Full MXFP8 backward (BF16 Gate / Up context): shared and routed experts both run block-scaled MXFP8
    with fused SwiGLU backward in the Down dgrad epilogue and BF16 ``d_x_shared``."""

    SHARED_MXFP8 = True

    @cute.jit
    def __call__(
        self,
        x_peer_table: cute.Tensor,
        d_y_peer_table: cute.Tensor,
        d_x_peer_table: cute.Tensor,
        router_peer_table: cute.Tensor,
        d_router_peer_table: cute.Tensor,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        num_tokens: cute.Tensor,
        tokens_per_expert: cute.Tensor,
        valid_tokens_per_expert: cute.Tensor,
        x_shared: cute.Tensor,
        x_shared_ht: cute.Tensor,
        d_y_shared: cute.Tensor,
        d_y_shared_ht: cute.Tensor,
        gate_shared: cute.Tensor,
        up_shared: cute.Tensor,
        hidden_shared_it: cute.Tensor,
        w_shared_gate_hi: cute.Tensor,
        w_shared_up_hi: cute.Tensor,
        w_shared_down_ih: cute.Tensor,
        d_hidden_shared: cute.Tensor,
        d_gate_shared: cute.Tensor,
        d_up_shared: cute.Tensor,
        d_gate_shared_it: cute.Tensor,
        d_up_shared_it: cute.Tensor,
        d_x_shared: cute.Tensor,
        d_w_shared_gate: cute.Tensor,
        d_w_shared_up: cute.Tensor,
        d_w_shared_down: cute.Tensor,
        w_routed_gate: cute.Tensor,
        w_routed_gate_sc: cute.Tensor,
        w_routed_up: cute.Tensor,
        w_routed_up_sc: cute.Tensor,
        w_routed_gate_t: cute.Tensor,
        w_routed_gate_t_sc: cute.Tensor,
        w_routed_up_t: cute.Tensor,
        w_routed_up_t_sc: cute.Tensor,
        w_routed_down_t: cute.Tensor,
        w_routed_down_t_sc: cute.Tensor,
        x_fp8_routed: cute.Tensor,
        x_sc_routed: cute.Tensor,
        x_fp8_t_routed: cute.Tensor,
        x_sc_t_routed: cute.Tensor,
        gate_routed: cute.Tensor,
        up_routed: cute.Tensor,
        hidden_fp8_routed: cute.Tensor,
        hidden_sc_routed: cute.Tensor,
        hidden_fp8_t_routed: cute.Tensor,
        hidden_sc_t_routed: cute.Tensor,
        d_y_fp8_routed: cute.Tensor,
        d_y_sc_routed: cute.Tensor,
        d_y_fp8_t_routed: cute.Tensor,
        d_y_sc_t_routed: cute.Tensor,
        d_hidden_routed: cute.Tensor,
        d_x_routed: cute.Tensor,
        d_gate_fp8_routed: cute.Tensor,
        d_gate_sc_routed: cute.Tensor,
        d_gate_fp8_t_routed: cute.Tensor,
        d_gate_sc_t_routed: cute.Tensor,
        d_up_fp8_routed: cute.Tensor,
        d_up_sc_routed: cute.Tensor,
        d_up_fp8_t_routed: cute.Tensor,
        d_up_sc_t_routed: cute.Tensor,
        d_w_routed_gate: cute.Tensor,
        d_w_routed_up: cute.Tensor,
        d_w_routed_down: cute.Tensor,
        router_weights: cute.Tensor,
        d_router_weight_partials: cute.Tensor,
        d_y_sc_shared: cute.Tensor,
        d_y_sc_t_shared: cute.Tensor,
        x_sc_t_shared: cute.Tensor,
        hidden_sc_t_shared: cute.Tensor,
        w_shared_down_t_sc: cute.Tensor,
        w_shared_gate_t_sc: cute.Tensor,
        w_shared_up_t_sc: cute.Tensor,
        d_gate_sc_shared: cute.Tensor,
        d_gate_sc_t_shared: cute.Tensor,
        d_up_sc_shared: cute.Tensor,
        d_up_sc_t_shared: cute.Tensor,
        router_weights_ready: cute.Tensor,
        d_y_routed_ready: cute.Tensor,
        d_hidden_ready: cute.Tensor,
        d_gate_up_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        replayed_gate_up_ready: cute.Tensor,
        replayed_hidden_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        wgrad_segment_done: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        reverse_dispatch_done: cute.Tensor,
        minibatch_expert_offsets: cute.Tensor,
        completed_segment_offsets: cute.Tensor,
        completed_segment_experts: cute.Tensor,
        task_owner_buckets: cute.Tensor,
        tensormaps: cute.Tensor,
        schedule_capacity: Int32,
        num_local_tokens: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        topk: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        num_comm_sms: Int32,
        swiglu_limit: Float32,
        situ_beta1: Float32,
        situ_beta2: Float32,
        up_row_offset: Int32,
        routed_storage_tables: cute.Tensor,
        routed_descriptors: cute.Tensor,
        build_descriptors: Int32,
        main_grad_up_row_offset: Int32,
        max_clusters: Int32,  # resident clusters, as in the base
        stream: cuda.CUstream,
    ) -> None:
        self._launch(
            x_peer_table,
            d_y_peer_table,
            d_x_peer_table,
            router_peer_table,
            d_router_peer_table,
            schedule_peer_rank,
            schedule_peer_token_idx,
            num_tokens,
            tokens_per_expert,
            valid_tokens_per_expert,
            x_shared,
            x_shared_ht,
            d_y_shared,
            d_y_shared_ht,
            gate_shared,
            up_shared,
            hidden_shared_it,
            w_shared_gate_hi,
            w_shared_up_hi,
            w_shared_down_ih,
            d_hidden_shared,
            d_gate_shared,
            d_up_shared,
            d_gate_shared_it,
            d_up_shared_it,
            d_x_shared,
            d_w_shared_gate,
            d_w_shared_up,
            d_w_shared_down,
            w_routed_gate,
            w_routed_gate_sc,
            w_routed_up,
            w_routed_up_sc,
            w_routed_gate_t,
            w_routed_gate_t_sc,
            w_routed_up_t,
            w_routed_up_t_sc,
            w_routed_down_t,
            w_routed_down_t_sc,
            x_fp8_routed,
            x_sc_routed,
            x_fp8_t_routed,
            x_sc_t_routed,
            gate_routed,
            up_routed,
            hidden_fp8_routed,
            hidden_sc_routed,
            hidden_fp8_t_routed,
            hidden_sc_t_routed,
            d_y_fp8_routed,
            d_y_sc_routed,
            d_y_fp8_t_routed,
            d_y_sc_t_routed,
            d_hidden_routed,
            d_x_routed,
            d_gate_fp8_routed,
            d_gate_sc_routed,
            d_gate_fp8_t_routed,
            d_gate_sc_t_routed,
            d_up_fp8_routed,
            d_up_sc_routed,
            d_up_fp8_t_routed,
            d_up_sc_t_routed,
            d_w_routed_gate,
            d_w_routed_up,
            d_w_routed_down,
            router_weights,
            d_router_weight_partials,
            router_weights_ready,
            d_y_routed_ready,
            d_hidden_ready,
            d_gate_up_ready,
            d_x_routed_ready,
            replayed_x_routed_ready,
            replayed_gate_up_ready,
            replayed_hidden_ready,
            routed_buffers_done,
            wgrad_segment_done,
            wgrad_read_consumed,
            reverse_dispatch_done,
            minibatch_expert_offsets,
            completed_segment_offsets,
            completed_segment_experts,
            task_owner_buckets,
            tensormaps,
            schedule_capacity,
            num_local_tokens,
            intermediate_size,
            num_local_experts,
            topk,
            macrobatch_size,
            minibatch_size,
            num_comm_sms,
            swiglu_limit,
            situ_beta1,
            situ_beta2,
            up_row_offset,
            routed_storage_tables,
            routed_descriptors,
            build_descriptors,
            main_grad_up_row_offset,
            max_clusters,
            stream,
            shared_mxfp8_extras=(
                d_y_sc_shared,
                d_y_sc_t_shared,
                x_sc_t_shared,
                hidden_sc_t_shared,
                w_shared_down_t_sc,
                w_shared_gate_t_sc,
                w_shared_up_t_sc,
                d_gate_sc_shared,
                d_gate_sc_t_shared,
                d_up_sc_shared,
                d_up_sc_t_shared,
            ),
        )


class _PersistentMxfp8BwdMegaE4m3ContextSharedMxfp8(_PersistentMxfp8BwdMegaE4m3Context):
    """Full MXFP8 backward (e4m3 Gate / Up context): shared and routed experts both run block-scaled MXFP8."""

    SHARED_MXFP8 = True

    @cute.jit
    def __call__(
        self,
        x_peer_table: cute.Tensor,
        d_y_peer_table: cute.Tensor,
        d_x_peer_table: cute.Tensor,
        router_peer_table: cute.Tensor,
        d_router_peer_table: cute.Tensor,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        num_tokens: cute.Tensor,
        tokens_per_expert: cute.Tensor,
        valid_tokens_per_expert: cute.Tensor,
        x_shared: cute.Tensor,
        x_shared_ht: cute.Tensor,
        d_y_shared: cute.Tensor,
        d_y_shared_ht: cute.Tensor,
        gate_shared: cute.Tensor,
        up_shared: cute.Tensor,
        hidden_shared_it: cute.Tensor,
        w_shared_gate_hi: cute.Tensor,
        w_shared_up_hi: cute.Tensor,
        w_shared_down_ih: cute.Tensor,
        d_hidden_shared: cute.Tensor,
        d_gate_shared: cute.Tensor,
        d_up_shared: cute.Tensor,
        d_gate_shared_it: cute.Tensor,
        d_up_shared_it: cute.Tensor,
        d_x_shared: cute.Tensor,
        d_w_shared_gate: cute.Tensor,
        d_w_shared_up: cute.Tensor,
        d_w_shared_down: cute.Tensor,
        w_routed_gate: cute.Tensor,
        w_routed_gate_sc: cute.Tensor,
        w_routed_up: cute.Tensor,
        w_routed_up_sc: cute.Tensor,
        w_routed_gate_t: cute.Tensor,
        w_routed_gate_t_sc: cute.Tensor,
        w_routed_up_t: cute.Tensor,
        w_routed_up_t_sc: cute.Tensor,
        w_routed_down_t: cute.Tensor,
        w_routed_down_t_sc: cute.Tensor,
        x_fp8_routed: cute.Tensor,
        x_sc_routed: cute.Tensor,
        x_fp8_t_routed: cute.Tensor,
        x_sc_t_routed: cute.Tensor,
        gate_routed: cute.Tensor,
        up_routed: cute.Tensor,
        gate_fp8_routed: cute.Tensor,
        gate_sc_routed: cute.Tensor,
        up_fp8_routed: cute.Tensor,
        up_sc_routed: cute.Tensor,
        hidden_fp8_routed: cute.Tensor,
        hidden_sc_routed: cute.Tensor,
        hidden_fp8_t_routed: cute.Tensor,
        hidden_sc_t_routed: cute.Tensor,
        d_y_fp8_routed: cute.Tensor,
        d_y_sc_routed: cute.Tensor,
        d_y_fp8_t_routed: cute.Tensor,
        d_y_sc_t_routed: cute.Tensor,
        d_hidden_routed: cute.Tensor,
        d_x_routed: cute.Tensor,
        d_gate_fp8_routed: cute.Tensor,
        d_gate_sc_routed: cute.Tensor,
        d_gate_fp8_t_routed: cute.Tensor,
        d_gate_sc_t_routed: cute.Tensor,
        d_up_fp8_routed: cute.Tensor,
        d_up_sc_routed: cute.Tensor,
        d_up_fp8_t_routed: cute.Tensor,
        d_up_sc_t_routed: cute.Tensor,
        d_w_routed_gate: cute.Tensor,
        d_w_routed_up: cute.Tensor,
        d_w_routed_down: cute.Tensor,
        router_weights: cute.Tensor,
        d_router_weight_partials: cute.Tensor,
        d_y_sc_shared: cute.Tensor,
        d_y_sc_t_shared: cute.Tensor,
        x_sc_t_shared: cute.Tensor,
        hidden_sc_t_shared: cute.Tensor,
        w_shared_down_t_sc: cute.Tensor,
        w_shared_gate_t_sc: cute.Tensor,
        w_shared_up_t_sc: cute.Tensor,
        d_gate_sc_shared: cute.Tensor,
        d_gate_sc_t_shared: cute.Tensor,
        d_up_sc_shared: cute.Tensor,
        d_up_sc_t_shared: cute.Tensor,
        gate_sc_shared: cute.Tensor,
        up_sc_shared: cute.Tensor,
        router_weights_ready: cute.Tensor,
        d_y_routed_ready: cute.Tensor,
        d_hidden_ready: cute.Tensor,
        d_gate_up_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        replayed_gate_up_ready: cute.Tensor,
        replayed_hidden_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        wgrad_segment_done: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        reverse_dispatch_done: cute.Tensor,
        minibatch_expert_offsets: cute.Tensor,
        completed_segment_offsets: cute.Tensor,
        completed_segment_experts: cute.Tensor,
        task_owner_buckets: cute.Tensor,
        tensormaps: cute.Tensor,
        schedule_capacity: Int32,
        num_local_tokens: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        topk: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        num_comm_sms: Int32,
        swiglu_limit: Float32,
        situ_beta1: Float32,
        situ_beta2: Float32,
        up_row_offset: Int32,
        routed_storage_tables: cute.Tensor,
        routed_descriptors: cute.Tensor,
        build_descriptors: Int32,
        main_grad_up_row_offset: Int32,
        max_clusters: Int32,  # resident clusters, as in the base
        stream: cuda.CUstream,
    ) -> None:
        self._launch(
            x_peer_table,
            d_y_peer_table,
            d_x_peer_table,
            router_peer_table,
            d_router_peer_table,
            schedule_peer_rank,
            schedule_peer_token_idx,
            num_tokens,
            tokens_per_expert,
            valid_tokens_per_expert,
            x_shared,
            x_shared_ht,
            d_y_shared,
            d_y_shared_ht,
            gate_shared,
            up_shared,
            hidden_shared_it,
            w_shared_gate_hi,
            w_shared_up_hi,
            w_shared_down_ih,
            d_hidden_shared,
            d_gate_shared,
            d_up_shared,
            d_gate_shared_it,
            d_up_shared_it,
            d_x_shared,
            d_w_shared_gate,
            d_w_shared_up,
            d_w_shared_down,
            w_routed_gate,
            w_routed_gate_sc,
            w_routed_up,
            w_routed_up_sc,
            w_routed_gate_t,
            w_routed_gate_t_sc,
            w_routed_up_t,
            w_routed_up_t_sc,
            w_routed_down_t,
            w_routed_down_t_sc,
            x_fp8_routed,
            x_sc_routed,
            x_fp8_t_routed,
            x_sc_t_routed,
            gate_routed,
            up_routed,
            hidden_fp8_routed,
            hidden_sc_routed,
            hidden_fp8_t_routed,
            hidden_sc_t_routed,
            d_y_fp8_routed,
            d_y_sc_routed,
            d_y_fp8_t_routed,
            d_y_sc_t_routed,
            d_hidden_routed,
            d_x_routed,
            d_gate_fp8_routed,
            d_gate_sc_routed,
            d_gate_fp8_t_routed,
            d_gate_sc_t_routed,
            d_up_fp8_routed,
            d_up_sc_routed,
            d_up_fp8_t_routed,
            d_up_sc_t_routed,
            d_w_routed_gate,
            d_w_routed_up,
            d_w_routed_down,
            router_weights,
            d_router_weight_partials,
            router_weights_ready,
            d_y_routed_ready,
            d_hidden_ready,
            d_gate_up_ready,
            d_x_routed_ready,
            replayed_x_routed_ready,
            replayed_gate_up_ready,
            replayed_hidden_ready,
            routed_buffers_done,
            wgrad_segment_done,
            wgrad_read_consumed,
            reverse_dispatch_done,
            minibatch_expert_offsets,
            completed_segment_offsets,
            completed_segment_experts,
            task_owner_buckets,
            tensormaps,
            schedule_capacity,
            num_local_tokens,
            intermediate_size,
            num_local_experts,
            topk,
            macrobatch_size,
            minibatch_size,
            num_comm_sms,
            swiglu_limit,
            situ_beta1,
            situ_beta2,
            up_row_offset,
            routed_storage_tables,
            routed_descriptors,
            build_descriptors,
            main_grad_up_row_offset,
            max_clusters,
            stream,
            e4m3_context=(gate_fp8_routed, gate_sc_routed, up_fp8_routed, up_sc_routed),
            shared_mxfp8_extras=(
                d_y_sc_shared,
                d_y_sc_t_shared,
                x_sc_t_shared,
                hidden_sc_t_shared,
                w_shared_down_t_sc,
                w_shared_gate_t_sc,
                w_shared_up_t_sc,
                d_gate_sc_shared,
                d_gate_sc_t_shared,
                d_up_sc_shared,
                d_up_sc_t_shared,
                gate_sc_shared,
                up_sc_shared,
            ),
        )


class _PersistentMxfp8BwdMegaSharedMxfp8Recompute(_PersistentMxfp8BwdMegaSharedMxfp8):
    """Full MXFP8 backward (BF16 Gate / Up context) with fused shared FC1 recompute."""

    @cute.jit
    def __call__(
        self,
        x_peer_table: cute.Tensor,
        d_y_peer_table: cute.Tensor,
        d_x_peer_table: cute.Tensor,
        router_peer_table: cute.Tensor,
        d_router_peer_table: cute.Tensor,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        num_tokens: cute.Tensor,
        tokens_per_expert: cute.Tensor,
        valid_tokens_per_expert: cute.Tensor,
        x_shared: cute.Tensor,
        x_shared_ht: cute.Tensor,
        d_y_shared: cute.Tensor,
        d_y_shared_ht: cute.Tensor,
        gate_shared: cute.Tensor,
        up_shared: cute.Tensor,
        hidden_shared_it: cute.Tensor,
        w_shared_gate_hi: cute.Tensor,
        w_shared_up_hi: cute.Tensor,
        w_shared_down_ih: cute.Tensor,
        d_hidden_shared: cute.Tensor,
        d_gate_shared: cute.Tensor,
        d_up_shared: cute.Tensor,
        d_gate_shared_it: cute.Tensor,
        d_up_shared_it: cute.Tensor,
        d_x_shared: cute.Tensor,
        d_w_shared_gate: cute.Tensor,
        d_w_shared_up: cute.Tensor,
        d_w_shared_down: cute.Tensor,
        w_routed_gate: cute.Tensor,
        w_routed_gate_sc: cute.Tensor,
        w_routed_up: cute.Tensor,
        w_routed_up_sc: cute.Tensor,
        w_routed_gate_t: cute.Tensor,
        w_routed_gate_t_sc: cute.Tensor,
        w_routed_up_t: cute.Tensor,
        w_routed_up_t_sc: cute.Tensor,
        w_routed_down_t: cute.Tensor,
        w_routed_down_t_sc: cute.Tensor,
        x_fp8_routed: cute.Tensor,
        x_sc_routed: cute.Tensor,
        x_fp8_t_routed: cute.Tensor,
        x_sc_t_routed: cute.Tensor,
        gate_routed: cute.Tensor,
        up_routed: cute.Tensor,
        hidden_fp8_routed: cute.Tensor,
        hidden_sc_routed: cute.Tensor,
        hidden_fp8_t_routed: cute.Tensor,
        hidden_sc_t_routed: cute.Tensor,
        d_y_fp8_routed: cute.Tensor,
        d_y_sc_routed: cute.Tensor,
        d_y_fp8_t_routed: cute.Tensor,
        d_y_sc_t_routed: cute.Tensor,
        d_hidden_routed: cute.Tensor,
        d_x_routed: cute.Tensor,
        d_gate_fp8_routed: cute.Tensor,
        d_gate_sc_routed: cute.Tensor,
        d_gate_fp8_t_routed: cute.Tensor,
        d_gate_sc_t_routed: cute.Tensor,
        d_up_fp8_routed: cute.Tensor,
        d_up_sc_routed: cute.Tensor,
        d_up_fp8_t_routed: cute.Tensor,
        d_up_sc_t_routed: cute.Tensor,
        d_w_routed_gate: cute.Tensor,
        d_w_routed_up: cute.Tensor,
        d_w_routed_down: cute.Tensor,
        router_weights: cute.Tensor,
        d_router_weight_partials: cute.Tensor,
        d_y_sc_shared: cute.Tensor,
        d_y_sc_t_shared: cute.Tensor,
        x_sc_t_shared: cute.Tensor,
        hidden_sc_t_shared: cute.Tensor,
        w_shared_down_t_sc: cute.Tensor,
        w_shared_gate_t_sc: cute.Tensor,
        w_shared_up_t_sc: cute.Tensor,
        d_gate_sc_shared: cute.Tensor,
        d_gate_sc_t_shared: cute.Tensor,
        d_up_sc_shared: cute.Tensor,
        d_up_sc_t_shared: cute.Tensor,
        x_fp8_shared: cute.Tensor,
        x_sc_shared: cute.Tensor,
        w_shared_gate: cute.Tensor,
        w_shared_gate_sc: cute.Tensor,
        w_shared_up: cute.Tensor,
        w_shared_up_sc: cute.Tensor,
        router_weights_ready: cute.Tensor,
        d_y_routed_ready: cute.Tensor,
        d_hidden_ready: cute.Tensor,
        d_gate_up_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        replayed_gate_up_ready: cute.Tensor,
        replayed_hidden_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        wgrad_segment_done: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        reverse_dispatch_done: cute.Tensor,
        minibatch_expert_offsets: cute.Tensor,
        completed_segment_offsets: cute.Tensor,
        completed_segment_experts: cute.Tensor,
        task_owner_buckets: cute.Tensor,
        tensormaps: cute.Tensor,
        schedule_capacity: Int32,
        num_local_tokens: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        topk: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        num_comm_sms: Int32,
        swiglu_limit: Float32,
        situ_beta1: Float32,
        situ_beta2: Float32,
        up_row_offset: Int32,
        routed_storage_tables: cute.Tensor,
        routed_descriptors: cute.Tensor,
        build_descriptors: Int32,
        main_grad_up_row_offset: Int32,
        max_clusters: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(
            x_peer_table,
            d_y_peer_table,
            d_x_peer_table,
            router_peer_table,
            d_router_peer_table,
            schedule_peer_rank,
            schedule_peer_token_idx,
            num_tokens,
            tokens_per_expert,
            valid_tokens_per_expert,
            x_shared,
            x_shared_ht,
            d_y_shared,
            d_y_shared_ht,
            gate_shared,
            up_shared,
            hidden_shared_it,
            w_shared_gate_hi,
            w_shared_up_hi,
            w_shared_down_ih,
            d_hidden_shared,
            d_gate_shared,
            d_up_shared,
            d_gate_shared_it,
            d_up_shared_it,
            d_x_shared,
            d_w_shared_gate,
            d_w_shared_up,
            d_w_shared_down,
            w_routed_gate,
            w_routed_gate_sc,
            w_routed_up,
            w_routed_up_sc,
            w_routed_gate_t,
            w_routed_gate_t_sc,
            w_routed_up_t,
            w_routed_up_t_sc,
            w_routed_down_t,
            w_routed_down_t_sc,
            x_fp8_routed,
            x_sc_routed,
            x_fp8_t_routed,
            x_sc_t_routed,
            gate_routed,
            up_routed,
            hidden_fp8_routed,
            hidden_sc_routed,
            hidden_fp8_t_routed,
            hidden_sc_t_routed,
            d_y_fp8_routed,
            d_y_sc_routed,
            d_y_fp8_t_routed,
            d_y_sc_t_routed,
            d_hidden_routed,
            d_x_routed,
            d_gate_fp8_routed,
            d_gate_sc_routed,
            d_gate_fp8_t_routed,
            d_gate_sc_t_routed,
            d_up_fp8_routed,
            d_up_sc_routed,
            d_up_fp8_t_routed,
            d_up_sc_t_routed,
            d_w_routed_gate,
            d_w_routed_up,
            d_w_routed_down,
            router_weights,
            d_router_weight_partials,
            router_weights_ready,
            d_y_routed_ready,
            d_hidden_ready,
            d_gate_up_ready,
            d_x_routed_ready,
            replayed_x_routed_ready,
            replayed_gate_up_ready,
            replayed_hidden_ready,
            routed_buffers_done,
            wgrad_segment_done,
            wgrad_read_consumed,
            reverse_dispatch_done,
            minibatch_expert_offsets,
            completed_segment_offsets,
            completed_segment_experts,
            task_owner_buckets,
            tensormaps,
            schedule_capacity,
            num_local_tokens,
            intermediate_size,
            num_local_experts,
            topk,
            macrobatch_size,
            minibatch_size,
            num_comm_sms,
            swiglu_limit,
            situ_beta1,
            situ_beta2,
            up_row_offset,
            routed_storage_tables,
            routed_descriptors,
            build_descriptors,
            main_grad_up_row_offset,
            max_clusters,
            stream,
            shared_mxfp8_extras=(
                d_y_sc_shared,
                d_y_sc_t_shared,
                x_sc_t_shared,
                hidden_sc_t_shared,
                w_shared_down_t_sc,
                w_shared_gate_t_sc,
                w_shared_up_t_sc,
                d_gate_sc_shared,
                d_gate_sc_t_shared,
                d_up_sc_shared,
                d_up_sc_t_shared,
                x_fp8_shared,
                x_sc_shared,
                w_shared_gate,
                w_shared_gate_sc,
                w_shared_up,
                w_shared_up_sc,
            ),
        )


class _PersistentMxfp8BwdMegaE4m3ContextSharedMxfp8Recompute(_PersistentMxfp8BwdMegaE4m3ContextSharedMxfp8):
    """Full MXFP8 backward (e4m3 Gate / Up context) with fused shared FC1 recompute."""

    @cute.jit
    def __call__(
        self,
        x_peer_table: cute.Tensor,
        d_y_peer_table: cute.Tensor,
        d_x_peer_table: cute.Tensor,
        router_peer_table: cute.Tensor,
        d_router_peer_table: cute.Tensor,
        schedule_peer_rank: cute.Tensor,
        schedule_peer_token_idx: cute.Tensor,
        num_tokens: cute.Tensor,
        tokens_per_expert: cute.Tensor,
        valid_tokens_per_expert: cute.Tensor,
        x_shared: cute.Tensor,
        x_shared_ht: cute.Tensor,
        d_y_shared: cute.Tensor,
        d_y_shared_ht: cute.Tensor,
        gate_shared: cute.Tensor,
        up_shared: cute.Tensor,
        hidden_shared_it: cute.Tensor,
        w_shared_gate_hi: cute.Tensor,
        w_shared_up_hi: cute.Tensor,
        w_shared_down_ih: cute.Tensor,
        d_hidden_shared: cute.Tensor,
        d_gate_shared: cute.Tensor,
        d_up_shared: cute.Tensor,
        d_gate_shared_it: cute.Tensor,
        d_up_shared_it: cute.Tensor,
        d_x_shared: cute.Tensor,
        d_w_shared_gate: cute.Tensor,
        d_w_shared_up: cute.Tensor,
        d_w_shared_down: cute.Tensor,
        w_routed_gate: cute.Tensor,
        w_routed_gate_sc: cute.Tensor,
        w_routed_up: cute.Tensor,
        w_routed_up_sc: cute.Tensor,
        w_routed_gate_t: cute.Tensor,
        w_routed_gate_t_sc: cute.Tensor,
        w_routed_up_t: cute.Tensor,
        w_routed_up_t_sc: cute.Tensor,
        w_routed_down_t: cute.Tensor,
        w_routed_down_t_sc: cute.Tensor,
        x_fp8_routed: cute.Tensor,
        x_sc_routed: cute.Tensor,
        x_fp8_t_routed: cute.Tensor,
        x_sc_t_routed: cute.Tensor,
        gate_routed: cute.Tensor,
        up_routed: cute.Tensor,
        gate_fp8_routed: cute.Tensor,
        gate_sc_routed: cute.Tensor,
        up_fp8_routed: cute.Tensor,
        up_sc_routed: cute.Tensor,
        hidden_fp8_routed: cute.Tensor,
        hidden_sc_routed: cute.Tensor,
        hidden_fp8_t_routed: cute.Tensor,
        hidden_sc_t_routed: cute.Tensor,
        d_y_fp8_routed: cute.Tensor,
        d_y_sc_routed: cute.Tensor,
        d_y_fp8_t_routed: cute.Tensor,
        d_y_sc_t_routed: cute.Tensor,
        d_hidden_routed: cute.Tensor,
        d_x_routed: cute.Tensor,
        d_gate_fp8_routed: cute.Tensor,
        d_gate_sc_routed: cute.Tensor,
        d_gate_fp8_t_routed: cute.Tensor,
        d_gate_sc_t_routed: cute.Tensor,
        d_up_fp8_routed: cute.Tensor,
        d_up_sc_routed: cute.Tensor,
        d_up_fp8_t_routed: cute.Tensor,
        d_up_sc_t_routed: cute.Tensor,
        d_w_routed_gate: cute.Tensor,
        d_w_routed_up: cute.Tensor,
        d_w_routed_down: cute.Tensor,
        router_weights: cute.Tensor,
        d_router_weight_partials: cute.Tensor,
        d_y_sc_shared: cute.Tensor,
        d_y_sc_t_shared: cute.Tensor,
        x_sc_t_shared: cute.Tensor,
        hidden_sc_t_shared: cute.Tensor,
        w_shared_down_t_sc: cute.Tensor,
        w_shared_gate_t_sc: cute.Tensor,
        w_shared_up_t_sc: cute.Tensor,
        d_gate_sc_shared: cute.Tensor,
        d_gate_sc_t_shared: cute.Tensor,
        d_up_sc_shared: cute.Tensor,
        d_up_sc_t_shared: cute.Tensor,
        gate_sc_shared: cute.Tensor,
        up_sc_shared: cute.Tensor,
        x_fp8_shared: cute.Tensor,
        x_sc_shared: cute.Tensor,
        w_shared_gate: cute.Tensor,
        w_shared_gate_sc: cute.Tensor,
        w_shared_up: cute.Tensor,
        w_shared_up_sc: cute.Tensor,
        replay_gate_shared: cute.Tensor,
        replay_up_shared: cute.Tensor,
        router_weights_ready: cute.Tensor,
        d_y_routed_ready: cute.Tensor,
        d_hidden_ready: cute.Tensor,
        d_gate_up_ready: cute.Tensor,
        d_x_routed_ready: cute.Tensor,
        replayed_x_routed_ready: cute.Tensor,
        replayed_gate_up_ready: cute.Tensor,
        replayed_hidden_ready: cute.Tensor,
        routed_buffers_done: cute.Tensor,
        wgrad_segment_done: cute.Tensor,
        wgrad_read_consumed: cute.Tensor,
        reverse_dispatch_done: cute.Tensor,
        minibatch_expert_offsets: cute.Tensor,
        completed_segment_offsets: cute.Tensor,
        completed_segment_experts: cute.Tensor,
        task_owner_buckets: cute.Tensor,
        tensormaps: cute.Tensor,
        schedule_capacity: Int32,
        num_local_tokens: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        topk: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
        num_comm_sms: Int32,
        swiglu_limit: Float32,
        situ_beta1: Float32,
        situ_beta2: Float32,
        up_row_offset: Int32,
        routed_storage_tables: cute.Tensor,
        routed_descriptors: cute.Tensor,
        build_descriptors: Int32,
        main_grad_up_row_offset: Int32,
        max_clusters: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self._launch(
            x_peer_table,
            d_y_peer_table,
            d_x_peer_table,
            router_peer_table,
            d_router_peer_table,
            schedule_peer_rank,
            schedule_peer_token_idx,
            num_tokens,
            tokens_per_expert,
            valid_tokens_per_expert,
            x_shared,
            x_shared_ht,
            d_y_shared,
            d_y_shared_ht,
            gate_shared,
            up_shared,
            hidden_shared_it,
            w_shared_gate_hi,
            w_shared_up_hi,
            w_shared_down_ih,
            d_hidden_shared,
            d_gate_shared,
            d_up_shared,
            d_gate_shared_it,
            d_up_shared_it,
            d_x_shared,
            d_w_shared_gate,
            d_w_shared_up,
            d_w_shared_down,
            w_routed_gate,
            w_routed_gate_sc,
            w_routed_up,
            w_routed_up_sc,
            w_routed_gate_t,
            w_routed_gate_t_sc,
            w_routed_up_t,
            w_routed_up_t_sc,
            w_routed_down_t,
            w_routed_down_t_sc,
            x_fp8_routed,
            x_sc_routed,
            x_fp8_t_routed,
            x_sc_t_routed,
            gate_routed,
            up_routed,
            hidden_fp8_routed,
            hidden_sc_routed,
            hidden_fp8_t_routed,
            hidden_sc_t_routed,
            d_y_fp8_routed,
            d_y_sc_routed,
            d_y_fp8_t_routed,
            d_y_sc_t_routed,
            d_hidden_routed,
            d_x_routed,
            d_gate_fp8_routed,
            d_gate_sc_routed,
            d_gate_fp8_t_routed,
            d_gate_sc_t_routed,
            d_up_fp8_routed,
            d_up_sc_routed,
            d_up_fp8_t_routed,
            d_up_sc_t_routed,
            d_w_routed_gate,
            d_w_routed_up,
            d_w_routed_down,
            router_weights,
            d_router_weight_partials,
            router_weights_ready,
            d_y_routed_ready,
            d_hidden_ready,
            d_gate_up_ready,
            d_x_routed_ready,
            replayed_x_routed_ready,
            replayed_gate_up_ready,
            replayed_hidden_ready,
            routed_buffers_done,
            wgrad_segment_done,
            wgrad_read_consumed,
            reverse_dispatch_done,
            minibatch_expert_offsets,
            completed_segment_offsets,
            completed_segment_experts,
            task_owner_buckets,
            tensormaps,
            schedule_capacity,
            num_local_tokens,
            intermediate_size,
            num_local_experts,
            topk,
            macrobatch_size,
            minibatch_size,
            num_comm_sms,
            swiglu_limit,
            situ_beta1,
            situ_beta2,
            up_row_offset,
            routed_storage_tables,
            routed_descriptors,
            build_descriptors,
            main_grad_up_row_offset,
            max_clusters,
            stream,
            e4m3_context=(gate_fp8_routed, gate_sc_routed, up_fp8_routed, up_sc_routed),
            shared_mxfp8_extras=(
                d_y_sc_shared,
                d_y_sc_t_shared,
                x_sc_t_shared,
                hidden_sc_t_shared,
                w_shared_down_t_sc,
                w_shared_gate_t_sc,
                w_shared_up_t_sc,
                d_gate_sc_shared,
                d_gate_sc_t_shared,
                d_up_sc_shared,
                d_up_sc_t_shared,
                gate_sc_shared,
                up_sc_shared,
                x_fp8_shared,
                x_sc_shared,
                w_shared_gate,
                w_shared_gate_sc,
                w_shared_up,
                w_shared_up_sc,
                replay_gate_shared,
                replay_up_shared,
            ),
        )


def make_mega_args_mxfp8_bwd(
    *,
    workspace,
    schedule,
    context: dict,
    weights: dict,
    state,
    peer_tables: dict,
    num_local_tokens: int,
    schedule_capacity: int,
    intermediate_size: int,
    num_local_experts: int,
    topk: int,
    macrobatch_size: int,
    minibatch_size: int,
    num_comm_sms: int,
    swiglu_limit: float,
    stream,
    launch: bool = False,
    x_shared=None,
    d_y_shared=None,
    native_columnwise: bool = False,
    up_row_offset: int = 0,
    routed_storage_tables=None,
    routed_descriptors=None,
    build_descriptors: int = 1,
    main_grad_up_row_offset: int = 0,
    situ_beta=(0.0, 0.0),
    shared_mxfp8_inputs: dict | None = None,
) -> dict:
    """``__call__``'s arguments, in order: ``launch=False`` builds the CuTe
    tensors and DSL scalars ``cute.compile`` traces, ``launch=True`` the arguments of a call to the
    compiled TVM FFI function (this call's torch views, plain scalars and the ``CUstream``).

    ``context``: the MXFP8 forward context by name (``x_fp8_t_routed`` ... ``hidden_sc_t_routed``,
    ``gate_shared``, ``up_shared``, ``hidden_shared``; the routed Gate / Up context as ``gate_routed_bf16`` /
    ``up_routed_bf16``, or as ``gate_fp8_routed`` / ``gate_sc_routed`` / ``up_fp8_routed`` / ``up_sc_routed``
    for the e4m3-context kernel, whose ``state`` then holds the BF16 replay ring); ``weights``: the shared BF16
    weights and the routed MXFP8 tuples' parts by name; ``state``: the call's allocations and counters
    (``persistent_mxfp8_bwd``).  Weights and Wgrads become ``(N, K, E)`` / ``(M, N, E)`` views.
    ``x_shared`` / ``d_y_shared``: the shared chain's input and output gradient in the shared hidden (the latent
    MoE; the workspace x / dY buffers, then in the routed hidden, by default).  The kernel reads the shared hidden
    from ``x_shared`` and the routed hidden from ``d_x_routed``, as the BF16 backward.

    ``native_columnwise``: the three transposed routed weights arrive in TransformerEngine's native
    columnwise layout -- the parameter's own ``(E, K, N)``, not MOK's transposed ``(E, N, K)``.  The
    operand view is ``(N, K, E)`` either way; what differs is which permutation reaches it, and
    hence whether N or K is contiguous.  This is host-only and is not one of ``__call__``'s
    arguments: the kernel learns it from its compile-time variant.

    ``up_row_offset``: where Up starts when Gate and Up are one combined FC1 passed whole.

    ``d_y_shared``: the shared expert chain's own output gradient, ``dY * G`` under a shared output
    gate; None reads ``dY`` from the workspace as the routed chain does.
    """
    import torch

    def dynamic_tensor(tensor):
        return tensor if launch else dynamic_layout_tensor(tensor)

    scalar_i, scalar_f = (int, float) if launch else (Int32, Float32)
    cuda_stream = stream if isinstance(stream, cuda.CUstream) else cuda.CUstream(stream.cuda_stream)
    device = workspace.device
    # The launch stream partition's resident clusters, which bound the grid (_task_claim); at least the two a launch
    # needs (check_resident_clusters).
    from ._task_claim import check_resident_clusters, resident_clusters

    max_clusters = resident_clusters(device, CLUSTER_SIZE, stream=cuda_stream)
    check_resident_clusters(max_clusters, num_comm_sms, CLUSTER_SIZE)
    x = row_major_view(workspace.x_buffer if x_shared is None else x_shared)
    d_y = row_major_view(workspace.d_y_buffer if d_y_shared is None else d_y_shared)
    ctx = {name: row_major_view(tensor) for name, tensor in context.items()}
    w = {name: row_major_view(tensor) for name, tensor in weights.items()}

    def transposed(weight):
        """A transposed routed weight as its ``(N, K, E)`` operand view, or ``(N, K)`` split.

        MOK's quantizer gives ``(E, N, K)`` and the operand is K-major; TransformerEngine's native
        columnwise payload is the parameter's ``(E, K, N)`` and the same operand is MN-major.  Both
        describe the same matrix, so only the permutation differs.  Split allocations are one
        expert's own matrix and have no E mode to move, so the rank picks the permutation -- as
        ``routed_weight_view`` does for the rowwise payloads.
        """
        if weight.ndim == 2:
            return weight.permute(1, 0) if native_columnwise else weight
        return weight.permute(2, 1, 0) if native_columnwise else weight.permute(1, 2, 0)

    def wgrad_view(gradient):
        return gradient if gradient.ndim == 2 else gradient.permute(1, 2, 0)

    if shared_mxfp8_inputs is not None:
        smx = {name: row_major_view(tensor) for name, tensor in shared_mxfp8_inputs.items()}
        shared_args = dict(
            x_shared=state.d_x_shared,  # carries shared_hidden_size in .shape[1]
            x_shared_ht=smx["x_fp8_t_shared"],
            d_y_shared=smx["d_y_fp8_shared"],
            d_y_shared_ht=smx["d_y_fp8_t_shared"],
            gate_shared=ctx["gate_shared"],
            up_shared=ctx["up_shared"],
            hidden_shared_it=smx["hidden_fp8_t_shared"],
            w_shared_gate_hi=w["shared_gate_t"],
            w_shared_up_hi=w["shared_up_t"],
            w_shared_down_ih=w["shared_down_t"],
            d_hidden_shared=state.d_hidden_shared,
            d_gate_shared=smx["d_gate_fp8_shared"],
            d_up_shared=smx["d_up_fp8_shared"],
            d_gate_shared_it=smx["d_gate_fp8_t_shared"],
            d_up_shared_it=smx["d_up_fp8_t_shared"],
            d_x_shared=state.d_x_shared,
            d_w_shared_gate=state.d_w_shared_gate,
            d_w_shared_up=state.d_w_shared_up,
            d_w_shared_down=state.d_w_shared_down,
        )
    else:
        shared_args = dict(
            x_shared=x,
            x_shared_ht=x.permute(1, 0),
            d_y_shared=d_y,
            d_y_shared_ht=d_y.permute(1, 0),
            gate_shared=ctx["gate_shared"],
            up_shared=ctx["up_shared"],
            hidden_shared_it=ctx["hidden_shared"].permute(1, 0),
            w_shared_gate_hi=w["shared_gate"].permute(1, 0),
            w_shared_up_hi=w["shared_up"].permute(1, 0),
            w_shared_down_ih=w["shared_down"].permute(1, 0),
            d_hidden_shared=state.d_hidden_shared,
            d_gate_shared=state.d_gate_shared,
            d_up_shared=state.d_up_shared,
            d_gate_shared_it=state.d_gate_shared.permute(1, 0),
            d_up_shared_it=state.d_up_shared.permute(1, 0),
            d_x_shared=state.d_x_shared,
            d_w_shared_gate=state.d_w_shared_gate,
            d_w_shared_up=state.d_w_shared_up,
            d_w_shared_down=state.d_w_shared_down,
        )
    args = dict(
        x_peer_table=peer_address_table(workspace.x_buffer_ptrs, device, peer_tables),
        d_y_peer_table=peer_address_table(workspace.d_y_buffer_ptrs, device, peer_tables),
        d_x_peer_table=peer_address_table(workspace.d_x_routed_buffer_ptrs, device, peer_tables),
        router_peer_table=peer_address_table(workspace.router_weight_buffer_ptrs, device, peer_tables),
        d_router_peer_table=peer_address_table(workspace.d_router_weight_buffer_ptrs, device, peer_tables),
        schedule_peer_rank=row_major_view(schedule.peer_rank),
        schedule_peer_token_idx=row_major_view(schedule.peer_token_idx),
        num_tokens=row_major_view(schedule.num_tokens),
        tokens_per_expert=row_major_view(schedule.tokens_per_expert),
        valid_tokens_per_expert=row_major_view(schedule.valid_tokens_per_expert),
        **shared_args,
        w_routed_gate=routed_weight_view(w["routed_gate"]),
        w_routed_gate_sc=w["routed_gate_sc"],
        w_routed_up=routed_weight_view(w["routed_up"]),
        w_routed_up_sc=w["routed_up_sc"],
        w_routed_gate_t=transposed(w["routed_gate_t"]),
        w_routed_gate_t_sc=w["routed_gate_t_sc"],
        w_routed_up_t=transposed(w["routed_up_t"]),
        w_routed_up_t_sc=w["routed_up_t_sc"],
        w_routed_down_t=transposed(w["routed_down_t"]),
        w_routed_down_t_sc=w["routed_down_t_sc"],
        x_fp8_routed=state.x_fp8_routed,
        x_sc_routed=state.x_sc_routed,
        x_fp8_t_routed=ctx["x_fp8_t_routed"],
        x_sc_t_routed=ctx["x_sc_t_routed"],
        **(
            dict(
                gate_routed=state.gate_routed,
                up_routed=state.up_routed,
                gate_fp8_routed=ctx["gate_fp8_routed"],
                gate_sc_routed=ctx["gate_sc_routed"],
                up_fp8_routed=ctx["up_fp8_routed"],
                up_sc_routed=ctx["up_sc_routed"],
            )
            if "gate_fp8_routed" in ctx
            else dict(gate_routed=ctx["gate_routed_bf16"], up_routed=ctx["up_routed_bf16"])
        ),
        hidden_fp8_routed=state.hidden_fp8_routed,
        hidden_sc_routed=state.hidden_sc_routed,
        hidden_fp8_t_routed=ctx["hidden_fp8_t_routed"],
        hidden_sc_t_routed=ctx["hidden_sc_t_routed"],
        d_y_fp8_routed=state.d_y_fp8_routed,
        d_y_sc_routed=state.d_y_sc_routed,
        d_y_fp8_t_routed=state.d_y_fp8_t_routed,
        d_y_sc_t_routed=state.d_y_sc_t_routed,
        d_hidden_routed=state.d_hidden_routed,
        d_x_routed=state.d_x_routed,
        d_gate_fp8_routed=state.d_gate_fp8_routed,
        d_gate_sc_routed=state.d_gate_sc_routed,
        d_gate_fp8_t_routed=state.d_gate_fp8_t_routed,
        d_gate_sc_t_routed=state.d_gate_sc_t_routed,
        d_up_fp8_routed=state.d_up_fp8_routed,
        d_up_sc_routed=state.d_up_sc_routed,
        d_up_fp8_t_routed=state.d_up_fp8_t_routed,
        d_up_sc_t_routed=state.d_up_sc_t_routed,
        # (M, N, E) views of the [E, M, N] gradients; a split main_grad is one expert's (M, N).
        d_w_routed_gate=wgrad_view(state.d_w_routed_gate),
        d_w_routed_up=wgrad_view(state.d_w_routed_up),
        d_w_routed_down=wgrad_view(state.d_w_routed_down),
        router_weights=state.router_weights,
        d_router_weight_partials=state.d_router_weight_partials,
    )
    if shared_mxfp8_inputs is not None:
        args.update(
            d_y_sc_shared=smx["d_y_sc_shared"],
            d_y_sc_t_shared=smx["d_y_sc_t_shared"],
            x_sc_t_shared=smx["x_sc_t_shared"],
            hidden_sc_t_shared=smx["hidden_sc_t_shared"],
            w_shared_down_t_sc=w["shared_down_t_sc"],
            w_shared_gate_t_sc=w["shared_gate_t_sc"],
            w_shared_up_t_sc=w["shared_up_t_sc"],
            d_gate_sc_shared=smx["d_gate_sc_shared"],
            d_gate_sc_t_shared=smx["d_gate_sc_t_shared"],
            d_up_sc_shared=smx["d_up_sc_shared"],
            d_up_sc_t_shared=smx["d_up_sc_t_shared"],
        )
        if "gate_fp8_routed" in ctx:
            args["gate_sc_shared"] = smx["gate_sc_shared"]
            args["up_sc_shared"] = smx["up_sc_shared"]
        if "x_fp8_shared" in smx:
            args.update(
                x_fp8_shared=smx["x_fp8_shared"],
                x_sc_shared=smx["x_sc_shared"],
                w_shared_gate=w["shared_gate"],
                w_shared_gate_sc=w["shared_gate_sc"],
                w_shared_up=w["shared_up"],
                w_shared_up_sc=w["shared_up_sc"],
            )
            if "gate_fp8_routed" in ctx:
                args["replay_gate_shared"] = smx["replay_gate_shared"]
                args["replay_up_shared"] = smx["replay_up_shared"]
    args.update(state.counters)
    args["tensormaps"] = state.tensormaps
    args = {name: dynamic_tensor(value) if isinstance(value, torch.Tensor) else value for name, value in args.items()}
    args.update(
        schedule_capacity=scalar_i(schedule_capacity),
        num_local_tokens=scalar_i(num_local_tokens),
        intermediate_size=scalar_i(intermediate_size),
        num_local_experts=scalar_i(num_local_experts),
        topk=scalar_i(topk),
        macrobatch_size=scalar_i(macrobatch_size),
        minibatch_size=scalar_i(minibatch_size),
        num_comm_sms=scalar_i(num_comm_sms),
        swiglu_limit=scalar_f(swiglu_limit),
        situ_beta1=scalar_f(situ_beta[0]),
        situ_beta2=scalar_f(situ_beta[1]),
        up_row_offset=scalar_i(up_row_offset),
        # dynamic_layout_tensor picks the unit-stride dimension itself: the experts for the
        # (operands, E) table, the only one for the descriptor bytes.
        routed_storage_tables=dynamic_tensor(_routed_tables_or_placeholder(routed_storage_tables, device)),
        routed_descriptors=dynamic_tensor(_routed_descriptors_or_placeholder(routed_descriptors, device)),
        build_descriptors=scalar_i(build_descriptors),
        main_grad_up_row_offset=scalar_i(main_grad_up_row_offset),
        max_clusters=scalar_i(max_clusters),
        stream=cuda_stream,
    )
    return args


def mega_class_bwd(gate_up_context: str = "mxfp8", shared_mxfp8: bool = False, recompute_shared_context: bool = False) -> type:
    """The backward kernel class of a (Gate / Up context precision, shared_mxfp8, recompute_shared_context) triple."""
    return {
        ("bf16", False, False): _PersistentMxfp8BwdMega,
        ("mxfp8", False, False): _PersistentMxfp8BwdMegaE4m3Context,
        ("bf16", False, True): _PersistentMxfp8BwdMega,
        ("mxfp8", False, True): _PersistentMxfp8BwdMegaE4m3Context,
        ("bf16", True, False): _PersistentMxfp8BwdMegaSharedMxfp8,
        ("mxfp8", True, False): _PersistentMxfp8BwdMegaE4m3ContextSharedMxfp8,
        ("bf16", True, True): _PersistentMxfp8BwdMegaSharedMxfp8Recompute,
        ("mxfp8", True, True): _PersistentMxfp8BwdMegaE4m3ContextSharedMxfp8Recompute,
    }[(gate_up_context, shared_mxfp8, bool(recompute_shared_context))]


def prepare_mega_mxfp8_bwd(
    *,
    is_clamped: bool,
    task_decode: TaskDecode,
    native_columnwise: bool = False,
    is_situ: bool = False,
    split_weights: bool = False,
    accumulate_wgrad: bool = False,
    bf16_main_grad: bool = False,
    split_main_grads: bool = False,
    has_shared: bool = True,
    has_tail: bool = False,
    recompute_forward_context: bool = False,
    recompute_shared_context: bool = False,
    shared_mxfp8: bool = False,
    **kwargs,
):
    """Compile one (clamp mode, task decode, Gate / Up context, columnwise layout, routed layout, shared_mxfp8,
    recompute) variant."""
    cute_kwargs = make_mega_args_mxfp8_bwd(launch=False, native_columnwise=native_columnwise, **kwargs)
    kernel_class = mega_class_bwd(
        "mxfp8" if "gate_fp8_routed" in kwargs["context"] else "bf16", shared_mxfp8=shared_mxfp8, recompute_shared_context=recompute_shared_context
    )
    parameters = tuple(inspect.signature(kernel_class.__call__).parameters)[1:]
    if tuple(cute_kwargs) != parameters:
        raise RuntimeError("make_mega_args_mxfp8_bwd keys must match __call__ parameters in order")
    return cute.compile(
        kernel_class(
            is_clamped=is_clamped,
            task_decode=task_decode,
            native_columnwise=native_columnwise,
            split_weights=split_weights,
            accumulate_wgrad=accumulate_wgrad,
            bf16_main_grad=bf16_main_grad,
            split_main_grads=split_main_grads,
            is_situ=is_situ,
            has_shared=has_shared,
            has_tail=has_tail,
            recompute_forward_context=recompute_forward_context,
            recompute_shared_context=recompute_shared_context,
        ),
        **cute_kwargs,
        options=COMPILE_OPTIONS,
    )


__all__ = ["REPLAY_SWIGLU", "make_mega_args_mxfp8_bwd", "mega_class_bwd", "prepare_mega_mxfp8_bwd"]
