# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions adapted from prefill_d512_f16.py (the SM90 D512 template) retain its MIT terms; the rest of this
# file is licensed under Apache-2.0. See LICENSING.md and THIRD_PARTY_LICENSES.txt.

"""
A fused multi-head attention (FMHA) FP16/BF16 prefill kernel for D_QK = 192, D_V = 128 heads
(the MLA prefill/training shape) on NVIDIA Hopper SM90 (sm_90a), on WGMMA tensor cores.

An in-repo derivative of the D128 multi-q body (``sm90/d128_f16_multi_q/kernel.py``) with the
head split into a 192-column Q/K width and a 128-column V/O width. The 96-key tile for this
head-dim pair follows FlashAttention-3's choice for hdim 192/128 (the idea only; no code is
taken from it).

The CTA tile is (128, 96): 128 query rows by 96 keys. Two compute warpgroups each own 64 of
the rows, so each runs its own QK (m64n96k16 SS, 12 k-steps over the 192-column head), online
softmax and PV (m64n128k16 RS, 6 k-steps over the 96 keys) with no handoff between them.

The kernel implements:
- Three warpgroups per CTA. WG0 issues the TMA loads. WG1 and WG2 run QK, the online
  softmax and PV on query rows 0-63 and 64-127 of the tile.
- Two-stage K and V rings, so the producer loads KV tile j+1 while tile j is in use.
- One work tile per CTA over (Q tile, head, batch), in NATURAL, LPT or LPT_L2 order.
- Intra-warpgroup overlap: QK(t) and PV(t-1) are two WGMMA groups in flight together, and
  tile t's softmax runs while PV(t-1) is still on the tensor cores.
- Online softmax around an exact sign-aware row anchor, with lane-partial row sums
  quad-reduced only at finalization: the D512 template's arithmetic at 48 keys per lane
  and row.
- Separate positive, zero and negative scale paths, plus an FP64 difference path for
  extreme scales.
- A reverse KV walk: boundary tiles mask elements, interior tiles do not.
- Causal masks (top-left or bottom-right), MHA, GQA and MQA (unpacked), per-batch Q and KV
  lengths, and per-row LSE (Stats) in natural log or, under ``stats_log2``, base 2.

Storage: Q is 128 x 192 (three 64-column SW128 slabs), each K stage 96 x 192, each V stage
96 x 128 (two slabs) and O 128 x 128 (two slabs, staged as one 64-row half per compute
warpgroup): 204,800 B with two K and V stages.

Constraints:
- FP16/BF16 in, O in the input dtype, FP32 accumulation.
- D_QK = 192 and D_V = 128 exactly; the maps carry the extents, so a partial last Q or KV
  tile zero-fills on load and clips on store.
- Q/K/V/O keep their declared strides: D contiguous, the rest 16-byte multiples.
- Dense only, with an optional KV split for the shared combine. THD, paged KV, sinks, sliding
  windows, widened right bands, PackGQA and bias run on the D512 template
  (``config_sm90.D192_128_NOT_SERVED``).
- ``SdpaFwdDslSm90.check_support`` owns the served set.

WGMMA instructions and descriptors live in FROST ``tile_dsl/wgmma.py``, the shared tile
operations and softmax arithmetic in ``sm90/_common_hopper.py``.
"""

from types import SimpleNamespace
from typing import Callable, NamedTuple, Optional, Type

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from cudnn.frost.compiled_cache import template_key as _template_key
from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_FP16, MASK_CAUSAL, MASK_NONE, MASK_PADDED
from cudnn.frost.tile_dsl.handles import GmemTileTmaSlice, SmemTile
from cudnn.frost.tile_dsl.mask import compute_kv_loop_bounds
from cudnn.frost.tile_dsl.pointwise import fp32_to_fp16, opaque_f32_zero
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.scheduler import (
    SCHED_LPT_L2,
    SCHED_NATURAL,
    lpt_l2_launch,
    lpt_l2_launch_coords,
    lpt_l2_pow2_bytes,
    lpt_l2_tile_coords,
    lpt_tile_coords,
)
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_store_commit, tma_store_tile, tma_store_wait
from cudnn.sdpa.fwd.config_sm90 import D192_128_FLAVOR, SCALE_POSITIVE, SCALE_ZERO
from cudnn.sdpa.fwd.kernels.sm90.prepared_host import compile_host, host as _host  # noqa: F401 (read by prepared._positional_order)
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import (
    FLT_MAX_F64,
    LOG2_E,
    SCHED_L2_BUDGET_BYTES,
    mma_pv,
    mma_qk,
    normalize_row,
    owned_row,
    quad_reduce,
    rescale_output,
    score_prefix_mask,
    store_fragment,
    wgmma_descriptor,
)

from cudnn.sdpa.fwd.kernels.sm90.d192x128_f16_multi_q import contract as _template_contract

# Public metadata consumed by the shared loader after dynamic module loading.
TEMPLATE_NAME = _template_contract.TEMPLATE_NAME
from cudnn.sdpa.fwd.kernels.sm90.d192x128_f16_multi_q.config import TemplateParams, from_shared, validate_params

# The FROST loader injects one immutable specialization before executing this module. A
# direct import uses the dense FP16 defaults.
PARAMS: TemplateParams = from_shared(globals().get("FROST_TEMPLATE_PARAMS", TemplateParams()))
validate_params(PARAMS, flavor=D192_128_FLAVOR)

# As the D512 template. The first two are read only by the THD launch spec, which never
# reaches this template.
PREPARED_FIXED_BATCH = True
PREPARED_WORKSPACE_ALIGNMENT = 128
PREPARED_DENSE_FLEX = True
PREPARED_FIXED_SHAPE = True
PREPARED_KV_TAIL_NATIVE = True

STORAGE_DTYPE = {DTYPE_FP16: cutlass.Float16, DTYPE_BF16: cutlass.BFloat16}[PARAMS.dtype_qkv]


@dsl_user_op
def warpgroup_barrier_sync(barrier_id: int, thread_count: int, *, loc=None, ip=None):
    """A named barrier among the warps of one warp-role branch (a compute warpgroup's O staging): a subset barrier, so it
    lowers without the aligned-CTA promise (barrier.sync, not bar.sync / barrier.sync.aligned), as python/cudnn/AGENTS.md
    asks of a named barrier reached from a warp-role branch. ``barrier_id`` and ``thread_count`` are compile-time."""
    nvvm.barrier_cta_sync(
        cutlass.Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=cutlass.Int32(thread_count).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


@cute.jit
def score_prefix_mask_128(bound, column_base, inclusive: cutlass.Constexpr = False):
    """Bitmap for this lane's 32 scores of a 128-key tile below a column bound (optionally inclusive).

    Bit ``2*k_frag + j`` is the score in C slot ``4*k_frag + 2*row_half + j``, key
    ``column_base + 8*k_frag + j``. ``score_prefix_mask`` covers one 64-key window in 16 bits;
    the second window starts 64 keys on and fills bits 16-31.
    """
    low = score_prefix_mask(bound, column_base, inclusive=inclusive)
    high = score_prefix_mask(bound, column_base + 64, inclusive=inclusive)
    return low | (high << cutlass.Uint32(16))


class Bars(NamedTuple):
    """Hold one barrier family per field, in allocation order.

    ``kernel`` allocates and initializes the record. Producer -> consumers, with each
    arrival count:

    - ``mb_tma_q_full``: WG0's elected expect-tx arrival plus the TMA bytes of the Q tile
      -> WG1, WG2.
    - ``mb_tma_q_empty``: the 8 warps of WG1 and WG2, at their epilogues.
    - ``mb_tma_{k,v}_full``: KV_STAGES slots; WG0's elected expect-tx arrival plus the TMA
      bytes -> WG1, WG2.
    - ``mb_tma_{k,v}_empty``: KV_STAGES slots; the 8 warps of WG1 and WG2, each after its
      QK (K) or PV (V) on that slot.

    Consumers wait FULL from phase 0, producers EMPTY from phase 1, which passes at once
    on a fresh barrier. Q, K and V are read by WGMMA only, so their EMPTY arrives follow the wait that
    retires the read.
    """

    mb_tma_q_full: object
    mb_tma_q_empty: object
    mb_tma_k_full: object
    mb_tma_k_empty: object
    mb_tma_v_full: object
    mb_tma_v_empty: object


class SM90FusedMultiHeadAttentionForward:
    """Configure and launch the SM90 FP16/BF16 D192/V128 FMHA prefill kernel.

    Each CTA runs one work tile through three warpgroups: WG0 loads, WG1 and WG2 each
    compute 64 query rows. The constructor takes only what ``config_sm90.validate_params``
    lets a D192/V128 specialization declare; the prepared host still reads ``thd_varlen``,
    ``has_sink``, ``thd_lse_head_stride`` and ``thd_origins``, which stay off.
    """

    # The CTA tile: Q_TILE rows by KV_TILE keys; Q/K span HEAD_QK columns, V/O HEAD_V.
    Q_TILE, KV_TILE = 128, 96
    HEAD_QK = 192
    HEAD_V = 128
    # Query rows per compute warpgroup: one m64 WGMMA row block.
    WG_ROWS = 64
    KV_STAGES = 2
    # setmaxnreg budgets per warpgroup: 128 * (24 + 240 + 240) fits the SM's 65,536.
    REG_BUDGETS = (24, 240, 240)

    def __init__(
        self,
        shape: tuple[int, int, int, int, int],
        in_dtype: Type[cutlass.Numeric] = cutlass.Float16,
        out_dtype: Type[cutlass.Numeric] = cutlass.Float16,
        is_causal: bool = False,
        sched_policy: int = SCHED_NATURAL,
        bottom_right: bool = False,
        qh_per_kh: int = 1,
        scale_mode: int = SCALE_POSITIVE,
        stats_log2: bool = False,
        seq_q_lens_present: bool = False,
        seq_kv_lens_present: bool = False,
        split_kv: int = 1,
    ):
        """Initialize the SM90 D192/V128 FMHA prefill kernel configuration.

        :param shape: The declared problem ``(b, h_q, h_kv, s_q, s_kv)``, fixed at plan
            time. ``b``, ``h_q`` and ``s_q`` size the grid.
        :param in_dtype: Q/K/V element type (Float16 or BFloat16).
        :param out_dtype: O element type; must match ``in_dtype``.
        :param is_causal: Apply the causal upper bound to QK (``MASK_CAUSAL``).
        :param sched_policy: CTA order over the (Q tile, head, batch) tiles.
            ``SCHED_NATURAL`` launches the 3-D grid; ``SCHED_LPT`` and ``SCHED_LPT_L2``
            launch one axis that ``kernel`` unflattens.
        :param bottom_right: Anchor the diagonal at ``delta = s_kv - s_q`` instead of 0.
        :param qh_per_kh: The GQA ratio, refused unless ``h_q == h_kv * qh_per_kh``. Q head
            ``h`` reads KV head ``h // qh_per_kh``.
        :param scale_mode: The sign of the softmax scale: ``SCALE_POSITIVE``, ``SCALE_ZERO``
            or ``SCALE_NEGATIVE``. Each sign compiles its own probability path, and a
            negative scale anchors each row at its minimum raw score. The runtime ``scale``
            must carry this sign.
        :param stats_log2: Store Stats in base 2: the store multiplies each natural-log row
            LSE by ``log2(e)``; ``-inf`` stays ``-inf``, and ``lse`` None removes it.
        :param seq_q_lens_present: Read device Q lengths and zero every trimmed output row.
        :param seq_kv_lens_present: Read device KV lengths, including empty sequences.
        :param split_kv: Dense KV partitions. Split ``s`` walks the ``s``-th contiguous chunk of the clipped KV
            interval and stores its normalized O and natural-log Stats at batch ``batch + s * b`` for the shared
            combine; an empty chunk stores O = 0 and Stats = -inf.
        """

        _, h_q, h_kv, _, _ = shape
        if out_dtype != in_dtype:
            raise ValueError("prefill_d192x128_f16_sm90: out_dtype must match in_dtype")
        if h_q != h_kv * qh_per_kh:
            raise ValueError(f"prefill_d192x128_f16_sm90: KV-head addressing needs H_q == H_kv * qh_per_kh; got {h_q}, {h_kv}, {qh_per_kh}")
        self.b, self.h_q, self.h_kv, self.s_q, self.s_kv = shape
        self.storage_dtype = in_dtype
        self.out_dtype = out_dtype
        self.sched_policy = sched_policy
        self.bottom_right = bottom_right
        self.mask_flags = MASK_CAUSAL if is_causal else MASK_NONE
        # Without a mask, compute_kv_loop_bounds never reads the diagonal, so this flag is
        # inert there and True is the value it keeps.
        self.kv_loop_bottom_right = self.bottom_right if is_causal else True
        self.qh_per_kh = qh_per_kh
        self.scale_mode = scale_mode
        # The anchor is the raw-score extremum that maximizes the scaled score: the maximum
        # for a non-negative scale, the minimum for a negative one, with the sentinel as its
        # identity.
        self.anchor_sentinel = -cutlass.Float32.inf if scale_mode >= SCALE_ZERO else cutlass.Float32.inf
        self.split_kv = split_kv
        # The combine reads natural-log partials and applies the final base itself.
        self.stats_log2 = stats_log2 and split_kv == 1
        self.dense_q_lengths = seq_q_lens_present
        self.dense_kv_lengths = seq_kv_lens_present
        # Read by prepared_host.host; a D192/V128 specialization never declares them (no THD, sink
        # or paged pool: validate_params refuses each).
        self.thd_varlen = False
        self.has_sink = False
        self.thd_lse_head_stride = 0
        self.thd_origins = None
        self.page_size = 0

        # Named-barrier ids. The init publish takes barrier_cta_sync's default id 0, so the
        # named ones start at 1: id 1 + w orders compute warpgroup w's four O-staging warps
        # before its TMA store.
        self.bar_o_stage_base = 1
        # The two compute warpgroups share V; both join this subset barrier
        # after clearing disjoint parts of its runtime tail and before PV.
        self.bar_v_tail = 3

        self.threads_per_cta = len(self.REG_BUDGETS) * cute.arch.THREADS_PER_WARPGROUP

        self._setup_attributes()

    def _setup_attributes(self):
        """Compute derived tile, MMA, SMEM, and TMA constants."""

        self.heads = self.h_q
        # Every launched Q row is real only when the declared Q length is whole tiles;
        # online_softmax's row-validity test and the partial-tile walk fold away.
        self.q_rows_full = self.s_q % self.Q_TILE == 0 and not self.dense_q_lengths
        self.square = self.s_q == self.s_kv
        # Non-causal plans keep S in the key: a runtime S costs their short launches more than its compiles save.
        self.runtime_s = bool(self.mask_flags & MASK_CAUSAL)
        # A live row r of a square causal plan sees columns <= r < S_q == S_kv, so the KV-tail mask is implied; a
        # constant length lets the compiler fold it, and a runtime one needs it dropped here.
        causal_bounds_kv = self.square and self.mask_flags & MASK_CAUSAL and not (self.dense_q_lengths or self.dense_kv_lengths)
        # S_kv a whole number of KV tiles leaves no column past the tail. The key names the mask this leaves (kv_tail_mask).
        self.kv_aligned = self.runtime_s and self.s_kv % self.KV_TILE == 0 and not self.dense_kv_lengths
        self.kv_tail_mask = MASK_NONE if self.runtime_s and (causal_bounds_kv or self.kv_aligned) else MASK_PADDED
        # SMEM elements per tile; a compute warpgroup's O half is WG_ROWS x HEAD_V.
        self.q_tile_elems = self.Q_TILE * self.HEAD_QK
        self.k_tile_elems = self.KV_TILE * self.HEAD_QK
        self.v_tile_elems = self.KV_TILE * self.HEAD_V
        self.o_tile_elems = self.Q_TILE * self.HEAD_V
        self.wg_tile_elems = self.WG_ROWS * self.HEAD_V

        # MMA, per 128-thread warpgroup: a thread's QK C slots per row, and its O C slots.
        self.qk_row_slots = self.WG_ROWS * self.KV_TILE // cute.arch.THREADS_PER_WARPGROUP // 2
        self.o_fragment_slots = self.WG_ROWS * self.HEAD_V // cute.arch.THREADS_PER_WARPGROUP
        # One K or V stage in the descriptors' 16-byte start-field units.
        self.k_stage_units = self.k_tile_elems * self.storage_dtype.bytes // 16
        self.v_stage_units = self.v_tile_elems * self.storage_dtype.bytes // 16
        # TMA: every region moves in SW128 slabs of 128-byte rows. The WGMMA descriptors
        # (wgmma_descriptor) assume exactly this atom. A Q box is Q_TILE rows (it starts at q_base,
        # inside Q, so it is never wholly out of bounds), K and V boxes KV_TILE rows, O boxes
        # WG_ROWS rows, one per compute warpgroup. __call__ builds the
        # maps themselves, over the caller's strides.
        self.tma_swizzle = cuda.TensorMapSwizzle.s128b
        self.swizzle_chunk_elems = 128 // self.storage_dtype.bytes
        self.qk_swizzle_chunks = self.HEAD_QK // self.swizzle_chunk_elems
        self.vo_swizzle_chunks = self.HEAD_V // self.swizzle_chunk_elems
        self.q_slab_elems = self.Q_TILE * self.swizzle_chunk_elems
        self.kv_slab_elems = self.KV_TILE * self.swizzle_chunk_elems
        self.o_slab_elems = self.WG_ROWS * self.swizzle_chunk_elems

    def tma_slice(self, tma_desc, head_idx, seq_coord, batch_idx, tma_order):
        """Return one TMA box at view coordinates ``(batch, head, token, d=0)``.

        The coordinates are listed in the map's own axis order: ``tma_order`` is the port's
        ``self.tma_orders`` entry, the view modes ``__call__`` listed innermost first.
        """
        view = (batch_idx, head_idx, seq_coord, cutlass.Int32(0))
        return GmemTileTmaSlice(tma_desc, tuple(view[mode] for mode in tma_order))

    @cute.jit
    def load_q_tile_tma(self, sQ: SmemTile, tma_q_desc: cutlass.GridConstant[cuda.TensorMap], mbar: MBarrier, work) -> None:
        """Launch the TMA loads for the resident Q tile into its three 128-row SW128 slabs.

        The producer warp calls this after the caller's EMPTY wait; the consumers' FULL wait
        completes the transfer. The box starts at ``q_base``, inside Q, so a partial last Q
        tile zero-fills its tail rows and is never wholly out of bounds.
        """
        # Keep this construction above the arrive, as the D512 template does for its Q box.
        source = self.tma_slice(tma_q_desc, work.head, work.q_base, work.batch, self.tma_orders[0])
        # One elected arrival expects every copy's box bytes; zero-filled out-of-bounds
        # elements still count.
        mbar.arrive(n_bytes=tma_q_desc.global_tx_bytes() * sQ.tma_loads_per_tile, pred=prims.elect_sync())
        tma_load_tile(sQ, source, mbar.smem_ptr)

    @cute.jit
    def load_one_kv_tile(
        self,
        s_dst: SmemTile,
        tma_desc: cutlass.GridConstant[cuda.TensorMap],
        mbar: MBarrier,
        work,
        kv_seq_idx: cutlass.Int32,
        is_v: cutlass.Constexpr[bool],
    ) -> None:
        """Launch the TMA loads for one whole K or V tile into one ring stage's slabs.

        :param s_dst: The ring stage, ``sK[stage]`` or ``sV[stage]``.
        :param tma_desc: The port's grid-constant map.
        :param mbar: The stage's FULL barrier.
        :param work: The decoded work tile, read for its KV head and batch.
        :param kv_seq_idx: The first token of the box, from the caller's reverse KV walk.
        :param is_v: Select the V port's map axis order over the K one.
        """
        source = self.tma_slice(tma_desc, work.kv_head, kv_seq_idx, work.batch, self.tma_orders[2 if is_v else 1])
        mbar.arrive(n_bytes=tma_desc.global_tx_bytes() * s_dst.tma_loads_per_tile, pred=prims.elect_sync())
        tma_load_tile(s_dst, source, mbar.smem_ptr)

    @cute.jit
    def tmaldg_warp_group(self, sQ, sK, sV, bars, tma_q_desc, tma_k_desc, tma_v_desc, work):
        """Load resident Q once, then the reverse K/V tiles into the two-stage rings.

        Warp 0 of producer warpgroup WG0 owns the waits, the reverse walk and the drain.
        Each KV step refills one stage of each ring, each after its own EMPTY wait. The
        closing waits walk Q's one generation and then the WHOLE K/V ring from the current
        state (never ``min(iterations, KV_STAGES)`` steps): unused stages pass at their
        pre-armed phase and used ones wait their last release, so no TMA payload is in
        flight at exit.
        """
        tid = cute.arch.thread_idx()[0]
        if (work.q_base < work.q_len) & (work.iterations > 0):
            if tid < cute.arch.WARP_SIZE:
                # EMPTY waits start at phase 1, which passes at once, so the first trips
                # need no branch. One state serves K and V, which refill together.
                q_empty_state = PipelineState.start(phase=1)
                kv_empty_state = PipelineState.start(phase=1)
                bars.mb_tma_q_empty.wait(q_empty_state.phase)
                q_empty_state = advance(q_empty_state, 1)
                self.load_q_tile_tma(sQ, tma_q_desc, bars.mb_tma_q_full, work)
                for kv_step in cutlass.range(work.iterations, unroll=1):
                    kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
                    stage = kv_empty_state.idx
                    bars.mb_tma_k_empty[stage].wait(kv_empty_state.phase)
                    self.load_one_kv_tile(sK[stage], tma_k_desc, bars.mb_tma_k_full[stage], work, kv_seq_idx, is_v=False)
                    bars.mb_tma_v_empty[stage].wait(kv_empty_state.phase)
                    self.load_one_kv_tile(sV[stage], tma_v_desc, bars.mb_tma_v_full[stage], work, kv_seq_idx, is_v=True)
                    kv_empty_state = advance(kv_empty_state, self.KV_STAGES)
                bars.mb_tma_q_empty.wait(q_empty_state.phase)
                for _ in cutlass.range_constexpr(self.KV_STAGES):
                    bars.mb_tma_k_empty[kv_empty_state.idx].wait(kv_empty_state.phase)
                    bars.mb_tma_v_empty[kv_empty_state.idx].wait(kv_empty_state.phase)
                    kv_empty_state = advance(kv_empty_state, self.KV_STAGES)

    @cute.jit
    def online_softmax(
        self,
        basic_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        kv_seq_idx: cutlass.Int32,
        active_masks: cutlass.Constexpr,
        is_first_kv_tile: cutlass.Constexpr,
    ):
        """Update this lane's two rows and leave P in the consumed score slots.

        Leaves FP32 P, masked slots zeroed, in all score slots; ``pack_probability_words`` packs
        them after the PV group that still reads the previous P has completed, because writing
        that group's operand words now would serialize every WGMMA.

        The D512 template's ``online_softmax`` at 32 keys per lane and row: ``basic_params``
        supplies the fixed work/lane references and the warpgroup's first query row;
        ``softmax_params`` the mutable row state, this tile's alpha pair and the
        launch-uniform scales and guards. ``s_regs`` arrives with completed QK scores.

        Per row half r, ``anchor[r]`` is the exact sign-aware raw-score extremum, the
        sentinel while the row has no valid score, and ``partial_sum[r]`` this lane's
        FP32 share relative to ``exp(scale * anchor[r])``. After the first tile each
        step also yields ``alpha[r]``, which corrects O.

        C slot 4*k_frag+2*row_half+{0,1} owns row 16*warp+lane//4+8*row_half and key
        kv_seq_idx+8*k_frag+2*(lane%4)+{0,1}. Four adjacent lanes share a row, so their
        anchors and alpha agree and their complementary sums merge only at finalization.
        ``MASK_NONE`` requires every score in the tile to be valid.

        :return: ``s_regs``, with this tile's FP32 P in the score slots.
        """
        work, local_tid = basic_params.work, basic_params.local_tid
        row_anchor, row_sum, alpha = softmax_params.anchor, softmax_params.partial_sum, softmax_params.alpha
        scale_log2, scale_log2_wide = softmax_params.scale_log2, softmax_params.scale_log2_wide
        extremum, quad_op = (cute.arch.fmax, "max") if cutlass.const_expr(self.scale_mode >= SCALE_ZERO) else (cute.arch.fmin, "min")
        sentinel, zero = cutlass.Float32(self.anchor_sentinel), cutlass.Float32(0.0)
        # A masked-out P stays a runtime value. On a dense unmasked graph the first
        # tile's padding mask folds, and a literal 0.0 would reach fp32_to_fp16's inline
        # PTX as an immediate, which ICEs libNVVM (pointwise.opaque_f32_zero).
        p_zero = opaque_f32_zero() if cutlass.const_expr(active_masks != MASK_NONE) else zero

        for row_half in cutlass.range_constexpr(2):
            s_reg_idx_lo = row_half * 2
            s_reg_idx_hi = row_half * 2 + 1

            # Resolve this row's validity once; each bit names one explicit score slot.
            row_live = cutlass.Boolean(True)
            column_mask = cutlass.Uint32(0xFFFFFFFF)
            if cutlass.const_expr(active_masks != MASK_NONE):
                q_token = basic_params.row_base + owned_row(local_tid, row_half)
                if cutlass.const_expr(not self.q_rows_full):
                    row_live = q_token < work.q_len
                diagonal = q_token + work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else q_token
                column_base = kv_seq_idx + 2 * (local_tid % 4)
                if cutlass.const_expr(active_masks & MASK_PADDED):
                    column_mask = score_prefix_mask_128(work.kv_len, column_base)
                if cutlass.const_expr(active_masks & MASK_CAUSAL):
                    column_mask = column_mask & score_prefix_mask_128(diagonal, column_base, inclusive=True)

            # Fold query validity into the lane's bitmap once for all score/P uses.
            column_mask = column_mask if row_live else cutlass.Uint32(0)

            # Gather masked pairs in column order, keeping each pair's validity for the
            # sum pass. Column c = 2*k_frag + j extends extremum chain c % 4; the four
            # chains are independent.
            score_pairs, validity, chains = [], [], []
            for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                s_off = k_frag * 4
                # A zero scale scores every valid key 0, so a live row's anchor is 0 and
                # alpha and P are exp2(+-0) = 1 from runtime EX2s. P must stay a runtime
                # value: a constant would reach fp32_to_fp16's inline PTX as an
                # immediate, which ICEs libNVVM (pointwise.opaque_f32_zero).
                s0 = zero if cutlass.const_expr(self.scale_mode == SCALE_ZERO) else s_regs[s_off + s_reg_idx_lo]
                s1 = zero if cutlass.const_expr(self.scale_mode == SCALE_ZERO) else s_regs[s_off + s_reg_idx_hi]
                valid0 = cutlass.Boolean(column_mask & cutlass.Uint32(1 << (2 * k_frag)))
                valid1 = cutlass.Boolean(column_mask & cutlass.Uint32(1 << (2 * k_frag + 1)))
                validity.append((valid0, valid1))
                if not valid0:
                    s0 = sentinel
                if not valid1:
                    s1 = sentinel
                score_pairs.append(cutlass.Vector.from_elements((s0, s1), cutlass.Float32))
                if cutlass.const_expr(k_frag < 2):
                    chains += [s0, s1]
                else:
                    chain = 2 * (k_frag % 2)
                    chains[chain], chains[chain + 1] = extremum(chains[chain], s0), extremum(chains[chain + 1], s1)

            scores = RegTile(vec_concat(score_pairs), size=self.qk_row_slots)

            # Update the exact sign-aware anchor, then derive the old-output factor.
            # History joins the anchor before the quad tree.
            old = row_anchor[row_half]
            current = extremum(extremum(chains[0], chains[1]), extremum(chains[2], chains[3]))
            if cutlass.const_expr(not is_first_kv_tile):
                current = extremum(current, old)
            current = quad_reduce(current, quad_op)
            row_anchor[row_half] = current
            alive, old_alive = current != sentinel, old != sentinel
            safe_current, safe_old = current if alive else zero, old if old_alive else zero
            # A negative scale always takes FP64 exponents and a zero scale never does.
            # A positive scale takes them when the launch-uniform term is set, or when an
            # anchor is large enough that rounding anchor * k once per row (the FFMA
            # exponent's subtrahend) could move the top exponent by more than 1. The
            # anchors bound every score that can carry probability: a score far below its
            # anchor has P = 0 on either path.
            wide = cutlass.Boolean(self.scale_mode < SCALE_ZERO)
            if cutlass.const_expr(self.scale_mode == SCALE_POSITIVE):
                bound = cute.arch.fmax(cute.math.abs(safe_current), cute.math.abs(safe_old))
                wide = softmax_params.wide_uniform | (bound > softmax_params.wide_limit)
            # Resolve the row's numerical path once, for its scores and the old anchor.
            # Keeping the branch outside the pairs avoids reconvergence around each
            # exp2, and computing the old anchor's exponent inside it keeps its FP64
            # difference off the narrow path.
            exponents, old_exponent = scores.vec, zero
            if wide:
                old_exponent = cutlass.Float32((cutlass.Float64(old) - cutlass.Float64(current)) * scale_log2_wide)
                # FP64 differences; the zero-select below discards every invalid slot's
                # exponent.
                exponent_pairs = []
                for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                    pair = scores[2 * k_frag : 2 * k_frag + 2]
                    s0, s1 = pair[0], pair[1]
                    x0 = cutlass.Float32((cutlass.Float64(s0) - cutlass.Float64(current)) * scale_log2_wide)
                    x1 = cutlass.Float32((cutlass.Float64(s1) - cutlass.Float64(current)) * scale_log2_wide)
                    exponent_pairs.append(cutlass.Vector.from_elements((x0, x1), cutlass.Float32))
                exponents = vec_concat(exponent_pairs)
            else:
                old_exponent = (old - safe_current) * scale_log2
                # Preserve both products and the existing exponent rounding policy.
                exponents = (scores * scale_log2 - safe_current * scale_log2).vec
            old_scale = zero
            if cutlass.const_expr(is_first_kv_tile):
                old_scale = cutlass.Float32(1.0)
            elif old_alive & alive:
                old_scale = cute.math.exp2(old_exponent, fastmath=True)
            alpha[row_half] = old_scale

            # History is the first addend, then each pair's p0 and p1; the sum stays
            # lane-partial until finalization. Moving the history product can change
            # ptxas's multiply/add contraction and the recurrent FP32 sum.
            total = zero if cutlass.const_expr(is_first_kv_tile) else row_sum[row_half] * old_scale
            probabilities = RegTile(cute.math.exp2(exponents, fastmath=True), size=self.qk_row_slots)
            for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                p0, p1 = probabilities[2 * k_frag], probabilities[2 * k_frag + 1]
                valid0, valid1 = validity[k_frag]
                if not valid0:
                    p0 = p_zero
                if not valid1:
                    p1 = p_zero
                total = total + p0 + p1
                p_pack_off = k_frag * 4 + row_half * 2
                # FP32 P back into its own two score slots; pack_probability_words packs them after wait_group(0).
                s_regs[p_pack_off] = p0
                s_regs[p_pack_off + 1] = p1
            row_sum[row_half] = total

        return s_regs

    @cute.jit
    def sanitize_v_tail(self, basic_params, stage):
        """Clear unread V rows after TMA completes, before either compute group uses PV.

        P=0 cannot suppress NaN padding. Both compute warpgroups clear disjoint
        16-byte chunks of the shared 128x128 V tile, then fence and rendezvous.
        Only the first reverse-walk tile can overlap the runtime KV tail.
        """
        work = basic_params.work
        row_lo = work.kv_len - (work.kv_right - 1) * self.KV_TILE
        if row_lo < self.KV_TILE:
            region = basic_params.sV[stage].base
            tid = cute.arch.thread_idx()[0] - cute.arch.THREADS_PER_WARPGROUP
            participants = 2 * cute.arch.THREADS_PER_WARPGROUP
            zero = cutlass.Vector.from_elements(tuple(self.storage_dtype(0.0) for _ in range(8)), self.storage_dtype)
            for step in cutlass.range_constexpr(self.v_tile_elems // (8 * participants)):
                index = step * participants + tid
                row = (index // 8) % self.KV_TILE
                if row >= row_lo:
                    # SW128 permutes chunks within a row; clearing whole rows
                    # needs no XOR. Each 64-column slab has KV_TILE * 64 elements.
                    offset = (index // (self.KV_TILE * 8)) * self.KV_TILE * 64 + row * 64 + (index % 8) * 8
                    (region.data_ptr() + offset).store(zero, alignment=16)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            warpgroup_barrier_sync(self.bar_v_tail, participants)

    @cute.jit
    def pack_probability_words(self, s_regs: cutlass.Array, p_words: cutlass.Array):
        """Pack the FP32 P that ``online_softmax`` left in ``s_regs`` into the RS words.

        Word ``2*k_frag + row_half`` packs score slots ``4*k_frag + 2*row_half + {0, 1}``. The caller
        runs this only after ``wait_group(0)``: until then ``p_words`` is the A operand of the PV group in flight.
        """
        for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
            for row_half in cutlass.range_constexpr(2):
                slot = k_frag * 4 + row_half * 2
                p_words[2 * k_frag + row_half] = fp32_to_fp16(s_regs[slot], s_regs[slot + 1], dtype=self.storage_dtype).bitcast(cutlass.Float32)

    @cute.jit
    def overlap_first_tile(self, basic_params, mma_params, softmax_params, s_regs, p_words, k_state):
        """INTRA_WG_OVERLAP prologue, KV tile 0: QK(0) waited, its softmax, P(0) packed; no PV yet.

        Tile 0 is masked (MASK_PADDED plus the graph's mask) and has no history; its softmax sets
        alpha to 1, which the first step (or the drain) applies to the zero O.

        :return: ``k_state`` advanced to tile 1; tile 0's state stays the caller's ``v_state``.
        """
        bars, work = basic_params.bars, basic_params.work
        stage = k_state.idx
        kv_seq_idx = (work.kv_right - 1) * self.KV_TILE
        qk_tile = SimpleNamespace(q_desc=mma_params.q_desc, k_desc=mma_params.k_desc + stage * self.k_stage_units)
        bars.mb_tma_k_full[stage].wait(k_state.phase)
        mma_qk(
            qk_tile,
            s_regs,
            ab_dtype=self.storage_dtype,
            c_slots=self.qk_row_slots * 2,
            k_steps=self.HEAD_QK // 16,
            q_slab_rows=self.Q_TILE,
            k_slab_rows=self.KV_TILE,
        )
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_k_empty[stage].arrive()
        self.online_softmax(basic_params, softmax_params, s_regs, kv_seq_idx, active_masks=self.mask_flags | self.kv_tail_mask, is_first_kv_tile=True)
        self.pack_probability_words(s_regs, p_words)
        return advance(k_state, self.KV_STAGES)

    @cute.jit
    def overlap_kv_step(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        p_words: cutlass.Array,
        kv_step: cutlass.Int32,
        k_state,
        v_state,
        active_masks: cutlass.Constexpr,
    ):
        """INTRA_WG_OVERLAP step t = ``kv_step`` >= 1: QK(t) and PV(t-1) in flight together.

        Issue QK(t) into ``s_regs``, correct O by alpha(t-1) while it runs, and issue PV(t-1) from
        ``p_words`` (P(t-1)); ``wait_group(1)`` retires QK(t), so K(t) is released while PV(t-1) still
        runs; tile t's softmax writes only ``s_regs`` and the row state; ``wait_group(0)`` retires PV(t-1),
        V(t-1) is released and P(t) is packed over P(t-1)'s words for the next step (or the drain).
        ``active_masks`` is tile t's: a step runs in the phase of the tile whose softmax it runs.

        In flight, nothing may touch: ``s_regs`` from the QK issue to ``wait_group(1)``; ``output`` and
        ``p_words`` from the PV issue to ``wait_group(0)`` (a write there serializes every WGMMA, ptxas C7513).

        :return: ``(k_state, v_state)`` for step t + 1: tile t + 1's state, then tile t's.
        """
        output = mma_params.o_regs
        bars, work = basic_params.bars, basic_params.work
        k_stage, v_stage = k_state.idx, v_state.idx
        kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
        qk_tile = SimpleNamespace(q_desc=mma_params.q_desc, k_desc=mma_params.k_desc + k_stage * self.k_stage_units)
        pv_tile = SimpleNamespace(v_desc=mma_params.v_desc + v_stage * self.v_stage_units, o_regs=output)
        # P(t-1) in RS word order (word 2*k_frag+row_half), read before anything is issued.
        probability_words = p_words.load(0, self.qk_row_slots).bitcast(cutlass.Uint32)
        bars.mb_tma_k_full[k_stage].wait(k_state.phase)
        mma_qk(
            qk_tile,
            s_regs,
            ab_dtype=self.storage_dtype,
            c_slots=self.qk_row_slots * 2,
            k_steps=self.HEAD_QK // 16,
            q_slab_rows=self.Q_TILE,
            k_slab_rows=self.KV_TILE,
            wg_wait=-1,
        )
        # O *= alpha(t-1) while QK(t) runs. O is not in flight here (PV(t-2) retired at the previous
        # step's wait_group(0)), and mma_pv's fence orders these writes before PV(t-1) reads them.
        rescale_output(output, softmax_params.alpha.load(0, 2))
        # V(t-1) was issued before K(t), so this wait almost always passes at once.
        bars.mb_tma_v_full[v_stage].wait(v_state.phase)
        if cutlass.const_expr(self.dense_kv_lengths):
            if kv_step == 1:
                self.sanitize_v_tail(basic_params, v_stage)
        # Every PV accumulates: O starts at zero (compute_warp_group), so PV(0) needs no first form.
        mma_pv(pv_tile, probability_words, False, ab_dtype=self.storage_dtype, k_steps=self.KV_TILE // 16, wg_wait=-1)
        # QK(t) has retired (groups complete in commit order); PV(t-1) may still run.
        prims.wgmma_wait_group_sync_aligned(1)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_k_empty[k_stage].arrive()
        self.online_softmax(basic_params, softmax_params, s_regs, kv_seq_idx, active_masks=active_masks, is_first_kv_tile=False)
        # PV(t-1) has retired: O, P(t-1) and V(t-1) are free.
        prims.wgmma_wait_group_sync_aligned(0)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_v_empty[v_stage].arrive()
        self.pack_probability_words(s_regs, p_words)
        return advance(k_state, self.KV_STAGES), k_state

    @cute.jit
    def overlap_drain(self, basic_params, mma_params, softmax_params, p_words, v_state):
        """INTRA_WG_OVERLAP drain: O *= alpha(last), then PV(last) from P(last), waited, and V(last) released."""
        bars = basic_params.bars
        stage = v_state.idx
        pv_tile = SimpleNamespace(v_desc=mma_params.v_desc + stage * self.v_stage_units, o_regs=mma_params.o_regs)
        probability_words = p_words.load(0, self.qk_row_slots).bitcast(cutlass.Uint32)
        rescale_output(pv_tile.o_regs, softmax_params.alpha.load(0, 2))
        bars.mb_tma_v_full[stage].wait(v_state.phase)
        if cutlass.const_expr(self.dense_kv_lengths):
            if basic_params.work.iterations == 1:
                self.sanitize_v_tail(basic_params, stage)
        mma_pv(pv_tile, probability_words, False, ab_dtype=self.storage_dtype, k_steps=self.KV_TILE // 16)
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_tma_v_empty[stage].arrive()

    @cute.jit
    def epilogue(self, bars, work, tma_o_desc, sO, output, row_sum_inv, local_tid, w, row_base):
        """Normalize, stage and store compute warpgroup ``w``'s 64 O rows.

        All 128 threads of the warpgroup call this after its last PV, if any, has
        completed; each warpgroup first releases its share of Q EMPTY. ``stmatrix`` stages
        the rows into the warpgroup's own O half, and named barrier ``bar_o_stage_base + w``
        orders that staging before warp 0's elected lane issues the TMA store. A
        warpgroup whose rows all lie past ``q_output_limit`` stores nothing.
        """
        rescale_output(output, row_sum_inv)
        if work.iterations > 0:
            prims.bar_warp_sync(cute.arch.FULL_MASK)
            if prims.elect_sync():
                bars.mb_tma_q_empty.arrive()
        # The O box lands rows in the Q box's order, so each fragment row is its O row.
        words = output.load(0, self.o_fragment_slots).to(self.out_dtype).bitcast(cutlass.Uint32)
        store_fragment(words, sO.base.subview(w * self.wg_tile_elems), local_tid)
        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        # All four staging warps finish before warp 0 issues the TMA store. The branch is
        # warpgroup-uniform, and each arm names its barrier id at compile time.
        if w == 0:
            warpgroup_barrier_sync(self.bar_o_stage_base, cute.arch.THREADS_PER_WARPGROUP)
        else:
            warpgroup_barrier_sync(self.bar_o_stage_base + 1, cute.arch.THREADS_PER_WARPGROUP)
        if local_tid < cute.arch.WARP_SIZE:
            if row_base < work.q_output_limit:
                if prims.elect_sync():
                    tma_store_tile(sO.shifted(w * self.wg_tile_elems), self.tma_slice(tma_o_desc, work.head, row_base, work.output_batch, self.tma_orders[3]))
                    tma_store_commit()
                    tma_store_wait(0)

    @cute.jit
    def compute_warp_group(self, tma_o_desc, lse, scale, sQ, sK, sV, sO, bars, work, w):
        """Run compute warpgroup ``w`` (0 for WG1, 1 for WG2) on query rows ``64*w ..+63``.

        Both compute warpgroups walk the same KV tiles the same number of times, because
        every K and V EMPTY barrier counts both of them: the bounds are the CTA's 128 rows,
        and rows past ``q_len`` stay in the walk with an empty bitmap.
        """
        # The compute warpgroups start at threads 128 and 256, so every helper's
        # warpgroup-local index is the global one modulo the warpgroup.
        local_tid = cute.arch.thread_idx()[0] % cute.arch.THREADS_PER_WARPGROUP
        row_base = work.q_base + w * self.WG_ROWS
        if work.q_base < work.q_output_limit:
            # One m64n96 score fragment per thread: 64 * 96 / 128 = 48 FP32 C slots.
            qk = cutlass.Array(cutlass.Float32, 2 * self.qk_row_slots, alignment=16)
            output = cutlass.Array(cutlass.Float32, self.o_fragment_slots, alignment=16)
            output.store((0.0,) * self.o_fragment_slots)
            # P(t-1)'s RS words, live while QK(t) overwrites the score slots.
            p_words = cutlass.Array(cutlass.Float32, self.qk_row_slots, alignment=16)
            # This warpgroup's 64 rows start 64*w rows into each 128-row Q slab, a whole number
            # of 8-row SW128 atoms.
            q_desc = wgmma_descriptor(sQ.base.subview(w * self.WG_ROWS * self.swizzle_chunk_elems))
            k_desc = wgmma_descriptor(sK.base)
            v_desc = wgmma_descriptor(sV.base, mn_major=True, slab_rows=self.KV_TILE)
            row_sum_inv = cutlass.Array(cutlass.Float32, 2, alignment=8)
            row_sum_inv.store((0.0, 0.0))
            anchor = cutlass.Array(cutlass.Float32, 2, alignment=16)
            sentinel = cutlass.Float32(self.anchor_sentinel)
            anchor.store((sentinel, sentinel))
            partial_sum = cutlass.Array(cutlass.Float32, 2, alignment=16)
            partial_sum.store((0.0, 0.0))
            # The latest softmax's two O-correction factors, applied one tile later (overlap_kv_step,
            # overlap_drain). The first tile writes both halves, so alpha needs no initial store.
            alpha = cutlass.Array(cutlass.Float32, 2, alignment=8)
            scale_log2 = scale * cutlass.Float32(LOG2_E)
            scale_log2_wide = cutlass.Float64(scale) * cutlass.Float64(LOG2_E)
            wide_uniform, wide_limit = cutlass.Boolean(False), cutlass.Float32(0.0)
            if cutlass.const_expr(self.scale_mode == SCALE_POSITIVE):
                # Launch-uniform: decide the scale-only guard once, in setup. The row limit is
                # the smaller of the FP32 overflow bound and 2**24 / |k|: past |anchor * k| =
                # 2**24 one rounding of anchor * k moves the top exponent by more than 1.
                magnitude = cutlass.Float64(cute.math.abs(scale_log2))
                wide_uniform = magnitude > cutlass.Float64(FLT_MAX_F64)
                limit = cutlass.Float32(cutlass.Float64(FLT_MAX_F64) / magnitude)
                if cutlass.Float64(limit) * magnitude > cutlass.Float64(FLT_MAX_F64):
                    limit = (limit.bitcast(cutlass.Uint32) - cutlass.Uint32(1)).bitcast(cutlass.Float32)
                limit = cute.arch.fmin(limit, cutlass.Float32(cutlass.Float64(2.0**24) / magnitude))
                # Anchors up to 2**126 apart cannot overflow their FP32 difference. A row limit past
                # 2**126 needs |k| below 2**-102, so such a launch takes FP64 exponents on every row,
                # and the per-row test below stays one FP32 compare: no FP64 instruction issues on the
                # narrow path, where it would wait behind the other warpgroup's WGMMA.
                wide_uniform = wide_uniform | (limit > cutlass.Float32(2.0**126))
                wide_limit = limit
            # Natural-log scale for finalization, FP32/FP64 log2 scales for EX2, and the
            # launch-uniform guard terms for the per-row magnitude test.
            softmax_params = SimpleNamespace(
                anchor=anchor,
                partial_sum=partial_sum,
                alpha=alpha,
                scale=scale,
                scale_log2=scale_log2,
                scale_log2_wide=scale_log2_wide,
                wide_uniform=wide_uniform,
                wide_limit=wide_limit,
            )
            row_lse = cutlass.Array(cutlass.Float32, 2, alignment=8)
            row_lse.store((-cutlass.Float32.inf, -cutlass.Float32.inf))
            row_sum_inv_values, row_lse_values = row_sum_inv.load(0, 2), row_lse.load(0, 2)
            if work.iterations > 0:
                # Stable references for this unit; mutable contents keep their owners. Keep
                # the context inside this arm, away from control-flow joins.
                basic_params = SimpleNamespace(bars=bars, local_tid=local_tid, work=work, row_base=row_base, sV=sV)
                mma_params = SimpleNamespace(o_regs=output, q_desc=q_desc, k_desc=k_desc, v_desc=v_desc)
                # Reverse KV traversal: first tile, right boundary, interior, left boundary.
                # FULL waits start at phase 0.
                kv_full_state = PipelineState.start(phase=0)
                # Q FULL completes once per CTA (one work tile), so its one wait reads phase 0.
                bars.mb_tma_q_full.wait(cutlass.Int32(0))
                # Overlap: V trails K by one tile (PV(t-1) runs with QK(t)); v_state is tile 0's here.
                v_state = kv_full_state
                kv_full_state = self.overlap_first_tile(basic_params, mma_params, softmax_params, qk, p_words, kv_full_state)
                # Reverse-step endpoints: boundary, fully valid interior, boundary. Rows past a
                # uniform Q length load as TMA zeros, stay row-local and are clipped at the
                # store, so interior tiles skip predicates for them. Per-batch Q lengths own
                # in-bounds rows past q_len, so there an incomplete Q tile keeps every predicate.
                right = cute.math.max(cutlass.Int32(0), work.kv_right)
                left = right - work.iterations
                diagonal = work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else cutlass.Int32(0)
                hi = cute.math.min(right, work.kv_len // self.KV_TILE)
                if cutlass.const_expr(self.mask_flags & MASK_CAUSAL):
                    # The last key must be <= the earliest row's inclusive upper bound.
                    full_columns = cute.math.max(cutlass.Int32(0), work.q_base + diagonal + 1)
                    hi = cute.math.min(hi, full_columns // self.KV_TILE)
                hi = cute.math.max(left, hi)
                lo = cute.math.min(left, hi)
                if cutlass.const_expr(self.dense_q_lengths):
                    if work.q_base + self.Q_TILE > work.q_len:
                        lo = hi
                masked_end = cute.math.min(work.iterations, cute.math.max(cutlass.Int32(1), right - hi))
                unmasked_end = cute.math.min(work.iterations, cute.math.max(masked_end, right - lo))
                # Without causal or per-batch Q lengths only the first tile can be partial (KV tail, masked by
                # overlap_first_tile), so phases 1 and 3 are empty: say so statically, as a constant length would.
                boundary_phases = cutlass.const_expr(not self.runtime_s or (self.mask_flags & MASK_CAUSAL) or self.dense_q_lengths)
                if cutlass.const_expr(not boundary_phases):
                    masked_end, unmasked_end = cutlass.Int32(1), work.iterations
                # Step t issues QK(t) with PV(t-1) and runs tile t's softmax; the drain issues the last PV.
                if cutlass.const_expr(boundary_phases):
                    for kv_step in cutlass.range(1, masked_end, unroll=1):
                        kv_full_state, v_state = self.overlap_kv_step(
                            basic_params,
                            mma_params,
                            softmax_params,
                            qk,
                            p_words,
                            kv_step,
                            kv_full_state,
                            v_state,
                            active_masks=self.mask_flags | self.kv_tail_mask,
                        )
                # Phase 2: remaining fully unmasked iterations.
                for kv_step in cutlass.range(masked_end, unmasked_end, unroll=1):
                    kv_full_state, v_state = self.overlap_kv_step(
                        basic_params, mma_params, softmax_params, qk, p_words, kv_step, kv_full_state, v_state, active_masks=MASK_NONE
                    )
                # Phase 3: the left boundary, or every remaining tile when the Q tile is incomplete.
                if cutlass.const_expr(boundary_phases):
                    for kv_step in cutlass.range(unmasked_end, work.iterations, unroll=1):
                        kv_full_state, v_state = self.overlap_kv_step(
                            basic_params,
                            mma_params,
                            softmax_params,
                            qk,
                            p_words,
                            kv_step,
                            kv_full_state,
                            v_state,
                            active_masks=self.mask_flags | self.kv_tail_mask,
                        )
                self.overlap_drain(basic_params, mma_params, softmax_params, p_words, v_state)
                # Finalization with KV work: normalize both rows. Keep it in the live-KV arm,
                # as the D512 template does.
                for row_half in cutlass.range_constexpr(2):
                    total = quad_reduce(softmax_params.partial_sum[row_half], "sum")
                    inv, value = normalize_row(softmax_params.anchor[row_half], softmax_params.scale, softmax_params.scale_log2, total, self.scale_mode)
                    row_sum_inv[row_half], row_lse[row_half] = inv, value
                row_sum_inv_values, row_lse_values = row_sum_inv.load(0, 2), row_lse.load(0, 2)
            # Stores: Stats rows, then this warpgroup's O rows through the epilogue.
            if cutlass.const_expr(lse is not None):
                # Explicit Int64 strides, every index promoted before its multiply (SDPA Rule
                # S7): one batch origin, then the head and token terms.
                if local_tid % 4 == 0:
                    for row_half in cutlass.range_constexpr(2):
                        token = row_base + owned_row(local_tid, row_half)
                        if token < work.q_output_limit:
                            origin = cutlass.Int64(work.output_batch) * cutlass.Int64(lse.stride[0])
                            lse_out = row_lse_values[row_half]
                            if cutlass.const_expr(self.stats_log2):
                                lse_out = lse_out * cutlass.Float32(LOG2_E)
                            lse.iterator[
                                origin + cutlass.Int64(work.head) * cutlass.Int64(lse.stride[1]) + cutlass.Int64(token) * cutlass.Int64(lse.stride[2])
                            ] = lse_out
            self.epilogue(bars, work, tma_o_desc, sO, output, row_sum_inv_values, local_tid, w, row_base)

    @cute.jit
    def _run_unit(
        self, tma_q_desc, tma_k_desc, tma_v_desc, tma_o_desc, lse, scale, s_q, s_kv, seq_q_lens, seq_kv_lens, sQ, sK, sV, sO, bars, wg, tile, head, batch
    ):
        """Resolve one (Q tile, head, batch) work tile and run this thread's role on it.

        ``wg`` selects the role -- WG0 load, WG1 and WG2 compute -- and each role sets its
        own register budget first. Nothing persists across units: every pipeline state
        starts from its own phase.
        """
        q_base = tile * self.Q_TILE
        q_len, kv_len = s_q, s_kv
        # Read lengths on device for this batch, including after graph replay.
        # Keep the same envelope clamps as the general Hopper implementation.
        if cutlass.const_expr(self.dense_q_lengths):
            q_len = cute.math.min(cute.math.max(cutlass.Int32(cutlass.make_array_view(seq_q_lens)[batch]), cutlass.Int32(0)), s_q)
        if cutlass.const_expr(self.dense_kv_lengths):
            kv_len = cute.math.min(cute.math.max(cutlass.Int32(cutlass.make_array_view(seq_kv_lens)[batch]), cutlass.Int32(0)), s_kv)
        # The reverse KV loop visits tiles [0, right). right is clipped by the KV length and,
        # under causal, by the diagonal of the CTA's last row.
        bounds = compute_kv_loop_bounds(q_base, q_len, kv_len, 0, self.mask_flags, self.KV_TILE, self.Q_TILE, bottom_right=self.kv_loop_bottom_right)
        iterations = cute.math.max(cutlass.Int32(0), bounds.right)
        if cutlass.const_expr(self.runtime_s and self.square and not (self.dense_q_lengths or self.dense_kv_lengths)):
            # A launched tile of a square plan has a row r < S_kv, so its KV range holds at least one tile.
            iterations = cute.math.max(cutlass.Int32(1), bounds.right)
        if cutlass.const_expr(self.dense_q_lengths):
            # All roles skip the same empty work. Compute still owns the declared
            # output rows and writes O=0 / Stats=-inf without waiting on Q or KV.
            if q_base >= q_len:
                iterations = cutlass.Int32(0)
        kv_right = iterations
        output_batch = batch
        if cutlass.const_expr(self.split_kv > 1):
            # Contiguous chunks of the clipped interval, split 0 at the right end.
            split = cute.arch.block_idx()[2]
            span = (iterations + self.split_kv - 1) // self.split_kv
            skip = cute.math.min(split * span, iterations)
            kv_right = kv_right - skip
            iterations = cute.math.min(span, iterations - skip)
            output_batch = batch + split * self.b
        work = SimpleNamespace(
            batch=batch,
            output_batch=output_batch,
            head=head,
            kv_head=head // self.qh_per_kh,
            q_base=q_base,
            q_len=q_len,
            kv_len=kv_len,
            q_output_limit=s_q,
            iterations=iterations,
            kv_right=kv_right,
        )
        if wg == 0:
            prims.setmaxregister(self.REG_BUDGETS[0], prims.SetMaxRegisterAction.DECREASE)
            self.tmaldg_warp_group(sQ, sK, sV, bars, tma_q_desc, tma_k_desc, tma_v_desc, work)
        else:
            prims.setmaxregister(self.REG_BUDGETS[1], prims.SetMaxRegisterAction.INCREASE)
            self.compute_warp_group(tma_o_desc, lse, scale, sQ, sK, sV, sO, bars, work, wg - 1)

    @cute.kernel
    def kernel(
        self,
        tma_q_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_k_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_v_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_o_desc: cutlass.GridConstant[cuda.TensorMap],
        lse,
        scale: cutlass.Float32,
        s_q: cutlass.Int32,
        s_kv: cutlass.Int32,
        seq_q_lens,
        seq_kv_lens,
        lpt_l2=None,
    ):
        """Run one work tile per CTA: allocate, decode, then run the three roles.

        Warp 0's elected lane initializes every barrier, and the default CTA barrier (id 0)
        publishes them before any role runs.
        """
        # One typed Array per region. The tiles align to 1024 B, one SW128 swizzle atom (8
        # rows x 128 B) and what every WGMMA descriptor assumes; each mbarrier array to 16 B,
        # with a ring's stages 8 B apart.
        sQ_raw = cutlass.Array(self.storage_dtype, self.q_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        sK_raw = cutlass.Array(self.storage_dtype, self.KV_STAGES * self.k_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        sV_raw = cutlass.Array(self.storage_dtype, self.KV_STAGES * self.v_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        sO_raw = cutlass.Array(self.storage_dtype, self.o_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        bars = Bars(
            mb_tma_q_full=MBarrier(
                cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem),
                stages=1,
                init_count=1,
                producer=Producer.TMA_LOAD,
            ),
            mb_tma_q_empty=MBarrier(
                cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem),
                stages=1,
                init_count=2 * cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_tma_k_full=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=1,
                producer=Producer.TMA_LOAD,
            ),
            mb_tma_k_empty=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=2 * cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_tma_v_full=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=1,
                producer=Producer.TMA_LOAD,
            ),
            mb_tma_v_empty=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=2 * cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
        )
        # The TMA views, built once. Only their TMA fields are consumed: SmemTile.desc()
        # builds a tcgen05 descriptor, so the Hopper descriptors come from the raw Arrays
        # (compute_warp_group). O is indexed by warpgroup half, K and V by ring stage.
        sQ = SmemTile(
            base=sQ_raw,
            elems_per_stage=self.q_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.qk_swizzle_chunks,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.q_slab_elems,
        )
        sK = SmemTile(
            base=sK_raw,
            elems_per_stage=self.k_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.qk_swizzle_chunks,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.kv_slab_elems,
            stages=self.KV_STAGES,
        )
        sV = SmemTile(
            base=sV_raw,
            elems_per_stage=self.v_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.vo_swizzle_chunks,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.kv_slab_elems,
            stages=self.KV_STAGES,
        )
        sO = SmemTile(
            base=sO_raw,
            elems_per_stage=self.wg_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.vo_swizzle_chunks,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.o_slab_elems,
        )
        if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 0:
            if prims.elect_sync():
                bars.mb_tma_q_full.init()
                bars.mb_tma_q_empty.init()
                for stage in cutlass.range_constexpr(self.KV_STAGES):
                    bars.mb_tma_k_full[stage].init()
                    bars.mb_tma_k_empty[stage].init()
                    bars.mb_tma_v_full[stage].init()
                    bars.mb_tma_v_empty[stage].init()
        prims.fence_mbarrier_init()
        prims.barrier_cta_sync()
        # One (Q tile, head, batch) work tile per CTA; the LPT policies unflatten the single
        # grid axis they launch.
        tile, head, batch = cute.arch.block_idx()
        if cutlass.const_expr(not self.runtime_s):
            s_q, s_kv = cutlass.Int32(self.s_q), cutlass.Int32(self.s_kv)
        # Facts the key carries let the length arithmetic fold: a square plan's diagonal offset is 0, and a whole-tile
        # Q length divides by the tile exactly.
        if cutlass.const_expr(self.square):
            s_kv = s_q
        if cutlass.const_expr(self.q_rows_full):
            s_q = cute.assume(s_q, divby=self.Q_TILE)
            if cutlass.const_expr(self.square):
                s_kv = s_q
        q_tiles = (s_q + self.Q_TILE - 1) // self.Q_TILE
        if cutlass.const_expr(self.sched_policy == SCHED_LPT_L2 and not self.runtime_s):
            row_bytes = (self.HEAD_QK + self.HEAD_V) * self.storage_dtype.bytes
            l2_bytes = lpt_l2_pow2_bytes(self.s_kv, row_bytes, SCHED_L2_BUDGET_BYTES)
            tile, head, batch = lpt_l2_tile_coords(tile, cutlass.Int32(self.heads), cutlass.Int32(self.b), q_tiles, self.qh_per_kh, s_kv, row_bytes, l2_bytes)
        elif cutlass.const_expr(self.sched_policy == SCHED_LPT_L2):
            tile, head, batch = lpt_l2_launch_coords(tile, cutlass.Int32(self.heads), cutlass.Int32(self.b), q_tiles, self.qh_per_kh, lpt_l2)
        elif cutlass.const_expr(self.sched_policy != SCHED_NATURAL):
            tile, head, batch = lpt_tile_coords(tile, cutlass.Int32(self.heads), cutlass.Int32(self.b), q_tiles)
        elif cutlass.const_expr(self.split_kv > 1):
            batch = tile // (q_tiles * self.heads)
            head = tile // q_tiles % self.heads
            tile = tile % q_tiles
        wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) // cute.arch.WARPS_PER_WARPGROUP
        self._run_unit(
            tma_q_desc, tma_k_desc, tma_v_desc, tma_o_desc, lse, scale, s_q, s_kv, seq_q_lens, seq_kv_lens, sQ, sK, sV, sO, bars, wg, tile, head, batch
        )

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        o: cute.Tensor,
        lse: Optional[cute.Tensor],
        sinks: Optional[cute.Tensor],
        seq_q_lens: cute.Tensor,
        seq_kv_lens: cute.Tensor,
        scale: cutlass.Float32,
        thd_max_sq: cutlass.Int32,
        thd_q_lens: Optional[cute.Tensor],
        thd_kv_lens: Optional[cute.Tensor],
        thd_lens_form: Optional[cutlass.Int32],
        thd_ro_q: Optional[cute.Tensor],
        thd_ro_k: Optional[cute.Tensor],
        thd_ro_v: Optional[cute.Tensor],
        thd_ro_o: Optional[cute.Tensor],
        thd_ro_lse: Optional[cute.Tensor],
        stream: cuda_driver.CUstream,
    ) -> None:
        """Build the port maps and launch the kernel.

        Only the compiled pointer host calls this internal view-building entry, with the
        D512 template's argument list; the shared prepared binder validates runtime buffers
        before launch. Declared per-batch Q/KV lengths are read by the device kernel.
        ``sinks`` and the THD arguments (lengths and the ``thd_ro_q`` .. ``thd_ro_lse`` ragged
        offsets) are unread: a D192/V128 specialization declares none of them.

        :param q: Query tensor ``(B, H_q, S_q, 192)`` over the caller's strides.
        :param k: Key tensor ``(B, H_kv, S_kv, 192)``.
        :param v: Value tensor ``(B, H_kv, S_kv, 128)``.
        :param o: Output tensor ``(B, H_q, S_q, 128)``, written in place.
        :param lse: FP32 Stats ``(B, H_q, S_q)``: the natural-log LSE, or base 2 under
            ``stats_log2``. ``None`` removes the Stats store at compile time.
        :param scale: The host softmax scale in natural units; the kernel folds ``log2(e)``
            itself. Its sign must match ``scale_mode``.
        :param stream: CUDA stream of the launch.
        """

        def port_tma_desc(tensor, rows, stride_order):
            return cuda.create_tensor_map_tiled_from_view(
                tensor, box_dims=(1, 1, rows, self.swizzle_chunk_elems), stride_order=stride_order, swizzle=self.tma_swizzle
            )

        tma_q_desc, tma_k_desc, tma_v_desc, tma_o_desc = (
            port_tma_desc(q, self.Q_TILE, self.tma_orders[0]),
            port_tma_desc(k, self.KV_TILE, self.tma_orders[1]),
            port_tma_desc(v, self.KV_TILE, self.tma_orders[2]),
            port_tma_desc(o, self.WG_ROWS, self.tma_orders[3]),
        )
        # S_q and S_kv are the views' runtime extents, so one artifact serves every length of its key.
        s_q, s_kv = cutlass.Int32(q.shape[2]), cutlass.Int32(k.shape[2])
        if cutlass.const_expr(not self.runtime_s):
            s_q, s_kv = cutlass.Int32(self.s_q), cutlass.Int32(self.s_kv)
        q_tiles = (s_q + self.Q_TILE - 1) // self.Q_TILE
        # The LPT policies launch the same tiles on one axis, which kernel unflattens.
        grid = (q_tiles, cutlass.Int32(self.heads), cutlass.Int32(self.b))
        # A split launches every unit of split 0 before split 1 on grid z.
        if cutlass.const_expr(self.sched_policy != SCHED_NATURAL or self.split_kv > 1):
            grid = (q_tiles * cutlass.Int32(self.heads * self.b), cutlass.Int32(1), cutlass.Int32(self.split_kv))
        # LPT_L2 blocks a power of two of whole KV groups (one KV head and the query heads reading it) within the L2
        # budget; the host decodes that blocking once per launch and the kernel only divides by it.
        lpt_l2 = None
        if cutlass.const_expr(self.sched_policy == SCHED_LPT_L2 and self.runtime_s):
            row_bytes = (self.HEAD_QK + self.HEAD_V) * self.storage_dtype.bytes
            lpt_l2 = lpt_l2_launch(cutlass.Int32(self.heads), cutlass.Int32(self.b), q_tiles, self.qh_per_kh, s_kv, row_bytes, SCHED_L2_BUDGET_BYTES)
        if cutlass.const_expr(sinks is not None):
            raise ValueError("prefill_d192x128_f16_sm90: a D192/V128 specialization binds no sinks")
        # The declared problem sizes the grid, the KV-head addressing and the Stats store, so
        # each operand must carry it.
        ports = (("Q", q, self.h_q, self.s_q), ("K", k, self.h_kv, self.s_kv), ("V", v, self.h_kv, self.s_kv), ("O", o, self.h_q, self.s_q))
        if cutlass.const_expr(lse is not None):
            ports = (*ports, ("LSE", lse, self.h_q, self.s_q))
        for name, tensor, heads, tokens in ports:
            declared = (self.b * (self.split_kv if name in ("O", "LSE") else 1), heads, tokens)
            if cutlass.const_expr(any(isinstance(extent, int) and extent != size for extent, size in zip(tensor.shape, declared))):
                raise ValueError(f"prefill_d192x128_f16_sm90: {name} shape {tuple(tensor.shape)} disagrees with the declared (B, H, S) = {declared}")
        # min_blocks_per_mp=1 emits .minnctapersm 1, which keeps the setmaxnreg split live
        # (python/cudnn/AGENTS.md: without it ptxas may drop every setmaxnreg silently).
        q_lengths = seq_q_lens if cutlass.const_expr(self.dense_q_lengths) else None
        kv_lengths = seq_kv_lens if cutlass.const_expr(self.dense_kv_lengths) else None
        self.kernel(
            tma_q_desc,
            tma_k_desc,
            tma_v_desc,
            tma_o_desc,
            lse,
            scale,
            s_q,
            s_kv,
            q_lengths,
            kv_lengths,
            lpt_l2,
        ).launch(grid=grid, block=(self.threads_per_cta, 1, 1), stream=stream, min_blocks_per_mp=1)


def compile(  # noqa: A001
    b: int,
    h_q: int,
    h_kv: int,
    s_q: int,
    s_kv: int,
    q_stride: tuple[int, int, int, int],
    k_stride: tuple[int, int, int, int],
    v_stride: tuple[int, int, int, int],
    o_stride: tuple[int, int, int, int],
    lse_stride: Optional[tuple[int, int, int]] = None,
    *,
    target: str = "sm_90a",
    d_qk: int = 192,
    d_v: int = 128,
    persistent_ctas: int = 0,
) -> Callable:
    """Compile one declared problem at plan build time.

    The D512 template's signature: ``(b, h_q, h_kv, s_q, s_kv)`` is the declared problem
    that sizes the grid, ``q_stride`` .. ``o_stride`` each port's element strides in
    ``(B, H, S, D)`` mode order and ``lse_stride`` the ``(B, H_q, S_q)`` Stats strides of a
    ``has_lse`` template. The result exposes the positional pointer ABI in
    ``prepared_host.host``. ``d_qk``/``d_v`` must be the flavor's 192/128; this front coerces
    them to plain ints, because ``template_key`` refuses a non-plain argument.
    ``persistent_ctas`` exists for the shared signature and must be 0: this body is not persistent.
    """
    if (d_qk, d_v) != D192_128_FLAVOR:
        raise ValueError(f"prefill_d192x128_f16_sm90: serves D_QK = 192, D_V = 128 exactly; got D_QK={d_qk}/D_V={d_v}")
    if isinstance(persistent_ctas, bool) or int(persistent_ctas) != 0:
        raise ValueError(f"prefill_d192x128_f16_sm90: this body is not persistent; persistent_ctas must be 0, got {persistent_ctas!r}")
    return _compile(
        b,
        h_q,
        h_kv,
        s_q,
        s_kv,
        q_stride,
        k_stride,
        v_stride,
        o_stride,
        lse_stride,
        target=target,
        d_qk=int(d_qk),
        d_v=int(d_v),
        persistent_ctas=0,
    )


# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
def _compile(b, h_q, h_kv, s_q, s_kv, q_stride, k_stride, v_stride, o_stride, lse_stride, *, target, d_qk, d_v, persistent_ctas):
    """Build the compiled launcher for :func:`compile`.

    ``compiled_cache`` persists it across processes. A causal artifact reads S_q and S_kv at launch, so its key names only
    whether S_q is whole Q tiles and each port's stride order; a non-causal one keeps both in the key (``runtime_s``).
    """
    kernel = SM90FusedMultiHeadAttentionForward(
        (b, h_q, h_kv, s_q, s_kv),
        in_dtype=STORAGE_DTYPE,
        out_dtype=STORAGE_DTYPE,
        is_causal=PARAMS.causal,
        sched_policy=PARAMS.sched_policy,
        # config_sm90 spells the alignment a causal graph implies as None (validate_params).
        bottom_right=PARAMS.causal if PARAMS.bottom_right is None else PARAMS.bottom_right,
        qh_per_kh=PARAMS.qh_per_kh,
        scale_mode=PARAMS.scale_mode,
        stats_log2=PARAMS.stats_log2,
        seq_q_lens_present=PARAMS.seq_q_lens_present,
        seq_kv_lens_present=PARAMS.seq_kv_lens_present,
        split_kv=PARAMS.split_kv,
    )

    # Axis order is plan metadata, shared by descriptor construction and kernel
    # coordinates: D first, then the other modes by stride. Physical strides are Int64
    # runtime leaves in the pointer host.
    def order(stride, shape):
        return (3, *sorted(range(3), key=lambda mode: (stride[mode], shape[mode], mode)))

    kernel.tma_orders = tuple(
        order(stride, shape)
        for stride, shape in ((q_stride, (b, h_q, s_q)), (k_stride, (b, h_kv, s_kv)), (v_stride, (b, h_kv, s_kv)), (o_stride, (b, h_q, s_q)))
    )
    traced = dict(
        b=b,
        h_q=h_q,
        h_kv=h_kv,
        q_rows_full=kernel.q_rows_full,
        square=kernel.square,
        kv_tail_mask=kernel.kv_tail_mask,
        s=None if kernel.runtime_s else (s_q, s_kv),
        tma_orders=kernel.tma_orders,
        target=target,
        d_qk=d_qk,
        d_v=d_v,
        persistent_ctas=persistent_ctas,
    )
    _cache_key = _template_key(globals(), traced, "compile")
    return compile_host(kernel, STORAGE_DTYPE, d_qk, d_v, PARAMS.has_lse, False, _cache_key, target)


SM90FusedMultiHeadAttentionForward.kernel.set_name_prefix("cudnn_sdpa_fwd_sm90_d192x128_multi_q")
