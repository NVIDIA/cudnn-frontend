# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
A fused multi-head attention (FMHA) FP16/BF16 kernel for D=256 heads on the
NVIDIA Blackwell SM120 family (SM120 and SM121) using TMA K/V loads.

This is the D=256 variant of ``sm120/f16_general/kernel.py``: the same fused Q*K^T,
softmax, and softmax(Q*K^T)*V pipeline on SM80-era ``mma.sync.aligned.m16n8k16``
tensor cores, with (256, 256) head tiles. To fit the larger Q, S, and O working
set in registers, it keeps half of the Q tile in shared memory and gives every
warp the full register budget.

The kernel implements key optimizations including:
- All warps compute. Elected lanes issue K/V TMA loads.
- Half of each warp's Q tile lives in registers, the other half in shared memory
  and is reloaded once per KV tile
- Lazy O rescale: the running row max only moves when a tile raises it by more
  than ``RESCALE_THRESHOLD``, so most KV tiles skip the O correction
- Online softmax fused into the main loop, with per-lane registers and intra-warp
  threadquad shuffles for max/sum reductions across the 4 lanes that share a Q-row
- In-register quad transpose for 16-byte output stores
- MHA, GQA, and MQA head mapping
- Top-left or bottom-right causal masks, sliding windows, and per-batch lengths
- Per-row natural-log LSE (softmax stats) output
- Optional per-Q-head attention-sink logits folded into the softmax denominator
- THD (ragged / packed variable-length) batches via cu_seqlens token offsets,
  with no per-sequence descriptors: Q/O use direct addressing and K/V bias a
  single TMA descriptor's seq coordinate

Constraints:
- Supported input dtypes: Float16 and BFloat16, output dtype must match input dtype
- Head tiles are (256, 256): runtime head dimensions 241..256 in multiples of 8
  (TMA 16-byte global-stride rule); TMA zero-fills the pad columns
- Q heads must be divisible by the number of K/V heads
- Q/K/V/O use compact BSHD storage
- Supported CTA (Q, KV) tiles are (128, 64) and (64, 64): a 128-wide KV tile does
  not fit in SMEM at these head tiles
- K/V pipeline and Q storage must fit within the target SM120 SMEM
  capacity
"""

from cudnn.frost.compiled_cache import template_key as _template_key
from functools import lru_cache, partial
from types import SimpleNamespace
from typing import Callable, Optional, Type

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.experimental.cuda as cuda
import cutlass.cute as cute

from cutlass.experimental import primitives as prims
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_FP16
from cudnn.frost.tile_dsl.scheduler import (
    SCHED_LPT_L2,
    SCHED_NATURAL,
    lpt_tile_coords,
    lpt_l2_tile_coords,
)
from cudnn.frost.tile_dsl.mma import mma_m16n8k16_f32
from cudnn.frost.tile_dsl.swizzle import swizzle_xor
from cudnn.sdpa.fwd.kernels.thd_helpers import (
    build_thd_meta_kernel,
    sanitize_v_tail,
    thd_claim_next,
    THD_BATCH_OF_WORK_META_WORDS,
    THD_WORK_META_WORDS,
    thd_decode_unit_prefix,
    THD_SETUP_THREADS,
)
from cudnn.sdpa.fwd.kernels.sm120._common import (
    device_scale_terms,
    thd_row_origin,
    SCHED_L2_BUDGET_BYTES,
    ceil_div,
    nvvm_threadquad_reduction_max,
    nvvm_threadquad_reduction_sum,
    pack_to_i32,
)
from cudnn.sdpa.fwd.config_sm100 import rescale_threshold
from cudnn.sdpa.fwd.config_sm120 import (
    D256_FLAVOR,
    HEAD_TILE_GRANULE,
    SEQ_KV_TILES as _SEQ_KV_TILES,
    SEQ_Q_TILES as _SEQ_Q_TILES,
    TemplateParams,
    pick_flavor,
    validate_params,
)

from cudnn.sdpa.fwd.kernels.sm120.prepared_host import (
    host as _dense_host,
    paged_host as _paged_host,
    thd_split_host as _dense_host_thd_split,
    thd_split_paged_host as _paged_host_thd_split,
    compile_host as _compile_prepared_host,
)
from cudnn.sdpa.fwd.kernels.sm120.d256_f16_all_compute import contract as _implementation_contract

TEMPLATE_NAME = _implementation_contract.TEMPLATE_NAME

# The FROST loader injects one immutable specialization before executing this
# module. A direct import uses the dense FP16 defaults.

# Every template masks the rightmost KV tile, independently of padding flags.
PREPARED_KV_TAIL_NATIVE = True

PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())
validate_params(PARAMS, allow_paged=True, allow_paged_thd=True, allow_thd_split=True)
_host = _paged_host if PARAMS.page_size else _dense_host
_host_thd_split = _paged_host_thd_split if PARAMS.page_size else _dense_host_thd_split

STORAGE_DTYPE = {DTYPE_FP16: cutlass.Float16, DTYPE_BF16: cutlass.BFloat16}[PARAMS.dtype_qkv]

# THD only: pull units from a device-side counter over a machine-sized grid
# instead of launching the plan-time envelope as a padded rectangle. The
# envelope scales with the DECLARED S_q, so on ragged batches most of that
# rectangle is tiles no sequence owns.
#
# This is what made the K/V consumer barriers have to balance per unit (see the
# drain in _run_unit): a CTA here runs the tile range of several units in turn.
THD_PERSISTENT = True


def round_up_head_tile(d: int) -> int:
    """Round a head dim up to the head-tile granule — the ENVELOPE head tile."""
    return ceil_div(d, HEAD_TILE_GRANULE) * HEAD_TILE_GRANULE


fmul2 = partial(prims.mul_packed_f32x2, ftz=False, rnd=prims.FPRoundingMode.RN)
fma2 = partial(prims.fma_packed_f32x2, ftz=False, rnd=prims.FPRoundingMode.RN)


# ---------------------------------------------------------------------------
# Main kernel class
# ---------------------------------------------------------------------------


class SM120FusedMultiHeadAttentionForward:
    """Configure and launch the SM120/SM121 FP16/BF16 FMHA prefill kernel."""

    SEQ_Q_TILES = _SEQ_Q_TILES
    SEQ_KV_TILES = _SEQ_KV_TILES
    SUPPORTED_HEAD_TILES = (256,)
    MMA_TILER = (16, 8, 16)  # mma.sync.aligned.m16n8k16
    # Lazy rescale: a tile max at most this far (log2 units of the scaled scores)
    # above the running row max is not adopted, so the O correction stays 1.0.
    RESCALE_THRESHOLD = rescale_threshold(PARAMS.dtype_qkv)

    @staticmethod
    def is_layout_supported(
        shape: tuple[int, ...],
        stride: tuple[int, ...],
    ) -> bool:
        """Return whether a BSHD tensor uses storage the kernel can address.

        The head dim must be innermost-contiguous, and the head/seq strides
        must be 16-byte multiples (x8 elements at 2 bytes/elem — the TMA
        interior-stride and vectorized-access granularity) covering the dims
        below them (compact or padded; sub-dense would alias). The compact
        layout is the special case with equality everywhere; a padded seq
        stride is e.g. a THD K/V view of a kv-interleaved [T, 2, H, D]
        buffer (token stride 2*h*d).
        """

        if len(shape) != 4 or len(stride) != 4:
            return False
        batch, sequence, heads, head_dim = shape
        if stride[3] != 1:
            return False
        if stride[2] % 8 != 0 or stride[2] < head_dim:
            return False
        if stride[1] % 8 != 0 or stride[1] < heads * stride[2]:
            return False
        if batch != 1 and stride[0] < sequence * stride[1]:
            return False
        return True

    def __init__(
        self,
        in_dtype: Type[cutlass.Numeric] = cutlass.Float16,
        out_dtype: Type[cutlass.Numeric] = cutlass.Float16,
        is_causal: bool = False,
        sched_policy: int = SCHED_NATURAL,
        bottom_right: bool = False,
        window_size_left: int | None = None,
        window_size_right: int | None = None,
        seq_q_lens_present: bool = False,
        seq_kv_lens_present: bool = False,
        has_sink: bool = False,
        thd_varlen: bool = False,
        split_kv: int = 1,
        thd_batch: int = 1,
        thd_lse_head_major: bool = False,
        thd_lse_padded: bool = False,
        head_tile_qk: int = 128,
        head_tile_v: int = 128,
        kv_tile: int = SEQ_KV_TILES[0],
        q_tile: int = SEQ_Q_TILES[0],
        pack_gqa: bool = False,
        qh_per_kh: int = 1,
        stats_log2: bool = False,
        page_size: int = 0,
    ):
        """Initialize the FMHA prefill kernel configuration.

        :param in_dtype: Q/K/V element type (Float16 or BFloat16).
        :param out_dtype: O element type. Must match ``in_dtype``.
        :param is_causal: Apply an upper causal bound to QK.
        :param bottom_right: Shift the causal diagonal by ``Skv - Sq``.
        :param window_size_left: Inclusive left-window offset, or ``None``.
        :param window_size_right: Widen the causal diagonal to the right by
            this many columns (inclusive; 0 = plain causal). Only meaningful
            with ``is_causal`` — ``compile()`` maps the band model's
            ``window_right`` to ``is_causal=(window_right is not None)`` plus
            this offset.
        :param seq_q_lens_present: Read per-batch query lengths at runtime.
        :param seq_kv_lens_present: Read per-batch key/value lengths at runtime.
        :param has_sink: Fold the per-Q-head sink logit from the ``sinks``
            tensor into the softmax denominator (unsplit; a split writes
            sink-free partials and the combine folds it once); when
            ``False`` the ``sinks`` argument is an unused dummy.
        :param thd_varlen: THD (ragged) mode — Q/K/V/O and LSE are fully
            packed batch-1 views, ``seq_kv_lens`` is the
            ``[seq_kv(B) | cu_q(B+1) | cu_k(B+1)]`` metadata tensor, and the
            grid covers ``ceil(thd_max_sq / tile_tokens)`` tiles per sequence.
        :param thd_batch: THD only: the real sequence count B.
        :param thd_lse_head_major: THD only: the packed LSE is head-major
            ``(H, head_stride)`` (FlashAttention's ``softmax_lse`` layout; tokens
            contiguous within a head, ``head_stride >= T``) instead of the default
            token-major ``(T, H)``.
        :param head_tile_qk: Q/K head TILE (the QK^T contraction width): 256,
            the one tile this kernel is built for. Runtime head dims may be any
            multiple of 8 that rounds up to it (248 or 256) — the TMA
            descriptors keep the actual extents and zero-fill the pad columns
            (the head-dim ENVELOPE).
        :param head_tile_v: V/O head TILE (the P@V output width). Same
            constraint as ``head_tile_qk``.
        :param q_tile: Query sequence tile size.
        :param kv_tile: Key/value sequence tile size.
        :param pack_gqa: Enable PackGQA: each Q tile holds ``q_tile // qh_per_kh``
            whole tokens x qh_per_kh query heads sharing one KV head, token-major
            (row r ↔ token ``r // G``, head ``r % G``); rows past
            ``(q_tile // G) * G`` are dead (zero Q, never stored).
        :param qh_per_kh: The graph's GQA ratio ``h_q // h_kv``; at most
            ``q_tile`` when ``pack_gqa`` is enabled, and validated against
            the runtime Q/K head extents at ``__call__``.
        :param page_size: Rows per K/V page; 0 reads dense K/V. Paged tiles
            load as stacked page-row boxes through the block tables.
        """

        if out_dtype != in_dtype:
            raise ValueError("out_dtype must match in_dtype")
        if qh_per_kh < 1:
            raise ValueError(f"qh_per_kh ({qh_per_kh}) must be >= 1")
        if pack_gqa and qh_per_kh > q_tile:
            raise ValueError(f"qh_per_kh ({qh_per_kh}) must not exceed q_tile ({q_tile}) when pack_gqa is enabled")
        if thd_varlen and thd_batch < 1:
            raise ValueError("thd_varlen requires thd_batch >= 1")
        self.in_dtype = in_dtype
        self.out_dtype = in_dtype
        self.is_causal = is_causal
        self.sched_policy = sched_policy
        self.bottom_right = bottom_right
        self.window_size_left = window_size_left
        # Band model: a right bound implies the causal upper limit (compile()
        # maps window_right -> is_causal), so the masking sites key off
        # is_causal and add the (compile-time) widening. 0 = plain causal.
        self.window_right = window_size_right if window_size_right is not None else 0
        self.seq_q_lens_present = seq_q_lens_present
        self.seq_kv_lens_present = seq_kv_lens_present
        self.has_sink = has_sink
        self.stats_log2 = stats_log2
        self.thd_varlen = thd_varlen
        self.thd_batch = thd_batch
        self.thd_lse_head_major = thd_lse_head_major
        self.thd_lse_padded = thd_lse_padded  # THD Stats without ragged offsets: per-batch (B, H, s_max) rows

        self.head_tile_qk = head_tile_qk
        self.head_tile_v = head_tile_v
        self.q_tile = q_tile
        self.kv_tile = kv_tile
        self.pack_gqa = pack_gqa
        self.qh_per_kh = qh_per_kh
        # A packed tile holds q_tile // G whole tokens; when G does not divide
        # the tile, its rows past that many tokens x G are dead: zero Q, never
        # stored (G = 6 at 64 rows: 10 tokens, 60 live rows).
        self.tile_tokens = q_tile // qh_per_kh if pack_gqa else q_tile
        self.live_rows = self.tile_tokens * qh_per_kh if pack_gqa else q_tile
        self.dead_rows = self.live_rows != q_tile
        # The diagonal can straddle one more KV tile when translated
        # (bottom-right or a right band) or when Q tiles start off the KV grid.
        self.diag_shifted = bottom_right or self.window_right > 0 or (self.tile_tokens % kv_tile != 0 and kv_tile % self.tile_tokens != 0)
        # KV split: SPLIT_KV CTAs per (q_tile, batch, head), each covering a
        # contiguous slice of that tile's KV-tile range.  1 = off (folds away).
        self.split_kv = split_kv
        self.thd_split = thd_varlen and split_kv > 1
        # Paged K/V: a KV tile is a stack of page-row boxes, each a multiple of 8 rows, so the stack lands exactly as
        # one tall box under the 128B swizzle.
        self.page_size = page_size
        self.page_box_rows = min(page_size, kv_tile) if page_size else kv_tile
        self.page_boxes = kv_tile // self.page_box_rows
        if page_size and (self.page_box_rows % 8 or kv_tile % self.page_box_rows or (page_size > kv_tile and page_size % kv_tile)):
            raise ValueError(f"SM120 D256 paged KV: page_size {page_size} must be a multiple of 8 dividing {kv_tile}, or a multiple of it")
        if page_size and split_kv != 1 and not thd_varlen:
            raise ValueError("SM120 D256 paged KV splits only under THD queries")

        # Let warp 1 issue paged V refills while warp 0 owns K. Prefetch
        # page IDs before the consumed barrier for a single box, a shifted
        # diagonal or a left window. With multiple boxes and an unshifted
        # full-context mask, keeping the IDs live across the barrier can
        # spill the softmax row sums. Walk one box at a time in that case.
        self.split_page_refills = self.page_size > 0
        self.eager_page_prefetch = self.page_size > 0 and (self.page_boxes == 1 or self.diag_shifted or window_size_left is not None)

        # Warp roles
        if self.q_tile == 128:
            self.compute_warp_ids = (0, 1, 2, 3, 4, 5, 6, 7)
            self.num_warps = 8
        else:
            self.compute_warp_ids = (0, 1, 2, 3)
            self.num_warps = 4
        self.num_compute_warps = len(self.compute_warp_ids)

        self.bar_compute_sync = 1
        self.bar_k_consumed = 2
        self.bar_v_consumed = 3

        self.threads_per_cta = cute.arch.WARP_SIZE * self.num_warps
        self.threads_compute = cute.arch.WARP_SIZE * self.num_compute_warps
        self.threads_kv_pipeline = self.threads_compute

        self._setup_attributes()

    def _setup_attributes(self):
        """Compute derived tile, MMA, and TMA constants from the configuration."""

        # Tiling
        self.k_tile_elems = self.kv_tile * self.head_tile_qk
        self.v_tile_elems = self.kv_tile * self.head_tile_v

        # MMA
        self.qk_k_frags = self.kv_tile // self.MMA_TILER[1]
        self.qk_d_frags = self.head_tile_qk // self.MMA_TILER[2]
        self.pv_v_frags = self.kv_tile // self.MMA_TILER[2]
        self.pv_d_frags = self.head_tile_v // self.MMA_TILER[1]
        # Half of the Q tile stays in shared memory to reduce register pressure
        self.q_smem_frags = self.qk_d_frags // 2
        self.q_reg_frags = self.qk_d_frags - self.q_smem_frags

        # TMA
        def get_swizzle(head_tile: int):
            head_bytes = head_tile * self.in_dtype.bytes
            for swizzle, span in (
                (cuda.TensorMapSwizzle.s128b, 128),
                (cuda.TensorMapSwizzle.s64b, 64),
                (cuda.TensorMapSwizzle.s32b, 32),
            ):
                if head_bytes % span == 0:
                    return swizzle, head_bytes // span, head_tile // (head_bytes // span)
            raise ValueError(f"Unsupported TMA inner dimension: {head_bytes} B")

        self.k_tma_swizzle, self.k_tma_swizzle_chunks, self.k_swizzle_chunk_elems = get_swizzle(self.head_tile_qk)
        self.v_tma_swizzle, self.v_tma_swizzle_chunks, self.v_swizzle_chunk_elems = get_swizzle(self.head_tile_v)

    @cute.jit
    def _prefetch_kv_pages(
        self,
        bt_row_addr: cutlass.Int64,
        bt_col_bytes: cutlass.Int64,
        bt_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
        seq_coord: cutlass.Int32,
        n_pages_b: cutlass.Int32,
        first_page_b: cutlass.Int32,
    ):
        """Prefetch all ``page_boxes`` block-table entries for one paged K/V tile.

        Issuing every box's global load up front overlaps the table lookups with
        each other and, on main-loop refills, with the ``bar_*_consumed`` CTA
        barrier wait before TMA overwrites ``sK`` / ``sV``. Boxes outside
        ``[first_page_b, n_pages_b)`` stay at ``-1`` without reading global
        memory, so TMA zero-fills them while keeping the transaction count fixed.
        """
        base_slot = seq_coord // cutlass.Int32(self.page_size)
        tile_addr = bt_row_addr + cutlass.Int64(base_slot) * bt_col_bytes
        elem_align = bt_dtype.width // 8
        pages = []
        for j in cutlass.range_constexpr(self.page_boxes):
            slot = base_slot + cutlass.Int32(j)
            live = (slot >= first_page_b) & (slot < n_pages_b) if cutlass.const_expr(self.window_size_left is not None) else (slot < n_pages_b)
            page = cutlass.Int32(-1)
            if live:
                page = cutlass.Int32(
                    cute.make_ptr(
                        bt_dtype,
                        tile_addr + cutlass.Int64(j) * bt_col_bytes,
                        cute.AddressSpace.gmem,
                        assumed_align=elem_align,
                    ).load()
                )
            pages.append(page)
        return pages

    @cute.jit
    def _issue_paged_kv_tile(
        self,
        s_dst: cutlass.Array,
        tma_desc: cutlass.GridConstant[cuda.TensorMap],
        mbar: cutlass.Array,
        head_idx: cutlass.Int32,
        seq_coord: cutlass.Int32,
        pages,
        is_v: cutlass.Constexpr[bool],
    ) -> None:
        """Issue per-(chunk, page box) TMA copies for pre-loaded ``pages``."""
        chunks = self.v_tma_swizzle_chunks if is_v else self.k_tma_swizzle_chunks
        chunk_elems = self.v_swizzle_chunk_elems if is_v else self.k_swizzle_chunk_elems
        page_row = cutlass.Int32(0) if cutlass.const_expr(self.page_size <= self.kv_tile) else (seq_coord % cutlass.Int32(self.page_size))
        if prims.elect_sync():
            prims.mbarrier_arrive_expect_tx(mbar, chunks * self.page_boxes * tma_desc.global_tx_bytes())
        for j in cutlass.range_constexpr(self.page_boxes):
            page = pages[j]
            if prims.elect_sync():
                for i in cutlass.range_constexpr(chunks):
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        s_dst.subview(i * self.kv_tile * chunk_elems + j * self.page_box_rows * chunk_elems),
                        tma_desc.get_ptr(),
                        (i * chunk_elems, page_row, head_idx, page),
                        mbar,
                    )

    @cute.jit
    def load_one_kv_tile(
        self,
        s_dst: cutlass.Array,
        tma_desc: cutlass.GridConstant[cuda.TensorMap],
        mbar: cutlass.Array,
        batch_idx: cutlass.Int32,
        head_idx: cutlass.Int32,
        seq_coord: cutlass.Int32,
        is_v: cutlass.Constexpr[bool],
        envelope: cutlass.Constexpr[bool],
        block_table: Optional[cute.Tensor] = None,
        bt_row_addr: Optional[cutlass.Int64] = None,
        bt_col_bytes: Optional[cutlass.Int64] = None,
        bt_dtype: cutlass.Constexpr = None,
        n_pages_b: Optional[cutlass.Int32] = None,
        first_page_b: Optional[cutlass.Int32] = None,
    ) -> None:
        """Launch the TMA load(s) for a complete K/V tile into swizzled SMEM.

        Exact head dims (``envelope=False``, the common case) issue ONE rank-5
        copy whose descriptor pre-splits the head dim into swizzle-span chunks
        — the head boundary coincides with the tile so no zero-fill is needed.

        Envelope head dims (``envelope=True``, actual d < compile-time tile)
        issue ``chunks`` copies over a rank-4 descriptor that keeps the ACTUAL
        head extent as the innermost dimension, stepping the head coordinate
        by ``chunk_elems``. Head columns at or past the actual extent are
        outside that dimension, so the hardware zero-fills them (zero K columns
        add exact zero terms to every Q@K^T; zero V columns produce O columns
        the store guard clips). A single copy cannot serve this case: TMA
        bounds-checks each coordinate against its OWN dimension, so a
        chunk-dimension descriptor would fetch the next head's data instead of
        zeros past d.

        :param s_dst: Swizzled SMEM destination tile.
        :param tma_desc: K or V tensor map descriptor (rank matches
            ``envelope``).
        :param mbar: TMA completion mbarrier for this stream.
        :param batch_idx: Batch index.
        :param head_idx: Attention head index.
        :param seq_coord: Starting sequence row for the K/V tile.
        :param is_v: Selects the V-side chunk geometry over the K-side one
            (the two carry independent head tiles and swizzle spans).
        :param envelope: Actual head dim < compile-time tile (zero-padded).
        """
        chunks = self.v_tma_swizzle_chunks if is_v else self.k_tma_swizzle_chunks
        chunk_elems = self.v_swizzle_chunk_elems if is_v else self.k_swizzle_chunk_elems
        if cutlass.const_expr(self.eager_page_prefetch):
            pages = self._prefetch_kv_pages(bt_row_addr, bt_col_bytes, bt_dtype, seq_coord, n_pages_b, first_page_b)
            self._issue_paged_kv_tile(s_dst, tma_desc, mbar, head_idx, seq_coord, pages, is_v)
        elif cutlass.const_expr(self.page_size > 0):
            # One copy per (chunk, page box) over the rank-4 (c, row, head, page) pool descriptor. A box past the
            # sequence's live pages, or wholly before the left window, reads page -1: TMA zero-fills it and the
            # transaction count stays fixed.
            bt = cutlass.make_array_view(block_table)
            last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
            if prims.elect_sync():
                prims.mbarrier_arrive_expect_tx(mbar, chunks * self.page_boxes * tma_desc.global_tx_bytes())
            for j in cutlass.range_constexpr(self.page_boxes):
                g = seq_coord + cutlass.Int32(j * self.page_box_rows)
                slot = g // cutlass.Int32(self.page_size)
                page = cutlass.Int32(-1)
                if (slot >= first_page_b) & (slot < n_pages_b):
                    page = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
                if prims.elect_sync():
                    for i in cutlass.range_constexpr(chunks):
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            s_dst.subview(i * self.kv_tile * chunk_elems + j * self.page_box_rows * chunk_elems),
                            tma_desc.get_ptr(),
                            (i * chunk_elems, g % cutlass.Int32(self.page_size), head_idx, page),
                            mbar,
                        )
        elif prims.elect_sync():
            if cutlass.const_expr(envelope):
                # Every copy completes with its full box (OOB regions arrive as
                # zeros but still count), so the expected transaction total is
                # simply chunks x the per-copy box bytes.
                prims.mbarrier_arrive_expect_tx(mbar, chunks * tma_desc.global_tx_bytes())
                for i in cutlass.range_constexpr(chunks):
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        s_dst.subview(i * self.kv_tile * chunk_elems),
                        tma_desc.get_ptr(),
                        (i * chunk_elems, seq_coord, head_idx, batch_idx),
                        mbar,
                    )
            else:
                # Rank-5 coordinates (c, seq, i, head, batch): one copy covers
                # every head chunk of the tile.
                prims.mbarrier_arrive_expect_tx(mbar, tma_desc.global_tx_bytes())
                prims.cp_async_bulk_tensor_shared_cta_global(
                    s_dst,
                    tma_desc.get_ptr(),
                    (0, seq_coord, 0, head_idx, batch_idx),
                    mbar,
                )

    @cute.jit
    def negate_q_frags(self, basic_params: SimpleNamespace, q_regs: cutlass.Array):
        """Flip the sign of the lane's Q fragments: the register part and its own ``sQ`` slots (#1435)."""
        for i in cutlass.range_constexpr(self.q_reg_frags * 4):
            q_regs[i] = q_regs[i] ^ cutlass.Int32(-2147450880)  # 0x80008000: every element's sign bit
        q_smem_base = (basic_params.compute_warp_idx * self.q_smem_frags * 32 + basic_params.lane) * 4
        for f in cutlass.range_constexpr(self.q_smem_frags):
            for i in cutlass.range_constexpr(4):
                idx = q_smem_base + f * 32 * 4 + i
                basic_params.sQ[idx] = basic_params.sQ[idx] ^ cutlass.Int32(-2147450880)

    @cute.jit
    def apply_q_bits(self, basic_params: SimpleNamespace, q_regs: cutlass.Array, q_bits):
        """A device attn_scale's sign / zero (``device_scale_terms``) on the lane's Q fragments: the register part and its own
        ``sQ`` slots."""
        for i in cutlass.range_constexpr(self.q_reg_frags * 4):
            q_regs[i] = (q_regs[i] ^ q_bits[0]) & q_bits[1]
        q_smem_base = (basic_params.compute_warp_idx * self.q_smem_frags * 32 + basic_params.lane) * 4
        for f in cutlass.range_constexpr(self.q_smem_frags):
            for i in cutlass.range_constexpr(4):
                idx = q_smem_base + f * 32 * 4 + i
                basic_params.sQ[idx] = (basic_params.sQ[idx] ^ q_bits[0]) & q_bits[1]

    @cute.jit
    def load_q_tile(
        self,
        basic_params: SimpleNamespace,
    ) -> cutlass.Array:
        """Load the warp-owned Q tile directly from GMEM into MMA A registers.

        :param basic_params: Per-CTA tensor metadata, lane mapping, and Q base
            offsets.
        :return: Packed Q fragments arranged for ``mma.sync`` A operands.
        """
        # One spare fragment slot at the end: mma_qk reloads the upper
        # d-fragments from shared memory into it.
        q_regs = cutlass.Array(
            cutlass.Int32,
            (self.q_reg_frags + 1) * 4,
            alignment=16,
        )

        # First row and column owned by this lane in each MMA A fragment.
        row0 = basic_params.lane // 4
        col0 = (basic_params.lane % 4) * 2

        row0_in_cta = basic_params.q_warp_row0 + row0
        col0_in_cta = col0
        q_smem_base = (basic_params.compute_warp_idx * self.q_smem_frags * 32 + basic_params.lane) * 4
        q_regs_offset = 0
        for d_frag in cutlass.range_constexpr(self.qk_d_frags):
            mma_offsets_in_cta = (
                (row0_in_cta, col0_in_cta),
                (row0_in_cta + 8, col0_in_cta),
                (row0_in_cta, col0_in_cta + 8),
                (row0_in_cta + 8, col0_in_cta + 8),
            )
            for i in cutlass.range_constexpr(4):
                row_in_cta, col_in_cta = mma_offsets_in_cta[i]
                cur_q_seq_idx = basic_params.q_seq_idx + (row_in_cta if cutlass.const_expr(not self.pack_gqa) else row_in_cta // self.qh_per_kh)
                q_row_off = cur_q_seq_idx * basic_params.q_seq_stride
                if cutlass.const_expr(self.pack_gqa and self.qh_per_kh != 1):
                    q_row_off = q_row_off + (row_in_cta % self.qh_per_kh) * basic_params.q_head_stride
                q_packed = cutlass.Int32(0)
                q_live = cur_q_seq_idx < basic_params.seqlen_q
                if cutlass.const_expr(self.dead_rows):
                    q_live = q_live and row_in_cta < self.live_rows
                if q_live and col_in_cta < basic_params.head_dim_qk:
                    q_pair = (basic_params.q_ptr + basic_params.q_head_off + q_row_off + col_in_cta).load(count=2, alignment=4)
                    q_packed = q_pair.bitcast(cutlass.Int32)[0]
                if cutlass.const_expr(d_frag >= self.q_reg_frags):
                    # Upper-half d-fragments go to shared memory; mma_qk reloads them once per KV tile
                    basic_params.sQ[q_smem_base + (d_frag - self.q_reg_frags) * 32 * 4 + i] = q_packed
                else:
                    q_regs[q_regs_offset + i] = q_packed

            col0_in_cta += self.MMA_TILER[2]
            if cutlass.const_expr(d_frag < self.q_reg_frags):
                q_regs_offset += 4

        return q_regs

    @cute.jit
    def mma_qk(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        q_regs: cutlass.Array,
    ):
        """Compute ``S = Q @ K.T``.

        Q fragments are supplied in registers by ``load_q_tile``. K fragments
        are read from the TMA-populated ``sK`` tile with ``ldmatrix``.

        :param basic_params: Per-CTA tensor metadata and lane mapping.
        :param mma_params: Shared K tile and local O accumulator state.
        :param q_regs: Register-resident packed Q fragments.
        :return: Register-resident QK score fragments.
        """
        s_regs = cutlass.Array(
            cutlass.Float32,
            self.qk_k_frags * 4,
            alignment=16,
        )
        for i in cutlass.range_constexpr(self.qk_k_frags * 4):
            s_regs[i] = cutlass.Float32(0.0)

        k_row_in_frag_pair = basic_params.lane_div16 * 8 + basic_params.lane_mod8  # which half of k-frag pair  # which row in half
        k_col_in_frag_pair = (basic_params.lane_div8 % 2) * 8  # which half of d-frag

        def load_k_frag_pair(k_frag_pair: cutlass.Constexpr[int], d_frag: cutlass.Constexpr[int]):
            k_row_in_cta = k_frag_pair * 16 + k_row_in_frag_pair
            k_col_in_cta = d_frag * 16 + k_col_in_frag_pair
            k_chunk = k_col_in_cta // self.k_swizzle_chunk_elems
            k_col_in_chunk = k_col_in_cta % self.k_swizzle_chunk_elems
            k_physical_row = k_chunk * self.kv_tile + k_row_in_cta
            k_smem_ptr = (
                mma_params.sK.data_ptr()
                + k_physical_row * self.k_swizzle_chunk_elems
                + swizzle_xor(
                    k_physical_row,
                    k_col_in_chunk,
                    self.k_swizzle_chunk_elems,
                    self.in_dtype.bytes,
                )
            )
            return prims.ldmatrix(k_smem_ptr, 4, prims.MMALayout.ROW)

        q_smem_base = (basic_params.compute_warp_idx * self.q_smem_frags * 32 + basic_params.lane) * 4
        for d_frag in cutlass.range_constexpr(self.qk_d_frags):
            q_off = d_frag * 4
            if cutlass.const_expr(d_frag >= self.q_reg_frags):
                # Upper d-fragment: reload it from shared memory into the spare slot.
                q_off = self.q_reg_frags * 4
                q_regs[q_off:4] = (basic_params.sQ.data_ptr() + q_smem_base + (d_frag - self.q_reg_frags) * 32 * 4).load(count=4, alignment=16)
            for k_frag_pair in cutlass.range_constexpr(self.qk_k_frags // 2):
                k_vec = load_k_frag_pair(k_frag_pair, d_frag)
                s_off = (k_frag_pair * 2) * 4
                s_regs[s_off:4] = mma_m16n8k16_f32(
                    q_regs[q_off + 0],
                    q_regs[q_off + 1],
                    q_regs[q_off + 2],
                    q_regs[q_off + 3],
                    k_vec[0],
                    k_vec[1],
                    s_regs[s_off + 0],
                    s_regs[s_off + 1],
                    s_regs[s_off + 2],
                    s_regs[s_off + 3],
                    self.in_dtype,
                )
                s_regs[s_off + 4 : 4] = mma_m16n8k16_f32(
                    q_regs[q_off + 0],
                    q_regs[q_off + 1],
                    q_regs[q_off + 2],
                    q_regs[q_off + 3],
                    k_vec[2],
                    k_vec[3],
                    s_regs[s_off + 4],
                    s_regs[s_off + 5],
                    s_regs[s_off + 6],
                    s_regs[s_off + 7],
                    self.in_dtype,
                )

        return s_regs

    @cute.jit
    def online_softmax(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        kv_seq_idx: cutlass.Int32,
        in_mask_steps: cutlass.Constexpr[bool],
        is_first_kv_tile: cutlass.Constexpr[bool],
    ):
        """Online softmax and stage packed P in registers for the PV MMA.

        :param basic_params: Per-CTA tensor metadata and lane mapping.
        :param mma_params: Local output accumulator state to rescale.
        :param softmax_params: Row max/sum state and log2 softmax scale.
        :param s_regs: Register-resident QK score fragments from ``mma_qk``.
        :param kv_seq_idx: Absolute K/V row offset for this tile.
        :param in_mask_steps: Whether this iteration needs causal or tail predicates.
        :param is_first_kv_tile: Whether this is the first processed K/V tile
            for the current Q tile.
        :return: ``s_regs`` with packed P fragments staged in consumed score slots.
        """
        lane = basic_params.lane
        o_regs = mma_params.o_regs
        row_max = softmax_params.row_max
        row_sum = softmax_params.row_sum
        softmax_scale_log2 = softmax_params.softmax_scale_log2

        # Each lane owns four S registers split across two Q rows after Q@K^T.
        for row_half in cutlass.range_constexpr(2):
            s_reg_idx_lo = row_half * 2
            s_reg_idx_hi = row_half * 2 + 1

            q_row_in_cta = basic_params.q_warp_row0 + (lane // 4) + row_half * 8

            # Resolve mask bounds for this query row. ``valid_cols`` is an
            # exclusive upper bound; ``first_valid_col`` is inclusive.
            q_position = basic_params.q_seq_idx + (q_row_in_cta if cutlass.const_expr(not self.pack_gqa) else q_row_in_cta // self.qh_per_kh)
            diagonal_offset = cutlass.Int32(0)
            if cutlass.const_expr(self.bottom_right):
                diagonal_offset = basic_params.seqlen_k - basic_params.seqlen_q
            diagonal_position = q_position + diagonal_offset

            valid_cols = basic_params.seqlen_k
            if cutlass.const_expr(self.is_causal):
                # Causal upper bound, widened right by the (compile-time) band
                # widening — 0 for plain causal, R for diagonal_band_right_bound.
                valid_cols = cute.math.max(
                    cutlass.Int32(0),
                    cute.math.min(diagonal_position + 1 + self.window_right, basic_params.seqlen_k),
                )

            first_valid_col = cutlass.Int32(0)
            if cutlass.const_expr(self.window_size_left is not None):
                first_valid_col = cute.math.max(
                    cutlass.Int32(0),
                    diagonal_position - self.window_size_left,
                )

            # Reduce max across this lane's S values for the current Q row.
            cur_max = cutlass.Float32(-cutlass.Float32.inf)
            for k_frag in cutlass.range_constexpr(self.qk_k_frags):
                s_off = k_frag * 4
                s0 = s_regs[s_off + s_reg_idx_lo]
                s1 = s_regs[s_off + s_reg_idx_hi]
                if cutlass.const_expr(in_mask_steps):
                    k_col0 = kv_seq_idx + k_frag * 8 + 2 * (lane % 4)
                    k_col1 = k_col0 + 1
                    valid0 = k_col0 >= first_valid_col and k_col0 < valid_cols
                    valid1 = k_col1 >= first_valid_col and k_col1 < valid_cols
                    if not valid0:
                        s0 = -cutlass.Float32.inf
                    if not valid1:
                        s1 = -cutlass.Float32.inf
                s_regs[s_off + s_reg_idx_lo] = s0
                s_regs[s_off + s_reg_idx_hi] = s1
                cur_max = cute.arch.fmax(cur_max, cute.arch.fmax(s0, s1))

            # The four lanes that share one Q row reduce to the tile row max.
            cur_max = nvvm_threadquad_reduction_max(cur_max)

            # Update row_max and compute the old-output correction factor.
            old_scale = cutlass.Float32(1.0)
            if cutlass.const_expr(is_first_kv_tile):
                new_max = cur_max
            else:
                row_max_prev = row_max[row_half]
                # Only adopt a new row max when it exceeds the old one by more
                # than RESCALE_THRESHOLD; otherwise old_scale stays exactly 1.0.
                update = (cur_max - row_max_prev) * softmax_scale_log2 > self.RESCALE_THRESHOLD
                if row_max_prev == -cutlass.Float32.inf:
                    update = cur_max > -cutlass.Float32.inf
                new_max = row_max_prev
                if update:
                    new_max = cur_max
                need_correct = True
                if cutlass.const_expr(in_mask_steps):
                    need_correct = new_max > -cutlass.Float32.inf
                if need_correct:
                    old_scale = cute.math.exp2(
                        (row_max_prev - new_max) * softmax_scale_log2,
                        fastmath=True,
                    )
            row_max[row_half] = new_max

            # Compute P, accumulate the per-lane partial sum, and stage P.
            exp_max = new_max
            if cutlass.const_expr(in_mask_steps):
                if exp_max == -cutlass.Float32.inf:
                    exp_max = cutlass.Float32(0.0)
            neg_exp_max_scaled = -(exp_max * softmax_scale_log2)
            tile_sum = cutlass.Float32(0.0)
            for k_frag in cutlass.range_constexpr(self.qk_k_frags):
                s_off = k_frag * 4
                s0 = s_regs[s_off + s_reg_idx_lo]
                s1 = s_regs[s_off + s_reg_idx_hi]
                in0, in1 = fma2(
                    (s0, s1),
                    (softmax_scale_log2, softmax_scale_log2),
                    (neg_exp_max_scaled, neg_exp_max_scaled),
                )
                p0 = cute.math.exp2(in0, fastmath=True)
                p1 = cute.math.exp2(in1, fastmath=True)
                tile_sum = tile_sum + (p0 + p1)
                p_pack = pack_to_i32(
                    (self.in_dtype(p0), self.in_dtype(p1)),
                    self.in_dtype,
                )
                p_pack_off = k_frag * 4 + row_half * 2
                s_regs[p_pack_off] = p_pack.bitcast(cutlass.Float32)

            # Reduce tile_sum across the four lanes that own one Q row.
            tile_sum = nvvm_threadquad_reduction_sum(tile_sum)

            # Correct row_sum and rescale O when row_max changes.
            if cutlass.const_expr(is_first_kv_tile):
                row_sum[row_half] = tile_sum
            else:
                row_sum[row_half] = row_sum[row_half] * old_scale + tile_sum

                # Skip the O rescale when every lane's correction is 1.0.
                rescale = ~prims.vote_sync(0xFFFFFFFF, old_scale == cutlass.Float32(1.0), prims.VoteSync.ALL)
                if rescale:
                    for d_frag in cutlass.range_constexpr(self.pv_d_frags):
                        o_off = d_frag * 4 + row_half * 2
                        o_regs[o_off + 0], o_regs[o_off + 1] = fmul2(
                            (o_regs[o_off + 0], o_regs[o_off + 1]),
                            (old_scale, old_scale),
                        )

        return s_regs

    @cute.jit
    def mma_pv(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        p_regs: cutlass.Array,
    ) -> None:
        """Compute ``O += P @ V``.

        P fragments are already packed in registers. V fragments are streamed
        from the TMA-populated ``sV`` tile with ``ldmatrix``.

        :param basic_params: Per-CTA tensor metadata and lane mapping.
        :param mma_params: Shared V tile and local O accumulator state.
        :param p_regs: Register-resident packed P fragments from ``softmax``.
        """
        o_regs = mma_params.o_regs

        v_row_in_frag_pair = (basic_params.lane_div8 % 2) * 8 + basic_params.lane_mod8  # which half of v-frag  # which row in half
        v_col_in_frag_pair = (basic_params.lane_div8 // 2) * 8  # which half of d-frag pair

        def load_v_frag_pair(v_frag: cutlass.Constexpr[int], d_frag_pair: cutlass.Constexpr[int]):
            v_row_in_cta = v_frag * 16 + v_row_in_frag_pair
            v_col_in_cta = d_frag_pair * 16 + v_col_in_frag_pair
            v_chunk = v_col_in_cta // self.v_swizzle_chunk_elems
            v_col_in_chunk = v_col_in_cta % self.v_swizzle_chunk_elems
            v_physical_row = v_chunk * self.kv_tile + v_row_in_cta
            sV_ptr = (
                mma_params.sV.data_ptr()
                + v_physical_row * self.v_swizzle_chunk_elems
                + swizzle_xor(
                    v_physical_row,
                    v_col_in_chunk,
                    self.v_swizzle_chunk_elems,
                    self.in_dtype.bytes,
                )
            )
            return prims.ldmatrix(sV_ptr, 4, prims.MMALayout.COL)

        for v_frag in cutlass.range_constexpr(self.pv_v_frags):
            for d_frag_pair in cutlass.range_constexpr(self.pv_d_frags // 2):
                v_vec = load_v_frag_pair(v_frag, d_frag_pair)
                p_pack_off = (2 * v_frag) * 4
                p0 = p_regs[p_pack_off + 0].bitcast(cutlass.Int32)
                p1 = p_regs[p_pack_off + 2].bitcast(cutlass.Int32)
                p2 = p_regs[p_pack_off + 4].bitcast(cutlass.Int32)
                p3 = p_regs[p_pack_off + 6].bitcast(cutlass.Int32)
                o_off = (d_frag_pair * 2) * 4
                o_regs[o_off:4] = mma_m16n8k16_f32(
                    p0,
                    p1,
                    p2,
                    p3,
                    v_vec[0],
                    v_vec[1],
                    o_regs[o_off + 0],
                    o_regs[o_off + 1],
                    o_regs[o_off + 2],
                    o_regs[o_off + 3],
                    self.in_dtype,
                )
                o_regs[o_off + 4 : 4] = mma_m16n8k16_f32(
                    p0,
                    p1,
                    p2,
                    p3,
                    v_vec[2],
                    v_vec[3],
                    o_regs[o_off + 4],
                    o_regs[o_off + 5],
                    o_regs[o_off + 6],
                    o_regs[o_off + 7],
                    self.in_dtype,
                )

    @cute.jit
    def compute_one_kv_tile(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        q_regs: cutlass.Array,
        num_kv_tiles: cutlass.Int32,
        kv_tile_idx: cutlass.Int32,
        in_mask_steps: cutlass.Constexpr[bool],
        is_first_kv_tile: cutlass.Constexpr[bool],
        has_next_kv_tile: cutlass.Constexpr[bool] = False,
    ) -> None:
        """One compute-side iteration of the right-to-left FMHA prefill loop.

        :param basic_params: Per-CTA tensor metadata, lane mapping, and TMA mbarriers.
        :param mma_params: Shared-memory tiles and local MMA state.
        :param softmax_params: Online softmax row state.
        :param q_regs: Register-resident packed Q fragments.
        :param num_kv_tiles: Number of K/V tiles processed by this CTA.
        :param kv_tile_idx: K/V tile index processed by this iteration.
        :param in_mask_steps: Whether this tile needs causal or K-tail masking.
        :param is_first_kv_tile: Whether this tile initializes the online softmax state.
        :param has_next_kv_tile: Compile-time guarantee that ``kv_tile_idx - 1 >= min_kv_tile``.
        """

        # The K/V loop walks tile indices in reverse order. The mbarrier parity
        # still follows the load iteration count: 0, 1, 0, 1, ... Under a
        # persistent grid the mbarriers are armed once for the CTA and reused by
        # every unit it claims, so the count continues across units — phase_base
        # is how many tiles this CTA already loaded (0 on the one-unit paths).
        tma_phase = (basic_params.phase_base + num_kv_tiles - 1 - kv_tile_idx) & cutlass.Int32(1)
        while not prims.mbarrier_try_wait_parity(basic_params.k_tma_mbar, tma_phase):
            pass

        s_regs = self.mma_qk(basic_params, mma_params, q_regs)
        # Warp 0 waits until every warp has read sK, then issues the next K tile's
        # TMA load while the other warps run softmax.
        refill_k = basic_params.compute_warp_idx == 0 if cutlass.const_expr(self.eager_page_prefetch) else basic_params.q_warp_row0 == 0
        if refill_k:
            if cutlass.const_expr(self.eager_page_prefetch and has_next_kv_tile):
                next_k_seq = (kv_tile_idx - 1) * self.kv_tile
                k_pages = self._prefetch_kv_pages(
                    basic_params.bt_row_addr,
                    basic_params.bt_col_bytes,
                    basic_params.bt_k_dtype,
                    next_k_seq,
                    basic_params.n_pages_b,
                    basic_params.first_page_b,
                )
                prims.barrier_cta_sync(self.bar_k_consumed, thread_count=self.threads_kv_pipeline)
                self._issue_paged_kv_tile(
                    mma_params.sK,
                    basic_params.tma_k_desc,
                    basic_params.k_tma_mbar,
                    basic_params.kv_head_idx,
                    next_k_seq,
                    k_pages,
                    is_v=False,
                )
            else:
                prims.barrier_cta_sync(self.bar_k_consumed, thread_count=self.threads_kv_pipeline)
                if kv_tile_idx - 1 >= basic_params.min_kv_tile:
                    next_k_seq = (
                        (kv_tile_idx - 1) * self.kv_tile
                        if cutlass.const_expr(self.eager_page_prefetch)
                        else basic_params.kv_row_base + (kv_tile_idx - 1) * self.kv_tile
                    )
                    self.load_one_kv_tile(
                        mma_params.sK,
                        basic_params.tma_k_desc,
                        basic_params.k_tma_mbar,
                        basic_params.tma_batch_idx,
                        basic_params.kv_head_idx,
                        next_k_seq,
                        is_v=False,
                        envelope=basic_params.k_envelope,
                        block_table=basic_params.block_table,
                        bt_row_addr=basic_params.bt_row_addr,
                        bt_col_bytes=basic_params.bt_col_bytes,
                        bt_dtype=basic_params.bt_k_dtype,
                        n_pages_b=basic_params.n_pages_b,
                        first_page_b=basic_params.first_page_b,
                    )
        else:
            prims.barrier_cta_arrive(self.bar_k_consumed, self.threads_kv_pipeline)

        while not prims.mbarrier_try_wait_parity(basic_params.v_tma_mbar, tma_phase):
            pass

        p_regs = self.online_softmax(
            basic_params,
            mma_params,
            softmax_params,
            s_regs,
            kv_tile_idx * self.kv_tile,
            in_mask_steps,
            is_first_kv_tile,
        )

        if cutlass.const_expr((self.thd_varlen or self.seq_kv_lens_present) and in_mask_steps and is_first_kv_tile):
            # One compute warp owns shared V-tail stores; all PV readers
            # must wait for those stores, even when every writer stores zero.
            sanitize_v = basic_params.compute_warp_idx == 0 if cutlass.const_expr(self.eager_page_prefetch) else basic_params.q_warp_row0 == 0
            if sanitize_v:
                sanitize_v_tail(
                    mma_params.sV,
                    basic_params.lane,
                    basic_params.seqlen_k,
                    kv_tile_idx * self.kv_tile,
                    self.in_dtype,
                    self.head_tile_v,
                    self.kv_tile,
                    self.v_swizzle_chunk_elems,
                )
            prims.barrier_cta_sync(self.bar_compute_sync, thread_count=self.threads_compute)
        self.mma_pv(basic_params, mma_params, p_regs)
        refill_v = basic_params.compute_warp_idx == 1 if cutlass.const_expr(self.split_page_refills) else basic_params.q_warp_row0 == 0
        if refill_v:
            if cutlass.const_expr(self.eager_page_prefetch and has_next_kv_tile):
                next_v_seq = (kv_tile_idx - 1) * self.kv_tile
                v_pages = self._prefetch_kv_pages(
                    basic_params.bt_v_row_addr,
                    basic_params.bt_v_col_bytes,
                    basic_params.bt_v_dtype,
                    next_v_seq,
                    basic_params.n_pages_b,
                    basic_params.first_page_b,
                )
                prims.barrier_cta_sync(self.bar_v_consumed, thread_count=self.threads_kv_pipeline)
                self._issue_paged_kv_tile(
                    mma_params.sV,
                    basic_params.tma_v_desc,
                    basic_params.v_tma_mbar,
                    basic_params.kv_head_idx,
                    next_v_seq,
                    v_pages,
                    is_v=True,
                )
            else:
                prims.barrier_cta_sync(self.bar_v_consumed, thread_count=self.threads_kv_pipeline)
                if kv_tile_idx - 1 >= basic_params.min_kv_tile:
                    next_v_seq = (
                        (kv_tile_idx - 1) * self.kv_tile
                        if cutlass.const_expr(self.eager_page_prefetch)
                        else basic_params.v_row_base + (kv_tile_idx - 1) * self.kv_tile
                    )
                    self.load_one_kv_tile(
                        mma_params.sV,
                        basic_params.tma_v_desc,
                        basic_params.v_tma_mbar,
                        basic_params.tma_batch_idx,
                        basic_params.kv_head_idx,
                        next_v_seq,
                        is_v=True,
                        envelope=basic_params.v_envelope,
                        block_table=basic_params.block_table_v,
                        bt_row_addr=basic_params.bt_v_row_addr,
                        bt_col_bytes=basic_params.bt_v_col_bytes,
                        bt_dtype=basic_params.bt_v_dtype,
                        n_pages_b=basic_params.n_pages_b,
                        first_page_b=basic_params.first_page_b,
                    )
        else:
            prims.barrier_cta_arrive(self.bar_v_consumed, self.threads_kv_pipeline)

    @cute.jit
    def _run_unit(
        self,
        q,
        k,
        v,
        o,
        lse,
        sinks,
        seq_q_lens,
        seq_kv_lens,
        tma_k_desc,
        tma_v_desc,
        softmax_scale_log2,
        sK,
        sV,
        sQ,
        k_tma_mbar,
        v_tma_mbar,
        lane,
        warp,
        phase_base,
        split_idx,
        o_batch_idx,
        q_tile_idx,
        batch_idx,
        head_idx,
        thd_origins=None,
        thd_origin_specs: cutlass.Constexpr = None,
        block_table=None,
        block_table_v=None,
        q_bits=None,
    ) -> cutlass.Int32:
        """One unit of work: the (Q tile, sequence, head) triple named by the
        last three arguments.

        Split out of ``kernel`` so the persistent THD path can call it once per
        claimed unit. SMEM belongs to the CTA, not to the unit, so it stays in
        the caller and arrives here as arguments.
        """
        q_seq_idx = q_tile_idx * self.tile_tokens

        seqlen_q = cutlass.Int32(q.shape[1])
        seqlen_k = cutlass.Int32(k.shape[1])
        q_row_base = cutlass.Int32(0)
        kv_row_base = cutlass.Int32(0)
        if cutlass.const_expr(self.thd_varlen):
            # THD: seq_kv_lens is the metadata tensor
            # [seq_kv(B) | cu_q(B+1) | cu_k(B+1) | remap(B) | live | ctr].
            # Per-sequence lengths come from the prefix sums; the bases offset
            # every packed (1, T, H, D) access below.
            n_batch = THD_BATCH_OF_WORK_META_WORDS(seq_kv_lens.shape[0])
            meta = cutlass.make_array_view(seq_kv_lens)
            # batch_idx is a real batch index here: whichever dispatch produced
            # it has already resolved the longest-first batch_remap.
            q_row_base = cutlass.Int32(meta[n_batch + batch_idx])
            seqlen_q = cutlass.Int32(meta[n_batch + batch_idx + 1]) - q_row_base
            kv_row_base = cutlass.Int32(meta[2 * n_batch + 1 + batch_idx])
            seqlen_k = cutlass.Int32(meta[2 * n_batch + 1 + batch_idx + 1]) - kv_row_base
        else:
            if cutlass.const_expr(self.seq_q_lens_present):
                seqlen_q = cute.math.max(
                    cutlass.Int32(0),
                    cute.math.min(seq_q_lens[batch_idx], cutlass.Int32(q.shape[1])),
                )
            if cutlass.const_expr(self.seq_kv_lens_present):
                seqlen_k = cute.math.max(
                    cutlass.Int32(0),
                    cute.math.min(seq_kv_lens[batch_idx], cutlass.Int32(k.shape[1])),
                )

        num_heads_q = q.shape[2]
        num_heads_kv = k.shape[2]
        o_row_base = q_row_base
        stats_row_base = q_row_base
        v_row_base = kv_row_base
        if cutlass.const_expr(self.page_size > 0):
            # Paged K/V rows are sequence-local: the block table addresses them.
            kv_row_base = cutlass.Int32(0)
            v_row_base = cutlass.Int32(0)
        if cutlass.const_expr(thd_origin_specs is not None):
            # Prefixes above own lengths/work scheduling; offsets own addresses.
            q_row_base = thd_row_origin(thd_origins, thd_origin_specs, 0, batch_idx, q.stride[1], q_row_base)
            if cutlass.const_expr(self.page_size == 0):
                kv_row_base = cutlass.Int32(thd_row_origin(thd_origins, thd_origin_specs, 1, batch_idx, k.stride[1], kv_row_base))
                v_row_base = cutlass.Int32(thd_row_origin(thd_origins, thd_origin_specs, 2, batch_idx, v.stride[1], v_row_base))
            # Split partials sit at the packed prefix; the combine places the final rows at their origins.
            if cutlass.const_expr(not self.thd_split):
                o_row_base = thd_row_origin(thd_origins, thd_origin_specs, 3, batch_idx, o.stride[1], o_row_base)
            if cutlass.const_expr(lse is not None and not self.thd_lse_padded and not self.thd_split):
                stats_stride = lse.stride[1] if cutlass.const_expr(self.thd_lse_head_major) else lse.stride[0]
                stats_row_base = thd_row_origin(thd_origins, thd_origin_specs, 4, batch_idx, stats_stride, stats_row_base)

        head_dim_qk = q.shape[3]
        head_dim_v = v.shape[3]
        # ENVELOPE flags (static shapes): actual dim < compile-time tile means
        # the TMA loads must zero-fill the pad columns via per-chunk copies.
        k_envelope = head_dim_qk != self.head_tile_qk
        v_envelope = head_dim_v != self.head_tile_v
        q_ptr = q.iterator.raw_ptr()
        o_ptr = o.iterator.raw_ptr()

        q_batch_stride, q_seq_stride, q_head_stride, _ = q.stride
        o_batch_stride, o_seq_stride, o_head_stride, _ = o.stride
        q_head_base = head_idx if cutlass.const_expr(not self.pack_gqa) else head_idx * cutlass.Int32(self.qh_per_kh)
        if cutlass.const_expr(self.thd_varlen):
            # Packed view has batch 1: the sequence's token base replaces the
            # batch stride term, and every Q/O row index below stays
            # sequence-local.
            q_head_off = q_row_base * q_seq_stride + q_head_base * q_head_stride
            o_head_off = o_row_base * o_seq_stride + q_head_base * o_head_stride
            if cutlass.const_expr(self.thd_split):
                # Compact [split, token, head, D] partials: the split is O's batch mode.
                o_head_off += o_batch_idx * o_batch_stride
        else:
            q_head_off = batch_idx * q_batch_stride + q_head_base * q_head_stride
            o_head_off = o_batch_idx * o_batch_stride + q_head_base * o_head_stride
        kv_head_idx = q_head_base // (num_heads_q // num_heads_kv)

        num_kv_tiles = ceil_div(seqlen_k, self.kv_tile)
        if cutlass.const_expr(self.thd_varlen):
            # The grid covers ceil(max_seq_q / tile_tokens) tiles per sequence; a
            # tile past this sequence's Q length has no rows to produce.
            # Zeroing its KV work makes the whole CTA drain through the
            # barriers without loads, compute, or stores.
            if q_seq_idx >= seqlen_q:
                num_kv_tiles = cutlass.Int32(0)
        if cutlass.const_expr(self.is_causal):
            causal_k_end = q_seq_idx + self.tile_tokens + self.window_right
            if cutlass.const_expr(self.bottom_right):
                causal_k_end += seqlen_k - seqlen_q
            causal_k_end = cute.math.max(cutlass.Int32(0), cute.math.min(causal_k_end, seqlen_k))
            num_kv_tiles_causal = ceil_div(causal_k_end, self.kv_tile)
            num_kv_tiles = cute.math.min(num_kv_tiles, num_kv_tiles_causal)

        min_kv_tile = cutlass.Int32(0)
        # Pages wholly before this tile's first visible key: no row of the tile sees them.
        first_page_b = cutlass.Int32(0)
        if cutlass.const_expr(self.window_size_left is not None):
            first_q_position = q_seq_idx
            if cutlass.const_expr(self.bottom_right):
                first_q_position += seqlen_k - seqlen_q
            first_valid_col = cute.math.max(cutlass.Int32(0), first_q_position - self.window_size_left)
            min_kv_tile = first_valid_col // self.kv_tile
            if cutlass.const_expr(self.page_size > 0):
                first_page_b = first_valid_col // cutlass.Int32(self.page_size)
        n_pages_b = None
        if cutlass.const_expr(self.page_size > 0):
            n_pages_b = (seqlen_k + cutlass.Int32(self.page_size - 1)) // cutlass.Int32(self.page_size)
        if cutlass.const_expr(self.split_kv > 1):
            # Cut the ALREADY-masked [min_kv_tile, num_kv_tiles) into SPLIT_KV
            # near-equal chunks; the first `rem` splits take one extra tile so
            # the slowest split (which sets the critical path) is minimal.  A
            # split past the end collapses to lo == hi, which drives has_kv_work
            # false below -- the epilogue then produces row_sum = 0, i.e.
            # O := 0 / LSE := -inf, the identity of the combine's log-sum-exp.
            _span = num_kv_tiles - min_kv_tile
            _per = _span // cutlass.Int32(self.split_kv)
            _rem = _span % cutlass.Int32(self.split_kv)
            _lo = min_kv_tile + split_idx * _per + cute.math.min(split_idx, _rem)
            _extra = cutlass.Int32(1) if split_idx < _rem else cutlass.Int32(0)
            min_kv_tile = _lo
            num_kv_tiles = _lo + _per + _extra
        has_kv_work = num_kv_tiles > 0 and (num_kv_tiles - 1) >= min_kv_tile
        # Tiles issued through the K/V mbarriers for this unit.
        # Branchless on purpose: when has_kv_work is false the difference is
        # already <= 0, so this is exactly zero.
        tiles_loaded = cute.math.max(cutlass.Int32(0), num_kv_tiles - min_kv_tile)

        # THD collapses the packed view's batch coordinate to 0; the
        # per-sequence token base rides the seq coordinate instead. Every
        # K/V load (including the first) must apply both, or batch >= 1
        # reads the wrong packed rows. Paged loads keep the real sequence:
        # it selects the block-table row.
        tma_batch_idx = batch_idx
        if cutlass.const_expr(self.thd_varlen and self.page_size == 0):
            tma_batch_idx = cutlass.Int32(0)
        # /////////////////////////////////////////////////////////////////////////////
        #  COMPUTE (every warp)
        # /////////////////////////////////////////////////////////////////////////////
        compute_warp_idx = warp
        q_warp_row0 = compute_warp_idx * self.MMA_TILER[0]

        lane_div8 = lane // 8
        lane_mod8 = lane % 8
        lane_div16 = lane // 16

        # Per-lane row_max and row_sum for online softmax. Each lane owns
        # two Q rows: lane//4 and lane//4 + 8 within this compute warp.
        row_max = cutlass.Array(cutlass.Float32, 2, alignment=16)
        row_sum = cutlass.Array(cutlass.Float32, 2, alignment=16)
        for i in cutlass.range_constexpr(2):
            row_max[i] = -cutlass.Float32.inf
            row_sum[i] = 0.0

        # Per-lane fp32 accumulator for O = P @ V.
        o_regs = cutlass.Array(
            cutlass.Float32,
            self.pv_d_frags * 4,
            alignment=16,
        )
        for i in cutlass.range_constexpr(self.pv_d_frags * 4):
            o_regs[i] = 0.0

        bt_row_addr = None
        bt_col_bytes = None
        bt_v_row_addr = None
        bt_v_col_bytes = None
        bt_k_dtype = None
        bt_v_dtype = None
        if cutlass.const_expr(self.eager_page_prefetch):
            bt_k_dtype = block_table.element_type
            bt_v_dtype = block_table_v.element_type
            bt_k_elem_bytes = cutlass.Int64(bt_k_dtype.width // 8)
            bt_v_elem_bytes = cutlass.Int64(bt_v_dtype.width // 8)
            bt_row_addr = block_table.iterator.toint() + cutlass.Int64(batch_idx) * cutlass.Int64(block_table.stride[0]) * bt_k_elem_bytes
            bt_col_bytes = cutlass.Int64(block_table.stride[1]) * bt_k_elem_bytes
            if warp == 1:
                bt_row_addr = block_table_v.iterator.toint() + cutlass.Int64(batch_idx) * cutlass.Int64(block_table_v.stride[0]) * bt_v_elem_bytes
                bt_col_bytes = cutlass.Int64(block_table_v.stride[1]) * bt_v_elem_bytes
            bt_v_row_addr = bt_row_addr
            bt_v_col_bytes = bt_col_bytes

        basic_params = SimpleNamespace(
            phase_base=phase_base,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            head_dim_qk=head_dim_qk,
            q_ptr=q_ptr,
            batch_idx=batch_idx,
            head_idx=head_idx,
            q_seq_idx=q_seq_idx,
            q_head_off=q_head_off,
            q_seq_stride=q_seq_stride,
            q_head_stride=q_head_stride,
            q_warp_row0=q_warp_row0,
            lane=lane,
            lane_div8=lane_div8,
            lane_mod8=lane_mod8,
            lane_div16=lane_div16,
            tma_k_desc=tma_k_desc,
            tma_v_desc=tma_v_desc,
            k_tma_mbar=k_tma_mbar,
            v_tma_mbar=v_tma_mbar,
            sQ=sQ,
            compute_warp_idx=compute_warp_idx,
            tma_batch_idx=tma_batch_idx,
            kv_head_idx=kv_head_idx,
            kv_row_base=kv_row_base,
            v_row_base=v_row_base,
            min_kv_tile=min_kv_tile,
            k_envelope=k_envelope,
            v_envelope=v_envelope,
            block_table=None if cutlass.const_expr(self.eager_page_prefetch) else block_table,
            block_table_v=None if cutlass.const_expr(self.eager_page_prefetch) else block_table_v,
            bt_row_addr=bt_row_addr,
            bt_col_bytes=bt_col_bytes,
            bt_v_row_addr=bt_v_row_addr,
            bt_v_col_bytes=bt_v_col_bytes,
            bt_k_dtype=bt_k_dtype,
            bt_v_dtype=bt_v_dtype,
            n_pages_b=n_pages_b,
            first_page_b=first_page_b,
        )
        mma_params = SimpleNamespace(
            sK=sK,
            sV=sV,
            o_regs=o_regs,
        )
        softmax_params = SimpleNamespace(
            row_max=row_max,
            row_sum=row_sum,
            softmax_scale_log2=softmax_scale_log2,
        )

        # Issue the first K/V tile's TMA loads; compute_one_kv_tile issues the rest.
        if has_kv_work:
            kv_seq_idx = (num_kv_tiles - 1) * self.kv_tile
            if warp == 0:
                self.load_one_kv_tile(
                    sK,
                    tma_k_desc,
                    k_tma_mbar,
                    tma_batch_idx,
                    kv_head_idx,
                    kv_seq_idx if cutlass.const_expr(self.eager_page_prefetch) else kv_row_base + kv_seq_idx,
                    is_v=False,
                    envelope=k_envelope,
                    block_table=None if cutlass.const_expr(self.eager_page_prefetch) else block_table,
                    bt_row_addr=bt_row_addr,
                    bt_col_bytes=bt_col_bytes,
                    bt_dtype=bt_k_dtype,
                    n_pages_b=n_pages_b,
                    first_page_b=first_page_b,
                )
            init_v_warp = warp == 1 if cutlass.const_expr(self.eager_page_prefetch) else warp == 0
            if init_v_warp:
                self.load_one_kv_tile(
                    sV,
                    tma_v_desc,
                    v_tma_mbar,
                    tma_batch_idx,
                    kv_head_idx,
                    kv_seq_idx if cutlass.const_expr(self.eager_page_prefetch) else v_row_base + kv_seq_idx,
                    is_v=True,
                    envelope=v_envelope,
                    block_table=None if cutlass.const_expr(self.eager_page_prefetch) else block_table_v,
                    bt_row_addr=bt_v_row_addr,
                    bt_col_bytes=bt_v_col_bytes,
                    bt_dtype=bt_v_dtype,
                    n_pages_b=n_pages_b,
                    first_page_b=first_page_b,
                )

        # Load Q into registers.
        q_regs = self.load_q_tile(basic_params)
        if cutlass.const_expr(q_bits is not None):
            self.apply_q_bits(basic_params, q_regs, q_bits)
        if cutlass.const_expr(PARAMS.negate_scores):  # attn_scale < 0; the host passes |attn_scale| (#1435)
            self.negate_q_frags(basic_params, q_regs)

        # Main attention loop.
        mask_steps = 1
        if cutlass.const_expr(self.is_causal):
            mask_steps = ceil_div(self.tile_tokens, self.kv_tile)
            if cutlass.const_expr(self.diag_shifted):
                # A shifted diagonal (see diag_shifted) can straddle one
                # additional KV tile; the frontier width itself is R-independent.
                mask_steps = ceil_div(self.tile_tokens + self.kv_tile - 1, self.kv_tile)
        left_mask_steps = 1
        if cutlass.const_expr(self.window_size_left is not None):
            left_mask_steps = ceil_div(self.tile_tokens + self.kv_tile - 1, self.kv_tile)

        kv_tile_idx = num_kv_tiles - 1
        # Phase 1: potentially masked iterations.
        for step in cutlass.range_constexpr(mask_steps):
            if kv_tile_idx >= min_kv_tile:
                self.compute_one_kv_tile(
                    basic_params,
                    mma_params,
                    softmax_params,
                    q_regs,
                    num_kv_tiles,
                    kv_tile_idx,
                    in_mask_steps=True,
                    is_first_kv_tile=(step == 0),
                )
            kv_tile_idx -= 1

        # Phase 2: remaining fully unmasked iterations.
        while kv_tile_idx > min_kv_tile + (left_mask_steps - 1):
            self.compute_one_kv_tile(
                basic_params,
                mma_params,
                softmax_params,
                q_regs,
                num_kv_tiles,
                kv_tile_idx,
                in_mask_steps=False,
                is_first_kv_tile=False,
                has_next_kv_tile=True,
            )
            kv_tile_idx -= 1

        # The sliding-window left edge sweeps across the Q tile and can
        # therefore cut through more than one K/V tile.
        if cutlass.const_expr(self.window_size_left is not None):
            for _ in cutlass.range_constexpr(left_mask_steps):
                if kv_tile_idx >= min_kv_tile:
                    self.compute_one_kv_tile(
                        basic_params,
                        mma_params,
                        softmax_params,
                        q_regs,
                        num_kv_tiles,
                        kv_tile_idx,
                        in_mask_steps=True,
                        is_first_kv_tile=False,
                    )
                kv_tile_idx -= 1
        else:
            # Guard against the split's START, not 0. Without KV split
            # min_kv_tile is 0 on this branch so the two agree, but a split
            # begins partway into the KV range -- and the producers bound the K/V
            # refills by min_kv_tile.
            if kv_tile_idx >= min_kv_tile:
                self.compute_one_kv_tile(
                    basic_params,
                    mma_params,
                    softmax_params,
                    q_regs,
                    num_kv_tiles,
                    kv_tile_idx,
                    in_mask_steps=False,
                    is_first_kv_tile=False,
                )

        # Per-row O normalization factor and natural-log LSE.
        # The thread-quad reductions left row_max / row_sum replicated across
        # the four lanes that share a Q row, so every lane finalizes the two
        # rows it owns without further exchange. row_max holds the raw (unscaled)
        # score max; the scale is applied in log2 domain and converted with ln(2).
        # With has_sink, the per-head sink logit joins the softmax denominator
        # as a virtual column with no V row: it rescales O, enters the LSE,
        # and gives a row with no visible key a finite LSE (the sink alone).
        # A split writes sink-free partials: the combine folds the sink once.
        LN2 = cutlass.Float32(0.6931471805599453)
        row_sum_inv = cutlass.Array(cutlass.Float32, 2, alignment=8)
        row_lse = cutlass.Array(cutlass.Float32, 2, alignment=8)
        for row_half in cutlass.range_constexpr(2):
            row_max_nat = row_max[row_half] * softmax_scale_log2 * LN2
            if cutlass.const_expr(self.has_sink and self.split_kv == 1):
                sinks_arr = cutlass.make_array_view(sinks)
                _sink_head = q_head_base if cutlass.const_expr(not self.pack_gqa) else q_head_base + (q_warp_row0 + (lane // 4) + row_half * 8) % self.qh_per_kh
                sink_logit = cutlass.Float32(sinks_arr[_sink_head])
                new_max = cute.arch.fmax(row_max_nat, sink_logit)
                # alpha re-normalizes the loop's accumulator and sum from
                # row_max_nat to the sink-extended max; it is 0 for a row
                # with no visible key, so O := 0 falls out.
                alpha = cute.math.exp(row_max_nat - new_max, fastmath=True)
                new_sum = row_sum[row_half] * alpha + cute.math.exp(sink_logit - new_max, fastmath=True)
                row_sum_inv[row_half] = alpha / new_sum
                row_lse[row_half] = new_max + cute.math.log(new_sum, fastmath=True)
            else:
                inv = cutlass.Float32(0.0)
                if row_sum[row_half] > 0.0:
                    inv = cute.math.rcp(row_sum[row_half], approx=True, ftz=True)
                row_sum_inv[row_half] = inv
                lse_val = row_max_nat + cute.math.log(
                    cute.math.max(row_sum[row_half], cutlass.Float32(1e-30)),
                    fastmath=True,
                )
                # Rows with no visible key write -inf / O := 0.
                if row_sum[row_half] <= 0.0:
                    lse_val = -cutlass.Float32.inf
                row_lse[row_half] = lse_val

        if cutlass.const_expr(lse is not None):
            if lane % 4 == 0:
                lse_arr = cutlass.make_array_view(lse)
                for row_half in cutlass.range_constexpr(2):
                    _lse_row_in_cta = q_warp_row0 + (lane // 4) + row_half * 8
                    lse_q_idx = q_seq_idx + (_lse_row_in_cta if cutlass.const_expr(not self.pack_gqa) else _lse_row_in_cta // self.qh_per_kh)
                    _lse_head = q_head_base if cutlass.const_expr(not self.pack_gqa) else q_head_base + _lse_row_in_cta % self.qh_per_kh
                    lse_out = cutlass.Float32(row_lse[row_half])
                    # Split partials stay natural-log; the combine owns final base conversion.
                    if cutlass.const_expr(self.stats_log2 and self.split_kv == 1):
                        lse_out = lse_out * cutlass.Float32(1.4426950408889634)
                    if cutlass.const_expr(self.thd_varlen):
                        # Packed ragged-Stats LSE, written directly in the
                        # caller's declared layout: token-major (T, H) or
                        # head-major (H, head_stride).
                        # Rows past this sequence's Q length belong to the
                        # NEXT sequence — never written, and there is no
                        # padded region to trim.
                        lse_row_live = lse_q_idx < seqlen_q
                        if cutlass.const_expr(self.dead_rows):
                            lse_row_live = lse_row_live and _lse_row_in_cta < self.live_rows
                        if lse_row_live:
                            if cutlass.const_expr(self.thd_split):
                                lse_arr[o_batch_idx, _lse_head, stats_row_base + lse_q_idx] = lse_out
                            elif cutlass.const_expr(self.thd_lse_padded):
                                # per-batch padded Stats (B, H, s_max), no ragged offsets
                                lse_arr[batch_idx, _lse_head, lse_q_idx] = lse_out
                            elif cutlass.const_expr(self.thd_lse_head_major):
                                lse_arr[_lse_head, stats_row_base + lse_q_idx] = lse_out
                            else:
                                lse_arr[stats_row_base + lse_q_idx, _lse_head] = lse_out
                    else:
                        # Rows at/past this batch's Q length trim to -inf.
                        if lse_q_idx >= seqlen_q:
                            lse_out = -cutlass.Float32.inf
                        lse_row_live = lse_q_idx < q.shape[1]
                        if cutlass.const_expr(self.dead_rows):
                            lse_row_live = lse_row_live and _lse_row_in_cta < self.live_rows
                        if lse_row_live:
                            lse_arr[o_batch_idx, _lse_head, lse_q_idx] = lse_out

        prims.barrier_cta_sync(self.bar_compute_sync, thread_count=self.threads_compute)

        row_sum_inv_vec = cutlass.Vector.from_elements(
            (
                row_sum_inv[0],
                row_sum_inv[0],
                row_sum_inv[1],
                row_sum_inv[1],
                row_sum_inv[0],
                row_sum_inv[0],
                row_sum_inv[1],
                row_sum_inv[1],
            ),
            cutlass.Float32,
        )
        # Each m16n8 pair gives a lane four packed words, ordered by column half then row half.
        # Exchange the two low lane bits with the word index to give each lane one contiguous row vector.
        even_lane = lane % 2 == 0
        low_pair = lane % 4 < 2
        store_row = lane // 4 + (lane % 2) * 8
        store_col = ((lane % 4) // 2) * 8
        _store_row_in_cta = q_warp_row0 + store_row
        store_q_seq_idx = q_seq_idx + (_store_row_in_cta if cutlass.const_expr(not self.pack_gqa) else _store_row_in_cta // self.qh_per_kh)
        store_head_off = o_head_off
        if cutlass.const_expr(self.pack_gqa and self.qh_per_kh != 1):
            store_head_off = store_head_off + (_store_row_in_cta % self.qh_per_kh) * o_head_stride
        # Packed tails belong to the next sequence. Only dense storage has padding to zero.
        store_row_live = store_q_seq_idx < (seqlen_q if cutlass.const_expr(self.thd_varlen) else q.shape[1])
        if cutlass.const_expr(self.dead_rows):
            store_row_live = store_row_live and _store_row_in_cta < self.live_rows
        for d_frag_pair in cutlass.range_constexpr(self.pv_d_frags // 2):
            o_off = d_frag_pair * 8
            o_scaled = fmul2(o_regs[o_off:8], row_sum_inv_vec)
            x = o_scaled.to(o.dtype).bitcast(cutlass.Int32)

            # Both butterfly stages must run before any lane predicates its store (including D=248).
            p01 = cute.arch.shuffle_sync_bfly(x[1] if even_lane else x[0], 1)
            p23 = cute.arch.shuffle_sync_bfly(x[3] if even_lane else x[2], 1)
            y0 = x[0] if even_lane else p01
            y1 = p01 if even_lane else x[1]
            y2 = x[2] if even_lane else p23
            y3 = p23 if even_lane else x[3]
            p02 = cute.arch.shuffle_sync_bfly(y2 if low_pair else y0, 2)
            p13 = cute.arch.shuffle_sync_bfly(y3 if low_pair else y1, 2)
            words = (y0 if low_pair else p02, y1 if low_pair else p13, p02 if low_pair else y2, p13 if low_pair else y3)
            vec = cutlass.Vector.from_elements(words, cutlass.Int32).bitcast(o.dtype)
            store_col_in_cta = d_frag_pair * 16 + store_col
            if store_row_live and store_col_in_cta < head_dim_v:
                gO_ptr = o_ptr + store_head_off + store_q_seq_idx * o_seq_stride + store_col_in_cta
                if cutlass.const_expr(self.thd_varlen):
                    gO_ptr.store(vec, alignment=16)
                else:
                    if store_q_seq_idx < seqlen_q:
                        gO_ptr.store(vec, alignment=16)
                    else:
                        zero = cutlass.Int32(0)
                        gO_ptr.store(cutlass.Vector.from_elements((zero, zero, zero, zero), cutlass.Int32).bitcast(o.dtype), alignment=16)

        return tiles_loaded

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        o: cute.Tensor,
        lse: Optional[cute.Tensor],
        sinks: Optional[cute.Tensor],
        seq_q_lens: cute.Tensor,
        seq_kv_lens: cute.Tensor,
        tma_k_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_v_desc: cutlass.GridConstant[cuda.TensorMap],
        softmax_scale_log2: cutlass.Float32,
        n_q_tiles: cutlass.Int32,
        thd_origins=None,
        thd_origin_specs: cutlass.Constexpr = None,
        block_table=None,
        block_table_v=None,
        attn_scale=None,
    ) -> None:
        """SM120 FMHA prefill kernel.

        :param q: Query tensor.
        :param k: Key tensor.
        :param v: Value tensor.
        :param o: Output tensor.
        :param lse: fp32 log-sum-exp output — ``(B, H, Sq)`` dense; packed
            token-major ``(T, H)`` or head-major ``(H, head_stride)`` (per
            ``thd_lse_head_major``) under ``thd_varlen``; or ``None`` to
            compile the LSE store out (the DSL specializes on ``None``).
        :param sinks: ``(H,)`` fp32 per-Q-head sink logits; ``None`` iff the
            kernel is configured without ``has_sink``.
        :param seq_q_lens: Per-batch query lengths, or an unused dummy tensor.
        :param seq_kv_lens: Per-batch key/value lengths, or an unused dummy tensor.
        :param tma_k_desc: Tensor map descriptor for K.
        :param tma_v_desc: Tensor map descriptor for V.
        :param softmax_scale_log2: ``softmax_scale * log2(e)``, pre-folded host-side.
        """
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % cute.arch.WARP_SIZE
        warp = cute.arch.warp_idx()
        q_bits = None
        if cutlass.const_expr(attn_scale is not None):
            # A device-resident attn_scale (the host passes log2(e)): loaded once per CTA, any sign.
            softmax_scale_log2, q_flip, q_keep = device_scale_terms(softmax_scale_log2, attn_scale)
            q_bits = (q_flip, q_keep)

        # Shared-memory layout:
        #   sK: one kv_tile x head_tile_qk K tile
        #   sV: one kv_tile x head_tile_v V tile
        sKV = cutlass.Array(
            k.dtype,
            self.k_tile_elems + self.v_tile_elems,
            space=cutlass.AddressSpace.smem,
            alignment=128,
        )
        sK = sKV
        sV = sKV.subview(self.k_tile_elems)
        sQ = cutlass.Array(
            cutlass.Int32,
            self.num_compute_warps * self.q_smem_frags * 32 * 4,
            space=cutlass.AddressSpace.smem,
            alignment=16,
        )
        tma_mbar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
        k_tma_mbar = tma_mbar
        v_tma_mbar = tma_mbar.subview(1)

        # Initialize the TMA completion barriers before any load or compute warp
        # can touch the K/V pipeline.
        if warp == 0:
            if prims.elect_sync():
                prims.prefetch_tensormap(tma_k_desc.get_ptr())
                if cutlass.const_expr(not self.eager_page_prefetch):
                    prims.prefetch_tensormap(tma_v_desc.get_ptr())
                prims.mbarrier_init(k_tma_mbar, 1)
                prims.mbarrier_init(v_tma_mbar, 1)
        if cutlass.const_expr(self.eager_page_prefetch):
            if warp == 1:
                if prims.elect_sync():
                    prims.prefetch_tensormap(tma_v_desc.get_ptr())
        prims.fence_mbarrier_init()
        prims.barrier_cta_sync(0)

        if cutlass.const_expr(self.thd_varlen and THD_PERSISTENT):
            # Persistent grid: the launch is sized to the MACHINE, not to the
            # plan-time envelope, and each CTA pulls units from a device-side
            # counter until the live total runs out. That total depends on the
            # real sequence lengths, which never reach the host (issue #552), so
            # the setup launch computes it into the metadata buffer. Launching
            # more CTAs than there is work is harmless — the extra ones fail the
            # loop test and retire.
            _meta = cutlass.make_array_view(seq_kv_lens)
            _nb = THD_BATCH_OF_WORK_META_WORDS(seq_kv_lens.shape[0])
            _live = cutlass.Int32(_meta[4 * _nb + 2])
            _slot = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=16)
            _bidx, _, _ = cute.arch.block_idx()
            _uid = cutlass.Int32(_bidx)
            # K/V mbarrier parity is a CTA-lifetime count under a persistent
            # grid: the barriers are armed once above, so each unit picks the
            # phase up where the previous one left it.
            _phase = cutlass.Int32(0)
            # A split claims (unit, split) pairs, unit-major, so the splits of one
            # unit run side by side on the same Q rows.
            _total = _live * cutlass.Int32(self.split_kv) if cutlass.const_expr(self.split_kv > 1) else _live
            while _uid < _total:
                _unit = _uid
                _split = cutlass.Int32(0)
                if cutlass.const_expr(self.split_kv > 1):
                    _unit = _uid // cutlass.Int32(self.split_kv)
                    _split = _uid - _unit * cutlass.Int32(self.split_kv)
                _qt, _b, _h = thd_decode_unit_prefix(
                    _meta,
                    cutlass.Int32(_nb),
                    _unit,
                    cutlass.Int32(q.shape[2] // self.qh_per_kh if self.pack_gqa else q.shape[2]),
                    cutlass.Int32(self.tile_tokens),
                    self.is_causal,
                )
                _phase = _phase + self._run_unit(
                    q,
                    k,
                    v,
                    o,
                    lse,
                    sinks,
                    seq_q_lens,
                    seq_kv_lens,
                    tma_k_desc,
                    tma_v_desc,
                    softmax_scale_log2,
                    sK,
                    sV,
                    sQ,
                    k_tma_mbar,
                    v_tma_mbar,
                    lane,
                    warp,
                    _phase,
                    _split,
                    _split,
                    _qt,
                    _b,
                    _h,
                    thd_origins=thd_origins,
                    thd_origin_specs=thd_origin_specs,
                    block_table=block_table,
                    block_table_v=block_table_v,
                    q_bits=q_bits,
                )
                _uid = thd_claim_next(seq_kv_lens, cutlass.Int32(4 * _nb + 3), _slot, cutlass.Int32(tidx))
        else:
            q_tile_idx, batch_idx, head_idx = cute.arch.block_idx()
            # KV split rides the BATCH axis: grid.y = batch + split*B.  Q/K/V and
            # the per-batch seqlens must use the REAL batch; only the O/LSE
            # partial slot uses the composite.  Folds away at split_kv == 1.
            split_idx = cutlass.Int32(0)
            o_batch_idx = batch_idx
            if cutlass.const_expr(self.split_kv > 1):
                n_batch_real = cutlass.Int32(q.shape[0])
                split_idx = batch_idx // n_batch_real
                batch_idx = batch_idx % n_batch_real
                o_batch_idx = split_idx * n_batch_real + batch_idx
            if cutlass.const_expr(self.sched_policy != SCHED_NATURAL):
                _n_qh = cutlass.Int32((q.shape[2] // self.qh_per_kh if self.pack_gqa else q.shape[2]))
                _n_batch = cutlass.Int32(self.thd_batch if cutlass.const_expr(self.thd_varlen) else q.shape[0])
                if cutlass.const_expr(self.sched_policy == SCHED_LPT_L2):
                    q_tile_idx, head_idx, batch_idx = lpt_l2_tile_coords(
                        q_tile_idx,
                        _n_qh,
                        _n_batch,
                        n_q_tiles,
                        _n_qh // cutlass.Int32(k.shape[2]),
                        cutlass.Int32(k.shape[1]),
                        (self.head_tile_qk + self.head_tile_v) * self.in_dtype.width // 8,
                        SCHED_L2_BUDGET_BYTES,
                    )
                else:
                    q_tile_idx, head_idx, batch_idx = lpt_tile_coords(q_tile_idx, _n_qh, _n_batch, n_q_tiles)
                o_batch_idx = batch_idx
            elif cutlass.const_expr(self.is_causal):
                # Diagonal-bounded work grows with the Q tile. Launch long tiles
                # first to avoid leaving a few expensive CTAs in the final
                # scheduler waves (right-band graphs share the causal shape).
                grid_q, _, _ = cute.arch.grid_dim()
                q_tile_idx = grid_q - q_tile_idx - 1
            if cutlass.const_expr(self.thd_varlen):
                # blockIdx.y is a RANK, not a batch: the remap puts the longest
                # sequences on the low CTA ids so they dispatch first, leaving
                # the ragged tail of the launch to short sequences whose
                # over-length tiles retire without work.
                _m = cutlass.make_array_view(seq_kv_lens)
                _n = THD_BATCH_OF_WORK_META_WORDS(seq_kv_lens.shape[0])
                batch_idx = cutlass.Int32(_m[3 * _n + 2 + batch_idx])
                o_batch_idx = batch_idx
            self._run_unit(
                q,
                k,
                v,
                o,
                lse,
                sinks,
                seq_q_lens,
                seq_kv_lens,
                tma_k_desc,
                tma_v_desc,
                softmax_scale_log2,
                sK,
                sV,
                sQ,
                k_tma_mbar,
                v_tma_mbar,
                lane,
                warp,
                cutlass.Int32(0),
                split_idx,
                o_batch_idx,
                q_tile_idx,
                batch_idx,
                head_idx,
                thd_origins=thd_origins,
                thd_origin_specs=thd_origin_specs,
                block_table=block_table,
                block_table_v=block_table_v,
                q_bits=q_bits,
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
        softmax_scale_log2: cutlass.Float32,
        thd_max_sq: cutlass.Int32,
        thd_q_lens: Optional[cute.Tensor],
        thd_kv_lens: Optional[cute.Tensor],
        thd_lens_form: Optional[cutlass.Int32],
        thd_n_ctas: cutlass.Int32,
        stream: cuda_driver.CUstream,
        prepared: cutlass.Constexpr[bool] = False,
        thd_origins=None,
        thd_origin_specs: cutlass.Constexpr = None,
        k_pool: Optional[cute.Tensor] = None,
        v_pool: Optional[cute.Tensor] = None,
        block_table: Optional[cute.Tensor] = None,
        block_table_v: Optional[cute.Tensor] = None,
        attn_scale: Optional[cute.Tensor] = None,
    ) -> None:
        """Launch the SM120 cutlass FMHA kernel.

        :param q: Query tensor with shape ``(B, Sq, H, D)``.
        :param k: Key tensor with shape ``(B, Sk, H, D)``.
        :param v: Value tensor with shape ``(B, Sk, H, D)``.
        :param o: Output tensor with shape ``(B, Sq, H, D)``.
        :param lse: fp32 log-sum-exp output — ``(B, H, Sq)`` dense; packed
            token-major ``(T, H)`` or head-major ``(H, head_stride)`` (per
            ``thd_lse_head_major``) under ``thd_varlen``; or ``None`` to
            compile the LSE store out entirely (no dummy buffer needed).
        :param sinks: ``(H,)`` fp32 per-Q-head sink logits; must be ``None``
            exactly when the kernel is configured without ``has_sink``.
        :param seq_q_lens: Per-batch query lengths, or an unused dummy tensor.
        :param seq_kv_lens: Per-batch key/value lengths, or an unused dummy tensor.
        :param softmax_scale_log2: ``softmax_scale * log2(e)``.
        :param thd_max_sq: THD only: the PLAN-TIME declared S_q envelope (it
            sizes the per-sequence grid without entering the compile cache
            key; every runtime length is bounded by it, and tiles past a
            sequence's real length drain without loads or stores); 0 /
            ignored when dense.
        :param thd_q_lens: THD only: the CALLER's Q length tensor — (B,)
            per-batch lengths or (B+1,) cu prefix sums — consumed by the
            setup kernel's device-side metadata build (issue #552). None
            (folded out of the ABI) when dense.
        :param thd_kv_lens: THD only: same for the KV side.
        :param thd_lens_form: THD only: runtime bitmask — bit 0: Q is cu,
            bit 1: KV is cu.
        :param stream: CUDA stream used for the launch.
        """
        head_dim_qk = q.shape[3]
        head_dim_v = v.shape[3]
        if cutlass.const_expr(head_dim_qk != k.shape[3] or round_up_head_tile(head_dim_qk) != self.head_tile_qk):
            raise ValueError("runtime Q/K head dimensions must round up (by the head-tile granule) to the kernel head_tile_qk")
        if cutlass.const_expr(head_dim_v != o.shape[3] or round_up_head_tile(head_dim_v) != self.head_tile_v):
            raise ValueError("runtime V/O head dimensions must round up (by the head-tile granule) to the kernel head_tile_v")
        if cutlass.const_expr(head_dim_qk % 8 != 0 or head_dim_v % 8 != 0):
            raise ValueError("head dimensions must be multiples of 8 (TMA 16-byte global-stride rule at 2 B/elem)")

        # The pointer entry is validated by the shared prepared binder; tensor callers
        # retain the original trace-time geometry and layout checks.
        if cutlass.const_expr(not prepared):
            # THD compiles the token extents DYNAMIC (mode 1 is a symbol, not an
            # int), so only statically-known modes can be compared at trace time;
            # the adapter builds the ragged views from shared totals, so the
            # dynamic seq extents match by construction.
            def _static_neq(a, b):
                return isinstance(a, int) and isinstance(b, int) and a != b

            # Under KV split, O is the split-major PARTIAL workspace: its batch mode
            # is B*SPLIT_KV while Q/K/V keep the real batch, so O's batch is checked
            # against that multiple rather than against Q's.
            if cutlass.const_expr(
                _static_neq(q.shape[0], k.shape[0])
                or any(_static_neq(a, b) for a, b in zip(k.shape[:3], v.shape[:3]))
                or _static_neq(q.shape[0] * self.split_kv, o.shape[0])
                or _static_neq(q.shape[1], o.shape[1])
                or _static_neq(q.shape[2], o.shape[2])
                or q.shape[2] % k.shape[2] != 0
                or (isinstance(q.shape[2], int) and isinstance(k.shape[2], int) and q.shape[2] != k.shape[2] * self.qh_per_kh)
            ):
                raise ValueError("runtime Q/K/V/O batch, sequence, or head geometry mismatch")
            for name, tensor in (("Q", q), ("K", k), ("V", v), ("O", o)):
                if cutlass.const_expr(not self.is_layout_supported(tensor.shape, tensor.stride)):
                    raise ValueError(
                        f"{name} layout is not supported: BSHD with the head dim innermost-contiguous "
                        f"and non-overlapping seq/head strides that are multiples of 8 elements "
                        f"(compact or padded); got shape {tuple(tensor.shape)} stride {tuple(tensor.stride)}"
                    )
            if cutlass.const_expr(lse is not None):
                if cutlass.const_expr(self.thd_varlen):
                    # The packed token total (q.shape[1]) is DYNAMIC under THD, so
                    # only the static modes are trace-checkable; head_stride >= T
                    # and the (T, H) extent are validated by the adapter at
                    # execute, which builds both views from the same total.
                    if cutlass.const_expr(self.thd_lse_padded):
                        if cutlass.const_expr(len(lse.shape) != 3):
                            raise ValueError("padded THD LSE must be rank-3 (B, H, s_max)")
                    elif cutlass.const_expr(self.thd_lse_head_major):
                        if cutlass.const_expr(lse.shape[0] != q.shape[2]):
                            raise ValueError("head-major THD LSE must have shape (H, head_stride) with head_stride >= T")
                        if cutlass.const_expr(lse.stride != (lse.shape[1], 1)):
                            raise ValueError("head-major THD LSE must be compact row-major")
                    else:
                        if cutlass.const_expr(lse.shape[1] != q.shape[2]):
                            raise ValueError("THD LSE must have shape (T, H)")
                        if cutlass.const_expr(lse.stride != (q.shape[2], 1)):
                            raise ValueError("THD LSE must be compact token-major")
                else:
                    # Under KV split the LSE is the split-major partial workspace,
                    # batch mode B*SPLIT_KV (same as O).
                    if cutlass.const_expr(lse.shape != (q.shape[0] * self.split_kv, q.shape[2], q.shape[1])):
                        raise ValueError("LSE must have shape (B * split_kv, H, Sq)")
            if cutlass.const_expr(self.has_sink != (sinks is not None)):
                raise ValueError("sinks must be provided exactly when the kernel is configured with has_sink")
            if cutlass.const_expr(sinks is not None and sinks.shape != (q.shape[2],)):
                raise ValueError("sinks must have shape (H,)")
            if cutlass.const_expr(self.thd_varlen):
                if cutlass.const_expr(q.shape[0] != 1):
                    raise ValueError("THD Q/K/V/O must be packed batch-1 views")
                if cutlass.const_expr(seq_kv_lens.shape != (THD_WORK_META_WORDS(self.thd_batch),)):
                    raise ValueError("THD seq_kv_lens must be the (THD_WORK_META_WORDS(B),) metadata tensor")

        # Split D into I contiguous C-element chunks while preserving the
        # per-tensor TMA descriptor over the compact (B, S, H, D) storage.
        #
        # Exact head dim (the common case): a rank-5 view pre-splits D into
        # swizzle-span chunks as a descriptor dimension — dims (B, H, I, S, C)
        # with D = I * C, TMA order (C, S, I, H, B) — so ONE copy covers the
        # whole tile (the fast path; ~1-2% speedup upon exact-dim workloads).
        #
        # Envelope head dim (actual d < compile-time tile): the head boundary
        # must be a single descriptor dimension for TMA's per-dimension bounds
        # check to zero-fill past it, so a rank-4 view keeps the ACTUAL extent
        # innermost — TMA order (D, S, H, B) — and load_one_kv_tile steps the
        # head coordinate per swizzle-span chunk.
        # K/V TMA layouts read the TENSORS' strides (batch/seq/head), not
        # packed recomputations: a THD view may declare a wider token stride
        # (e.g. a K/V slice of a kv-interleaved [T, 2, H, D] buffer), and TMA
        # encodes it directly (interior strides must be 16-byte multiples;
        # check_support declines declarations TMA cannot express).
        def kv_tma_desc(t, head_dim, head_tile, swizzle, swizzle_chunks, swizzle_chunk_elems):
            if cutlass.const_expr(head_dim == head_tile):
                layout = cute.make_layout(
                    (t.shape[0], t.shape[2], swizzle_chunks, t.shape[1], swizzle_chunk_elems),
                    stride=(t.stride[0], t.stride[2], swizzle_chunk_elems, t.stride[1], 1),
                )
                box = (1, 1, swizzle_chunks, self.kv_tile, swizzle_chunk_elems)
                stride_order = (4, 3, 2, 1, 0)
            else:
                layout = cute.make_layout(
                    (t.shape[0], t.shape[2], t.shape[1], head_dim),
                    stride=(t.stride[0], t.stride[2], t.stride[1], 1),
                )
                box = (1, 1, self.kv_tile, swizzle_chunk_elems)
                stride_order = (3, 2, 1, 0)
            return cuda.create_tensor_map_tiled_from_view(
                cute.make_tensor(t.iterator, layout),
                box_dims=box,
                stride_order=stride_order,
                swizzle=swizzle,
            )

        def pool_tma_desc(t, head_dim, swizzle, swizzle_chunk_elems):
            # (n_pages, page_size, H, D) pool with its own (page, row, head) strides; HND or NHD alike.
            layout = cute.make_layout((t.shape[0], t.shape[2], t.shape[1], head_dim), stride=(t.stride[0], t.stride[2], t.stride[1], 1))
            return cuda.create_tensor_map_tiled_from_view(
                cute.make_tensor(t.iterator, layout),
                box_dims=(1, 1, self.page_box_rows, swizzle_chunk_elems),
                stride_order=(3, 2, 1, 0),
                swizzle=swizzle,
            )

        if cutlass.const_expr(self.page_size > 0):
            tma_k_desc = pool_tma_desc(k_pool, head_dim_qk, self.k_tma_swizzle, self.k_swizzle_chunk_elems)
            tma_v_desc = pool_tma_desc(v_pool, head_dim_v, self.v_tma_swizzle, self.v_swizzle_chunk_elems)
        else:
            tma_k_desc = kv_tma_desc(k, head_dim_qk, self.head_tile_qk, self.k_tma_swizzle, self.k_tma_swizzle_chunks, self.k_swizzle_chunk_elems)
            tma_v_desc = kv_tma_desc(v, head_dim_v, self.head_tile_v, self.v_tma_swizzle, self.v_tma_swizzle_chunks, self.v_swizzle_chunk_elems)
        # Prepared THD carries the current batch in the metadata extent; tensor
        # entries retain their compile-time batch. Device readers already derive
        # the same batch from this layout, so setup and consumers stay in step.
        thd_batch = THD_BATCH_OF_WORK_META_WORDS(seq_kv_lens.shape[0]) if cutlass.const_expr(prepared and self.thd_varlen) else self.thd_batch
        if cutlass.const_expr(self.thd_varlen):
            # Build the [kv|cu_q|cu_k|remap|live|ctr] metadata buffer DEVICE-side
            # from the caller's length tensors (no host cumsum, no H2D — issue
            # #552); the main kernel launched after it on this stream reads it.
            build_thd_meta_kernel(
                seq_kv_lens,
                thd_q_lens,
                thd_kv_lens,
                thd_lens_form,
                cutlass.Int32(thd_batch),
                cutlass.Int32(q.shape[2] // self.qh_per_kh if self.pack_gqa else q.shape[2]),
                cutlass.Int32(self.tile_tokens),
                thd_n_ctas,
                True,  # work_prefix: the unit decode binary-searches the prefix (THD_WORK_META_WORDS(B) metadata)
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        # Grid geometry. THD: ceil(max_seq_q / tile_tokens) tiles per sequence over the
        # REAL batch count (the packed view's batch mode is 1); tiles past a shorter
        # sequence's length drain without work. NOTE thd_max_sq is a __call__
        # argument in this base, not a member.
        # Dense: ceil(S_q / tile_tokens) Q tiles per head; PackGQA puts H_q/G packed
        # heads on the head axis.
        n_q_tiles = ceil_div(thd_max_sq if cutlass.const_expr(self.thd_varlen) else q.shape[1], self.tile_tokens)
        n_batch = thd_batch if cutlass.const_expr(self.thd_varlen) else q.shape[0]
        n_head = q.shape[2] // self.qh_per_kh if self.pack_gqa else q.shape[2]
        # LPT / LPT_L2 flatten the 3-D grid so the decode can order the whole tile
        # set globally (heaviest causal rows first); NATURAL keeps the zero-overhead
        # 3-D grid. The kernel receives n_q_tiles so its decode uses the same value.
        if cutlass.const_expr(self.sched_policy != SCHED_NATURAL):
            grid = (n_q_tiles * n_batch * n_head, 1, 1)
        else:
            # KV split rides the batch axis: y = batch + split*B (config_sm120
            # allows split_kv > 1 only under NATURAL, whose 3-D grid has one).
            grid = (n_q_tiles, n_batch * self.split_kv, n_head)
        # Persistent THD: a flat, machine-sized grid -- the unit a CTA works on
        # comes from the claim counter, not from its block index.
        _persistent = self.thd_varlen and THD_PERSISTENT
        if cutlass.const_expr(_persistent):
            grid = (thd_n_ctas, cutlass.Int32(1), cutlass.Int32(1))
        self.kernel(
            q,
            k,
            v,
            o,
            lse,
            sinks,
            seq_q_lens,
            seq_kv_lens,
            tma_k_desc,
            tma_v_desc,
            softmax_scale_log2,
            cutlass.Int32(n_q_tiles),
            thd_origins=thd_origins,
            thd_origin_specs=thd_origin_specs,
            block_table=block_table,
            block_table_v=block_table_v,
            attn_scale=attn_scale,
        ).launch(
            grid=grid,
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )


# Profilers and nsys report the owning engine's name; a symbol change, not a program change.
SM120FusedMultiHeadAttentionForward.kernel.set_name_prefix(f"cudnn_{_implementation_contract.NAME}")


@lru_cache(maxsize=None)
def compile(  # noqa: A001
    compute_capability: tuple[int, int],
    b: int = 1,
    qh: int = 1,
    kh: int = 1,
    sq: int = 128,
    skv: int = 128,
    d_qk: int = 128,
    d_v: int = 128,
    has_lse: bool = True,
    lse_head_major: bool = False,
    lse_head_stride: int = 0,
    lse_padded_rows: int = 0,
    q_stride: Optional[tuple[int, int, int, int]] = None,
    k_stride: Optional[tuple[int, int, int, int]] = None,
    v_stride: Optional[tuple[int, int, int, int]] = None,
    o_stride: Optional[tuple[int, int, int, int]] = None,
    lse_stride: Optional[tuple[int, int, int]] = None,
    prepared: bool = True,
    persistent_ctas: int = 0,
    thd_origin_specs=None,
    has_device_scale: bool = False,
) -> Callable:
    """Compile the dense/packed pointer host; geometry binds at execution. ``has_device_scale`` (appended): the kernel loads
    a device-resident FP32 attn_scale per CTA (any sign); the host's scale_softmax_log2 is then log2(e)."""

    # Head dims that do not tile to (256, 256) belong to sm120/f16_general/kernel.py.
    _cache_key = _template_key(globals(), locals(), "compile")
    if not prepared or any(st is not None for st in (q_stride, k_stride, v_stride, o_stride)):
        raise ValueError("SM120 tensor compilation was retired; bind runtime strides through the prepared pointer entry")
    if pick_flavor(d_qk, d_v, fp8=False) != D256_FLAVOR:
        raise ValueError(f"SM120 SDPA d256 kernel: head dims ({d_qk}, {d_v}) do not tile to {D256_FLAVOR}")
    if PARAMS.dtype_kv != -1:
        raise NotImplementedError("SM120 D256 template pages FP16/BF16 K/V only; FP8 pages widen on the decode tile")
    if has_device_scale and PARAMS.negate_scores:
        raise ValueError("a device attn_scale carries its own sign; a compiled negative scale declines it")
    kernel = SM120FusedMultiHeadAttentionForward(
        in_dtype=STORAGE_DTYPE,
        out_dtype=STORAGE_DTYPE,
        is_causal=PARAMS.window_right is not None,
        sched_policy=PARAMS.sched_policy,
        bottom_right=PARAMS.bottom_right,
        window_size_left=PARAMS.window_left,
        window_size_right=PARAMS.window_right,
        seq_q_lens_present=PARAMS.seq_q_lens_present,
        seq_kv_lens_present=PARAMS.seq_kv_lens_present,
        has_sink=PARAMS.has_sink,
        stats_log2=PARAMS.stats_log2,
        thd_varlen=PARAMS.thd_varlen,
        thd_batch=b,
        thd_lse_head_major=lse_head_major,
        thd_lse_padded=bool(lse_padded_rows),
        head_tile_qk=D256_FLAVOR[0],
        head_tile_v=D256_FLAVOR[1],
        q_tile=PARAMS.q_tile,
        kv_tile=PARAMS.kv_tile,
        split_kv=PARAMS.split_kv,
        pack_gqa=PARAMS.pack_gqa,
        qh_per_kh=qh // kh,
        page_size=PARAMS.page_size,
    )
    return _compile_prepared_host(
        kernel,
        STORAGE_DTYPE,
        qh,
        kh,
        d_qk,
        d_v,
        has_lse,
        persistent_ctas,
        _cache_key,
        thd_max_sq=sq if PARAMS.thd_varlen else 0,
        thd_origin_specs=thd_origin_specs,
        has_device_scale=has_device_scale,
    )
