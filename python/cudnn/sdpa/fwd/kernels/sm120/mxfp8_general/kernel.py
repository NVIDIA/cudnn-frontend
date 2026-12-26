# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
A fused multi-head attention (FMHA) block-scaled MXFP8 (e4m3 / e5m2) kernel for
the NVIDIA Blackwell GeForce (SM120 / SM121).

A dedicated TMA load warp, GMEM-direct Q, fp32 online softmax in registers, a
right-to-left masked KV walk and P kept in registers, with every MMA lowered to
``mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32``
(``tile_dsl.mma.mma_m16n8k32_mxf8_f32``):

- Q/K/V arrive PRE-QUANTIZED e4m3/e5m2 with one E8M0 scale per 32 elements
  (Q/K along D, V along S) in the F8_128x4 atom order (``sdpa/kernels/_mxfp8_sf.py``).
  There are no per-tensor descales; ``scale_softmax``, the 2**-8 P-cast
  inverse and a block-scaled O's optional global ``scale_o`` are the only
  scalar factors.
- Q scales load GMEM-direct into one 32-bit register per 128-column plane
  (lane ``t`` holds row ``t // 4 + 8 * (t % 2)``, the MMA's A-scale lane).
- The load warp bulk-copies the 128-row K scale tile and the V scale tile that
  cover each K/V tile into SMEM on the K/V mbarriers. A 64-key tile reads the
  half of its 128-row tile. K scales are read as one 32-bit word (four D
  blocks) per 16-key fragment pair and plane; V scales as one byte per k32
  step and 8-column block, which keeps two scale registers live instead of a
  word per column held across the k32 steps.
- K B-fragments: byte-preserving ``ldmatrix.m8n8.x4.b16``; V B-fragments: the
  8-bit transposed ``ldmatrix.m16n16.x2.trans.b8``, register map (0, 2, 1, 3).
- P: fp32 softmax output packed to the INPUT fp8 dtype with a baked 2**8 cast
  bias and the unit block scale (E8M0 127); the k32 C->A fragment-column
  mismatch is an exchange inside each thread quad (two ``shfl.sync`` and one
  ``prmt`` in ``mma_pv``).
- Rows past the valid Q length use the unit Q scale, and 32-key V blocks
  wholly past the valid KV length use the unit V scale, so stored pad scales
  (possibly NaN encodings) cannot reach O.
- O may be FP16 / BF16 / E4M3 / E5M2: 2-byte O rides the stmatrix staging
  epilogue; fp8 O takes a direct GMEM quantizing store. A block-scaled MXFP8 O
  (E4M3 with one UE8M0 scale per 32 d elements, written to ``sf_o`` in the
  F8_128x4 order) quantizes each 32-column block in that store, after an
  optional global ``scale_o``. The NVFP4 O is per-tensor FP8 only.
- ``Amax_O`` (max ``|O|`` pre-cast) is produced via bitcast-int32 atomic max on
  a 1-element Int32 buffer the host pre-zeros on the launch stream.

Constraints:
- Input dtype: e4m3 or e5m2 (the MMA tag and the P quantization target follow it)
- Head TILES are multiples of 32 between 32 and 256, inclusive; actual head
  dims may be smaller multiples of 16 (TMA 16-byte global-stride rule at
  1 byte/elem) -- TMA zero-fills the pad columns (the head-dim ENVELOPE)
- Q heads must be divisible by the number of K/V heads
- Q/K/V/O use BSHD storage with declared strides, compact or padded in 16-byte
  multiples (THD binds ``(1, T, H, D)`` views)
- Supported CTA Q/KV tiles are 128 or 64
- Optional per-Q-head attention-sink logits folded into the softmax
  denominator: the sink is a virtual column with no V row -- it rescales O
  and enters the LSE.
- THD (ragged) is supported with token-major or head-major Stats
- Dense scale tensors are ``(B, H, ceil(S / 128), tile_bytes)``; V scale
  planes are plane-major across the whole tensor (``B * H_kv * tiles`` atoms
  apart). THD packs each sequence's tiles along the tile axis of a batch-1
  view, in ``cu_seqlens`` order, with the planes of one V tile contiguous.
"""

from cudnn.frost.compiled_cache import template_key as _template_key
from cudnn.sdpa.fwd.kernels.sm120.prepared_mxfp8_host import compile_host as _compile_prepared_host, host as _host_prepared
from functools import partial
from types import SimpleNamespace
from typing import Callable, Optional, Type

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.experimental.cuda as cuda
import cutlass.cute as cute
from cudnn.sdpa.fwd.kernels._quantized import _initialize_split_amax

from cutlass.experimental import primitives as prims
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2, DTYPE_FP16, DTYPE_O_MXFP8, O_BLOCK_SCALE_BY_DTYPE
from cudnn.frost.tile_dsl.mma import mma_m16n8k32_mxf8_f32
from cudnn.frost.tile_dsl.pointwise import amax_to_ue8m0_rp, fp32_to_fp8x2, pack_fp8x2_pairs
from cudnn.frost.tile_dsl.sf_layout import SF_ATOM_BYTES, SF_ATOM_ROWS, sf_atom_byte
from cudnn.frost.tile_dsl.scheduler import (
    SCHED_LPT_L2,
    SCHED_NATURAL,
    lpt_tile_coords,
    lpt_l2_tile_coords,
)
from cudnn.frost.tile_dsl.swizzle import swizzle_xor
from cudnn.sdpa.fwd.kernels.thd_helpers import (
    build_thd_meta_kernel,
    sanitize_v_tail,
    thd_claim_next,
    THD_BATCH_OF_WORK_META_WORDS,
    thd_decode_unit_prefix,
    THD_SETUP_THREADS,
)
from cudnn.sdpa.fwd.kernels.sm120._common import (
    thd_row_origin,
    SCHED_L2_BUDGET_BYTES,
    ceil_div,
    nvvm_threadquad_reduction_max,
    nvvm_threadquad_reduction_sum,
    sfo_atom_offset,
)
from cudnn.sdpa.fwd.config_sm120 import (
    FP8_HEAD_TILE_GRANULE,
    SEQ_KV_TILES as _SEQ_KV_TILES,
    SEQ_Q_TILES as _SEQ_Q_TILES,
    FP8_GENERAL_HEAD_TILES as _FP8_GENERAL_HEAD_TILES,
    TemplateParams,
    mxfp8_sf_tile_bytes,
    register_budgets,
    validate_params,
)

from cudnn.sdpa.fwd.kernels.sm120.mxfp8_general import contract as _implementation_contract

TEMPLATE_NAME = _implementation_contract.TEMPLATE_NAME

# Runtime dense KV extents retain rightmost-tile masking.
PREPARED_KV_TAIL_NATIVE = True

# The FROST loader injects one immutable specialization before executing this
# module. A direct import uses dense e4m3 defaults.
PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams(dtype_qkv=DTYPE_E4M3))

# P -> fp8 cast bias (BAKED constant). P is quantized as P * 2**P_CAST_LOG2_SCALE
# via the exp2 bias under the unit block scale: the online softmax adopts every
# new row max, so P <= 1 and the cast peaks at 2^8 = 256, below the e4m3
# maximum of 448. P is relative to the row max, not normalized, so in a peaked
# long row the other keys sit far below 1/S; the cast keeps them while P * 2^8
# reaches half of e4m3's smallest subnormal (2^-10), i.e. down to P = 2^-18,
# about 12.5 nats below the max. row_sum accumulates in the same 2^8-scaled
# units and is de-scaled by the EXACT 2^-8 before the finalize paths (sink mix,
# rcp, LSE, zero-row guards run on bit-identical true sums); the O leg's 2^8 is
# cancelled by O_SCALE.
P_CAST_LOG2_SCALE = 8.0
# The O factor: block scales replace the per-tensor descales, and a
# block-scaled O multiplies in its optional global scale_o at launch. The kernel
# takes it as a runtime ``o_scale`` argument rather than a folded constant: the
# folded form changes how the PV loop forms its V shared-memory addresses, which
# runs slower at some head tiles.
O_SCALE = 2.0**-P_CAST_LOG2_SCALE
# MXFP8 SF constants -- E8M0 scale factor, 32 elems share one SF (the K of one
# block-scaled m16n8k32 MMA).
BLOCK_SCALE_BLOCK_SIZE = 32
validate_params(
    PARAMS,
    allowed_dtypes=(DTYPE_E4M3, DTYPE_E5M2),
    allowed_o_dtypes=(DTYPE_E4M3, DTYPE_E5M2, DTYPE_BF16, DTYPE_FP16, DTYPE_O_MXFP8),
    allow_right_band=True,
)

IN_DTYPE = cutlass.Float8E4M3FN if PARAMS.dtype_qkv == DTYPE_E4M3 else cutlass.Float8E5M2
# The MXFP8 O code stores E4M3 with its per-block scale factors in a separate SF_O buffer.
OUT_DTYPE = {
    DTYPE_E4M3: cutlass.Float8E4M3FN,
    DTYPE_E5M2: cutlass.Float8E5M2,
    DTYPE_BF16: cutlass.BFloat16,
    DTYPE_FP16: cutlass.Float16,
    DTYPE_O_MXFP8: cutlass.Float8E4M3FN,
}[PARAMS.dtype_o]
O_BLOCK_SCALE = O_BLOCK_SCALE_BY_DTYPE[PARAMS.dtype_o]  # 0 / 32 d-elements per scale
if O_BLOCK_SCALE and (PARAMS.thd_varlen or PARAMS.seq_q_lens_present or PARAMS.split_kv > 1 or PARAMS.pack_gqa):
    raise ValueError("SM120 SDPA MXFP8: block-scaled O serves dense, untrimmed, unsplit, unpacked graphs only")

# THD only: pull units from a device-side counter over a machine-sized grid
# instead of launching the plan-time envelope as a padded rectangle. The
# envelope scales with the DECLARED S_q, so on ragged batches most of that
# rectangle is tiles no sequence owns.
#
# This is what made the K/V consumer barriers have to balance per unit (see the
# drain in _run_unit): a CTA here runs the tile range of several units in turn.
THD_PERSISTENT = True


def round_up_head_tile(d: int) -> int:
    """Smallest supported head TILE covering an actual head dim ``d``."""
    return ceil_div(d, FP8_HEAD_TILE_GRANULE) * FP8_HEAD_TILE_GRANULE


fmul2 = partial(prims.mul_packed_f32x2, ftz=False, rnd=prims.FPRoundingMode.RN)
fma2 = partial(prims.fma_packed_f32x2, ftz=False, rnd=prims.FPRoundingMode.RN)


# Four E8M0 unit scales (2**0 = 127), one per byte of a scale register.
SF_UNIT_X4 = 0x7F7F7F7F


# ---------------------------------------------------------------------------
# Main kernel class
# ---------------------------------------------------------------------------


class SM120FusedMultiHeadAttentionForward:
    """Configure and launch the SM120/SM121 block-scaled MXFP8 FMHA prefill kernel."""

    SEQ_Q_TILES = _SEQ_Q_TILES
    SEQ_KV_TILES = _SEQ_KV_TILES
    SUPPORTED_HEAD_TILES = _FP8_GENERAL_HEAD_TILES
    MMA_TILER = (16, 8, 32)  # mma.sync.aligned.kind::mxf8f6f4.block_scale.m16n8k32

    def __init__(
        self,
        in_dtype: Type[cutlass.Numeric] = cutlass.Float8E4M3FN,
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
        thd_lse_head_major: bool = False,
        thd_lse_padded: bool = False,
        thd_batch: int = 1,
        head_tile_qk: int = 128,
        head_tile_v: int = 128,
        kv_tile: int = SEQ_KV_TILES[0],
        q_tile: int = SEQ_Q_TILES[0],
        pack_gqa: bool = False,
        qh_per_kh: int = 1,
        stats_log2: bool = False,
        o_block_scale: int = 0,
        sfo_geometry: Optional[tuple[int, int, int, int]] = None,
    ):
        """Initialize the FMHA prefill kernel configuration.

        ``o_block_scale`` (0 / 32): block-scaled O epilogue. 32 = E4M3 O with
        one UE8M0 scale per 32 d elements, written to the ``sf_o`` buffer in
        the F8_128x4 atom order; ``sfo_geometry`` fixes that buffer's layout
        for a prepared plan.

        :param in_dtype: Q/K/V element type, Float8E4M3FN or Float8E5M2.
            Selects the MMA operand tag and the P-quantization target (P is
            quantized at the input dtype); TMA/ldmatrix/swizzle are
            byte-oriented and do not care.
        :param out_dtype: O element type: Float16, BFloat16, Float8E4M3FN,
            or Float8E5M2. 2-byte types ride the stmatrix staging epilogue;
            fp8 takes the direct quantizing-store one.
        :param is_causal: Apply an upper causal bound to QK.
        :param bottom_right: Shift the causal diagonal by ``Skv - Sq``.
        :param window_size_left: Inclusive left-window offset, or ``None``.
        :param window_size_right: Widen the causal diagonal to the right by
            R columns (keep ``j <= diag + R``, inclusive), or ``None``. The
            loader maps ``window_right`` to ``is_causal=(window_right is not
            None)`` plus this widening.
        :param seq_q_lens_present: Read per-batch query lengths at runtime.
        :param seq_kv_lens_present: Read per-batch key/value lengths at runtime.
        :param has_sink: Fold the per-Q-head sink logit from the ``sinks``
            tensor into the softmax denominator; when ``False`` the ``sinks``
            argument is an unused dummy.
        :param thd_varlen: THD (ragged) mode — Q/K/V/O and LSE are fully
            packed batch-1 views, ``seq_kv_lens`` is the
            ``[seq_kv(B) | cu_q(B+1) | cu_k(B+1)]`` metadata tensor, and the
            grid covers ``ceil(thd_max_sq / q_tile)`` tiles per sequence.
        :param thd_batch: THD only: the real sequence count B.
        :param head_tile_qk: Q/K head TILE (the QK^T contraction width). Must
            be a multiple of 32 between 32 and 256, inclusive. The ACTUAL head
            dim may be any multiple of 16 up to the tile — the TMA descriptors
            keep the actual extents and zero-fill the pad columns.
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
        """

        if in_dtype not in (cutlass.Float8E4M3FN, cutlass.Float8E5M2):
            raise ValueError("in_dtype must be Float8E4M3FN or Float8E5M2")
        if out_dtype not in (cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2):
            raise ValueError("out_dtype must be Float16, BFloat16, Float8E4M3FN, or Float8E5M2")
        if qh_per_kh < 1:
            raise ValueError(f"qh_per_kh ({qh_per_kh}) must be >= 1")
        if pack_gqa and qh_per_kh > q_tile:
            raise ValueError(f"qh_per_kh ({qh_per_kh}) must not exceed q_tile ({q_tile}) when pack_gqa is enabled")
        if pack_gqa and thd_varlen:
            raise ValueError("PackGQA is dense-only (THD keeps the unpacked path)")
        if thd_varlen and thd_batch < 1:
            raise ValueError("thd_varlen requires thd_batch >= 1")
        if o_block_scale not in (0, 32):
            raise ValueError(f"o_block_scale must be 0 or 32 (MXFP8 O); got {o_block_scale}")
        if o_block_scale:
            if out_dtype != cutlass.Float8E4M3FN:
                raise ValueError("block-scaled O stores E4M3 (out_dtype Float8E4M3FN)")
            if head_tile_v % o_block_scale != 0:
                raise ValueError(f"head_tile_v ({head_tile_v}) must be a multiple of the O scale block ({o_block_scale})")
            if thd_varlen or pack_gqa or split_kv > 1 or seq_q_lens_present:
                raise ValueError("block-scaled O serves dense, untrimmed, unsplit, unpacked graphs only")
        for tile_name, tile in (("head_tile_qk", head_tile_qk), ("head_tile_v", head_tile_v)):
            if tile not in _FP8_GENERAL_HEAD_TILES:
                raise ValueError(
                    f"{tile_name} must be a multiple of {FP8_HEAD_TILE_GRANULE} between "
                    f"{_FP8_GENERAL_HEAD_TILES[0]} and {_FP8_GENERAL_HEAD_TILES[-1]}, got {tile}"
                )
        self.in_dtype = in_dtype
        self.out_dtype = out_dtype
        self.is_causal = is_causal
        self.sched_policy = sched_policy
        self.bottom_right = bottom_right
        self.window_size_left = window_size_left
        # The band only TRANSLATES the diagonal (frontier width is
        # R-independent); masking sites add the widening, mask_steps keys off
        # diag_shifted. 0 = plain causal.
        self.window_right = window_size_right if window_size_right is not None else 0
        self.seq_q_lens_present = seq_q_lens_present
        self.seq_kv_lens_present = seq_kv_lens_present
        self.has_sink = has_sink
        self.stats_log2 = stats_log2
        self.thd_varlen = thd_varlen
        # KV split: SPLIT_KV CTAs per (q_tile, batch, head), each covering a
        # contiguous slice of that tile's KV-tile range.  1 = off (folds away).
        self.split_kv = split_kv
        self.thd_lse_head_major = thd_lse_head_major
        self.thd_lse_padded = thd_lse_padded  # THD Stats without ragged offsets: per-batch (B, H, s_max) rows
        self.thd_batch = thd_batch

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
        self.o_block_scale = o_block_scale
        self.sfo_geometry = sfo_geometry

        # Warp roles
        if self.q_tile == 128:
            self.compute_warp_ids = (0, 1, 2, 3, 4, 5, 6, 7)
            self.load_warp_id = 8
            self.empty_warp_ids = (9, 10, 11)
            self.num_warps = 12
        else:
            self.compute_warp_ids = (0, 1, 2, 3)
            self.load_warp_id = 4
            self.empty_warp_ids = (5, 6, 7)
            self.num_warps = 8
        self.num_compute_warps = len(self.compute_warp_ids)
        self.num_load_warps = 1
        self.load_regs, self.compute_regs = register_budgets(self.q_tile)

        self.bar_compute_sync = 1
        self.bar_k_consumed = 2
        self.bar_v_consumed = 3

        self.threads_per_cta = cute.arch.WARP_SIZE * self.num_warps
        self.threads_load = cute.arch.WARP_SIZE * self.num_load_warps
        self.threads_compute = cute.arch.WARP_SIZE * self.num_compute_warps
        self.threads_kv_pipeline = self.threads_compute + self.threads_load

        self._setup_attributes()

    def _setup_attributes(self):
        """Compute derived tile, MMA, and TMA constants from the configuration."""

        # Tiling
        self.k_tile_elems = self.kv_tile * self.head_tile_qk
        self.v_tile_elems = self.kv_tile * self.head_tile_v
        self.o_tile_elems = self.q_tile * self.head_tile_v

        # MMA
        self.qk_k_frags = self.kv_tile // self.MMA_TILER[1]
        self.qk_d_frags = self.head_tile_qk // self.MMA_TILER[2]
        self.pv_v_frags = self.kv_tile // self.MMA_TILER[2]
        self.pv_d_frags = self.head_tile_v // self.MMA_TILER[1]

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

        # Scale factors: one 128-row tile holds every 128-column plane of Q/K
        # (rows = tokens) or of V (rows = D columns, the four 32-key blocks of
        # a 128-key span per row). SMEM keeps one K and one V tile.
        self.qk_sf_tile_bytes = mxfp8_sf_tile_bytes(self.head_tile_qk)
        self.v_sf_tile_bytes = mxfp8_sf_tile_bytes(self.head_tile_v)
        self.qk_sf_planes = self.qk_sf_tile_bytes // SF_ATOM_BYTES
        self.v_sf_planes = self.v_sf_tile_bytes // SF_ATOM_BYTES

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
        sf_dst: cutlass.Array,
        sf_src,
        sf_src_stride,
        sf_copies: cutlass.Constexpr[int],
        sf_copy_bytes: cutlass.Constexpr[int],
    ) -> None:
        """Launch the TMA load(s) for a complete K/V tile into swizzled SMEM,
        and bulk-copy the tile's scale factors on the same mbarrier:
        ``sf_copies`` copies of ``sf_copy_bytes`` each, from
        ``sf_src + i * sf_src_stride`` (GMEM bytes) to consecutive bytes of
        ``sf_dst`` (see ``_kv_sf_load``).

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
        sf_bytes = sf_copies * sf_copy_bytes
        # One complete warp owns this pipeline. Keep the same producer for
        # successive K/V loads: a fresh election can run before the preceding
        # producer reconverges on older PTX assemblers. CTA barriers gate reuse.
        if cute.arch.lane_idx() == 0:
            if cutlass.const_expr(envelope):
                # Every copy completes with its full box (OOB regions arrive as
                # zeros but still count), so the expected transaction total is
                # simply chunks x the per-copy box bytes.
                prims.mbarrier_arrive_expect_tx(mbar, chunks * tma_desc.global_tx_bytes() + sf_bytes)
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
                prims.mbarrier_arrive_expect_tx(mbar, tma_desc.global_tx_bytes() + sf_bytes)
                prims.cp_async_bulk_tensor_shared_cta_global(
                    s_dst,
                    tma_desc.get_ptr(),
                    (0, seq_coord, 0, head_idx, batch_idx),
                    mbar,
                )
            # The CTA-destination bulk copy is inline PTX: the shared::cluster
            # form (``prims.cp_async_bulk_shared_cluster_global``) lowers to a
            # runtime call on sm_120a / sm_121a, and ptxas ignores every
            # ``setmaxnreg`` of a kernel that contains one.
            for i in cutlass.range_constexpr(sf_copies):
                prims.inline_ptx(
                    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
                    read_only_args=[
                        sf_dst.subview(i * sf_copy_bytes),
                        sf_src + cutlass.Int64(i) * sf_src_stride,
                        cutlass.Int32(sf_copy_bytes),
                        mbar,
                    ],
                )

    def _kv_sf_load(self, sf_coords: SimpleNamespace, sf_dst, kv_seq_idx, is_v: bool) -> dict:
        """``load_one_kv_tile`` keywords that bulk-copy the K or V scale tile
        covering keys ``[kv_seq_idx, kv_seq_idx + kv_tile)``.

        Straight-line address arithmetic only, traced at the call site."""
        tile = sf_coords.kv_tile_base + kv_seq_idx // SF_ATOM_ROWS
        if is_v:
            return dict(
                sf_dst=sf_dst,
                sf_src=sf_coords.v_ptr + tile * sf_coords.v_tile_stride,
                sf_src_stride=sf_coords.v_plane_stride,
                sf_copies=self.v_sf_planes,
                sf_copy_bytes=SF_ATOM_BYTES,
            )
        return dict(
            sf_dst=sf_dst,
            sf_src=sf_coords.k_ptr + tile * self.qk_sf_tile_bytes,
            sf_src_stride=cutlass.Int64(0),
            sf_copies=1,
            sf_copy_bytes=self.qk_sf_tile_bytes,
        )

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
        q_regs = cutlass.Array(
            cutlass.Int32,
            self.qk_d_frags * 4,
            alignment=16,
        )

        # First row and column owned by this lane in each MMA A fragment.
        # m16n8k32 e4m3 A layout: a0 = A[r0, 4q..4q+3], a1 = A[r0+8, same],
        # a2/a3 = +16 in k; each reg is 4 bytes packed little-endian, loaded
        # as one aligned 4-byte GMEM access.
        row0 = basic_params.lane // 4
        col0 = (basic_params.lane % 4) * 4

        row0_in_cta = basic_params.q_warp_row0 + row0
        col0_in_cta = col0
        q_regs_offset = 0
        for _ in cutlass.range_constexpr(self.qk_d_frags):
            mma_offsets_in_cta = (
                (row0_in_cta, col0_in_cta),
                (row0_in_cta + 8, col0_in_cta),
                (row0_in_cta, col0_in_cta + 16),
                (row0_in_cta + 8, col0_in_cta + 16),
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
                    q_quad = (basic_params.q_ptr + basic_params.q_head_off + q_row_off + col_in_cta).load(count=4, alignment=4)
                    q_packed = q_quad.bitcast(cutlass.Int32)[0]
                q_regs[q_regs_offset + i] = q_packed

            col0_in_cta += self.MMA_TILER[2]
            q_regs_offset += 4

        return q_regs

    @cute.jit
    def load_q_sf(
        self,
        basic_params: SimpleNamespace,
    ) -> cutlass.Array:
        """Load this lane's Q scale words directly from GMEM.

        The block-scaled MMA reads the A scale of row ``lane // 4 + 8 * (lane % 2)``
        from this lane; one 32-bit word per 128-column plane holds that row's four
        32-column block scales, selected per k32 step by the MMA byte selector.
        Rows past the valid Q length and a packed tile's dead rows take the unit scale (their Q fragments are
        zero, and a stored pad scale may be a NaN encoding).

        :param basic_params: Per-CTA metadata, including the Q scale base pointer
            and the scale-tile coordinates of this (batch, head).
        :return: One scale word per Q/K head-dim plane.
        """
        q_sf = cutlass.Array(cutlass.Int32, self.qk_sf_planes, alignment=4)
        row_in_cta = basic_params.q_warp_row0 + basic_params.lane // 4 + (basic_params.lane % 2) * 8
        q_token = basic_params.q_seq_idx + (row_in_cta if cutlass.const_expr(not self.pack_gqa) else row_in_cta // self.qh_per_kh)
        q_head = basic_params.q_head_base
        if cutlass.const_expr(self.pack_gqa and self.qh_per_kh != 1):
            q_head = q_head + row_in_cta % self.qh_per_kh
        # Int64 before every product: the scale tensor spans B * H * tiles tiles.
        tile = (cutlass.Int64(basic_params.sf_q_bh0) + cutlass.Int64(q_head)) * basic_params.sf_q_tiles + basic_params.sf_q_tile0 + q_token // SF_ATOM_ROWS
        row_off = sf_atom_byte(q_token % SF_ATOM_ROWS, 0, base=tile * self.qk_sf_tile_bytes)
        q_sf_live = q_token < basic_params.seqlen_q
        if cutlass.const_expr(self.dead_rows):
            q_sf_live = q_sf_live and row_in_cta < self.live_rows
        for plane in cutlass.range_constexpr(self.qk_sf_planes):
            word = cutlass.Int32(SF_UNIT_X4)
            if q_sf_live:
                word = (basic_params.sf_q_ptr + row_off + plane * SF_ATOM_BYTES).load(count=4, alignment=4).bitcast(cutlass.Int32)[0]
            q_sf[plane] = word
        return q_sf

    @cute.jit
    def mma_qk(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        q_regs: cutlass.Array,
        q_sf: cutlass.Array,
        kv_sf_row0,
    ):
        """Compute ``S = Q @ K.T``.

        Q fragments and their scale words are supplied in registers by
        ``load_q_tile`` / ``load_q_sf``. K fragments are read from the
        TMA-populated ``sK`` tile with ``ldmatrix``, K scale words from ``sKSF``.

        :param basic_params: Per-CTA tensor metadata and lane mapping.
        :param mma_params: Shared K tile, its scale tile and local O accumulator state.
        :param q_regs: Register-resident packed Q fragments.
        :param q_sf: This lane's Q scale words (``load_q_sf``).
        :param kv_sf_row0: The tile's first row inside its 128-row K scale tile.
        :return: Register-resident QK score fragments.
        """
        s_regs = cutlass.Array(
            cutlass.Float32,
            self.qk_k_frags * 4,
            alignment=16,
        )
        for i in cutlass.range_constexpr(self.qk_k_frags * 4):
            s_regs[i] = cutlass.Float32(0.0)

        # 8-bit K path: byte-preserving ldmatrix.m8n8.x4.b16 — each lane points
        # at one 16-byte K-segment; tile pairs cover (n8 kv rows) x (k16-half)
        # of one k32 d_frag, so k_vec[0],[1] form the m16n8k32 B fragment of
        # the first n8 block and k_vec[2],[3] the second.
        k_row_in_frag_pair = basic_params.lane_div16 * 8 + basic_params.lane_mod8  # which half of k-frag pair  # which row in half
        k_col_in_frag_pair = (basic_params.lane_div8 % 2) * 16  # which k16-half of the k32 d-frag

        def load_k_frag_pair(k_frag_pair: cutlass.Constexpr[int], d_frag: cutlass.Constexpr[int]):
            k_row_in_cta = k_frag_pair * 16 + k_row_in_frag_pair
            k_col_in_cta = d_frag * self.MMA_TILER[2] + k_col_in_frag_pair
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

        for k_frag_pair in cutlass.range_constexpr(self.qk_k_frags // 2):
            # K scale words of this lane's B column (key lane // 4) in the
            # pair's two n8 blocks, one word per head-dim plane.
            sf_k = cutlass.Array(cutlass.Int32, 2 * self.qk_sf_planes, alignment=4)
            key_lo = kv_sf_row0 + k_frag_pair * 16 + basic_params.lane // 4
            for plane in cutlass.range_constexpr(self.qk_sf_planes):
                for half in cutlass.range_constexpr(2):
                    sf_off = sf_atom_byte(key_lo + half * 8, 0, base=plane * SF_ATOM_BYTES)
                    sf_k[2 * plane + half] = (mma_params.sKSF.data_ptr() + sf_off).load(count=4, alignment=4).bitcast(cutlass.Int32)[0]
            for d_frag in cutlass.range_constexpr(self.qk_d_frags):
                k_vec = load_k_frag_pair(k_frag_pair, d_frag)
                q_off = d_frag * 4
                s_off = (k_frag_pair * 2) * 4
                # One k32 step is one 32-column scale block: plane d_frag // 4, byte d_frag % 4.
                plane = d_frag // 4
                s_regs[s_off:4] = mma_m16n8k32_mxf8_f32(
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
                    q_sf[plane],
                    sf_k[2 * plane],
                    d_frag % 4,
                    d_frag % 4,
                    self.in_dtype,
                )
                s_regs[s_off + 4 : 4] = mma_m16n8k32_mxf8_f32(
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
                    q_sf[plane],
                    sf_k[2 * plane + 1],
                    d_frag % 4,
                    d_frag % 4,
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
        :return: packed e4m3 P fragments, indexed ``[k_frag * 2 + row_half]``.
        """
        lane = basic_params.lane
        o_regs = mma_params.o_regs
        row_max = softmax_params.row_max
        row_sum = softmax_params.row_sum
        softmax_scale_log2 = softmax_params.softmax_scale_log2
        p_regs = cutlass.Array(cutlass.Uint16, self.qk_k_frags * 2)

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
                new_max = cute.arch.fmax(row_max_prev, cur_max)
                # Keep this as inline PTX so old_scale lowers to one predicated
                # EX2 with 1.0 as the default value. The equivalent Python DSL
                # branch currently materializes extra MOV instructions in this
                # hot softmax loop and increases issue pressure on SM120.
                old_scale = cute.arch.inline_ptx(
                    (
                        "{\n"
                        "  .reg .pred p;\n"
                        "  .reg .f32 delta;\n"
                        "  sub.rn.f32 delta, $1, $2;\n"  # delta = row_max_prev - new_max
                        "  mul.rn.f32 delta, delta, $3;\n"  # delta = delta * softmax_scale_log2
                        "  setp.gt.f32 p, $2, $1;\n"  # p = new_max > row_max_prev
                        "  mov.f32 $0, 0f3f800000;\n"  # res = 1.0
                        "  @p ex2.approx.ftz.f32 $0, delta;\n"  # if p: res = exp2(delta)
                        "}"
                    ),
                    write_only_types=[cutlass.Float32],
                    read_only_args=[row_max_prev, new_max, softmax_scale_log2],
                )
            row_max[row_half] = new_max

            if cutlass.const_expr(not is_first_kv_tile):
                for d_frag in cutlass.range_constexpr(self.pv_d_frags):
                    o_off = d_frag * 4 + row_half * 2
                    if new_max > row_max_prev:
                        o_regs[o_off + 0], o_regs[o_off + 1] = fmul2(
                            (o_regs[o_off + 0], o_regs[o_off + 1]),
                            (old_scale, old_scale),
                        )

            # Compute P, accumulate the per-lane partial sum, and stage P.
            exp_max = new_max
            if cutlass.const_expr(in_mask_steps):
                if exp_max == -cutlass.Float32.inf:
                    exp_max = cutlass.Float32(0.0)
            # P-cast bias: exp2(x + P_CAST_LOG2_SCALE) = 2^8 * P (EX2 is
            # binade-shift-exact); see P_CAST_LOG2_SCALE.
            neg_exp_max_scaled = cutlass.Float32(P_CAST_LOG2_SCALE) - exp_max * softmax_scale_log2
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
                # P stays in registers at the C-fragment coordinates; mma_pv
                # redistributes it to the k32 A layout with shfl. The cast
                # carries the baked 2^P_CAST_LOG2_SCALE bias under the unit
                # block scale.
                p_regs[k_frag * 2 + row_half] = fp32_to_fp8x2(p0, p1, dtype=self.in_dtype)

            # Reduce tile_sum across the four lanes that own one Q row.
            tile_sum = nvvm_threadquad_reduction_sum(tile_sum)

            # Correct row_sum (old_scale is exactly 1.0 when the max held).
            if cutlass.const_expr(is_first_kv_tile):
                row_sum[row_half] = tile_sum
            else:
                row_sum[row_half] = row_sum[row_half] * old_scale + tile_sum

        return p_regs

    @cute.jit
    def mma_pv(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        p_regs: cutlass.Array,
        kv_sf_row0,
        v_sf_valid_blocks=None,
    ) -> None:
        """Compute ``O += P @ V``.

        P fragments are already packed in registers and take the unit scale. V
        fragments are streamed from the TMA-populated ``sV`` tile with
        ``ldmatrix``, their scales from ``sVSF``.

        :param basic_params: Per-CTA tensor metadata and lane mapping.
        :param mma_params: Shared V tile, its scale tile and local O accumulator state.
        :param p_regs: Register-resident packed P fragments from ``softmax``.
        :param kv_sf_row0: The tile's first key inside its 128-key V scale span
            (0, or 64 for the upper half of a 64-key tile).
        :param v_sf_valid_blocks: 32-key blocks of that span that hold valid
            keys; later blocks take the unit scale. ``None`` keeps every
            stored scale.
        """
        o_regs = mma_params.o_regs
        lane = basic_params.lane

        def load_v_sf(v_frag: cutlass.Constexpr[int], d_frag_pair: cutlass.Constexpr[int], half: cutlass.Constexpr[int]) -> cutlass.Int32:
            """Scale of D column ``d_frag_pair * 16 + half * 8 + lane // 4`` for this
            k32 step's 32-key block, in byte 0.

            One byte per MMA keeps two scale registers live: a column's four
            block scales share a word, but holding a word per column across the
            k32 steps adds register pressure to the PV loop."""
            col = d_frag_pair * 16 + half * 8
            if cutlass.const_expr(col >= basic_params.head_dim_v):
                # A pad D column of the envelope (d_v is a multiple of 16, so each 8-column group is wholly
                # valid or wholly pad): its V data is TMA zero-fill, and its stored scale byte may encode NaN.
                return cutlass.Int32(SF_UNIT_X4 & 0xFF)
            block = v_frag if cutlass.const_expr(self.kv_tile >= SF_ATOM_ROWS) else kv_sf_row0 // BLOCK_SCALE_BLOCK_SIZE + v_frag
            sf_off = sf_atom_byte(col % SF_ATOM_ROWS + lane // 4, block, base=(col // SF_ATOM_ROWS) * SF_ATOM_BYTES)
            sf = cutlass.Int32((mma_params.sVSF.data_ptr() + sf_off).load(count=1, alignment=1)[0])
            if cutlass.const_expr(v_sf_valid_blocks is not None):
                sf = sf if block < v_sf_valid_blocks else cutlass.Int32(SF_UNIT_X4 & 0xFF)
            return sf

        sf_p = cutlass.Int32(SF_UNIT_X4)

        # The QK C-fragment gives each lane columns 2*(t%4)+{0,1} while the k32
        # A-fragment wants 4 consecutive bytes; the two differ only by an
        # exchange inside each thread quad, so two shfl and one prmt replace
        # the SMEM round trip (and the 16 KB it needed).
        lane_mod4 = lane % 4
        src0 = (lane // 4) * 4 + (lane_mod4 % 2) * 2
        selector = cutlass.Int32(0x5410) if lane_mod4 < 2 else cutlass.Int32(0x7632)

        def pack_p_cols(k_frag0: cutlass.Constexpr[int], row_half: cutlass.Constexpr[int]) -> cutlass.Int32:
            pairs = pack_fp8x2_pairs(p_regs[k_frag0 * 2 + row_half], p_regs[(k_frag0 + 1) * 2 + row_half])
            lo = prims.shfl_sync(thread_mask=0xFFFFFFFF, val=pairs, offset=src0, mask_and_clamp=0x1F, kind=prims.Shfl.IDX)
            hi = prims.shfl_sync(thread_mask=0xFFFFFFFF, val=pairs, offset=src0 + 1, mask_and_clamp=0x1F, kind=prims.Shfl.IDX)
            return cute.arch.inline_ptx(
                "prmt.b32 $0, $1, $2, $3;",
                write_only_types=[cutlass.Int32],
                read_only_args=[lo, hi, selector],
            )

        # V B-fragments use the hardware 8-bit transposed load
        # ``ldmatrix.m16n16.x2.trans.b8`` (SASS LDSM.8.MT1616): every lane
        # supplies the start of smem kv-row ``v_frag*32 + lane`` at one 16-byte
        # d-chunk; one issue covers 32(kv) x 16(d) and feeds TWO MMAs with
        # register map (0, 2, 1, 3).
        def load_v_frags(v_frag: cutlass.Constexpr[int], d_frag_pair: cutlass.Constexpr[int]):
            v_row_in_cta = v_frag * self.MMA_TILER[2] + lane
            v_col_in_cta = d_frag_pair * 16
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
            return prims.ldmatrix(
                sV_ptr,
                4,
                prims.MMALayout.COL,
                shape=prims.LoadShape.M16N16,
                src_format=prims.LoadSrcFormat.B8,
            )

        # V fragments load in-loop, immediately before the MMAs consuming them:
        # with P kept in registers there is little ldmatrix latency left for a
        # one-step prefetch to hide.
        for v_frag in cutlass.range_constexpr(self.pv_v_frags):
            # One k32 PV step consumes four QK k-fragments, paired (0,1) and (2,3).
            p_vec = (
                pack_p_cols(v_frag * 4 + 0, 0),
                pack_p_cols(v_frag * 4 + 0, 1),
                pack_p_cols(v_frag * 4 + 2, 0),
                pack_p_cols(v_frag * 4 + 2, 1),
            )
            for d_frag_pair in cutlass.range_constexpr(self.pv_d_frags // 2):
                v_vec = load_v_frags(v_frag, d_frag_pair)
                o_off = (d_frag_pair * 2) * 4
                # P takes the unit scale; V the scale of this k32 step's 32-key block.
                o_regs[o_off:4] = mma_m16n8k32_mxf8_f32(
                    p_vec[0],
                    p_vec[1],
                    p_vec[2],
                    p_vec[3],
                    v_vec[0],
                    v_vec[2],
                    o_regs[o_off + 0],
                    o_regs[o_off + 1],
                    o_regs[o_off + 2],
                    o_regs[o_off + 3],
                    sf_p,
                    load_v_sf(v_frag, d_frag_pair, 0),
                    0,
                    0,
                    self.in_dtype,
                )
                o_regs[o_off + 4 : 4] = mma_m16n8k32_mxf8_f32(
                    p_vec[0],
                    p_vec[1],
                    p_vec[2],
                    p_vec[3],
                    v_vec[1],
                    v_vec[3],
                    o_regs[o_off + 4],
                    o_regs[o_off + 5],
                    o_regs[o_off + 6],
                    o_regs[o_off + 7],
                    sf_p,
                    load_v_sf(v_frag, d_frag_pair, 1),
                    0,
                    0,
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
        q_sf: cutlass.Array,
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
        :param q_sf: This lane's Q scale words.
        """
        # The first key of this tile inside its 128-key scale span.
        kv_sf_row0 = cutlass.Int32(0)
        if cutlass.const_expr(self.kv_tile < SF_ATOM_ROWS):
            kv_sf_row0 = (kv_tile_idx * self.kv_tile) % SF_ATOM_ROWS
        v_sf_valid_blocks = None
        if cutlass.const_expr(in_mask_steps and is_first_kv_tile):
            # The rightmost tile holds the KV tail: 32-key blocks wholly past
            # the valid length take the unit V scale (P is 0 there, but a pad
            # scale may encode NaN, and 0 * NaN poisons O).
            span_start = kv_tile_idx * self.kv_tile - kv_sf_row0
            v_sf_valid_blocks = cute.math.max(
                cutlass.Int32(0),
                cute.math.min(cutlass.Int32(SF_ATOM_ROWS // BLOCK_SCALE_BLOCK_SIZE), ceil_div(basic_params.seqlen_k - span_start, BLOCK_SCALE_BLOCK_SIZE)),
            )

        # The K/V loop walks tile indices in reverse order. The mbarrier parity
        # still follows the load iteration count: 0, 1, 0, 1, ... Under a
        # persistent grid the mbarriers are armed once for the CTA and reused by
        # every unit it claims, so the count continues across units — phase_base
        # is how many tiles this CTA already loaded (0 on the one-unit paths).
        tma_phase = (basic_params.phase_base + num_kv_tiles - 1 - kv_tile_idx) & cutlass.Int32(1)
        while not prims.mbarrier_try_wait_parity(basic_params.k_tma_mbar, tma_phase):
            pass

        s_regs = self.mma_qk(basic_params, mma_params, q_regs, q_sf, kv_sf_row0)
        # Order generic-proxy sK and K-scale reads before bar_k_consumed releases the stage to async-proxy refill (Rule 11).
        cute.arch.fence_proxy("async.shared", space="cta")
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
            # Shared V-tail zero stores have one owner and complete before
            # any compute warp starts its PV ldmatrix reads.
            if basic_params.q_warp_row0 == 0:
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
        self.mma_pv(basic_params, mma_params, p_regs, kv_sf_row0, v_sf_valid_blocks)
        # Order generic-proxy sV and V-scale reads before bar_v_consumed releases the stage to async-proxy refill (Rule 11).
        cute.arch.fence_proxy("async.shared", space="cta")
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
        amax_o,
        sf_q,
        sf_k,
        sf_v,
        tma_k_desc,
        tma_v_desc,
        softmax_scale_log2,
        o_scale,
        sKV,
        sK,
        sV,
        sKSF,
        sVSF,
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
        # Block-scaled O buffer + geometry (None / 0 when o_block_scale == 0);
        # both call sites -- the dense launch and the persistent THD loop --
        # pass them explicitly.
        sf_o,
        sfo_plane_stride,
        sfo_row_off_b,
        sfo_col_off_h,
        sfo_cols,
        thd_origins=None,
        thd_origin_specs: cutlass.Constexpr = None,
    ) -> cutlass.Int32:
        """One unit of work: the (Q tile, sequence, head) triple named by the
        ``q_tile_idx`` / ``batch_idx`` / ``head_idx`` arguments.

        ``sf_q`` / ``sf_k`` / ``sf_v``: scale-factor tensors
        ``(B, H, tiles, tile_bytes)``; ``sKSF`` / ``sVSF``: the SMEM K/V scale tiles.
        ``sf_o`` + the ``sfo_*`` geometry: block-scaled O scale-factor buffer
        (see ``__init__``); None / 0 when ``o_block_scale == 0``.

        Split out of ``kernel`` so the persistent THD path can call it once per
        claimed unit. SMEM and the per-warp register budget belong to the CTA,
        not to the unit, so they stay in the caller and arrive here as
        arguments — the same convention ``load_one_kv_tile`` already uses.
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
        if cutlass.const_expr(thd_origin_specs is not None):
            # Length prefixes locate logical work and scale tiles; data ports own their physical origins.
            q_row_base = thd_row_origin(thd_origins, thd_origin_specs, 0, batch_idx, q.stride[1], q_row_base)
            kv_row_base = cutlass.Int32(thd_row_origin(thd_origins, thd_origin_specs, 1, batch_idx, k.stride[1], kv_row_base))
            v_row_base = cutlass.Int32(thd_row_origin(thd_origins, thd_origin_specs, 2, batch_idx, v.stride[1], v_row_base))
            o_row_base = thd_row_origin(thd_origins, thd_origin_specs, 3, batch_idx, o.stride[1], o_row_base)
            if cutlass.const_expr(lse is not None and not self.thd_lse_padded):
                stats_stride = lse.stride[1] if cutlass.const_expr(self.thd_lse_head_major) else lse.stride[0]
                stats_row_base = thd_row_origin(thd_origins, thd_origin_specs, 4, batch_idx, stats_stride, stats_row_base)
        head_dim_qk = q.shape[3]
        head_dim_v = v.shape[3]
        # Envelope: actual head dims narrower than the compile-time tiles —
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
        else:
            q_head_off = batch_idx * q_batch_stride + q_head_base * q_head_stride
            # O rides the COMPOSITE batch (B*split_kv) so each split lands in its
            # own partial slot; Q keeps the real batch above.
            o_head_off = o_batch_idx * o_batch_stride + q_head_base * o_head_stride
        kv_head_idx = q_head_base // (num_heads_q // num_heads_kv)

        num_kv_tiles = ceil_div(seqlen_k, self.kv_tile)
        if cutlass.const_expr(self.thd_varlen):
            # The grid covers ceil(max_seq_q / q_tile) tiles per sequence; a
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
        if cutlass.const_expr(self.window_size_left is not None):
            first_q_position = q_seq_idx
            if cutlass.const_expr(self.bottom_right):
                first_q_position += seqlen_k - seqlen_q
            first_valid_col = cute.math.max(cutlass.Int32(0), first_q_position - self.window_size_left)
            min_kv_tile = first_valid_col // self.kv_tile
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
        # Tiles the load warp will push through the K/V mbarriers for this unit.
        # Branchless on purpose: when has_kv_work is false the difference is
        # already <= 0, so this is exactly zero.
        tiles_loaded = cute.math.max(cutlass.Int32(0), num_kv_tiles - min_kv_tile)

        # Scale-tile coordinates of this (sequence, head). Dense scale tensors
        # are (B, H, tiles, tile_bytes); THD packs each sequence's tiles along
        # the tile axis of a batch-1 view, after every earlier sequence's
        # ceil(len / 128) tiles (Q and K/V each count their own lengths).
        sf_q_bh0 = batch_idx * num_heads_q
        sf_kv_bh0 = batch_idx * num_heads_kv
        sf_q_tile0 = cutlass.Int32(0)
        sf_kv_tile0 = cutlass.Int32(0)
        if cutlass.const_expr(self.thd_varlen):
            sf_q_bh0 = cutlass.Int32(0)
            sf_kv_bh0 = cutlass.Int32(0)
            n_batch_meta = THD_BATCH_OF_WORK_META_WORDS(seq_kv_lens.shape[0])
            meta_sf = cutlass.make_array_view(seq_kv_lens)
            # The lanes split the earlier sequences and a butterfly sums their tile counts, so a unit
            # reads ceil(batch_idx / 32) sequences' lengths per lane rather than batch_idx.
            for prev in cutlass.range(lane, batch_idx, cute.arch.WARP_SIZE, unroll=1):
                len_q_prev = cutlass.Int32(meta_sf[n_batch_meta + prev + 1]) - cutlass.Int32(meta_sf[n_batch_meta + prev])
                len_kv_prev = cutlass.Int32(meta_sf[2 * n_batch_meta + 2 + prev]) - cutlass.Int32(meta_sf[2 * n_batch_meta + 1 + prev])
                sf_q_tile0 = sf_q_tile0 + ceil_div(len_q_prev, SF_ATOM_ROWS)
                sf_kv_tile0 = sf_kv_tile0 + ceil_div(len_kv_prev, SF_ATOM_ROWS)
            for i in cutlass.range_constexpr(5):
                sf_q_tile0 = sf_q_tile0 + prims.shfl_sync(thread_mask=0xFFFFFFFF, val=sf_q_tile0, offset=16 >> i, mask_and_clamp=0x1F, kind=prims.Shfl.BFLY)
                sf_kv_tile0 = sf_kv_tile0 + prims.shfl_sync(thread_mask=0xFFFFFFFF, val=sf_kv_tile0, offset=16 >> i, mask_and_clamp=0x1F, kind=prims.Shfl.BFLY)
        sf_kv_tiles = cutlass.Int32(sf_k.shape[2])
        # Dense V planes sit a whole plane of B * H_kv * tiles atoms apart;
        # THD keeps the planes of one tile contiguous.
        v_sf_tile_stride = self.v_sf_tile_bytes if cutlass.const_expr(self.thd_varlen) else SF_ATOM_BYTES
        v_sf_plane_stride = cutlass.Int64(SF_ATOM_BYTES)
        if cutlass.const_expr(not self.thd_varlen):
            v_sf_plane_stride = cutlass.Int64(sf_v.shape[0]) * cutlass.Int64(sf_v.shape[1]) * cutlass.Int64(sf_v.shape[2]) * SF_ATOM_BYTES
        sf_coords = SimpleNamespace(
            q_ptr=sf_q.iterator.raw_ptr(),
            k_ptr=sf_k.iterator.raw_ptr(),
            v_ptr=sf_v.iterator.raw_ptr(),
            q_bh0=sf_q_bh0,
            q_tiles=cutlass.Int32(sf_q.shape[2]),
            q_tile0=sf_q_tile0,
            # First K/V scale tile of this (sequence, KV head).
            kv_tile_base=(cutlass.Int64(sf_kv_bh0) + cutlass.Int64(kv_head_idx)) * sf_kv_tiles + sf_kv_tile0,
            v_tile_stride=v_sf_tile_stride,
            v_plane_stride=v_sf_plane_stride,
        )

        # /////////////////////////////////////////////////////////////////////////////
        #  LOAD K/V
        # /////////////////////////////////////////////////////////////////////////////
        if warp == self.load_warp_id:
            # THD collapses the packed view's batch coordinate to 0; the
            # per-sequence token base rides the seq coordinate instead. Every
            # K/V load (including the first) must apply both, or batch >= 1
            # reads the wrong packed rows.
            tma_batch_idx = batch_idx
            if cutlass.const_expr(self.thd_varlen):
                tma_batch_idx = cutlass.Int32(0)

            # The attention loop walks K/V tiles right-to-left so causal and
            # tail-masked tiles are processed before fully unmasked tiles.
            kv_seq_idx = (num_kv_tiles - 1) * self.kv_tile
            if has_kv_work:
                self.load_one_kv_tile(
                    sK,
                    tma_k_desc,
                    k_tma_mbar,
                    tma_batch_idx,
                    kv_head_idx,
                    kv_row_base + kv_seq_idx,
                    is_v=False,
                    envelope=k_envelope,
                    **self._kv_sf_load(sf_coords, sKSF, kv_seq_idx, is_v=False),
                )
                self.load_one_kv_tile(
                    sV,
                    tma_v_desc,
                    v_tma_mbar,
                    tma_batch_idx,
                    kv_head_idx,
                    v_row_base + kv_seq_idx,
                    is_v=True,
                    envelope=v_envelope,
                    **self._kv_sf_load(sf_coords, sVSF, kv_seq_idx, is_v=True),
                )

                kv_seq_idx -= self.kv_tile
                while kv_seq_idx >= min_kv_tile * self.kv_tile:
                    prims.barrier_cta_sync(
                        self.bar_k_consumed,
                        thread_count=self.threads_kv_pipeline,
                    )
                    self.load_one_kv_tile(
                        sK,
                        tma_k_desc,
                        k_tma_mbar,
                        tma_batch_idx,
                        kv_head_idx,
                        kv_row_base + kv_seq_idx,
                        is_v=False,
                        envelope=k_envelope,
                        **self._kv_sf_load(sf_coords, sKSF, kv_seq_idx, is_v=False),
                    )

                    prims.barrier_cta_sync(
                        self.bar_v_consumed,
                        thread_count=self.threads_kv_pipeline,
                    )
                    self.load_one_kv_tile(
                        sV,
                        tma_v_desc,
                        v_tma_mbar,
                        tma_batch_idx,
                        kv_head_idx,
                        v_row_base + kv_seq_idx,
                        is_v=True,
                        envelope=v_envelope,
                        **self._kv_sf_load(sf_coords, sVSF, kv_seq_idx, is_v=True),
                    )
                    kv_seq_idx -= self.kv_tile
                # Consume the LAST tile's consumer arrivals. compute_one_kv_tile
                # arrives at both barriers for every tile it processes (N), but
                # the loop above only syncs between tiles (N-1), so without this
                # each pass leaves one unmatched arrival pending on each barrier.
                # That is invisible while a CTA runs a single tile range -- the
                # leftover dies with the CTA -- but a CTA that starts a SECOND
                # range finds the barrier already part-signalled, satisfies its
                # first sync immediately, and issues the next
                # mbarrier.arrive.expect_tx while the previous transaction is
                # still outstanding.
                prims.barrier_cta_sync(self.bar_k_consumed, thread_count=self.threads_kv_pipeline)
                prims.barrier_cta_sync(self.bar_v_consumed, thread_count=self.threads_kv_pipeline)
        # /////////////////////////////////////////////////////////////////////////////
        #  COMPUTE
        # /////////////////////////////////////////////////////////////////////////////
        elif warp < self.load_warp_id:
            prims.setmaxregister(self.compute_regs, prims.SetMaxRegisterAction.INCREASE)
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

            basic_params = SimpleNamespace(
                phase_base=phase_base,
                seqlen_q=seqlen_q,
                seqlen_k=seqlen_k,
                head_dim_qk=head_dim_qk,
                head_dim_v=head_dim_v,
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
            )
            basic_params.q_head_base = q_head_base
            basic_params.sf_q_ptr = sf_coords.q_ptr
            basic_params.sf_q_bh0 = sf_coords.q_bh0
            basic_params.sf_q_tiles = sf_coords.q_tiles
            basic_params.sf_q_tile0 = sf_coords.q_tile0
            mma_params = SimpleNamespace(
                sK=sK,
                sV=sV,
                sKSF=sKSF,
                sVSF=sVSF,
                o_regs=o_regs,
            )
            softmax_params = SimpleNamespace(
                row_max=row_max,
                row_sum=row_sum,
                softmax_scale_log2=softmax_scale_log2,
            )

            # Load Q and its scale words into registers.
            q_regs = self.load_q_tile(basic_params)
            if cutlass.const_expr(PARAMS.negate_scores):  # attn_scale < 0; the host passes |attn_scale| (#1435)
                for i in cutlass.range_constexpr(self.qk_d_frags * 4):
                    q_regs[i] = q_regs[i] ^ cutlass.Int32(-2139062144)  # 0x80808080: every element's sign bit
            q_sf = self.load_q_sf(basic_params)

            # Main attention loop.
            mask_steps = 1
            if cutlass.const_expr(self.is_causal):
                mask_steps = ceil_div(self.tile_tokens, self.kv_tile)
                if cutlass.const_expr(self.diag_shifted):
                    # A shifted diagonal (see diag_shifted) can straddle one
                    # additional KV tile; the frontier width itself is R-independent.
                    mask_steps = ceil_div(self.tile_tokens + self.kv_tile - 1, self.kv_tile)
            elif cutlass.const_expr(not self.seq_kv_lens_present and not self.thd_varlen and isinstance(k.shape[1], int) and k.shape[1] % self.kv_tile == 0):
                mask_steps = 0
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
                        q_sf=q_sf,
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
                    q_sf=q_sf,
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
                            q_sf=q_sf,
                        )
                    kv_tile_idx -= 1
            else:
                # Guard against the split's START, not 0. Without KV split
                # min_kv_tile is 0 on this branch so the two agree, but a split
                # begins partway into the KV range -- and the load warp bounds
                # its loop by min_kv_tile, so testing >= 0 here makes the compute
                # warps run one tile the loader never fetches and the CTA
                # deadlocks on the TMA barrier.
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
                        q_sf=q_sf,
                    )

            # Per-row O normalization factor and natural-log LSE.
            # The thread-quad reductions left row_max / row_sum replicated across
            # the four lanes that share a Q row, so every lane finalizes the two
            # rows it owns without further exchange. row_max holds the raw (unscaled)
            # score max; the scale is applied in log2 domain and converted with ln(2).
            # With has_sink, the per-head sink logit joins the softmax denominator
            # as a virtual column with no V row: it rescales O, enters the LSE,
            # and gives a row with no visible key a finite LSE (the sink alone).
            LN2 = cutlass.Float32(0.6931471805599453)
            row_sum_inv = cutlass.Array(cutlass.Float32, 2, alignment=8)
            row_lse = cutlass.Array(cutlass.Float32, 2, alignment=8)
            for row_half in cutlass.range_constexpr(2):
                # row_sum carries the P-cast 2^8 — take it out with the EXACT
                # 2^-8 so every finalize path below sees the true sum.
                row_sum[row_half] = row_sum[row_half] * cutlass.Float32(2.0**-P_CAST_LOG2_SCALE)
                row_max_nat = row_max[row_half] * softmax_scale_log2 * LN2
                if cutlass.const_expr(self.has_sink):
                    sinks_arr = cutlass.make_array_view(sinks)
                    _sink_head = (
                        q_head_base if cutlass.const_expr(not self.pack_gqa) else q_head_base + (q_warp_row0 + (lane // 4) + row_half * 8) % self.qh_per_kh
                    )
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

            for row_half in cutlass.range_constexpr(2):
                row_sum_inv[row_half] = row_sum_inv[row_half] * o_scale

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
                            # head-major (H, head_stride). Rows past this
                            # sequence's Q length belong to the NEXT sequence —
                            # never written, and there is no padded region to
                            # trim.
                            if lse_q_idx < seqlen_q:
                                if cutlass.const_expr(self.thd_lse_padded):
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
                                # Composite batch, same as O: the per-split LSE is
                                # what weights that split in the combine.
                                lse_arr[o_batch_idx, _lse_head, lse_q_idx] = lse_out

            prims.barrier_cta_sync(self.bar_compute_sync, thread_count=self.threads_compute)

            # Epilogue: normalize O, stage it through an stmatrix-friendly SMEM
            # layout, then store one contiguous 8-element vector per lane to GMEM.
            sO = sKV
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
            # sO is a BYTE array (it aliases 1-byte KV storage); each
            # (warp, d_frag_pair) block stages 16 x 16 Float16 = 512 bytes,
            # one 16-byte stmatrix row per lane. Row validity for Amax_O
            # mirrors the store-time trim: rows at/past seqlen_q store zeros
            # and must not contribute.
            o_block_bytes = 16 * 16 * self.out_dtype.bytes
            row_valid = cutlass.Array(cutlass.Float32, 2, alignment=8)
            for row_half in cutlass.range_constexpr(2):
                _amax_row_in_cta = q_warp_row0 + (lane // 4) + row_half * 8
                amax_q_idx = q_seq_idx + (_amax_row_in_cta if cutlass.const_expr(not self.pack_gqa) else _amax_row_in_cta // self.qh_per_kh)
                amax_live = amax_q_idx < seqlen_q
                if cutlass.const_expr(self.dead_rows):
                    amax_live = amax_live and _amax_row_in_cta < self.live_rows
                row_valid[row_half] = cutlass.Float32(1.0) if amax_live else cutlass.Float32(0.0)
            lane_amax_half = cutlass.Array(cutlass.Float32, 4, alignment=16)
            for i in cutlass.range_constexpr(4):
                lane_amax_half[i] = 0.0

            # SF_O base pointer, hoisted out of the closure below like o_ptr: the
            # DSL's region rewrite rebinds a free variable it sees the closure's
            # nested dynamic ifs touch (sf_o.iterator ...) after the region, which
            # turns `sf_o` into an unbound closure-local (seen as None at trace time).
            sfo_base_ptr = None
            if cutlass.const_expr(self.o_block_scale > 0):
                sfo_base_ptr = sf_o.iterator.raw_ptr()

            def _block_scaled_group(p0: int):
                """Block-scaled O for the d-columns [p0*16, p0*16 + o_block_scale).

                A lane holds 2 rows x (2 frags x 2 cols) of every 16-column
                fragment pair, so the block amax is a 4-lane butterfly over the
                quad sharing ``lane // 4``; lane ``lane % 4 == 0`` writes the
                UE8M0 scale byte, and the E4M3 pairs take the 2-byte stores.
                """
                npairs = self.o_block_scale // 16
                vals = [fmul2(o_regs[((p0 + pp) * 2) * 4 : 8], row_sum_inv_vec) for pp in range(npairs)]
                _rows_pad = ((seqlen_q + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)
                for row_half in cutlass.range_constexpr(2):
                    a = cutlass.Float32(0.0)
                    for pp in cutlass.range_constexpr(npairs):
                        for frag in cutlass.range_constexpr(2):
                            for i in cutlass.range_constexpr(2):
                                a = cute.arch.fmax(a, cute.math.abs(vals[pp][frag * 4 + row_half * 2 + i]))
                    row_in_cta = q_warp_row0 + (lane // 4) + row_half * 8
                    row_q = q_seq_idx + row_in_cta
                    row_valid = row_q < seqlen_q
                    a = cutlass.Float32(0.0) if not row_valid else a
                    # quad butterfly: lanes {4k..4k+3} hold the block's 32 columns
                    a1 = prims.shfl_sync(thread_mask=0xFFFFFFFF, val=a.bitcast(cutlass.Int32), offset=1, mask_and_clamp=0x1F, kind=prims.Shfl.BFLY).bitcast(
                        cutlass.Float32
                    )
                    a = cute.arch.fmax(a, a1)
                    a2 = prims.shfl_sync(thread_mask=0xFFFFFFFF, val=a.bitcast(cutlass.Int32), offset=2, mask_and_clamp=0x1F, kind=prims.Shfl.BFLY).bitcast(
                        cutlass.Float32
                    )
                    a = cute.arch.fmax(a, a2)
                    lane_amax_half[row_half * 2] = cute.arch.fmax(lane_amax_half[row_half * 2], a)
                    sf_byte, inv_sf = amax_to_ue8m0_rp(a)
                    if row_q < q.shape[1]:
                        row_off = o_head_off + row_q * o_seq_stride
                        for pp in cutlass.range_constexpr(npairs):
                            for frag in cutlass.range_constexpr(2):
                                e = frag * 4 + row_half * 2
                                col = (p0 + pp) * 16 + frag * 8 + (lane % 4) * 2
                                if col < head_dim_v:
                                    q0 = vals[pp][e] * inv_sf
                                    q1 = vals[pp][e + 1] * inv_sf
                                    pair = fp32_to_fp8x2(q0, q1, dtype=self.out_dtype)
                                    gO = o_ptr + row_off + col
                                    gO.store(cutlass.Vector.from_elements((pair,), cutlass.Uint16).bitcast(self.out_dtype), alignment=2)
                    if lane % 4 == 0:
                        # One SF byte per (row, block): valid rows store the scale; the
                        # per-plane pad rows inside the 128-row atom store zero (outside
                        # the valid-row branch above -- those rows never enter it).
                        # Token-major (sfo_row_off_b != 0) has no kernel-owned pad.
                        c = cutlass.Int32(p0 // npairs) + q_head_base * sfo_col_off_h
                        r = row_q + batch_idx * sfo_row_off_b
                        plane = (cutlass.Int64(batch_idx) * num_heads_q + q_head_base) * sfo_plane_stride
                        sf_ptr = sfo_base_ptr + sfo_atom_offset(plane, r, c, sfo_cols)
                        if row_valid:
                            sf_ptr.store(cutlass.Vector.from_elements((cutlass.Int8(sf_byte),), cutlass.Int8), alignment=1)
                        else:
                            if sfo_row_off_b == cutlass.Int32(0):
                                if r < _rows_pad:
                                    sf_ptr.store(cutlass.Vector.from_elements((cutlass.Int8(0),), cutlass.Int8), alignment=1)
                        if cutlass.const_expr(self.q_tile < 128):
                            # A 64-row Q tile covers half a plane atom: the rows between
                            # round_up(S_q, q_tile) and round_up(S_q, 128) belong to no
                            # tile, so the LAST tile zeroes them too (its rows + q_tile).
                            if sfo_row_off_b == cutlass.Int32(0):
                                if q_seq_idx + cutlass.Int32(self.q_tile) >= seqlen_q:
                                    r2 = row_q + cutlass.Int32(self.q_tile)
                                    if r2 < _rows_pad:
                                        sf_ptr2 = sfo_base_ptr + sfo_atom_offset(plane, r2, c, sfo_cols)
                                        sf_ptr2.store(cutlass.Vector.from_elements((cutlass.Int8(0),), cutlass.Int8), alignment=1)

            for d_frag_pair in cutlass.range_constexpr(self.pv_d_frags // 2):
                o_off = (d_frag_pair * 2) * 4
                o_scaled = fmul2(o_regs[o_off:8], row_sum_inv_vec)
                for i in cutlass.range_constexpr(8):
                    # row_sum_inv_vec order: halves alternate 0,0,1,1,0,0,1,1.
                    half = (i // 2) % 2
                    acc = half * 2 + (i % 2)
                    lane_amax_half[acc] = cute.arch.fmax(lane_amax_half[acc], cute.math.abs(o_scaled[i]))
                if cutlass.const_expr(self.o_block_scale > 0):
                    if cutlass.const_expr(d_frag_pair % (self.o_block_scale // 16) == 0):
                        _block_scaled_group(d_frag_pair)
                elif cutlass.const_expr(self.out_dtype.bytes == 1):
                    for frag in cutlass.range_constexpr(2):
                        for row_half in cutlass.range_constexpr(2):
                            e = frag * 4 + row_half * 2
                            o_pair = fp32_to_fp8x2(o_scaled[e], o_scaled[e + 1], dtype=self.out_dtype)
                            _pair_row_in_cta = q_warp_row0 + (lane // 4) + row_half * 8
                            pair_q_seq_idx = q_seq_idx + (_pair_row_in_cta if cutlass.const_expr(not self.pack_gqa) else _pair_row_in_cta // self.qh_per_kh)
                            pair_head_off = o_head_off
                            if cutlass.const_expr(self.pack_gqa and self.qh_per_kh != 1):
                                pair_head_off = pair_head_off + (_pair_row_in_cta % self.qh_per_kh) * o_head_stride
                            pair_col_in_cta = d_frag_pair * 16 + frag * 8 + (lane % 4) * 2
                            if cutlass.const_expr(self.thd_varlen):
                                if pair_q_seq_idx < seqlen_q and pair_col_in_cta < head_dim_v:
                                    gO_pair = o_ptr + pair_head_off + pair_q_seq_idx * o_seq_stride + pair_col_in_cta
                                    gO_pair.store(cutlass.Vector.from_elements((o_pair,), cutlass.Uint16).bitcast(self.out_dtype), alignment=2)
                            else:
                                pair_row_live = pair_q_seq_idx < q.shape[1]
                                if cutlass.const_expr(self.dead_rows):
                                    pair_row_live = pair_row_live and _pair_row_in_cta < self.live_rows
                                if pair_row_live and pair_col_in_cta < head_dim_v:
                                    if pair_q_seq_idx >= seqlen_q:
                                        o_pair = cutlass.Uint16(0)
                                    gO_pair = o_ptr + pair_head_off + pair_q_seq_idx * o_seq_stride + pair_col_in_cta
                                    gO_pair.store(cutlass.Vector.from_elements((o_pair,), cutlass.Uint16).bitcast(self.out_dtype), alignment=2)
                else:
                    o_packed = o_scaled.to(self.out_dtype).bitcast(cutlass.Int32)
                    sO_ptr = sO.data_ptr() + (compute_warp_idx * (self.pv_d_frags // 2) + d_frag_pair) * o_block_bytes + lane * 16
                    prims.stmatrix(
                        sO_ptr,
                        o_packed,
                        prims.MMALayout.ROW,
                    )
            lane_amax_o = cute.arch.fmax(
                cute.arch.fmax(lane_amax_half[0], lane_amax_half[1]) * row_valid[0],
                cute.arch.fmax(lane_amax_half[2], lane_amax_half[3]) * row_valid[1],
            )
            # Under KV split this epilogue sees only its OWN partial, and the
            # recombined O is a convex combination of the partials -- so a max
            # over partials over-reports the output amax.  split_combine_sm100
            # computes it over the recombined O instead; this write has to stay
            # out of the way, since atomicMax only grows.
            if cutlass.const_expr(self.split_kv == 1 and amax_o is not None):
                amax_o_arr = cutlass.make_array_view(amax_o)
                prims.atomicrmw(
                    prims.AtomicOp.MAX,
                    amax_o_arr,
                    lane_amax_o.bitcast(cutlass.Int32),
                )

            if cutlass.const_expr(self.out_dtype.bytes != 1):
                store_row = lane_mod8 + ((lane_div8) % 2) * 8
                store_col = lane_div16 * 8
                _store_row_in_cta = q_warp_row0 + store_row
                store_q_seq_idx = q_seq_idx + (_store_row_in_cta if cutlass.const_expr(not self.pack_gqa) else _store_row_in_cta // self.qh_per_kh)
                store_head_off = o_head_off
                if cutlass.const_expr(self.pack_gqa and self.qh_per_kh != 1):
                    store_head_off = store_head_off + (_store_row_in_cta % self.qh_per_kh) * o_head_stride
                for d_frag_pair in cutlass.range_constexpr(self.pv_d_frags // 2):
                    store_col_in_cta = d_frag_pair * 16 + store_col
                    if cutlass.const_expr(self.thd_varlen):
                        # Packed storage: rows past this sequence's Q length are
                        # the NEXT sequence's tokens — no store, and never the
                        # dense path's zero-fill.
                        if store_q_seq_idx < seqlen_q and store_col_in_cta < head_dim_v:
                            gO_ptr = o_ptr + store_head_off + store_q_seq_idx * o_seq_stride + store_col_in_cta
                            sO_ptr = sO.data_ptr() + (compute_warp_idx * (self.pv_d_frags // 2) + d_frag_pair) * o_block_bytes + lane * 16
                            gO_ptr.store(sO_ptr.load(count=16, alignment=16).bitcast(self.out_dtype), alignment=16)
                    else:
                        store_row_live = store_q_seq_idx < q.shape[1]
                        if cutlass.const_expr(self.dead_rows):
                            store_row_live = store_row_live and _store_row_in_cta < self.live_rows
                        if store_row_live and store_col_in_cta < head_dim_v:
                            gO_ptr = o_ptr + store_head_off + store_q_seq_idx * o_seq_stride + store_col_in_cta
                            if store_q_seq_idx < seqlen_q:
                                sO_ptr = sO.data_ptr() + (compute_warp_idx * (self.pv_d_frags // 2) + d_frag_pair) * o_block_bytes + lane * 16
                                gO_ptr.store(sO_ptr.load(count=16, alignment=16).bitcast(self.out_dtype), alignment=16)
                            else:
                                zero_vec = cutlass.Vector.from_elements(
                                    (
                                        o.dtype(0.0),
                                        o.dtype(0.0),
                                        o.dtype(0.0),
                                        o.dtype(0.0),
                                        o.dtype(0.0),
                                        o.dtype(0.0),
                                        o.dtype(0.0),
                                        o.dtype(0.0),
                                    ),
                                    o.dtype,
                                )
                                gO_ptr.store(zero_vec, alignment=16)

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
        amax_o: Optional[cute.Tensor],
        sf_q: cute.Tensor,
        sf_k: cute.Tensor,
        sf_v: cute.Tensor,
        tma_k_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_v_desc: cutlass.GridConstant[cuda.TensorMap],
        softmax_scale_log2: cutlass.Float32,
        o_scale: cutlass.Float32,
        n_q_tiles: cutlass.Int32,
        scale_o_t: Optional[cute.Tensor] = None,
        sf_o: Optional[cute.Tensor] = None,
        sfo_plane_stride: cutlass.Int64 = 0,
        sfo_row_off_b: cutlass.Int64 = 0,
        sfo_col_off_h: cutlass.Int64 = 0,
        sfo_cols: cutlass.Int64 = 0,
        thd_origins=None,
        thd_origin_specs: cutlass.Constexpr = None,
    ) -> None:
        """SM120 block-scaled MXFP8 FMHA prefill kernel.

        :param q: Query tensor (fp8).
        :param k: Key tensor (fp8).
        :param v: Value tensor (fp8).
        :param o: Output tensor (the configured ``out_dtype``).
        :param lse: fp32 log-sum-exp output — ``(B, H, Sq)`` dense, or packed
            token-major ``(T, H)`` / head-major ``(H, head_stride)`` under
            ``thd_varlen``; or ``None`` to compile the LSE store out (the DSL
            specializes on ``None``).
        :param sinks: ``(H,)`` fp32 per-Q-head sink logits; ``None`` iff the
            kernel is configured without ``has_sink``.
        :param seq_q_lens: Per-batch query lengths, or an unused dummy tensor.
        :param seq_kv_lens: Per-batch key/value lengths, or an unused dummy tensor.
        :param amax_o: 1-element Int32 buffer, host pre-zeroed; receives
            bitcast-fp32 atomic max of ``|O|`` pre-cast, or ``None``.
        :param sf_q: ``(B, H_q, tiles, tile_bytes)`` E8M0 scale bytes in the
            F8_128x4 order (with ``sf_k`` / ``sf_v`` over the K/V heads); THD
            binds batch-1 views over the packed tiles.
        :param tma_k_desc: Tensor map descriptor for K.
        :param tma_v_desc: Tensor map descriptor for V.
        :param softmax_scale_log2: ``softmax_scale * log2(e)``.
        :param o_scale: ``O_SCALE``, the factor that cancels the P-cast bias in
            the O accumulator (a runtime scalar; see ``O_SCALE``).
        :param n_q_tiles: Q tiles per (batch, head), the LPT decodes' extent.
        :param scale_o_t: Block-scaled O only: the optional 1-element fp32
            DEVICE global scale, folded into ``o_scale`` before the block
            quantization; ``None`` folds an identity.
        :param sf_o: Block-scaled O only: the SF_O byte buffer, with its
            F8_128x4 geometry in the ``sfo_*`` arguments (see ``__init__``).
        """
        # A prepared block-output plan fixes the SF atom geometry. Keeping these
        # Int64 values constant lets the compiler simplify byte addressing
        # without narrowing large physical plane strides.
        if cutlass.const_expr(self.sfo_geometry is not None):
            sfo_plane_stride = cutlass.Int64(self.sfo_geometry[0])
            sfo_row_off_b = cutlass.Int64(self.sfo_geometry[1])
            sfo_col_off_h = cutlass.Int64(self.sfo_geometry[2])
            sfo_cols = cutlass.Int64(self.sfo_geometry[3])
        if cutlass.const_expr(scale_o_t is not None):
            o_scale = o_scale * cutlass.Float32(cutlass.make_array_view(scale_o_t)[0])
        if cutlass.const_expr(self.split_kv > 1 and amax_o is not None):
            _initialize_split_amax(amax_o)
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % cute.arch.WARP_SIZE
        warp = cute.arch.warp_idx()

        # Shared-memory layout (BYTE-sized: KV elements are 1 byte, O staging
        # elements are 2 — an element-counted max() would under-allocate the
        # sO alias):
        #   sK: one kv_tile x head_tile_qk K tile (e4m3 bytes)
        #   sV: one kv_tile x head_tile_v V tile (e4m3 bytes)
        # TMA refills sK/sV after bar_k/v_consumed. A proxy fence orders
        # the compute warps' shared reads before each credit (Rule 11).
        # The epilogue later aliases sKV as the q_tile x head_tile_v sO
        # staging tile after compute warps finish consuming the final K/V tile.
        k_tile_bytes = self.k_tile_elems * self.in_dtype.bytes
        v_tile_bytes = self.v_tile_elems * self.in_dtype.bytes
        o_stage_bytes = self.o_tile_elems * self.out_dtype.bytes
        sKV = cutlass.Array(
            k.dtype,
            max(k_tile_bytes + v_tile_bytes, o_stage_bytes),
            space=cutlass.AddressSpace.smem,
            alignment=128,
        )
        sK = sKV
        sV = sKV.subview(k_tile_bytes)
        # The same credits and fences also order the sKSF/sVSF reads.
        # The K and V scale tiles of the current K/V tile (bytes in the
        # F8_128x4 order). Kept outside sKV: the O staging alias may overwrite
        # sKV only after the last tile, and these are read during every tile.
        sSF = cutlass.Array(
            cutlass.Uint8,
            self.qk_sf_tile_bytes + self.v_sf_tile_bytes,
            space=cutlass.AddressSpace.smem,
            alignment=128,
        )
        sKSF = sSF
        sVSF = sSF.subview(self.qk_sf_tile_bytes)
        tma_mbar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
        k_tma_mbar = tma_mbar
        v_tma_mbar = tma_mbar.subview(1)

        # Initialize the TMA completion barriers before any load or compute warp
        # can touch the K/V pipeline.
        if warp == self.load_warp_id:
            if prims.elect_sync():
                prims.prefetch_tensormap(tma_k_desc.get_ptr())
                prims.prefetch_tensormap(tma_v_desc.get_ptr())
                prims.mbarrier_init(k_tma_mbar, 1)
                prims.mbarrier_init(v_tma_mbar, 1)
        prims.fence_mbarrier_init()
        prims.barrier_cta_sync(0)

        # Redistribute registers once at warpgroup scope before any persistent
        # THD loop so all four service warps execute one release (Rule S13).
        if warp >= self.load_warp_id:
            prims.setmaxregister(self.load_regs, prims.SetMaxRegisterAction.DECREASE)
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
            while _uid < _live:
                _qt, _b, _h = thd_decode_unit_prefix(
                    _meta,
                    cutlass.Int32(_nb),
                    _uid,
                    cutlass.Int32(q.shape[2]),
                    cutlass.Int32(self.q_tile),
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
                    amax_o,
                    sf_q,
                    sf_k,
                    sf_v,
                    tma_k_desc,
                    tma_v_desc,
                    softmax_scale_log2,
                    o_scale,
                    sKV,
                    sK,
                    sV,
                    sKSF,
                    sVSF,
                    k_tma_mbar,
                    v_tma_mbar,
                    lane,
                    warp,
                    _phase,
                    cutlass.Int32(0),
                    _b,
                    _qt,
                    _b,
                    _h,
                    sf_o,
                    sfo_plane_stride,
                    sfo_row_off_b,
                    sfo_col_off_h,
                    sfo_cols,
                    thd_origins=thd_origins,
                    thd_origin_specs=thd_origin_specs,
                )
                _uid = thd_claim_next(seq_kv_lens, cutlass.Int32(4 * _nb + 3), _slot, cutlass.Int32(tidx))
        else:
            q_tile_idx, batch_idx, head_idx = cute.arch.block_idx()
            # KV split rides the BATCH axis: grid.y = batch + split*B.  Q/K/V and
            # the per-batch seqlens must use the REAL batch; only the O/LSE
            # partial slot uses the composite.  Folds away at split_kv == 1.
            # NATURAL-only (config_sm120 enforces it): LPT / LPT_L2 flatten the
            # grid to 1-D and derive the batch from the linear tile id, leaving
            # no axis to ride.
            split_idx = cutlass.Int32(0)
            o_batch_idx = batch_idx
            if cutlass.const_expr(self.split_kv > 1):
                n_batch_real = cutlass.Int32(q.shape[0])
                split_idx = batch_idx // n_batch_real
                batch_idx = batch_idx % n_batch_real
                o_batch_idx = split_idx * n_batch_real + batch_idx
            if cutlass.const_expr(self.sched_policy != SCHED_NATURAL):
                _n_qh = cutlass.Int32((q.shape[2] // self.qh_per_kh if self.pack_gqa else q.shape[2]))
                _n_batch = cutlass.Int32(THD_BATCH_OF_WORK_META_WORDS(seq_kv_lens.shape[0]) if cutlass.const_expr(self.thd_varlen) else q.shape[0])
                # Host-computed (see __call__): the grid is sized from the same
                # value, so the decode cannot disagree with the launch geometry.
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
                # Causal work grows with the Q tile. Launch long tiles first to
                # avoid leaving a few expensive CTAs in the final scheduler waves.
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
                amax_o,
                sf_q,
                sf_k,
                sf_v,
                tma_k_desc,
                tma_v_desc,
                softmax_scale_log2,
                o_scale,
                sKV,
                sK,
                sV,
                sKSF,
                sVSF,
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
                sf_o,
                sfo_plane_stride,
                sfo_row_off_b,
                sfo_col_off_h,
                sfo_cols,
                thd_origins=thd_origins,
                thd_origin_specs=thd_origin_specs,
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
        amax_o: Optional[cute.Tensor],
        sf_q: cute.Tensor,
        sf_k: cute.Tensor,
        sf_v: cute.Tensor,
        softmax_scale_log2: cutlass.Float32,
        thd_max_sq: cutlass.Int32,
        thd_q_lens: Optional[cute.Tensor],
        thd_kv_lens: Optional[cute.Tensor],
        thd_lens_form: Optional[cutlass.Int32],
        thd_n_ctas: cutlass.Int32,
        stream: cuda_driver.CUstream,
        scale_o_t: Optional[cute.Tensor] = None,
        sf_o: Optional[cute.Tensor] = None,
        sfo_plane_stride: cutlass.Int64 = 0,
        sfo_row_off_b: cutlass.Int64 = 0,
        sfo_col_off_h: cutlass.Int64 = 0,
        sfo_cols: cutlass.Int64 = 0,
        prepared: cutlass.Constexpr[bool] = False,
        thd_origins=None,
        thd_origin_specs: cutlass.Constexpr = None,
    ) -> None:
        """Launch the SM120 block-scaled MXFP8 FMHA kernel.

        ``scale_o_t``, ``sf_o`` + ``sfo_*``: the block-scaled O's optional
        global scale and its scale-factor buffer with the F8_128x4 geometry
        (see ``__init__``); None / 0 when the mode is off.

        :param q: Query tensor with shape ``(B, Sq, H, D)`` (fp8).
        :param k: Key tensor with shape ``(B, Sk, H, D)`` (fp8).
        :param v: Value tensor with shape ``(B, Sk, H, D)`` (fp8).
        :param o: Output tensor with shape ``(B, Sq, H, D)`` (``out_dtype``).
        :param lse: ``(B, H, Sq)`` fp32 log-sum-exp output, or ``None`` to
            compile the LSE store out entirely (no dummy buffer needed).
        :param sinks: ``(H,)`` fp32 per-Q-head sink logits; must be ``None``
            exactly when the kernel is configured without ``has_sink``.
        :param seq_q_lens: Per-batch query lengths, or an unused dummy tensor.
        :param seq_kv_lens: Per-batch key/value lengths, or an unused dummy tensor.
        :param amax_o: 1-element Int32 amax buffer (pre-zeroed), or ``None``.
        :param sf_q: ``(B, H_q, tiles, tile_bytes)`` E8M0 Q scale bytes in the
            F8_128x4 order (``tile_bytes = 512 * ceil(head_tile_qk / 128)``);
            ``sf_k`` / ``sf_v`` likewise over the K/V heads (V: ``head_tile_v``).
        :param softmax_scale_log2: ``softmax_scale * log2(e)``.
        :param thd_max_sq: THD only: the PLAN-TIME declared S_q envelope,
            without entering the compile cache key. The persistent grid no
            longer derives from it — it only sizes the ``n_q_tiles`` the LPT
            decodes take, which THD never selects; 0 / ignored when dense.
        :param thd_q_lens: THD only: the CALLER's Q length tensor — (B,)
            per-batch lengths or (B+1,) cu prefix sums — consumed by the
            setup kernel's device-side metadata build (issue #552). None
            (folded out of the ABI) when dense.
        :param thd_kv_lens: THD only: same for the KV side.
        :param thd_lens_form: THD only: runtime bitmask — bit 0: Q is cu,
            bit 1: KV is cu.
        :param thd_n_ctas: THD only: the persistent grid's CTA count. Also
            seeds the claim counter, so CTA c starts on unit c and pulls
            from the counter after that.
        :param stream: CUDA stream used for the launch.
        """
        head_dim_qk = q.shape[3]
        head_dim_v = v.shape[3]
        if cutlass.const_expr(head_dim_qk != k.shape[3] or round_up_head_tile(head_dim_qk) != self.head_tile_qk):
            raise ValueError("runtime Q/K head dimensions must round up to the kernel head_tile_qk")
        if cutlass.const_expr(head_dim_v != o.shape[3] or round_up_head_tile(head_dim_v) != self.head_tile_v):
            raise ValueError("runtime V/O head dimensions must round up to the kernel head_tile_v")
        if cutlass.const_expr(head_dim_qk % 16 != 0 or head_dim_v % 16 != 0):
            raise ValueError("head dims must be multiples of 16 (TMA 16-byte global-stride rule at 1 byte/elem)")
        for sf, tile_bytes in ((sf_q, self.qk_sf_tile_bytes), (sf_k, self.qk_sf_tile_bytes), (sf_v, self.v_sf_tile_bytes)):
            if cutlass.const_expr(len(sf.shape) != 4 or sf.shape[3] != tile_bytes):
                raise ValueError(f"scale tensors must be (B, H, tiles, {tile_bytes}); got shape {tuple(sf.shape)}")

        # Runtime extents and strides were validated by the prepared binder.

        # Exact head dims: split D into I contiguous C-element chunks while
        # preserving the declared (B, S, H, D) global-memory address
        # calculation (TMA encodes the tensors' strides directly, so a THD
        # view may declare a wider token stride; check_support declines
        # strides TMA cannot express); TMA order (C, S, I, H, B) linearizes the SMEM
        # destination as [I][kv_tile][C] in ONE rank-5 copy. Envelope head
        # dims: a rank-4 descriptor keeps the ACTUAL head extent innermost so
        # per-chunk copies zero-fill columns past it (see load_one_kv_tile).
        def kv_tma_desc(t, head_dim, swizzle, swizzle_chunks, swizzle_chunk_elems, envelope):
            if cutlass.const_expr(not envelope):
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

        tma_k_desc = kv_tma_desc(k, head_dim_qk, self.k_tma_swizzle, self.k_tma_swizzle_chunks, self.k_swizzle_chunk_elems, head_dim_qk != self.head_tile_qk)
        tma_v_desc = kv_tma_desc(v, head_dim_v, self.v_tma_swizzle, self.v_tma_swizzle_chunks, self.v_swizzle_chunk_elems, head_dim_v != self.head_tile_v)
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
                cutlass.Int32(q.shape[2]),
                cutlass.Int32(self.q_tile),
                thd_n_ctas,
                True,  # work_prefix: the unit decode binary-searches the prefix (THD_WORK_META_WORDS(B) metadata)
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        # Grid geometry. THD: ceil(max_seq_q / q_tile) tiles per sequence over the
        # REAL batch count (the packed view's batch mode is 1); tiles past a shorter
        # sequence's length drain without work. NOTE thd_max_sq is a __call__
        # argument in this base, not a member.
        # Dense: ceil(S_q / tile_tokens) Q tiles per head; PackGQA puts H_q/G packed
        # heads on the head axis (THD is always unpacked).
        n_q_tiles = ceil_div(thd_max_sq, self.q_tile) if cutlass.const_expr(self.thd_varlen) else ceil_div(q.shape[1], self.tile_tokens)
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
            amax_o,
            sf_q,
            sf_k,
            sf_v,
            tma_k_desc,
            tma_v_desc,
            softmax_scale_log2,
            cutlass.Float32(O_SCALE),
            cutlass.Int32(n_q_tiles),
            scale_o_t,
            sf_o,
            sfo_plane_stride,
            sfo_row_off_b,
            sfo_col_off_h,
            sfo_cols,
            thd_origins=thd_origins,
            thd_origin_specs=thd_origin_specs,
        ).launch(
            grid=grid,
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )


# Profilers and nsys report the owning engine's name; a symbol change, not a program change.
SM120FusedMultiHeadAttentionForward.kernel.set_name_prefix(f"cudnn_{_implementation_contract.NAME}")


# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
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
    has_amax: bool = True,
    scale_o_in_combine: bool = False,
    sfo_geometry: Optional[tuple[int, int, int, int]] = None,
    has_scale_o: bool = False,
    thd_origin_specs=None,
) -> Callable:
    """Compile the dense/packed pointer host; geometry binds at execution.

    ``sfo_geometry``: the block-scaled O's SF_O layout (MXFP8 O
    specializations only). ``has_scale_o``: bind its optional global scale.
    """

    _cache_key = _template_key(globals(), locals(), "compile")
    if not prepared or any(st is not None for st in (q_stride, k_stride, v_stride, o_stride)):
        raise ValueError("SM120 MXFP8 binds runtime strides through the prepared pointer entry only")
    if scale_o_in_combine:
        raise ValueError("MXFP8 has no per-tensor output scale")
    if bool(O_BLOCK_SCALE) != (sfo_geometry is not None):
        raise ValueError("prepared block-output geometry must match the specialization")
    if has_scale_o and not O_BLOCK_SCALE:
        raise ValueError("the MXFP8 scale_o is the block-scaled O's global scale; compile it with a block-scaled O only")
    kernel = SM120FusedMultiHeadAttentionForward(
        in_dtype=IN_DTYPE,
        out_dtype=OUT_DTYPE,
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
        thd_lse_head_major=lse_head_major,
        thd_lse_padded=bool(lse_padded_rows),
        thd_batch=b,
        head_tile_qk=round_up_head_tile(d_qk),
        head_tile_v=round_up_head_tile(d_v),
        q_tile=PARAMS.q_tile,
        kv_tile=PARAMS.kv_tile,
        split_kv=PARAMS.split_kv,
        pack_gqa=PARAMS.pack_gqa,
        qh_per_kh=qh // kh,
        o_block_scale=O_BLOCK_SCALE,
        sfo_geometry=sfo_geometry,
    )
    return _compile_prepared_host(
        kernel,
        IN_DTYPE,
        qh,
        kh,
        d_qk,
        d_v,
        has_lse,
        persistent_ctas,
        _cache_key,
        thd_max_sq=sq if PARAMS.thd_varlen else 0,
        thd_origin_specs=thd_origin_specs,
        output_dtype=OUT_DTYPE,
        has_amax=has_amax,
        sfo_geometry=sfo_geometry,
        has_scale_o=has_scale_o,
    )


def mxfp8_sf_sizes(d_qk: int, d_v: int) -> tuple[int, int, int]:
    """Bytes of one 128-row Q, K and V scale tile for these head dims: the
    per-tile sizes the prepared binder checks the bound scale storage against."""
    qk = mxfp8_sf_tile_bytes(round_up_head_tile(d_qk))
    return qk, qk, mxfp8_sf_tile_bytes(round_up_head_tile(d_v))
