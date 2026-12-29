# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Fused multi-head attention in FP16/BF16 on Hopper WGMMA (sm_90a), including MLA decode.

The CTA tile is (64, 64). QK contracts the specialized 128/256/512/576-column
head tile in one group of k16 instructions. Two compute warpgroups split
V/O into 64/128/256-column halves, each using four k16 PV instructions.
The D512 specialization retains its original arithmetic and geometry.

The kernel implements:
- Three warpgroups per CTA. WG0 issues the TMA loads. WG1 runs QK (SS), the online
  softmax and PV on O half 0 (RS). WG2 runs PV on O half 1 (SS) from the P that WG1
  stages in shared memory.
- One work tile per CTA over (Q tile, head, batch), in NATURAL, LPT or LPT_L2 order.
- Online softmax around an exact sign-aware row anchor, with lane-partial row sums
  quad-reduced only at finalization.
- Separate positive, zero and negative scale paths, plus an FP64 difference path for
  extreme scales.
- A reverse KV walk: boundary tiles mask elements, interior tiles do not.
- Causal masks (top-left or bottom-right), sliding windows, right bands, dense per-batch
  lengths, THD (ragged / packed) batches, PackGQA, per-Q-head sinks, and per-row LSE
  (Stats) in natural log or, under ``stats_log2``, base 2.
- An optional additive bias ``[1|B, 1|H_q, S_q, S_kv]`` on dense, unsplit, unpacked
  tiles: each WG1 warp stages its 16 rows of the tile's bias in shared memory with
  ``cp.async`` before QK, and the softmax forms the natural-unit logit
  ``scale * Q.K + bias`` before masking, anchors the row at its maximum logit and
  subtracts that anchor before the base-2 conversion.

Q occupies a single-stage region. K and V are ``KV_STAGES``-deep rings (four slots for
128-column head tiles, two for 256, one for 512 and MLA), so the producer runs up to
``KV_STAGES`` tiles ahead of QK and PV and a paged tile's page-table reads and TMA overlap
earlier tiles' math. O aliases V's first slot. MLA uses nine SW128 slabs for each of Q and K
and eight for the shared V/O region. P crosses WG1 to WG2 through a two-slot (D576) or
three-slot ring; the alpha and inverse row factors cross through FP32 arrays.

Constraints:
- FP16/BF16 in, O in the input dtype, FP32 accumulation.
- MLA decode adds exact D576/V512. Otherwise D_QK and D_V are multiples of 8 up to 512 (``config_sm90.head_dims_mismatch``);
  the maps carry the actual extents, so loads past D zero-fill and O stores clip.
- Q/K/V/O keep their declared strides: D contiguous, the rest 16-byte multiples.
- ``SdpaFwdDslSm90.check_support`` owns the served set.

WGMMA instructions and descriptors live in FROST ``tile_dsl/wgmma.py``, the tile
operations and softmax arithmetic in ``sm90/_common_hopper.py``.
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import Callable, NamedTuple, Optional, Type

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass.experimental import primitives as prims

from cudnn.frost.compiled_cache import template_key as _template_key
from cudnn.frost.tile_dsl import fp_rn
from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2, DTYPE_FP16, DTYPE_KV_NVFP4, MASK_CAUSAL, MASK_NONE, MASK_PADDED, MASK_SWA
from cudnn.frost.tile_dsl.handles import GmemTileTmaSlice, SmemTile
from cudnn.frost.tile_dsl.mask import compute_kv_loop_bounds, swa_first_page
from cudnn.frost.tile_dsl.pointwise import fp32_to_fp16, opaque_f32_zero
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.scheduler import (
    SCHED_LPT,
    SCHED_LPT_L2,
    SCHED_NATURAL,
    lpt_l2_launch,
    lpt_l2_launch_coords,
    lpt_l2_pow2_bytes,
    lpt_l2_tile_coords,
    lpt_tile_coords,
)
from cudnn.frost.tile_dsl.thd import TENSOR_MAP_QWORDS, THD_MAPS_OFF, thd_port_origin
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_store_commit, tma_store_tile, tma_store_wait
from cudnn.sdpa.fwd.config_sm90 import (
    BI_CHUNK_TILES,
    SCALE_POSITIVE,
    SCALE_ZERO,
    TILE_M,
    TILE_N,
    head_dims_mismatch,
    pack_group,
    thd_meta_words,
    thd_origin_maps,
    thd_origins_off,
)
from cudnn.sdpa.fwd.kernels.sm90.prepared_host import compile_host, host as _host, host_bias as _host_bias, host_scores as _host_scores
from cudnn.sdpa.fwd.kernels.sm90.f16_three_wg.thd_split_host import host_thd_split as _host_thd_split
from cudnn.sdpa.fwd.kernels.sm90.thd_origins import ROW_K, ROW_Q, ROW_STATS, ROW_V, build_thd_origin_setup_kernel, origin_row
from cudnn.sdpa.fwd.kernels.thd_helpers import THD_SETUP_THREADS, build_thd_meta_o_descs_kernel
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import (
    FLT_MAX_F64,
    LN2,
    LOG2_E,
    SCHED_L2_BUDGET_BYTES,
    RolePipelineStates,
    mma_pv,
    mma_qk,
    normalize_row,
    normalize_sink_row,
    owned_row,
    quad_reduce,
    rescale_output,
    score_row,
    score_prefix_mask,
    store_fragment,
    wgmma_descriptor,
    zero_v_tail_rows,
)

from cudnn.sdpa.fwd.kernels.sm90 import bi_class
from cudnn.sdpa.fwd.kernels._mixed_kv import convert_fp8_smem_tile, convert_nvfp4_smem_tile
from cudnn.sdpa.fwd.kernels._load_stage import PagedSource, Ring, gather_key_stride, gather_tile, gather_wait_all
from cudnn.sdpa.fwd.kernels.sm90.f16_three_wg import contract as _template_contract

# Public metadata consumed by the shared loader after dynamic module loading.
TEMPLATE_NAME = _template_contract.TEMPLATE_NAME
from cudnn.sdpa.fwd.kernels.sm90.f16_three_wg.config import TemplateParams, from_shared, validate_params

# The FROST loader injects one immutable specialization before executing this module. A
# direct import uses the dense FP16 defaults.
PARAMS: TemplateParams = from_shared(globals().get("FROST_TEMPLATE_PARAMS", TemplateParams()))
validate_params(PARAMS)

# The tile specializes its scheduler and metadata offsets on the declared batch, except a bounded dense plan.
PREPARED_FIXED_BATCH = not PARAMS.dense_bounded
PREPARED_WORKSPACE_ALIGNMENT = 128
PREPARED_DENSE_FLEX = True
PREPARED_FIXED_SHAPE = not PARAMS.dense_bounded
# A bounded split writes its partials, and the combine reads them, at the live (B, S_q).
PREPARED_SPLIT_LIVE_S_Q = PARAMS.dense_bounded and PARAMS.split_kv > 1
PREPARED_KV_TAIL_NATIVE = True

STORAGE_DTYPE = {DTYPE_FP16: cutlass.Float16, DTYPE_BF16: cutlass.BFloat16}[PARAMS.dtype_qkv]
# FP8 K/V (dtype_kv): the element type of the K/V operands and of the raw slots the producer warpgroup widens.
# NVFP4 K/V: packed E2M1 bytes (two values each), widened with their E4M3 block scales.
KV_DTYPE = {DTYPE_E4M3: cutlass.Float8E4M3FN, DTYPE_E5M2: cutlass.Float8E5M2, DTYPE_KV_NVFP4: cutlass.Uint8}.get(PARAMS.dtype_kv)


class Bars(NamedTuple):
    """Hold one barrier family per field, in allocation order.

    ``kernel`` allocates and initializes the record. Producer -> consumers, with each
    arrival count:

    - ``mb_tma_{q,k,v}_full``: WG0's elected expect-tx arrival plus the TMA bytes -> WG1
      (Q, K, V), WG2 (V).
    - ``mb_tma_{q,k}_empty``: WG1's 4 warps, after its epilogue (Q) and after each QK
      (K).
    - ``mb_tma_v_empty``: the 8 warps of WG1 and WG2, each after its PV half.
    - The K and V families hold one barrier per ``KV_STAGES`` ring slot.
    - ``mb_p_xfer_{full,empty}``: the P_STAGES-deep P ring; WG1's 4 warps publish, WG2's
      4 release.
    - ``mb_alpha_xfer_{full,empty}``: one alpha pair per non-first KV tile, all 128 threads in WG1
      publish and all 128 in WG2 release.
    - ``mb_inv_sum_xfer_full``: WG1's 128 threads publish the inverse row sums once per work
      tile, so it has no EMPTY partner.
    - FP8 K/V only, ``mb_raw_{full,empty}``: ``2 * RAW_STAGES`` raw slots, K's then V's. The loading warp's elected
      expect-tx arrival plus the TMA bytes -> the side's converter warps (``cvt_warps``); their lanes release. The half
      ring's K and V FULL barriers then count the converter warps' lanes instead of the TMA bytes.

    Consumers wait FULL from phase 0, producers EMPTY from phase 1, which passes at once
    on a fresh barrier.
    """

    mb_tma_q_full: object
    mb_tma_q_empty: object
    mb_tma_k_full: object
    mb_tma_k_empty: object
    mb_tma_v_full: object
    mb_tma_v_empty: object

    mb_p_xfer_full: object
    mb_p_xfer_empty: object
    mb_alpha_xfer_full: object
    mb_alpha_xfer_empty: object
    mb_inv_sum_xfer_full: object
    mb_raw_full: object = None
    mb_raw_empty: object = None


def _first_present(*tensors):
    return next(t for t in tensors if t is not None)


class SM90FusedMultiHeadAttentionForward:
    """Configure and launch the native-width SM90 FP16/BF16 FMHA prefill kernel.

    Each CTA runs one query tile and its assigned KV interval through three
    warpgroups. Dense splits write normalized half O and natural-log FP32 Stats
    for the shared fixed-order combine. THD stays unsplit with packed Stats;
    declared strides select token-major or head-major storage.
    """

    # The CTA tile: Q_TILE rows by KV_TILE keys over the HEAD_TILE-column D envelope.
    Q_TILE = TILE_M
    KV_TILE = TILE_N
    QK_TILE = PARAMS.head_tile
    HEAD_TILE = 128 if QK_TILE == 192 else min(QK_TILE, 512)
    PV_HALF = HEAD_TILE // 2
    # Two probability slots leave room for the additional Q and K slabs.
    P_STAGES = 2 if QK_TILE == 576 else 3
    # K/V ring depth, bounded by shared memory: 4 x 32 KiB of K+V at a 128-column tile, 2 x 64 KiB at 256.
    KV_STAGES = 4 if QK_TILE <= 128 else 2 if QK_TILE == 256 else 1
    # setmaxnreg budgets per warpgroup: 128 * (24 + 240 + 240) fits the SM's 65,536.
    REG_BUDGETS = (24, 240, 240)
    # FP8 K/V: raw slots per side, and the 8-element groups a converter lane widens per asm block (the single-converter
    # sides at the producer's 24 registers, and the two-warp FP8 sides at 56).
    RAW_STAGES = 2
    CVT_CHUNKS = 2
    FP8_CVT_CHUNKS = 8

    def __init__(
        self,
        shape: tuple[int, int, int, int, int],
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
        pack_gqa: bool = False,
        qh_per_kh: int = 1,
        scale_mode: int = SCALE_POSITIVE,
        stats_log2: bool = False,
        thd_origins: tuple | None = None,
        split_kv: int = 1,
        page_size: int = 0,
        has_bias: bool = False,
        bias_fp32: bool = False,
        batch_invariant: bool = False,
        d_qk: int | None = None,
        d_v: int | None = None,
        pack_whole: bool = False,
        kv_dtype: Optional[Type[cutlass.Numeric]] = None,
        o_scale: bool = False,
        kv_scale_th: bool = False,
        v_sf_swizzled: bool = False,
        two_ctas: bool = False,
        shared_kv: bool = False,
        dense_bounded: bool = False,
        device_scale: bool = False,
    ):
        """Initialize the SM90 D512 FMHA prefill kernel configuration.

        :param device_scale: (appended) The launch reads ``attn_scale``, a device-resident FP32 one-element scale, and
            multiplies the host ``scale`` (1) by it: the positive path runs at its magnitude, a negative value negates
            every raw score and a zero one zeroes them at scale 1. Positive ``scale_mode``, half K/V, no bias, no
            batch-invariant class.

        :param page_size: Dense-Q paged KV specialization; zero means ordinary
            dense or THD KV. Page sizes divide 64 or are multiples of 64, with
            an eight-row minimum for complete SW128 atoms.
        :param shape: The declared problem ``(b, h_q, h_kv, s_q, s_kv)``, fixed at plan
            time. ``b``, ``h_q`` and ``s_q`` size the grid, and ``s_q``/``s_kv`` are the
            dense lengths that clamp device lengths. Under THD, ``b`` is the sequence
            count and ``s_q``/``s_kv`` are unread: ``thd_max_sq`` sizes the grid at
            launch.
        :param in_dtype: Q/K/V element type (Float16 or BFloat16). It types the SMEM
            tiles and sets ``swizzle_chunk_elems``, the SW128 slab width in columns.
        :param out_dtype: O element type. Must match ``in_dtype``: V and O alias one
            SMEM region.
        :param is_causal: Apply the causal upper bound to QK (``MASK_CAUSAL``).
        :param sched_policy: CTA order over the (Q tile, head, batch) tiles.
            ``SCHED_NATURAL`` launches the 3-D grid; ``SCHED_LPT`` and ``SCHED_LPT_L2``
            use a flat grid for dense inputs. Causal packed MLA also supports LPT on its 3-D grid.
        :param two_ctas: Use the register partition for two resident packed MLA CTAs per SM.
        :param bottom_right: Anchor the diagonal at ``delta = kv_len - q_len`` instead
            of 0.
        :param window_size_left: Sliding-window offset ``W``: key ``k`` is visible from
            row ``q`` when ``k >= q + delta - W`` (``MASK_SWA``). ``None`` leaves the
            left side unbounded.
        :param window_size_right: Right-band offset ``R``: ``k`` is visible when
            ``k <= q + delta + R``. A right bound implies the causal bound;
            ``config_sm90.validate_params`` takes ``R >= 1`` only without ``causal``,
            and spells plain causal as ``causal`` alone.
        :param seq_q_lens_present: Read ``(B,)`` device Q lengths, clamped to ``s_q``.
            Dense only.
        :param seq_kv_lens_present: Read ``(B,)`` device KV lengths, clamped to ``s_kv``.
            THD sets it.
        :param has_sink: Fold the per-Q-head FP32 sink logit from ``sinks`` into the
            softmax denominator, as a virtual column with no V row. A live row with no
            visible key then stores the sink logit as its LSE. ``False`` binds no
            ``sinks`` operand.
        :param thd_varlen: THD (ragged / packed) mode. Q/K/V/O and LSE are packed
            batch-1 views, and ``__call__`` first launches the shared THD setup kernel.
        :param pack_gqa: Pack ``gcd(Q_TILE, qh_per_kh)`` query heads per token.
            Each work head owns one subgroup, and adjacent subgroups may share
            a KV head (e.g. two 64-head subgroups for a 128:1 MQA group).
        :param qh_per_kh: The GQA ratio, refused unless ``h_q == h_kv * qh_per_kh``. Q
            head ``h`` reads KV head ``h // qh_per_kh``. Under ``pack_gqa`` it must
            share a factor with ``Q_TILE``.
        :param scale_mode: The sign of the softmax scale: ``SCALE_POSITIVE``,
            ``SCALE_ZERO`` or ``SCALE_NEGATIVE``. Each sign compiles its own probability
            path, and a negative scale anchors each row at its minimum raw score. The
            runtime ``scale`` must carry this sign.
        :param stats_log2: Store Stats in base 2. The store multiplies each natural-log
            row LSE by ``log2(e)`` after normalization; ``-inf`` stays ``-inf``, and
            ``lse`` None removes it.
        :param thd_origins: THD only: ``config_sm90.TemplateParams.thd_origins``, the
            ports whose bound ragged offsets give each sequence's origin in the caller's
            buffer. ``None`` keeps the packed layout.
        :param split_kv: KV partitions. The producer writes sink-free partials; the
            shared combine folds sinks and the final Stats log base. Dense plans stack
            partials on the batch axis; THD plans write compact ``[split, token]``
            partials at each sequence's packed prefix for the packed combine.
        :param has_bias: Add a ``[1|B, 1|H_q, S_q, S_kv]`` bias to every score: the logit is
            ``scale * Q.K + bias`` in natural units, formed before masking, and the softmax
            then anchors each row at its maximum logit with unit scale, whatever the sign of
            ``scale_mode`` (a zero scale keeps the bias alone). Dense, unsplit and unpacked
            only. ``False`` binds no ``bias`` operand.
        :param bias_fp32: Load the bias as FP32 instead of the Q/K/V dtype.
        :param batch_invariant: Compute the batch-invariant class (``online_softmax_bi``): positive scale, no bias,
            unsplit.
        :param d_qk: The actual Q/K head dim; QK skips k16 steps wholly past it. ``None`` contracts the whole tile.
        :param d_v: The actual V/O head dim. When it fits WG1's O half, WG2 computes nothing (its half is
            all padding), and WG1 neither publishes P nor alpha. ``None`` keeps both halves.
        :param kv_dtype: FP8 K/V (``Float8E4M3FN`` / ``Float8E5M2``) of the batch-invariant class at head tile 128:
            WG0 warp 0 loads each K and V tile into a raw slot, and warps 1 (K) and 2 (V) widen it exactly into the
            half ring. The THD setup launches copy the raw maps, so packed K/V take the same path. Paged K/V need pages
            of at least 8 tokens. ``None`` keeps K/V in ``in_dtype``.
        :param o_scale: Multiply O by the runtime ``o_scale`` (the V descale) before its one rounding. FP8 K/V only.
        :param kv_scale_th: FP8 K/V with FP32 per-(token, KV head) scales ``sf_k`` / ``sf_v``: key k's score is
            ``mul(s_k, ks_k)`` before the mask and the max, its PV operand ``cvt(mul(p_k, vs_k))`` (+0 for a masked key),
            and ``l`` sums the unscaled ``p_k``. Dense, paged or ragged K/V; not with ``o_scale``.
        :param v_sf_swizzled: NVFP4 K/V (``kv_dtype`` ``Uint8``, packed E2M1) over paged K/V: V's block scales are in
            the 4-token swizzle (``stage_block_scales``), K's key-major.
        :param shared_kv: MLA decode (576 / 512) whose V is K's first 512 columns: each K tile is loaded once into a
            two-slot ring, both PV halves read V from it, and a slot is released after both PV halves.
        """

        _, h_q, h_kv, _, _ = shape
        if out_dtype != in_dtype:
            raise ValueError("prefill_d512_f16_sm90: out_dtype must match in_dtype; V and O alias one SMEM region")
        if h_q != h_kv * qh_per_kh:
            raise ValueError(f"prefill_d512_f16_sm90: KV-head addressing needs H_q == H_kv * qh_per_kh; got {h_q}, {h_kv}, {qh_per_kh}")
        self.b, self.h_q, self.h_kv, self.s_q, self.s_kv = shape
        self.storage_dtype = in_dtype
        self.out_dtype = out_dtype
        self.sched_policy = sched_policy
        self.bottom_right = bottom_right
        # Band model: a right bound, plain or widened causal, sets MASK_CAUSAL, and a
        # left bound sets MASK_SWA. An offset whose flag is clear stays 0 and folds
        # away.
        self.window_left = window_size_left or 0
        self.window_right = window_size_right or 0
        self.mask_flags = (MASK_CAUSAL if is_causal or window_size_right is not None else MASK_NONE) | (MASK_SWA if window_size_left is not None else MASK_NONE)
        self.banded = self.mask_flags != MASK_NONE
        # Without a band, compute_kv_loop_bounds never reads the diagonal, so this flag
        # is inert there and True is the value it keeps.
        self.kv_loop_bottom_right = self.bottom_right if self.banded else True
        self.has_sink = has_sink
        self.fold_sink = has_sink and split_kv == 1
        self.split_kv = split_kv
        self.thd_varlen = thd_varlen
        self.page_size = page_size
        # Dense unpaged plans read S_q and S_kv from the views at launch, so one artifact serves every length; THD and
        # paged plans keep the declared envelope.
        self.runtime_s = not thd_varlen and page_size == 0
        # Dense shape overrides: ``shape`` is the declared envelope; the grid's batch and every length follow the live
        # views, so no declared length fact (whole Q tiles, square, KV-tile aligned) may fold.
        if dense_bounded and not (self.runtime_s and sched_policy == SCHED_NATURAL and not batch_invariant):
            raise ValueError("prefill_d512_f16_sm90: dense shape overrides run the dense unpaged body in NATURAL order")
        self.dense_bounded = dense_bounded
        self.kv_tma_rows = min(page_size, self.KV_TILE) if page_size else self.KV_TILE
        # Pages below the 8-row swizzle atom on 128-column tiles: the producer warpgroup gathers K/V rows with 16 B cp.async
        # into the TMA box layout (one granule per thread per key) instead of one box per page. The K/V full barriers then
        # count the 128 gather threads, and the consumers fence the async proxy after them.
        # The producer warpgroup's 128 threads must cover whole K and V rows: D64 to D512 (not D576's 72 granules).
        # D512 gathers only one-token pages: at pages 2 and 4 the per-page TMA box is faster there.
        self.page_gather = (
            0 < page_size < (2 if self.QK_TILE == 512 else 8)
            and (self.QK_TILE, self.HEAD_TILE) in ((128, 128), (256, 256), (512, 512))
            and self.Q_TILE == self.KV_TILE == 64
        )
        # A gather wider than 128 columns spills at the producer's 24 registers; 56 + 224 + 224 keeps the SM's total.
        # Two resident CTAs start with 80 registers/thread. WG0 gives 56 to WG1.
        self.min_blocks_per_mp = 2 if two_ctas else 0
        self.reg_budgets = (24, 136, 80) if two_ctas else (56, 224, 224) if self.page_gather and self.QK_TILE > 128 else self.REG_BUDGETS
        self.kv_dtype = kv_dtype
        self.low_bit_kv = kv_dtype is not None
        self.o_scale = o_scale
        if o_scale and not self.low_bit_kv:
            raise ValueError("prefill_d512_f16_sm90: o_scale is the V descale of FP8 K/V")
        self.kv_scale_th = kv_scale_th
        if kv_scale_th and (not self.low_bit_kv or o_scale):
            raise ValueError("prefill_d512_f16_sm90: per-key scales need FP8 K/V and no o_scale")
        # NVFP4 K/V: Uint8 raw slots of packed E2M1 bytes, widened with the E4M3 block scales sf_k / sf_v (D / 16 per key).
        self.nvfp4_kv = kv_dtype is cutlass.Uint8
        self.kv_pack = 2 if self.nvfp4_kv else 1
        self.v_sf_swizzled = v_sf_swizzled
        # Scale bytes per key in the converters' staging rows: the head tile's blocks, zero past D.
        self.sf_row = self.QK_TILE // 16
        self.sf_cols = tuple((d or self.QK_TILE) // 16 for d in (d_qk, d_v))
        if self.nvfp4_kv and (kv_scale_th or (thd_varlen and page_size == 0)):
            raise ValueError("prefill_d512_f16_sm90: NVFP4 K/V takes dense or paged K/V and no per-key scales")
        if v_sf_swizzled and not (self.nvfp4_kv and page_size > 0 and page_size % 4 == 0):
            raise ValueError("prefill_d512_f16_sm90: swizzled V block scales need paged NVFP4 K/V, pages a multiple of 4")
        if self.low_bit_kv:
            if kv_dtype not in (cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8):
                raise ValueError(f"prefill_d512_f16_sm90: low-bit K/V must be E4M3, E5M2 or NVFP4 (Uint8); got {kv_dtype}")
            # The converters write the half ring whole tiles at a time in 64-column SW128 slabs.
            if (self.QK_TILE, self.HEAD_TILE, self.KV_TILE) != (128, 128, 64) or has_bias or self.page_gather or 0 < page_size < 8:
                raise ValueError("prefill_d512_f16_sm90: FP8 K/V runs at head tile 128 without a bias (paged: pages of at least 8)")
            if not batch_invariant and (self.nvfp4_kv or kv_scale_th):
                raise ValueError("prefill_d512_f16_sm90: NVFP4 K/V and per-key FP8 scales run the batch-invariant class")
        # FP8 K/V: two warps widen each side (each side's first also loads it), FP8_CVT_CHUNKS groups per asm block at a
        # 56-register producer. A 384-thread CTA launches with 168 registers a thread, so the compute warpgroups give up
        # the difference (56 + 224 + 224); a larger total would leave their setmaxnreg increase waiting forever. NVFP4 and
        # per-key scales stage scales per side in one converter warp beside a load warp, at REG_BUDGETS.
        self.cvt_warps = 2 if self.low_bit_kv and not (self.nvfp4_kv or kv_scale_th) else 1
        if self.cvt_warps == 2:
            self.reg_budgets = (56, 224, 224)
        self.thd_origins = thd_origins if thd_varlen else None
        self.thd_split = thd_varlen and split_kv > 1
        # Dense graphs clamp per-sequence device lengths to the declared envelope; THD
        # reads its lengths from the setup launch's metadata instead.
        self.dense_q_lengths = not thd_varlen and seq_q_lens_present
        self.dense_kv_lengths = not thd_varlen and seq_kv_lens_present
        # The first visited tile may hold rows past the runtime KV length: a dense graph's pad rows, or the stale rows of
        # a THD sequence's last live page.
        self.sanitize_kv_tail = self.dense_kv_lengths or (thd_varlen and page_size > 0)

        self.pack_gqa = pack_gqa
        self.qh_per_kh = qh_per_kh
        # The packed heads per token row-group: the whole group (pack_whole; config_sm90.packs_whole_group), else equal
        # subgroups that divide the 64-row tile. A whole group that does not divide it leaves the rows past live_q_rows dead:
        # a dead row's (token, head) names the next tile's first token, so no per-row store may write it.
        self.heads_per_tile = pack_group(qh_per_kh, pack_whole, self.Q_TILE) if pack_gqa else 1
        self.live_q_rows = self.Q_TILE // self.heads_per_tile * self.heads_per_tile
        self.scale_mode = scale_mode
        if has_bias and (thd_varlen or page_size or split_kv != 1 or pack_gqa):
            raise ValueError("prefill_d512_f16_sm90: an additive bias is dense, nonpaged, unsplit and unpacked")
        self.has_bias = has_bias
        self.bias_dtype = (cutlass.Float32 if bias_fp32 else in_dtype) if has_bias else None
        if has_bias and bias_fp32 and self.HEAD_TILE == 512:
            raise ValueError("prefill_d512_f16_sm90: an FP32 bias tile does not fit beside the D512 storage; bias the D512 tile in the Q/K/V dtype")
        # The staged bias tile: Q_TILE rows of KV_TILE keys as 128-byte column slabs (one for a
        # 16-bit bias, two for FP32), each row's 16-byte chunks XOR-swizzled by row % 8.
        self.bias_elem_bytes = self.bias_dtype.width // 8 if has_bias else 0
        self.bias_slabs = self.KV_TILE * self.bias_elem_bytes // 128 if has_bias else 0
        # The softmax's numerical path. Without a bias it is the scale's sign. With one, the
        # scores reach the softmax as natural-unit logits, so the row runs the positive path at
        # unit scale (scale_mode then only says how a logit is formed).
        self.softmax_mode = SCALE_POSITIVE if has_bias else scale_mode
        if device_scale and (scale_mode != SCALE_POSITIVE or has_bias or batch_invariant or self.low_bit_kv or o_scale):
            raise ValueError("prefill_d512_f16_sm90: a device attn_scale runs the positive half-precision path without bias")
        self.device_scale = device_scale
        # The anchor is the raw-score extremum that maximizes the scaled score: the
        # maximum for a non-negative scale, the minimum for a negative one, with the
        # sentinel as its identity.
        self.anchor_sentinel = -cutlass.Float32.inf if self.softmax_mode >= SCALE_ZERO else cutlass.Float32.inf
        self.stats_log2 = stats_log2 and split_kv == 1
        # The final Stats base, which a THD split's combine applies.
        self.final_stats_log2 = stats_log2
        if batch_invariant and (scale_mode != SCALE_POSITIVE or has_bias):
            raise ValueError("prefill_d512_f16_sm90: the batch-invariant class requires a positive scale and no bias")
        self.bi = batch_invariant
        # Tiles per merged chunk; 0 folds the row as one chunk (the D512/D576 storage has no room for a merged O).
        self.bi_chunk_tiles = BI_CHUNK_TILES if batch_invariant and self.QK_TILE <= 256 else 0
        self.bi_merge = self.bi_chunk_tiles > 0
        # The class's split placement: CTA j runs the absolute chunk j and stores its merged state raw for bi_fixup.
        self.bi_split = batch_invariant and split_kv > 1
        if self.bi_split and (not self.bi_merge or (thd_varlen and not page_size)):
            raise ValueError("prefill_d512_f16_sm90: the batch-invariant split needs merged chunks (head tile <= 256) and dense queries or paged K/V")
        self.qk_steps = (self.QK_TILE if d_qk is None else min(self.QK_TILE, -(-d_qk // 16) * 16)) // 16
        self.d_qk = self.QK_TILE if d_qk is None else d_qk
        self.d_v = self.HEAD_TILE if d_v is None else d_v
        # WG2's O half holds no real column: WG1 runs the walk alone. Merged batch-invariant chunks keep WG2.
        self.wg2_idle = d_v is not None and d_v <= self.HEAD_TILE // 2 and not self.bi_merge
        self.shared_kv = shared_kv
        if shared_kv:
            if (self.QK_TILE, self.HEAD_TILE) != (576, 512) or self.low_bit_kv or self.page_gather or has_bias or batch_invariant or self.wg2_idle:
                raise ValueError("prefill_d512_f16_sm90: shared K/V serves the 16-bit MLA tile (576 / 512) without gather, bias or the batch-invariant class")
            # V's eight slabs are K's first eight, so the V region becomes a second K slot. P lands in its tile's own
            # slot, in the ninth (RoPE) slab that QK has finished reading, so the P ring takes no SMEM of its own.
            self.KV_STAGES, self.P_STAGES = 2, 2

        # Named-barrier ids. The init publish takes barrier_cta_sync's default id 0, so
        # the named ones start at 1. Id 1 is the V/O alias rendezvous of the 256 PV
        # threads. Ids 2 and 3 order each O half's four staging warps before its TMA
        # store.
        self.bar_vo = 1
        self.bar_o_half_base = 2
        # Ids 4 and 5 order each compute warpgroup's V-tail zeroing before its PV.
        self.bar_v_tail_base = 4

        self.threads_per_cta = len(self.REG_BUDGETS) * cute.arch.THREADS_PER_WARPGROUP

        self._setup_attributes()

    def _setup_attributes(self):
        """Compute derived tile, MMA, SMEM, and TMA constants."""

        # Tiling; __call__ sizes the Q-tile axis from the Q extent (THD: thd_max_sq).
        self.tokens_per_tile = self.Q_TILE // self.heads_per_tile
        self.heads = self.h_q // self.heads_per_tile
        # Every launched Q row is real only on a dense graph whose declared Q length is
        # whole tiles; online_softmax's row-validity test and _run_unit's partial-tile
        # guard fold away.
        self.q_rows_full = not (self.thd_varlen or self.dense_q_lengths or self.dense_bounded) and self.s_q % self.tokens_per_tile == 0
        self.square = self.s_q == self.s_kv and not self.dense_bounded
        # A runtime-S launch cannot fold length facts a constant S would, so state the ones the key implies:
        # - a live row r of a square causal plan (no right window) sees columns <= r < S_q == S_kv, so the KV-tail mask
        #   is implied;
        # - without causal or a left window and with whole Q tiles, only the first (KV-tail) tile is ever masked.
        causal_bounds_kv = self.square and self.mask_flags == MASK_CAUSAL and self.window_right == 0 and not (self.dense_q_lengths or self.dense_kv_lengths)
        # S_kv a whole number of KV tiles leaves no column past the tail. The key names the mask this leaves (kv_tail_mask).
        self.kv_aligned = self.runtime_s and not (self.dense_kv_lengths or self.dense_bounded) and self.s_kv % self.KV_TILE == 0
        self.kv_tail_mask = MASK_NONE if self.runtime_s and (causal_bounds_kv or self.kv_aligned) else MASK_PADDED
        self.boundary_phases = not (self.runtime_s and self.mask_flags == MASK_NONE and self.q_rows_full)
        # Q and K have equal row counts. V/O retain their own width.
        self.qk_tile_elems = self.Q_TILE * self.QK_TILE
        # One raw K or V slot in its storage elements (NVFP4: bytes, two values each).
        self.raw_slot_elems = self.qk_tile_elems // self.kv_pack
        self.vo_half_elements = self.Q_TILE * self.PV_HALF
        self.kv_tile_elems = self.KV_TILE * self.HEAD_TILE
        # One ring slot's distance in 16-byte descriptor start units.
        self.k_slot_units = self.qk_tile_elems * self.storage_dtype.bytes // 16
        self.v_slot_units = self.k_slot_units if self.shared_kv else self.kv_tile_elems * self.storage_dtype.bytes // 16
        self.p_xfer_elems = self.Q_TILE * self.KV_TILE
        # Distance between P slots: a K slot under shared K/V (P sits in its tile's ninth slab), else one P tile.
        self.p_slot_elems = self.qk_tile_elems if self.shared_kv else self.p_xfer_elems

        # MMA, per 128-thread warpgroup: a thread's QK C slots per row, and its O-half C
        # slots.
        self.qk_row_slots = self.p_xfer_elems // cute.arch.THREADS_PER_WARPGROUP // 2
        self.o_fragment_slots = self.vo_half_elements // cute.arch.THREADS_PER_WARPGROUP
        # Row r's FP32 factor sits at slot 2*r of the alpha and inverse arrays.
        # WG1 writes each slot and WG2 reads it for its O half.
        self.row_factor_elems = 2 * self.Q_TILE

        # TMA: every region moves in SW128 slabs of 128-byte rows, so one Q_TILE x
        # HEAD_TILE tile is tma_swizzle_chunks boxes of swizzle_chunk_elems columns,
        # slab_elements apart in SMEM. Q/K may load one additional slab.
        # __call__ builds the maps themselves, over the caller's strides.
        def get_swizzle(head_tile: int):
            head_bytes = head_tile * self.storage_dtype.bytes
            # SW128 only: wgmma_descriptor hard-codes the 8-row x 128-byte atom
            # (SBO=1024, LBO=16/8192) with no mode to select, so a 64- or 32-byte
            # swizzle would load correctly and then be misread.
            if head_bytes % 128:
                raise ValueError(f"prefill_d512_f16_sm90: a {head_bytes} B head tile is not whole SW128 slabs, which every WGMMA descriptor assumes")
            swizzle, span = cuda.TensorMapSwizzle.s128b, 128
            return swizzle, head_bytes // span, head_tile // (head_bytes // span)

        self.tma_swizzle, self.tma_swizzle_chunks, self.swizzle_chunk_elems = get_swizzle(self.HEAD_TILE)
        self.slab_elements = self.Q_TILE * self.swizzle_chunk_elems

    def tma_slice(self, tma_desc, desc_ptr, head_idx, seq_coord, batch_idx, tma_order, d_coord=None, batched=False):
        """Return one TMA box at view coordinates ``(batch, head, token, d)``.

        The coordinates are listed in the map's own axis order. A dense box reads the
        grid-constant ``tma_desc`` with ``desc_ptr`` None. Under THD a runtime
        ``desc_ptr`` overrides it: O reads its own sequence's map, K and V the one
        clamped map every sequence shares (their own sequence's maps under caller-buffer
        origins), and Q keeps the grid-constant map. THD maps
        drop the batch axis, except ``batched`` ones: paged K/V pools (batch = page) and
        split O partials (batch = split). A PackGQA Q/O box spans ``heads_per_tile`` heads
        from ``head_idx``. ``tma_order`` is the port's ``self.tma_orders`` entry, the view
        modes ``__call__`` listed innermost first.
        """
        three_d = self.thd_varlen and not batched
        view = ((head_idx, seq_coord) if three_d else (batch_idx, head_idx, seq_coord)) + (cutlass.Int32(0) if d_coord is None else d_coord,)
        return GmemTileTmaSlice(tma_desc, tuple(view[mode] for mode in tma_order), desc_ptr=desc_ptr)

    @cute.jit
    def load_q_tile_tma(
        self,
        sQ: SmemTile,
        tma_q_desc: cutlass.GridConstant[cuda.TensorMap],
        mbar: MBarrier,
        work,
    ) -> None:
        """Launch the TMA loads for the resident Q tile into its eight SW128 slabs.

        The producer warp calls this after the caller's EMPTY wait; the consumer's FULL
        wait completes the transfer. A PackGQA Q box spans heads_per_tile heads from the
        tile's first query head and lands head-fast, in the (D, H, S, B) map order.

        :param sQ: The destination SmemTile, tma_loads_per_tile slabs.
        :param tma_q_desc: Q's grid-constant map, dense and THD alike. Q needs no
            runtime map: a tile overhanging a sequence end lands rows the O store's
            clipped map discards.
        :param mbar: Q's FULL barrier.
        :param work: The decoded work tile, read for its Q coordinates and THD token
            origin.
        """
        # Keep this construction above the arrive: work.head * heads_per_tile is
        # evaluated here, not after the Q FULL arrive.
        q_coord = work.q_base + work.q_offset if cutlass.const_expr(self.thd_varlen) else work.q_base
        source = self.tma_slice(tma_q_desc, None, work.head * self.heads_per_tile, q_coord, work.batch, self.tma_orders[0])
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
        """Launch the TMA loads for one whole K or V tile into its eight SW128 slabs.

        The producer warp calls this after the caller's EMPTY wait; the consumer's FULL
        wait completes the transfer. The map's D extent bounds the box, so there is no
        envelope parameter.

        :param s_dst: The destination SmemTile, sK or sV, tma_loads_per_tile slabs.
        :param tma_desc: The port's grid-constant map.
        :param mbar: The port's FULL barrier.
        :param work: The decoded work tile, read for its KV head, batch, THD token
            origin and, under THD, the clamped map every sequence shares on this port
            (this sequence's own map under caller-buffer origins).
        :param kv_seq_idx: The first token of the box, from the caller's reverse KV
            walk.
        :param is_v: Select the V port over the K one: its THD map pointer and map axis
            order.
        """
        # is_v picks the port at trace time, so no branch is staged. This construction
        # carries no arithmetic, so it has no ordering constraint against the arrive.
        if cutlass.const_expr(self.page_size > 0):
            table = work.block_table_v if is_v else work.block_table
            parts = self.KV_TILE // self.kv_tma_rows
            mbar.arrive(n_bytes=tma_desc.global_tx_bytes() * s_dst.tma_loads_per_tile * parts, pred=prims.elect_sync())
            if cutlass.const_expr(self.kv_tma_rows < 8):
                # Pages below the swizzle atom take one box per page: each lane reads its own table entries and issues its
                # own boxes, instead of one elected lane issuing all of them.
                lane = cute.arch.lane_idx()
                desc_ptr = tma_desc.get_ptr()
                for rnd in cutlass.range_constexpr((parts + cute.arch.WARP_SIZE - 1) // cute.arch.WARP_SIZE):
                    part = lane + cutlass.Int32(rnd * cute.arch.WARP_SIZE)
                    if part < parts:
                        token = kv_seq_idx + part * self.kv_tma_rows
                        page = cutlass.Int32(-1)
                        if token < work.kv_len:
                            page = table[work.batch, token // self.page_size]
                        source = self.tma_slice(tma_desc, None, work.kv_head, token % self.page_size, page, self.tma_orders[2 if is_v else 1], batched=True)
                        base = s_dst.base.subview(part * (self.kv_tma_rows * s_dst.tma_granu_elems))
                        for i in cutlass.range_constexpr(s_dst.tma_loads_per_tile):
                            coords = [source.coord_d + cutlass.Int32(i * s_dst.tma_granu_elems)] + list(source.coords[1:])
                            prims.cp_async_bulk_tensor_shared_cta_global(base.subview(i * s_dst.tma_subtile_stride_elems), desc_ptr, coords, mbar.smem_ptr)
            for part in cutlass.range_constexpr(parts if self.kv_tma_rows >= 8 else 0):
                token = kv_seq_idx + part * self.kv_tma_rows
                # Dead subpages, and those before the request's first visible page, still
                # issue zero-filling TMA boxes, preserving the barrier byte count without
                # reading those page-table entries.
                page = cutlass.Int32(-1)
                if (token >= work.kv_first) & (token < work.kv_len):
                    page = table[work.batch, token // self.page_size]
                source = self.tma_slice(tma_desc, None, work.kv_head, token % self.page_size, page, self.tma_orders[2 if is_v else 1], batched=True)
                chunk = SimpleNamespace(
                    base=s_dst.base.subview(part * self.kv_tma_rows * s_dst.tma_granu_elems),
                    tma_loads_per_tile=s_dst.tma_loads_per_tile,
                    tma_granu_elems=s_dst.tma_granu_elems,
                    tma_subtile_stride_elems=s_dst.tma_subtile_stride_elems,
                )
                tma_load_tile(chunk, source, mbar.smem_ptr)
        else:
            desc_ptr = work.v_desc_ptr if is_v else work.k_desc_ptr
            kv_coord = kv_seq_idx + work.kv_offset if cutlass.const_expr(self.thd_varlen) else kv_seq_idx
            source = self.tma_slice(tma_desc, desc_ptr, work.kv_head, kv_coord, work.batch, self.tma_orders[2 if is_v else 1])
            mbar.arrive(n_bytes=tma_desc.global_tx_bytes() * s_dst.tma_loads_per_tile, pred=prims.elect_sync())
            # Caller-origin maps were acquired once at the top of tmaldg_warp_group.
            tma_load_tile(s_dst, source, mbar.smem_ptr, acquire=self.thd_origins is None)

    @cute.jit
    def tmaldg_warp_group(self, sQ, sK, sV, bars, tma_q_desc, tma_k_desc, tma_v_desc, work, k_pool=None, v_pool=None, sRaw=None):
        """Load resident Q once, then the reverse K/V tiles both PV halves consume.

        Warp 0 of producer warpgroup WG0 owns the waits, the reverse walk and the drain.
        WG1's epilogue releases Q. K and V fill the same ring slot once per KV step, each
        after its own EMPTY wait on that slot. The closing waits on every slot's last
        generation leave no TMA payload in flight at exit. Low-bit K/V fill raw slots instead:
        per-tensor FP8 runs two loading-and-widening warps a side (``load_and_widen_side``);
        NVFP4 and per-key scales run warp 0's loads (``load_raw_kv_tiles``) and widen in
        warps 1 and 2.
        """
        tid = cute.arch.thread_idx()[0]
        if cutlass.const_expr(self.low_bit_kv):
            if (work.q_base < work.q_len) & (work.iterations > 0):
                warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
                if cutlass.const_expr(self.cvt_warps == 2):
                    if warp < 2:
                        self.load_and_widen_side(sQ, sRaw, sK, bars.mb_tma_k_full, bars.mb_tma_k_empty, bars, tma_q_desc, tma_k_desc, work, 0, warp)
                    else:
                        self.load_and_widen_side(sQ, sRaw, sV, bars.mb_tma_v_full, bars.mb_tma_v_empty, bars, tma_q_desc, tma_v_desc, work, 1, warp - 2)
                elif warp == 0:
                    self.load_raw_kv_tiles(sQ, sRaw, bars, tma_q_desc, tma_k_desc, tma_v_desc, work)
                elif warp == 1:
                    self.widen_kv_tiles(sRaw, sK, bars.mb_tma_k_full, bars.mb_tma_k_empty, bars, work, side=0)
                elif warp == 2:
                    self.widen_kv_tiles(sRaw, sV, bars.mb_tma_v_full, bars.mb_tma_v_empty, bars, work, side=1)
        elif (work.q_base < work.q_len) & (work.iterations > 0):
            if tid < cute.arch.WARP_SIZE:
                # EMPTY waits start at phase 1, which passes at once, so the first trip
                # needs no branch. One state serves K and V, which refill together.
                q_empty_state = PipelineState.start(phase=1)
                kv_empty_state = PipelineState.start(phase=1)
                if cutlass.const_expr(self.thd_origins is not None and self.page_size == 0):
                    # This sequence's own K/V maps: acquire each once for this warp and
                    # start their fetch before the Q load, so the K/V loads below need no
                    # per-tile acquire (with shared maps every CTA hits one cached map).
                    for desc_ptr in (work.k_desc_ptr, work.v_desc_ptr):
                        prims.fence_proxy_acquire(prims.MemScope.GPU, desc_ptr, 128, from_proxy=prims.Proxy.GENERIC, to_proxy=prims.Proxy.TENSORMAP)
                        prims.prefetch_tensormap(desc_ptr)
                bars.mb_tma_q_empty.wait(q_empty_state.phase)
                q_empty_state = advance(q_empty_state, 1)
                self.load_q_tile_tma(sQ, tma_q_desc, bars.mb_tma_q_full, work)
                if cutlass.const_expr(self.page_gather):
                    kv_empty_state = self.gather_kv_tiles(sK, sV, bars, work, k_pool, v_pool, tid)
                else:
                    for kv_step in cutlass.range(work.iterations, unroll=1):
                        kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
                        slot = kv_empty_state.idx
                        bars.mb_tma_k_empty[slot].wait(kv_empty_state.phase)
                        self.load_one_kv_tile(sK.shifted(slot * self.qk_tile_elems), tma_k_desc, bars.mb_tma_k_full[slot], work, kv_seq_idx, is_v=False)
                        if cutlass.const_expr(not self.shared_kv):
                            bars.mb_tma_v_empty[slot].wait(kv_empty_state.phase)
                            self.load_one_kv_tile(sV.shifted(slot * self.kv_tile_elems), tma_v_desc, bars.mb_tma_v_full[slot], work, kv_seq_idx, is_v=True)
                        kv_empty_state = advance(kv_empty_state, self.KV_STAGES)
                bars.mb_tma_q_empty.wait(q_empty_state.phase)
                # A slot never filled passes at once (EMPTY starts at phase 1).
                for _ in cutlass.range_constexpr(self.KV_STAGES):
                    bars.mb_tma_k_empty[kv_empty_state.idx].wait(kv_empty_state.phase)
                    if cutlass.const_expr(not self.shared_kv):
                        bars.mb_tma_v_empty[kv_empty_state.idx].wait(kv_empty_state.phase)
                    kv_empty_state = advance(kv_empty_state, self.KV_STAGES)
            elif cutlass.const_expr(self.page_gather):
                self.gather_kv_tiles(sK, sV, bars, work, k_pool, v_pool, tid)
                gather_wait_all()

    @cute.jit
    def load_and_widen_side(self, sQ, sRaw, s_ring, ring_full, ring_empty, bars, tma_q_desc, tma_desc, work, side: cutlass.Constexpr[int], part):
        """FP8 K/V, WG0 warps ``2 * side`` and ``2 * side + 1``: each widens its half of every tile of K (side 0) or V
        (side 1) into the half ring, and the side's first warp refills the side's raw slots by TMA ``RAW_STAGES`` tiles
        ahead, after both warps' EMPTY arrives (side 0's also loads Q first). Both warps wait every load's FULL, so no TMA
        payload is in flight at exit."""
        issuer = part == cutlass.Int32(0)
        q_empty_state = PipelineState.start(phase=1)
        if issuer:
            if cutlass.const_expr(self.thd_origins is not None and self.page_size == 0):
                desc_ptr = work.v_desc_ptr if cutlass.const_expr(side == 1) else work.k_desc_ptr
                prims.fence_proxy_acquire(prims.MemScope.GPU, desc_ptr, 128, from_proxy=prims.Proxy.GENERIC, to_proxy=prims.Proxy.TENSORMAP)
                prims.prefetch_tensormap(desc_ptr)
            if cutlass.const_expr(side == 0):
                bars.mb_tma_q_empty.wait(q_empty_state.phase)
                self.load_q_tile_tma(sQ, tma_q_desc, bars.mb_tma_q_full, work)
            for t in cutlass.range_constexpr(self.RAW_STAGES):
                if t < work.iterations:
                    slot = t + side * self.RAW_STAGES
                    tile = (work.kv_right - 1 - t) * self.KV_TILE
                    self.load_one_kv_tile(sRaw.shifted(slot * self.raw_slot_elems), tma_desc, bars.mb_raw_full[slot], work, tile, is_v=side == 1)
        q_empty_state = advance(q_empty_state, 1)
        raw_state = PipelineState.start(phase=0)
        ring_state = PipelineState.start(phase=1)
        for kv_step in cutlass.range(work.iterations, unroll=1):
            raw_slot = raw_state.idx + cutlass.Int32(side * self.RAW_STAGES)
            bars.mb_raw_full[raw_slot].wait(raw_state.phase)
            ring_empty[ring_state.idx].wait(ring_state.phase)
            raw = sRaw.shifted(raw_slot * self.raw_slot_elems)
            dst = s_ring.shifted(ring_state.idx * self.qk_tile_elems)
            convert_fp8_smem_tile(raw, dst, 128, self.storage_dtype, chunks=self.FP8_CVT_CHUNKS, part=part, parts=2, alu=self.storage_dtype == cutlass.BFloat16)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            bars.mb_raw_empty[raw_slot].arrive()
            ring_full[ring_state.idx].arrive()
            if issuer:
                if kv_step + self.RAW_STAGES < work.iterations:
                    bars.mb_raw_empty[raw_slot].wait(raw_state.phase)
                    tile = (work.kv_right - 1 - kv_step - self.RAW_STAGES) * self.KV_TILE
                    self.load_one_kv_tile(raw, tma_desc, bars.mb_raw_full[raw_slot], work, tile, is_v=side == 1)
            raw_state = advance(raw_state, self.RAW_STAGES)
            ring_state = advance(ring_state, self.KV_STAGES)
        if cutlass.const_expr(side == 0):
            if issuer:
                bars.mb_tma_q_empty.wait(q_empty_state.phase)

    @cute.jit
    def load_raw_kv_tiles(self, sQ, sRaw, bars, tma_q_desc, tma_k_desc, tma_v_desc, work):
        """FP8 K/V, WG0 warp 0: Q once, then each reverse-walk tile's K and V into raw slot ``t % RAW_STAGES`` of
        their side, each after that slot's EMPTY wait. The closing waits on every raw slot's last generation leave no
        TMA payload in flight at exit; the half ring's own drain is the converters' (their EMPTY waits)."""
        q_empty_state = PipelineState.start(phase=1)
        raw_state = PipelineState.start(phase=1)
        bars.mb_tma_q_empty.wait(q_empty_state.phase)
        q_empty_state = advance(q_empty_state, 1)
        self.load_q_tile_tma(sQ, tma_q_desc, bars.mb_tma_q_full, work)
        for kv_step in cutlass.range(work.iterations, unroll=1):
            kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
            k_slot = raw_state.idx
            v_slot = raw_state.idx + cutlass.Int32(self.RAW_STAGES)
            bars.mb_raw_empty[k_slot].wait(raw_state.phase)
            self.load_one_kv_tile(sRaw.shifted(k_slot * self.raw_slot_elems), tma_k_desc, bars.mb_raw_full[k_slot], work, kv_seq_idx, is_v=False)
            bars.mb_raw_empty[v_slot].wait(raw_state.phase)
            self.load_one_kv_tile(sRaw.shifted(v_slot * self.raw_slot_elems), tma_v_desc, bars.mb_raw_full[v_slot], work, kv_seq_idx, is_v=True)
            raw_state = advance(raw_state, self.RAW_STAGES)
        bars.mb_tma_q_empty.wait(q_empty_state.phase)
        for _ in cutlass.range_constexpr(self.RAW_STAGES):
            bars.mb_raw_empty[raw_state.idx].wait(raw_state.phase)
            bars.mb_raw_empty[raw_state.idx + cutlass.Int32(self.RAW_STAGES)].wait(raw_state.phase)
            raw_state = advance(raw_state, self.RAW_STAGES)

    @cute.jit
    def widen_kv_tiles(self, sRaw, s_ring, ring_full, ring_empty, bars, work, side: cutlass.Constexpr[int]):
        """FP8 K/V, WG0 warp ``1 + side``: widen each tile's raw K (side 0) or V (side 1) slot into the next half ring
        slot, in the walk's order. Every FP8 value is exact in FP16 and BF16, so the consumers see widen(K), widen(V).
        Each lane fences its generic-proxy stores to the async proxy (the WGMMA reads) before its FULL arrive."""
        raw_state = PipelineState.start(phase=0)
        ring_state = PipelineState.start(phase=1)
        for kv_step in cutlass.range(work.iterations, unroll=1):
            raw_slot = raw_state.idx + cutlass.Int32(side * self.RAW_STAGES)
            bars.mb_raw_full[raw_slot].wait(raw_state.phase)
            ring_empty[ring_state.idx].wait(ring_state.phase)
            dst = s_ring.shifted(ring_state.idx * self.qk_tile_elems)
            raw = sRaw.shifted(raw_slot * self.raw_slot_elems)
            if cutlass.const_expr(self.nvfp4_kv):
                self.widen_nvfp4_tile(raw, dst, work, side, (work.kv_right - 1 - kv_step) * self.KV_TILE)
            else:
                convert_fp8_smem_tile(raw, dst, 128, self.storage_dtype, chunks=self.CVT_CHUNKS, alu=self.storage_dtype == cutlass.BFloat16)
            if cutlass.const_expr(self.kv_scale_th and side == 0):
                self.stage_th_scales(work, ring_state.idx, (work.kv_right - 1 - kv_step) * self.KV_TILE)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            bars.mb_raw_empty[raw_slot].arrive()
            ring_full[ring_state.idx].arrive()
            raw_state = advance(raw_state, self.RAW_STAGES)
            ring_state = advance(ring_state, self.KV_STAGES)

    @cute.jit
    def widen_nvfp4_tile(self, raw, dst, work, side: cutlass.Constexpr[int], kv_seq_idx):
        """NVFP4 K/V, converter warp ``1 + side``: stage tile ``kv_seq_idx``'s block scales, then widen its packed codes
        from ``raw`` into ``dst``. Kept out of the walk's loop body: names bound in a staged loop become loop-carried."""
        # The previous tile's widening has read this warp's staged scales before any lane overwrites them.
        cute.arch.sync_warp()
        sf = work.side.smem.subview(cutlass.Int32(side * self.KV_TILE * self.sf_row))
        self.stage_block_scales(
            work.side.sf_v if cutlass.const_expr(side == 1) else work.side.sf_k,
            work.block_table_v if cutlass.const_expr(side == 1) else work.block_table,
            work.batch,
            work.kv_head,
            work.kv_first,
            work.kv_len,
            sf,
            side,
            kv_seq_idx,
        )
        cute.arch.sync_warp()
        convert_nvfp4_smem_tile(replace(dst, base=raw.base), dst, sf, self.sf_row, 128, self.storage_dtype, chunks=self.CVT_CHUNKS, via_f16=True)

    @cute.jit
    def stage_block_scales(self, scales, table, batch, kv_head, kv_first, kv_len, sf, side: cutlass.Constexpr[int], kv_seq_idx):
        """NVFP4 K/V, converter warp ``1 + side``: tile ``kv_seq_idx``'s E4M3 block scales into ``sf``, key-major,
        ``sf_row`` bytes per key (bytes past D are 0). Lane l takes keys l, l + 32, ... A key outside
        ``[kv_first, kv_len)`` gets zero scales, so its widened K / V are zeros whatever its codes and scale bytes.
        Swizzled V scales (the 4-token swizzle: logical (key, block) at page row ``(key // 4) * 4 + block // per``, byte
        ``(block % per) * 4 + key % 4``, ``per`` = D / 64) are read from there, so the staged rows are key-major either way."""
        swizzled = self.v_sf_swizzled and side == 1
        per = self.sf_cols[side] // 4
        lane = cute.arch.lane_idx()
        for kk in cutlass.range_constexpr(self.KV_TILE // cute.arch.WARP_SIZE):
            key = lane + cutlass.Int32(kk * cute.arch.WARP_SIZE)
            token = kv_seq_idx + key
            live = (token >= kv_first) & (token < kv_len)
            first, row = batch, token
            if cutlass.const_expr(self.page_size > 0):
                row = token % cutlass.Int32(self.page_size)
                first = cutlass.Int32(0)
                if live:
                    first = table[batch, token // self.page_size]
            for blk in cutlass.range_constexpr(self.sf_row):
                byte = cutlass.Uint8(0)
                if cutlass.const_expr(blk < self.sf_cols[side]):
                    if live:
                        if cutlass.const_expr(swizzled):
                            group = row - row % cutlass.Int32(4)
                            byte = cutlass.Uint8(
                                scales[first, group + cutlass.Int32(blk // per), kv_head, cutlass.Int32((blk % per) * 4) + row % cutlass.Int32(4)]
                            )
                        else:
                            byte = cutlass.Uint8(scales[first, row, kv_head, blk])
                sf.subview(key * cutlass.Int32(self.sf_row) + cutlass.Int32(blk)).store(byte)

    @cute.jit
    def stage_th_scales(self, work, slot, kv_seq_idx):
        """``kv_scale_th``, the K converter warp: tile ``kv_seq_idx``'s per-key K scales, then its V scales, into K ring
        slot ``slot``'s pair of ``KV_TILE``-float rows, before that slot's FULL arrive. Lane l takes keys l, l + 32, ...
        A key outside ``[kv_first, kv_len)`` gets 0 and is never read: the caller's spare rows may hold anything.
        Ragged K/V: each side's scale rows start at its port's token origin (the scales share K's / V's ragged offsets),
        and a row past the scale view's extent gets 0."""
        th = work.side
        lane = cute.arch.lane_idx()
        base = slot * cutlass.Int32(2 * self.KV_TILE)
        for kk in cutlass.range_constexpr(self.KV_TILE // cute.arch.WARP_SIZE):
            key = lane + cutlass.Int32(kk * cute.arch.WARP_SIZE)
            token = kv_seq_idx + key
            ks = cutlass.Float32(0.0)
            vs = cutlass.Float32(0.0)
            if (token >= work.kv_first) & (token < work.kv_len):
                if cutlass.const_expr(self.page_size > 0):
                    row = token % cutlass.Int32(self.page_size)
                    ks = th.sf_k[work.block_table[work.batch, token // self.page_size], row, work.kv_head]
                    vs = th.sf_v[work.block_table_v[work.batch, token // self.page_size], row, work.kv_head]
                elif cutlass.const_expr(self.thd_varlen):
                    row_k, row_v = work.th_k0 + token, work.th_v0 + token
                    if row_k < th.sf_k.shape[1]:
                        ks = th.sf_k[0, row_k, work.kv_head]
                    if row_v < th.sf_v.shape[1]:
                        vs = th.sf_v[0, row_v, work.kv_head]
                else:
                    ks = th.sf_k[work.batch, token, work.kv_head]
                    vs = th.sf_v[work.batch, token, work.kv_head]
            th.smem.subview(base + key).store(ks)
            th.smem.subview(base + cutlass.Int32(self.KV_TILE) + key).store(vs)

    @cute.jit
    def gather_kv_tiles(self, sK, sV, bars, work, k_pool, v_pool, ltid):
        """``page_gather``: gather thread ``ltid`` of the producer warpgroup fills K then V of each tile in the reverse walk,
        each after its slot's EMPTY wait; returns the ring state past the last tile."""
        bpe = self.storage_dtype.width // 8
        n_pages = (work.kv_len + cutlass.Int32(self.page_size - 1)) // cutlass.Int32(self.page_size)
        first = work.kv_first // cutlass.Int32(self.page_size)
        k_src = PagedSource(k_pool, work.block_table, n_pages, work.kv_head, self.page_size, self.d_qk, first)
        v_src = PagedSource(v_pool, work.block_table_v, n_pages, work.kv_head, self.page_size, self.d_v, first)
        k_ring = Ring(
            self.KV_STAGES, self.qk_tile_elems * bpe, self.KV_TILE, self.QK_TILE, bpe, sK.base.data_ptr().toint(), bars.mb_tma_k_full, bars.mb_tma_k_empty
        )
        v_ring = Ring(
            self.KV_STAGES, self.kv_tile_elems * bpe, self.KV_TILE, self.HEAD_TILE, bpe, sV.base.data_ptr().toint(), bars.mb_tma_v_full, bars.mb_tma_v_empty
        )
        key_stride = gather_key_stride(cute.arch.WARPS_PER_WARPGROUP, self.QK_TILE, bpe, self.KV_TILE)
        state = PipelineState.start(phase=1)
        for kv_step in cutlass.range(work.iterations, unroll=1):
            tile = work.kv_right - 1 - kv_step
            after = gather_tile(state, k_src, k_ring, work.batch, tile, ltid, key_stride)
            gather_tile(state, v_src, v_ring, work.batch, tile, ltid, key_stride)
            state = after
        return state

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
        """Update two rows and pack P for both PV consumers into consumed score slots.

        ``basic_params`` supplies the fixed work/lane references; ``softmax_params`` the
        mutable row state, this tile's alpha pair and the launch-uniform scales and
        guards. ``s_regs`` arrives with completed QK scores. ``compute_one_kv_tile``
        publishes the returned P words and alpha to WG2.

        Per row half r, ``anchor[r]`` is the exact sign-aware raw-score extremum, the
        sentinel while the row has no valid score, and ``partial_sum[r]`` this lane's
        FP32 share relative to ``exp(scale * anchor[r])``. After the first tile each
        step also yields ``alpha[r]``, which corrects both O halves.

        C slot 4*k_frag+2*row_half+{0,1} owns row 16*warp+lane//4+8*row_half and key
        kv_seq_idx+8*k_frag+2*(lane%4)+{0,1}. Four adjacent lanes share a row, so their
        anchors and alpha agree and their complementary sums merge only at finalization.
        ``MASK_NONE`` requires every score in the tile to be valid.

        With a bias, ``softmax_params.bias`` is the shared tile ``stage_bias_tile`` filled for
        this warp's rows; each score becomes the logit ``scale * score + bias`` first, and the
        anchor and exponents then use ``softmax_params.scale_log2 = log2(e)``.

        :return: ``s_regs``, with this tile's P packed into the consumed score slots.
        """
        work, local_tid = basic_params.work, basic_params.local_tid
        row_anchor, row_sum, alpha = softmax_params.anchor, softmax_params.partial_sum, softmax_params.alpha
        scale_log2, scale_log2_wide = softmax_params.scale_log2, softmax_params.scale_log2_wide
        extremum, quad_op = (cute.arch.fmax, "max") if cutlass.const_expr(self.softmax_mode >= SCALE_ZERO) else (cute.arch.fmin, "min")
        sentinel, zero = cutlass.Float32(self.anchor_sentinel), cutlass.Float32(0.0)
        if cutlass.const_expr(self.has_bias):
            # This lane's copies of the warp's bias rows have landed; the warp barrier makes
            # every lane's copies visible to the lanes that read them.
            prims.cp_async_wait_group(0)
            prims.bar_warp_sync(cute.arch.FULL_MASK)
        # A masked-out P stays a runtime value. On a dense unmasked graph the first
        # tile's padding mask folds, and a literal 0.0 would reach fp32_to_fp16's inline
        # PTX as an immediate, which ICEs libNVVM (pointwise.opaque_f32_zero).
        p_zero = opaque_f32_zero() if cutlass.const_expr(active_masks != MASK_NONE) else zero

        for row_half in cutlass.range_constexpr(2):
            s_reg_idx_lo = row_half * 2
            s_reg_idx_hi = row_half * 2 + 1

            # Resolve this row's validity once; each bit names one explicit score slot.
            row_live = cutlass.Boolean(True)
            column_mask = cutlass.Uint32(0xFFFF)
            if cutlass.const_expr(active_masks != MASK_NONE):
                q_token = work.q_base + owned_row(local_tid, row_half) // self.heads_per_tile
                if cutlass.const_expr(not self.q_rows_full):
                    row_live = q_token < work.q_len
                diagonal = q_token + work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else q_token
                column_base = kv_seq_idx + 2 * (local_tid % 4)
                if cutlass.const_expr(active_masks & MASK_PADDED):
                    column_mask = score_prefix_mask(work.kv_len, column_base)
                if cutlass.const_expr(active_masks & MASK_CAUSAL):
                    column_mask = column_mask & score_prefix_mask(diagonal + cutlass.Int32(self.window_right), column_base, inclusive=True)
                if cutlass.const_expr(active_masks & MASK_SWA):
                    column_mask = column_mask & ~score_prefix_mask(diagonal - cutlass.Int32(self.window_left), column_base)

            # Fold query validity into the lane's bitmap once for all score/P uses.
            column_mask = column_mask if row_live else cutlass.Uint32(0)

            # Gather masked pairs in column order, keeping each pair's validity for the
            # sum pass. Column c = 2*k_frag + j extends extremum chain c % 4; the four
            # chains are independent.
            score_pairs, validity, chains = [], [], []
            local_abs = cutlass.Float32(0.0)
            for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                s_off = k_frag * 4
                # A zero scale scores every valid key 0, so a live row's anchor is 0 and
                # alpha and P are exp2(+-0) = 1 from runtime EX2s. P must stay a runtime
                # value: a constant would reach fp32_to_fp16's inline PTX as an
                # immediate, which ICEs libNVVM (pointwise.opaque_f32_zero).
                s0 = zero if cutlass.const_expr(self.softmax_mode == SCALE_ZERO) else s_regs[s_off + s_reg_idx_lo]
                s1 = zero if cutlass.const_expr(self.softmax_mode == SCALE_ZERO) else s_regs[s_off + s_reg_idx_hi]
                if cutlass.const_expr(softmax_params.score_sign is not None):
                    # A device scale's sign, exact on finite scores; before the mask, so masked keys keep the sentinel.
                    s0, s1 = s0 * softmax_params.score_sign, s1 * softmax_params.score_sign
                if cutlass.const_expr(self.has_bias):
                    # The natural-unit logit (SDPA Rule S17): the bias joins the scaled score
                    # before masking and the extremum. A zero scale keeps the bias alone, so a
                    # nonfinite raw score cannot reach the row.
                    b0, b1 = self.read_bias_pair(softmax_params.bias, owned_row(local_tid, row_half), k_frag, local_tid % 4)
                    if cutlass.const_expr(self.scale_mode == SCALE_ZERO):
                        s0, s1 = b0, b1
                    else:
                        s0 = s0 * softmax_params.qk_scale + b0
                        s1 = s1 * softmax_params.qk_scale + b1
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
                if cutlass.const_expr(self.softmax_mode == SCALE_POSITIVE and not self.has_bias):
                    # A magnitude guard, not a finiteness proof: fmax quiets NaNs.
                    if valid0:
                        local_abs = cute.arch.fmax(local_abs, cute.math.abs(s0))
                    if valid1:
                        local_abs = cute.arch.fmax(local_abs, cute.math.abs(s1))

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
            # A positive scale takes them when the launch-uniform term is set, or when a
            # valid score, either anchor or their distance could overflow the FP32
            # products.
            wide = cutlass.Boolean(self.softmax_mode < SCALE_ZERO)
            if cutlass.const_expr(self.softmax_mode == SCALE_POSITIVE and not self.has_bias):
                bound = cute.arch.fmax(cute.arch.fmax(quad_reduce(local_abs, "max"), cute.math.abs(safe_current)), cute.math.abs(safe_old))
                wide = softmax_params.wide_uniform
                if bound > softmax_params.wide_floor:
                    wide = (
                        wide
                        | (bound > softmax_params.wide_limit)
                        | (cute.math.abs(cutlass.Float64(safe_old) - cutlass.Float64(safe_current)) > cutlass.Float64(FLT_MAX_F64))
                    )
            # Resolve the row's numerical path once, for its scores and the old anchor.
            # Keeping the branch outside the pairs avoids reconvergence around each
            # exp2, and computing the old anchor's exponent inside it keeps its FP64
            # difference off the narrow path.
            if cutlass.const_expr(self.has_bias):
                # SDPA Rule S17: subtract the anchor in natural units, then convert to base 2. The
                # anchor's own exponent is then exactly 0 and every other one <= 0 at any logit
                # magnitude; two rounded products would differ at the anchor by their rounding
                # error, which past ~1e10 exceeds EX2's range.
                old_exponent = (old - safe_current) * scale_log2
                exponents = ((scores - safe_current) * scale_log2).vec
            else:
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
                # One packed word serves both RS and SS PV, in the consumed score slot
                # of p0.
                p_pack = fp32_to_fp16(p0, p1, dtype=self.storage_dtype).bitcast(cutlass.Float32)
                p_pack_off = k_frag * 4 + row_half * 2
                s_regs[p_pack_off] = p_pack
            row_sum[row_half] = total

        return s_regs

    @cute.jit
    def online_softmax_bi(
        self,
        basic_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        kv_seq_idx: cutlass.Int32,
        active_masks: cutlass.Constexpr,
        is_first_kv_tile: cutlass.Constexpr,
        th_slot=None,
    ):
        """The batch-invariant tile step: ``online_softmax``'s contract, on one fixed per-row term.

        ``anchor`` and ``partial_sum`` hold the chunk state ``(m, l)``; ``l`` is quad-uniform. With
        ``c = scale * log2(e)``, every operation explicitly rounded:

        - ``m' = max(m, max of the tile's valid scores)``, exact;
        - ``alpha = ex2(m*c - m'*c)`` as two products and an add; 0 when the chunk had no valid score, 1 when the row
          still has none;
        - ``p = ex2(fma(s, c, -m'*c))``, +0 for an invalid score;
        - ``r`` = the adjacent-pairs tree over the lane's keys in slot order (pair, then fragment), then the quad
          butterfly at offsets 1 and 2;
        - ``l = fma(l, alpha, r)``.

        Masked and interior instantiations, and every load path, therefore compute the same valid entries.

        ``kv_scale_th``: key k's score enters as ``mul(s_k, ks_k)`` and its PV operand is ``mul(p_k, vs_k)`` (+0 for an
        invalid score) before the conversion; ``r`` still sums the unscaled ``p``. The scales are K ring slot ``th_slot``'s.
        """
        work, local_tid = basic_params.work, basic_params.local_tid
        row_anchor, row_sum, alpha = softmax_params.anchor, softmax_params.partial_sum, softmax_params.alpha
        c, neg_c = softmax_params.scale_log2, softmax_params.neg_scale_log2
        sentinel, zero = cutlass.Float32(self.anchor_sentinel), cutlass.Float32(0.0)
        p_zero = opaque_f32_zero() if cutlass.const_expr(active_masks != MASK_NONE) else zero
        th_k, th_v = [], []
        if cutlass.const_expr(self.kv_scale_th):
            # Both row halves share the lane's columns 8 * k_frag + 2 * (lane % 4) + {0, 1}.
            th_base = th_slot * cutlass.Int32(2 * self.KV_TILE) + 2 * (local_tid % 4)
            for col in cutlass.range_constexpr(self.qk_row_slots):
                at = th_base + cutlass.Int32(8 * (col // 2) + col % 2)
                th_k.append(work.side.smem.subview(at).load())
                th_v.append(work.side.smem.subview(at + cutlass.Int32(self.KV_TILE)).load())

        for row_half in cutlass.range_constexpr(2):
            s_reg_idx_lo = row_half * 2
            s_reg_idx_hi = row_half * 2 + 1
            row_live = cutlass.Boolean(True)
            column_mask = cutlass.Uint32(0xFFFF)
            if cutlass.const_expr(active_masks != MASK_NONE):
                q_token = work.q_base + owned_row(local_tid, row_half) // self.heads_per_tile
                if cutlass.const_expr(not self.q_rows_full):
                    row_live = q_token < work.q_len
                diagonal = q_token + work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else q_token
                column_base = kv_seq_idx + 2 * (local_tid % 4)
                if cutlass.const_expr(active_masks & MASK_PADDED):
                    column_mask = score_prefix_mask(work.kv_len, column_base)
                if cutlass.const_expr(active_masks & MASK_CAUSAL):
                    column_mask = column_mask & score_prefix_mask(diagonal + cutlass.Int32(self.window_right), column_base, inclusive=True)
                if cutlass.const_expr(active_masks & MASK_SWA):
                    column_mask = column_mask & ~score_prefix_mask(diagonal - cutlass.Int32(self.window_left), column_base)
            column_mask = column_mask if row_live else cutlass.Uint32(0)

            scores, validity = [], []
            for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                s_off = k_frag * 4
                s0, s1 = s_regs[s_off + s_reg_idx_lo], s_regs[s_off + s_reg_idx_hi]
                if cutlass.const_expr(self.kv_scale_th):
                    s0 = fp_rn.mul(s0, th_k[2 * k_frag])
                    s1 = fp_rn.mul(s1, th_k[2 * k_frag + 1])
                valid0 = cutlass.Boolean(column_mask & cutlass.Uint32(1 << (2 * k_frag)))
                valid1 = cutlass.Boolean(column_mask & cutlass.Uint32(1 << (2 * k_frag + 1)))
                validity.append((valid0, valid1))
                if not valid0:
                    s0 = sentinel
                if not valid1:
                    s1 = sentinel
                scores += [s0, s1]
            current, factor, new_l, probabilities = bi_class.tile_step(
                scores, validity, row_anchor[row_half], row_sum[row_half], c, neg_c, p_zero, is_first=is_first_kv_tile
            )
            row_anchor[row_half] = current
            alpha[row_half] = factor
            row_sum[row_half] = new_l
            if cutlass.const_expr(self.kv_scale_th):
                for col in cutlass.range_constexpr(self.qk_row_slots):
                    scaled = fp_rn.mul(probabilities[col], th_v[col])
                    if not validity[col // 2][col % 2]:
                        scaled = zero
                    probabilities[col] = scaled
            for k_frag in cutlass.range_constexpr(self.qk_row_slots // 2):
                p_pack = fp32_to_fp16(probabilities[2 * k_frag], probabilities[2 * k_frag + 1], dtype=self.storage_dtype).bitcast(cutlass.Float32)
                s_regs[k_frag * 4 + row_half * 2] = p_pack

        return s_regs

    @cute.jit
    def bi_merge_state(self, softmax_params, merged, factors):
        """Fold the chunk state into the merged one: the class's ``merge``, then restart the chunk at ``(-inf, 0)``.

        Per row, ``m = max(M, m_c)``, ``a1 = ex2(M*c - m*c)`` (0 while M is empty), ``a2 = ex2(m_c*c - m*c)`` (0 for an
        empty chunk) and ``L = fma(l_c, a2, L*a1)``. ``factors`` receives ``[a1 row0, a1 row1, a2 row0, a2 row1]`` for
        both O halves (``bi_merge_output``).
        """
        c, neg_c = softmax_params.scale_log2, softmax_params.neg_scale_log2
        sentinel, zero = cutlass.Float32(self.anchor_sentinel), cutlass.Float32(0.0)
        for row_half in cutlass.range_constexpr(2):
            top, new_l, a1, a2 = bi_class.merge(
                merged.m[row_half], merged.l[row_half], softmax_params.anchor[row_half], softmax_params.partial_sum[row_half], c, neg_c
            )
            merged.l[row_half] = new_l
            merged.m[row_half] = top
            factors[row_half] = a1
            factors[2 + row_half] = a2
            softmax_params.anchor[row_half] = sentinel
            softmax_params.partial_sum[row_half] = zero

    @cute.jit
    def bi_merge_output(self, output, merged_o, factors):
        """``O_m = fma(O_c, a2, O_m * a1)`` per element, then restart ``O_c`` at +0. C slots repeat [row0, row0, row1, row1]."""
        for i in cutlass.range_constexpr(self.o_fragment_slots):
            row_half = (i // 2) % 2
            merged_o[i] = fp_rn.fma(output[i], factors[2 + row_half], fp_rn.mul(merged_o[i], factors[row_half]))
            output[i] = cutlass.Float32(0.0)

    @cute.jit
    def bi_publish_factors(self, sMerge_xfer_raw, factors, local_tid):
        """Write this quad's row factors ``(a1, a2)`` at slots ``2*row`` and ``2*row + 1``; the caller's barrier publishes them."""
        if local_tid % 4 == 0:
            for row_half in cutlass.range_constexpr(2):
                row = owned_row(local_tid, row_half)
                sMerge_xfer_raw.subview(2 * row).store(factors[row_half])
                sMerge_xfer_raw.subview(2 * row + 1).store(factors[2 + row_half])

    @cute.jit
    def bi_read_factors(self, sMerge_xfer_raw, local_tid):
        """Read the row factors ``bi_publish_factors`` wrote, in ``bi_merge_state``'s order."""
        a1 = [sMerge_xfer_raw.subview(2 * owned_row(local_tid, row_half)).load() for row_half in range(2)]
        a2 = [sMerge_xfer_raw.subview(2 * owned_row(local_tid, row_half) + 1).load() for row_half in range(2)]
        return cutlass.Vector.from_elements((a1[0], a1[1], a2[0], a2[1]), cutlass.Float32)

    @cute.jit
    def bi_normalize(self, softmax_params, big_m, big_l, sink_logit):
        """The class's finalization: inverse mass and Stats in the plan's base (``stats_log2`` or natural).

        Without a sink, ``inv = rcp(L)`` and ``lse2 = M*c + lg2(L)``. A sink is one more merge with a virtual key of logit
        ``sink`` (natural units) and no value: with ``ms = M*c``, ``s2 = sink*log2(e)`` and ``t = max(ms, s2)``,
        ``a = ex2(ms - t)``, ``l' = fma(L, a, ex2(s2 - t))``, ``inv = a * rcp(l')`` and ``lse2 = t + lg2(l')``. A row with
        no real key (``L = 0``) keeps ``inv = 0`` and stores ``-inf``, or the sink logit itself in the plan's base (``sink`` or
        ``s2``), as the non-invariant normalizer does: the merge would form ``s2 - t = -inf - -inf`` for a disabled sink.
        """
        inv, lse = bi_class.normalize(big_m, big_l, softmax_params.scale_log2, sink_logit, stats_log2=self.stats_log2)
        return inv, lse

    @cute.jit
    def sanitize_v_tail(self, sV_raw, work, local_tid, half: cutlass.Constexpr):
        """Zero this warpgroup's V-half rows past the batch's runtime KV length.

        A dense graph's pad rows lie inside the declared S_kv, and a paged THD sequence's
        last live page holds stale pool rows past its length, so TMA loads them as they
        are: the score mask zeroes P there, but ``0 * NaN = NaN`` would still reach O.
        Only the first visited tile can hold such rows, because the reverse walk starts at
        the tile that holds ``kv_len - 1``. Runtime padding is unread data, as in the
        SM80 (#2135) and SM120 bodies.
        """
        row_lo = work.kv_len - (work.kv_right - 1) * self.KV_TILE
        zero_v_tail_rows(sV_raw.subview(half * self.vo_half_elements), row_lo, local_tid, self.storage_dtype, self.PV_HALF)
        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        prims.barrier_cta_sync(self.bar_v_tail_base + half, thread_count=cute.arch.THREADS_PER_WARPGROUP)

    def bias_offset(self, row, chunk):
        """Element offset of 16-byte chunk ``chunk`` of tile row ``row`` in the staged bias tile."""
        chunk_elems = 16 // self.bias_elem_bytes
        slab, within = chunk // 8, chunk % 8
        return slab * (self.Q_TILE * 128 // self.bias_elem_bytes) + row * (128 // self.bias_elem_bytes) + (within ^ (row % 8)) * chunk_elems

    @cute.jit
    def stage_bias_tile(self, work, local_tid, bias, sBias, kv_seq_idx):
        """Start this warp's ``cp.async`` copies of its 16 bias rows for the tile at ``kv_seq_idx``.

        Warp w owns tile rows 16w..16w+15, the rows its score fragment covers, so the copy
        and the reads stay within one warp. Lanes copy 16-byte chunks in row order (four
        rows of one 16-bit tile per warp-wide copy). A row past S_q is zero-filled, and the
        chunk holding key S_kv-1 reads only the bytes up to it: masked slots, never read as
        logits. A broadcast batch or head axis reads index 0. The copies join one committed
        group, which ``online_softmax`` waits for.
        """
        lane, warp = local_tid % cute.arch.WARP_SIZE, local_tid // cute.arch.WARP_SIZE
        elem = self.bias_elem_bytes
        chunks_per_row = self.KV_TILE * elem // 16
        bb = cutlass.Int64(cute.math.min(work.batch, cutlass.Int32(bias.shape[0]) - cutlass.Int32(1)))
        bh = cutlass.Int64(cute.math.min(work.head, cutlass.Int32(bias.shape[1]) - cutlass.Int32(1)))
        base = bb * cutlass.Int64(bias.stride[0]) + bh * cutlass.Int64(bias.stride[1])
        for i in cutlass.range_constexpr(16 * chunks_per_row // cute.arch.WARP_SIZE):
            index = i * cute.arch.WARP_SIZE + lane
            row = 16 * warp + index // chunks_per_row
            chunk = index % chunks_per_row
            q_row = work.q_base + row
            column = kv_seq_idx + chunk * (16 // elem)
            live = cute.math.min(cute.math.max((work.kv_extent - column) * elem, cutlass.Int32(0)), cutlass.Int32(16))
            if q_row >= work.q_extent:
                live = cutlass.Int32(0)
            # A copy that reads nothing still needs a valid source: the bias base.
            offset = cutlass.Int64(0)
            if live > 0:
                offset = base + cutlass.Int64(q_row) * cutlass.Int64(bias.stride[2]) + cutlass.Int64(column)
            prims.cp_async_shared_global(sBias.data_ptr() + self.bias_offset(row, chunk), bias.iterator + offset, 16, prims.LoadCacheModifier.CG, cp_size=live)
        prims.cp_async_commit_group()

    @cute.jit
    def read_bias_pair(self, sBias, row, k_frag: cutlass.Constexpr, quad):
        """Read the staged bias of keys 8*k_frag+2*quad+{0,1} in tile row ``row`` as two FP32 values."""
        elem = self.bias_elem_bytes
        pair = 8 * k_frag + 2 * quad
        chunk = pair * elem // 16
        within = pair % (16 // elem)
        start = sBias.data_ptr() + self.bias_offset(row, chunk) + within
        return cutlass.Float32(start.load()), cutlass.Float32((start + 1).load())

    @cute.jit
    def compute_one_kv_tile(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        s_regs: cutlass.Array,
        kv_step: cutlass.Int32,
        pipelines,
        active_masks: cutlass.Constexpr,
        is_first_kv_tile: cutlass.Constexpr,
        bi_state=None,
    ):
        """Run WG1's KV step: QK, online softmax, the P/alpha handoff, RS PV on half 0.

        ``basic_params`` binds work/lane, barriers and the shared transfer storage;
        ``mma_params`` the operand descriptors (16-byte units) and WG1's O half;
        ``softmax_params`` the row state and scale guards. The step writes ``s_regs``
        (scores, then P), O registers and row state, and publishes P and alpha. All
        fields stay bound; this role's three pipeline states enter and leave explicitly.

        A batch-invariant plan with merged chunks passes ``bi_state`` (the merged row state, its O half, the last merge's
        factors and their transfer array): the alpha message after a chunk end also carries that merge's factors, and
        the step folds its chunk into the merged state when its tile ends one.

        :return: This role's advanced K/V FULL, P-ring and alpha states, as one
            ``RolePipelineStates``.
        """
        kv_full_state, p_state, alpha_state = pipelines
        output = mma_params.o_regs
        bars, work, local_tid = basic_params.bars, basic_params.work, basic_params.local_tid
        sP_xfer_raw, sAlpha_xfer_raw = basic_params.sP_xfer_raw, basic_params.sAlpha_xfer_raw
        kv_seq_idx = (work.kv_right - 1 - kv_step) * self.KV_TILE
        if cutlass.const_expr(self.has_bias):
            # Issued ahead of the K wait and QK, so the copies overlap both. The refill follows
            # this warp's reads of the previous tile, which its P store already depends on
            # (SDPA Rule S15's stored-result order); the barrier joins the warp's lanes.
            prims.bar_warp_sync(cute.arch.FULL_MASK)
            self.stage_bias_tile(work, local_tid, softmax_params.bias_tensor, softmax_params.bias, kv_seq_idx)
        slot = kv_full_state.idx
        bars.mb_tma_k_full[slot].wait(kv_full_state.phase)
        if cutlass.const_expr(self.page_gather):
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        mma_qk(
            SimpleNamespace(q_desc=mma_params.q_desc, k_desc=mma_params.k_desc + slot * self.k_slot_units),
            s_regs,
            ab_dtype=self.storage_dtype,
            head_tile=self.QK_TILE,
            k_steps=self.qk_steps,
        )
        if cutlass.const_expr(not self.kv_scale_th and not self.shared_kv):
            prims.bar_warp_sync(cute.arch.FULL_MASK)
            if prims.elect_sync():
                bars.mb_tma_k_empty[slot].arrive()
        if cutlass.const_expr(self.bi):
            self.online_softmax_bi(basic_params, softmax_params, s_regs, kv_seq_idx, active_masks=active_masks, is_first_kv_tile=is_first_kv_tile, th_slot=slot)
            if cutlass.const_expr(self.kv_scale_th):
                # The softmax has read the slot's per-key scales: release K only now.
                prims.bar_warp_sync(cute.arch.FULL_MASK)
                if prims.elect_sync():
                    bars.mb_tma_k_empty[slot].arrive()
        else:
            self.online_softmax(basic_params, softmax_params, s_regs, kv_seq_idx, active_masks=active_masks, is_first_kv_tile=is_first_kv_tile)
        # The walk's absolute tile index: a batch-invariant chunk ends at a multiple of bi_chunk_tiles.
        tile_index = work.kv_right - 1 - kv_step if cutlass.const_expr(self.bi_merge) else None
        # WG2 needs the same two factors and the same packed probabilities.
        if cutlass.const_expr(not is_first_kv_tile and not self.wg2_idle):
            bars.mb_alpha_xfer_empty.wait(alpha_state.phase)
            if cutlass.const_expr(self.bi_merge):
                # The previous tile ended a chunk: its merge factors ride this message.
                if (tile_index + 1) % self.bi_chunk_tiles == 0:
                    self.bi_publish_factors(bi_state.sMerge_xfer_raw, bi_state.factors, local_tid)
            if local_tid % 4 == 0:
                for row_half in cutlass.range_constexpr(2):
                    sAlpha_xfer_raw.subview(2 * owned_row(local_tid, row_half)).store(softmax_params.alpha[row_half])
            # Every participating lane arrives directly: the release/acquire
            # edge includes every factor writer, without elected-lane relay.
            bars.mb_alpha_xfer_full.arrive()
            alpha_state = advance(alpha_state, 1)
        # Both consumers read P in RS operand order: word 2*k_frag+row_half is score
        # slot 4*k_frag+2*row_half.
        probability_words = cutlass.Vector.from_elements([s_regs[2 * word] for word in range(self.qk_row_slots)], cutlass.Float32).bitcast(cutlass.Uint32)
        if cutlass.const_expr(not self.wg2_idle):
            bars.mb_p_xfer_empty[p_state.idx].wait(p_state.phase)
            store_fragment(probability_words, sP_xfer_raw.subview(p_state.idx * self.p_slot_elems), local_tid)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            prims.bar_warp_sync(cute.arch.FULL_MASK)
            if prims.elect_sync():
                bars.mb_p_xfer_full[p_state.idx].arrive()
            p_state = advance(p_state, self.P_STAGES)
        # Loaded here, not inside the correction branch below: sinking it past
        # mbarrier_try_wait_parity would move the load.
        alpha = softmax_params.alpha.load(0, 2)
        # As in WG2's step: probe this V generation once, correct the completed O half
        # while V may still land, and wait only on a miss.
        v_full = bars.mb_tma_k_full if cutlass.const_expr(self.shared_kv) else bars.mb_tma_v_full
        v_ready = prims.mbarrier_try_wait_parity(v_full[slot].smem_ptr, kv_full_state.phase, time_limit=1)
        if cutlass.const_expr(not is_first_kv_tile):
            rescale_output(output, alpha)
        if not v_ready:
            v_full[slot].wait(kv_full_state.phase)
        if cutlass.const_expr(self.page_gather):
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        if cutlass.const_expr(self.sanitize_kv_tail and is_first_kv_tile):
            # The first visited tile always fills slot 0.
            self.sanitize_v_tail(basic_params.sV_raw, work, local_tid, half=0)
        mma_pv(
            SimpleNamespace(o_regs=output, v_desc=mma_params.v_desc + slot * self.v_slot_units),
            probability_words,
            is_first_kv_tile,
            ab_dtype=self.storage_dtype,
        )
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            (bars.mb_tma_k_empty if cutlass.const_expr(self.shared_kv) else bars.mb_tma_v_empty)[slot].arrive()
        kv_full_state = advance(kv_full_state, self.KV_STAGES)
        if cutlass.const_expr(self.bi_merge):
            # The walk's last tile always ends a chunk, so the merged state is complete at finalization.
            if (tile_index % self.bi_chunk_tiles == 0) | (kv_step == work.iterations - 1):
                self.bi_merge_state(softmax_params, bi_state, bi_state.factors)
                self.bi_merge_output(output, bi_state.o, bi_state.factors)
        return RolePipelineStates(kv_full_state, p_state, alpha_state)

    @cute.jit
    def compute_one_pv_tile(
        self,
        basic_params: SimpleNamespace,
        mma_params: SimpleNamespace,
        pipelines,
        is_first_kv_tile: cutlass.Constexpr,
        kv_step=None,
        bi_state=None,
    ):
        """Run WG2's KV step: the alpha handoff and correction, then SS PV on O half 1.

        ``basic_params`` binds the lane, barriers and the alpha SMEM; ``mma_params`` the
        16-byte-unit P and V descriptors and WG2's O-half Array, the only mutable state.
        Alpha is released after its register loads, P and V after WGMMA completion. This
        role's three pipeline states enter and leave explicitly.

        A batch-invariant plan with merged chunks passes ``kv_step`` and ``bi_state``: after a chunk end, the alpha
        message carries that merge's factors, which fold this half into its merged O before the correction.

        :return: This role's advanced V FULL, P-ring and alpha states, as one
            ``RolePipelineStates``.
        """
        v_full_state, p_state, alpha_state = pipelines
        p_desc, output = mma_params.p_desc, mma_params.o_regs
        bars, local_tid = basic_params.bars, basic_params.local_tid
        sAlpha_xfer_raw = basic_params.sAlpha_xfer_raw
        if cutlass.const_expr(not is_first_kv_tile):
            bars.mb_alpha_xfer_full.wait(alpha_state.phase)
            # All four lanes consume the same pair, at the existing alpha handoff.
            row0_slot, row1_slot = (sAlpha_xfer_raw.subview(2 * owned_row(local_tid, row_half)) for row_half in range(2))
            alpha = cutlass.Vector.from_elements((row0_slot.load(), row1_slot.load()), cutlass.Float32)
            if cutlass.const_expr(self.bi_merge):
                tile_index = basic_params.work.kv_right - 1 - kv_step
                if (tile_index + 1) % self.bi_chunk_tiles == 0:
                    factors = self.bi_read_factors(bi_state.sMerge_xfer_raw, local_tid)
                    self.bi_merge_output(output, bi_state.o, factors)
            # Release only after every lane has completed both factor reads.
            bars.mb_alpha_xfer_empty.arrive()
            alpha_state = advance(alpha_state, 1)
        # A single-shot probe of this V generation, not a wait loop: a miss falls back
        # to the blocking wait below. The result cannot outlive the generation, because
        # this role has not released it and v_full_state advances only after the
        # fallback.
        slot = v_full_state.idx
        # Shared K/V: V is the K slot WG1 has already waited on; it stays full until both halves release it.
        v_full = bars.mb_tma_k_full if cutlass.const_expr(self.shared_kv) else bars.mb_tma_v_full
        v_ready = prims.mbarrier_try_wait_parity(v_full[slot].smem_ptr, v_full_state.phase, time_limit=1)
        if cutlass.const_expr(not is_first_kv_tile):
            rescale_output(output, alpha)
        bars.mb_p_xfer_full[p_state.idx].wait(p_state.phase)
        if not v_ready:
            v_full[slot].wait(v_full_state.phase)
        if cutlass.const_expr(self.page_gather):
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        if cutlass.const_expr(self.sanitize_kv_tail and is_first_kv_tile):
            self.sanitize_v_tail(basic_params.sV_raw, basic_params.work, local_tid, half=1)
        mma_pv(
            SimpleNamespace(o_regs=output, v_desc=mma_params.v_desc + slot * self.v_slot_units),
            p_desc + p_state.idx * (self.p_slot_elems * self.storage_dtype.bytes // 16),
            is_first_kv_tile,
            ab_dtype=self.storage_dtype,
        )
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            (bars.mb_tma_k_empty if cutlass.const_expr(self.shared_kv) else bars.mb_tma_v_empty)[slot].arrive()
        prims.bar_warp_sync(cute.arch.FULL_MASK)
        if prims.elect_sync():
            bars.mb_p_xfer_empty[p_state.idx].arrive()
        v_full_state = advance(v_full_state, self.KV_STAGES)
        p_state = advance(p_state, self.P_STAGES)
        return RolePipelineStates(v_full_state, p_state, alpha_state)

    @cute.jit
    def epilogue(self, bars, work, tma_o_desc, sO, output, row_sum_inv, tid, half: cutlass.Constexpr):
        """Normalize, stage and store this warpgroup's O half.

        WG1 owns half 0 and WG2 half 1. All 128 threads of one compute warpgroup call
        this after its last PV, if any, has completed; WG1 first releases Q EMPTY. The
        first ``bar_vo`` rendezvous proves both halves finished their V reads before O
        overwrites the V/O alias. ``stmatrix`` stages the half, and
        ``bar_o_half_base + half`` orders that staging before warp 0's elected lane
        issues the TMA store. A batch-invariant plan normalizes as ``O * inv + 0`` with both operations rounded,
        which also clears the sign of an exact zero.
        """
        if cutlass.const_expr(self.bi_split):
            # The split placement stores this half's raw FP32 merged O straight to its chunk's slab; no O staging.
            if cutlass.const_expr(half == 0):
                if work.iterations > 0:
                    prims.bar_warp_sync(cute.arch.FULL_MASK)
                    if prims.elect_sync():
                        bars.mb_tma_q_empty.arrive()
            o_partial = work.o_partial
            plane = cutlass.Int64(work.output_batch) * cutlass.Int64(o_partial.stride[0])
            # THD: the split's compact [token, head, D] rows, from the sequence's packed prefix, up to its length.
            row_base = work.lse_offset if cutlass.const_expr(self.thd_varlen) else cutlass.Int32(0)
            row_limit = work.q_output_limit if cutlass.const_expr(self.thd_varlen) else work.q_extent
            for i in cutlass.range_constexpr(self.o_fragment_slots):
                row = owned_row(tid, (i // 2) % 2)
                token = work.q_base + row // self.heads_per_tile
                column = half * self.PV_HALF + 8 * (i // 4) + 2 * (tid % 4) + i % 2
                if (token < row_limit) & (column < cutlass.Int32(self.d_v)) & (row < cutlass.Int32(self.live_q_rows)):
                    q_head = work.head * self.heads_per_tile + row % self.heads_per_tile
                    offset = (
                        plane
                        + cutlass.Int64(q_head) * cutlass.Int64(o_partial.stride[1])
                        + cutlass.Int64(row_base + token) * cutlass.Int64(o_partial.stride[2])
                        + cutlass.Int64(column)
                    )
                    o_partial.iterator[offset] = output[i]
        else:
            self.epilogue_store(bars, work, tma_o_desc, sO, output, row_sum_inv, tid, half)

    @cute.jit
    def epilogue_store(self, bars, work, tma_o_desc, sO, output, row_sum_inv, tid, half: cutlass.Constexpr):
        """Normalize, stage and TMA-store this warpgroup's O half (``epilogue``)."""
        if cutlass.const_expr(self.bi):
            for i in cutlass.range_constexpr(self.o_fragment_slots):
                o_val = fp_rn.mul(output[i], row_sum_inv[(i // 2) % 2])
                if cutlass.const_expr(self.o_scale):
                    # The V descale, before the one rounding, in bi_fixup's order.
                    o_val = fp_rn.mul(o_val, work.o_scale)
                output[i] = fp_rn.add(o_val, cutlass.Float32(0.0))
        elif cutlass.const_expr(self.o_scale):
            # Split partials carry the V descale too: the combine is linear in O and applies none.
            rescale_output(output, cutlass.Vector.from_elements((row_sum_inv[0] * work.o_scale, row_sum_inv[1] * work.o_scale), cutlass.Float32))
        else:
            rescale_output(output, row_sum_inv)
        # The O store stays on the compute warpgroups: WG0 runs at REG_BUDGETS[0]
        # registers, and there is no fourth warpgroup.
        if cutlass.const_expr(half == 0):
            if work.iterations > 0:
                prims.bar_warp_sync(cute.arch.FULL_MASK)
                if prims.elect_sync():
                    bars.mb_tma_q_empty.arrive()
        # Both PV groups have completed their final V reads. WG0 owns no next tile.
        prims.barrier_cta_sync(self.bar_vo, thread_count=2 * cute.arch.THREADS_PER_WARPGROUP)
        # The O box lands rows in the Q box's order, so each fragment row is its O row.
        words = output.load(0, self.o_fragment_slots).to(self.out_dtype).bitcast(cutlass.Uint32)
        region = sO.base.subview(half * self.vo_half_elements)
        store_fragment(words, region, tid)
        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        # All four staging warps must finish before warp 0 issues the TMA store.
        prims.barrier_cta_sync(self.bar_o_half_base + half, thread_count=cute.arch.THREADS_PER_WARPGROUP)
        if tid < cute.arch.WARP_SIZE:
            if prims.elect_sync():
                tma_store_tile(
                    sO.shifted(half * self.vo_half_elements),
                    self.tma_slice(
                        tma_o_desc,
                        work.o_desc_ptr,
                        work.head * self.heads_per_tile,
                        work.q_base,
                        work.output_batch,
                        self.tma_orders[3],
                        d_coord=cutlass.Int32(half * self.PV_HALF),
                        batched=self.thd_split,
                    ),
                )
                tma_store_commit()
                tma_store_wait(0)
        # Both halves' source reads finish before V/O alias reuse or CTA teardown.
        prims.barrier_cta_sync(self.bar_vo, thread_count=2 * cute.arch.THREADS_PER_WARPGROUP)

    @cute.jit
    def _run_unit(
        self,
        tma_q_desc,
        tma_k_desc,
        tma_v_desc,
        tma_o_desc,
        lse,
        sinks,
        seq_q_lens,
        seq_kv_lens,
        scale,
        sP_xfer_raw,
        sAlpha_xfer_raw,
        sInvSum_xfer_raw,
        sQ,
        sK,
        sV,
        sO,
        bars,
        wg,
        tile,
        head,
        batch,
        block_table=None,
        block_table_v=None,
        bias=None,
        sBias_raw=None,
        sMerge_xfer_raw=None,
        o_partial=None,
        score_max=None,
        score_sum_exp=None,
        k_pool=None,
        v_pool=None,
        sRaw=None,
        o_scale=None,
        side=None,
        q_extent=None,
        kv_extent=None,
        score_sign=None,
    ):
        """Resolve one (Q tile, head, batch) work tile and run this thread's role on it.

        ``wg`` selects the role -- WG0 load, WG1 QK/PV, WG2 PV -- and each role sets its
        own register budget first. ``head`` is the query head, or the packed subgroup
        under PackGQA. Every role reads one ``work``: ``q_len`` limits input and score
        validity and ``q_output_limit`` output ownership, so absent THD tiles write
        nothing while trimmed dense tiles still write O = 0 and Stats = -inf. Both
        compute warpgroups test ``work.q_base < work.q_output_limit`` and meet at the
        epilogue's 256-thread barrier. Nothing persists across units: every pipeline
        state starts from its own phase.
        """
        q_base = tile * self.tokens_per_tile
        # The dense S_q and S_kv: the launch's view extents, or the declared envelope.
        q_extent, kv_extent = cutlass.Int32(q_extent), cutlass.Int32(kv_extent)
        q_len, kv_len = q_extent, kv_extent
        # THD only: this sequence's clipped O map and the clamped K/V maps every
        # sequence shares, then the packed token origins -- the cu prefixes, which ride
        # the TMA coordinate of every port but O, and anchor packed Stats.
        k_desc_ptr, v_desc_ptr, o_desc_ptr = None, None, None
        q_offset, kv_offset = cutlass.Int32(0), cutlass.Int32(0)
        lse_offset = cutlass.Int32(0)
        # Ragged K/V with per-key scales: K's and V's first token rows, where each side's scale rows start too.
        th_k0, th_v0 = cutlass.Int32(0), cutlass.Int32(0)
        if cutlass.const_expr(self.thd_varlen):
            # seq_kv_lens is the setup launch's metadata, Int32 [seq_kv(B), cu_q(B+1),
            # cu_k(B+1), remap(B), live, ctr], then the tensor maps at THD_MAPS_OFF.
            # remap, live and ctr stay unread: the rectangular NATURAL grid hands out no
            # dead unit. Indexed as write_thd_meta does: make_array_view refuses a
            # plain-int shape.
            meta = seq_kv_lens
            q_end, q_offset = cutlass.Int32(meta[self.b + batch + 1]), cutlass.Int32(meta[self.b + batch])
            q_len = q_end - q_offset
            kv_len = cutlass.Int32(meta[batch])
            kv_offset = cutlass.Int32(meta[2 * self.b + 1 + batch])
            th_k0, th_v0 = kv_offset, kv_offset
            if cutlass.const_expr(self.page_size > 0):
                # Paged K/V: the table capacity bounds the walk, so an out-of-contract
                # length never reads past a table row.
                kv_len = cute.math.min(cute.math.max(kv_len, cutlass.Int32(0)), kv_extent)
            # Map slots: per-sequence O in 0..B-1, the dead-unit pad at B, the clamped
            # K/V pair at B+1 and B+2. Only O carries a sequence origin, and its clip
            # keeps this sequence's last Q_TILE-row store out of the next. Q, K and V
            # reach their sequence through the cu prefixes, so an overhanging tile reads
            # the next sequence's tokens -- finite data the S mask discards -- and the
            # K/V clamp zero-fills only the packed total's tail.
            maps = cute.recast_ptr(seq_kv_lens.iterator + THD_MAPS_OFF(self.b), dtype=cutlass.Int64)
            base = maps.raw_ptr().tospace(cutlass.AddressSpace.generic)
            o_desc_ptr = base + batch * TENSOR_MAP_QWORDS
            k_desc_ptr = base + (self.b + 1) * TENSOR_MAP_QWORDS
            v_desc_ptr = base + (self.b + 2) * TENSOR_MAP_QWORDS
            lse_offset = q_offset
            compact_offset = q_offset
            if cutlass.const_expr(self.thd_origins is not None):
                # Caller-buffer origins: O, K and V read their own sequence's map, based at
                # the port's origin and clipped to the sequence (slots 0..B-1, B+1..2B,
                # 2B+1..3B), so K/V tiles address from the sequence start and a tile tail
                # is TMA-OOB zeros, never the gap after it. Q keeps the grid-constant map at
                # its clamped origin (an overhanging Q tile lands rows O's clip discards),
                # and Stats rows start at theirs.
                k_desc_ptr = base + (self.b + 1 + batch) * TENSOR_MAP_QWORDS
                v_desc_ptr = base + (2 * self.b + 1 + batch) * TENSOR_MAP_QWORDS
                org = cute.make_tensor(
                    cute.recast_ptr(seq_kv_lens.iterator + thd_origins_off(self.b), dtype=cutlass.Int64), cute.make_layout((5, self.b), stride=(self.b, 1))
                )
                th_k0 = cutlass.Int32(thd_port_origin(org, origin_row(self.thd_origins, ROW_K), batch, kv_offset))
                th_v0 = cutlass.Int32(thd_port_origin(org, origin_row(self.thd_origins, ROW_V), batch, kv_offset))
                kv_offset = cutlass.Int32(0)
                q_offset = cutlass.Int32(thd_port_origin(org, origin_row(self.thd_origins, ROW_Q), batch, q_offset))
                lse_offset = cutlass.Int32(thd_port_origin(org, origin_row(self.thd_origins, ROW_STATS), batch, lse_offset))
            if cutlass.const_expr(self.thd_split):
                # Split partials sit at the compact prefix; the combine places final rows.
                lse_offset = compact_offset
        # Dense device lengths are clamped to the declared envelopes, so an
        # out-of-contract value can neither address past the TMA descriptors nor move a
        # written row outside O or Stats.
        if cutlass.const_expr(self.dense_q_lengths):
            q_len = cute.math.min(cute.math.max(cutlass.Int32(cutlass.make_array_view(seq_q_lens)[batch]), cutlass.Int32(0)), q_extent)
        if cutlass.const_expr(self.dense_kv_lengths):
            kv_len = cute.math.min(cute.math.max(cutlass.Int32(cutlass.make_array_view(seq_kv_lens)[batch]), cutlass.Int32(0)), kv_extent)
        # The reverse KV loop visits tiles [left, right). right is clipped by the KV
        # length and any right bound; left moves only under a left bound, and is 0
        # without one. The clamp stays: under bottom-right causal with kv_len below
        # q_len, the leading Q tiles see nothing and right goes negative.
        bounds = compute_kv_loop_bounds(
            q_base,
            q_len,
            kv_len,
            self.window_left,
            self.mask_flags,
            self.KV_TILE,
            self.tokens_per_tile,
            bottom_right=self.kv_loop_bottom_right,
            window_right=self.window_right,
        )
        iterations = cute.math.max(cutlass.Int32(0), bounds.right - bounds.left if cutlass.const_expr(self.mask_flags & MASK_SWA) else bounds.right)
        if cutlass.const_expr(self.dense_q_lengths):
            # A wholly trimmed query tile loads nothing: every role sees zero KV steps,
            # and the epilogue writes the declared rows O = 0 and Stats = -inf.
            if q_base >= q_len:
                iterations = cutlass.Int32(0)
        # Step kv_step visits tile kv_right - 1 - kv_step. Without a left bound the walk
        # ends at tile 0, so its exclusive upper tile is its length.
        kv_right = bounds.right if cutlass.const_expr(self.mask_flags & MASK_SWA) else iterations
        output_batch = batch
        if cutlass.const_expr(self.split_kv > 1):
            split = cute.arch.block_idx()[2]
            if cutlass.const_expr(self.thd_varlen):
                # THD launches (Q tile, head, split * B + batch).
                split = split // self.b
            if cutlass.const_expr(self.bi_split):
                # Chunk `split` of the batch-invariant class: the absolute tiles [split, split + 1) * bi_chunk_tiles of
                # the walk. An empty chunk stores the init state, which the fixup's merge skips.
                chunk_hi = cute.math.min(kv_right, (split + 1) * self.bi_chunk_tiles)
                chunk_lo = cute.math.max(kv_right - iterations, split * self.bi_chunk_tiles)
                iterations = cute.math.max(cutlass.Int32(0), chunk_hi - chunk_lo)
                kv_right = chunk_hi
            else:
                # Partition the already clipped interval. Empty splits still execute
                # the normal epilogue and publish O=0/LSE=-inf before combination.
                span = (iterations + self.split_kv - 1) // self.split_kv
                skip = cute.math.min(split * span, iterations)
                kv_right = kv_right - skip
                iterations = cute.math.min(span, iterations - skip)
            batches = self.b
            if cutlass.const_expr(self.dense_bounded):
                # The live batch the flat grid launched: partial planes are split-major over it.
                batches = cute.arch.grid_dim()[0] // (((q_extent + self.tokens_per_tile - 1) // self.tokens_per_tile) * self.heads)
            output_batch = split if cutlass.const_expr(self.thd_varlen) else batch + split * batches
        kv_head = head * self.heads_per_tile // self.qh_per_kh
        # Paged: tokens before this request's first visible page load as TMA-OOB zeros (see swa_first_page).
        kv_first = cutlass.Int32(0)
        if cutlass.const_expr(self.page_size > 0):
            kv_first = swa_first_page(q_len, kv_len, self.window_left, self.mask_flags, self.page_size, self.bottom_right) * cutlass.Int32(self.page_size)
        q_output_limit = q_extent if cutlass.const_expr(self.dense_q_lengths) else q_len
        work = SimpleNamespace(
            q_extent=q_extent,
            kv_extent=kv_extent,
            batch=batch,
            output_batch=output_batch,
            head=head,
            kv_head=kv_head,
            q_base=q_base,
            q_len=q_len,
            kv_len=kv_len,
            kv_first=kv_first,
            q_offset=q_offset,
            kv_offset=kv_offset,
            th_k0=th_k0,
            th_v0=th_v0,
            lse_offset=lse_offset,
            q_output_limit=q_output_limit,
            iterations=iterations,
            k_desc_ptr=k_desc_ptr,
            v_desc_ptr=v_desc_ptr,
            o_desc_ptr=o_desc_ptr,
            kv_right=kv_right,
            block_table=block_table,
            block_table_v=block_table_v,
            o_partial=o_partial,
            o_scale=o_scale,
            side=side,
        )
        if wg == 0:
            prims.setmaxregister(self.reg_budgets[0], prims.SetMaxRegisterAction.DECREASE)
            self.tmaldg_warp_group(sQ, sK, sV, bars, tma_q_desc, tma_k_desc, tma_v_desc, work, k_pool, v_pool, sRaw)
        elif wg == 1:
            prims.setmaxregister(self.reg_budgets[1], prims.SetMaxRegisterAction.INCREASE)
            # The compute warpgroups start at threads 128 and 256, so every helper's
            # warpgroup-local index is the global one modulo the warpgroup.
            local_tid = cute.arch.thread_idx()[0] % cute.arch.THREADS_PER_WARPGROUP
            # A THD tile past its sequence has no rows; dense Q lengths keep every
            # declared tile live.
            if work.q_base < work.q_output_limit:
                # One m64n64 score fragment per thread: 64 * 64 / 128 = 32 FP32 C slots,
                # of which 16 consumed slots take the packed RS words.
                qk = cutlass.Array(cutlass.Float32, 32, alignment=16)
                output = cutlass.Array(cutlass.Float32, self.o_fragment_slots, alignment=16)
                output.store((0.0,) * self.o_fragment_slots)
                q_desc, k_desc = wgmma_descriptor(sQ.base), wgmma_descriptor(sK.base)
                v_desc = wgmma_descriptor(sV.base, mn_major=True)
                # Two-row register pairs: 16-byte alignment for the persistent row
                # state, 8 for every other pair.
                row_sum_inv = cutlass.Array(cutlass.Float32, 2, alignment=8)
                row_sum_inv.store((0.0, 0.0))
                anchor = cutlass.Array(cutlass.Float32, 2, alignment=16)
                sentinel = cutlass.Float32(self.anchor_sentinel)
                anchor.store((sentinel, sentinel))
                partial_sum = cutlass.Array(cutlass.Float32, 2, alignment=16)
                partial_sum.store((0.0, 0.0))
                # This tile's two O-correction factors. Every scale path writes both
                # halves before compute_one_kv_tile publishes them, so alpha needs no
                # initial store.
                alpha = cutlass.Array(cutlass.Float32, 2, alignment=8)
                # The softmax's natural-unit scale: the host scale, or 1 when a bias makes
                # the scores logits before the softmax sees them.
                softmax_scale = scale
                if cutlass.const_expr(self.has_bias):
                    softmax_scale = cutlass.Float32(1.0)
                scale_log2 = softmax_scale * cutlass.Float32(LOG2_E)
                if cutlass.const_expr(self.bi):
                    scale_log2 = fp_rn.mul(softmax_scale, cutlass.Float32(LOG2_E))
                scale_log2_wide = cutlass.Float64(softmax_scale) * cutlass.Float64(LOG2_E)
                wide_uniform, wide_floor, wide_limit = cutlass.Boolean(False), cutlass.Float32(0.0), cutlass.Float32(0.0)
                if cutlass.const_expr(self.softmax_mode == SCALE_POSITIVE):
                    # Launch-uniform: decide the scale-only guard once, in WG1 setup.
                    magnitude = cutlass.Float64(cute.math.abs(scale_log2))
                    wide_uniform = magnitude > cutlass.Float64(FLT_MAX_F64)
                    limit = cutlass.Float32(cutlass.Float64(FLT_MAX_F64) / magnitude)
                    if cutlass.Float64(limit) * magnitude > cutlass.Float64(FLT_MAX_F64):
                        limit = (limit.bitcast(cutlass.Uint32) - cutlass.Uint32(1)).bitcast(cutlass.Float32)
                    wide_floor, wide_limit = cute.arch.fmin(limit, cutlass.Float32(2.0**126)), limit
                # Natural-log scale for finalization, FP32/FP64 log2 scales for EX2, and
                # the launch-uniform guard terms for the per-row magnitude test. A bias
                # plan also carries its operand, the staged tile and the QK scale.
                softmax_params = SimpleNamespace(
                    anchor=anchor,
                    partial_sum=partial_sum,
                    alpha=alpha,
                    scale=softmax_scale,
                    scale_log2=scale_log2,
                    scale_log2_wide=scale_log2_wide,
                    wide_uniform=wide_uniform,
                    wide_floor=wide_floor,
                    wide_limit=wide_limit,
                    bias_tensor=bias,
                    bias=sBias_raw,
                    qk_scale=scale,
                    neg_scale_log2=-scale_log2 if cutlass.const_expr(self.bi) else None,
                    score_sign=score_sign,
                )
                # Batch-invariant merged row state (M, L), its O half and the last merge's factors.
                bi_state = None
                if cutlass.const_expr(self.bi_merge):
                    bi_state = SimpleNamespace(
                        m=cutlass.Array(cutlass.Float32, 2, alignment=8),
                        l=cutlass.Array(cutlass.Float32, 2, alignment=8),
                        o=cutlass.Array(cutlass.Float32, self.o_fragment_slots, alignment=16),
                        factors=cutlass.Array(cutlass.Float32, 4, alignment=16),
                        sMerge_xfer_raw=sMerge_xfer_raw,
                    )
                    bi_state.m.store((sentinel, sentinel))
                    bi_state.l.store((0.0, 0.0))
                    bi_state.o.store((0.0,) * self.o_fragment_slots)
                    bi_state.factors.store((0.0,) * 4)
                row_lse = cutlass.Array(cutlass.Float32, 2, alignment=8)
                row_lse.store((-cutlass.Float32.inf, -cutlass.Float32.inf))
                row_sum_inv_values, row_lse_values = row_sum_inv.load(0, 2), row_lse.load(0, 2)
                # Score side outputs (natural units): a row without a visible key stores (-inf, 0). Traced only when
                # the plan declares one, so a plan without them generates the same code as before.
                if cutlass.const_expr(score_max is not None or score_sum_exp is not None):
                    row_smax = cutlass.Array(cutlass.Float32, 2, alignment=8)
                    row_ssum = cutlass.Array(cutlass.Float32, 2, alignment=8)
                    row_smax.store((-cutlass.Float32.inf, -cutlass.Float32.inf))
                    row_ssum.store((0.0, 0.0))
                    row_smax_values, row_ssum_values = row_smax.load(0, 2), row_ssum.load(0, 2)
                if work.iterations > 0:
                    # Stable references for this WG1 unit; mutable contents keep their
                    # owners. Keep the context inside this arm, away from control-flow
                    # joins.
                    basic_params = SimpleNamespace(
                        sP_xfer_raw=sP_xfer_raw,
                        sAlpha_xfer_raw=sAlpha_xfer_raw,
                        sV_raw=sV.base,
                        bars=bars,
                        local_tid=local_tid,
                        work=work,
                    )
                    mma_params = SimpleNamespace(o_regs=output, q_desc=q_desc, k_desc=k_desc, v_desc=v_desc)
                    # Reverse KV traversal: first tile, right boundary, interior, left
                    # boundary. FULL waits start at phase 0, P's and alpha's EMPTY waits
                    # at phase 1.
                    pipelines = RolePipelineStates(PipelineState.start(phase=0), PipelineState.start(phase=1), PipelineState.start(phase=1))
                    # Q FULL completes once per CTA (one work tile), so its one wait
                    # reads phase 0.
                    bars.mb_tma_q_full.wait(cutlass.Int32(0))
                    # Phase 1: the first tile and the right boundary, both possibly
                    # masked.
                    pipelines = self.compute_one_kv_tile(
                        basic_params,
                        mma_params,
                        softmax_params,
                        qk,
                        cutlass.Int32(0),
                        pipelines,
                        active_masks=self.mask_flags | self.kv_tail_mask,
                        is_first_kv_tile=True,
                        bi_state=bi_state,
                    )
                    # Reverse-step endpoints: boundary, fully valid interior, boundary.
                    # An interior tile needs every live row's scores valid. Rows at or past
                    # q_output_limit are never stored (the O map clips them, Stats skip them);
                    # only a THD tile or a dense one holding trimmed rows (q_len <= token <
                    # q_output_limit, stored empty) keeps every element predicate.
                    right = cute.math.max(cutlass.Int32(0), work.kv_right)
                    left = right - work.iterations
                    diagonal = work.kv_len - work.q_len if cutlass.const_expr(self.bottom_right) else cutlass.Int32(0)
                    hi = cute.math.min(right, work.kv_len // self.KV_TILE)
                    if cutlass.const_expr(self.mask_flags & MASK_CAUSAL):
                        # The last key must be <= the earliest row's inclusive upper
                        # bound.
                        full_columns = cute.math.max(cutlass.Int32(0), work.q_base + diagonal + self.window_right + 1)
                        hi = cute.math.min(hi, full_columns // self.KV_TILE)
                    hi = cute.math.max(left, hi)
                    lo = left
                    if cutlass.const_expr(self.mask_flags & MASK_SWA):
                        # The first key must be >= the latest live row's inclusive lower
                        # bound.
                        last_row = cute.math.min(work.q_base + self.tokens_per_tile, work.q_len) - 1
                        first_column = cute.math.max(cutlass.Int32(0), last_row + diagonal - self.window_left)
                        lo = cute.math.max(lo, (first_column + self.KV_TILE - 1) // self.KV_TILE)
                    lo = cute.math.min(lo, hi)
                    if cutlass.const_expr(not self.q_rows_full):
                        if work.q_base + self.tokens_per_tile > work.q_len:
                            if cutlass.const_expr(self.thd_varlen):
                                lo = hi
                            elif work.q_len < cute.math.min(work.q_base + self.tokens_per_tile, work.q_output_limit):
                                lo = hi
                    masked_end = cute.math.min(work.iterations, cute.math.max(cutlass.Int32(1), right - hi))
                    unmasked_end = cute.math.min(work.iterations, cute.math.max(masked_end, right - lo))
                    if cutlass.const_expr(not self.boundary_phases):
                        masked_end, unmasked_end = cutlass.Int32(1), work.iterations
                    if cutlass.const_expr(self.boundary_phases):
                        for kv_step in cutlass.range(1, masked_end, unroll=1):
                            pipelines = self.compute_one_kv_tile(
                                basic_params,
                                mma_params,
                                softmax_params,
                                qk,
                                kv_step,
                                pipelines,
                                active_masks=self.mask_flags | self.kv_tail_mask,
                                is_first_kv_tile=False,
                                bi_state=bi_state,
                            )
                    # Phase 2: remaining fully unmasked iterations.
                    for kv_step in cutlass.range(masked_end, unmasked_end, unroll=1):
                        pipelines = self.compute_one_kv_tile(
                            basic_params, mma_params, softmax_params, qk, kv_step, pipelines, active_masks=MASK_NONE, is_first_kv_tile=False, bi_state=bi_state
                        )
                    # Phase 3: the left boundary, or every remaining tile when the Q
                    # tile is incomplete.
                    if cutlass.const_expr(self.boundary_phases):
                        for kv_step in cutlass.range(unmasked_end, work.iterations, unroll=1):
                            pipelines = self.compute_one_kv_tile(
                                basic_params,
                                mma_params,
                                softmax_params,
                                qk,
                                kv_step,
                                pipelines,
                                active_masks=self.mask_flags | self.kv_tail_mask,
                                is_first_kv_tile=False,
                                bi_state=bi_state,
                            )
                    # Finalization with KV work: normalize both rows, then publish the
                    # inverse to WG2. Keep it in the live-KV arm; moving it past the
                    # join changes code generation. Load both sink logits before
                    # normalizing either row.
                    if cutlass.const_expr(self.fold_sink):
                        logits = cutlass.Array(cutlass.Float32, 2, alignment=8)
                        if cutlass.const_expr(self.dense_q_lengths):
                            trimmed = cutlass.Array(cutlass.Boolean, 2)
                        sinks_arr = cutlass.make_array_view(sinks)
                        for row_half in cutlass.range_constexpr(2):
                            row = owned_row(local_tid, row_half)
                            token, subhead = row // self.heads_per_tile, row % self.heads_per_tile
                            logits[row_half] = sinks_arr[work.head * self.heads_per_tile + subhead]
                            if cutlass.const_expr(self.dense_q_lengths):
                                trimmed[row_half] = token + work.q_base >= work.q_len
                    for row_half in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self.bi_split):
                            # The split placement stores the raw merged state; bi_fixup finalizes.
                            inv, value = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        elif cutlass.const_expr(self.bi):
                            # The merged state; a row folded as one chunk keeps its chunk state.
                            final = bi_state if cutlass.const_expr(self.bi_merge) else SimpleNamespace(m=softmax_params.anchor, l=softmax_params.partial_sum)
                            inv, value = self.bi_normalize(
                                softmax_params, final.m[row_half], final.l[row_half], logits[row_half] if cutlass.const_expr(self.fold_sink) else None
                            )
                        elif cutlass.const_expr(self.fold_sink):
                            total = quad_reduce(softmax_params.partial_sum[row_half], "sum")
                            inv, value = normalize_sink_row(softmax_params.anchor[row_half], softmax_params.scale, total, logits[row_half], self.softmax_mode)
                        else:
                            total = quad_reduce(softmax_params.partial_sum[row_half], "sum")
                            inv, value = normalize_row(
                                softmax_params.anchor[row_half], softmax_params.scale, softmax_params.scale_log2, total, self.softmax_mode
                            )
                        if cutlass.const_expr(score_max is not None or score_sum_exp is not None):
                            row_smax[row_half], row_ssum[row_half] = score_row(softmax_params.anchor[row_half], softmax_params.scale, total, self.softmax_mode)
                        if cutlass.const_expr(self.fold_sink and self.dense_q_lengths):
                            inv = cutlass.Float32(0.0) if trimmed[row_half] else inv
                            value = cutlass.Float32(-cutlass.Float32.inf) if trimmed[row_half] else value
                        row_sum_inv[row_half], row_lse[row_half] = inv, value
                    row_sum_inv_values, row_lse_values = row_sum_inv.load(0, 2), row_lse.load(0, 2)
                    if cutlass.const_expr(score_max is not None or score_sum_exp is not None):
                        row_smax_values, row_ssum_values = row_smax.load(0, 2), row_ssum.load(0, 2)
                    # The inverse carries the sink normalization, so WG2's O half folds
                    # identically.
                    if local_tid % 4 == 0:
                        for row_half in cutlass.range_constexpr(2):
                            sInvSum_xfer_raw.subview(2 * owned_row(local_tid, row_half)).store(row_sum_inv_values[row_half])
                    if cutlass.const_expr(self.bi_merge):
                        # The last tile's merge factors reuse the merge slots: wait until WG2 has read the previous
                        # message's, then publish them with the inverse.
                        bars.mb_alpha_xfer_empty.wait(pipelines.alpha.phase)
                        self.bi_publish_factors(sMerge_xfer_raw, bi_state.factors, local_tid)
                    bars.mb_inv_sum_xfer_full.arrive()
                else:
                    # Finalization without KV work: an empty mask interval, zero KV or
                    # trimmed rows. The inverse stays zero, and only requested Stats
                    # need the sink logits.
                    if cutlass.const_expr(self.fold_sink and lse is not None):
                        logits = cutlass.Array(cutlass.Float32, 2, alignment=8)
                        if cutlass.const_expr(self.dense_q_lengths):
                            trimmed = cutlass.Array(cutlass.Boolean, 2)
                        sinks_arr = cutlass.make_array_view(sinks)
                        for row_half in cutlass.range_constexpr(2):
                            row = owned_row(local_tid, row_half)
                            token, subhead = row // self.heads_per_tile, row % self.heads_per_tile
                            logits[row_half] = sinks_arr[work.head * self.heads_per_tile + subhead]
                            if cutlass.const_expr(self.dense_q_lengths):
                                trimmed[row_half] = token + work.q_base >= work.q_len
                        for row_half in cutlass.range_constexpr(2):
                            value = logits[row_half]
                            if cutlass.const_expr(self.bi):
                                # The class's value for an empty row: the sink alone.
                                _, value = self.bi_normalize(softmax_params, sentinel, cutlass.Float32(0.0), logits[row_half])
                            if cutlass.const_expr(self.dense_q_lengths):
                                value = cutlass.Float32(-cutlass.Float32.inf) if trimmed[row_half] else value
                            row_lse[row_half] = value
                        row_lse_values = row_lse.load(0, 2)
                # Stores: Stats rows, then this warpgroup's O half through the epilogue.
                if cutlass.const_expr(lse is not None or score_max is not None or score_sum_exp is not None):
                    # Only packed score outputs share the Stats layout. Dense maxima have independent strides.
                    ref = _first_present(lse, score_max, score_sum_exp)
                    # Stats row address: one sequence origin, then the head and token
                    # terms. Packed Stats stay packed, token-major or head-major, never
                    # dense-padded; the adapter classifies the declaration by stride
                    # (graph_analyzer.thd_stats_packing) and pins the packed batch
                    # stride to 0. The THD origin is the cu_q token prefix times the
                    # Stats token stride, and only dense Stats use a batch term.
                    # Explicit strides rather than a CuTe coordinate, because the Stats
                    # view is one strided rank-3 (1, H_q, T) covering both packings.
                    if local_tid % 4 == 0:
                        for row_half in cutlass.range_constexpr(2):
                            row = owned_row(local_tid, row_half)
                            token, subhead = row // self.heads_per_tile + work.q_base, row % self.heads_per_tile
                            # Trimmed dense rows are declared rows, and receive -inf
                            # past q_len.
                            # Caller-origin Stats rows also stop at the buffer's end: the
                            # origin is clamped into it, the sequence may still overrun it.
                            live = token < work.q_output_limit
                            if cutlass.const_expr(self.thd_origins is not None):
                                live = live & (cutlass.Int64(work.lse_offset) + cutlass.Int64(token) < cutlass.Int64(ref.shape[2]))
                            if cutlass.const_expr(self.bi_split and not self.thd_varlen):
                                live = token < work.q_extent
                            if cutlass.const_expr(self.q_rows_full and self.thd_origins is None):
                                # Whole Q tiles launch no row past q_len.
                                live = cutlass.Boolean(True)
                            if cutlass.const_expr(self.live_q_rows < self.Q_TILE):
                                live = live & (row < cutlass.Int32(self.live_q_rows))
                            if live:
                                q_head = work.head * self.heads_per_tile + subhead
                                if cutlass.const_expr(not self.thd_varlen):
                                    origin = cutlass.Int64(work.output_batch) * cutlass.Int64(ref.stride[0])
                                else:
                                    origin = cutlass.Int64(work.lse_offset) * cutlass.Int64(ref.stride[2])
                                    if cutlass.const_expr(self.thd_split):
                                        origin = origin + cutlass.Int64(work.output_batch) * cutlass.Int64(ref.stride[0])
                                # Base-2 Stats fold at the store: finalization without
                                # KV work writes a sink logit or -inf without
                                # normalizing. -inf stays -inf.
                                lse_out = row_lse_values[row_half]
                                # A batch-invariant row's Stats are already in the plan's base (bi_normalize).
                                if cutlass.const_expr(self.stats_log2 and not self.bi):
                                    lse_out = lse_out * cutlass.Float32(LOG2_E)
                                row_offset = cutlass.Int64(q_head) * cutlass.Int64(ref.stride[1]) + cutlass.Int64(token) * cutlass.Int64(ref.stride[2])
                                if cutlass.const_expr(self.bi_split):
                                    # (ms, L) of the merged state: ms = M * c in the Stats slab, L in the slab after it.
                                    planes = cutlass.Int64((1 if self.thd_varlen else self.b) * self.split_kv) * cutlass.Int64(ref.stride[0])
                                    lse.iterator[origin + row_offset] = fp_rn.mul(bi_state.m[row_half], softmax_params.scale_log2)
                                    lse.iterator[origin + planes + row_offset] = bi_state.l[row_half]
                                else:
                                    if cutlass.const_expr(lse is not None):
                                        lse.iterator[origin + row_offset] = lse_out
                                    if cutlass.const_expr(score_max is not None):
                                        if cutlass.const_expr(self.thd_varlen):
                                            score_max.iterator[origin + row_offset] = row_smax_values[row_half]
                                        else:
                                            maximum = row_smax_values[row_half]
                                            if cutlass.const_expr(self.fold_sink):
                                                if token < work.q_len:
                                                    maximum = cute.arch.fmax(maximum, sinks[q_head])
                                            score_max[cutlass.Int64(work.batch), cutlass.Int64(q_head), cutlass.Int64(token)] = maximum
                                    if cutlass.const_expr(score_sum_exp is not None):
                                        score_sum_exp.iterator[origin + row_offset] = row_ssum_values[row_half]
                self.epilogue(bars, work, tma_o_desc, sO, bi_state.o if cutlass.const_expr(self.bi_merge) else output, row_sum_inv_values, local_tid, half=0)
        else:
            prims.setmaxregister(self.reg_budgets[2], prims.SetMaxRegisterAction.INCREASE)
            # The WG1 arm's warpgroup-local index and predicate.
            local_tid = cute.arch.thread_idx()[0] % cute.arch.THREADS_PER_WARPGROUP
            if work.q_base < work.q_output_limit:
                # State initialization: the second O half, its operand descriptors and
                # inverse. sV's last four slabs hold V columns [256, 512), this half's
                # operand.
                output = cutlass.Array(cutlass.Float32, self.o_fragment_slots, alignment=16)
                output.store((0.0,) * self.o_fragment_slots)
                p_desc = wgmma_descriptor(sP_xfer_raw)
                v_desc = wgmma_descriptor(sV.base.subview(self.vo_half_elements), mn_major=True)
                row_sum_inv = cutlass.Array(cutlass.Float32, 2, alignment=8)
                row_sum_inv.store((0.0, 0.0))
                # Batch-invariant merged O half; WG1 owns the row state and sends the factors.
                bi_state = None
                if cutlass.const_expr(self.bi_merge):
                    bi_state = SimpleNamespace(o=cutlass.Array(cutlass.Float32, self.o_fragment_slots, alignment=16), sMerge_xfer_raw=sMerge_xfer_raw)
                    bi_state.o.store((0.0,) * self.o_fragment_slots)
                # With wg2_idle the walk is WG1's alone; WG2 keeps only the finalization handoff and its epilogue.
                if cutlass.const_expr(not self.wg2_idle):
                    if work.iterations > 0:
                        # WG2's own context: shared references stay fixed, only its O half
                        # is mutable.
                        basic_params = SimpleNamespace(
                            sAlpha_xfer_raw=sAlpha_xfer_raw,
                            sV_raw=sV.base,
                            bars=bars,
                            local_tid=local_tid,
                            work=work,
                        )
                        mma_params = SimpleNamespace(o_regs=output, p_desc=p_desc, v_desc=v_desc)
                        # Reverse KV traversal over the V tiles, P stages and alpha WG1
                        # publishes, in its order. WG2 consumes every family it touches from
                        # phase 0.
                        pipelines = RolePipelineStates(PipelineState.start(phase=0), PipelineState.start(phase=0), PipelineState.start(phase=0))
                        pipelines = self.compute_one_pv_tile(basic_params, mma_params, pipelines, is_first_kv_tile=True)
                        if cutlass.const_expr(self.bi_merge):
                            # Merged chunks: the step index places each chunk end.
                            for kv_step in cutlass.range(1, work.iterations, unroll=1):
                                pipelines = self.compute_one_pv_tile(
                                    basic_params, mma_params, pipelines, is_first_kv_tile=False, kv_step=kv_step, bi_state=bi_state
                                )
                        else:
                            # Steady steps 1..iterations-1: a trip count, since WG2 reads no KV
                            # coordinate.
                            for _ in cutlass.range(work.iterations - 1, unroll=1):
                                pipelines = self.compute_one_pv_tile(basic_params, mma_params, pipelines, is_first_kv_tile=False)
                # Keep this guard separate from the PV arm above: folding them changes
                # code generation.
                if work.iterations > 0:
                    # Finalization: WG1's inverse for rows with KV work, zero for the
                    # others. The inverse is published once per CTA, so its one wait
                    # reads phase 0.
                    bars.mb_inv_sum_xfer_full.wait(cutlass.Int32(0))
                    row0_slot, row1_slot = (sInvSum_xfer_raw.subview(2 * owned_row(local_tid, row_half)) for row_half in range(2))
                    row_sum_inv.store(cutlass.Vector.from_elements((row0_slot.load(), row1_slot.load()), cutlass.Float32))
                    if cutlass.const_expr(self.bi_merge):
                        # The walk's last tile ended the final chunk.
                        self.bi_merge_output(output, bi_state.o, self.bi_read_factors(sMerge_xfer_raw, local_tid))
                # Stores: this warpgroup's O half through the epilogue.
                self.epilogue(
                    bars, work, tma_o_desc, sO, bi_state.o if cutlass.const_expr(self.bi_merge) else output, row_sum_inv.load(0, 2), local_tid, half=1
                )

    @cute.kernel
    def kernel(
        self,
        tma_q_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_k_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_v_desc: cutlass.GridConstant[cuda.TensorMap],
        tma_o_desc: cutlass.GridConstant[cuda.TensorMap],
        lse,
        sinks,
        seq_q_lens,
        seq_kv_lens,
        scale: cutlass.Float32,
        block_table=None,
        block_table_v=None,
        bias=None,
        o_partial=None,
        score_max=None,
        score_sum_exp=None,
        k_pool=None,
        v_pool=None,
        o_scale=None,
        sf_k=None,
        sf_v=None,
        q_extent=None,
        kv_extent=None,
        lpt_l2=None,
        attn_scale=None,
    ):
        """Run one work tile per CTA: allocate, decode, then run the three roles.

        A length tensor no role reads arrives as None; under THD ``seq_kv_lens`` is the
        metadata. Warp 0's elected lane initializes every barrier, and the default CTA
        barrier (id 0) publishes them before any role runs.
        """
        # One typed Array per region; O aliases V's first ring slot. The Q/K/V and P tiles align to
        # 1024 B, one SW128 swizzle atom (8 rows x 128 B) and what every WGMMA
        # descriptor assumes; the FP32 row-factor arrays to 128 B; each mbarrier array
        # to 16 B, with a ring's stages 8 B apart.
        sQ_raw = cutlass.Array(self.storage_dtype, self.qk_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        sK_raw = cutlass.Array(self.storage_dtype, self.KV_STAGES * self.qk_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        # Shared K/V: V is each K slot's first eight slabs, and O aliases K's first slot.
        sVO_raw = (
            sK_raw
            if self.shared_kv
            else cutlass.Array(self.storage_dtype, self.KV_STAGES * self.kv_tile_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        )
        sV_raw = sVO_raw
        sO_raw = sVO_raw
        if cutlass.const_expr(self.shared_kv):
            sP_xfer_raw = sK_raw.subview(self.qk_tile_elems - self.p_xfer_elems)
        else:
            sP_xfer_raw = cutlass.Array(self.storage_dtype, self.P_STAGES * self.p_xfer_elems, alignment=1024, space=cutlass.AddressSpace.smem)
        sAlpha_xfer_raw = cutlass.Array(cutlass.Float32, self.row_factor_elems, alignment=128, space=cutlass.AddressSpace.smem)
        sInvSum_xfer_raw = cutlass.Array(cutlass.Float32, self.row_factor_elems, alignment=128, space=cutlass.AddressSpace.smem)
        # Batch-invariant chunk merges: each row's (a1, a2) at slots 2*row and 2*row + 1 (bi_publish_factors).
        sMerge_xfer_raw = None
        if cutlass.const_expr(self.bi_merge):
            sMerge_xfer_raw = cutlass.Array(cutlass.Float32, self.row_factor_elems, alignment=128, space=cutlass.AddressSpace.smem)
        # The staged bias tile (has_bias only): Q_TILE x KV_TILE elements, written by WG1's
        # cp.async copies and read by the same warp (stage_bias_tile).
        sBias_raw = None
        if cutlass.const_expr(self.has_bias):
            sBias_raw = cutlass.Array(self.bias_dtype, self.Q_TILE * self.KV_TILE, alignment=128, space=cutlass.AddressSpace.smem)
        # FP8 K/V: RAW_STAGES raw K slots, then RAW_STAGES raw V slots, each one tile in 64-column SW64 slabs.
        sRaw_raw = None
        mb_raw_full = mb_raw_empty = None
        if cutlass.const_expr(self.low_bit_kv):
            sRaw_raw = cutlass.Array(self.kv_dtype, 2 * self.RAW_STAGES * self.raw_slot_elems, alignment=1024, space=cutlass.AddressSpace.smem)
            mb_raw_full = MBarrier(
                cutlass.Array(cutlass.Int64, 2 * self.RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=2 * self.RAW_STAGES,
                init_count=1,
                producer=Producer.TMA_LOAD,
            )
            mb_raw_empty = MBarrier(
                cutlass.Array(cutlass.Int64, 2 * self.RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=2 * self.RAW_STAGES,
                init_count=cute.arch.WARP_SIZE * self.cvt_warps,
                producer=Producer.THREAD,
            )
        # Per-key scales: each K ring slot's KV_TILE K scales, then its V scales, written by the K converter warp.
        sTh = None
        if cutlass.const_expr(self.kv_scale_th):
            sTh = cutlass.Array(cutlass.Float32, self.KV_STAGES * 2 * self.KV_TILE, alignment=16, space=cutlass.AddressSpace.smem)
        # NVFP4 K/V: each converter warp's staged block-scale rows (K's, then V's).
        sSF = None
        if cutlass.const_expr(self.nvfp4_kv):
            sSF = cutlass.Array(cutlass.Uint8, 2 * self.KV_TILE * self.sf_row, alignment=16, space=cutlass.AddressSpace.smem)
        # FULL arrivals on the half ring: one elected expect-tx (TMA), the 128 gather threads, or the converter warps' lanes.
        kv_full_count = cute.arch.THREADS_PER_WARPGROUP if self.page_gather else cute.arch.WARP_SIZE * self.cvt_warps if self.low_bit_kv else 1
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
                init_count=cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_tma_k_full=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=kv_full_count,
                producer=Producer.THREAD if self.low_bit_kv else Producer.TMA_LOAD,
            ),
            mb_tma_k_empty=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                # Shared K/V: the slot holds V too, so both PV halves release it.
                init_count=(2 if self.shared_kv else 1) * cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_tma_v_full=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=kv_full_count,
                producer=Producer.THREAD if self.low_bit_kv else Producer.TMA_LOAD,
            ),
            mb_tma_v_empty=MBarrier(
                cutlass.Array(cutlass.Int64, self.KV_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.KV_STAGES,
                init_count=(1 if self.wg2_idle else 2) * cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_p_xfer_full=MBarrier(
                cutlass.Array(cutlass.Int64, self.P_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.P_STAGES,
                init_count=cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_p_xfer_empty=MBarrier(
                cutlass.Array(cutlass.Int64, self.P_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=self.P_STAGES,
                init_count=cute.arch.WARPS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_alpha_xfer_full=MBarrier(
                cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem),
                stages=1,
                init_count=cute.arch.THREADS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_alpha_xfer_empty=MBarrier(
                cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem),
                stages=1,
                init_count=cute.arch.THREADS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_inv_sum_xfer_full=MBarrier(
                cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem),
                stages=1,
                init_count=cute.arch.THREADS_PER_WARPGROUP,
                producer=Producer.THREAD,
            ),
            mb_raw_full=mb_raw_full,
            mb_raw_empty=mb_raw_empty,
        )
        # The TMA views, built once. Only their TMA fields are consumed: SmemTile.desc()
        # builds a tcgen05 descriptor, so the Hopper descriptors come from the raw
        # Arrays instead.
        sQ = SmemTile(
            base=sQ_raw,
            elems_per_stage=self.qk_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.QK_TILE // self.swizzle_chunk_elems,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.slab_elements,
        )
        sK = SmemTile(
            base=sK_raw,
            elems_per_stage=self.qk_tile_elems,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.QK_TILE // self.swizzle_chunk_elems,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.slab_elements,
        )
        sV = SmemTile(
            base=sV_raw,
            elems_per_stage=self.KV_TILE * self.HEAD_TILE,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.tma_swizzle_chunks,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.slab_elements,
        )
        # One PV_HALF-column O half; the epilogue shifts it by self.vo_half_elements for
        # half 1.
        sO = SmemTile(
            base=sO_raw,
            elems_per_stage=self.Q_TILE * self.PV_HALF,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            tma_loads_per_tile=self.tma_swizzle_chunks // 2,
            tma_granu_elems=self.swizzle_chunk_elems,
            tma_subtile_stride_elems=self.slab_elements,
        )
        # The raw slots share the ring's logical subtiles (convert_fp8_smem_tile); only their element width differs.
        sRaw = None
        if cutlass.const_expr(self.low_bit_kv):
            # NVFP4: 32-byte rows of packed pairs, the 32-byte swizzle.
            sRaw = SmemTile(
                base=sRaw_raw,
                elems_per_stage=self.raw_slot_elems,
                leading_byte_offset=0,
                stride_byte_offset=0,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_32B if self.nvfp4_kv else prims.Tcgen05SmemSwizzle.SWIZZLE_64B,
                tma_loads_per_tile=self.QK_TILE // self.swizzle_chunk_elems,
                tma_granu_elems=self.swizzle_chunk_elems // self.kv_pack,
                tma_subtile_stride_elems=self.slab_elements // self.kv_pack,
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
                for stage in cutlass.range_constexpr(self.P_STAGES):
                    bars.mb_p_xfer_full[stage].init()
                    bars.mb_p_xfer_empty[stage].init()
                bars.mb_alpha_xfer_full.init()
                bars.mb_alpha_xfer_empty.init()
                bars.mb_inv_sum_xfer_full.init()
                if cutlass.const_expr(self.low_bit_kv):
                    for stage in cutlass.range_constexpr(2 * self.RAW_STAGES):
                        bars.mb_raw_full[stage].init()
                        bars.mb_raw_empty[stage].init()
        if cutlass.const_expr(self.live_q_rows < self.Q_TILE):
            # The Q box lands the live rows only and sQ aliases nothing: zero each slab's dead tail once.
            tail = (self.Q_TILE - self.live_q_rows) * self.swizzle_chunk_elems
            tail_elems = self.QK_TILE // self.swizzle_chunk_elems * tail
            tidx = cute.arch.thread_idx()[0]
            for it in cutlass.range_constexpr((tail_elems + self.threads_per_cta - 1) // self.threads_per_cta):
                i = cutlass.Int32(it * self.threads_per_cta) + tidx
                if i < cutlass.Int32(tail_elems):
                    slot = i // tail * self.slab_elements + self.live_q_rows * self.swizzle_chunk_elems + i % tail
                    sQ_raw.subview(slot).store(self.storage_dtype(0))
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        prims.fence_mbarrier_init()
        prims.barrier_cta_sync()
        # One (Q tile, head, batch) work tile per CTA; the LPT policies unflatten the
        # single grid axis they launch.
        tile, head, batch = cute.arch.block_idx()
        # A runtime-S launch passes the view extents; any other keeps the declared ones as constants.
        if cutlass.const_expr(q_extent is None):
            q_extent, kv_extent = self.s_q, self.s_kv
        else:
            # Facts the key carries let the length arithmetic fold: a square plan's diagonal offset is 0, and a
            # whole-tile Q length divides by the tile exactly.
            if cutlass.const_expr(self.square):
                kv_extent = q_extent
            if cutlass.const_expr(self.q_rows_full):
                q_extent = cute.assume(q_extent, divby=self.tokens_per_tile)
                if cutlass.const_expr(self.square):
                    kv_extent = q_extent
        q_tiles = (q_extent + self.tokens_per_tile - 1) // self.tokens_per_tile
        if cutlass.const_expr(self.sched_policy == SCHED_LPT_L2 and lpt_l2 is not None):
            tile, head, batch = lpt_l2_launch_coords(tile, cutlass.Int32(self.heads), cutlass.Int32(self.b), q_tiles, self.heads // self.h_kv, lpt_l2)
        elif cutlass.const_expr(self.sched_policy == SCHED_LPT_L2):
            # A block holds a power of two of whole KV groups -- one KV head and the
            # query heads reading it -- within the budget; 0 bytes means one group. That
            # width divides the usual power-of-two group counts, so no short last block
            # underfills the machine. A PackGQA tile already holds its group, so its head
            # ratio is 1. lpt_l2_tile_coords floors its per-group bytes and group count at
            # 1, so its wrapping Int32 product cannot matter.
            row_bytes = (self.QK_TILE + self.HEAD_TILE) * self.storage_dtype.bytes
            tile, head, batch = lpt_l2_tile_coords(
                tile,
                cutlass.Int32(self.heads),
                cutlass.Int32(self.b),
                cutlass.Int32(q_tiles),
                self.heads // self.h_kv,
                cutlass.Int32(kv_extent),
                row_bytes,
                lpt_l2_pow2_bytes(kv_extent, row_bytes, SCHED_L2_BUDGET_BYTES),
            )
        elif cutlass.const_expr(self.thd_varlen and self.sched_policy == SCHED_LPT):
            # The prepared THD launch binds a 3-D grid. Use its actual Q extent, which can differ
            # from the declaration. Flatten in 64 bits: each grid axis fits int32, their product need not.
            q_tiles = cute.arch.grid_dim()[0]
            ordinal = (cutlass.Int64(batch) * self.heads + head) * q_tiles + tile
            row, head_idx, batch_idx = lpt_tile_coords(ordinal, cutlass.Int64(self.heads), cutlass.Int64(self.b), q_tiles)
            tile, head, batch = cutlass.Int32(row), cutlass.Int32(head_idx), cutlass.Int32(batch_idx)
        elif cutlass.const_expr(self.sched_policy != SCHED_NATURAL):
            tile, head, batch = lpt_tile_coords(tile, cutlass.Int32(self.heads), cutlass.Int32(self.b), cutlass.Int32(q_tiles))
        elif cutlass.const_expr(self.thd_split):
            batch = batch % self.b
        elif cutlass.const_expr(self.split_kv > 1):
            batch = tile // (q_tiles * self.heads)
            head = tile // q_tiles % self.heads
            tile = tile % q_tiles
        # A device-resident attn_scale: the positive path runs at its magnitude over raw scores times its sign (a zero
        # scale zeroes every score and runs at scale 1, so S = 0 exactly).
        score_sign = None
        if cutlass.const_expr(attn_scale is not None):
            loaded = scale * cutlass.Float32(attn_scale[0])
            score_sign = cutlass.Float32(1.0)
            scale = loaded
            if loaded < cutlass.Float32(0.0):
                score_sign = cutlass.Float32(-1.0)
                scale = -loaded
            if loaded == cutlass.Float32(0.0):
                score_sign = cutlass.Float32(0.0)
                scale = cutlass.Float32(1.0)
        wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) // cute.arch.WARPS_PER_WARPGROUP
        self._run_unit(
            tma_q_desc,
            tma_k_desc,
            tma_v_desc,
            tma_o_desc,
            lse,
            sinks,
            seq_q_lens,
            seq_kv_lens,
            scale,
            sP_xfer_raw,
            sAlpha_xfer_raw,
            sInvSum_xfer_raw,
            sQ,
            sK,
            sV,
            sO,
            bars,
            wg,
            tile,
            head,
            batch,
            block_table,
            block_table_v,
            bias,
            sBias_raw,
            sMerge_xfer_raw,
            o_partial,
            score_max,
            score_sum_exp,
            k_pool,
            v_pool,
            sRaw,
            o_scale,
            (
                SimpleNamespace(sf_k=sf_k, sf_v=sf_v, smem=sTh if cutlass.const_expr(self.kv_scale_th) else sSF)
                if cutlass.const_expr(self.kv_scale_th or self.nvfp4_kv)
                else None
            ),
            q_extent=q_extent,
            kv_extent=kv_extent,
            score_sign=score_sign,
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
        block_table: Optional[cute.Tensor] = None,
        block_table_v: Optional[cute.Tensor] = None,
        o_scale: Optional[cutlass.Float32] = None,
        sf_k: Optional[cute.Tensor] = None,
        sf_v: Optional[cute.Tensor] = None,
        bias: Optional[cute.Tensor] = None,
        score_max: Optional[cute.Tensor] = None,
        score_sum_exp: Optional[cute.Tensor] = None,
        attn_scale: Optional[cute.Tensor] = None,
    ) -> None:
        """Build the port maps, run the THD setup when packed, and launch the kernel.

        ``attn_scale`` (appended): a ``device_scale`` tile's FP32 one-element scale, which ``scale`` (1) multiplies.

        Only the compiled pointer host calls this internal view-building entry.
        The shared prepared binder validates runtime buffers before launch.

        :param q: Query tensor ``(B, H_q, S_q, D_qk)`` over the caller's strides, or the
            packed ``(1, H_q, T_q, D_qk)`` THD view whose token total is dynamic.
        :param k: Key tensor ``(B, H_kv, S_kv, D_qk)``, or packed
            ``(1, H_kv, T_kv, D_qk)``.
        :param v: Value tensor ``(B, H_kv, S_kv, D_v)``, or packed
            ``(1, H_kv, T_kv, D_v)``.
        :param o: Output tensor ``(B, H_q, S_q, D_v)``, or packed
            ``(1, H_q, T_q, D_v)``, written in place.
        :param lse: FP32 Stats, dense ``(B, H_q, S_q)`` or packed ``(1, H_q, T_q)``: the
            natural-log LSE, or base 2 under ``stats_log2``. ``None`` removes the Stats
            store at compile time.
        :param sinks: ``(H_q,)`` FP32 per-Q-head sink logits, ``None`` without
            ``has_sink``.
        :param seq_q_lens: Int32 ``(B,)`` Q lengths, or a dead null view.
        :param seq_kv_lens: Int32 ``(B,)`` KV lengths, or a dead null view. Under THD, the
            128-byte-aligned ``config_sm90.thd_meta_words(B, origins)`` scratch: metadata,
            then maps (then the token origins).
        :param scale: The host softmax scale in natural units; the kernel folds
            ``log2(e)`` itself. Its sign must match ``scale_mode``.
        :param thd_max_sq: THD only: the declared S_q envelope, which sizes the grid.
        :param thd_q_lens: THD only: the caller's ``(B,)`` lengths or ``(B+1,)`` prefix
            sums. ``None`` when dense.
        :param thd_kv_lens: THD only: the same for KV.
        :param thd_lens_form: THD only: bit 0: Q is cu, bit 1: KV is cu.
        :param thd_ro_q: Caller-origin THD only: Q's bound ``(B+1,)`` ragged offsets, or
            ``None`` for a port without them; likewise ``thd_ro_k`` .. ``thd_ro_lse``.
            Each THD view's token extent is then that port's own capacity.
        :param stream: CUDA stream of the THD setup launch and the attention launch.
        :param score_max: Optional FP32 maximum in natural units, with its own dense strides or packed Stats layout.
        :param score_sum_exp: Optional FP32 sum of shifted exponentials in the packed Stats layout.
        :param bias: ``has_bias`` only: the ``(B_b, H_b, S_q, S_kv)`` additive bias, B_b and
            H_b each 1 or the full extent, its key dim contiguous. ``None`` otherwise.
        :param o_scale: The V descale of an ``o_scale`` plan, ``None`` otherwise.
        :param sf_k: ``kv_scale_th`` only: the FP32 per-key K scales, ``(B, S_kv, H_kv)`` over dense K or
            ``(pages, page_size, H_kv)`` over paged K; ``sf_v`` likewise for V. ``None`` otherwise.
        """

        # The shared prepared binder validates addresses, extents and Int64 strides.
        # Each port's compile-time axis order also drives the kernel's coordinates.
        def port_tma_desc(tensor, heads, rows, stride_order, batched=False, swizzle=self.tma_swizzle, cols=self.swizzle_chunk_elems):
            box = (1, heads, rows // heads, cols)
            if cutlass.const_expr(self.thd_varlen and not batched):
                # The packed token total is dynamic and a zero-extent map is invalid:
                # keep one unread token.
                tokens = cute.math.max(cutlass.Int32(tensor.shape[2]), cutlass.Int32(1))
                tensor = cute.make_tensor(tensor.iterator, cute.make_layout((tensor.shape[1], tokens, tensor.shape[3]), stride=tensor.stride[1:]))
                box = box[1:]
            return cuda.create_tensor_map_tiled_from_view(tensor, box_dims=box, stride_order=stride_order, swizzle=swizzle)

        if cutlass.const_expr(self.o_scale != (o_scale is not None)):
            raise ValueError("prefill_d512_f16_sm90: o_scale must be provided exactly when the kernel is configured with it")
        side_scales = self.kv_scale_th or self.nvfp4_kv
        if cutlass.const_expr(side_scales != (sf_k is not None) or side_scales != (sf_v is not None)):
            raise ValueError("prefill_d512_f16_sm90: sf_k and sf_v must be provided exactly when the kernel takes per-key or NVFP4 block scales")
        # FP8 K/V boxes keep the ring's 64-column slabs at half the bytes: 64-byte rows, the 64-byte swizzle.
        kv_swizzle = cuda.TensorMapSwizzle.s64b if cutlass.const_expr(self.low_bit_kv) else self.tma_swizzle
        # NVFP4 K/V boxes: the same slabs as packed bytes, 32-byte rows and the 32-byte swizzle.
        if cutlass.const_expr(self.nvfp4_kv):
            kv_swizzle = cuda.TensorMapSwizzle.s32b
        kv_cols = self.swizzle_chunk_elems // self.kv_pack

        tma_q_desc, tma_k_desc, tma_v_desc, tma_o_desc = (
            port_tma_desc(q, self.heads_per_tile, self.Q_TILE, self.tma_orders[0]),
            port_tma_desc(k, 1, self.kv_tma_rows, self.tma_orders[1], batched=self.page_size > 0, swizzle=kv_swizzle, cols=kv_cols),
            port_tma_desc(v, 1, self.kv_tma_rows, self.tma_orders[2], batched=self.page_size > 0, swizzle=kv_swizzle, cols=kv_cols),
            # The batch-invariant split stores FP32 partials directly (epilogue); its O map is never read.
            None if cutlass.const_expr(self.bi_split) else port_tma_desc(o, self.heads_per_tile, self.Q_TILE, self.tma_orders[3], batched=self.thd_split),
        )
        if cutlass.const_expr(self.bi_split):
            tma_o_desc = tma_q_desc
        o_partial = o if cutlass.const_expr(self.bi_split) else None
        # The LPT policies launch the same tiles on one axis, which kernel unflattens.
        # THD retains the 3-D grid for both natural and LPT order.
        # A runtime-S kernel takes S_q and S_kv as its last two arguments.
        extents = (cutlass.Int32(q.shape[2]), cutlass.Int32(k.shape[2])) if cutlass.const_expr(self.runtime_s) else ()
        q_tiles = (extents[0] if cutlass.const_expr(self.runtime_s) else self.s_q) + self.tokens_per_tile - 1
        q_tiles = q_tiles // self.tokens_per_tile
        if cutlass.const_expr(self.runtime_s and self.sched_policy == SCHED_LPT_L2):
            # The host decodes the L2 blocking once per launch; the kernel only divides by it.
            row_bytes = (self.QK_TILE + self.HEAD_TILE) * self.storage_dtype.bytes
            extents = (
                *extents,
                lpt_l2_launch(cutlass.Int32(self.heads), cutlass.Int32(self.b), q_tiles, self.heads // self.h_kv, extents[1], row_bytes, SCHED_L2_BUDGET_BYTES),
            )
        batches = cutlass.Int32(q.shape[0]) if cutlass.const_expr(self.dense_bounded) else self.b
        grid = (q_tiles, self.heads, batches)
        if cutlass.const_expr(self.sched_policy != SCHED_NATURAL or self.split_kv > 1):
            grid = (q_tiles * self.heads * batches, 1, self.split_kv)
        if cutlass.const_expr(self.thd_varlen):
            meta_words = thd_meta_words(self.b, self.thd_origins is not None)
            if cutlass.const_expr(tuple(seq_kv_lens.shape) != (meta_words,)):
                raise ValueError(f"prefill_d512_f16_sm90: THD seq_kv_lens must be the ({meta_words},) metadata tensor")
            q_tiles = (thd_max_sq + self.tokens_per_tile - 1) // self.tokens_per_tile
            grid = (q_tiles, cutlass.Int32(self.heads), cutlass.Int32(self.b * self.split_kv))
        if cutlass.const_expr(self.thd_origins is not None):
            # Caller-buffer origins: metadata, the clamped per-port token origins and one
            # map per sequence for O, K and V, released to the tensor-map proxy exactly as
            # the shared setup launch does (thd_origins.py).
            stats_ref = (
                _first_present(lse, score_max, score_sum_exp)
                if cutlass.const_expr(lse is not None or score_max is not None or score_sum_exp is not None)
                else None
            )
            capacities = (q.shape[2], k.shape[2], v.shape[2], o.shape[2], stats_ref.shape[2] if cutlass.const_expr(stats_ref is not None) else cutlass.Int32(0))
            token_strides = (
                cutlass.Int64(q.stride[2]),
                cutlass.Int64(k.stride[2]),
                cutlass.Int64(v.stride[2]),
                cutlass.Int64(o.stride[2]),
                cutlass.Int64(stats_ref.stride[2]) if cutlass.const_expr(stats_ref is not None) else cutlass.Int64(1),
            )
            build_thd_origin_setup_kernel(
                k,
                v,
                o,
                tma_o_desc,
                tma_k_desc,
                tma_v_desc,
                cute.make_tensor(
                    cute.recast_ptr(seq_kv_lens.iterator + THD_MAPS_OFF(self.b), dtype=cutlass.Int64),
                    cute.make_layout((thd_origin_maps(self.b) * TENSOR_MAP_QWORDS,), stride=(1,)),
                ),
                cute.make_tensor(
                    cute.recast_ptr(seq_kv_lens.iterator + thd_origins_off(self.b), dtype=cutlass.Int64), cute.make_layout((5, self.b), stride=(self.b, 1))
                ),
                seq_kv_lens,
                thd_q_lens,
                thd_kv_lens,
                thd_lens_form,
                cutlass.Int32(self.b),
                thd_ro_q,
                thd_ro_k,
                thd_ro_v,
                thd_ro_o,
                thd_ro_lse,
                token_strides,
                capacities,
                self.thd_origins,
                self.page_size > 0,
                self.thd_split,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        elif cutlass.const_expr(self.thd_varlen):
            # The shared THD setup launch: one elected thread writes the metadata, the
            # per-sequence O maps and the two clamped K/V maps, then issues one
            # GENERIC->TENSORMAP release fence. Stream order publishes all of it before
            # the attention launch, and each TMA issuer's acquire completes the handoff.
            # O's token stride keeps its call-site width: the parameter is unannotated
            # so a >= 2**31 element stride is not truncated. The batch ranking and
            # live-unit words the same kernel writes are dead here.
            build_thd_meta_o_descs_kernel(
                o,
                tma_o_desc,
                tma_k_desc,
                tma_v_desc,
                cute.make_tensor(
                    cute.recast_ptr(seq_kv_lens.iterator + THD_MAPS_OFF(self.b), dtype=cutlass.Int64),
                    cute.make_layout(((self.b + 3) * TENSOR_MAP_QWORDS,), stride=(1,)),
                ),
                seq_kv_lens,
                thd_q_lens,
                thd_kv_lens,
                thd_lens_form,
                cutlass.Int32(self.heads),
                cutlass.Int32(self.b),
                cutlass.Int64(o.stride[2]),
                cutlass.Int32(self.tokens_per_tile),
                q_tiles * cutlass.Int32(self.heads * self.b),
                clamp_kv=self.page_size == 0,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        # Only a has_sink specialization reads sinks; any other plan would ignore the
        # operand.
        if cutlass.const_expr(self.has_sink != (sinks is not None)):
            raise ValueError("prefill_d512_f16_sm90: sinks must be provided exactly when the kernel is configured with has_sink")
        if cutlass.const_expr(sinks is not None and tuple(sinks.shape) != (self.h_q,)):
            raise ValueError(f"prefill_d512_f16_sm90: sinks must have shape (H_q,) = ({self.h_q},); got {tuple(sinks.shape)}")
        if cutlass.const_expr(self.has_bias != (bias is not None)):
            raise ValueError("prefill_d512_f16_sm90: bias must be provided exactly when the kernel is configured with has_bias")
        # Static bias extents must match the declared plane; the pointer host's are runtime values the binder checked.
        if cutlass.const_expr(
            bias is not None and any(isinstance(extent, int) and extent != size for extent, size in zip(bias.shape[2:], (self.s_q, self.s_kv)))
        ):
            raise ValueError(
                f"prefill_d512_f16_sm90: bias must be (1|B, 1|H_q, S_q, S_kv) with (S_q, S_kv) = ({self.s_q}, {self.s_kv}); got {tuple(bias.shape)}"
            )
        # The declared problem sizes the grid, the KV-head addressing and the Stats
        # store, so each operand must carry it. A THD port is a batch-1 view whose token
        # total has no static extent.
        batch = 1 if self.thd_varlen else self.b
        ports = (("Q", q, self.h_q, self.s_q), ("K", k, self.h_kv, self.s_kv), ("V", v, self.h_kv, self.s_kv), ("O", o, self.h_q, self.s_q))
        if cutlass.const_expr(lse is not None):
            ports = (*ports, ("LSE", lse, self.h_q, self.s_q))
        if cutlass.const_expr(score_max is not None):
            ports = (*ports, ("ScoreMax", score_max, self.h_q, self.s_q))
        if cutlass.const_expr(score_sum_exp is not None):
            ports = (*ports, ("ScoreSumExp", score_sum_exp, self.h_q, self.s_q))
        for name, tensor, heads, tokens in ports:
            declared = (batch * (self.split_kv if name in ("O", "LSE", "ScoreMax", "ScoreSumExp") else 1), heads, tokens)
            if cutlass.const_expr(self.page_size > 0 and name in ("K", "V")):
                declared = (tensor.shape[0], heads, self.page_size)
            if cutlass.const_expr(self.bi_split and name == "LSE"):
                # The batch-invariant split's (ms, L) slabs.
                declared = (2 * declared[0], heads, tokens)
            if cutlass.const_expr(any(isinstance(extent, int) and extent != size for extent, size in zip(tensor.shape, declared))):
                raise ValueError(f"prefill_d512_f16_sm90: {name} shape {tuple(tensor.shape)} disagrees with the declared (B, H, S) = {declared}")
        # Only a length tensor some role reads reaches the kernel; THD's is the metadata.
        read_q_lens = seq_q_lens if cutlass.const_expr(self.dense_q_lengths) else None
        read_kv_lens = seq_kv_lens if cutlass.const_expr(self.thd_varlen or self.dense_kv_lengths) else None

        def gather_pool(pool):
            # The gather stage's (page, row, head, d) view of a (page, head, row, d) pool.
            return cute.make_tensor(
                pool.iterator,
                cute.make_layout(
                    (pool.shape[0], pool.shape[2], pool.shape[1], pool.shape[3]), stride=(pool.stride[0], pool.stride[2], pool.stride[1], pool.stride[3])
                ),
            )

        def args(*head):
            # Pads the optional kernel arguments up to the extents slot (kernel's 21st argument) of a runtime-S launch.
            return (*head, *((None,) * (20 - len(head)) if cutlass.const_expr(self.runtime_s) else ()), *extents)

        if cutlass.const_expr(self.low_bit_kv):
            # FP8 K/V: no bias, gather or score slots; o_scale and the per-key scales are the last kernel arguments.
            self.kernel(
                *args(
                    tma_q_desc,
                    tma_k_desc,
                    tma_v_desc,
                    tma_o_desc,
                    lse,
                    sinks,
                    read_q_lens,
                    read_kv_lens,
                    scale,
                    block_table,
                    block_table_v,
                    None,
                    o_partial,
                    None,
                    None,
                    None,
                    None,
                    o_scale,
                    sf_k,
                    sf_v,
                )
            ).launch(grid=grid, block=(self.threads_per_cta, 1, 1), stream=stream)
        elif cutlass.const_expr(self.page_size > 0):
            self.kernel(
                tma_q_desc,
                tma_k_desc,
                tma_v_desc,
                tma_o_desc,
                lse,
                sinks,
                read_q_lens,
                read_kv_lens,
                scale,
                block_table,
                block_table_v,
                *((None, o_partial) if cutlass.const_expr(self.bi_split or self.page_gather) else ()),
                *((None, None, gather_pool(k), gather_pool(v)) if cutlass.const_expr(self.page_gather) else ()),
                **({"attn_scale": attn_scale} if cutlass.const_expr(attn_scale is not None) else {}),
            ).launch(grid=grid, block=(self.threads_per_cta, 1, 1), stream=stream)
        else:
            self.kernel(
                *args(
                    tma_q_desc,
                    tma_k_desc,
                    tma_v_desc,
                    tma_o_desc,
                    lse,
                    sinks,
                    read_q_lens,
                    read_kv_lens,
                    scale,
                    None,
                    None,
                    bias,
                    o_partial,
                    score_max,
                    score_sum_exp,
                ),
                **({"attn_scale": attn_scale} if cutlass.const_expr(attn_scale is not None) else {}),
            ).launch(grid=grid, block=(self.threads_per_cta, 1, 1), stream=stream, min_blocks_per_mp=self.min_blocks_per_mp)


SM90FusedMultiHeadAttentionForward.kernel.set_name_prefix("cudnn_sdpa_fwd_sm90_f16_three_wg")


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
    d_qk: int = 512,
    d_v: int = 512,
) -> Callable:
    """Compile one declared problem at plan build time.

    Packed capacities and scale stay dynamic. ``(b, h_q, h_kv, s_q, s_kv)`` is the
    declared problem that sizes the grid; under THD ``b`` is the sequence count and
    this front zeroes ``s_q``/``s_kv`` out of the key (``thd_max_sq`` is a launch
    argument). ``q_stride`` .. ``o_stride`` are each port's element strides in
    ``(B, H, S, D)`` mode order, with a zero batch stride under THD, and ``lse_stride``
    the ``(B, H_q, S_q)`` Stats strides of a ``has_lse`` template. The result exposes the positional pointer ABI in ``prepared_host.host``.

    ``d_qk``/``d_v`` are the graph's actual head dims (Q/K and V/O). The adapter
    selects their covering native head tile in ``PARAMS``; these dimensions
    also bound the GMEM maps. This front coerces them to plain ints: ``template_key`` refuses a
    non-plain argument, which would drop the persisted cache entry.
    """
    reason = head_dims_mismatch(
        d_qk,
        d_v,
        h_kv=h_kv,
        s_q=s_q,
        thd=PARAMS.thd_varlen,
        sink=PARAMS.has_sink,
        bias=PARAMS.has_bias,
        causal=PARAMS.causal,
        bottom_right=PARAMS.bottom_right is not False,
        windowed=PARAMS.window_left is not None or PARAMS.window_right is not None,
    )
    if reason is not None:
        raise ValueError(f"prefill_d512_f16_sm90: {reason}")
    d_qk, d_v = int(d_qk), int(d_v)
    if max(d_qk, d_v) > PARAMS.head_tile:
        raise ValueError("SM90 declared dimensions exceed the specialized head tile")
    if PARAMS.head_tile == 192 and (d_qk, d_v) != (192, 128):
        raise ValueError("SM90 192-column storage requires D_QK=192 and D_V=128")
    # Bucket the occupancy choice before dropping dynamic THD lengths from the compile key.
    two_ctas = PARAMS.thd_varlen and PARAMS.head_tile == 192 and h_q * ((s_q + TILE_M - 1) // TILE_M) >= 256
    if PARAMS.thd_varlen:
        # A paged plan keeps S_kv: the page-table capacity bounds the KV walk.
        s_q, s_kv = 0, s_kv if PARAMS.page_size else 0
    elif PARAMS.dense_bounded:
        # A bounded launch takes its batch, lengths and strides from the bound views: the declaration reaches the build only
        # through the TMA mode order, so declarations that share that order share one compile.
        def ranked(stride, shape):
            out = [0, 0, 0, 1]
            for rank, mode in enumerate(sorted(range(3), key=lambda mode: (stride[mode], shape[mode], mode))):
                out[mode] = rank + 2
            return tuple(out)

        q_stride, o_stride = ranked(q_stride, (b, h_q, s_q)), ranked(o_stride, (b, h_q, s_q))
        k_stride, v_stride = ranked(k_stride, (b, h_kv, s_kv)), ranked(v_stride, (b, h_kv, s_kv))
        b, s_q, s_kv, lse_stride = 2, 0, 0, None if lse_stride is None else (1, 1, 1)
    return _compile(b, h_q, h_kv, s_q, s_kv, q_stride, k_stride, v_stride, o_stride, lse_stride, target=target, d_qk=d_qk, d_v=d_v, two_ctas=two_ctas)


# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
def _compile(b, h_q, h_kv, s_q, s_kv, q_stride, k_stride, v_stride, o_stride, lse_stride, *, target, d_qk, d_v, two_ctas):
    """Build the compiled launcher for :func:`compile`.

    ``compiled_cache`` persists it across processes. A dense unpaged artifact reads S_q and S_kv at launch, so its key
    names only whether S_q is whole Q tiles, the stride orders and whether Stats strides are bound; every other
    artifact keys on all of these parameters.
    """
    _arguments = dict(locals())
    kernel, kernel_shared = (
        _make_kernel(b, h_q, h_kv, s_q, s_kv, q_stride, k_stride, v_stride, o_stride, lse_stride, d_qk, d_v, two_ctas, shared)
        for shared in (False, PARAMS.shared_kv)
    )
    if not PARAMS.shared_kv:
        kernel_shared = None
    if kernel.runtime_s:
        _arguments = dict(
            b=b,
            h_q=h_q,
            h_kv=h_kv,
            q_rows_full=kernel.q_rows_full,
            square=kernel.square,
            kv_tail_mask=kernel.kv_tail_mask,
            tma_orders=kernel.tma_orders,
            has_lse_stride=lse_stride is not None,
            target=target,
            d_qk=d_qk,
            d_v=d_v,
        )
    _cache_key = _template_key(globals(), _arguments, "compile")
    scores = (PARAMS.has_score_max, PARAMS.has_score_sum_exp) if PARAMS.has_score_max or PARAMS.has_score_sum_exp else None
    return compile_host(
        kernel,
        STORAGE_DTYPE,
        d_qk,
        d_v,
        # A THD split always writes partial Stats; this names the final (declared) output.
        lse_stride is not None if kernel.thd_split else PARAMS.has_lse or (PARAMS.thd_varlen and scores is not None),
        bool(PARAMS.thd_varlen and lse_stride and lse_stride[2] == 1 and lse_stride[1] != 1),
        _cache_key,
        target,
        bias_dtype=kernel.bias_dtype,
        split_host=_host_thd_split if kernel.thd_split else None,
        scores=scores,
        kv_dtype=KV_DTYPE,
        kernel_shared=kernel_shared,
        device_scale=PARAMS.device_scale,
    )


def _make_kernel(b, h_q, h_kv, s_q, s_kv, q_stride, k_stride, v_stride, o_stride, lse_stride, d_qk, d_v, two_ctas, shared_kv):
    """One traced tile of this specialization; ``shared_kv`` selects the shared-K/V MLA tile."""
    kernel = SM90FusedMultiHeadAttentionForward(
        (b, h_q, h_kv, s_q, s_kv),
        in_dtype=STORAGE_DTYPE,
        out_dtype=STORAGE_DTYPE,
        is_causal=PARAMS.causal,
        sched_policy=PARAMS.sched_policy,
        # config_sm90 spells the alignment a causal graph implies as None
        # (validate_params).
        bottom_right=PARAMS.causal if PARAMS.bottom_right is None else PARAMS.bottom_right,
        window_size_left=PARAMS.window_left,
        window_size_right=PARAMS.window_right,
        seq_q_lens_present=PARAMS.seq_q_lens_present,
        seq_kv_lens_present=PARAMS.seq_kv_lens_present,
        has_sink=PARAMS.has_sink,
        thd_varlen=PARAMS.thd_varlen,
        pack_gqa=PARAMS.pack_gqa,
        qh_per_kh=PARAMS.qh_per_kh,
        pack_whole=PARAMS.pack_whole,
        scale_mode=PARAMS.scale_mode,
        stats_log2=PARAMS.stats_log2,
        thd_origins=PARAMS.thd_origins,
        split_kv=PARAMS.split_kv,
        page_size=PARAMS.page_size,
        has_bias=PARAMS.has_bias,
        bias_fp32=PARAMS.bias_fp32,
        batch_invariant=PARAMS.batch_invariant,
        d_qk=d_qk,
        d_v=d_v,
        kv_dtype=KV_DTYPE,
        o_scale=PARAMS.o_scale,
        kv_scale_th=PARAMS.kv_scale_th,
        v_sf_swizzled=PARAMS.v_sf_swizzled,
        two_ctas=two_ctas,
        shared_kv=shared_kv,
        dense_bounded=PARAMS.dense_bounded,
        device_scale=PARAMS.device_scale,
    )
    # The V width bounds the batch-invariant split's direct partial stores (the head tile is an envelope).
    kernel.d_v = d_v

    # Axis order is plan metadata, shared by descriptor construction and kernel
    # coordinates. Physical strides are Int64 runtime leaves in the pointer host.
    def order(stride, shape, heads, pool=False):
        if PARAMS.thd_varlen and not pool:
            return (2, 0, 1)
        return (3, *sorted(range(3), key=lambda mode: (stride[mode], shape[mode], mode))) if heads == 1 else (3, 1, 2, 0)

    kernel.thd_lse_head_stride = int(lse_stride[1]) if PARAMS.thd_varlen and lse_stride else 0
    # A packed score-only plan binds the reference layout through the LSE slot and writes no Stats.
    kernel.writes_lse = PARAMS.has_lse
    paged = PARAMS.page_size > 0
    kernel.tma_orders = tuple(
        order(stride, shape, heads, pool)
        for stride, shape, heads, pool in (
            (q_stride, (b, h_q, s_q), kernel.heads_per_tile, False),
            (k_stride, (b, h_kv, s_kv), 1, paged),
            (v_stride, (b, h_kv, s_kv), 1, paged),
            (o_stride, (b, h_q, s_q), kernel.heads_per_tile, False),
        )
    )
    if PARAMS.thd_varlen and PARAMS.split_kv > 1:
        # Compact [split, token, head, D] partials: split is the map's outer axis.
        kernel.tma_orders = (*kernel.tma_orders[:3], (3, 1, 2, 0))
    return kernel
