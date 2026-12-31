# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80 (Ampere / A100) SDPA BACKWARD — Llama d_qk=d_v=128 / GPT-OSS d_qk=d_v=64, FP16/BF16.

Companion to the forward ``sm80/f16_k_prefetch/kernel.py``.  Computes dQ / dK / dV
for non-causal MHA (KH = VH = QH) from saved ``LSE`` (forward log-sum-exp) and
``do_dot[q] = sum_d O[q,d]*dO[q,d]`` (the bprop "delta", fed in — see
``bprop_do_dot`` follow-up).  No mbarriers / clusters (Ampere) — pure
``cp.async`` + ``__syncthreads`` + warp-collective ``mma.sync.m16n8k16``.

Pipeline (the user's 2-sub-group design)
----------------------------------------
1 CTA = one (batch, head, **KV-tile**); the CTA loops over Q-tiles.  K/V are
loaded once and reused across the whole Q-loop; Q/dO are reloaded per Q-iter.

Two sub-groups of ``WARPS_PER_SG`` warps each (256 threads at the 4+4 default):

    sg0:  S  = K · Qᵀ    → P = exp2(scale·S − LSE_q)   → write sP
                                                        → dV += P · dO   (accum)
    sg1:  dP = V · dOᵀ                                  → read sP,
          dS = scale·(dP − do_dot_q)·P                  → write sdS / sdSᵀ
                                                        → dK += dS · Q   (accum)
    both: dQ += dSᵀ · K   (sg0 = d-cols 0:d/2, sg1 = d/2:d)  → atomicAdd dQ_acc

All S/dP/P/dS tiles are ``[TILE_KV, TILE_Q]``.  P and dS are exchanged through
SMEM (``sP`` sg0→sg1 in fp32, so dS sees the unrounded P; ``sdSᵀ`` transposed
for dQ's A operand).
``dV``/``dK`` accumulate in registers across the Q-loop and are written ONCE at
CTA end (the CTA owns its KV slice → no atomics).  ``dQ`` is ``atomicAdd``-ed
into a FP32 GMEM accumulator (every KV-tile contributes to every Q-row's dQ);
a separate cast kernel (:func:`_cast_kernel`) narrows ``dQ_acc`` → FP16/BF16.
Without ``sDQ`` (wide heads), full dense q-tiles write ``dQ_acc`` tile-major
(:func:`dq_acc_tile_major`) and :func:`_unpermute_dq_kernel` casts it instead.

dQ atomicAdd is **COALESCED via SMEM staging** (``sDQ``): the dQ MMA C-fragment
scatters across 8 rows per warp → 8 L2 sectors per atomic request (NCU).  Staging
the tile to ``sDQ`` and then atomicAdd-ing in row-major order (consecutive lanes
→ consecutive dQ columns) drops it to 4 sectors/request → halves the dQ atomic L2
traffic.  This is what closes the gap to cuDNN (whose dQ atomic also coalesces):
+18 % @ B2H16S4096 (75→89 TFLOPS, ~1.0× cuDNN), +16 % @ B1H16S2048 (1.08×).
The staging itself must be bank-conflict-free: the fragment's 8 rows per warp
store share banks at a d_qk-word row stride (8-way conflict, about as many SMEM
cycles per Q-iter as the MMAs take), so ``sDQ`` uses the XOR layout of
:func:`_sdq_off` and 8 B ``v2`` pair stores (-9 % kernel time, non-causal
B2 H64/8 S4096).  The kernel runs 8 warps/SM at the 255-register cap, so it is
issue-bound: every non-MMA instruction in the Q-loop shows up in the runtime.

**Deterministic dQ** (``TemplateParams.deterministic``): the cross-KV-tile dQ
atomicAdd is order-non-deterministic (fp32 add is non-associative → bitwise
varies run-to-run once a sequence spans >1 KV-tile).  The deterministic path
orders the adds by ``kv_tile`` via a per-(seq,head,q_tile) int32 GMEM semaphore
(``DQ_SEM``), from the q-tile's HIGHEST visiting kv-tile down: each KV-tile CTA
spins (acquire) until the counter == its rank from the top, does its
(coalesced/direct) atomicAdds, then hands the token to the next lower kv-tile.
Descending order is what keeps causal fast: a kv-tile starts at its diagonal
q-tile, where it is the first visitor, so with a sequence's kv-tiles resident
nobody waits (ascending order made kv-tile k wait for tiles 0..k-1 to walk up to
its diagonal: about 1/3 utilization).  The SCHED_DEFAULT 3-D grid decodes
``kv_tile = gridDim.x - 1 - blockIdx.x`` so every awaited (higher) kv-tile has a
lower blockIdx (scheduled first) → deadlock-free.  Forces SCHED_DEFAULT (LPT
remaps ``kv_tile`` and would break the order); zero extra GMEM beyond the small
counter.  dK/dV are already deterministic (each CTA owns distinct K rows → no
cross-tile atomic).  All semaphore code folds out under
``const_expr(deterministic)`` → the default (non-deterministic) path is
byte-identical.

Why two sub-groups: register capacity.  dV_acc + dK_acc + frags at d=128 bust
the 255-reg/thread Ampere cap in a single group; splitting halves the live
accumulator footprint (sg0 holds dV, sg1 holds dK — one shared LOCAL array).

Named-"barrier" table (all ``nvvm.barrier_cta_sync()`` — full 256-thread CTA):
  * B0  after Q/dO ``cp.async`` load          (top of each Q-iter)
  * B1  after sg0 writes ``sP``               (sg1's dS reads it; dV's P operand is in regs)
  * B2  after sg1 writes ``sdS``/``sdSᵀ``     (dQ reads sdSᵀ; sP/sdO read done).  With one
                                                Q/dO stage and ``qo_early_reload``, B2 is the
                                                release before its ``cp.async`` refill: every
                                                ldmatrix of sQ / sdO has its registers read by an
                                                HMMA before B2 in the SASS of each enabled
                                                rendering (Rule 11); warm stress in
                                                ``test_sdpa_bwd_wide_sm80.py``
  * B2b after both sg stage ``sDQ``           (before the coalesced dQ atomicAdd)
  * B3  after dQ atomicAdds                    (direct-atomic path, unless the 1-stage
                                                refill already followed B2: before the next
                                                Q/dO load; the staged path is ordered by
                                                B2b + B0)
ALL barriers are at top level (never inside a divergent ``if sg0`` arm) so the
per-thread barrier count is identical across both sub-groups.

Envelope: f16/bf16; dense (partial tiles gated by runtime bounds) or packed THD
(``THD_VARLEN``: ``[1,T,H,D]`` operands each at its own plan-time token stride --
a port may be a view into a wider per-token record -- ``CU_Q``/``CU_K`` prefix
sums, per-sequence bounds and diagonal, LSE in either packed packing -- see
``LSE_TOKEN_MAJOR``);
causal / bottom-right / band / sliding-window masks; GQA via per-query-head
dK/dV write buffers reduced by the host; d_qk >= d_v with (d_qk//2) % 16 == 0
(the flavor envelopes: gptoss 64, llama 128, dsv3 192/128, qwen 256).  do_dot
is computed on device by ``_do_dot_kernel``; LSE is the forward's Stats.

The kernel is fully parameterized on d_qk/d_v/tile_kv/tile_q/warps_per_sg — d=64
(gptoss) and d=128 (llama) run the SAME code; d=64 uses strictly less SMEM /
registers.  The only d-specific subtlety was the dQ d-col-split swizzle, now
handled d-agnostically via load_b_smem_x4(col_base=...).
"""

import math
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute


from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as nvvm
from cutlass._mlir.dialects import arith

from cudnn.frost.tile_dsl.mma import load_b_smem_x4, mma_step  # noqa: E402
from cudnn.frost.tile_dsl.pointwise import fp32_to_fp16, opaque_f32_zero  # noqa: E402
from cudnn.frost.tile_dsl.swizzle import swizzle_xor, swizzle_xor_128b  # noqa: E402
from cudnn.frost.tile_dsl.tma import load_tile_2d, cp_async_commit, cp_async_wait  # noqa: E402
from cudnn.frost.tile_dsl.mask import MASK_NONE, MASK_PADDED, MASK_CAUSAL, MASK_SWA, compute_q_loop_bounds, q_tile_kv_hi  # noqa: E402
from cudnn.frost.tile_dsl.rope import rope_rotate_smem_tile  # noqa: E402
from cudnn.frost.tile_dsl.scheduler import lpt_l2_tile_coords  # noqa: E402
from cudnn.frost.tile_dsl.thd import thd_port_origin  # noqa: E402
from cudnn.sdpa.bwd.kernels.sm80._common import _atomic_add_f32  # noqa: E402

# Pull the default geometry from the flavor config (single source of truth).
from cudnn.sdpa.bwd.config_sm80 import LLAMA_CFG as _LLAMA_CFG  # noqa: E402

_LOG2E = 1.4426950408889634
_ELEM_BYTES = 2
_COPY_ELEMS = 8  # 16-byte cp.async chunk (8 fp16)
# Head dims above 128 stream the BMM1 A operand from sK/sV: persisting it next to the dK/dV accumulator spills.
_PERSIST_KV_MAX_CHUNKS = 8


def dq_acc_tile_major(dq_smem_coalesce: bool, has_rope: bool, gate_q: bool) -> bool:
    """Whether the direct-atomic dQ path writes ``dQ_acc`` tile-major.

    Each (batch, head, q-tile, column split) then owns one contiguous ``tile_q * d_qk / grad_dim_splits``
    block filled thread-major: the thread's j-th dQ fragment element goes to slot ``j * threads + tidx``,
    so a warp's atomics cover 128 contiguous bytes. ``_unpermute_dq_kernel`` restores row-major order.
    Gated q-tiles (partial, padded or packed) keep the row-major scatter.
    """
    return not (dq_smem_coalesce or has_rope or gate_q)


# Scheduler policy (compile-time).  The bprop parallel axis is the KV-tile; under
# causal the lowest kv-tile is the heaviest (most q-iters after the causal
# skip), so an LPT schedule is KV-MAJOR (all kv=0 tiles first → the light high-kv
# tiles land in the last wave, minimizing the makespan tail).  Plain kv-major
# over EVERY (head, batch) puts the resident CTAs on ~108 different heads, so
# a head's Q / dO / dQ tiles leave L2 between its kv-tiles' visits and the dQ
# atomics become DRAM read-modify-writes (1.4x slower than the 3-D grid at
# B2 H64/8 S4K).  SCHED_LPT_L2 keeps kv-major order WITHIN an L2-sized group
# of (batch, kv_head) — the 3-D grid's locality with LPT's tail — and is the
# causal default; SCHED_LPT stays for small grids by explicit request.
# The policy ids are the SHARED tile_dsl vocabulary (config_sm80 / api_dsl
# pass those ids in), so the kernel compares against the same symbols:
#   SCHED_DEFAULT (== SCHED_NATURAL): 3-D grid (kv_tile, head, batch); no reorder
#   SCHED_LPT:    1-D kv-major grid over all heads (causal load-balance, no locality)
#   SCHED_LPT_L2: 1-D kv-major grid within L2-sized head groups (causal default)
from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL  # noqa: E402

SCHED_DEFAULT = SCHED_NATURAL

# TemplateParams injection seam (frost.template_loader): one uniquely named
# module per parameter set, specialized below via cutlass.const_expr folding.
from cudnn.sdpa.bwd.config_sm80 import TemplateParams  # noqa: E402

PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())


def _mask_p(p, kv_abs, q_abs, *, mask_flags: int, swa_window: int, causal_bottom_right: int, causal_diag, eff_skv, right_bound, zero):
    """Zero a recomputed softmax probability ``p`` if its ``(kv_abs, q_abs)``
    cell is masked.  Mirrors ``tile_dsl.mask.apply_mask_chunk`` but per-scalar
    (the bprop sg0 frag holds 4 scattered cells/lane).  Masking ``P=0`` makes
    ``dS, dK, dV, dQ, dBias`` inherit the mask for free (they're all ∝ P).

    All ``mask_flags`` / ``swa_window`` / ``causal_bottom_right`` are Python
    constexprs (arms fold out); ``causal_diag`` (= SKV-SQ), ``eff_skv``,
    ``right_bound`` are runtime ``cutlass.Int32``; ``zero`` is the register zero
    a masked cell takes.  ``mask_flags == 0`` → no IR.
    """
    if cutlass.const_expr(mask_flags == MASK_NONE):
        return p
    masked = None
    if cutlass.const_expr(mask_flags & MASK_PADDED):
        t = kv_abs >= eff_skv
        masked = t if masked is None else (masked | t)
    if cutlass.const_expr(mask_flags & MASK_CAUSAL):
        q_lim = (q_abs + causal_diag) if cutlass.const_expr(causal_bottom_right) else q_abs
        t = kv_abs > (q_lim + right_bound)
        masked = t if masked is None else (masked | t)
    if cutlass.const_expr(mask_flags & MASK_SWA):
        # SWA lower bound: keep kv >= q + (br diagonal) - W.  Under bottom-right
        # the window floor shifts by causal_diag just like the causal upper bound
        # (mirrors the forward: q + br_base - swa_window).  Top-left: causal_diag
        # is not added (anchor = q_abs).
        swa_anchor = (q_abs + causal_diag) if cutlass.const_expr(causal_bottom_right) else q_abs
        t = kv_abs < (swa_anchor - cutlass.Int32(swa_window))
        masked = t if masked is None else (masked | t)
    return cutlass.Float32(arith.select(masked.ir_value(), zero.ir_value(), p.ir_value()))


def _zero_if_ge(p, idx, lim, zero):
    """Partial-tile bound: zero ``p`` when ``idx >= lim`` (runtime cutlass.Int32).
    Used to mask padded kv-rows (kv >= SKV) / q-rows (q >= SQ) on the last
    partial tile of an arbitrary-seqlen problem.  ``idx`` runtime, ``lim``
    runtime; ``zero`` is the register zero the cell takes; caller
    const_expr-gates the whole call so dense folds out."""
    m = idx >= lim
    return cutlass.Float32(arith.select(m.ir_value(), zero.ir_value(), p.ir_value()))


def _clamp_lt(idx, bound_rt):
    """Clamp an index to ``[0, bound_rt-1]`` so a GMEM read indexed by it stays
    in bounds on the partial last tile (rows q >= SQ / kv >= SKV) or a short
    packed THD sequence.  ``bound_rt`` is a runtime ``cutlass.Int32`` (the live row
    count: SQ/SKV for dense-partial, s_q_b/s_kv_b for THD); the masked P zeroes
    the result so the clamped value is only ever read, never used live.

    Floored at 0: a per-batch q-length / kv-length of 0 (empty padded sequence,
    e.g. seq_len_q[b]==0) makes bound_rt-1 == -1; without the max() the read
    index goes negative → illegal GMEM access (the read value is unused, but the
    address must stay in bounds).  P is masked to 0 for those rows regardless."""
    hi = arith.minsi(idx.ir_value(), (bound_rt - cutlass.Int32(1)).ir_value())
    return cutlass.Int32(arith.maxsi(hi, cutlass.Int32(0).ir_value()))


# ===========================================================================
# Main backward kernel.
# ===========================================================================
@cute.kernel
def _bprop_kernel(
    Q: cute.Tensor,  # [B, SQ,  H, D_QK]  io_dtype
    K: cute.Tensor,  # [B, SKV, H, D_QK]  io_dtype
    V: cute.Tensor,  # [B, SKV, H, D_V]   io_dtype
    dO: cute.Tensor,  # [B, SQ,  H, D_V]   io_dtype
    dQ_acc: cute.Tensor,  # [B, SQ,  H, D_QK]  fp32 (atomicAdd target)
    dK: cute.Tensor,  # [B, SKV, H, D_QK]  io_dtype (output)
    dV: cute.Tensor,  # [B, SKV, H, D_V]   io_dtype (output)
    LSE: cute.Tensor,  # [B, H, SQ] fp32 (natural-log)
    DO_DOT: cute.Tensor,  # [B, H, SQ] fp32 (sum_d O*dO, "delta")
    SEQ_KV_LENS: Optional[cute.Tensor],  # [B] int32 (per-batch KV length; dummy if unused)
    BIAS: Optional[cute.Tensor],  # [1|B, H, SQ, SKV] additive bias (dummy if unused)
    DBIAS: Optional[cute.Tensor],  # [1|B, H, SQ, SKV] fp32 bias-grad accumulator (atomicAdd)
    ROPE_CS: Optional[cute.Tensor],  # [max_s, d_qk//2, 2] fp32 (cos,sin); dummy if unused
    CU_Q: Optional[cute.Tensor],  # [B+1] int32 cumulative Q seqlens (THD/varlen); dummy otherwise.
    CU_K: Optional[cute.Tensor],  # [B+1] int32 cumulative KV seqlens (THD/varlen); dummy otherwise.
    SEQ_LEN_Q: Optional[cute.Tensor],  # [B] int32 (per-batch Q length; PADDED dense — dummy if unused)
    DQ_SEM: Optional[cute.Tensor],  # [n_seq*H*sem_q_stride] int32 deterministic-dQ relay counter; dummy (1-elem) if !deterministic
    ORG: Optional[cute.Tensor],  # THD: Int64 [rows, n_seq] caller-buffer token origins (see org_rows); None otherwise
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    tile_kv: cutlass.Constexpr[int],
    tile_q: cutlass.Constexpr[int],
    warps_per_sg: cutlass.Constexpr[int],
    qo_stages: cutlass.Constexpr[int],  # Q/dO SMEM ring depth (2 = double-buffer; 1 = load-wait-compute, for big-d SMEM fit)
    dq_smem_coalesce: cutlass.Constexpr[bool],  # stage dQ through sDQ for coalesced atomicAdd (False = direct scattered atomicAdd, saves tile_q*d_qk*4 B)
    io_dtype: cutlass.Constexpr,
    mask_flags: cutlass.Constexpr[int],  # MASK_* bitmask (compile-time)
    swa_window: cutlass.Constexpr[int],  # SWA window W (compile-time)
    causal_bottom_right: cutlass.Constexpr[int],  # bottom-right causal alignment
    has_seq_kv_lens: cutlass.Constexpr[bool],  # read SEQ_KV_LENS[batch] for PADDED
    has_bias: cutlass.Constexpr[bool],  # add BIAS[.,h,q,k] to S; dump dBias
    bias_is_fp32: cutlass.Constexpr[bool],  # BIAS dtype (fp32 vs io_dtype)
    has_rope: cutlass.Constexpr[bool],  # rotate Q/K in SMEM; un-rotate dQ/dK
    has_seq_len_q: cutlass.Constexpr[bool],  # read SEQ_LEN_Q[batch] → per-batch q-pad (dense PADDED)
    THD_VARLEN: cutlass.Constexpr[bool],  # packed [1,T,H,D] + CU_Q/CU_K; per-batch S_q/S_kv
    LSE_TOKEN_MAJOR: cutlass.Constexpr[bool],  # THD Stats packing: (T, H) token-major (True) or (1, H, head_stride) head-major (False)
    deterministic: cutlass.Constexpr[bool],  # gate the dQ semaphore relay (folds out → byte-identical fast path)
    sched_policy: cutlass.Constexpr[int],  # SCHED_DEFAULT / SCHED_LPT / SCHED_LPT_L2 grid decode
    sched_l2_bytes: cutlass.Constexpr[int],  # L2 budget sizing the SCHED_LPT_L2 head groups
    org_rows: cutlass.Constexpr,  # THD: ORG row per ORIGIN_PORTS entry (-1 = compact cu), or None
    n_q_tiles: cutlass.Int32,  # runtime — ceil(SQ / tile_q) (dense); THD recomputes per-batch
    softmax_scale_log2: cutlass.Float32,  # = attn_scale * log2(e)  (for P)
    attn_scale: cutlass.Float32,  # linear scale (for dS)
    right_bound: cutlass.Int32,  # causal right-band widening (k <= q+rb)
    bias_bstride: cutlass.Int64,  # bias batch stride (0 = broadcast over B)
    sem_q_stride: cutlass.Int32,  # DQ_SEM per-(seq,head,partition) stride
    grad_dim_splits: cutlass.Constexpr[int] = 1,
):
    # ---- compile-time derived counts --------------------------------------
    """SM80 SDPA backward main kernel: one CTA per (kv-tile, head, batch|sequence) owns dK/dV
    and streams Q-tiles, accumulating dQ across CTAs (atomics or the deterministic relay)."""
    threads = 2 * warps_per_sg * 32
    DQK_CHUNKS = d_qk // 16  # BMM1 K-reduce over d (S = K·Qᵀ)
    DV_CHUNKS = d_v // 16  # BMM1' K-reduce over d (dP = V·dOᵀ)
    Q_CHUNKS = tile_q // 16  # BMM2 K-reduce over q (dV/dK)
    KV_CHUNKS = tile_kv // 16  # dQ K-reduce over kv
    GRAD_DQK = d_qk // grad_dim_splits
    GRAD_DV = d_v // grad_dim_splits
    DQ_N = GRAD_DQK // 2  # dQ N per sub-group and column partition
    KV_PER_WARP = tile_kv // warps_per_sg  # rows of S/dP a warp owns (== 16)
    Q_PER_WARP = tile_q // warps_per_sg  # rows of dQ a warp owns (16 or 32)
    # dQ M-blocks per warp.  dQ is [tile_q, d_qk]; warps_per_sg warps each own
    # an m16n8 row group, so they cover warps_per_sg*16 q-rows per m-block.
    # When tile_q > that (e.g. gptoss d=64 with TILE_Q=128, warps_per_sg=4 →
    # 64 rows/m-block), each warp runs DQ_M_BLOCKS m-blocks (rows
    # mb*warps_per_sg*16 + warp_local*16 + ...).  Llama (tile_q=64) → 1 (the
    # single-m-block path is byte-identical to before).  BMM1 / dV / dK keep
    # M = tile_kv = warps_per_sg*16 (1 m-block); only dQ tiles along M.
    DQ_M_BLOCKS = tile_q // (warps_per_sg * 16)
    M_STRIDE = warps_per_sg * 16  # q-row stride between dQ m-blocks

    bx, by, bz = cute.arch.block_idx()
    grad_col_idx = bx % grad_dim_splits
    bx = bx // grad_dim_splits
    B = Q.shape[0]
    SQ = Q.shape[1]
    H = Q.shape[2]  # query heads (grid head dim; Q/dO/dQ/dK_ws/dV_ws)
    SKV = K.shape[1]
    Hkv = K.shape[2]  # KV heads (K/V); GQA/MQA when Hkv < H

    # ---- Partial-tile (arbitrary seqlen) gates -- compile-time (SQ/SKV are JIT
    #      shapes, tile_q/tile_kv constexprs).  When a seqlen isn't a tile
    #      multiple the LAST tile straddles the boundary: K/V/Q/dO loads
    #      zero-fill OOB rows (valid_rows), P is masked to 0 for kv>=SKV / q>=SQ,
    #      LSE/do_dot/bias reads are clamped to <SQ/<SKV, and the dV/dK/dQ/dBias
    #      GMEM stores are row-gated so no OOB write lands.  Both False ⇒ every
    #      branch folds out ⇒ the dense (tile-multiple) path is byte-identical.
    # THD compiles SQ/SKV as sym_int DYNAMICS (issue #604) so the modulus is
    # not a compile-time value there; force the static gates False — THD's
    # per-sequence bounds ride GATE_Q/GATE_KV via THD_VARLEN instead (and the
    # only pure PARTIAL_* consumer, the dBias store gate, is dense-only).
    PARTIAL_Q = False if cutlass.const_expr(THD_VARLEN) else ((SQ % tile_q) != 0)
    PARTIAL_KV = False if cutlass.const_expr(THD_VARLEN) else ((SKV % tile_kv) != 0)

    # Grid decode.  SCHED_DEFAULT: plain 3-D (kv_tile, head, batch).  SCHED_LPT:
    # 1-D kv-major flat grid, kv_tile = bx // (H*B), so all (head, batch) of
    # kv=0 come first (heaviest).  SCHED_LPT_L2: the same order within L2-sized
    # (batch, kv_head) groups, one group block after another.
    if cutlass.const_expr(sched_policy == SCHED_LPT):
        _hb = cutlass.Int32(H) * cutlass.Int32(B)
        kv_tile = bx // _hb
        _r = bx % _hb
        head = _r % cutlass.Int32(H)
        batch = _r // cutlass.Int32(H)
    elif cutlass.const_expr(sched_policy == SCHED_LPT_L2):
        # Block-cyclic over L2-sized (batch, kv_head) groups, kv-major within a
        # block: the shared fwd helper decodes (row_rank, head, batch) with the
        # row REVERSED for the forward's heavy-high-q order; the backward's heavy
        # tiles are LOW kv (kv-tile 0 attends every q), so undo the reversal.
        # per_group = this group's Q + dO + fp32 dQ stream over its heads_per_kv
        # query heads -- the bytes the group's CTAs re-touch every Q-iter.
        _nkv = cutlass.Int32((SKV + tile_kv - 1) // tile_kv)
        _hpk = H // Hkv
        _row, head, batch = lpt_l2_tile_coords(
            bx,
            cutlass.Int32(H),
            cutlass.Int32(B),
            _nkv,
            _hpk,
            cutlass.Int32(SQ),
            _hpk * (2 * d_qk + 2 * d_v + 4 * d_qk),
            sched_l2_bytes,
        )
        kv_tile = (_nkv - cutlass.Int32(1)) - _row
    else:
        kv_tile = bx
        if cutlass.const_expr(deterministic):
            # The deterministic relay hands each dQ slot from the highest visiting
            # kv-tile down, so a kv-tile waits on HIGHER ones: schedule those first
            # (lower blockIdx) to keep every awaited predecessor resident.
            kv_tile = cutlass.Int32(cute.arch.grid_dim()[0]) // grad_dim_splits - cutlass.Int32(1) - bx
        head = by
        batch = bz
    # GQA: CTA processes ONE query head `head`; its KV head = head // (H//Hkv).
    # dK/dV are written PER-QUERY-HEAD into an H-head buffer (each CTA owns a
    # unique query-head slice → no atomics) and summed over the query-head group
    # by a separate reduction kernel (see _dkv_reduce_*).  MHA (Hkv==H) → ratio
    # 1, kv_head==head, the reduction is identity (host skips it).
    gqa_ratio = H // Hkv
    kv_head = head // cutlass.Int32(gqa_ratio)

    # ---- THD / varlen: per-batch packed seq origins + lengths.  Q/K/V/dO/O are
    #      packed [1,T,H,D]; sequence `batch` owns Q rows [cu_q[b],cu_q[b+1]),
    #      KV rows [cu_k[b],cu_k[b+1]).  Under THD, SQ/SKV (== Q.shape[1]/K.shape[1])
    #      are the PACKED totals T_q/T_kv; the per-batch lengths are s_q_b/s_kv_b
    #      and the masking/clamping/gating bounds become RUNTIME (vs the dense
    #      compile-time SQ/SKV).  Dense: origin = batch*S, bound = S.  The whole
    #      block folds out at THD_VARLEN=False.
    if cutlass.const_expr(THD_VARLEN):
        _cuq = Pointer(cutlass.make_array_view(CU_Q).data_ptr(), dtype=cutlass.Int32)
        _cuk = Pointer(cutlass.make_array_view(CU_K).data_ptr(), dtype=cutlass.Int32)
        cu_q_b = _cuq[batch]
        cu_k_b = _cuk[batch]
        s_q_b = _cuq[batch + cutlass.Int32(1)] - cu_q_b
        s_kv_b = _cuk[batch + cutlass.Int32(1)] - cu_k_b
        q_row_origin = cutlass.Int64(cu_q_b)
        kv_row_origin = cutlass.Int64(cu_k_b)
        q_bound = s_q_b
        kv_bound = s_kv_b
        n_q_tiles_eff = (s_q_b + cutlass.Int32(tile_q - 1)) // cutlass.Int32(tile_q)
    else:
        q_row_origin = cutlass.Int64(batch) * cutlass.Int64(SQ)
        kv_row_origin = cutlass.Int64(batch) * cutlass.Int64(SKV)
        # PADDED dense: per-batch live Q length (mirrors eff_skv on the kv side).
        # rows q >= q_bound get P zeroed (→ dQ/dK/dV all 0 for padded q) and the
        # dQ store gated.  Dense full (has_seq_len_q=False) → q_bound = SQ.
        q_bound = (
            Pointer(cutlass.make_array_view(SEQ_LEN_Q).data_ptr() + batch, dtype=cutlass.Int32).load()
            if cutlass.const_expr(has_seq_len_q)
            else cutlass.Int32(SQ)
        )
        kv_bound = cutlass.Int32(SKV)
        n_q_tiles_eff = n_q_tiles
    # Predicate the partial-tile path when EITHER a static partial tile (dense,
    # SQ/SKV not tile multiples) OR THD (every packed sequence is potentially
    # partial, with a runtime per-batch bound).  q_bound/kv_bound carry the live
    # row count either way.
    GATE_Q = cutlass.const_expr(PARTIAL_Q or THD_VARLEN or has_seq_len_q)
    GATE_KV = cutlass.const_expr(PARTIAL_KV or THD_VARLEN)

    # Mask scaffolding (folds out entirely when mask_flags == MASK_NONE).
    # eff_skv = per-batch KV length under PADDED, else the full SKV.
    if cutlass.const_expr(has_seq_kv_lens):
        eff_skv = Pointer(cutlass.make_array_view(SEQ_KV_LENS).data_ptr() + batch, dtype=cutlass.Int32).load()
    else:
        eff_skv = cutlass.Int32(SKV)
    # Bottom-right causal diagonal base.  Aligns the diagonal to the bottom-right
    # corner = (effective KV length) - (effective Q length), per-batch under
    # padding (matches the forward's br_base = eff_skv - eff_sq); THD uses the
    # packed per-seq s_kv_b - s_q_b; dense full folds to SKV - SQ (eff_skv=SKV,
    # q_bound=SQ).  Only consulted for causal_bottom_right (TL uses q_lim=q_abs).
    causal_diag = (s_kv_b - s_q_b) if cutlass.const_expr(THD_VARLEN) else (eff_skv - q_bound)
    # Bias / dBias base offset for this (batch, head): [.,H,SQ,SKV] row-major.
    # bias_bstride == 0 ⇒ bias broadcast over batch (all batches share the same
    # [1,H,SQ,SKV] slice → dBias atomicAdd reduces over batch for free).
    if cutlass.const_expr(has_bias):
        bias_base = cutlass.Int64(batch) * cutlass.Int64(bias_bstride) + cutlass.Int64(head) * cutlass.Int64(SQ * SKV)
        _bias_ptr = cutlass.make_array_view(BIAS).data_ptr()
        _dbias_ptr = cutlass.make_array_view(DBIAS).data_ptr()

    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = tidx // 32
    lane = tidx % 32
    sg_id = warp_idx // warps_per_sg  # 0 (warps 0..) or 1
    warp_local = warp_idx % warps_per_sg  # 0..warps_per_sg-1
    g_lane = lane // 4  # 0..7  (mma D-frag row group)
    p_lane = lane % 4  # 0..3  (mma D-frag col pos)
    is_sg0 = sg_id == cutlass.Int32(0)

    # ---- GMEM views + row strides (BSHD, token stride per operand) ---------
    Q_view = cutlass.make_array_view(Q)
    K_view = cutlass.make_array_view(K)
    V_view = cutlass.make_array_view(V)
    dO_view = cutlass.make_array_view(dO)
    dQ_view = cutlass.make_array_view(dQ_acc)
    dK_view = cutlass.make_array_view(dK)
    dV_view = cutlass.make_array_view(dV)
    LSE_view = cutlass.make_array_view(LSE)
    DOT_view = cutlass.make_array_view(DO_DOT)

    # Declared element strides, widened before multiplication. Dense layouts
    # carry independent batch/head strides; packed THD uses sequence origins.
    QK_RS = cutlass.Int64(Q.stride[1])
    V_RS = cutlass.Int64(dO.stride[1])
    K_RS = cutlass.Int64(K.stride[1])
    VV_RS = cutlass.Int64(V.stride[1])
    DK_RS = cutlass.Int64(dK.stride[1])
    DV_RS = cutlass.Int64(dV.stride[1])
    if cutlass.const_expr(THD_VARLEN):
        # Caller ports sit at their own token origins (bound ragged offsets);
        # a port without one, and every internal buffer, uses the compact cu.
        rows = org_rows if cutlass.const_expr(org_rows is not None) else (-1,) * 9
        # Q_BATCH / DO_BATCH serve the compact case; with origins the Q/dO tile
        # loads reload theirs at each use (QO_RELOAD below).
        Q_BATCH = thd_port_origin(ORG, rows[0], batch, cu_q_b) * QK_RS
        DO_BATCH = thd_port_origin(ORG, rows[4], batch, cu_q_b) * V_RS
        K_BATCH = thd_port_origin(ORG, rows[1], batch, cu_k_b) * K_RS
        V_BATCH = thd_port_origin(ORG, rows[2], batch, cu_k_b) * VV_RS
        DK_BATCH = thd_port_origin(ORG, rows[6], batch, cu_k_b) * DK_RS
        DV_BATCH = thd_port_origin(ORG, rows[7], batch, cu_k_b) * DV_RS
        lse_origin = thd_port_origin(ORG, rows[8], batch, cu_q_b)
    else:
        Q_BATCH = cutlass.Int64(batch) * cutlass.Int64(Q.stride[0])
        DO_BATCH = cutlass.Int64(batch) * cutlass.Int64(dO.stride[0])
        K_BATCH = cutlass.Int64(batch) * cutlass.Int64(K.stride[0])
        V_BATCH = cutlass.Int64(batch) * cutlass.Int64(V.stride[0])
        DK_BATCH = cutlass.Int64(batch) * cutlass.Int64(dK.stride[0])
        DV_BATCH = cutlass.Int64(batch) * cutlass.Int64(dV.stride[0])
    kv_base = kv_tile * cutlass.Int32(tile_kv)

    # ---- Q-loop bounds (shared tile_dsl arithmetic, the KV-major dual of the
    #      forward's compute_kv_loop_bounds): causal trims the q-loop from below
    #      (q above the diagonal never attends this kv-tile; ~2x on causal
    #      bprop), the sliding window trims it from above (the forward trims
    #      kv_left the same way).  The j-counter runs from 0 (q_iter = q_lo_tile
    #      + j) so the double-buffer stage parity is relative to the loop start.
    #      Non-causal, no window -> [0, n_q_tiles_eff) (byte-identical).  A
    #      kv-tile past every attending q (SKV > SQ causal edge, or a window that
    #      ends before it) runs 0 iters and the epilogue stores dK = dV = 0.
    #      Under THD the per-sequence lengths feed the diagonal and tile count.
    _qb = compute_q_loop_bounds(
        kv_base,
        seqlen_q=s_q_b if cutlass.const_expr(THD_VARLEN) else q_bound,
        seq_kv_len=s_kv_b if cutlass.const_expr(THD_VARLEN) else eff_skv,
        n_q_tiles=n_q_tiles_eff,
        window_left=swa_window,
        mask_flags=mask_flags,
        tile_q=tile_q,
        tile_kv=tile_kv,
        bottom_right=bool(causal_bottom_right),
        window_right=right_bound,
    )
    q_lo_tile = _qb.lo
    n_iters = cutlass.Int32(arith.maxsi((_qb.hi - _qb.lo).ir_value(), cutlass.Int32(0).ir_value()))
    # THD over-provisioned grid: this CTA's kv-tile may start past the packed
    # sequence's KV length (n_kv_tiles = ceil(max_skv/tile_kv) covers the longest
    # sequence).  Force 0 q-iters for such tiles → no compute, and the dV/dK
    # epilogue's kv<kv_bound gate suppresses every store.
    if cutlass.const_expr(THD_VARLEN):
        n_iters = cutlass.Int32(arith.select((kv_base >= s_kv_b).ir_value(), cutlass.Int32(0).ir_value(), n_iters.ir_value()))
    q_lo_base = q_lo_tile * cutlass.Int32(tile_q)
    if cutlass.const_expr(deterministic):
        # The deterministic relay's last kv-tile that runs any q-iter: THD skips
        # tiles past the packed sequence's KV length; dense tiles past a padded
        # length still iterate (and relay).
        if cutlass.const_expr(THD_VARLEN):
            relay_kv_last = (s_kv_b + cutlass.Int32(tile_kv - 1)) // cutlass.Int32(tile_kv) - cutlass.Int32(1)
        else:
            relay_kv_last = cutlass.Int32(cute.arch.grid_dim()[0]) // grad_dim_splits - cutlass.Int32(1)

    # K/V tile (row 0) GMEM element pointers — at the KV head (GQA-mapped).
    # kv_row_origin = batch*SKV (dense) or cu_k[b] (THD packed).
    k_tile_base = K_BATCH + cutlass.Int64(kv_base) * K_RS + cutlass.Int64(kv_head) * cutlass.Int64(K.stride[2])
    v_tile_base = V_BATCH + cutlass.Int64(kv_base) * VV_RS + cutlass.Int64(kv_head) * cutlass.Int64(V.stride[2])
    k_tile_gmem = K_view.data_ptr() + k_tile_base
    v_tile_gmem = V_view.data_ptr() + v_tile_base

    # LSE: STRIDE-AWARE on the dense path (a graph Stats input may carry any
    # dense-compatible [B,H,SQ] layout; the compile-time strides come from the
    # fake — a compact fake folds them to the packed constants, so the packed
    # case is byte-identical).  THD reads the PACKED Stats in either packing
    # Rule S1 admits, both plan-time (the fake's shape and strides):
    #   head-major  (1, H, head_stride): row = head*head_stride + cu_q[b] + q,
    #               head_stride == the packed extent when compact (the
    #               wrapper's [1,H,T_q]) or the caller's wider capacity;
    #   token-major (T, H): row = (cu_q[b] + q)*H + head (cuDNN's ragged recipe).
    # The grid `batch` is the LOGICAL sequence index, not the tensor's batch-1
    # dim.  do_dot is an internal packed buffer → packed math always.
    if cutlass.const_expr(THD_VARLEN):
        if cutlass.const_expr(LSE_TOKEN_MAJOR):
            lse_head_base = lse_origin * cutlass.Int64(LSE.stride[0]) + cutlass.Int64(head)
            LSE_Q_STRIDE = cutlass.Int64(LSE.stride[0])
        else:
            lse_head_base = cutlass.Int64(head) * cutlass.Int64(LSE.stride[1]) + lse_origin
            LSE_Q_STRIDE = cutlass.Int64(1)
        dot_head_base = cutlass.Int64(head) * cutlass.Int64(SQ) + cutlass.Int64(cu_q_b)
    else:
        lse_head_base = cutlass.Int64(batch) * cutlass.Int64(LSE.stride[0]) + cutlass.Int64(head) * cutlass.Int64(LSE.stride[1])
        LSE_Q_STRIDE = cutlass.Int64(LSE.stride[2])
        dot_head_base = (cutlass.Int64(batch) * cutlass.Int64(H) + cutlass.Int64(head)) * cutlass.Int64(SQ)

    # ---- SMEM tiles -------------------------------------------------------
    # Q∪dO is MERGED into one array so BMM1/dV/dK's per-sub-group B operand is a
    # runtime sg_id *offset* on one base (no `if is_sg0` around the mma) — d_qk==
    # d_v makes the two sub-groups structurally identical.  Layout:
    #   sQdO[t][stage] : t=0 Q, t=1 dO ; base = sQdO + (t*2 + stage)*QSTAGE
    # The BMM2 A operand (P for dV, dS for dK) is NOT staged through SMEM — it is
    # the BMM1 C-fragment, already in registers (built as half2 in softmax/dS),
    # and reused directly as the next mma's A (FA2 trick; same layout).  So only
    # sP (sg0→sg1, for dS) and sdSᵀ (transposed, for dQ) live in SMEM; sdS is gone.
    # Q and dO are staged in SEPARATE arrays (d_qk vs d_v wide) — the old merged
    # sQdO + runtime sg_id-offset trick required d_qk == d_v.  Each is a ring of
    # `qo_stages` tiles: stage s of Q at sQ + s*QSTAGE_Q, dO at sdO + s*QSTAGE_O.
    QSTAGE_Q = tile_q * d_qk
    QSTAGE_O = tile_q * d_v
    PT = tile_kv * tile_q
    sK = cutlass.Array(io_dtype, tile_kv * d_qk, alignment=128, space=cutlass.AddressSpace.smem)
    sV = cutlass.Array(io_dtype, tile_kv * d_v, alignment=128, space=cutlass.AddressSpace.smem)
    sQ = cutlass.Array(io_dtype, qo_stages * QSTAGE_Q, alignment=128, space=cutlass.AddressSpace.smem)
    sdO = cutlass.Array(io_dtype, qo_stages * QSTAGE_O, alignment=128, space=cutlass.AddressSpace.smem)
    # sP carries P sg0->sg1 in fp32: dS = (dP - do_dot)*P is formed from the
    # unrounded softmax so only the MMA operands (bmm2_a / sdSᵀ) see a bf16
    # rounding.  +PT*2 B of SMEM over the bf16 copy (fits every flavor).
    sP = cutlass.Array(cutlass.Float32, PT, alignment=128, space=cutlass.AddressSpace.smem)
    sdST = cutlass.Array(io_dtype, tile_q * tile_kv, alignment=128, space=cutlass.AddressSpace.smem)
    # dQ atomicAdd-coalescing staging buffer (FP32 [tile_q, d_qk]).  The dQ MMA
    # C-fragment scatters across 8 rows per warp → 8 L2 sectors per atomic
    # request (NCU).  Staging the tile to SMEM, then having all threads atomicAdd
    # in row-major COALESCED order (consecutive lanes → consecutive dQ cols)
    # cuts it to 4 sectors/request — matching cuDNN's atomic pattern.  At large d
    # (dsv3 d_qk=192 / qwen d=256) this tile_q*d_qk*4 B buffer blows the 164 KiB
    # A100 cap, so `dq_smem_coalesce=False` drops it and atomicAdds the dQ frag
    # directly (scattered, slower, but correct + fits).  RoPE still needs SMEM, so
    # under rope we keep a small staging path even when coalesce is off (rope is
    # dense-only + d_qk≤128 there, where the buffer fits).
    sDQ = (
        cutlass.Array(cutlass.Float32, tile_q * d_qk, alignment=128, space=cutlass.AddressSpace.smem)
        if cutlass.const_expr(dq_smem_coalesce or has_rope)
        else None
    )

    # ---- load K, V once (all threads cooperate) ---------------------------
    # Partial last kv-tile (or short THD seq): gate rows >= kv_bound → zero-fill
    # SMEM (no GMEM read).  Zero-filled K/V keep dP = V·dOᵀ finite (0) for padded
    # kv-rows so dQ's dSᵀ·K term over those rows is a clean 0 (no NaN leak into
    # valid dQ).  Under THD row_base is the packed in-sequence row (kv_base).
    kv_valid = kv_bound if cutlass.const_expr(GATE_KV) else None
    kv_rbase = kv_base if cutlass.const_expr(GATE_KV) else None
    if cutlass.const_expr(has_seq_kv_lens and not THD_VARLEN):
        # Dense PADDED: rows in [eff_skv, SKV) are runtime padding inside the
        # declared S_kv, unread data like the forward's (#2135). P is already 0
        # there, but dP = dO.V^T and dQ's dS^T.K would carry a NaN pad row into
        # valid dQ, so the loads zero-fill them too.
        kv_valid = cute.math.max(cutlass.Int32(0), cute.math.min(eff_skv, cutlass.Int32(SKV)))
        kv_rbase = kv_base
    load_tile_2d(
        sK,
        k_tile_gmem,
        rows=tile_kv,
        elems_per_row=d_qk,
        gmem_row_stride_elems=K_RS,
        valid_cols=K.shape[3] if cutlass.const_expr(K.shape[3] != d_qk) else None,
        tidx=tidx,
        num_threads=threads,
        elems_per_copy=_COPY_ELEMS,
        elem_bytes=_ELEM_BYTES,
        swizzle=True,
        valid_rows=kv_valid,
        row_base=kv_rbase,
    )
    load_tile_2d(
        sV,
        v_tile_gmem,
        rows=tile_kv,
        elems_per_row=d_v,
        gmem_row_stride_elems=VV_RS,
        valid_cols=V.shape[3] if cutlass.const_expr(V.shape[3] != d_v) else None,
        tidx=tidx,
        num_threads=threads,
        elems_per_copy=_COPY_ELEMS,
        elem_bytes=_ELEM_BYTES,
        swizzle=True,
        valid_rows=kv_valid,
        row_base=kv_rbase,
    )
    cp_async_commit()
    cp_async_wait(0)
    nvvm.barrier_cta_sync()

    # ---- RoPE: rotate K in SMEM once (before a_persist).  Q is rotated per
    #      Q-iter (positions differ per tile).  dQ/dK are un-rotated before
    #      store (gradient contract = w.r.t. UN-rotated Q/K).  Folds out at
    #      has_rope=False. ------------------------------------------------------
    if cutlass.const_expr(has_rope):
        rope_cs_ptr = Pointer(cutlass.make_array_view(ROPE_CS).data_ptr(), dtype=cutlass.Float32)
        rope_rotate_smem_tile(sK, rope_cs_ptr, kv_base, rows=tile_kv, d_qk=d_qk, tidx=tidx, threads=threads, io_dtype=io_dtype, elem_bytes=_ELEM_BYTES)
        nvvm.barrier_cta_sync()

    # ---- persistent BMM1 A-fragment (sg0: K[kv,d]; sg1: V[kv,d]) ----------
    # Built once and reused every Q-iter when it fits the register budget.
    # For wide head dims (A_CHUNKS > _PERSIST_KV_MAX_CHUNKS), sK/sV remain intact
    # in SMEM across the Q-loop and BMM1 streams A on demand instead of holding
    # A_CHUNKS*4 registers live.
    A_CHUNKS = DQK_CHUNKS if cutlass.const_expr(DQK_CHUNKS >= DV_CHUNKS) else DV_CHUNKS
    PERSIST_KV = A_CHUNKS <= _PERSIST_KV_MAX_CHUNKS
    a_row = lane % 16
    a_col = lane // 16
    a_list = None
    if cutlass.const_expr(PERSIST_KV):
        a_persist = cutlass.Array(cutlass.Int32, A_CHUNKS * 4, alignment=16, space=cutlass.AddressSpace.rmem)
        if is_sg0:
            for kc in cutlass.range_constexpr(DQK_CHUNKS):
                row = warp_local * 16 + a_row
                col = kc * 16 + a_col * 8
                ptr = sK.subview(row * cutlass.Int32(d_qk) + swizzle_xor_128b(row, col, elem_bytes=_ELEM_BYTES))
                v = nvvm.ldmatrix(ptr.data_ptr(), 4, nvvm.MMALayout.ROW)
                a_persist[kc * 4 + 0] = v[0]
                a_persist[kc * 4 + 1] = v[1]
                a_persist[kc * 4 + 2] = v[2]
                a_persist[kc * 4 + 3] = v[3]
        else:
            for kc in cutlass.range_constexpr(DV_CHUNKS):
                row = warp_local * 16 + a_row
                col = kc * 16 + a_col * 8
                ptr = sV.subview(row * cutlass.Int32(d_v) + swizzle_xor_128b(row, col, elem_bytes=_ELEM_BYTES))
                v = nvvm.ldmatrix(ptr.data_ptr(), 4, nvvm.MMALayout.ROW)
                a_persist[kc * 4 + 0] = v[0]
                a_persist[kc * 4 + 1] = v[1]
                a_persist[kc * 4 + 2] = v[2]
                a_persist[kc * 4 + 3] = v[3]
        a_list = [a_persist[i] for i in range(A_CHUNKS * 4)]

    # acc1: BMM1 result — sg0 → S[kv,q]; sg1 → dP[kv,q].  N = tile_q.
    S_NFRAGS = tile_q // 8
    acc1 = cutlass.Array(cutlass.Float32, S_NFRAGS * 4, alignment=16, space=cutlass.AddressSpace.rmem)
    # bmm2_a: BMM2 A operand (P for dV / dS for dK) as half2 i32, built directly
    # from the BMM1 C-fragment in softmax/dS — reused as the next mma's A with
    # NO SMEM round-trip (FA2-style).  Layout = mma A-frag: [nf*2+0]=half2(top),
    # [nf*2+1]=half2(bot); mma_step(k_step=kc) reads slots kc*4.. (n_frags 2kc,2kc+1).
    bmm2_a = cutlass.Array(cutlass.Int32, S_NFRAGS * 2, alignment=16, space=cutlass.AddressSpace.rmem)
    # dQ partial — N = DQ_N per sub-group, tiled DQ_M_BLOCKS along M (q-rows).
    # Strip-mine along N for wide head dims so dQ accumulators do not spill.
    DQ_STRIP_N = 16 if (not PERSIST_KV and DQ_N >= 16 and DQ_N % 16 == 0) else DQ_N
    DQ_N_STRIPS = DQ_N // DQ_STRIP_N
    DQ_STRIP_FRAGS = DQ_STRIP_N // 8
    dq_acc = cutlass.Array(cutlass.Float32, DQ_M_BLOCKS * DQ_STRIP_FRAGS * 4, alignment=16, space=cutlass.AddressSpace.rmem)
    DQ_TILE_MAJOR = cutlass.const_expr(dq_acc_tile_major(dq_smem_coalesce, has_rope, GATE_Q))

    sg_d_base = grad_col_idx * cutlass.Int32(GRAD_DQK) + sg_id * cutlass.Int32(DQ_N)  # dQ d-col base for this sub-group
    # Q/dO row-gate bound (per-seq under THD) + packed seq origin for the GMEM
    # base (q_row_origin = batch*SQ dense / cu_q[b] THD).
    SQ_rt = q_bound
    bhead_qk = Q_BATCH + cutlass.Int64(head) * cutlass.Int64(Q.stride[2])
    bhead_v = DO_BATCH + cutlass.Int64(head) * cutlass.Int64(dO.stride[2])
    # A base derived from cu_q_b rematerializes for free; a LOADED origin held
    # across the q-loop costs registers this kernel does not have (it spills at
    # d128).  So the Q/dO tile loads reload their origin at each use: a scalar
    # load that stays in cache.
    QO_RELOAD = cutlass.const_expr(THD_VARLEN and org_rows is not None and (org_rows[0] >= 0 or org_rows[4] >= 0))

    # Prologue: prefetch Q/dO tile 0 into ring stage 0.  Predicated row-gate
    # (rows >= SQ → zero-size cp.async) keeps the per-iter group count uniform
    # so the last-iter prefetch needs no OOB GMEM read / branch.
    # Q → sQ[stage0]; dO → sdO[stage0].  Separate arrays (d_qk vs d_v wide).
    # (Loads are inlined — the DSL forbids closures that capture runtime vars inside
    # the dynamic q-loop.)
    if cutlass.const_expr(QO_RELOAD):
        q_src = Q_view.data_ptr() + thd_port_origin(ORG, rows[0], batch, cu_q_b) * QK_RS + cutlass.Int64(head) * cutlass.Int64(Q.stride[2]) + q_lo_base * QK_RS
    else:
        q_src = Q_view.data_ptr() + bhead_qk + q_lo_base * QK_RS
    load_tile_2d(
        sQ,
        q_src,
        rows=tile_q,
        elems_per_row=d_qk,
        gmem_row_stride_elems=QK_RS,
        valid_cols=Q.shape[3] if cutlass.const_expr(Q.shape[3] != d_qk) else None,
        tidx=tidx,
        num_threads=threads,
        elems_per_copy=_COPY_ELEMS,
        elem_bytes=_ELEM_BYTES,
        swizzle=True,
        valid_rows=SQ_rt,
        row_base=q_lo_base,
    )
    if cutlass.const_expr(QO_RELOAD):
        do_src = dO_view.data_ptr() + thd_port_origin(ORG, rows[4], batch, cu_q_b) * V_RS + cutlass.Int64(head) * cutlass.Int64(dO.stride[2]) + q_lo_base * V_RS
    else:
        do_src = dO_view.data_ptr() + bhead_v + q_lo_base * V_RS
    load_tile_2d(
        sdO,
        do_src,
        rows=tile_q,
        elems_per_row=d_v,
        gmem_row_stride_elems=V_RS,
        valid_cols=dO.shape[3] if cutlass.const_expr(dO.shape[3] != d_v) else None,
        tidx=tidx,
        num_threads=threads,
        elems_per_copy=_COPY_ELEMS,
        elem_bytes=_ELEM_BYTES,
        swizzle=True,
        valid_rows=SQ_rt,
        row_base=q_lo_base,
    )
    cp_async_commit()

    # ---- accumulators (LOCAL, persistent across Q-loop) -------------------
    # Initialized after the prologue cp.async so acc_grad's live range does not
    # overlap the prologue address generation on wide head dims.
    # acc_grad: sg0 → dV[kv, d_v]; sg1 → dK[kv, d_qk].  Sized for the larger
    # of the two N (d_qk != d_v on dsv3 → size to max; equal on llama/qwen).
    # One m-block, N//8 n_frags.
    GRAD_N = GRAD_DQK if cutlass.const_expr(d_qk >= d_v) else GRAD_DV
    GRAD_NFRAGS = GRAD_N // 8
    acc_grad = cutlass.Array(cutlass.Float32, GRAD_NFRAGS * 4, alignment=16, space=cutlass.AddressSpace.rmem)
    for i in cutlass.range(GRAD_NFRAGS * 4, unroll_full=True):
        acc_grad[i] = cutlass.Float32(0.0)

    # =======================================================================
    # Q-loop.  qo_stages=2 → double-buffer (prefetch tile i+1 into the other
    # ring slot while computing i).  qo_stages=1 (big-d SMEM fit) → load tile i
    # into the single slot, wait, compute, then reload (a barrier guards reuse).
    # j-counter from 0; q_iter = q_lo_tile + j (causal skip) so the ring-stage
    # parity is relative to the loop start (prologue loaded stage 0 = q_lo_tile).
    # =======================================================================
    for j in cutlass.range(n_iters, unroll=1):
        q_iter = q_lo_tile + j
        q_base = q_iter * cutlass.Int32(tile_q)
        stage_cur = j % cutlass.Int32(qo_stages)
        stage_nxt = (j + cutlass.Int32(1)) % cutlass.Int32(qo_stages)
        # Per-sub-group B operand bases (separate sQ/sdO; d_qk != d_v safe):
        #   BMM1 B = Q(sg0, d_qk) / dO(sg1, d_v); dV/dK B = dO(sg0) / Q(sg1).
        q_cur = sQ.subview(stage_cur * cutlass.Int32(QSTAGE_Q))
        o_cur = sdO.subview(stage_cur * cutlass.Int32(QSTAGE_O))

        # ---- B0: prefetch tile i+1 (into the other stage), wait for tile i --
        nxt_qbase = q_base + cutlass.Int32(tile_q)
        if cutlass.const_expr(qo_stages == 2):
            if cutlass.const_expr(QO_RELOAD):
                q_src = (
                    Q_view.data_ptr()
                    + thd_port_origin(ORG, rows[0], batch, cu_q_b) * QK_RS
                    + cutlass.Int64(head) * cutlass.Int64(Q.stride[2])
                    + nxt_qbase * QK_RS
                )
            else:
                q_src = Q_view.data_ptr() + bhead_qk + nxt_qbase * QK_RS
            load_tile_2d(
                sQ.subview(stage_nxt * cutlass.Int32(QSTAGE_Q)),
                q_src,
                rows=tile_q,
                elems_per_row=d_qk,
                gmem_row_stride_elems=QK_RS,
                valid_cols=Q.shape[3] if cutlass.const_expr(Q.shape[3] != d_qk) else None,
                tidx=tidx,
                num_threads=threads,
                elems_per_copy=_COPY_ELEMS,
                elem_bytes=_ELEM_BYTES,
                swizzle=True,
                valid_rows=SQ_rt,
                row_base=nxt_qbase,
            )
            if cutlass.const_expr(QO_RELOAD):
                do_src = (
                    dO_view.data_ptr()
                    + thd_port_origin(ORG, rows[4], batch, cu_q_b) * V_RS
                    + cutlass.Int64(head) * cutlass.Int64(dO.stride[2])
                    + nxt_qbase * V_RS
                )
            else:
                do_src = dO_view.data_ptr() + bhead_v + nxt_qbase * V_RS
            load_tile_2d(
                sdO.subview(stage_nxt * cutlass.Int32(QSTAGE_O)),
                do_src,
                rows=tile_q,
                elems_per_row=d_v,
                gmem_row_stride_elems=V_RS,
                valid_cols=dO.shape[3] if cutlass.const_expr(dO.shape[3] != d_v) else None,
                tidx=tidx,
                num_threads=threads,
                elems_per_copy=_COPY_ELEMS,
                elem_bytes=_ELEM_BYTES,
                swizzle=True,
                valid_rows=SQ_rt,
                row_base=nxt_qbase,
            )
            cp_async_commit()
            cp_async_wait(1)  # leave the just-issued prefetch in flight
        else:
            cp_async_wait(0)  # 1-stage: just wait for tile i
        nvvm.barrier_cta_sync()

        # ---- RoPE: rotate THIS Q tile (stage_cur) in place; dO is NOT rotated.
        #      Both sg0 (S=K'·Q'ᵀ) and sg1 (dK=dS·Q') read it. ----
        if cutlass.const_expr(has_rope):
            rope_rotate_smem_tile(q_cur, rope_cs_ptr, q_base, rows=tile_q, d_qk=d_qk, tidx=tidx, threads=threads, io_dtype=io_dtype, elem_bytes=_ELEM_BYTES)
            nvvm.barrier_cta_sync()

        # ---- BMM1: acc1 = A · Bᵀ (A persisted when PERSIST_KV, streamed from sK/sV otherwise).
        # sg0 → S=K·Qᵀ (B=Q, d_qk, DQK_CHUNKS); sg1 → dP=V·dOᵀ (B=dO, d_v, DV_CHUNKS).
        # Warp-uniform branch (sg_id is per-warp) — needed because B width + K-reduce trip differ at d_qk != d_v.
        for i in cutlass.range_constexpr(S_NFRAGS * 4):
            acc1[i] = cutlass.Float32(0.0)
        if cutlass.const_expr(PERSIST_KV):
            if is_sg0:
                for kc in cutlass.range_constexpr(DQK_CHUNKS):
                    b = load_b_smem_x4(q_cur, k_step=kc, N=tile_q, sB_elems_per_row=cutlass.Int32(d_qk), b_trans=False, lane=lane, swizzle=True)
                    mma_step(acc1, a_list, b, k_step=kc, M=16, N=tile_q, ab_dtype=io_dtype)
            else:
                for kc in cutlass.range_constexpr(DV_CHUNKS):
                    b = load_b_smem_x4(o_cur, k_step=kc, N=tile_q, sB_elems_per_row=cutlass.Int32(d_v), b_trans=False, lane=lane, swizzle=True)
                    mma_step(acc1, a_list, b, k_step=kc, M=16, N=tile_q, ab_dtype=io_dtype)
        else:
            bmm1_row = warp_local * 16 + a_row
            if is_sg0:
                for kc in cutlass.range(DQK_CHUNKS, unroll=8):
                    kc_base = kc * cutlass.Int32(16)
                    kc_col = kc_base + a_col * cutlass.Int32(8)
                    a_ptr = sK.subview(bmm1_row * cutlass.Int32(d_qk) + swizzle_xor_128b(bmm1_row, kc_col, elem_bytes=_ELEM_BYTES))
                    va = nvvm.ldmatrix(a_ptr.data_ptr(), 4, nvvm.MMALayout.ROW)
                    b = load_b_smem_x4(
                        q_cur, k_step=0, N=tile_q, sB_elems_per_row=cutlass.Int32(d_qk), b_trans=False, lane=lane, swizzle=True, col_base=kc_base
                    )
                    mma_step(acc1, [va[0], va[1], va[2], va[3]], b, k_step=0, M=16, N=tile_q, ab_dtype=io_dtype)
            else:
                for kc in cutlass.range(DV_CHUNKS, unroll=8):
                    kc_base = kc * cutlass.Int32(16)
                    kc_col = kc_base + a_col * cutlass.Int32(8)
                    a_ptr = sV.subview(bmm1_row * cutlass.Int32(d_v) + swizzle_xor_128b(bmm1_row, kc_col, elem_bytes=_ELEM_BYTES))
                    va = nvvm.ldmatrix(a_ptr.data_ptr(), 4, nvvm.MMALayout.ROW)
                    b = load_b_smem_x4(o_cur, k_step=0, N=tile_q, sB_elems_per_row=cutlass.Int32(d_v), b_trans=False, lane=lane, swizzle=True, col_base=kc_base)
                    mma_step(acc1, [va[0], va[1], va[2], va[3]], b, k_step=0, M=16, N=tile_q, ab_dtype=io_dtype)

        # ---- sg0: softmax recompute P = exp2(scale·S − LSE_q) → write sP ----
        if is_sg0:
            kv_row_g = warp_local * 16 + g_lane
            kv_row_g8 = kv_row_g + 8
            # Absolute kv indices for this lane's two fragment rows (nf-invariant).
            kv_a = kv_base + kv_row_g
            kv_a8 = kv_base + kv_row_g8
            # Clamped kv for the (partial last kv-tile) bias read so kv >= SKV
            # doesn't index past bias[.,.,.,SKV]; P is masked to 0 for kv >= SKV.
            # (bias is dense-only; kv_bound == SKV here.)
            ka = _clamp_lt(kv_a, kv_bound) if cutlass.const_expr(GATE_KV) else kv_a
            ka8 = _clamp_lt(kv_a8, kv_bound) if cutlass.const_expr(GATE_KV) else kv_a8
            # The zero a masked P cell takes, held in a register (operand of the half2 convert).
            p_zero = opaque_f32_zero()
            for nf in cutlass.range_constexpr(S_NFRAGS):
                qc0 = q_base + cutlass.Int32(nf * 8 + 0) + cutlass.Int32(2) * p_lane
                qc1 = qc0 + cutlass.Int32(1)
                # Partial last q-tile (or short THD seq): clamp the q index for
                # GMEM reads (LSE / bias) to < q_bound so rows q >= S_q don't
                # read past the packed/dense LSE; P is masked to 0 below so the
                # clamped value is dead.
                qr0 = _clamp_lt(qc0, q_bound) if cutlass.const_expr(GATE_Q) else qc0
                qr1 = _clamp_lt(qc1, q_bound) if cutlass.const_expr(GATE_Q) else qc1
                lse0 = Pointer(LSE_view.data_ptr() + lse_head_base + cutlass.Int64(qr0) * LSE_Q_STRIDE, dtype=cutlass.Float32).load() * cutlass.Float32(_LOG2E)
                lse1 = Pointer(LSE_view.data_ptr() + lse_head_base + cutlass.Int64(qr1) * LSE_Q_STRIDE, dtype=cutlass.Float32).load() * cutlass.Float32(_LOG2E)
                off = nf * 4
                s0 = acc1[off + 0] * softmax_scale_log2
                s1 = acc1[off + 1] * softmax_scale_log2
                s2 = acc1[off + 2] * softmax_scale_log2
                s3 = acc1[off + 3] * softmax_scale_log2
                # Bias adds after the scale (log2 domain), so attn_scale = 0 stays finite (#1430).
                # Cells: (kv_a,qc0)(kv_a,qc1)(kv_a8,qc0)(kv_a8,qc1).
                if cutlass.const_expr(has_bias):
                    _bdt = cutlass.Float32 if cutlass.const_expr(bias_is_fp32) else io_dtype
                    b00 = Pointer(_bias_ptr + bias_base + cutlass.Int64(qr0) * cutlass.Int64(SKV) + ka, dtype=_bdt).load()
                    b01 = Pointer(_bias_ptr + bias_base + cutlass.Int64(qr1) * cutlass.Int64(SKV) + ka, dtype=_bdt).load()
                    b10 = Pointer(_bias_ptr + bias_base + cutlass.Int64(qr0) * cutlass.Int64(SKV) + ka8, dtype=_bdt).load()
                    b11 = Pointer(_bias_ptr + bias_base + cutlass.Int64(qr1) * cutlass.Int64(SKV) + ka8, dtype=_bdt).load()
                    s0 = s0 + b00.to(cutlass.Float32) * cutlass.Float32(_LOG2E)
                    s1 = s1 + b01.to(cutlass.Float32) * cutlass.Float32(_LOG2E)
                    s2 = s2 + b10.to(cutlass.Float32) * cutlass.Float32(_LOG2E)
                    s3 = s3 + b11.to(cutlass.Float32) * cutlass.Float32(_LOG2E)
                p0 = cute.math.exp2(s0 - lse0, fastmath=True)
                p1 = cute.math.exp2(s1 - lse1, fastmath=True)
                p2 = cute.math.exp2(s2 - lse0, fastmath=True)
                p3 = cute.math.exp2(s3 - lse1, fastmath=True)
                # Fully-masked / padded q-rows have LSE = -inf (the forward writes
                # -inf for an empty softmax denom: padded rows, or BR-causal rows
                # that attend zero valid KV when eff_sq > eff_skv).  exp2(scale·S -
                # (-inf)) = +inf; the cell masks zero it, but do_dot/dS would still
                # see +inf on any unmasked cell of such a row.  Force P=0 directly
                # when LSE is non-finite so dS/dQ/dK can't pick up a +inf -> NaN.
                _f0 = lse0 > cutlass.Float32(-3.0e38)
                _f1 = lse1 > cutlass.Float32(-3.0e38)
                p0 = cutlass.Float32(arith.select(_f0.ir_value(), p0.ir_value(), p_zero.ir_value()))
                p2 = cutlass.Float32(arith.select(_f0.ir_value(), p2.ir_value(), p_zero.ir_value()))
                p1 = cutlass.Float32(arith.select(_f1.ir_value(), p1.ir_value(), p_zero.ir_value()))
                p3 = cutlass.Float32(arith.select(_f1.ir_value(), p3.ir_value(), p_zero.ir_value()))
                # Mask: zero P on masked cells (causal / SWA / padded).  dS/dK/dV/
                # dQ/dBias all ∝ P so they inherit the mask.  Folds out at NONE.
                if cutlass.const_expr(mask_flags != MASK_NONE):
                    _mk = dict(
                        mask_flags=mask_flags,
                        swa_window=swa_window,
                        causal_bottom_right=causal_bottom_right,
                        causal_diag=causal_diag,
                        eff_skv=eff_skv,
                        right_bound=right_bound,
                        zero=p_zero,
                    )
                    p0 = _mask_p(p0, kv_a, qc0, **_mk)
                    p1 = _mask_p(p1, kv_a, qc1, **_mk)
                    p2 = _mask_p(p2, kv_a8, qc0, **_mk)
                    p3 = _mask_p(p3, kv_a8, qc1, **_mk)
                # Partial-tile / THD bounds: zero P for padded kv-rows
                # (kv >= S_kv) and padded q-cols (q >= S_q).  Keeps dV/dS/dBias
                # clean; the dQ dSᵀ·K term over padded kv is already 0 via the K
                # zero-fill.  Bounds are runtime (SQ/SKV dense, s_q_b/s_kv_b THD).
                if cutlass.const_expr(GATE_KV):
                    p0 = _zero_if_ge(p0, kv_a, kv_bound, p_zero)
                    p1 = _zero_if_ge(p1, kv_a, kv_bound, p_zero)
                    p2 = _zero_if_ge(p2, kv_a8, kv_bound, p_zero)
                    p3 = _zero_if_ge(p3, kv_a8, kv_bound, p_zero)
                if cutlass.const_expr(GATE_Q):
                    p0 = _zero_if_ge(p0, qc0, q_bound, p_zero)
                    p1 = _zero_if_ge(p1, qc1, q_bound, p_zero)
                    p2 = _zero_if_ge(p2, qc0, q_bound, p_zero)
                    p3 = _zero_if_ge(p3, qc1, q_bound, p_zero)
                h01 = fp32_to_fp16(p0, p1, dtype=io_dtype)  # row gid  (q 2p, 2p+1)
                h23 = fp32_to_fp16(p2, p3, dtype=io_dtype)  # row gid+8
                # BMM2 (dV) A-fragment, in registers (no ldmatrix round-trip).
                bmm2_a[nf * 2 + 0] = h01
                bmm2_a[nf * 2 + 1] = h23
                # sP write (fp32 P; sg1 forms dS from it).  col is even, so the
                # pair stays inside one 16 B swizzle chunk.
                col = cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane
                i_top = kv_row_g * cutlass.Int32(tile_q) + swizzle_xor(kv_row_g, col, tile_q, 4)
                i_bot = kv_row_g8 * cutlass.Int32(tile_q) + swizzle_xor(kv_row_g8, col, tile_q, 4)
                Pointer(sP.subview(i_top).data_ptr(), dtype=cutlass.Float32).store(p0)
                Pointer(sP.subview(i_top + cutlass.Int32(1)).data_ptr(), dtype=cutlass.Float32).store(p1)
                Pointer(sP.subview(i_bot).data_ptr(), dtype=cutlass.Float32).store(p2)
                Pointer(sP.subview(i_bot + cutlass.Int32(1)).data_ptr(), dtype=cutlass.Float32).store(p3)

        # ---- B1: sP ready ---------------------------------------------------
        nvvm.barrier_cta_sync()

        # ---- sg1: dS = scale·(dP − do_dot_q)·P  → bmm2_a regs + sdSᵀ -------
        if not is_sg0:
            kv_row_g = warp_local * 16 + g_lane
            kv_row_g8 = kv_row_g + 8
            kv_a = kv_base + kv_row_g
            kv_a8 = kv_base + kv_row_g8
            for nf in cutlass.range_constexpr(S_NFRAGS):
                qc0 = q_base + cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane
                qc1 = qc0 + cutlass.Int32(1)
                # Clamp the do_dot read index to < q_bound on the partial last
                # q-tile / short THD seq (rows q >= S_q would read past the LSE).
                # P was masked to 0 for those rows so dS / dBias come out 0.
                qr0 = _clamp_lt(qc0, q_bound) if cutlass.const_expr(GATE_Q) else qc0
                qr1 = _clamp_lt(qc1, q_bound) if cutlass.const_expr(GATE_Q) else qc1
                dd0 = Pointer(DOT_view.data_ptr() + dot_head_base + qr0, dtype=cutlass.Float32).load()
                dd1 = Pointer(DOT_view.data_ptr() + dot_head_base + qr1, dtype=cutlass.Float32).load()
                col = cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane
                swz_top = swizzle_xor(kv_row_g, col, tile_q, 4)
                swz_bot = swizzle_xor(kv_row_g8, col, tile_q, 4)
                a_top = sP.subview(kv_row_g * cutlass.Int32(tile_q) + swz_top)
                a_bot = sP.subview(kv_row_g8 * cutlass.Int32(tile_q) + swz_bot)
                ptop = Pointer(a_top.data_ptr(), dtype=cutlass.Float32).load(count=2)
                pbot = Pointer(a_bot.data_ptr(), dtype=cutlass.Float32).load(count=2)
                p0 = ptop[0]
                p1 = ptop[1]
                p2 = pbot[0]
                p3 = pbot[1]
                off = nf * 4
                # Un-scaled softmax-input gradient = (dP − do_dot)·P.  This IS
                # dBias (bias adds post-scale → dBias = dS').  dS for dQ/dK folds
                # in attn_scale.  (cells: (kv_a,qc0)(kv_a,qc1)(kv_a8,qc0)(kv_a8,qc1))
                db0 = (acc1[off + 0] - dd0) * p0
                db1 = (acc1[off + 1] - dd1) * p1
                db2 = (acc1[off + 2] - dd0) * p2
                db3 = (acc1[off + 3] - dd1) * p3
                if cutlass.const_expr(has_seq_len_q):
                    # An empty dense member has no live delta row to clamp to.
                    # Its physical O/dO/Stats may be NaN; masked P=0 must still
                    # produce dS=0 instead of evaluating NaN * 0.
                    db0 = cutlass.Float32(arith.select((p0 == cutlass.Float32(0.0)).ir_value(), cutlass.Float32(0.0).ir_value(), db0.ir_value()))
                    db1 = cutlass.Float32(arith.select((p1 == cutlass.Float32(0.0)).ir_value(), cutlass.Float32(0.0).ir_value(), db1.ir_value()))
                    db2 = cutlass.Float32(arith.select((p2 == cutlass.Float32(0.0)).ir_value(), cutlass.Float32(0.0).ir_value(), db2.ir_value()))
                    db3 = cutlass.Float32(arith.select((p3 == cutlass.Float32(0.0)).ir_value(), cutlass.Float32(0.0).ir_value(), db3.ir_value()))
                if cutlass.const_expr(has_bias):
                    if grad_col_idx == 0:
                        if cutlass.const_expr(PARTIAL_Q or PARTIAL_KV):
                            # Padded cells have db == 0 (P masked) but their dBias
                            # GMEM slot is OOB ([.,H,SQ,SKV]) → row/col-gate the
                            # atomicAdd so no out-of-bounds write lands.
                            _q0 = qc0 < cutlass.Int32(SQ)
                            _q1 = qc1 < cutlass.Int32(SQ)
                            _k0 = kv_a < cutlass.Int32(SKV)
                            _k8 = kv_a8 < cutlass.Int32(SKV)
                            if _q0 & _k0:
                                _atomic_add_f32(_dbias_ptr + bias_base + cutlass.Int64(qc0) * cutlass.Int64(SKV) + kv_a, db0)
                            if _q1 & _k0:
                                _atomic_add_f32(_dbias_ptr + bias_base + cutlass.Int64(qc1) * cutlass.Int64(SKV) + kv_a, db1)
                            if _q0 & _k8:
                                _atomic_add_f32(_dbias_ptr + bias_base + cutlass.Int64(qc0) * cutlass.Int64(SKV) + kv_a8, db2)
                            if _q1 & _k8:
                                _atomic_add_f32(_dbias_ptr + bias_base + cutlass.Int64(qc1) * cutlass.Int64(SKV) + kv_a8, db3)
                        else:
                            _atomic_add_f32(_dbias_ptr + bias_base + cutlass.Int64(qc0) * cutlass.Int64(SKV) + kv_a, db0)
                            _atomic_add_f32(_dbias_ptr + bias_base + cutlass.Int64(qc1) * cutlass.Int64(SKV) + kv_a, db1)
                            _atomic_add_f32(_dbias_ptr + bias_base + cutlass.Int64(qc0) * cutlass.Int64(SKV) + kv_a8, db2)
                            _atomic_add_f32(_dbias_ptr + bias_base + cutlass.Int64(qc1) * cutlass.Int64(SKV) + kv_a8, db3)
                ds0 = attn_scale * db0
                ds1 = attn_scale * db1
                ds2 = attn_scale * db2
                ds3 = attn_scale * db3
                # BMM2 (dK) A-fragment, in registers (no SMEM round-trip for dS).
                bmm2_a[nf * 2 + 0] = fp32_to_fp16(ds0, ds1, dtype=io_dtype)
                bmm2_a[nf * 2 + 1] = fp32_to_fp16(ds2, ds3, dtype=io_dtype)
                # sdSᵀ [q, kv] — scalar fp16, the ONLY SMEM dS copy (dQ needs the
                # transpose); swizzled per (q, kv) so the dQ ldmatrix is conflict-free.
                q0 = cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane
                q1 = q0 + cutlass.Int32(1)
                Pointer(sdST.subview(q0 * cutlass.Int32(tile_kv) + swizzle_xor(q0, kv_row_g, tile_kv, _ELEM_BYTES)).data_ptr(), dtype=io_dtype).store(
                    ds0.to(io_dtype)
                )
                Pointer(sdST.subview(q1 * cutlass.Int32(tile_kv) + swizzle_xor(q1, kv_row_g, tile_kv, _ELEM_BYTES)).data_ptr(), dtype=io_dtype).store(
                    ds1.to(io_dtype)
                )
                Pointer(sdST.subview(q0 * cutlass.Int32(tile_kv) + swizzle_xor(q0, kv_row_g8, tile_kv, _ELEM_BYTES)).data_ptr(), dtype=io_dtype).store(
                    ds2.to(io_dtype)
                )
                Pointer(sdST.subview(q1 * cutlass.Int32(tile_kv) + swizzle_xor(q1, kv_row_g8, tile_kv, _ELEM_BYTES)).data_ptr(), dtype=io_dtype).store(
                    ds3.to(io_dtype)
                )

        # ---- BMM2: acc_grad += A(=P sg0 / dS sg1, FROM REGS) · Bᵀ.  sg0 → dV=Pᵀ·dO
        #      (B=dO=o_cur, N=d_v); sg1 → dK=dSᵀ·Q (B=Q=q_cur, N=d_qk).  A is bmm2_a
        #      (BMM1 C-frag reused — no SMEM round-trip).  K-reduce = Q_CHUNKS (over
        #      q) for both.  Warp-uniform branch: B + N differ at d_qk != d_v.
        a_bmm2 = [bmm2_a[i] for i in range(S_NFRAGS * 2)]
        if is_sg0:
            for kc in cutlass.range_constexpr(Q_CHUNKS):
                b = load_b_smem_x4(
                    o_cur, k_step=kc, N=GRAD_DV, sB_elems_per_row=cutlass.Int32(d_v), b_trans=True, lane=lane, swizzle=True, col_base=grad_col_idx * GRAD_DV
                )
                mma_step(acc_grad, a_bmm2, b, k_step=kc, M=16, N=GRAD_DV, ab_dtype=io_dtype)
        else:
            for kc in cutlass.range_constexpr(Q_CHUNKS):
                b = load_b_smem_x4(
                    q_cur, k_step=kc, N=GRAD_DQK, sB_elems_per_row=cutlass.Int32(d_qk), b_trans=True, lane=lane, swizzle=True, col_base=grad_col_idx * GRAD_DQK
                )
                mma_step(acc_grad, a_bmm2, b, k_step=kc, M=16, N=GRAD_DQK, ab_dtype=io_dtype)

        # ---- B2: sdS / sdSᵀ ready -------------------------------------------
        nvvm.barrier_cta_sync()

        # 1-stage: reload the NEXT tile into the single slot.  B2 follows every
        # warp's last sQ / sdO read of this iteration (the dV / dK MMAs); the dQ
        # phase reads only sdSᵀ, sK and sDQ, so the load overlaps it.  The next
        # iteration's B0 waits for it.  Guard j+1 < n_iters so the last iter
        # issues no OOB load.
        if cutlass.const_expr(qo_stages == 1 and PARAMS.qo_early_reload):
            if (j + cutlass.Int32(1)) < n_iters:
                if cutlass.const_expr(QO_RELOAD):
                    q_src = (
                        Q_view.data_ptr()
                        + thd_port_origin(ORG, rows[0], batch, cu_q_b) * QK_RS
                        + cutlass.Int64(head) * cutlass.Int64(Q.stride[2])
                        + nxt_qbase * QK_RS
                    )
                else:
                    q_src = Q_view.data_ptr() + bhead_qk + nxt_qbase * QK_RS
                load_tile_2d(
                    sQ,
                    q_src,
                    rows=tile_q,
                    elems_per_row=d_qk,
                    gmem_row_stride_elems=QK_RS,
                    valid_cols=Q.shape[3] if cutlass.const_expr(Q.shape[3] != d_qk) else None,
                    tidx=tidx,
                    num_threads=threads,
                    elems_per_copy=_COPY_ELEMS,
                    elem_bytes=_ELEM_BYTES,
                    swizzle=True,
                    valid_rows=SQ_rt,
                    row_base=nxt_qbase,
                )
                if cutlass.const_expr(QO_RELOAD):
                    do_src = (
                        dO_view.data_ptr()
                        + thd_port_origin(ORG, rows[4], batch, cu_q_b) * V_RS
                        + cutlass.Int64(head) * cutlass.Int64(dO.stride[2])
                        + nxt_qbase * V_RS
                    )
                else:
                    do_src = dO_view.data_ptr() + bhead_v + nxt_qbase * V_RS
                load_tile_2d(
                    sdO,
                    do_src,
                    rows=tile_q,
                    elems_per_row=d_v,
                    gmem_row_stride_elems=V_RS,
                    valid_cols=dO.shape[3] if cutlass.const_expr(dO.shape[3] != d_v) else None,
                    tidx=tidx,
                    num_threads=threads,
                    elems_per_copy=_COPY_ELEMS,
                    elem_bytes=_ELEM_BYTES,
                    swizzle=True,
                    valid_rows=SQ_rt,
                    row_base=nxt_qbase,
                )
                cp_async_commit()

        # ---- dQ += dSᵀ · K  (both sg; sg splits the d-cols, tiled DQ_M_BLOCKS
        #      along q-rows and optionally strip-mined along d-cols).  A = dSᵀ[q,kv]
        #      (ldmatrix per m-block), B = K column slice.
        #      Deterministic relay (acquire): the fp32 dQ atomicAdds of a (seq, head,
        #      q_tile) land in DESCENDING kv_tile order, gated by a per-slot counter.
        #      Every visitor computes the same kv_hi so acquire (== turn) and release
        #      (turn + 1) agree.  When DQ_N_STRIPS > 1 on the direct atomicAdd path,
        #      acquire once before the first strip so every strip writes in order.
        #      Folds out when deterministic=False.
        sem_ptr = None
        relay_turn = cutlass.Int32(0)
        if cutlass.const_expr(deterministic):
            sem_idx = ((batch * cutlass.Int32(H) + head) * grad_dim_splits + grad_col_idx) * sem_q_stride + q_iter
            sem_ptr = Pointer(cutlass.make_array_view(DQ_SEM).data_ptr() + sem_idx, dtype=cutlass.Int32)
            relay_kv_hi = q_tile_kv_hi(
                q_iter,
                seqlen_q=s_q_b if cutlass.const_expr(THD_VARLEN) else q_bound,
                seq_kv_len=s_kv_b if cutlass.const_expr(THD_VARLEN) else eff_skv,
                kv_last=relay_kv_last,
                mask_flags=mask_flags,
                tile_q=tile_q,
                tile_kv=tile_kv,
                bottom_right=bool(causal_bottom_right),
                window_right=right_bound,
            )
            relay_turn = relay_kv_hi - kv_tile
        if cutlass.const_expr(deterministic and DQ_N_STRIPS > 1 and not (dq_smem_coalesce or has_rope)):
            if tidx == cutlass.Int32(0):
                _dq_sem_wait(sem_ptr, relay_turn)
            nvvm.barrier_cta_sync()

        if cutlass.const_expr(DQ_TILE_MAJOR):
            dq_tile_ptr = dQ_view.data_ptr() + (
                ((cutlass.Int64(batch) * cutlass.Int64(H) + cutlass.Int64(head)) * cutlass.Int64(SQ) + cutlass.Int64(q_base)) * cutlass.Int64(d_qk)
                + cutlass.Int64(grad_col_idx * cutlass.Int32(tile_q * GRAD_DQK) + tidx)
            )

        adst_hoisted = None
        # Strip-mined dQ: load the dSᵀ A fragments once, not once per strip.
        if cutlass.const_expr(DQ_N_STRIPS > 1):
            adst_hoisted = [[None] * (DQ_M_BLOCKS * 4) for _ in range(KV_CHUNKS)]
            for kc in cutlass.range_constexpr(KV_CHUNKS):
                hoist_col = kc * 16 + a_col * 8
                for mb in cutlass.range_constexpr(DQ_M_BLOCKS):
                    hoist_row = cutlass.Int32(mb * M_STRIDE) + warp_local * 16 + a_row
                    hoist_v = nvvm.ldmatrix(
                        sdST.subview(hoist_row * cutlass.Int32(tile_kv) + swizzle_xor(hoist_row, hoist_col, tile_kv, _ELEM_BYTES)).data_ptr(),
                        4,
                        nvvm.MMALayout.ROW,
                    )
                    for i in cutlass.range_constexpr(4):
                        adst_hoisted[kc][mb * 4 + i] = hoist_v[i]

        for strip_idx in cutlass.range(DQ_N_STRIPS, unroll=1):
            strip_col_base = sg_d_base + cutlass.Int32(strip_idx) * cutlass.Int32(DQ_STRIP_N)
            for i in cutlass.range_constexpr(DQ_M_BLOCKS * DQ_STRIP_FRAGS * 4):
                dq_acc[i] = cutlass.Float32(0.0)
            if cutlass.const_expr(DQ_N_STRIPS > 1):
                for kc in cutlass.range_constexpr(KV_CHUNKS):
                    bk = load_b_smem_x4(
                        sK, k_step=kc, N=DQ_STRIP_N, sB_elems_per_row=cutlass.Int32(d_qk), b_trans=True, lane=lane, swizzle=True, col_base=strip_col_base
                    )
                    mma_step(dq_acc, adst_hoisted[kc], bk, k_step=0, M=16 * DQ_M_BLOCKS, N=DQ_STRIP_N, ab_dtype=io_dtype)
            else:
                for kc in cutlass.range_constexpr(KV_CHUNKS):
                    adst = [None] * (DQ_M_BLOCKS * 4)
                    adst_col = kc * 16 + a_col * 8
                    for mb in cutlass.range_constexpr(DQ_M_BLOCKS):
                        adst_row = cutlass.Int32(mb * M_STRIDE) + warp_local * 16 + a_row
                        adst_v = nvvm.ldmatrix(
                            sdST.subview(adst_row * cutlass.Int32(tile_kv) + swizzle_xor(adst_row, adst_col, tile_kv, _ELEM_BYTES)).data_ptr(),
                            4,
                            nvvm.MMALayout.ROW,
                        )
                        adst[mb * 4 + 0] = adst_v[0]
                        adst[mb * 4 + 1] = adst_v[1]
                        adst[mb * 4 + 2] = adst_v[2]
                        adst[mb * 4 + 3] = adst_v[3]
                    # Pass the d-col offset as `col_base` (swizzle on the TRUE column)
                    # rather than offsetting sB_base, so any d is valid.
                    bk = load_b_smem_x4(
                        sK, k_step=kc, N=DQ_STRIP_N, sB_elems_per_row=cutlass.Int32(d_qk), b_trans=True, lane=lane, swizzle=True, col_base=strip_col_base
                    )
                    mma_step(dq_acc, adst, bk, k_step=0, M=16 * DQ_M_BLOCKS, N=DQ_STRIP_N, ab_dtype=io_dtype)

            if cutlass.const_expr(DQ_N_STRIPS == 1 and deterministic):
                if tidx == cutlass.Int32(0):
                    _dq_sem_wait(sem_ptr, relay_turn)
                nvvm.barrier_cta_sync()

            if cutlass.const_expr(dq_smem_coalesce or has_rope):
                # Stage the dq_acc C-fragment into sDQ[tile_q, d_qk] as 8 B pairs at
                # the bank-swizzled offsets of _sdq_off.
                for mb in cutlass.range_constexpr(DQ_M_BLOCKS):
                    q_row_g = cutlass.Int32(mb * M_STRIDE) + warp_local * 16 + g_lane
                    q_row_g8 = q_row_g + 8
                    for nf in cutlass.range_constexpr(DQ_STRIP_FRAGS):
                        dq_col = strip_col_base + cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane
                        dq_off = (mb * DQ_STRIP_FRAGS + nf) * 4
                        v_top = cutlass.Vector.from_elements((dq_acc[dq_off + 0], dq_acc[dq_off + 1]), cutlass.Float32)
                        v_bot = cutlass.Vector.from_elements((dq_acc[dq_off + 2], dq_acc[dq_off + 3]), cutlass.Float32)
                        Pointer(sDQ.subview(_sdq_off(q_row_g, dq_col, d_qk)).data_ptr(), dtype=cutlass.Float32).store(v_top, alignment=8)
                        Pointer(sDQ.subview(_sdq_off(q_row_g8, dq_col, d_qk)).data_ptr(), dtype=cutlass.Float32).store(v_bot, alignment=8)
            elif cutlass.const_expr(DQ_TILE_MAJOR):
                # Slot j = (global n-frag * DQ_M_BLOCKS + mb) * 4 + element, independent of the strip width.
                strip_ptr = dq_tile_ptr + strip_idx * cutlass.Int32(DQ_STRIP_FRAGS * DQ_M_BLOCKS * 4 * threads)
                for nf in cutlass.range_constexpr(DQ_STRIP_FRAGS):
                    for mb in cutlass.range_constexpr(DQ_M_BLOCKS):
                        for e in cutlass.range_constexpr(4):
                            _atomic_add_f32(strip_ptr + cutlass.Int32(((nf * DQ_M_BLOCKS + mb) * 4 + e) * threads), dq_acc[(mb * DQ_STRIP_FRAGS + nf) * 4 + e])
            else:
                # DIRECT scattered atomicAdd from the dq_acc C-frag (no sDQ).
                for mb in cutlass.range_constexpr(DQ_M_BLOCKS):
                    q_row_g = cutlass.Int32(mb * M_STRIDE) + warp_local * 16 + g_lane
                    q_row_g8 = q_row_g + 8
                    for nf in cutlass.range_constexpr(DQ_STRIP_FRAGS):
                        dq_col = strip_col_base + cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane
                        dq_off = (mb * DQ_STRIP_FRAGS + nf) * 4
                        for qrow, va, vb in ((q_row_g, dq_acc[dq_off + 0], dq_acc[dq_off + 1]), (q_row_g8, dq_acc[dq_off + 2], dq_acc[dq_off + 3])):
                            g = ((q_row_origin + q_base + qrow) * cutlass.Int32(H) + head) * cutlass.Int32(d_qk) + dq_col
                            if cutlass.const_expr(GATE_Q):
                                if (q_base + qrow) < q_bound:
                                    _atomic_add_f32(dQ_view.data_ptr() + g, va)
                                    _atomic_add_f32(dQ_view.data_ptr() + g + cutlass.Int32(1), vb)
                            else:
                                _atomic_add_f32(dQ_view.data_ptr() + g, va)
                                _atomic_add_f32(dQ_view.data_ptr() + g + cutlass.Int32(1), vb)

        if cutlass.const_expr(dq_smem_coalesce or has_rope):
            nvvm.barrier_cta_sync()  # sDQ fully staged (both sg, all strips)

            # ---- RoPE: un-rotate dQ' in sDQ (R(-pos_q)) before the atomicAdd. --
            if cutlass.const_expr(has_rope):
                _d2 = d_qk // 2
                _npairs = tile_q * _d2
                for u in cutlass.range_constexpr(_npairs // threads):
                    pid = tidx + cutlass.Int32(u * threads)
                    qrow = pid // cutlass.Int32(_d2)
                    i = pid % cutlass.Int32(_d2)
                    _cs = (q_base + qrow).to(cutlass.Int64) * cutlass.Int64(_d2 * 2) + i.to(cutlass.Int64) * cutlass.Int64(2)
                    c = rope_cs_ptr[_cs]
                    s = rope_cs_ptr[_cs + cutlass.Int64(1)]
                    lo_off = _sdq_off(qrow, i, d_qk)
                    hi_off = _sdq_off(qrow, i + cutlass.Int32(_d2), d_qk)
                    lo = sDQ[lo_off]
                    hi = sDQ[hi_off]
                    sDQ[lo_off] = lo * c + hi * s  # un-rotate: sin sign flipped
                    sDQ[hi_off] = hi * c - lo * s
                nvvm.barrier_cta_sync()

            if cutlass.const_expr(deterministic and DQ_N_STRIPS > 1):
                if tidx == cutlass.Int32(0):
                    _dq_sem_wait(sem_ptr, relay_turn)
                nvvm.barrier_cta_sync()

            # Coalesced atomicAdd: thread t owns elements {t, t+threads, ...}; a
            # warp's 32 lanes span 32 consecutive dQ cols -> one 4-sector request.
            # (Keep the lanes column-consecutive: a v4 read-back with 4 atomics
            # per thread strides the lanes 4 apart -> 16 sectors/request and the
            # atomics run ~2x slower overall.)
            for s in cutlass.range_constexpr((tile_q * d_qk) // threads):
                e = cutlass.Int32(s * threads) + tidx
                row = e // cutlass.Int32(d_qk)
                col = e % cutlass.Int32(d_qk)
                gaddr = ((q_row_origin + q_base + row) * cutlass.Int32(H) + head) * cutlass.Int32(d_qk) + col
                val = Pointer(sDQ.subview(_sdq_off(row, col, d_qk)).data_ptr(), dtype=cutlass.Float32).load()
                # Partial last q-tile / short THD seq: skip rows q >= S_q (OOB).
                if cutlass.const_expr(GATE_Q):
                    if (q_base + row) < q_bound:
                        _atomic_add_f32(dQ_view.data_ptr() + gaddr, val)
                else:
                    _atomic_add_f32(dQ_view.data_ptr() + gaddr, val)

        # ---- Deterministic relay (release): the CTA barrier orders all 256
        #      threads' dQ atomicAdds before thread 0 (CTA scope), and the GPU-scope
        #      release store is cumulative over them, so they are visible before
        #      the next kv-tile's acquire returns.  No separate fence: it drains
        #      the adds a second time (dropping it cut deterministic d128 time
        #      ~6-7 %, A100).  Hand the token to the next lower kv-tile. ---------
        if cutlass.const_expr(deterministic):
            nvvm.barrier_cta_sync()
            if tidx == cutlass.Int32(0):
                nvvm.store_ext((relay_turn + cutlass.Int32(1)).ir_value(), sem_ptr, order=nvvm.MemOrder.RELEASE, scope=nvvm.MemScope.GPU)

        # ---- B3: before next Q-iter overwrites the ring stage ---------------
        # 2-stage direct-atomic path only.  On the staged path B2b already follows
        # every warp's last ring-stage read (the dQ MMA precedes the staging), and
        # the next iteration's B0 follows every warp's last sDQ read, so the next
        # prefetch and the next staging are both ordered without a third barrier.
        # The early 1-stage reload is issued after B2, and the next B0 orders sdSᵀ reuse.
        if cutlass.const_expr(not (dq_smem_coalesce or has_rope) and not (qo_stages == 1 and PARAMS.qo_early_reload)):
            nvvm.barrier_cta_sync()
        # 1-stage without the early refill: reload once every warp has passed B3.
        if cutlass.const_expr(qo_stages == 1 and not PARAMS.qo_early_reload):
            if (j + cutlass.Int32(1)) < n_iters:
                if cutlass.const_expr(QO_RELOAD):
                    q_src = (
                        Q_view.data_ptr()
                        + thd_port_origin(ORG, rows[0], batch, cu_q_b) * QK_RS
                        + cutlass.Int64(head) * cutlass.Int64(Q.stride[2])
                        + nxt_qbase * QK_RS
                    )
                else:
                    q_src = Q_view.data_ptr() + bhead_qk + nxt_qbase * QK_RS
                load_tile_2d(
                    sQ,
                    q_src,
                    rows=tile_q,
                    elems_per_row=d_qk,
                    gmem_row_stride_elems=QK_RS,
                    valid_cols=Q.shape[3] if cutlass.const_expr(Q.shape[3] != d_qk) else None,
                    tidx=tidx,
                    num_threads=threads,
                    elems_per_copy=_COPY_ELEMS,
                    elem_bytes=_ELEM_BYTES,
                    swizzle=True,
                    valid_rows=SQ_rt,
                    row_base=nxt_qbase,
                )
                if cutlass.const_expr(QO_RELOAD):
                    do_src = (
                        dO_view.data_ptr()
                        + thd_port_origin(ORG, rows[4], batch, cu_q_b) * V_RS
                        + cutlass.Int64(head) * cutlass.Int64(dO.stride[2])
                        + nxt_qbase * V_RS
                    )
                else:
                    do_src = dO_view.data_ptr() + bhead_v + nxt_qbase * V_RS
                load_tile_2d(
                    sdO,
                    do_src,
                    rows=tile_q,
                    elems_per_row=d_v,
                    gmem_row_stride_elems=V_RS,
                    valid_cols=dO.shape[3] if cutlass.const_expr(dO.shape[3] != d_v) else None,
                    tidx=tidx,
                    num_threads=threads,
                    elems_per_copy=_COPY_ELEMS,
                    elem_bytes=_ELEM_BYTES,
                    swizzle=True,
                    valid_rows=SQ_rt,
                    row_base=nxt_qbase,
                )
                cp_async_commit()
    # Drain the last iter's (clamped/predicated) trailing prefetch.
    cp_async_wait(0)

    # =======================================================================
    # Epilogue — write dV (sg0) / dK (sg1).  CTA owns its KV-tile → no atomics.
    # =======================================================================
    kv_row_g = warp_local * 16 + g_lane
    kv_row_g8 = kv_row_g + 8
    # Partial last kv-tile / short THD seq: gate dV/dK stores so padded rows
    # kv >= S_kv (which hold P·dO / dS·Q of zero-filled K/V = garbage) don't
    # write OOB into the packed/dense grad buffers.  Also covers the THD
    # over-provisioned tiles (kv_base >= s_kv_b → all rows gated, no store).
    # Predicate is nf-invariant (per kv-row).  kv_row_origin = batch*SKV (dense)
    # / cu_k[b] (THD packed).
    if cutlass.const_expr(GATE_KV):
        kv_top_ok = (kv_base + kv_row_g) < kv_bound
        kv_bot_ok = (kv_base + kv_row_g8) < kv_bound
    if is_sg0:
        for nf in cutlass.range_constexpr(GRAD_DV // 8):
            d0 = grad_col_idx * GRAD_DV + cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane
            off = nf * 4
            base_top = DV_BATCH + (cutlass.Int64(kv_base) + cutlass.Int64(kv_row_g)) * DV_RS + cutlass.Int64(head) * cutlass.Int64(dV.stride[2]) + d0
            base_bot = DV_BATCH + (cutlass.Int64(kv_base) + cutlass.Int64(kv_row_g8)) * DV_RS + cutlass.Int64(head) * cutlass.Int64(dV.stride[2]) + d0
            column_live = True
            if cutlass.const_expr(dV.shape[3] != d_v):
                column_live = d0 < cutlass.Int32(dV.shape[3])
            if column_live:
                _vt = fp32_to_fp16(acc_grad[off + 0], acc_grad[off + 1], dtype=io_dtype)
                _vb = fp32_to_fp16(acc_grad[off + 2], acc_grad[off + 3], dtype=io_dtype)
                if cutlass.const_expr(GATE_KV):
                    if kv_top_ok:
                        Pointer((dV_view.data_ptr() + base_top), dtype=cutlass.Int32).store(_vt, alignment=4)
                    if kv_bot_ok:
                        Pointer((dV_view.data_ptr() + base_bot), dtype=cutlass.Int32).store(_vb, alignment=4)
                else:
                    Pointer((dV_view.data_ptr() + base_top), dtype=cutlass.Int32).store(_vt, alignment=4)
                    Pointer((dV_view.data_ptr() + base_bot), dtype=cutlass.Int32).store(_vb, alignment=4)
    else:
        # ---- RoPE: un-rotate dK' (R(-pos_kv)) IN-FRAGMENT before the store.
        #      Col i (<d2, n-frag nf<n_frags/2) pairs with col i+d2 (n-frag
        #      nf+n_frags/2) — both in this lane's acc_grad.  Un-rotation = the
        #      forward rotate with sin negated; cos/sin at (kv pos, i). ---------
        if cutlass.const_expr(has_rope):
            _d2 = d_qk // 2
            _half = d_qk // 16  # n_frags // 2
            for nf in cutlass.range_constexpr(_half):
                off = nf * 4
                off_hi = (nf + _half) * 4
                d0 = cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane  # rope angle index i (<d2)
                for ridx, krow in ((0, kv_row_g), (2, kv_row_g8)):
                    pos = (kv_base + krow).to(cutlass.Int64)
                    cs0 = pos * cutlass.Int64(_d2 * 2) + d0.to(cutlass.Int64) * cutlass.Int64(2)
                    c0 = rope_cs_ptr[cs0]
                    s0 = rope_cs_ptr[cs0 + cutlass.Int64(1)]
                    cs1 = cs0 + cutlass.Int64(2)
                    c1 = rope_cs_ptr[cs1]
                    s1 = rope_cs_ptr[cs1 + cutlass.Int64(1)]
                    lo0 = acc_grad[off + ridx]
                    hi0 = acc_grad[off_hi + ridx]
                    lo1 = acc_grad[off + ridx + 1]
                    hi1 = acc_grad[off_hi + ridx + 1]
                    acc_grad[off + ridx] = lo0 * c0 + hi0 * s0
                    acc_grad[off_hi + ridx] = hi0 * c0 - lo0 * s0
                    acc_grad[off + ridx + 1] = lo1 * c1 + hi1 * s1
                    acc_grad[off_hi + ridx + 1] = hi1 * c1 - lo1 * s1
        for nf in cutlass.range_constexpr(GRAD_DQK // 8):
            d0 = grad_col_idx * GRAD_DQK + cutlass.Int32(nf * 8) + cutlass.Int32(2) * p_lane
            off = nf * 4
            base_top = DK_BATCH + (cutlass.Int64(kv_base) + cutlass.Int64(kv_row_g)) * DK_RS + cutlass.Int64(head) * cutlass.Int64(dK.stride[2]) + d0
            base_bot = DK_BATCH + (cutlass.Int64(kv_base) + cutlass.Int64(kv_row_g8)) * DK_RS + cutlass.Int64(head) * cutlass.Int64(dK.stride[2]) + d0
            column_live = True
            if cutlass.const_expr(dK.shape[3] != d_qk):
                column_live = d0 < cutlass.Int32(dK.shape[3])
            if column_live:
                _kt = fp32_to_fp16(acc_grad[off + 0], acc_grad[off + 1], dtype=io_dtype)
                _kb = fp32_to_fp16(acc_grad[off + 2], acc_grad[off + 3], dtype=io_dtype)
                if cutlass.const_expr(GATE_KV):
                    if kv_top_ok:
                        Pointer((dK_view.data_ptr() + base_top), dtype=cutlass.Int32).store(_kt, alignment=4)
                    if kv_bot_ok:
                        Pointer((dK_view.data_ptr() + base_bot), dtype=cutlass.Int32).store(_kb, alignment=4)
                else:
                    Pointer((dK_view.data_ptr() + base_top), dtype=cutlass.Int32).store(_kt, alignment=4)
                    Pointer((dK_view.data_ptr() + base_bot), dtype=cutlass.Int32).store(_kb, alignment=4)


_bprop_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _sdq_off(row, col, d_qk: cutlass.Constexpr[int]):
    """Element offset of (row, col) in the fp32 ``sDQ`` staging tile.

    The dQ C-fragment store is 8 rows x 4 column-pairs (one 8 B ``v2`` store
    each) per warp instruction.  With a row stride of d_qk fp32 -- a multiple
    of 32 words -- every row lands in the same banks: 8-way conflict, ~2k SMEM
    cycles per Q-iter against ~2.5k cycles of MMA.  XOR bits 3-4 of the column
    with ``row & 3`` so each half-warp's 16 pairs cover all 32 banks (a 64-bit
    access is serviced per half-warp).  The row-major read-back (32 consecutive
    columns per warp) becomes a permutation of one 32-word block, so it stays
    conflict-free too.  Requires d_qk % 32 == 0 (the XOR never leaves the
    aligned 32-column block); other head dims keep the plain layout.
    """
    if cutlass.const_expr(d_qk % 32 == 0):
        swz = (row & cutlass.Int32(3)) << 3
        return row * cutlass.Int32(d_qk) + (col ^ swz)
    else:
        return row * cutlass.Int32(d_qk) + col


@cute.jit
def _dq_sem_wait(sem_ptr, target):
    """Spin (acquire) on an int32 GMEM semaphore until it reads ``target``.

    The FlashAttention-2 deterministic-dQ relay: every kv-tile CTA adds its dQ
    contribution to a (seq,head,q_tile) slot in strict descending ``kv_tile``
    order, gated by this counter.  ``sem_ptr`` is a ``Pointer(Int32)`` to the slot.
    The deterministic grid decodes ``kv_tile = gridDim.x - 1 - blockIdx.x``, so the
    awaited predecessor is strictly lower-blockIdx (scheduled first) →
    deadlock-free."""
    cur = cute.arch.atomic_add(sem_ptr, cutlass.Int32(0), sem="acquire", scope="gpu")
    wl = cutlass.while_generate([cur], lambda c: c != target)
    with wl as [c]:
        c = cute.arch.atomic_add(sem_ptr, cutlass.Int32(0), sem="acquire", scope="gpu")
        cutlass.yield_out([c])


# ===========================================================================
# do_dot prologue: delta[b,h,q] = sum_d O[b,q,h,d] * dO[b,q,h,d]  (raw, f32).
# One WARP per (b,h,q) row: the 32 lanes stride the contiguous D vector
# (lane l reads d = l, l+32, …) so the GMEM reads are coalesced, then a
# butterfly shfl reduces the per-lane partials.  (The old 1-thread-per-row
# form was uncoalesced — adjacent threads read rows d_v apart → ~10% BW SOL.)
# ===========================================================================
_DODOT_WARPS = 8  # warps per block (8 rows/block at 256 threads)


@cute.kernel
def _do_dot_kernel(
    O: cute.Tensor,  # [B, SQ, H, D_V] io_dtype (BSHD)
    dO: cute.Tensor,  # [B, SQ, H, D_V] io_dtype
    DELTA: cute.Tensor,  # [B, H, SQ] fp32 (output, = bprop "do_dot")
    d_v: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    n_rows: cutlass.Int32,  # B * H * SQ
):
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp = tidx // 32
    lane = tidx % 32
    row = bx * cutlass.Int32(_DODOT_WARPS) + warp
    if row < n_rows:
        SQ = O.shape[1]
        H = O.shape[2]
        HSQ = cutlass.Int32(H) * cutlass.Int32(SQ)
        b = row // HSQ
        r = row % HSQ
        h = r // cutlass.Int32(SQ)
        q = r % cutlass.Int32(SQ)
        o_base = cutlass.Int64(b) * cutlass.Int64(O.stride[0]) + cutlass.Int64(q) * cutlass.Int64(O.stride[1]) + cutlass.Int64(h) * cutlass.Int64(O.stride[2])
        do_base = (
            cutlass.Int64(b) * cutlass.Int64(dO.stride[0]) + cutlass.Int64(q) * cutlass.Int64(dO.stride[1]) + cutlass.Int64(h) * cutlass.Int64(dO.stride[2])
        )
        Ob = cutlass.make_array_view(O).data_ptr()
        dOb = cutlass.make_array_view(dO).data_ptr()
        acc = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr((d_v + 31) // 32):
            col = lane + cutlass.Int32(k * 32)  # coalesced across lanes
            column_live = True
            if cutlass.const_expr(d_v % 32):
                column_live = col < cutlass.Int32(d_v)
            if column_live:
                o = Pointer(Ob + o_base + col, dtype=io_dtype).load()
                d = Pointer(dOb + do_base + col, dtype=io_dtype).load()
                acc = acc + o.to(cutlass.Float32) * d.to(cutlass.Float32)
        # Warp butterfly reduce → all lanes hold the row sum; lane 0 stores.
        for off in cutlass.range_constexpr(5):
            acc = acc + nvvm.shfl_sync(0xFFFFFFFF, acc, 1 << (4 - off), 0x1F, nvvm.Shfl.BFLY)
        if lane == cutlass.Int32(0):
            Pointer(cutlass.make_array_view(DELTA).data_ptr() + row, dtype=cutlass.Float32).store(acc)


_do_dot_kernel.set_name_prefix("cudnn")


# THD with caller origins: one block per (sequence, row) of the envelope, warps
# over heads.  Reads O / dO at their ports' origins plus the row and writes the
# internal packed DELTA[1, H, T] at cu_q[b] + row.
@cute.kernel
def _do_dot_thd_kernel(
    O: cute.Tensor,  # noqa: E741  [1, T_cap, H, D_V] io_dtype (the caller's packed O)
    dO: cute.Tensor,  # [1, T_cap, H, D_V] io_dtype
    DELTA: cute.Tensor,  # [1, H, T_cap] fp32 (internal, rows at cu_q)
    CU_Q: cute.Tensor,  # [n_seq + 1] int32
    ORG: cute.Tensor,  # Int64 [rows, n_seq]
    d_v: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    row_o: cutlass.Constexpr[int],
    row_do: cutlass.Constexpr[int],
    max_sq: cutlass.Int32,
):
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp = tidx // 32
    lane = tidx % 32
    b = bx // max_sq
    r = bx % max_sq
    cu_p = cutlass.make_array_view(CU_Q).data_ptr()
    cu_b = Pointer(cu_p + b, dtype=cutlass.Int32).load()
    if r < Pointer(cu_p + b + cutlass.Int32(1), dtype=cutlass.Int32).load() - cu_b:
        H = cutlass.Int32(O.shape[2])
        T = cutlass.Int64(DELTA.shape[2])
        o_row = (thd_port_origin(ORG, row_o, b, cu_b) + cutlass.Int64(r)) * cutlass.Int64(O.stride[1])
        do_row = (thd_port_origin(ORG, row_do, b, cu_b) + cutlass.Int64(r)) * cutlass.Int64(dO.stride[1])
        t = cutlass.Int64(cu_b) + cutlass.Int64(r)
        Ob = cutlass.make_array_view(O).data_ptr()
        dOb = cutlass.make_array_view(dO).data_ptr()
        for h in cutlass.range(warp, H, _DODOT_WARPS, unroll=1):
            o_base = o_row + cutlass.Int64(h) * cutlass.Int64(O.stride[2])
            do_base = do_row + cutlass.Int64(h) * cutlass.Int64(dO.stride[2])
            acc = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr((d_v + 31) // 32):
                col = lane + cutlass.Int32(k * 32)
                column_live = True
                if cutlass.const_expr(d_v % 32):
                    column_live = col < cutlass.Int32(d_v)
                if column_live:
                    o = Pointer(Ob + o_base + col, dtype=io_dtype).load()
                    d = Pointer(dOb + do_base + col, dtype=io_dtype).load()
                    acc = acc + o.to(cutlass.Float32) * d.to(cutlass.Float32)
            for off in cutlass.range_constexpr(5):
                acc = acc + nvvm.shfl_sync(0xFFFFFFFF, acc, 1 << (4 - off), 0x1F, nvvm.Shfl.BFLY)
            if lane == cutlass.Int32(0):
                Pointer(cutlass.make_array_view(DELTA).data_ptr() + cutlass.Int64(h) * T + t, dtype=cutlass.Float32).store(acc)


_do_dot_thd_kernel.set_name_prefix("cudnn")


# ===========================================================================
# Attention-sink gradient: dSink_h = -Σ_{b,q} exp(sink_h - lse[b,h,q]) *
# do_dot[b,h,q].  Standalone (dQ/dK/dV are already sink-correct from the
# sink-aware LSE — no main-kernel change).  One warp per (b,h) row; lanes
# stride q; warp-reduce; lane 0 atomicAdds -acc into dSink[h] (sums over b).
# ===========================================================================
@cute.kernel
def _dsink_kernel(
    LSE: cute.Tensor,  # dense [B, H, SQ] fp32 (sink-aware, natural-log); THD packed [1, H, T_q]
    DO_DOT: cute.Tensor,  # same shape, packed
    SINKS: cute.Tensor,  # [H] fp32 (natural-log sink logits)
    DSINK: cute.Tensor,  # [H] fp32 (atomicAdd target; zero-init)
    CU_Q: Optional[cute.Tensor],  # THD: [n_seq + 1] int32 cumulative q seqlens; dense: 1-elem dummy
    ORG: Optional[cute.Tensor],  # THD: Int64 caller-buffer origins; None otherwise
    thd: cutlass.Constexpr[bool],
    lse_token_major: cutlass.Constexpr[bool],  # THD Stats packing (see _bprop_kernel's LSE_TOKEN_MAJOR)
    row_stats: cutlass.Constexpr[int],  # ORG row of the Stats port (-1 = compact cu)
    n_rows: cutlass.Int32,  # (B or n_seq) * H
):
    """dSink[h] = -sum_rows exp(sink[h] - LSE) * (dO . O), one warp per (batch|sequence, head)
    row.  Dense rows span ``SQ``; THD rows span ``[cu_q[b], cu_q[b+1])`` of the packed
    ``[1, H, T_q]`` buffers with a runtime trip count.  ``-inf`` LSE rows contribute 0.
    """
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp = tidx // 32
    lane = tidx % 32
    row = bx * cutlass.Int32(_DODOT_WARPS) + warp  # = (batch | seq) * H + h
    if row < n_rows:
        H = SINKS.shape[0]
        h = row % cutlass.Int32(H)
        b = row // cutlass.Int32(H)
        sink_h = Pointer(cutlass.make_array_view(SINKS).data_ptr() + h, dtype=cutlass.Float32).load()
        SQ = cutlass.Int32(DO_DOT.shape[2])  # dense SQ, or the packed total T_q (dynamic)
        # One warp per (batch | sequence, head) row: under THD the row covers the
        # sequence's tokens [cu_q[b], cu_q[b+1]) of the packed [1, H, T_q]
        # buffers (head stride T_q), so gap tokens are never read.  LSE is
        # stride-aware on the dense path; do_dot is an internal packed buffer.
        if cutlass.const_expr(thd):
            cu_p = cutlass.make_array_view(CU_Q).data_ptr()
            q_lo = Pointer(cu_p + b, dtype=cutlass.Int32).load()
            n_q = Pointer(cu_p + b + cutlass.Int32(1), dtype=cutlass.Int32).load() - q_lo
            base = cutlass.Int64(h) * cutlass.Int64(SQ) + cutlass.Int64(q_lo)
            lse_lo = thd_port_origin(ORG, row_stats, b, q_lo)
            if cutlass.const_expr(lse_token_major):
                # (T, H) packing: token stride is the fake's leading stride.
                lse_base = lse_lo * cutlass.Int64(LSE.stride[0]) + cutlass.Int64(h) * cutlass.Int64(LSE.stride[1])
                lse_step = cutlass.Int64(LSE.stride[0])
            else:
                lse_base = cutlass.Int64(h) * cutlass.Int64(LSE.stride[1]) + lse_lo * cutlass.Int64(LSE.stride[2])
                lse_step = cutlass.Int64(LSE.stride[2])
        else:
            n_q = SQ
            base = cutlass.Int64(row) * cutlass.Int64(SQ)
            lse_base = cutlass.Int64(b) * cutlass.Int64(LSE.stride[0]) + cutlass.Int64(h) * cutlass.Int64(LSE.stride[1])
            lse_step = cutlass.Int64(LSE.stride[2])
        lse_p = cutlass.make_array_view(LSE).data_ptr()
        dot_p = cutlass.make_array_view(DO_DOT).data_ptr()
        acc = cutlass.Float32(0.0)
        n_chunks = (n_q + cutlass.Int32(31)) // cutlass.Int32(32)
        for kk in cutlass.range(n_chunks, unroll=1):
            q = lane + kk * cutlass.Int32(32)
            if q < n_q:
                lse_q = Pointer(lse_p + lse_base + cutlass.Int64(q) * lse_step, dtype=cutlass.Float32).load()
                dd_q = Pointer(dot_p + base + cutlass.Int64(q), dtype=cutlass.Float32).load()
                # Padded / fully-masked q-rows have LSE = -inf (forward writes -inf
                # for an empty softmax denom).  exp2((sink - (-inf))·log2e) = +inf →
                # NaN dSink.  Those rows don't exist (or attend nothing) → contribute
                # 0.  Select the term to 0 when LSE is non-finite.
                term = cute.math.exp2((sink_h - lse_q) * cutlass.Float32(_LOG2E), fastmath=True) * dd_q
                acc = acc + cutlass.Float32(arith.select((lse_q > cutlass.Float32(-3.0e38)).ir_value(), term.ir_value(), cutlass.Float32(0.0).ir_value()))
        for off in cutlass.range_constexpr(5):
            acc = acc + nvvm.shfl_sync(0xFFFFFFFF, acc, 1 << (4 - off), 0x1F, nvvm.Shfl.BFLY)
        if lane == cutlass.Int32(0):
            _atomic_add_f32(cutlass.make_array_view(DSINK).data_ptr() + h, -acc)


_dsink_kernel.set_name_prefix("cudnn")


# ===========================================================================
# dQ_acc (fp32) → dQ (io_dtype) cast kernel.
# ===========================================================================
@cute.kernel
def _cast_kernel(
    dQ_acc: cute.Tensor,  # [B, SQ, H, D_QK] fp32
    dQ_out: cute.Tensor,  # [B, SQ, H, D_QK] io_dtype
    io_dtype: cutlass.Constexpr,
    n_vecs: cutlass.Int32,  # total / 2  (each thread casts a half2)
):
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    gid = bx * cutlass.Int32(256) + tidx
    if gid < n_vecs:
        src = cutlass.make_array_view(dQ_acc).data_ptr()
        dst = cutlass.make_array_view(dQ_out).data_ptr()
        d = dQ_out.shape[3]
        hq = dQ_out.shape[2]
        sq = dQ_out.shape[1]
        pair = cutlass.Int64(gid) * cutlass.Int64(2)
        col = pair % d
        head = (pair // d) % hq
        row = (pair // (d * hq)) % sq
        batch = pair // (d * hq * sq)
        out_off = batch * cutlass.Int64(dQ_out.stride[0]) + row * cutlass.Int64(dQ_out.stride[1]) + head * cutlass.Int64(dQ_out.stride[2]) + col
        in_off = batch * cutlass.Int64(dQ_acc.stride[0]) + row * cutlass.Int64(dQ_acc.stride[1]) + head * cutlass.Int64(dQ_acc.stride[2]) + col
        v = Pointer(src + in_off, dtype=cutlass.Float32).load(count=2)
        Pointer(dst + out_off, dtype=cutlass.Int32).store(fp32_to_fp16(v[0], v[1], dtype=io_dtype), alignment=4)


_cast_kernel.set_name_prefix("cudnn")


@cute.kernel
def _unpermute_dq_kernel(
    dQ_acc: cute.Tensor,  # tile-major fp32 scratch, see dq_acc_tile_major
    dQ_out: cute.Tensor,  # [B, SQ, H, D_QK] io_dtype
    io_dtype: cutlass.Constexpr,
    d_qk: cutlass.Constexpr[int],
    tile_q: cutlass.Constexpr[int],
    warps_per_sg: cutlass.Constexpr[int],
    grad_dim_splits: cutlass.Constexpr[int],
):
    # One CTA per (q-tile, column split, head, batch), with the main kernel's thread count:
    # thread tidx reads back exactly the slots it wrote there, coalesced.
    GRAD_DQK = d_qk // grad_dim_splits
    DQ_N = GRAD_DQK // 2
    M_STRIDE = warps_per_sg * 16
    DQ_M_BLOCKS = tile_q // M_STRIDE
    threads = 2 * warps_per_sg * 32
    bx, head, batch = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    q_tile = bx // grad_dim_splits
    grad_col_idx = bx % grad_dim_splits
    SQ = dQ_out.shape[1]
    H = dQ_out.shape[2]
    warp_idx = tidx // 32
    lane = tidx % 32
    sg_id = warp_idx // warps_per_sg
    warp_local = warp_idx % warps_per_sg
    src = cutlass.make_array_view(dQ_acc).data_ptr() + (
        ((cutlass.Int64(batch) * cutlass.Int64(H) + cutlass.Int64(head)) * cutlass.Int64(SQ) + cutlass.Int64(q_tile * cutlass.Int32(tile_q)))
        * cutlass.Int64(d_qk)
        + cutlass.Int64(grad_col_idx * cutlass.Int32(tile_q * GRAD_DQK) + tidx)
    )
    dst = cutlass.make_array_view(dQ_out).data_ptr()
    col0 = grad_col_idx * cutlass.Int32(GRAD_DQK) + sg_id * cutlass.Int32(DQ_N) + cutlass.Int32(2) * (lane % 4)
    for mb in cutlass.range_constexpr(DQ_M_BLOCKS):
        row = q_tile * cutlass.Int32(tile_q) + cutlass.Int32(mb * M_STRIDE) + warp_local * 16 + lane // 4
        out_t = (
            cutlass.Int64(batch) * cutlass.Int64(dQ_out.stride[0])
            + cutlass.Int64(row) * cutlass.Int64(dQ_out.stride[1])
            + cutlass.Int64(head) * cutlass.Int64(dQ_out.stride[2])
        )
        out_b = out_t + cutlass.Int64(8) * cutlass.Int64(dQ_out.stride[1])
        for nf in cutlass.range_constexpr(DQ_N // 8):
            j = (nf * DQ_M_BLOCKS + mb) * 4
            v = [Pointer(src + cutlass.Int32((j + e) * threads), dtype=cutlass.Float32).load() for e in range(4)]
            col = col0 + cutlass.Int32(nf * 8)
            # d_qk is the flavor envelope; the caller's head dim may be narrower.
            if col < cutlass.Int32(dQ_out.shape[3]):
                Pointer(dst + out_t + col, dtype=cutlass.Int32).store(fp32_to_fp16(v[0], v[1], dtype=io_dtype), alignment=4)
                Pointer(dst + out_b + col, dtype=cutlass.Int32).store(fp32_to_fp16(v[2], v[3], dtype=io_dtype), alignment=4)


_unpermute_dq_kernel.set_name_prefix("cudnn")


# THD variant: the dQ cast writes the CALLER's packed dQ directly -- only the
# rows below the packed total cu_q[n_seq] (a device value; the rows past it are
# the caller's capacity tail and must stay as the caller left them), at the
# caller's head dim d_out (<= the flavor envelope fd the accumulator carries)
# and the caller's token stride (the fake's; a gap column is never written).
# One thread per (row, head, column pair).
@cute.kernel
def _cast_thd_kernel(
    dQ_acc: cute.Tensor,  # [1, T_cap, H, fd] fp32
    dQ_out: cute.Tensor,  # [1, T_cap, H, d_out] io_dtype (the caller's packed dQ)
    CU_Q: Optional[cute.Tensor],  # [n_seq + 1] int32
    io_dtype: cutlass.Constexpr,
    H: cutlass.Constexpr[int],
    fd: cutlass.Constexpr[int],
    d_out: cutlass.Constexpr[int],
    n_seq: cutlass.Int32,
    n_pairs: cutlass.Int32,  # T_cap * H * d_out / 2
):
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    gid = bx * cutlass.Int32(256) + tidx
    if gid < n_pairs:
        per_row = cutlass.Int32(H * (d_out // 2))
        row = gid // per_row
        r = gid % per_row
        h = r // cutlass.Int32(d_out // 2)
        c = (r % cutlass.Int32(d_out // 2)) * cutlass.Int32(2)
        t_live = Pointer(cutlass.make_array_view(CU_Q).data_ptr() + n_seq, dtype=cutlass.Int32).load()
        if row < t_live:
            src = cutlass.make_array_view(dQ_acc).data_ptr() + (cutlass.Int64(row) * cutlass.Int64(H) + cutlass.Int64(h)) * cutlass.Int64(fd) + c
            # The caller's dQ at ITS token stride (compact folds to H*d_out).
            dst = (
                cutlass.make_array_view(dQ_out).data_ptr()
                + cutlass.Int64(row) * cutlass.Int64(dQ_out.stride[1])
                + cutlass.Int64(h) * cutlass.Int64(dQ_out.stride[2])
                + c
            )
            v = Pointer(src, dtype=cutlass.Float32).load(count=2)
            Pointer(dst, dtype=cutlass.Int32).store(fp32_to_fp16(v[0], v[1], dtype=io_dtype), alignment=4)


_cast_thd_kernel.set_name_prefix("cudnn")


# ===========================================================================
# GQA dK/dV head reduction: sum the per-query-head workspace over each
# query-head group → [B, SKV, Hk, d].  IN[B,SKV,H,d] (io_dtype) → OUT[B,SKV,Hk,d].
# One thread per OUT element; fp32 accumulate over the `ratio` group heads
# (spaced `d` apart in the [.,.,H,d] layout).
# ===========================================================================
@cute.kernel
def _dkv_reduce_kernel(
    IN: cute.Tensor,  # [B, SKV, H, d] io_dtype (per-query-head dK/dV)
    OUT: cute.Tensor,  # [B, SKV, Hk, d] io_dtype (reduced)
    d: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    Hk: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    n_out: cutlass.Int32,  # B * SKV * Hk * d
):
    ratio = H // Hk
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    e = bx * cutlass.Int32(256) + tidx
    if e < n_out:
        di = e % cutlass.Int32(d)
        rest = e // cutlass.Int32(d)
        hk = rest % cutlass.Int32(Hk)
        rest2 = rest // cutlass.Int32(Hk)  # = b*SKV + s
        b = rest2 // cutlass.Int32(OUT.shape[1])
        row = rest2 % cutlass.Int32(OUT.shape[1])
        in_base = (
            cutlass.Int64(b) * cutlass.Int64(IN.stride[0])
            + cutlass.Int64(row) * cutlass.Int64(IN.stride[1])
            + cutlass.Int64(hk) * cutlass.Int64(ratio) * cutlass.Int64(IN.stride[2])
            + di
        )
        out_off = (
            cutlass.Int64(b) * cutlass.Int64(OUT.stride[0])
            + cutlass.Int64(row) * cutlass.Int64(OUT.stride[1])
            + cutlass.Int64(hk) * cutlass.Int64(OUT.stride[2])
            + di
        )
        src = cutlass.make_array_view(IN).data_ptr()
        acc = cutlass.Float32(0.0)
        for g in cutlass.range_constexpr(ratio):
            acc = acc + Pointer(src + in_base + cutlass.Int64(g) * cutlass.Int64(IN.stride[2]), dtype=io_dtype).load().to(cutlass.Float32)
        Pointer(cutlass.make_array_view(OUT).data_ptr() + out_off, dtype=io_dtype).store(acc.to(io_dtype))


_dkv_reduce_kernel.set_name_prefix("cudnn")


# THD variant: folds the per-query-head partials IN[1, T_cap, H, d_in] onto the
# CALLER's packed dK / dV OUT[1, T_cap, Hk, d_out] -- ratio H // Hk (1 = a plain
# copy, the padded-head-dim MHA case), rows below the packed total cu_k[n_seq]
# only, at the caller's head dim d_out (<= d_in, the flavor envelope).
@cute.kernel
def _dkv_reduce_thd_kernel(
    IN: cute.Tensor,  # [1, T_cap, H, d_in] io_dtype (per-query-head dK/dV)
    OUT: cute.Tensor,  # [1, T_cap, Hk, d_out] io_dtype (the caller's packed dK/dV)
    CU_K: Optional[cute.Tensor],  # [n_seq + 1] int32
    d_in: cutlass.Constexpr[int],
    d_out: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    Hk: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    n_seq: cutlass.Int32,
    n_out: cutlass.Int32,  # T_cap * Hk * d_out
):
    ratio = H // Hk
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    e = bx * cutlass.Int32(256) + tidx
    if e < n_out:
        di = e % cutlass.Int32(d_out)
        rest = e // cutlass.Int32(d_out)
        hk = rest % cutlass.Int32(Hk)
        row = rest // cutlass.Int32(Hk)
        t_live = Pointer(cutlass.make_array_view(CU_K).data_ptr() + n_seq, dtype=cutlass.Int32).load()
        if row < t_live:
            in_base = (cutlass.Int64(row) * cutlass.Int64(H) + cutlass.Int64(hk) * cutlass.Int64(ratio)) * cutlass.Int64(d_in) + di
            src = cutlass.make_array_view(IN).data_ptr()
            acc = cutlass.Float32(0.0)
            for g in cutlass.range_constexpr(ratio):
                acc = acc + Pointer(src + in_base + cutlass.Int32(g * d_in), dtype=io_dtype).load().to(cutlass.Float32)
            # The caller's dK/dV at ITS token stride (compact folds to Hk*d_out).
            out_off = cutlass.Int64(row) * cutlass.Int64(OUT.stride[1]) + cutlass.Int64(hk) * cutlass.Int64(OUT.stride[2]) + di
            Pointer(cutlass.make_array_view(OUT).data_ptr() + out_off, dtype=io_dtype).store(acc.to(io_dtype))


_dkv_reduce_thd_kernel.set_name_prefix("cudnn")


# THD with caller origins: one block per (sequence, row) of the envelope.  The
# block loads its sequence's prefix and origin once; blocks past the sequence's
# length exit at once.  Reads the internal compact row cu[b] + r, writes the
# caller's row origin + r; gap rows are never written.
@cute.kernel
def _cast_thd_org_kernel(
    dQ_acc: cute.Tensor,  # [1, T_cap, H, fd] fp32 (internal, rows at cu_q)
    dQ_out: cute.Tensor,  # [1, T_cap, H, d_out] io_dtype (the caller's dQ)
    CU_Q: cute.Tensor,
    ORG: cute.Tensor,
    io_dtype: cutlass.Constexpr,
    H: cutlass.Constexpr[int],
    fd: cutlass.Constexpr[int],
    d_out: cutlass.Constexpr[int],
    row_dq: cutlass.Constexpr[int],
    max_sq: cutlass.Int32,
):
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    b = bx // max_sq
    r = bx % max_sq
    cu_p = cutlass.make_array_view(CU_Q).data_ptr()
    cu_b = Pointer(cu_p + b, dtype=cutlass.Int32).load()
    if r < Pointer(cu_p + b + cutlass.Int32(1), dtype=cutlass.Int32).load() - cu_b:
        src_row = (cutlass.Int64(cu_b) + cutlass.Int64(r)) * cutlass.Int64(H)
        dst_row = (thd_port_origin(ORG, row_dq, b, cu_b) + cutlass.Int64(r)) * cutlass.Int64(dQ_out.stride[1])
        src_p = cutlass.make_array_view(dQ_acc).data_ptr()
        dst_p = cutlass.make_array_view(dQ_out).data_ptr()
        for pr in cutlass.range(tidx, H * (d_out // 2), 256, unroll=1):
            h = pr // cutlass.Int32(d_out // 2)
            c = (pr % cutlass.Int32(d_out // 2)) * cutlass.Int32(2)
            v = Pointer(src_p + (src_row + cutlass.Int64(h)) * cutlass.Int64(fd) + c, dtype=cutlass.Float32).load(count=2)
            dst = dst_p + dst_row + cutlass.Int64(h) * cutlass.Int64(dQ_out.stride[2]) + c
            Pointer(dst, dtype=cutlass.Int32).store(fp32_to_fp16(v[0], v[1], dtype=io_dtype), alignment=4)


_cast_thd_org_kernel.set_name_prefix("cudnn")


@cute.kernel
def _dkv_reduce_thd_org_kernel(
    IN: cute.Tensor,  # [1, T_cap, H, d_in] io_dtype (per-query-head partials, rows at cu_k)
    OUT: cute.Tensor,  # [1, T_cap, Hk, d_out] io_dtype (the caller's dK / dV)
    CU_K: cute.Tensor,
    ORG: cute.Tensor,
    d_in: cutlass.Constexpr[int],
    d_out: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    Hk: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    row_out: cutlass.Constexpr[int],
    max_skv: cutlass.Int32,
):
    ratio = H // Hk
    bx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    b = bx // max_skv
    r = bx % max_skv
    cu_p = cutlass.make_array_view(CU_K).data_ptr()
    cu_b = Pointer(cu_p + b, dtype=cutlass.Int32).load()
    if r < Pointer(cu_p + b + cutlass.Int32(1), dtype=cutlass.Int32).load() - cu_b:
        in_row = (cutlass.Int64(cu_b) + cutlass.Int64(r)) * cutlass.Int64(H)
        out_row = (thd_port_origin(ORG, row_out, b, cu_b) + cutlass.Int64(r)) * cutlass.Int64(OUT.stride[1])
        src = cutlass.make_array_view(IN).data_ptr()
        for e in cutlass.range(tidx, Hk * d_out, 256, unroll=1):
            di = e % cutlass.Int32(d_out)
            hk = e // cutlass.Int32(d_out)
            in_base = (in_row + cutlass.Int64(hk) * cutlass.Int64(ratio)) * cutlass.Int64(d_in) + di
            acc = cutlass.Float32(0.0)
            for g in cutlass.range_constexpr(ratio):
                acc = acc + Pointer(src + in_base + cutlass.Int32(g * d_in), dtype=io_dtype).load().to(cutlass.Float32)
            out_off = out_row + cutlass.Int64(hk) * cutlass.Int64(OUT.stride[2]) + di
            Pointer(cutlass.make_array_view(OUT).data_ptr() + out_off, dtype=io_dtype).store(acc.to(io_dtype))


_dkv_reduce_thd_org_kernel.set_name_prefix("cudnn")


# ===========================================================================
# Hosts.
# ===========================================================================
@cute.jit
def _bprop_host(
    Q: cute.Tensor,
    K: cute.Tensor,
    V: cute.Tensor,
    dO: cute.Tensor,
    dQ_acc: cute.Tensor,
    dK: cute.Tensor,
    dV: cute.Tensor,
    LSE: cute.Tensor,
    DO_DOT: cute.Tensor,
    SEQ_KV_LENS: Optional[cute.Tensor],
    BIAS: Optional[cute.Tensor],
    DBIAS: Optional[cute.Tensor],
    ROPE_CS: Optional[cute.Tensor],
    CU_Q: Optional[cute.Tensor],
    CU_K: Optional[cute.Tensor],
    SEQ_LEN_Q: Optional[cute.Tensor],
    DQ_SEM: Optional[cute.Tensor],
    ORG: Optional[cute.Tensor],
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    tile_kv: cutlass.Constexpr[int],
    tile_q: cutlass.Constexpr[int],
    warps_per_sg: cutlass.Constexpr[int],
    qo_stages: cutlass.Constexpr[int],
    dq_smem_coalesce: cutlass.Constexpr[bool],
    io_dtype: cutlass.Constexpr,
    mask_flags: cutlass.Constexpr[int],
    swa_window: cutlass.Constexpr[int],
    causal_bottom_right: cutlass.Constexpr[int],
    has_seq_kv_lens: cutlass.Constexpr[bool],
    has_bias: cutlass.Constexpr[bool],
    bias_is_fp32: cutlass.Constexpr[bool],
    has_rope: cutlass.Constexpr[bool],
    has_seq_len_q: cutlass.Constexpr[bool],
    thd_varlen: cutlass.Constexpr[bool],
    lse_token_major: cutlass.Constexpr[bool],
    deterministic: cutlass.Constexpr[bool],
    sched_policy: cutlass.Constexpr[int],
    sched_l2_bytes: cutlass.Constexpr[int],
    org_rows: cutlass.Constexpr,
    n_q_tiles: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    attn_scale: cutlass.Float32,
    right_bound: cutlass.Int32,
    bias_bstride: cutlass.Int64,
    sem_q_stride: cutlass.Int32,
    grid_kv_tiles: cutlass.Int32,
    grid_batch: cutlass.Int32,
    stream: cuda.CUstream,
    grad_dim_splits: cutlass.Constexpr[int] = 1,
):
    SKV = K.shape[1]
    H = Q.shape[2]
    B = Q.shape[0]
    threads = 2 * warps_per_sg * 32
    # Dense grid is shape-derived; THD over-provisions to (ceil(max_skv/tile_kv),
    # H, n_seq) from host-computed runtime counts (packed B == 1).  THD uses the
    # 3-D grid only (SCHED_DEFAULT); LPT+THD is a future scheduler tweak.
    if cutlass.const_expr(thd_varlen):
        grid = (grid_kv_tiles * grad_dim_splits, H, grid_batch)
    elif cutlass.const_expr(sched_policy == SCHED_LPT or sched_policy == SCHED_LPT_L2):
        n_kv_tiles = (SKV + tile_kv - 1) // tile_kv
        grid = (n_kv_tiles * H * B * grad_dim_splits, 1, 1)
    else:
        n_kv_tiles = (SKV + tile_kv - 1) // tile_kv
        grid = (n_kv_tiles * grad_dim_splits, H, B)
    # Floor occupancy at 1 CTA/SM for wide heads so ptxas does not trade register
    # headroom for higher occupancy on narrow-CTA (.reqntid 64) kernels.
    _bprop_kernel(
        Q,
        K,
        V,
        dO,
        dQ_acc,
        dK,
        dV,
        LSE,
        DO_DOT,
        SEQ_KV_LENS,
        BIAS,
        DBIAS,
        ROPE_CS,
        CU_Q,
        CU_K,
        SEQ_LEN_Q,
        DQ_SEM,
        ORG,
        d_qk,
        d_v,
        tile_kv,
        tile_q,
        warps_per_sg,
        qo_stages,
        dq_smem_coalesce,
        io_dtype,
        mask_flags,
        swa_window,
        causal_bottom_right,
        has_seq_kv_lens,
        has_bias,
        bias_is_fp32,
        has_rope,
        has_seq_len_q,
        thd_varlen,
        lse_token_major,
        deterministic,
        sched_policy,
        sched_l2_bytes,
        org_rows,
        n_q_tiles,
        softmax_scale_log2,
        attn_scale,
        right_bound,
        bias_bstride,
        sem_q_stride,
        grad_dim_splits,
    ).launch(
        grid=grid,
        block=(threads, 1, 1),
        stream=stream,
        min_blocks_per_mp=1 if max(d_qk // 16, d_v // 16) > _PERSIST_KV_MAX_CHUNKS else 0,
    )


@cute.jit
def _do_dot_host(
    O: cute.Tensor,
    dO: cute.Tensor,
    DELTA: cute.Tensor,
    d_v: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    n_rows: cutlass.Int32,
    stream: cuda.CUstream,
):
    n_blocks = (n_rows + _DODOT_WARPS - 1) // _DODOT_WARPS
    _do_dot_kernel(O, dO, DELTA, d_v, io_dtype, n_rows).launch(grid=(n_blocks, 1, 1), block=(_DODOT_WARPS * 32, 1, 1), stream=stream)


@cute.jit
def _do_dot_thd_host(
    O: cute.Tensor,  # noqa: E741
    dO: cute.Tensor,
    DELTA: cute.Tensor,
    CU_Q: cute.Tensor,
    ORG: cute.Tensor,
    d_v: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    row_o: cutlass.Constexpr[int],
    row_do: cutlass.Constexpr[int],
    n_seq: cutlass.Int32,
    max_sq: cutlass.Int32,
    stream: cuda.CUstream,
):
    _do_dot_thd_kernel(O, dO, DELTA, CU_Q, ORG, d_v, io_dtype, row_o, row_do, max_sq).launch(
        grid=(n_seq * max_sq, 1, 1), block=(_DODOT_WARPS * 32, 1, 1), stream=stream
    )


@cute.jit
def _cast_host(
    dQ_acc: cute.Tensor,
    dQ_out: cute.Tensor,
    io_dtype: cutlass.Constexpr,
    n_vecs: cutlass.Int32,
    stream: cuda.CUstream,
):
    n_blocks = (n_vecs + 255) // 256
    _cast_kernel(dQ_acc, dQ_out, io_dtype, n_vecs).launch(grid=(n_blocks, 1, 1), block=(256, 1, 1), stream=stream)


@cute.jit
def _unpermute_dq_host(
    dQ_acc: cute.Tensor,
    dQ_out: cute.Tensor,
    io_dtype: cutlass.Constexpr,
    d_qk: cutlass.Constexpr[int],
    tile_q: cutlass.Constexpr[int],
    warps_per_sg: cutlass.Constexpr[int],
    grad_dim_splits: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    grid = ((dQ_out.shape[1] // tile_q) * grad_dim_splits, dQ_out.shape[2], dQ_out.shape[0])
    _unpermute_dq_kernel(dQ_acc, dQ_out, io_dtype, d_qk, tile_q, warps_per_sg, grad_dim_splits).launch(
        grid=grid, block=(2 * warps_per_sg * 32, 1, 1), stream=stream
    )


@cute.jit
def _cast_thd_host(
    dQ_acc: cute.Tensor,
    dQ_out: cute.Tensor,
    CU_Q: Optional[cute.Tensor],
    io_dtype: cutlass.Constexpr,
    H: cutlass.Constexpr[int],
    fd: cutlass.Constexpr[int],
    d_out: cutlass.Constexpr[int],
    n_seq: cutlass.Int32,
    n_pairs: cutlass.Int32,
    stream: cuda.CUstream,
):
    n_blocks = (n_pairs + 255) // 256
    _cast_thd_kernel(dQ_acc, dQ_out, CU_Q, io_dtype, H, fd, d_out, n_seq, n_pairs).launch(grid=(n_blocks, 1, 1), block=(256, 1, 1), stream=stream)


@cute.jit
def _dkv_reduce_thd_host(
    IN: cute.Tensor,
    OUT: cute.Tensor,
    CU_K: Optional[cute.Tensor],
    d_in: cutlass.Constexpr[int],
    d_out: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    Hk: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    n_seq: cutlass.Int32,
    n_out: cutlass.Int32,
    stream: cuda.CUstream,
):
    n_blocks = (n_out + 255) // 256
    _dkv_reduce_thd_kernel(IN, OUT, CU_K, d_in, d_out, H, Hk, io_dtype, n_seq, n_out).launch(grid=(n_blocks, 1, 1), block=(256, 1, 1), stream=stream)


@cute.jit
def _cast_thd_org_host(
    dQ_acc: cute.Tensor,
    dQ_out: cute.Tensor,
    CU_Q: cute.Tensor,
    ORG: cute.Tensor,
    io_dtype: cutlass.Constexpr,
    H: cutlass.Constexpr[int],
    fd: cutlass.Constexpr[int],
    d_out: cutlass.Constexpr[int],
    row_dq: cutlass.Constexpr[int],
    n_seq: cutlass.Int32,
    max_sq: cutlass.Int32,
    stream: cuda.CUstream,
):
    _cast_thd_org_kernel(dQ_acc, dQ_out, CU_Q, ORG, io_dtype, H, fd, d_out, row_dq, max_sq).launch(
        grid=(n_seq * max_sq, 1, 1), block=(256, 1, 1), stream=stream
    )


@cute.jit
def _dkv_reduce_thd_org_host(
    IN: cute.Tensor,
    OUT: cute.Tensor,
    CU_K: cute.Tensor,
    ORG: cute.Tensor,
    d_in: cutlass.Constexpr[int],
    d_out: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    Hk: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    row_out: cutlass.Constexpr[int],
    n_seq: cutlass.Int32,
    max_skv: cutlass.Int32,
    stream: cuda.CUstream,
):
    _dkv_reduce_thd_org_kernel(IN, OUT, CU_K, ORG, d_in, d_out, H, Hk, io_dtype, row_out, max_skv).launch(
        grid=(n_seq * max_skv, 1, 1), block=(256, 1, 1), stream=stream
    )


@cute.jit
def _dkv_reduce_host(
    IN: cute.Tensor,
    OUT: cute.Tensor,
    d: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    Hk: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    n_out: cutlass.Int32,
    stream: cuda.CUstream,
):
    n_blocks = (n_out + 255) // 256
    _dkv_reduce_kernel(IN, OUT, d, H, Hk, io_dtype, n_out).launch(grid=(n_blocks, 1, 1), block=(256, 1, 1), stream=stream)


@cute.jit
def _dsink_host(
    LSE: cute.Tensor,
    DO_DOT: cute.Tensor,
    SINKS: cute.Tensor,
    DSINK: cute.Tensor,
    CU_Q: Optional[cute.Tensor],
    ORG: Optional[cute.Tensor],
    thd: cutlass.Constexpr[bool],
    lse_token_major: cutlass.Constexpr[bool],
    row_stats: cutlass.Constexpr[int],
    n_rows: cutlass.Int32,
    stream: cuda.CUstream,
):
    """Host launcher for :func:`_dsink_kernel`: ``n_rows`` = (batch|n_seq) * H warps."""
    n_blocks = (n_rows + _DODOT_WARPS - 1) // _DODOT_WARPS
    _dsink_kernel(LSE, DO_DOT, SINKS, DSINK, CU_Q, ORG, thd, lse_token_major, row_stats, n_rows).launch(
        grid=(n_blocks, 1, 1), block=(_DODOT_WARPS * 32, 1, 1), stream=stream
    )


# ===========================================================================
# Compile cache.
# ===========================================================================
