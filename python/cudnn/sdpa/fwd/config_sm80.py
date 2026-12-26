# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile-time flavor configs for the SM80 SDPA forward kernels.

One frozen dataclass per kernel flavor (the model families the head-dim
envelopes are named after), all served by the same kernel skeleton
(``kernels/sm80/f16_k_prefetch/kernel.py``; qwen d=256 by ``sm80/d256_kv_prefetch/kernel.py``; wide512 / mla576 by ``sm80/wide_cooperative/kernel.py``).
Knob provenance per flavor:

- **gptoss** (d_qk = d_v = 64): picked from the A100-PCIE-40GB perf sweep. At
  d=64 the SV mma has 8 n_frags instead of 16, so M_BLOCKS=2 per warp fits the
  register budget that spills at d=128. Best point ``(tile_m=128, tile_n=64,
  num_warps=4)`` matches FA to within ~5-7 % on H=32 H_kv=2 GQA shapes at
  SQ ∈ {2K, 4K, 8K}. For causal the sweep additionally wants ``--sched lpt_l2
  --sched-l2-mib 16`` on top — driver-side override, not pinned here.
- **llama** (d_qk = d_v = 128): swept on A100-PCIE-40GB; ``(tile_m=128,
  tile_n=64, num_warps=8)`` matches Phase-3 baseline of ~97 % FA-2.8.3 at
  SQ=8K — keep unless a perf-node sweep finds a better point.
- **dsv3** (d_qk = 192, d_v = 128): first flavor with d_qk != d_v; the shared
  skeleton's K vs V row-stride plumbing handles the asymmetry without a fork.
  Knobs are an initial guess — not swept yet; the perf-node sweep will pin it.
- **qwen** (d_qk = d_v = 256): SMEM at the pinned point: sQ_buf (64 KiB,
  aliased with the sV ring after the prologue Q→reg) + sK_buf (64 KiB,
  2-stage) = 128 KiB, under A100's 164 KiB opt-in. ~240-250 regs/thread —
  under SM80's 256/thread cap, but only at m_blocks = 1: TILE_M must equal
  num_warps*16 at d=256 (any larger m_blocks pushes O_acc + Q_frag over).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Cfg:
    D_QK: int
    D_V: int
    TILE_M: int
    TILE_N: int
    NUM_WARPS: int


GPTOSS_CFG = Cfg(D_QK=64, D_V=64, TILE_M=128, TILE_N=64, NUM_WARPS=4)
LLAMA_CFG = Cfg(D_QK=128, D_V=128, TILE_M=128, TILE_N=64, NUM_WARPS=8)
DSV3_CFG = Cfg(D_QK=192, D_V=128, TILE_M=128, TILE_N=64, NUM_WARPS=8)
D192_CFG = Cfg(D_QK=192, D_V=192, TILE_M=128, TILE_N=64, NUM_WARPS=8)
QWEN_CFG = Cfg(D_QK=256, D_V=256, TILE_M=128, TILE_N=64, NUM_WARPS=8)
WIDE512_CFG = Cfg(D_QK=512, D_V=512, TILE_M=32, TILE_N=16, NUM_WARPS=4)
MLA576_CFG = Cfg(D_QK=576, D_V=512, TILE_M=32, TILE_N=16, NUM_WARPS=4)
# Wide heads run this (TILE_M, TILE_N) once a CTA's packed Q rows reach WIDE_PACKED_MIN_ROWS: two warps per 16-row slab, so
# eight warps; fewer rows leave half the 64-row tile empty. Parts whose shared memory cannot hold it keep the 32 x 16 tile.
WIDE_PACKED_TILE = (64, 32)
WIDE_PACKED_MIN_ROWS = 64
# A 32 x 16 wave costs this many WIDE_PACKED_TILE waves: the wide tile leads while its wave count stays within this factor of
# the 32 x 16 tile's (it fits fewer CTAs per SM, so a row count off a multiple of 64 can cost it a wave).
WIDE_PACKED_WAVE_RATIO = 1.36

FLAVOR_CFGS = {
    "gptoss": GPTOSS_CFG,
    "llama": LLAMA_CFG,
    "dsv3": DSV3_CFG,
    "d192": D192_CFG,
    "qwen": QWEN_CFG,
    "wide512": WIDE512_CFG,
    "mla576": MLA576_CFG,
}


_INT32_MAX = 2**31 - 1


def int32_bounds_overflow(s_q, s_kv, pack_g, tile_m, tile_n, *, masked, bottom_right, band_right, window):
    """Why this graph's per-CTA row and key bounds would wrap the kernels' Int32 arithmetic, or None.

    ``s_kv`` is the live KV maximum (``paged_max_seq_len_kv`` over paged KV). The kernels form ``s_q * pack_g`` (the
    epilogue's exclusive store bound), ``s_q * pack_g + tile_m - 1`` and ``(s_kv + tile_n - 1) // tile_n``; under a causal or
    sliding-window mask also ``q_last + 1 + br_base + band_right + tile_n - 1`` (``br_base <= s_kv`` bottom-right, else 0)
    and ``q_first + br_base - window`` (``br_base >= -s_q`` bottom-right). The check runs at lowering, where the tiles and
    packing are resolved."""
    q_extent = -(-s_q * pack_g // tile_m) * tile_m
    if s_q * pack_g + tile_m - 1 > _INT32_MAX:
        return f"SM80 SDPA: {s_q} query rows x {pack_g} packed heads at TILE_M={tile_m} pass Int32"
    if s_kv + tile_n - 1 > _INT32_MAX:
        return f"SM80 SDPA: live KV {s_kv} at TILE_N={tile_n} passes Int32"
    if masked:
        hi = -(-q_extent // pack_g) + (s_kv if bottom_right else 0) + max(band_right, 0) + tile_n - 1
        if hi > _INT32_MAX:
            return f"SM80 SDPA: the causal/window bound (S_q {s_q} + live KV {s_kv} + band {band_right} + tile overhang) passes Int32"
        if bottom_right and s_q + window > _INT32_MAX + 1:
            return f"SM80 SDPA: S_q {s_q} plus window {window} passes Int32"
    return None


def pick_flavor(d_qk: int, d_v: int, paged_q_rows: int | None = None) -> str:
    """Smallest native envelope, shared by graph admission and lowering.

    ``paged_q_rows`` (``half_flavor_contract.paged_q_rows``) is None for dense or THD KV; over paged KV the d192 envelope runs
    the qwen body past ``PAGED_D192_MAX_Q_ROWS``."""
    from cudnn.sdpa.fwd.kernels.sm80.half_flavor_contract import PAGED_D192_MAX_Q_ROWS

    for name, cfg in FLAVOR_CFGS.items():
        if d_qk <= cfg.D_QK and d_v <= cfg.D_V:
            return "qwen" if name == "d192" and paged_q_rows is not None and paged_q_rows > PAGED_D192_MAX_Q_ROWS else name
    dims = {name: (cfg.D_QK, cfg.D_V) for name, cfg in FLAVOR_CFGS.items()}
    raise ValueError(f"SM80 SDPA: no flavor envelope covers (D_QK={d_qk}, D_V={d_v}).  Supported envelopes: {dims}.")


def default_tile_m(d_qk: int, d_v: int, s_q: int, thd: bool, pack_g: int = 1, units: int = 1, ctas_per_wave=None) -> int:
    """The query tile the adapter runs when the graph requests none; the split-KV cost model reads the same rule.

    Smaller CTAs expose more parallelism for short dense queries. At D192, 64 rows also shrink the Q/V shared-memory
    region. Sixteen rows per warp either way. ``pack_g`` (appended) is the PackGQA group: wide heads take
    WIDE_PACKED_TILE from WIDE_PACKED_MIN_ROWS packed rows. Given ``ctas_per_wave(tile_m, tile_n)`` (appended) and
    ``units`` = batch x KV heads x KV split, they keep it only while its waves stay within WIDE_PACKED_WAVE_RATIO of the
    32 x 16 tile's. A packed THD envelope of at most 64 rows (``s_q * pack_g``) at D64 / D128 fills one 64-row tile instead
    of half a 128-row one.
    """
    rows = s_q * pack_g
    if not thd and (d_qk > 256 or d_v > 256) and rows >= WIDE_PACKED_MIN_ROWS:
        if ctas_per_wave is None:
            return WIDE_PACKED_TILE[0]
        waves = {m: -(-units * -(-rows // m) // max(1, ctas_per_wave(m, n))) for m, n in (WIDE_PACKED_TILE, (32, 16))}
        if waves[WIDE_PACKED_TILE[0]] <= WIDE_PACKED_WAVE_RATIO * waves[32]:
            return WIDE_PACKED_TILE[0]
    if thd and pack_g > 1 and d_qk == d_v and d_qk <= 128 and rows <= 64:
        return 64
    short_d256 = not thd and d_qk == d_v == 256 and s_q <= 128
    if short_d256 or (not thd and ((d_qk == d_v == 128 and s_q <= 128) or (d_qk == 192 and d_v == 128 and s_q <= 64))):
        return 64
    return FLAVOR_CFGS[pick_flavor(d_qk, d_v)].TILE_M


PACKED_DECODE_MAX_S_Q = 8


def packed_decode_tile_m(d_qk: int, d_v: int, s_q: int, pack_g: int):
    """The query tile of a PackGQA d64 decode (S_q <= PACKED_DECODE_MAX_S_Q) on A100, or None to keep the flavor tile.

    The smallest of 32 / 64 rows that holds the packed rows (S_q x group); more rows keep the flavor's 128. Every such
    launch is one Q tile per (batch, KV head) at any of these tiles, so the split-KV model prices it the same.
    """
    rows = s_q * pack_g
    if d_qk != 64 or d_v != 64 or pack_g <= 1 or s_q > PACKED_DECODE_MAX_S_Q or rows > 64:
        return None
    return 32 if rows <= 32 else 64


def default_tile_n(d_qk: int, d_v: int, s_q: int, thd: bool, tile_m: int) -> int:
    """The KV tile the adapter runs when the graph requests none; the split-KV planner reads the same rule.

    At D256 the 64-key double buffers still occupy 128 KiB. The short-d256 64-row Q tile pairs with 32-key buffers to reduce
    that total to 64 KiB.
    """
    if not thd and d_qk == d_v == 256 and s_q <= 128 and tile_m == 64:
        return 32
    if (d_qk > 256 or d_v > 256) and tile_m == WIDE_PACKED_TILE[0]:
        return WIDE_PACKED_TILE[1]
    return FLAVOR_CFGS[pick_flavor(d_qk, d_v)].TILE_N


def graph_tile_domains(d_qk: int, d_v: int) -> tuple[frozenset[int], frozenset[int]]:
    """Explicit graph tuning domain; this does not prescribe default tiles.

    The 256-wide double K/V buffers at N128 need 256 KiB, exceeding
    A100's 164 KiB limit. Wide heads use the column-partition tiles: 32 or 64 queries, 16 or 32 keys.
    """
    cfg = FLAVOR_CFGS[pick_flavor(d_qk, d_v)]
    if cfg.D_QK > 256 or cfg.D_V > 256:
        return frozenset({32, 64}), frozenset({16, 32})
    return frozenset({16, 32, 64, 128}), frozenset({16, 32, 64} if cfg == QWEN_CFG else {16, 32, 64, 128})


def prefill_smem_bytes(d_qk: int, d_v: int, tile_m: int, tile_n: int, io_bytes: int = 2, kv_fp8: bool = False) -> int:
    """Shared memory of one prefill CTA at the flavor envelope ``(d_qk, d_v)``: the kernels' sQ / sK (/ sV) buffers.
    FP8 K/V: one half stage each plus the raw FP8 ring."""
    elems_q, kv_k, kv_v = tile_m * d_qk, tile_n * d_qk, tile_n * d_v
    if kv_fp8:
        return (max(elems_q, kv_v, tile_m * d_v) + kv_k) * io_bytes + KV_FP8_RAW_STAGES * (kv_k + kv_v)
    if d_qk > 256 or d_v > 256:
        return (max(elems_q, tile_m * d_v) + kv_k + kv_v) * io_bytes
    return (max(elems_q, 2 * kv_v, tile_m * d_v) + 2 * kv_k) * io_bytes


# ---------------------------------------------------------------------------
# TemplateParams — the compile-time identity of one SM80 kernel specialization.
#
# Mirrors config_sm100/config_sm120: a frozen, hashable record injected into
# the kernel template as the ``FROST_TEMPLATE_PARAMS`` module global by
# ``frost.template_loader.load_template``, so ``cutlass.const_expr`` folding
# specializes the traced code per parameter set. Everything here is PLAN-TIME
# data (graph declaration + capability row + knobs) — never a runtime tensor
# value (AGENTS.md Hard Rule 4). Shape axes (b/h/sq/skv, the actual head dim
# under the envelope, the SWA width) stay arguments of the template module's
# ``compile()`` and its per-shape lru cache; THD packed token totals compile
# DYNAMIC (``cute.sym_int``) there and are never part of any key.
# ---------------------------------------------------------------------------
from dataclasses import dataclass

from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL

_SM80_SEQ_TILES_N = (64, 128)


@dataclass(frozen=True)
class TemplateParams:
    """One SM80 prefill kernel specialization (the module-identity axes)."""

    # dtype: fp16 or bf16 I/O (one mma pipeline serves both).
    io_bf16: bool = False
    # Flavor envelope tile dims (the compile-time D box; the actual head dim
    # is a compile() argument and may be smaller — loads zero-fill past it).
    d_qk: int = 128
    d_v: int = 128
    # Tile geometry (swept-and-frozen per flavor; see the Cfg table above).
    tile_m: int = 128
    num_warps: int = 8
    tile_n: int = 64
    # Mask family. right_bound stays a RUNTIME argument (it widens the causal
    # band without changing the traced structure).
    is_causal: bool = False
    has_swa: bool = False
    causal_bottom_right: bool = False
    # Optional operands (compile-time ABI presence; a missing-but-required or
    # provided-but-uncompiled operand raises at execute — Hard Rule 1).
    has_seq_kv_lens: bool = False
    has_seq_q_lens: bool = False
    has_sink: bool = False
    # Stats written as (max + ln(sum_exp)) * log2(e) (sdpa(stats_use_log2=True)).
    stats_log2: bool = False
    has_bias: bool = False
    bias_is_fp32: bool = False
    has_rope: bool = False
    # Packed varlen Q/K/V/O with cumulative lengths.
    thd_varlen: bool = False
    # Tile-scheduler policy, in the SHARED frost vocabulary
    # (tile_dsl.constants.SCHED_*; the kernel's grid mapping interprets
    # NATURAL as its plain 3-D grid). The L2 budget for SCHED_LPT_L2 is
    # flavor-tuned plan-time data, so it rides here too.
    sched_policy: int = SCHED_NATURAL
    sched_l2_mib: int = 32
    # False compiles the LSE store out entirely (the template None-specializes
    # the LSE argument) — a stats-less graph binds no LSE buffer at any level.
    has_lse: bool = True
    # Pointer hosts consume the public natural-log sink directly. Legacy tensor
    # hosts keep their log2-unit ABI until their remaining callers migrate.
    sink_natural: bool = False
    # Sign of attn_scale: the kernel negates (-1) or zeroes (0) the raw scores and runs at kernel_scale() (#1435).
    score_sign: int = 1
    # Zero retains contiguous K/V; positive values select device page tables.
    paged_page_size: int = 0
    # Independent KV ranges write split-major partials for the shared reduction.
    split_kv: int = 1
    # Q heads sharing one KV head occupy consecutive MMA rows.
    pack_g: int = 1
    # Dense length operands contain B+1 prefixes instead of B lengths.
    # These flags only change device reads, never Q/K/V/O storage origins.
    cu_seq_q_lens: bool = False
    cu_seq_kv_lens: bool = False
    # K/V storage: 0 = the I/O half type; KV_FP8_E4M3 / KV_FP8_E5M2 = FP8 widened in shared memory (f16_k_prefetch).
    kv_fp8: int = 0


KV_FP8_E4M3 = 1
KV_FP8_E5M2 = 2
# Head dims the FP8 K/V widening serves: whole 16-value copies per row, on the f16_k_prefetch flavors.
KV_FP8_D_SHAPES = frozenset({(64, 64), (128, 128)})
# Raw FP8 K+V tiles in the f16_k_prefetch ring (one cp.async group per KV tile).
KV_FP8_RAW_STAGES = 2


def score_sign(scale: float) -> int:
    return (scale > 0) - (scale < 0)


def kernel_scale(scale: float) -> float:
    """The positive scale the kernel runs at once score_sign is folded into the scores."""
    return abs(scale) if scale else 1.0


def validate_params(p: TemplateParams) -> None:
    """Raising validator — a failure here means the capability row or the
    adapter lied about what this template can serve (README Rule 2)."""
    if p.pack_g < 1:
        raise ValueError("sm80: PackGQA requires a positive head group")
    if not 1 <= p.split_kv <= 65535:
        raise ValueError("sm80: split_kv must be in [1, 65535]")
    if p.cu_seq_q_lens and (p.thd_varlen or not p.has_seq_q_lens):
        raise ValueError("sm80: dense cumulative Q lengths require the dense Q-length operand")
    if p.cu_seq_kv_lens and (p.thd_varlen or not p.has_seq_kv_lens):
        raise ValueError("sm80: dense cumulative KV lengths require the dense KV-length operand")
    if p.kv_fp8 not in (0, KV_FP8_E4M3, KV_FP8_E5M2):
        raise ValueError(f"sm80: kv_fp8 must be 0, {KV_FP8_E4M3} (E4M3) or {KV_FP8_E5M2} (E5M2); got {p.kv_fp8}")
    if p.kv_fp8 and ((p.d_qk, p.d_v) not in KV_FP8_D_SHAPES or p.thd_varlen or p.has_bias or p.has_rope):
        raise ValueError("sm80: FP8 K/V serves dense or paged BSHD at D 64 / 128, without bias or RoPE")
    wide = p.d_qk > 256 or p.d_v > 256
    tile_ns = (16, 32) if wide else (16, 32, *_SM80_SEQ_TILES_N)
    if p.tile_n not in tile_ns:
        raise ValueError(f"sm80: tile_n must be one of {tile_ns}; got {p.tile_n}")
    if p.num_warps not in (1, 2, 4, 8):
        raise ValueError(f"sm80: num_warps must be 1, 2, 4 or 8; got {p.num_warps}")
    row_warps = p.num_warps // (2 if wide else 1)
    if p.tile_m % (row_warps * 16) != 0:
        raise ValueError(f"sm80: tile_m ({p.tile_m}) must be a multiple of row_warps*16 ({row_warps * 16})")
    if wide and (p.tile_m not in (32, 64) or p.num_warps != p.tile_m // 8):
        raise ValueError("sm80: wide heads require a 32- or 64-query tile with two warps per 16 rows")
    if p.d_qk % 16 != 0 or p.d_qk <= 0:
        raise ValueError(f"sm80: template d_qk must be a positive multiple of 16 (m16n8k16 K); got {p.d_qk}")
    if p.d_v % 16 != 0 or p.d_v <= 0:
        raise ValueError(f"sm80: template d_v must be a positive multiple of 16 (cp.async + STG.128 epilogue); got {p.d_v}")
    if (p.d_qk, p.d_v) not in {(cfg.D_QK, cfg.D_V) for cfg in (GPTOSS_CFG, LLAMA_CFG, DSV3_CFG, D192_CFG, QWEN_CFG, WIDE512_CFG, MLA576_CFG)}:
        raise ValueError(f"sm80: (d_qk, d_v) = ({p.d_qk}, {p.d_v}) is not a supported flavor envelope")
    if p.sched_policy not in (SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2):
        raise ValueError(f"sm80: sched_policy must be a tile_dsl SCHED_* value; got {p.sched_policy}")
    if p.score_sign not in (-1, 0, 1):
        raise ValueError(f"sm80: score_sign must be -1, 0 or 1; got {p.score_sign}")
    if p.paged_page_size < 0:
        raise ValueError("sm80: paged_page_size must be nonnegative")
    if p.sched_l2_mib <= 0:
        raise ValueError(f"sm80: sched_l2_mib must be > 0; got {p.sched_l2_mib}")
    if p.causal_bottom_right and not (p.is_causal or p.has_swa):
        raise ValueError("sm80: causal_bottom_right requires is_causal and/or has_swa (nothing to align otherwise)")
    if p.thd_varlen and (p.has_rope or p.has_seq_kv_lens or p.has_seq_q_lens or p.has_bias):
        raise ValueError("sm80: THD carries lengths via cu_seqlens; rope / bias / dense seq-lens are dense-only")


def params_for_flavor(flavor: str, **overrides) -> TemplateParams:
    """A TemplateParams seeded from one native flavor's Cfg row."""
    cfg = FLAVOR_CFGS[flavor]
    base = dict(d_qk=cfg.D_QK, d_v=cfg.D_V, tile_m=cfg.TILE_M, num_warps=cfg.NUM_WARPS, tile_n=cfg.TILE_N)
    base.update(overrides)
    p = TemplateParams(**base)
    validate_params(p)
    return p
