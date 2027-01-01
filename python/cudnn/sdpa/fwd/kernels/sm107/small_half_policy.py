# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure SM107 small-half policy constants and picks shared by host contracts and config_sm107."""

from __future__ import annotations

import sys
from typing import Optional

from cudnn.frost.tile_dsl.constants import (
    DTYPE_BF16 as _DTYPE_BF16,
    DTYPE_E5M2 as _DTYPE_E5M2,
    DTYPE_O_MXFP8 as _DTYPE_O_MXFP8,
    DTYPE_O_NVFP4 as _DTYPE_O_NVFP4,
)
from cudnn.sdpa.fwd.config_d128_family import (
    BIAS_MODE_NONE,
    BIAS_MODE_RESIDENT,
    BIAS_MODE_STREAMED,
    BIAS_MODE_STREAMED_MULTICAST,
    BIAS_RING_STAGES,
    D128FamilyArch,
    SMALL_D_STAGES_KV,
    SMALL_D_TILE_MS,
    bias_resident_tiles as _bias_resident_tiles,
)

# Rubin usable SMEM budget (327 KiB cap minus reserves) and TMEM column count.
SMEM_USABLE_BYTES = 320 * 1024
_SMEM_FIXED_OVERHEAD = 2 * 1024  # barriers + scheduler + tmem-ptr slack
TMEM_TOTAL_COLS = 576
SM107_ARCH = D128FamilyArch(
    name="Rubin", smem_usable_bytes=SMEM_USABLE_BYTES, smem_fixed_overhead=_SMEM_FIXED_OVERHEAD, tmem_total_cols=TMEM_TOTAL_COLS, tmem_exclusive_alloc=True
)

SM107_SMALL_D_CGAS = {(32, 32): frozenset({1}), (64, 64): frozenset({1, 2})}
SM107_TILE_NS_BY_D_SHAPE = (((32, 32), frozenset({64, 128})), ((64, 64), frozenset({64, 128})))
SM107_SMALL_TILE_N_DEFAULT, SM107_SMALL_TILE_N_NARROW = 128, 64
SM107_NARROW_TILE_S_KV_MAX = 256
SM107_THREE_WG_S_KV_MIN = 640
SM107_THREE_WG_B_FLAT_MAX = 3072
SM107_ONE_BATCH_ENTRY_STREAMING_D_FLAVORS = frozenset({32})
SM107_PAIR_RING_MULTICAST_D_FLAVORS = frozenset({32})
SM107_PAIR_N_CHUNK_MAX = 8
SM107_ONE_TILE_N_CHUNK_FLOOR, SM107_ONE_TILE_FLOOR_MAX_WAVES = 4, 2


def _sweep_override(name: str):
    """Read a private sweep seam from config_sm107 only if it is already imported."""
    mod = sys.modules.get("cudnn.sdpa.fwd.config_sm107")
    return None if mod is None else getattr(mod, name, None)


def bpe(dtype: int) -> int:
    """Bytes per storage element: FP8/MXFP8/block-scaled O codes = 1, BF16/FP16 = 2."""
    return 1 if (dtype <= _DTYPE_E5M2 or dtype in (_DTYPE_O_NVFP4, _DTYPE_O_MXFP8)) else 2


def _tile_m_d128(tile_k: int) -> int:
    """Q tile height of a d128-family rendering: 128 unless the small-tile sweep seam pins 64."""
    if tile_k > 64:
        return 128
    override = _sweep_override("_TILE_M_OVERRIDE_FOR_SWEEPS")
    if override is not None:
        want = int(override)
        if want not in SMALL_D_TILE_MS:
            raise ValueError(
                f"_TILE_M_OVERRIDE_FOR_SWEEPS={want}: the 32- / 64-wide tiles' Q tile height is validated at {sorted(SMALL_D_TILE_MS)} rows "
                f"(the warp-lane -> row mapping of the softmax / correction groups and the M = 64 tcgen05.mma datapath layout exist for these two only)"
            )
        return want
    return 128


def _stages_kv_d128(dtype_qkv: int, cta_mma: int, *, mxfp8: bool, tile_k: int) -> int:
    """Rubin d128-family K/V ring depth."""
    if dtype_qkv <= _DTYPE_E5M2:
        if not mxfp8 and tile_k == 128 and cta_mma == 2:
            return 9
        return 4
    if tile_k == 192:
        return 2
    if tile_k <= 64:
        override = _sweep_override("_STAGES_KV_OVERRIDE_FOR_SWEEPS")
        if override is not None:
            want = int(override)
            if want not in SMALL_D_STAGES_KV:
                raise ValueError(
                    f"_STAGES_KV_OVERRIDE_FOR_SWEEPS={want}: the 32- / 64-wide tiles' K / V ring is validated at {sorted(SMALL_D_STAGES_KV)} stages "
                    f"(SMEM fit + the ring-wrap axis of the fresh-process census); a depth outside it is unvalidated, not merely slow"
                )
            return want
        return 4
    return 2 * cta_mma


def sm107_tile_n_pick(d_flavor: int, s_kv: int, *, has_bias: bool, has_kv_mask: bool, padded: bool = False, request: Optional[int] = None, domain=None) -> int:
    """Default ``TemplateParams.tile_n`` on the Rubin 32- / 64-wide tiles; an explicit ``request`` passes through."""
    if request is not None:
        return int(request)
    dom = (
        frozenset(domain) if domain is not None else dict(SM107_TILE_NS_BY_D_SHAPE).get((int(d_flavor), int(d_flavor)), frozenset({SM107_SMALL_TILE_N_DEFAULT}))
    )
    if SM107_SMALL_TILE_N_NARROW not in dom:
        return SM107_SMALL_TILE_N_DEFAULT
    padded_body = bool(padded) or int(s_kv) % SM107_SMALL_TILE_N_DEFAULT != 0
    if has_bias and (has_kv_mask or padded_body):
        return SM107_SMALL_TILE_N_NARROW
    if has_bias and (int(s_kv) <= SM107_SMALL_TILE_N_DEFAULT or (int(d_flavor) == 64 and int(s_kv) <= SM107_NARROW_TILE_S_KV_MAX)):
        return SM107_SMALL_TILE_N_NARROW
    if has_kv_mask and int(s_kv) <= SM107_SMALL_TILE_N_DEFAULT:
        return SM107_SMALL_TILE_N_NARROW
    if padded_body and not has_kv_mask and 0 < int(s_kv) % SM107_SMALL_TILE_N_DEFAULT <= SM107_SMALL_TILE_N_NARROW:
        return SM107_SMALL_TILE_N_NARROW
    return SM107_SMALL_TILE_N_DEFAULT


def sm107_bias_resident_tiles(
    tile_k: int, cta_mma: int, *, dtype_qkv: int = _DTYPE_BF16, tile_n: int = 128, tiles_q: int = 2, tile_m: Optional[int] = None, pair: bool = False
) -> int:
    """Whole ``tile_n``-column bias tiles that fit in the Rubin carveout beside the d128-family operands."""
    stages = _stages_kv_d128(dtype_qkv, cta_mma, mxfp8=False, tile_k=tile_k)
    tile_m = _tile_m_d128(tile_k) if tile_m is None else int(tile_m)
    return _bias_resident_tiles(SM107_ARCH, tile_k, cta_mma, stages_kv=stages, tile_m=tile_m, bpe_val=bpe(dtype_qkv), tile_n=tile_n, tiles_q=tiles_q, pair=pair)


def sm107_bias_resident_s_kv_max(d_flavor: int, cta_mma: int, *, dtype_qkv: int = _DTYPE_BF16, tile_n: int = 128, pair: bool = False, tiles_q: int = 2) -> int:
    """Largest S_kv (in whole tiles) served by the resident bias block at this width and cga."""
    return sm107_bias_resident_tiles(d_flavor, cta_mma, dtype_qkv=dtype_qkv, tile_n=tile_n, tiles_q=tiles_q, pair=pair) * tile_n


def sm107_bias_ring_stages(
    tile_k: int, cta_mma: int, *, dtype_qkv: int = _DTYPE_BF16, tile_n: int = 128, tiles_q: int = 2, tile_m: Optional[int] = None, pair: bool = False
) -> int:
    """Deepest streamed bias ring fitting in the Rubin carveout, or 0 when fewer than ``min(BIAS_RING_STAGES)`` fit."""
    tiles = sm107_bias_resident_tiles(tile_k, cta_mma, dtype_qkv=dtype_qkv, tile_n=tile_n, tiles_q=tiles_q, tile_m=tile_m, pair=pair)
    stages = min(max(BIAS_RING_STAGES), tiles)
    return stages if stages >= min(BIAS_RING_STAGES) else 0


def sm107_softmax_wgs_pick(
    request=None,
    *,
    d_flavor: Optional[int] = None,
    s_kv: Optional[int] = None,
    tile_n: int = 128,
    pair: bool = False,
    has_bias: bool = False,
    has_kv_mask: bool = False,
    padded: bool = False,
    cga: int = 1,
    b_flat: Optional[int] = None,
    s_slots: int = 1,
) -> int:
    """Default ``TemplateParams.softmax_wgs``: request, sweep seam, or 3 on the measured pair bias+kv_mask TILE_N 64 domain."""
    if request is not None:
        return int(request)
    override = _sweep_override("_SOFTMAX_WGS_OVERRIDE_FOR_SWEEPS")
    if override is not None:
        return int(override)
    if int(s_slots) == 2:
        return 2
    if (
        pair
        and int(cga) == 1
        and int(tile_n) == 64
        and has_bias
        and has_kv_mask
        and not padded
        and d_flavor in (32, 64)
        and s_kv is not None
        and int(s_kv) >= SM107_THREE_WG_S_KV_MIN
        and b_flat is not None
        and int(b_flat) <= SM107_THREE_WG_B_FLAT_MAX
    ):
        return 3
    return 2


def sm107_bias_mode_pick(
    d_flavor: int,
    cta_mma: int,
    s_kv: int,
    *,
    dtype_qkv: int = _DTYPE_BF16,
    tile_n: int = 128,
    pair: bool = False,
    request=None,
    tiles_q: int = 2,
    global_lengths: bool = False,
    natural: bool = False,
) -> int:
    """Default ``TemplateParams.bias_mode`` for a bias plan at this width, or 0 if no form fits."""
    want = request if request is not None else _sweep_override("_BIAS_MODE_OVERRIDE_FOR_SWEEPS")
    resident_ok = s_kv <= sm107_bias_resident_s_kv_max(d_flavor, cta_mma, dtype_qkv=dtype_qkv, tile_n=tile_n, pair=pair, tiles_q=tiles_q)
    ring_ok = sm107_bias_ring_stages(d_flavor, cta_mma, dtype_qkv=dtype_qkv, tile_n=tile_n, tiles_q=tiles_q, pair=pair) > 0
    if want is not None:
        want = int(want)
        if want == BIAS_MODE_RESIDENT:
            return BIAS_MODE_RESIDENT if resident_ok else BIAS_MODE_NONE
        if want == BIAS_MODE_STREAMED:
            return BIAS_MODE_STREAMED if ring_ok else BIAS_MODE_NONE
        if want == BIAS_MODE_STREAMED_MULTICAST:
            return BIAS_MODE_STREAMED_MULTICAST if (ring_ok and pair and int(cta_mma) == 1) else BIAS_MODE_NONE
        return BIAS_MODE_NONE
    if ring_ok and not pair and int(cta_mma) == 1 and int(d_flavor) in SM107_ONE_BATCH_ENTRY_STREAMING_D_FLAVORS and int(s_kv) > SM107_SMALL_TILE_N_DEFAULT:
        return BIAS_MODE_STREAMED
    if resident_ok:
        return BIAS_MODE_RESIDENT
    if ring_ok and pair and int(cta_mma) == 1 and int(d_flavor) in SM107_PAIR_RING_MULTICAST_D_FLAVORS and global_lengths and natural:
        return BIAS_MODE_STREAMED_MULTICAST
    return BIAS_MODE_STREAMED if ring_ok else BIAS_MODE_NONE


def sm107_bias_auto_cga(
    d_flavor: int, s_kv: int, cgas, *, dtype_qkv: int = _DTYPE_BF16, tile_n: int = 128, pair: bool = False, tiles_q: int = 2
) -> Optional[int]:
    """Narrowest cga in ``cgas`` holding ``s_kv`` resident, else streamed, else ``None``."""
    for cga in sorted(cgas):
        if sm107_bias_mode_pick(d_flavor, cga, s_kv, dtype_qkv=dtype_qkv, tile_n=tile_n, pair=pair and cga == 1, tiles_q=tiles_q) == BIAS_MODE_RESIDENT:
            return cga
    for cga in sorted(cgas):
        if sm107_bias_mode_pick(d_flavor, cga, s_kv, dtype_qkv=dtype_qkv, tile_n=tile_n, pair=pair and cga == 1, tiles_q=tiles_q) != BIAS_MODE_NONE:
            return cga
    return None


def sm107_n_chunk_rule(b_flat: int, h_q: int, s_q: int, sm_count: int, *, tile_m: int = 128, waves: int = 3, rows_per_step: int = 2) -> int:
    """Default chunk length of the (n, n+1) pair item as a multiple of ``rows_per_step`` (0 if ``b_flat < 2``)."""
    if b_flat < 2:
        return 0
    rps = max(1, int(rows_per_step))
    sms = int(sm_count) if sm_count else 148
    items = h_q * (-(-s_q // tile_m)) * b_flat
    n = 1
    while n * 2 <= items // (waves * sms):
        n *= 2
    n = max(rps, min(n, b_flat))
    n -= n % rps
    return max(rps, n)


def sm107_n_chunk_refine(n: int, b_flat: int, h_q: int, s_q: int, sm_count: int, *, s_kv: int, tile_m: int = 128, rows_per_step: int = 2) -> int:
    """Cap and one-tile floor adjustments to :func:`sm107_n_chunk_rule`, rounded down to multiples of ``rows_per_step``."""
    rps = max(1, int(rows_per_step))
    sms = int(sm_count) if sm_count else 148
    n = min(n, max(rps, SM107_PAIR_N_CHUNK_MAX - SM107_PAIR_N_CHUNK_MAX % rps))
    items_at_2 = h_q * (-(-s_q // tile_m)) * (-(-b_flat // 2))
    if s_kv <= SM107_SMALL_TILE_N_DEFAULT and items_at_2 <= SM107_ONE_TILE_FLOOR_MAX_WAVES * sms:
        n = max(n, max(rps, SM107_ONE_TILE_N_CHUNK_FLOOR - SM107_ONE_TILE_N_CHUNK_FLOOR % rps))
    n = max(rps, min(n, b_flat))
    n -= n % rps
    return max(rps, n)
