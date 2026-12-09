# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank FROST convolution weight-gradient tile and split-K configurations."""

from math import prod

import cudnn
from cudnn.datatypes import _cudnn_to_frost_dtype_name
from cudnn.engines.base import PlanConfig
from cudnn.engines.heuristics import BACKEND
from cudnn.frost.buffers import DTYPE_ITEMSIZE, ceil_div as _ceil_div

from .graph_analyzer import WgradGraph, analyze_wgrad
from .tile_config import CATALOG, ConvTileConfig, _sm_count, _tile_score

# tcgen05.mma truncates the FP32 accumulator on each fold; cap per-slice
# reduction terms so linear drift stays within half a dW ULP.
_MAX_REDUCTION_LENGTH_BF16 = 131_072
_MAX_REDUCTION_LENGTH_FP16_FP32 = 65_536
_MAX_SPLIT_K = 32
_DEFAULT_STAGES = 6


def _max_reduction_length(dw_dtype) -> int:
    if dw_dtype in (cudnn.data_type.HALF, cudnn.data_type.FLOAT):
        return _MAX_REDUCTION_LENGTH_FP16_FP32
    return _MAX_REDUCTION_LENGTH_BF16


def _min_split_k(length: int, dw_dtype, tile_k: int = 1) -> int:
    max_length = _max_reduction_length(dw_dtype)
    if length < max_length:
        return 1
    reduction_tiles = _ceil_div(length, tile_k)
    max_tiles_per_split = (max_length - 1) // tile_k
    return max(2, _ceil_div(reduction_tiles, max_tiles_per_split))


def analyze_facts(graph):
    """Return supported weight-gradient structure, or leave the graph to cuDNN."""
    try:
        return analyze_wgrad(graph)
    except NotImplementedError:
        return None


def _is_wgrad_candidate(config: ConvTileConfig, k: int, c: int, length: int, out_bits: int) -> bool:
    """Filter CATALOG to legal wgrad tile configurations for the problem geometry."""
    target_k_bytes = 64 if length <= 256 else 128
    if config.cta_tile_k_bytes != target_k_bytes:
        return False
    # Epilogue TMEM/SMEM subtile divisibility constraint (matches check_config).
    if config.cta_tile_m == 64 and ((config.cta_group == 2 and config.cta_tile_n % 64) or (config.cta_group == 1 and out_bits == 8 and config.cta_tile_n % 64)):
        return False
    target_group = 2 if k >= config.cta_tile_m * 2 and c >= 64 and length > 256 else 1
    if config.cta_group != target_group:
        return False
    n_choices = (128, 256) if c >= 512 else (32, 64, 128, 256)
    return config.cta_tile_n in n_choices


def _choose_split_k(facts: WgradGraph, config: ConvTileConfig, sm_count: int) -> int:
    """Select SPLIT_K_SLC for ``config`` from reduction-length bounds and CTA occupancy."""
    length = prod((int(facts.loss.dim[0]), *(int(x) for x in facts.loss.dim[2:])))
    if length <= 0:
        return 1

    in_dtype_name = _cudnn_to_frost_dtype_name(facts.image.data_type)
    in_bits = 8 * DTYPE_ITEMSIZE.get(in_dtype_name, 2)
    reduction_per_stage = config.cta_tile_k(in_bits)
    reduction_tiles = _ceil_div(length, reduction_per_stage)
    min_splits = _min_split_k(length, facts.weight.data_type, reduction_per_stage)
    if min_splits > _MAX_SPLIT_K or reduction_tiles < min_splits:
        return _MAX_SPLIT_K + 1

    k, c, t, r, s = (int(x) for x in facts.weight.dim)
    k_ctas = _ceil_div(k, config.cta_tile_m * config.cta_group) * config.cta_group
    c_tiles = _ceil_div(c, config.cta_tile_n)
    output_tiles = k_ctas * c_tiles * t * r * s
    target_splits = _ceil_div(sm_count, output_tiles) if 0 < output_tiles < sm_count else 1

    return max(min_splits, min(_MAX_SPLIT_K, reduction_tiles, target_splits))


def _plan_knobs(config: ConvTileConfig, split_k: int) -> dict:
    kt = cudnn.knob_type
    return {
        kt.TILE_M: config.cta_tile_m,
        kt.TILE_N: config.cta_tile_n,
        kt.TILEK: config.cta_tile_k_bytes,
        kt.CTA_GROUP: config.cta_group,
        kt.STAGES: _DEFAULT_STAGES,
        kt.SPLIT_K_SLC: split_k,
    }


def _candidate_knobs(facts: WgradGraph, sm_count: int | None = None) -> list[dict]:
    """Return legal tile + split-K knob assignments ranked best-first."""
    if len(facts.loss.dim) != 5 or len(facts.weight.dim) != 5 or len(facts.image.dim) != 5:
        return []
    k, c, t, r, s = (int(x) for x in facts.weight.dim)
    length = prod((int(facts.loss.dim[0]), *(int(x) for x in facts.loss.dim[2:])))
    if min(k, c, t, r, s, length) <= 0:
        return []

    active_sms = _sm_count() if sm_count is None else sm_count
    out_dtype_name = _cudnn_to_frost_dtype_name(facts.weight.data_type)
    out_bits = 8 * DTYPE_ITEMSIZE.get(out_dtype_name, 2)
    candidates = [cfg for cfg in CATALOG if _is_wgrad_candidate(cfg, k, c, length, out_bits)]
    if not candidates:
        return []

    trs = t * r * s
    ranked = sorted(
        candidates,
        key=lambda cfg: _tile_score(k * trs, c, length, cfg.cta_tile_m * cfg.cta_group, cfg.cta_tile_n, active_sms),
        reverse=True,
    )
    out = []
    for cfg in ranked:
        split_k = _choose_split_k(facts, cfg, active_sms)
        if split_k <= _MAX_SPLIT_K:
            out.append(_plan_knobs(cfg, split_k))
    return out


def propose(kind: str, facts: WgradGraph, offered: dict[str, int]) -> list[PlanConfig]:
    """Rank the weight-gradient plans before the backend's plans."""
    engine_id = offered.get("frost_conv_wgrad")
    if engine_id is None:
        return []
    knob_list = _candidate_knobs(facts)
    if not knob_list:
        return [BACKEND]
    if kind == "FALLBACK":
        return [PlanConfig(engine_id, knob_list[0]), BACKEND]
    return [PlanConfig(engine_id, knobs) for knobs in knob_list] + [BACKEND]
