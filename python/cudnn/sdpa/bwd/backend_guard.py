# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Version-bounded exclusions for measured backend backward correctness defects."""

from typing import Optional

RAGGED_TILE_MAPPING_FIXED_IN = 92501

# Backend backward engines return non-finite gradients for f16 / bf16 SDPA backward with attn_scale <= 0 where a score is
# masked:
# - the native engines of cc 10.0 / 10.3 (global id 5) and cc 10.7 (17), on every graph;
# - engines 6 (cc 9.0) and 7 (cc 8.x, 9.0, 10.x, 12.x), on dense graphs without a causal mask whose S_kv is not a
#   multiple of 128.
# The scale of a tensor attn_scale is unknown while planning and is not guarded.
NONPOSITIVE_SCALE_NAN_NATIVE_ENGINES = {(10, 0): (5,), (10, 3): (5,), (10, 7): (17,)}
NONPOSITIVE_SCALE_NAN_TAIL_ENGINES = {
    (8, 0): (7,),
    (8, 6): (7,),
    (8, 9): (7,),
    (9, 0): (6, 7),
    (10, 0): (7,),
    (10, 3): (7,),
    (10, 7): (7,),
    (12, 0): (7,),
    (12, 1): (7,),
}
NONPOSITIVE_SCALE_NAN_TAIL_KV_TILE = 128
# First backend version that returns finite gradients on these engines; None while no such version is known. The
# detector is test_sdpa_bwd_backend_guard.py::test_nonpositive_scale_guard_is_current.
NONPOSITIVE_SCALE_NAN_FIXED_IN: Optional[int] = None


def _nonpositive_scale_engine_guard(facts):
    import cudnn

    if facts.is_fp8 or facts.is_mxfp8 or facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if facts.scale is None or facts.scale > 0:
        return {}
    if NONPOSITIVE_SCALE_NAN_FIXED_IN is not None and cudnn.backend_version() >= NONPOSITIVE_SCALE_NAN_FIXED_IN:
        return {}
    engines = list(NONPOSITIVE_SCALE_NAN_NATIVE_ENGINES.get(facts.device_cc, ()))
    partial_key_tile = not facts.thd and not facts.causal and facts.s_kv % NONPOSITIVE_SCALE_NAN_TAIL_KV_TILE != 0
    if partial_key_tile:
        engines += NONPOSITIVE_SCALE_NAN_TAIL_ENGINES.get(facts.device_cc, ())
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} returns non-finite gradients for SDPA backward with attn_scale <= 0 "
        "where a score is masked; other engines serve this graph"
        for engine in engines
    }


def backend_engine_guard(graph, facts):
    """Keep the affected engines off a graph; preserve other backend candidates."""
    if facts is None or facts.invalid is not None or not facts.is_backward:
        return {}
    excluded = _ragged_tile_mapping_engine_guard(facts)
    for engine, reason in _nonpositive_scale_engine_guard(facts).items():
        excluded.setdefault(engine, reason)
    return excluded


def _ragged_tile_mapping_engine_guard(facts):
    import cudnn

    if facts.device_cc != (9, 0) or not facts.thd or facts.is_fp8 or facts.is_mxfp8:
        return {}
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if not (192 < facts.d_qk <= 256 and 64 < facts.d_v <= 128):
        return {}
    if cudnn.backend_version() >= RAGGED_TILE_MAPPING_FIXED_IN:
        return {}
    # The old SM90 ragged scheduler omits half of the KV tiles when Q/K use
    # the 256-wide implementation and V uses its 128-wide implementation.
    # Dq <= 192, Dv <= 64, and dense/padded layouts use unaffected mappings.
    # This defect also reproduces on 9.16 and 9.18 through 9.23, before its original
    # 9.24 detector. There is no known safe earlier release: exclude the engine
    # until the 9.25.1 fix, without a speculative lower version bound.
    # No hidden layout conversion is attempted.
    return {
        6: f"cuDNN {cudnn.backend_version_string()} engine 6 returns incorrect gradients for SM90 THD SDPA backward "
        "with 192 < d_qk <= 256 and 64 < d_v <= 128; the ragged tile mapping is fixed in cuDNN 9.25.1"
    }
