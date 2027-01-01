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

# Backend engine 6 (cc 9.0) returns a wrong dQ, and with fewer KV heads than query heads a wrong dK, for a deterministic
# f16 / bf16 dense backward whose head pair is inside 128 < D_QK <= 192, 64 < D_V <= 128 other than (192, 128), when a
# key right of the top-left diagonal is visible: no causal mask, a widened right band, or a bottom-right diagonal with
# S_kv != S_q. A causal mask on the top-left diagonal, the pair (192, 128), packed graphs and the same graphs without
# the deterministic request are right.
DETERMINISTIC_DENSE_DQ_ENGINES = {(9, 0): (6,)}
# First backend version that returns the right gradients; None while no such version is known. The detector is
# test_sdpa_bwd_backend_guard.py::test_deterministic_dense_dq_guard_is_current.
DETERMINISTIC_DENSE_DQ_FIXED_IN: Optional[int] = None

# Backend engine 7 on cc 12.0 is proposed for MXFP8 backward with d_qk <= 128 and d_v <= 128, then fails NVRTC
# compilation during cudnnFinalize (CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED). cc 12.1 is unmeasured and is not
# listed here.
SM120_MXFP8_BWD_NVRTC_ENGINES = {(12, 0): (7,)}
SM120_MXFP8_BWD_NVRTC_MAX_D = 128
# First backend version that builds engine 7 for MXFP8 backward on cc 12.0; None while no such version is known. The
# detector is test_sdpa_bwd_backend_guard.py::test_sm120_mxfp8_nvrtc_guard_is_current.
SM120_MXFP8_BWD_NVRTC_FIXED_IN: Optional[int] = None


def _sm120_mxfp8_nvrtc_engine_guard(facts):
    import cudnn

    engines = SM120_MXFP8_BWD_NVRTC_ENGINES.get(facts.device_cc, ())
    if not engines or not facts.is_mxfp8:
        return {}
    if facts.d_qk > SM120_MXFP8_BWD_NVRTC_MAX_D or facts.d_v > SM120_MXFP8_BWD_NVRTC_MAX_D:
        return {}
    if SM120_MXFP8_BWD_NVRTC_FIXED_IN is not None and cudnn.backend_version() >= SM120_MXFP8_BWD_NVRTC_FIXED_IN:
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} fails NVRTC compilation for MXFP8 SDPA backward "
        f"with d_qk <= {SM120_MXFP8_BWD_NVRTC_MAX_D} and d_v <= {SM120_MXFP8_BWD_NVRTC_MAX_D} on cc {facts.device_cc[0]}.{facts.device_cc[1]}"
        for engine in engines
    }


def _deterministic_dense_dq_engine_guard(facts):
    import cudnn

    engines = DETERMINISTIC_DENSE_DQ_ENGINES.get(facts.device_cc, ())
    if not engines or not facts.deterministic or facts.thd or facts.is_fp8 or facts.is_mxfp8:
        return {}
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if not (128 < facts.d_qk <= 192 and 64 < facts.d_v <= 128) or (facts.d_qk, facts.d_v) == (192, 128):
        return {}
    if facts.causal and (not facts.bottom_right or facts.s_q == facts.s_kv):
        return {}
    if DETERMINISTIC_DENSE_DQ_FIXED_IN is not None and cudnn.backend_version() >= DETERMINISTIC_DENSE_DQ_FIXED_IN:
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} returns incorrect gradients for deterministic dense SDPA backward "
        "with 128 < d_qk <= 192 and 64 < d_v <= 128 (other than 192 / 128) unless the mask is causal on the top-left diagonal; "
        "other engines serve this graph"
        for engine in engines
    }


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


# The native SM100 backward engine (global id 5) refuses a ragged graph with more sequences than its batch remap step holds. The
# plan builds; only execute fails ("b > REMAP_MAX_BATCH"), so the engine has to be kept off the graph at planning. Only a FROST
# row can take over, and the reason names what every such row needs.
THD_REMAP_MAX_BATCH = 4096
THD_REMAP_BATCH_ENGINES = {(10, 0): (5,), (10, 3): (5,)}
THD_REMAP_BATCH_SINCE = 92500
# First backend version without the limit. Fixed in 9.30.0.42; every 9.30.0 build reports 93000, so the bound is the next
# version and later 9.30.0 builds stay guarded. test_sdpa_thd_batch_guard.py::test_limit_is_current re-measures it.
THD_REMAP_BATCH_FIXED_IN: Optional[int] = 93001


def _thd_remap_batch_engine_guard(facts):
    import cudnn

    if not facts.thd or facts.is_fp8 or facts.is_mxfp8 or facts.b <= THD_REMAP_MAX_BATCH:
        return {}
    if facts.shape_overrides:  # the declared batch does not say how many sequences a call runs
        return {}
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    version = cudnn.backend_version()
    if version < THD_REMAP_BATCH_SINCE or (THD_REMAP_BATCH_FIXED_IN is not None and version >= THD_REMAP_BATCH_FIXED_IN):
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} runs at most {THD_REMAP_MAX_BATCH} sequences of a ragged SDPA backward graph, "
        f"this one has {facts.b} (NVIDIA/cudnn-frontend#4147); FROST needs at least this: up to 65535 sequences, packed operands with ragged Stats, "
        "no dropout, and both max_total_seq_len_q and max_total_seq_len_kv declared"
        for engine in THD_REMAP_BATCH_ENGINES.get(facts.device_cc, ())
    }


# The native SM100 / SM107 backward engines scale dQ and dK by an extra (1 - p) for f16 / bf16 SDPA backward with dropout
# and a bias or ALiBi (dV is right). Measured on cc 10.0 for engine 5 in 9.24.0.43, 9.29.0.40 and 9.30.0.39; 9.30.0.42 is
# right. Dropout without a bias or ALiBi is right. Engine 17 on cc 10.7 is guarded on the backend team's report. No other
# engine, and no FROST row, serves such a graph on these devices, so it is declined. Every 9.30.0 build reports 93000, so
# the bound is the next version and 9.30.0.42 stays guarded.
DROPOUT_BIAS_GRAD_ENGINES = {(10, 0): (5,), (10, 3): (5,), (10, 7): (17,)}
# First backend version without the defect. test_sdpa_dropout_backend_guard.py::test_dropout_bias_guard_is_current
# re-measures it.
DROPOUT_BIAS_GRAD_FIXED_IN: Optional[int] = 93001


def _dropout_bias_engine_guard(facts):
    import cudnn

    if not facts.has_dropout or not (facts.has_bias or facts.has_alibi) or facts.device_cc not in DROPOUT_BIAS_GRAD_ENGINES:
        return {}
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return {}
    if DROPOUT_BIAS_GRAD_FIXED_IN is not None and cudnn.backend_version() >= DROPOUT_BIAS_GRAD_FIXED_IN:
        return {}
    return {
        engine: f"cuDNN {cudnn.backend_version_string()} engine {engine} scales dQ and dK by an extra (1 - p) for SDPA backward with "
        "dropout and a bias or ALiBi (fixed in 9.30.0.42, which reports the same version 9.30.0 and so stays guarded); no other "
        "engine serves this graph"
        for engine in DROPOUT_BIAS_GRAD_ENGINES[facts.device_cc]
    }


def backend_engine_guard(graph, facts):
    """Keep the affected engines off a graph; preserve other backend candidates."""
    if facts is None or facts.invalid is not None or not facts.is_backward:
        return {}
    excluded = _ragged_tile_mapping_engine_guard(facts)
    for guard in (
        _nonpositive_scale_engine_guard,
        _deterministic_dense_dq_engine_guard,
        _sm120_mxfp8_nvrtc_engine_guard,
        _thd_remap_batch_engine_guard,
        _dropout_bias_engine_guard,
    ):
        for engine, reason in guard(facts).items():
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
