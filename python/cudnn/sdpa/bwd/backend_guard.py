# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Version-bounded exclusions for measured backend backward correctness defects."""

RAGGED_TILE_MAPPING_FIXED_IN = 92501
FULLY_MASKED_ROW_DQ_FIXED_IN = 92900
SHORT_KV_BIAS_DQ_FIXED_IN = 93000


def backend_engine_guard(graph, facts):
    """Keep the affected engines off a graph; preserve other backend candidates."""
    if facts is None or facts.invalid is not None or not facts.is_backward or facts.is_fp8 or facts.is_mxfp8:
        return {}
    return {**_sm90_ragged_tile_mapping(facts), **_sm100_d256_bias(facts)}


def _sm90_ragged_tile_mapping(facts):
    import cudnn

    if facts.device_cc != (9, 0) or not facts.thd:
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


def _sm100_d256_bias(facts):
    import cudnn

    if facts.device_cc not in ((10, 0), (10, 3)) or not facts.has_bias or facts.d_qk != 256 or facts.d_v != 256:
        return {}
    # Engine 5, the d256 backward on these parts, writes non-finite dQ with a bias:
    #  - s_kv < 128: in rows that attend to keys too, with any bias values (even all zeros), before 9.30.0;
    #  - s_kv >= 128: in query rows whose bias masks every key, before 9.29.0. Which rows those are depends on
    #    the bias values, so every bias graph of the shape is excluded.
    # dK, dV and the forward output stay finite.
    if facts.s_kv < 128:
        fixed_in, where, fix = SHORT_KV_BIAS_DQ_FIXED_IN, "with s_kv < 128", "9.30.0"
    else:
        fixed_in, where, fix = FULLY_MASKED_ROW_DQ_FIXED_IN, "for fully masked query rows", "9.29.0"
    if cudnn.backend_version() >= fixed_in:
        return {}
    return {
        5: f"cuDNN {cudnn.backend_version_string()} engine 5 returns non-finite dQ {where} in SM100/SM103 SDPA "
        f"backward with a bias and d_qk = d_v = 256; fixed in cuDNN {fix}"
    }
