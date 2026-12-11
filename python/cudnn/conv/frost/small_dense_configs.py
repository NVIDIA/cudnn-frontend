# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small-spatial dense convolution declarations and persisted configurations."""

from math import prod

import cudnn

from .configs import Config, ConfigSchema, KnobAxis, Variant
from .selector import FamilySelector

# KERNEL_CFG selects a module. Axis meanings and variant ids are append-only.
MODULES = ("tree_reduction", "direct_reduction", "vectorized_direct_reduction", "implicit_gemm_split_k", "pointwise_prefetch")


def _axis(name, knob, values):
    return KnobAxis(name, knob, values, values[0])


def _reduction_axes(lanes, threads, vectors=(), accumulators=()):
    k = cudnn.knob_type
    axes = (_axis("lanes", k.TILE_ROWS, lanes), _axis("threads", k.BLOCK_SIZE, threads))
    if vectors:
        axes += (_axis("vector", k.LOAD_SIZE, vectors),)
    if accumulators:
        axes += (_axis("accumulators", k.ARRAY_SIZE_PER_THREAD, accumulators),)
    return axes


SCHEMA = ConfigSchema(
    (
        Variant(0, _reduction_axes((16, 8), (32,), (4, 8), (4,))),
        Variant(1, _reduction_axes((16, 32), (64, 128, 32))),
        Variant(2, _reduction_axes((32,), (32,), (8,))),
        Variant(
            3,
            (
                _axis("warps_m", cudnn.knob_type.WARPS_M, (1,)),
                _axis("warps_n", cudnn.knob_type.WARPS_N, (1, 2)),
                _axis("rows", cudnn.knob_type.TILE_ROWS, (16,)),
                _axis("cols", cudnn.knob_type.TILE_COLS, (32, 16)),
                _axis("split", cudnn.knob_type.SPLIT_K, (16, 8)),
                _axis("vector", cudnn.knob_type.LOAD_SIZE, (1, 2)),
                _axis("threads", cudnn.knob_type.BLOCK_SIZE, (128,)),
            ),
        ),
        Variant(4, _reduction_axes((16, 4), (128,), (4, 8))),
    )
)


def _reduction(variant, lanes, threads, vector=None, accumulators=None):
    values = (("lanes", lanes), ("threads", threads))
    if vector is not None:
        values += (("vector", vector),)
    if accumulators is not None:
        values += (("accumulators", accumulators),)
    return Config(variant, values)


def _split(warps_n, cols, split, vector):
    return Config(3, (("warps_m", 1), ("warps_n", warps_n), ("rows", 16), ("cols", cols), ("split", split), ("vector", vector), ("threads", 128)))


# Only these combinations have native qualification. Axis domains alone must
# not admit the remaining Cartesian products. Enumeration order is not an ABI.
ADMITTED_CONFIGS = (
    _reduction(0, 16, 32, 4, 4),
    _reduction(0, 16, 32, 8, 4),
    _reduction(0, 8, 32, 8, 4),
    _reduction(1, 16, 64),
    _reduction(1, 32, 128),
    _reduction(1, 32, 32),
    _reduction(2, 32, 32, 8),
    _split(1, 32, 16, 1),
    _split(2, 16, 8, 2),
    _reduction(4, 16, 128, 4),
    _reduction(4, 4, 128, 8),
)


def kernel_spec(config):
    """Translate public tuning meanings into the native constructor arguments.

    Reduction TILE_ROWS counts lanes reducing one output; ARRAY_SIZE_PER_THREAD
    counts independent accumulators. For split-K, TILE_ROWS/COLS are each warp's
    output tile extents, and BLOCK_SIZE controls the separate epilogue CTA.
    """
    SCHEMA.validate(config)
    if config not in ADMITTED_CONFIGS:
        raise ValueError("configuration is not an admitted knob combination")
    if config.variant == 3:
        settings = (
            config.get("warps_m"),
            config.get("warps_n"),
            config.get("cols") // 8,
            config.get("rows") // 16,
            config.get("split"),
            config.get("vector"),
            config.get("threads"),
        )
    else:
        settings = (config.get("lanes"), config.get("threads"), True)
        if config.variant != 1:
            settings += (config.get("vector"),)
        if config.variant == 0:
            settings += (config.get("accumulators"),)
    return MODULES[config.variant], settings


def require_supported(facts):
    """Refuse unsupported declarations before importing or compiling a kernel."""
    if facts.groups != 1 or facts.depthwise:
        raise ValueError("requires dense convolution with groups one")
    if facts.convolution_mode != cudnn._pybind_module.convolution_mode.CROSS_CORRELATION:
        raise ValueError("requires cross-correlation")
    if facts.image.data_type not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        raise ValueError("requires FP16 or BF16 operands")
    if any(t.data_type != facts.image.data_type for t in facts.bindings):
        raise ValueError("requires matching operand dtypes")
    if any(dtype != cudnn.data_type.FLOAT for dtype in facts.intermediate_dtypes):
        raise ValueError("requires FP32 virtual intermediates")
    if facts.weight.dim[2:] not in ((1, 1), (3, 3)):
        raise ValueError("requires square 1x1 or 3x3 filters")
    if facts.dilation != (1, 1):
        raise ValueError("requires dilation one")
    if facts.stride not in ((1, 1), (2, 2)):
        raise ValueError("requires equal spatial stride one or two")
    if facts.pre_padding != facts.post_padding or any(p not in (0, 1) for p in facts.pre_padding):
        raise ValueError("requires symmetric pre/post padding in 0..1")
    n, ci, hi, wi = facts.image.dim
    co = facts.output.dim[1]
    if not (1 <= n <= 8 and 4 <= hi <= 16 and 4 <= wi <= 16 and 64 <= ci <= 512 and 4 <= co <= 160):
        raise ValueError("declaration is outside the small-dense size envelope")
    if facts.device_cc not in ((9, 0), (10, 0), (10, 3), (10, 7)):
        raise ValueError("requires SM90, SM100, SM103 or SM107")


def indices_safe(facts, config):
    """Bound rounded tiles, reduction tails, halo addresses and split scratch.

    Masked lanes still evaluate coordinates. Use Python integers for these
    conservative bounds before a kernel narrows them to 32-bit indices.
    """
    n, ci, hi, wi = facts.image.dim
    _, co, ho, wo = facts.output.dim
    r, s = facts.weight.dim[2:]
    sh, sw = facts.stride
    ph, pw = facts.pre_padding
    if min(n, ci, hi, wi, co, ho, wo) <= 0:
        return False
    module, settings = kernel_spec(config)
    work, reduction = n * ho * wo * co, r * s * ci
    if module == "implicit_gemm_split_k":
        wm, wn, tn, tm, split, vector, threads = settings
        rows = -(-(n * ho * wo) // (16 * wm * tm)) * (16 * wm * tm)
        columns = -(-co // (8 * wn * tn)) * (8 * wn * tn)
        rounded_k = -(-reduction // (16 * split)) * 16 * split
        scratch = split * rows * co + columns
        rounded_output = -(-work // (vector * threads)) * vector * threads
    else:
        lanes, threads = settings[:2]
        vector = settings[3] if len(settings) > 3 else 2
        rounded_output = -(-work // (threads // lanes)) * (threads // lanes)
        rows = -(-rounded_output // co)
        columns = co
        rounded_k = -(-reduction // (lanes * vector)) * lanes * vector
        scratch = 0
    nmax = (rows - 1) // (ho * wo)
    ihmax = (ho - 1) * sh + (rounded_k - 1) // (s * ci) - ph
    iwmax = (wo - 1) * sw + s - 1 - pw
    xmax = ((nmax * hi + ihmax) * wi + iwmax) * ci + ci - 1
    xmin = (-ph * wi - pw) * ci
    wmax = columns * reduction + rounded_k
    return -(2**31) <= xmin and max(xmax, wmax, rounded_output, scratch, *(prod(t.dim) for t in facts.bindings)) < 2**31


def legal(facts, config):
    require_supported(facts)
    SCHEMA.validate(config)
    if config not in ADMITTED_CONFIGS:
        return False
    module, settings = kernel_spec(config)
    ci, co = facts.image.dim[1], facts.output.dim[1]
    if facts.device_cc == (9, 0) and module != "implicit_gemm_split_k":
        return False
    if module == "implicit_gemm_split_k":
        split, vector = settings[4:6]
        if co % 2 or co % vector or split > -(-prod(facts.weight.dim[1:]) // 16):
            return False
    elif module != "direct_reduction":
        if ci % settings[3]:
            return False
        if module == "pointwise_prefetch" and (facts.weight.dim[2:] != (1, 1) or facts.stride != (1, 1) or facts.pre_padding != (0, 0)):
            return False
    return indices_safe(facts, config)


def preferred_config(facts):
    """Choose a measured schedule from broad output-size regions.

    Training evidence and the measured envelope are recorded in placement.py.
    """
    if facts.device_cc == (9, 0):
        return _split(1, 32, 16, 1)
    output_elements = prod(facts.output.dim)
    if facts.weight.dim[2:] == (1, 1) and facts.stride == (1, 1) and facts.pre_padding == (0, 0):
        return _reduction(4, 4, 128, 8) if output_elements >= 32768 else _reduction(4, 16, 128, 4)
    if facts.weight.dim[2:] == (3, 3) and output_elements <= 4096:
        return _reduction(0, 16, 32, 8, 4)
    return _reduction(0, 8, 32, 8, 4)


def choose(facts):
    require_supported(facts)
    options = (
        preferred_config(facts),
        _reduction(4, 16, 128, 4),
        _reduction(0, 16, 32, 4, 4),
        _split(1, 32, 16, 1),
        _split(2, 16, 8, 2),
        _reduction(1, 16, 64),
        _reduction(1, 32, 128),
        _reduction(0, 16, 32, 8, 4),
        _reduction(0, 8, 32, 8, 4),
        _reduction(1, 32, 32),
        _reduction(2, 32, 32, 8),
        _reduction(4, 4, 128, 8),
    )
    return [config for config in dict.fromkeys(options) if legal(facts, config)][:4]


def measured_placement(facts, config):
    """Whether the preferred schedule is inside the public training envelope.

    Interpolate within measured dimension ranges, with the training alignment
    and equal spatial padding. Membership never widens native support.
    SM103 uses the SM100 envelope without native timing measurements.
    """
    n, ci, h, w = facts.image.dim
    co = facts.output.dim[1]
    if facts.device_cc not in ((10, 0), (10, 3), (10, 7)) or ci % 8 or len(set(facts.pre_padding)) != 1:
        return False
    if not (1 <= n <= 8 and 64 <= ci <= 512 and 4 <= co <= 160 and 4 <= h <= 16 and 4 <= w <= 16):
        return False
    try:
        return legal(facts, config) and config == preferred_config(facts)
    except ValueError:
        return False


SELECTOR = FamilySelector(SCHEMA, choose, legal)
