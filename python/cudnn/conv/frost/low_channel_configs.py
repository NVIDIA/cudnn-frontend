# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finite low-channel configurations and declaration-only legality checks."""

from math import prod

import cudnn

from .configs import Config, ConfigSchema, KnobAxis, Variant
from .selector import FamilySelector

# Variant IDs remain stable when a module is retired from public replay.
MODULES = {
    0: "low_channel",
    1: "low_channel_prefetch_vec",
    2: "low_channel_rowpad_pf",
    4: "low_channel_window",
    8: "conv_tcgen_unsigned",
}


def _mma(variant, wm, wn, tn, tm, prefetch=None):
    values = (("warps_m", wm), ("warps_n", wn), ("tile_m", 16 * wm * tm), ("tile_n", 8 * wn * tn))
    if prefetch is not None:
        values += (("stages", prefetch),)
    return Config(variant, values)


def _tcgen(variant, bk, mt, nt=64, row=False):
    # TILEK is in bytes, as in the shared FROST GEMM vocabulary.
    return Config(variant, (("tile_k", 2 * bk), ("tile_m", 128 * mt), ("tile_n", nt), ("row", int(row))))


PREFETCH = _mma(1, 1, 1, 4, 1)
WINDOW = _mma(4, 1, 1, 2, 2, 3)
TCGEN_FLAT = _tcgen(8, 32, 1, 32)
TCGEN_ROW = _tcgen(8, 32, 1, 64, True)

CATALOG = (
    _mma(0, 1, 1, 4, 2),
    _mma(0, 4, 1, 4, 1),
    PREFETCH,
    _mma(2, 1, 1, 2, 4),
    WINDOW,
    _mma(4, 1, 1, 4, 2, 3),
    _mma(4, 4, 1, 4, 2, 3),
    TCGEN_FLAT,
    TCGEN_ROW,
)

_KNOBS = {
    "warps_m": cudnn.knob_type.WARPS_M,
    "warps_n": cudnn.knob_type.WARPS_N,
    "tile_m": cudnn.knob_type.TILE_M,
    "tile_n": cudnn.knob_type.TILE_N,
    "tile_k": cudnn.knob_type.TILEK,
    "stages": cudnn.knob_type.STAGES,
    "row": cudnn.knob_type.IDX_MODE,
}


def _variant(number):
    configs = [config for config in CATALOG if config.variant == number]
    return Variant(
        number, tuple(KnobAxis(name, _KNOBS[name], tuple(sorted({config.get(name) for config in configs})), value) for name, value in configs[0].values)
    )


SCHEMA = ConfigSchema(tuple(_variant(number) for number in MODULES))


def kernel_spec(config):
    """Translate public tile extents to the selected kernel's constructor ABI."""
    if config.variant < 5:
        wm, wn = config.get("warps_m"), config.get("warps_n")
        settings = (wm, wn, config.get("tile_n") // (8 * wn), config.get("tile_m") // (16 * wm))
        if config.variant == 4:
            settings += (config.get("stages"),)
    else:
        bk, mt = config.get("tile_k") // 2, config.get("tile_m") // 128
        settings = (bk, mt, config.get("tile_n"), bool(config.get("row")), 0)
    return MODULES[config.variant], settings


def require_supported(facts):
    if facts.groups != 1:
        raise ValueError("requires groups one")
    if facts.residual is not None:
        raise ValueError("low-channel residual is not supported")
    if facts.bias is not None and facts.bias.data_type != facts.image.data_type:
        raise ValueError("low-channel bias requires the input storage dtype")
    if any(dtype != cudnn.data_type.FLOAT for dtype in facts.intermediate_dtypes):
        raise ValueError("low-channel intermediate rounding requires FP32 intermediates")
    if facts.convolution_mode != cudnn._pybind_module.convolution_mode.CROSS_CORRELATION:
        raise ValueError("requires cross-correlation")
    if facts.weight.dim[2:] not in ((3, 3), (7, 7)):
        raise ValueError("requires square 3x3 or 7x7 filters")
    if facts.dilation != (1, 1):
        raise ValueError("requires dilation one")
    if facts.stride not in ((1, 1), (2, 2)):
        raise ValueError("requires equal spatial stride one or two")
    if facts.pre_padding != facts.post_padding or facts.pre_padding not in ((0, 0), (1, 1)):
        raise ValueError("requires equal symmetric padding zero or one")
    n, ci, h, w = facts.image.dim
    co = facts.weight.dim[0]
    if not (1 <= n <= 512 and 1 <= ci <= 32 and 4 <= co <= 64 and co % 2 == 0 and 32 <= h <= 1024 and 32 <= w <= 1024):
        raise ValueError("declaration is outside the low-channel size envelope")


def indices_safe(facts, config):
    """Bound rounded tiles, masked halo coordinates and physical launch grids."""
    n, ci, hi, wi = facts.image.dim
    _, co, ho, wo = facts.output.dim
    if min(n, ci, hi, wi, co, ho, wo) <= 0:
        return False
    r, s = facts.weight.dim[2:]
    sh, sw = facts.stride
    ph, pw = facts.pre_padding
    bm, bn = config.get("tile_m"), config.get("tile_n")
    row = config.variant >= 5 and config.get("row")
    gx = ((wo if row else n * ho * wo) + bm - 1) // bm
    gy, gz = (n * ho, (co + bn - 1) // bn) if row else ((co + bn - 1) // bn, 1)
    if gx >= 2**31 or max(gy, gz) > 65535:
        return False
    mmax = gx * bm - 1
    nmax = n - 1 if row else mmax // (ho * wo)
    owmax = mmax if row else wo - 1
    # Register windows prefetch a rounded reduction range, including masked
    # lanes beyond the logical filter. Row-padded variants have separate rows.
    reduction_step = config.get("tile_k") // 2 if config.variant >= 5 else (16 * config.get("stages") if config.variant == 4 else 16)
    kmax = ((r * s * ci + reduction_step - 1) // reduction_step) * reduction_step - 1
    khmax = max(r - 1, kmax // (s * ci))
    ihmax, iwmax = (ho - 1) * sh + khmax - ph, owmax * sw + s - 1 - pw
    xmax = ((nmax * hi + ihmax) * wi + iwmax) * ci + ci - 1
    xmin = (-ph * wi - pw) * ci
    ymax = ((n - 1) * ho * wo + (ho - 1) * wo + mmax) * co + bn - 1 if row else (mmax + 1) * co + bn - 1
    wmax = (((co + bn - 1) // bn) * bn - 1) * r * s * ci + kmax
    return -(2**31) <= xmin and max(xmax, ymax, wmax, *(prod(t.dim) for t in facts.bindings)) < 2**31


def legal(facts, config):
    require_supported(facts)
    if config not in CATALOG:
        return False
    ci, co = facts.image.dim[1], facts.weight.dim[0]
    if config.variant not in (0, 2) and co % 8:
        return False
    if config.variant == 8 and ci % 4:
        return False
    return indices_safe(facts, config)


def _fitted_candidates(facts):
    """Rank the four picks fitted on 64 public cells (seed 208811).

    Register windows cover 3x3 at Ci<=16; prefetch handles short per-sample grids
    or small Ci/spatial extents. Larger 7x7 grids use flattened tcgen05 tiles,
    or row-local tiles at Co64. The fit combines warm/flushed regret on SM100
    and SM107; the independent validation/hold-out do not tune this ordering.
    Ranking uses per-sample geometry so changing batch neighbors preserves the
    selected reduction algorithm. SM103 shares legal candidates but remains
    TRAIL without native qualification.
    """
    _, ci, h, w = facts.image.dim
    _, co, ho, wo = facts.output.dim
    if facts.weight.dim[2] == 3 and ci <= 16:
        first = WINDOW
    elif (ho * wo <= 32768 and co <= 32) or (ci <= 8 and max(h, w) <= 128):
        first = PREFETCH
    else:
        first = TCGEN_ROW if co >= 64 else TCGEN_FLAT
    return list(dict.fromkeys((first, TCGEN_FLAT, TCGEN_ROW, PREFETCH, WINDOW)))


def choose(facts):
    require_supported(facts)
    options = _fitted_candidates(facts) + list(CATALOG)
    return list(dict.fromkeys(config for config in options if legal(facts, config)))[:4]


def measured_placement(facts, config):
    """Per-sample training envelope, with batch-dependent launch safety checks."""
    _, ci, h, w = facts.image.dim
    co = facts.weight.dim[0]
    if facts.device_cc not in ((10, 0), (10, 7)):
        return False
    if not (4 <= ci <= 32 and ci % 4 == 0 and 16 <= co <= 64 and co % 16 == 0 and 48 <= h <= 288 and 48 <= w <= 288):
        return False
    try:
        return legal(facts, config) and config in _fitted_candidates(facts)
    except ValueError:
        return False


SELECTOR = FamilySelector(SCHEMA, choose, legal)
