# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Depthwise declarations and stable performance knobs; no kernel imports."""

from math import prod
import cudnn
from .configs import Config, ConfigSchema, KnobAxis, Variant
from .selector import FamilySelector


def _reuse_axes(rows, cols, threads, vectors):
    k = cudnn.knob_type
    return (
        KnobAxis("rows", k.TILE_ROWS, rows, rows[0]),
        KnobAxis("cols", k.TILE_COLS, cols, cols[0]),
        KnobAxis("threads", k.BLOCK_SIZE, threads, threads[0]),
        KnobAxis("vector", k.LOAD_SIZE, vectors, vectors[0]),
    )


SCHEMA = ConfigSchema(
    (
        Variant(0, _reuse_axes((2, 4, 8), (1, 2), (64, 128), (2, 4))),
        Variant(1, _reuse_axes((2, 4, 8), (1, 2), (64, 128), (2, 4))),
        Variant(2, _reuse_axes((4, 8), (2, 4), (64,), (4,))),
        Variant(3, (KnobAxis("threads", cudnn.knob_type.BLOCK_SIZE, (128,), 128), KnobAxis("repeat", cudnn.knob_type.ARRAY_SIZE_PER_THREAD, (1, 2), 1))),
    )
)


def require_supported(facts):
    """Refuse before JIT; the shared analyzer has checked storage and precision."""
    if not facts.depthwise:
        raise ValueError("requires depthwise convolution")
    if facts.channel_multiplier != 1:
        raise ValueError("requires channel multiplier one")
    for name in ("bias", "residual", "relu"):
        if getattr(facts, name):
            raise ValueError(f"depthwise {name} is not implemented; only plain convolution is supported")
    if facts.convolution_mode != cudnn._pybind_module.convolution_mode.CROSS_CORRELATION:
        raise ValueError("requires cross-correlation")
    if facts.weight.dim[2:] not in ((3, 3), (5, 5)):
        raise ValueError("requires square 3x3 or 5x5 filters")
    if facts.dilation != (1, 1):
        raise ValueError("requires dilation one")
    if facts.stride not in ((1, 1), (2, 2)):
        raise ValueError("requires equal spatial stride one or two")
    if facts.pre_padding != facts.post_padding or any(p not in (0, 1, 2) for p in facts.pre_padding):
        raise ValueError("requires symmetric pre/post padding in 0..2")
    n, c, h, w = facts.image.dim
    if not (1 <= n <= 32 and 32 <= c <= 1152 and 7 <= h <= 384 and 7 <= w <= 640):
        raise ValueError("declaration is outside the depthwise size envelope")


def indices_safe(facts, config):
    """Bound even masked threads' intermediate element offsets before narrowing.

    Tensor sizes alone omit rounded CTAs, rounded spatial tiles and halo
    addresses. Python integers evaluate these bounds without overflow.
    """
    n, c, hi, wi = facts.image.dim
    _, _, ho, wo = facts.output.dim
    r, s = facts.weight.dim[2:]
    sh, sw = facts.stride
    ph, pw = facts.pre_padding
    threads = config.get("threads")
    if min(n, c, hi, wi, ho, wo) <= 0:
        return False
    if config.variant == 3:
        block_work = threads * config.get("repeat")
        work = n * ho * wo * c
        zmax = ((work + block_work - 1) // block_work) * block_work - 1
        nmax = zmax // (c * wo * ho)
        ohmax, owmax = ho - 1, wo - 1
        ymax = zmax
    else:
        th, tw, cv = config.get("rows"), config.get("cols"), config.get("vector")
        if c % cv:
            return False
        nh, nw, nc = (ho + th - 1) // th, (wo + tw - 1) // tw, c // cv
        work = n * nh * nw * nc
        zmax = ((work + threads - 1) // threads) * threads - 1
        nmax = zmax // (nh * nw * nc)
        ohmax, owmax = nh * th - 1, nw * tw - 1
        ymax = ((nmax * ho + ohmax) * wo + owmax) * c + c - 1
    ihmax, iwmax = ohmax * sh + r - 1 - ph, owmax * sw + s - 1 - pw
    xmax = ((nmax * hi + ihmax) * wi + iwmax) * c + c - 1
    xmin = (-ph * wi - pw) * c
    return -(2**31) <= xmin and max(zmax, xmax, ymax, *(prod(t.dim) for t in facts.bindings)) < 2**31


def legal(facts, config):
    require_supported(facts)
    if config.variant == 2 and (config.get("rows"), config.get("cols")) == (8, 2):
        return False
    return indices_safe(facts, config)


def _reuse(variant, rows, cols, threads, vector):
    return Config(variant, (("rows", rows), ("cols", cols), ("threads", threads), ("vector", vector)))


def _fitted_candidates(facts):
    """Shallow size rules fitted on public synthetic convolutions.

    SM103 uses the SM100 ordering and placement thresholds, not re-measured.
    Keep rule thresholds and order separate from native legality.
    """
    n, c, h, _ = facts.image.dim
    if facts.device_cc == (10, 7):
        if n <= 8:
            if h <= 7:
                return [_reuse(1, 8, 2, 128, 2), _reuse(1, 8, 2, 64, 2), _reuse(0, 8, 1, 64, 2), _reuse(0, 8, 2, 128, 2)]
            if c <= 64:
                return [_reuse(0, 4, 2, 64, 4), _reuse(0, 4, 2, 128, 4), _reuse(0, 4, 2, 128, 2), _reuse(1, 8, 2, 64, 4)]
            return [_reuse(0, 4, 2, 64, 2), _reuse(0, 4, 2, 128, 2), _reuse(0, 8, 1, 128, 2), _reuse(0, 8, 1, 64, 2)]
        return [_reuse(0, 8, 2, 64, 2), _reuse(0, 8, 2, 128, 2), _reuse(0, 4, 2, 64, 4), _reuse(0, 4, 2, 64, 2)]
    if facts.stride[0] <= 1:
        if c <= 192:
            if h <= 112:
                return [_reuse(0, 4, 2, 128, 4), _reuse(0, 4, 2, 64, 4), _reuse(1, 8, 2, 64, 4), _reuse(1, 8, 2, 128, 4)]
            return [_reuse(1, 8, 2, 64, 4), _reuse(1, 8, 2, 128, 4), _reuse(0, 4, 2, 64, 4), _reuse(0, 4, 2, 128, 4)]
        return [_reuse(0, 8, 2, 64, 2), _reuse(0, 8, 2, 128, 2), _reuse(0, 2, 2, 128, 2), _reuse(1, 4, 2, 64, 2)]
    if n <= 2:
        return [_reuse(0, 8, 2, 64, 2), _reuse(0, 8, 2, 128, 2), _reuse(2, 8, 4, 64, 4), _reuse(0, 4, 2, 64, 2)]
    if facts.weight.dim[2] <= 3:
        return [_reuse(0, 2, 2, 128, 2), _reuse(0, 2, 2, 64, 2), _reuse(0, 2, 1, 128, 2), _reuse(1, 2, 1, 128, 2)]
    return [_reuse(1, 4, 2, 64, 4), _reuse(2, 4, 2, 64, 4), _reuse(0, 4, 1, 128, 2), _reuse(0, 4, 1, 64, 2)]


def choose(facts):
    require_supported(facts)
    # Preserve the fitted order, then fill channel-tail gaps with legal
    # fallbacks. These fallbacks make no measured performance claim.
    options = _fitted_candidates(facts) + [
        _reuse(0, 4, 2, 128, 4),
        _reuse(1, 4, 2, 128, 4),
        _reuse(2, 4, 4, 64, 4),
        _reuse(0, 4, 2, 128, 2),
        Config(3, (("threads", 128), ("repeat", 1))),
        Config(3, (("threads", 128), ("repeat", 2))),
    ]
    return list(dict.fromkeys(config for config in options if legal(facts, config)))[:4]


def measured_placement(facts, config):
    """Whether this fitted candidate is inside the public measurement envelope.

    Membership does not decide LEAD/TRAIL; placement owns that performance policy.
    """
    if facts.device_cc not in ((10, 0), (10, 3), (10, 7)) or facts.image.dim[1] % 16 or len(set(facts.pre_padding)) != 1:
        return False
    try:
        return legal(facts, config) and config in _fitted_candidates(facts)
    except ValueError:
        return False


SELECTOR = FamilySelector(SCHEMA, choose, legal)
