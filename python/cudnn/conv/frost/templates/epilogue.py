# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared elementwise epilogues for the Frost convolution templates."""

import cutlass
import cutlass.cute as cute
from cutlass import testing

from ..epilogue_contract import (
    BACKWARD_EPILOGUE_ATTRS as _BACKWARD_EPILOGUE_ATTRS,
    SUPPORTED_BACKWARD_EPILOGUES,
    SUPPORTED_UNARY_EPILOGUES,
    UNARY_EPILOGUE_ATTRS as _UNARY_EPILOGUE_ATTRS,
)

_LOG2E = 1.4426950408889634
_HALF_LOG2E = 0.7213475204444817
_TWO_LOG2E = 2.8853900817779268
_INV_SQRT2 = 0.7071067811865476
_INV_SQRT_2PI = 0.3989422804014327
_SQRT_2_OVER_PI = 0.7978845608028654
_GELU_TANH_COEFF = 0.044715
_GELU_TANH_DERIV_COEFF = 3.0 * _GELU_TANH_COEFF
# Largest finite FP32: the default RELU upper clip lowered by the frontend when none is set.
_FLT_MAX = 3.4028234663852886e38


def _full_like(x, value: float):
    filled = cutlass.full_like(x, cutlass.Float32(value))
    if isinstance(x, cute.TensorSSA):
        # cutlass.full_like returns a raw vector MLIR value for TensorSSA.
        # Reattach the fragment metadata so both TensorSSA arithmetic and the
        # cute.math helpers recognize it as a vector operand.
        return cute.TensorSSA(filled, x.shape, x.dtype)
    return filled


def _exp(x):
    return cute.math.exp2(x * _full_like(x, _LOG2E), fastmath=True)


def _sigmoid(x):
    return cute.math.rcp(_full_like(x, 1.0) + _exp(-x), approx=True, ftz=True)


def _tanh(x):
    # Native vector tanh currently fails during lowering. This equivalent
    # exp2/rcp form is also used by the Frost GEMM epilogue code generator.
    one = _full_like(x, 1.0)
    two = _full_like(x, 2.0)
    return one - two * cute.math.rcp(cute.math.exp2(x * _full_like(x, _TWO_LOG2E), fastmath=True) + one, approx=True, ftz=True)


def _elu(x):
    zero = _full_like(x, 0.0)
    return cute.math.max(x, zero) + _exp(cute.math.min(x, zero)) - _full_like(x, 1.0)


def _gelu(x):
    return _full_like(x, 0.5) * x * (_full_like(x, 1.0) + cute.math.erf(x * _full_like(x, _INV_SQRT2)))


def _gelu_approx_tanh(x):
    inner = _full_like(x, _SQRT_2_OVER_PI) * (x + _full_like(x, _GELU_TANH_COEFF) * x * x * x)
    return _full_like(x, 0.5) * x * (_full_like(x, 1.0) + _tanh(inner))


def _logical_not(x):
    # Produce a numeric 0/1 vector without relying on vector comparison
    # lowering: step(d) is exactly 1 for d >= 0 and 0 otherwise.
    zero = _full_like(x, 0.0)
    one = _full_like(x, 1.0)
    pos = cute.math.min(cute.math.max(cute.math.floor(x) + one, zero), one)
    neg = cute.math.min(cute.math.max(cute.math.floor(-x) + one, zero), one)
    return pos * neg


def _softplus(x):
    zero = _full_like(x, 0.0)
    return cute.math.max(x, zero) + cute.math.log(_full_like(x, 1.0) + _exp(-cute.math.abs(x)))


def _swish(x):
    return x * _sigmoid(x)


def _tan(x):
    return cute.math.sin(x) * cute.math.rcp(cute.math.cos(x), approx=True, ftz=True)


# Stable module-level callables keep compile caches keyed by the semantic mode
# string instead of a fresh function object created by each graph analysis.
_UNARY_EPILOGUE_OPS_WITHOUT_ATTRS = {
    "abs": cute.math.abs,
    "ceil": cute.math.ceil,
    "cos": cute.math.cos,
    "elu": _elu,
    "erf": cute.math.erf,
    "exp": _exp,
    "floor": cute.math.floor,
    "gelu": _gelu,
    "gelu_approx_tanh": _gelu_approx_tanh,
    "identity": lambda x: x,
    "log": cute.math.log,
    "logical_not": _logical_not,
    "neg": lambda x: -x,
    "reciprocal": lambda x: cute.math.rcp(x, approx=True, ftz=True),
    "rsqrt": cute.math.rsqrt,
    "sigmoid": _sigmoid,
    "sin": cute.math.sin,
    "softplus": _softplus,
    "sqrt": cute.math.sqrt,
    "swish": _swish,
    "tan": _tan,
    "tanh": _tanh,
}


def _make_relu_epilogue(**kwargs):
    negative_slope = kwargs.get("negative_slope")
    lower_clip = kwargs.get("lower_clip")
    upper_clip = kwargs.get("upper_clip")

    def op(x):
        zero = _full_like(x, 0.0)
        if negative_slope is None:
            out = cute.math.max(x, _full_like(x, 0.0 if lower_clip is None else lower_clip))
        else:
            out = cute.math.max(x, zero) + negative_slope * cute.math.min(x, zero)
            if lower_clip is not None:
                out = cute.math.max(out, _full_like(x, lower_clip))
        if upper_clip is not None:
            out = cute.math.min(out, _full_like(x, upper_clip))
        return out

    return op


def _make_leaky_relu_epilogue(**kwargs):
    negative_slope = kwargs["negative_slope"]

    def op(x):
        zero = _full_like(x, 0.0)
        return cute.math.max(x, zero) + negative_slope * cute.math.min(x, zero)

    return op


def _make_swish_epilogue(**kwargs):
    swish_beta = kwargs.get("swish_beta", 1.0)

    def op(x):
        return x * _sigmoid(x * _full_like(x, swish_beta))

    return op


_UNARY_EPILOGUE_OP_WITH_ATTRS_GETTERS = {
    "relu": _make_relu_epilogue,
    "leaky_relu": _make_leaky_relu_epilogue,
    "swish": _make_swish_epilogue,
}

if frozenset(_UNARY_EPILOGUE_OPS_WITHOUT_ATTRS) | frozenset(_UNARY_EPILOGUE_OP_WITH_ATTRS_GETTERS) != SUPPORTED_UNARY_EPILOGUES or frozenset(
    _UNARY_EPILOGUE_OP_WITH_ATTRS_GETTERS
) != frozenset(_UNARY_EPILOGUE_ATTRS):
    raise RuntimeError("templates.epilogue unary epilogue callables must match epilogue_contract")


def _resolve_epilogue_op(
    epilogue: str,
    epilogue_attrs: tuple[tuple[str, float], ...],
    ops_without_attrs: dict,
    attrs_map: dict,
    getters: dict,
    kind: str,
):
    attrs = dict(epilogue_attrs)
    supported_attrs = attrs_map.get(epilogue, frozenset())
    unsupported_attrs = set(attrs) - supported_attrs
    if unsupported_attrs:
        raise testing.CantImplementError(f"Unsupported attributes for {kind} {epilogue!r}: {tuple(sorted(unsupported_attrs))}")
    if not supported_attrs:
        try:
            return ops_without_attrs[epilogue]
        except KeyError as exc:
            raise testing.CantImplementError(f"Unsupported {kind}: {epilogue!r}") from exc
    try:
        getter = getters[epilogue]
    except KeyError as exc:
        raise testing.CantImplementError(f"{kind.capitalize()} {epilogue!r} does not accept attributes") from exc
    return getter(**attrs)


def get_unary_epilogue_op(epilogue: str, epilogue_attrs: tuple[tuple[str, float], ...]):
    """Return the CuTe elementwise callable for a graph epilogue."""
    return _resolve_epilogue_op(
        epilogue,
        epilogue_attrs,
        _UNARY_EPILOGUE_OPS_WITHOUT_ATTRS,
        _UNARY_EPILOGUE_ATTRS,
        _UNARY_EPILOGUE_OP_WITH_ATTRS_GETTERS,
        "convolution epilogue",
    )


def _elu_backward(dy, x):
    zero = _full_like(x, 0.0)
    one = _full_like(x, 1.0)
    grad = cutlass._mlir_helpers.vector.where(x > zero, one, _exp(cute.math.min(x, zero)))
    return dy * grad


def _gelu_backward(dy, x):
    cdf = _full_like(x, 0.5) * (_full_like(x, 1.0) + cute.math.erf(x * _full_like(x, _INV_SQRT2)))
    pdf = x * cute.math.exp2(-x * x * _full_like(x, _HALF_LOG2E), fastmath=True) * _full_like(x, _INV_SQRT_2PI)
    return dy * (cdf + pdf)


def _gelu_approx_tanh_backward(dy, x):
    u = _full_like(x, _SQRT_2_OVER_PI) * (x + _full_like(x, _GELU_TANH_COEFF) * x * x * x)
    t = _tanh(u)
    du = _full_like(x, _SQRT_2_OVER_PI) * (_full_like(x, 1.0) + _full_like(x, _GELU_TANH_DERIV_COEFF) * x * x)
    half = _full_like(x, 0.5)
    one = _full_like(x, 1.0)
    return dy * (half * (one + t) + half * x * (one - t * t) * du)


def _sigmoid_backward(dy, x):
    s = _sigmoid(x)
    return dy * s * (_full_like(x, 1.0) - s)


def _softplus_backward(dy, x):
    return dy * _sigmoid(x)


def _tanh_backward(dy, x):
    t = _tanh(x)
    return dy * (_full_like(x, 1.0) - t * t)


def _make_relu_backward_epilogue(**kwargs):
    negative_slope = kwargs.get("negative_slope")
    lower_clip = kwargs.get("lower_clip")
    upper_clip = kwargs.get("upper_clip")

    def op(dy, x):
        if not negative_slope and (lower_clip is None or lower_clip == 0.0) and (upper_clip is None or upper_clip >= _FLT_MAX):
            # Default unclipped ReLU backward is threshold select: dead units
            # emit +0.0 even when dy is non-finite.
            return cutlass._mlir_helpers.vector.where(x <= _full_like(x, 0.0), _full_like(dy, 0.0), dy)
        lower = 0.0 if lower_clip is None else lower_clip
        below = x <= _full_like(x, lower)
        mask = cutlass._mlir_helpers.vector.where(below, _full_like(x, 0.0), _full_like(x, 1.0))
        if upper_clip is not None:
            above = x >= _full_like(x, upper_clip)
            mask = cutlass._mlir_helpers.vector.where(above, _full_like(x, 0.0), mask)
        if negative_slope is not None:
            mask = cutlass._mlir_helpers.vector.where(below, _full_like(x, negative_slope), mask)
        return dy * mask

    return op


def _make_leaky_relu_backward_epilogue(**kwargs):
    negative_slope = kwargs["negative_slope"]
    return _make_relu_backward_epilogue(negative_slope=negative_slope)


def _make_swish_backward_epilogue(**kwargs):
    swish_beta = kwargs.get("swish_beta", 1.0)

    def op(dy, x):
        bx = x * _full_like(x, swish_beta)
        s = _sigmoid(bx)
        return dy * (s + bx * s * (_full_like(x, 1.0) - s))

    return op


_BACKWARD_EPILOGUE_OPS_WITHOUT_ATTRS = {
    "elu_backward": _elu_backward,
    "gelu_approx_tanh_backward": _gelu_approx_tanh_backward,
    "gelu_backward": _gelu_backward,
    "sigmoid_backward": _sigmoid_backward,
    "softplus_backward": _softplus_backward,
    "tanh_backward": _tanh_backward,
}

_BACKWARD_EPILOGUE_OP_WITH_ATTRS_GETTERS = {
    "relu_backward": _make_relu_backward_epilogue,
    "leaky_relu_backward": _make_leaky_relu_backward_epilogue,
    "swish_backward": _make_swish_backward_epilogue,
}

if frozenset(_BACKWARD_EPILOGUE_OPS_WITHOUT_ATTRS) | frozenset(_BACKWARD_EPILOGUE_OP_WITH_ATTRS_GETTERS) != SUPPORTED_BACKWARD_EPILOGUES or frozenset(
    _BACKWARD_EPILOGUE_OP_WITH_ATTRS_GETTERS
) != frozenset(_BACKWARD_EPILOGUE_ATTRS):
    raise RuntimeError("templates.epilogue backward epilogue callables must match epilogue_contract")


def get_backward_epilogue_op(epilogue: str, epilogue_attrs: tuple[tuple[str, float], ...]):
    """Return the CuTe binary elementwise callable for a backward activation epilogue."""
    return _resolve_epilogue_op(
        epilogue,
        epilogue_attrs,
        _BACKWARD_EPILOGUE_OPS_WITHOUT_ATTRS,
        _BACKWARD_EPILOGUE_ATTRS,
        _BACKWARD_EPILOGUE_OP_WITH_ATTRS_GETTERS,
        "backward convolution epilogue",
    )


__all__ = ["SUPPORTED_BACKWARD_EPILOGUES", "SUPPORTED_UNARY_EPILOGUES", "get_backward_epilogue_op", "get_unary_epilogue_op"]
