# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan facts that a compiled backward artifact takes as runtime integers instead of baking them in.

A dense plan's sequence-dependent extents, strides and workspace offsets are monomials ``coeff * prod(dims[i])`` over a few
runtime integers (the sequence lengths and their tile-padded extents).  A *template* spells each such value as the primitive
tuple ``(MARK, coeff, dims)`` (artifact Constexpr arguments must be primitive) and every other value as the plain int it is.
Region offsets are ``(OFFSET_MARK, base, ((coeff, dims, itemsize), ...))``: ``base`` plus each earlier region's
``ws_align(numel * itemsize)``.  A term may carry a fourth element, its alignment in bytes, when the carve aligns to
something other than 128.

* :func:`evaluate` -- a template at given dims, as Python ints (a plan checks its template reproduces its own facts exactly).
* :func:`resolve` -- a template at the traced runtime dims, as DSL integers (trace time, plain Python).
* :func:`symbolic` -- a template as :class:`Extent` values, for trace-time layout predicates that must hold for every plan
  sharing the template (two monomials compare equal only when they are the same monomial).
"""

import math

MARK = "runtime_dim"
OFFSET_MARK = "runtime_offset"
_WS_ALIGN = 128


class Extent:
    """``coeff * prod(dims[i] for i in index)``: a plan value that varies with the runtime dims."""

    __slots__ = ("coeff", "index")

    def __init__(self, coeff, index):
        self.coeff = int(coeff)
        self.index = tuple(sorted(index))

    def __mul__(self, other):
        if isinstance(other, Extent):
            return monomial(self.coeff * other.coeff, self.index + other.index)
        if isinstance(other, int):
            return monomial(self.coeff * other, self.index)
        return NotImplemented

    __rmul__ = __mul__

    def __mod__(self, n):
        # Divisible for every value of the dims when the coefficient is; otherwise not provably (reported as 1).
        return 0 if self.coeff % n == 0 else 1

    def __eq__(self, other):
        return isinstance(other, Extent) and (self.coeff, self.index) == (other.coeff, other.index)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((self.coeff, self.index))

    def __repr__(self):
        return f"Extent({self.coeff}, {self.index})"


def monomial(coeff, index):
    """An :class:`Extent`, or the int it is when it has no runtime factor (or is zero)."""
    if not index or coeff == 0:
        return int(coeff)
    return Extent(coeff, index)


def dim(i):
    return Extent(1, (i,))


def is_marked(x, mark):
    return isinstance(x, tuple) and len(x) == 3 and x[0] == mark


def to_template(x):
    """Plan-time values (ints, :class:`Extent`, nested tuples, None) -> a primitive template."""
    if isinstance(x, Extent):
        return (MARK, x.coeff, x.index)
    if isinstance(x, tuple):
        return tuple(to_template(e) for e in x)
    return x


def offset_template(base, terms, align=_WS_ALIGN):
    """A region offset: ``base`` bytes plus each runtime-sized earlier region's ``numel * itemsize`` rounded up to ``align``."""
    if not terms:
        return base
    extra = () if align == _WS_ALIGN else (align,)
    return (OFFSET_MARK, base, tuple((t.coeff, t.index, itemsize) + extra for t, itemsize in terms))


def _ws_align(n, align=_WS_ALIGN):
    return -(-n // align) * align


def _term_align(term):
    return term[3] if len(term) > 3 else _WS_ALIGN


def evaluate(x, dims):
    """A template (or :class:`Extent`) at the Python-int ``dims``."""
    if isinstance(x, Extent):
        return x.coeff * math.prod(dims[i] for i in x.index)
    if is_marked(x, MARK):
        return x[1] * math.prod(dims[i] for i in x[2])
    if is_marked(x, OFFSET_MARK):
        return x[1] + sum(_ws_align(t[0] * math.prod(dims[i] for i in t[1]) * t[2], _term_align(t)) for t in x[2])
    if isinstance(x, tuple):
        return tuple(evaluate(e, dims) for e in x)
    return x


def symbolic(x):
    """A template with every runtime value as an :class:`Extent` (offsets are not layout facts and stay marked)."""
    if is_marked(x, MARK):
        return monomial(x[1], x[2])
    if is_marked(x, OFFSET_MARK):
        return x
    if isinstance(x, tuple):
        return tuple(symbolic(e) for e in x)
    return x


def resolve(x, dims, int_type, offset_type):
    """A template at the traced runtime ``dims`` (DSL integers).  Extents and strides are ``int_type`` (the caller admits only
    layouts whose spans fit it, as the static plan's ints would); byte offsets are ``offset_type``.  Static values stay
    Python ints."""
    if is_marked(x, MARK):
        coeff, index = x[1], x[2]
        value = int_type(dims[index[0]]) if coeff == 1 else int_type(coeff) * int_type(dims[index[0]])
        for i in index[1:]:
            value = value * int_type(dims[i])
        return value
    if is_marked(x, OFFSET_MARK):
        value = offset_type(x[1])
        for term in x[2]:
            coeff, index, itemsize, align = term[0], term[1], term[2], _term_align(term)
            nbytes = offset_type(coeff * itemsize)
            for i in index:
                nbytes = nbytes * offset_type(dims[i])
            value = value + (nbytes + (align - 1)) // align * align
        return value
    if isinstance(x, tuple):
        return tuple(resolve(e, dims, int_type, offset_type) for e in x)
    return x


def symbolic_strides(shape, strides):
    """The strides of a non-overlapping dense layout as products of the (possibly symbolic) inner extents, or None when the
    layout is not compact in some axis order (a pitched row, a gap): such a stride is a plan constant the template cannot
    express.  ``strides`` are the plan's ints; ``shape`` may hold :class:`Extent` values.  Extent-1 axes order first among
    equal strides, so a canonically spelled unit axis never breaks the chain."""
    values = [evaluate(n, None) if not isinstance(n, Extent) else None for n in shape]
    order = sorted(range(len(shape)), key=lambda a: (strides[a], values[a] != 1, a))
    out = [None] * len(shape)
    expected = 1
    for axis in order:
        out[axis] = expected
        expected = expected * shape[axis]
    return tuple(out)
