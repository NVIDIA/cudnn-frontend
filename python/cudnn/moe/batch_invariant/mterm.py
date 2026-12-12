# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""The MoE classes' symbolic terms: the engine's hash-consed terms
(:mod:`flashinfer.batch_invariant.fp_interface.term`) with the primitives the MoE chains use (the exact ``neg`` /
``fmin`` / ``fmax`` / ``exp2i`` / ``rowmax``, the rounded ``div``, the named input leaves), their canonical
S-expression (what the Lean model prints), their DAG hash (what the fingerprints use) and their bit-exact evaluation
through :mod:`flashinfer.batch_invariant.fp_interface.exact`.

The GEMM classes' algebra stays as it is: this module extends it for the MoE chains only, so the GEMM fingerprints
cannot move. The quantization classes extend the same base separately (``quantization/qterm.py``); both extensions
share the engine's interning table and print the primitives they have in common alike."""

from __future__ import annotations

from typing import Dict

from cudnn.quantize.batch_invariant.fp_interface.term import Term, TermAlgebra as _Base


class TermAlgebra(_Base):
    """The engine's algebra with the MoE chains' primitives: ``div`` rounds (``.rn``), the others are exact."""

    # -- leaves ----------------------------------------------------------------
    def leaf(self, name: str, *coords: int) -> Term:
        """A named input leaf with integer coordinates (``leaf("l", e)``: a router logit; ``leaf("g", r, j)`` /
        ``leaf("u", r, j)``: the fp32 GEMM1 accumulators of slot ``r``, column ``j``; ``leaf("y", r, h)``: an expert
        output). Evaluation binds ``syms["leaf:" + name]`` to a function of the coordinates."""
        return self._mk("leaf:" + name, *coords)

    # -- f32 ops (.rn) ---------------------------------------------------------
    def div(self, a: Term, b: Term) -> Term:
        """``div.rn.f32``."""
        return self._mk("div", a, b)

    # -- exact (rounding-free) primitives ---------------------------------------
    def neg(self, a: Term) -> Term:
        """Sign flip (exact)."""
        return self._mk("neg", a)

    def fmin(self, a: Term, b: Term) -> Term:
        """``min.f32`` (exact, not commutativity-normalised: the operand order decides which signed zero is
        returned; the chains only clamp against non-zero constants)."""
        return self._mk("fmin", a, b)

    def fmax(self, a: Term, b: Term) -> Term:
        """``max.f32`` (exact, order-preserving like ``fmin``)."""
        return self._mk("fmax", a, b)

    def rcp(self, a: Term) -> Term:
        """``rcp.approx.ftz.f32``: an opaque hardware primitive, deterministic per architecture (the fp4 classes'
        reciprocal; ``ex2`` is the base algebra's)."""
        return self._mk("rcp", a)

    def exp2i(self, k: Term) -> Term:
        """The binary32 ``2^k`` for an integer-valued ``k`` in ``[-126, 127]`` (exact; built from the exponent bits on
        the device, ``ldexp`` on the CPU)."""
        return self._mk("exp2i", k)

    def fabs(self, a: Term) -> Term:
        """``abs.f32`` (exact: clears the sign bit)."""
        return self._mk("fabs", a)

    def fmaxc(self, a: Term, b: Term) -> Term:
        """``max.f32`` with the device's zero rule (``max(-0, +0) = max(+0, -0) = +0``), commutativity-normalised: the
        clamp of a value against zero, whose sign the order-preserving ``fmax`` model would get wrong on a ``-0``
        operand (the quantizer classes' ``fmaxc``)."""
        a, b = self._sorted2(a, b)
        return self._mk("fmaxc", a, b)

    def sqrt(self, a: Term) -> Term:
        """``sqrt.rn.f32`` (correctly rounded)."""
        return self._mk("sqrt", a)

    def frexpm(self, a: Term) -> Term:
        """The mantissa of ``|a|`` as a binary32 in [1/2, 1): the significand bits under the exponent of 1/2 (exact bit
        operations; a subnormal or zero magnitude gives its raw significand field the same way)."""
        return self._mk("frexpm", a)

    def frexpe(self, a: Term) -> Term:
        """The exponent of ``|a|`` as a binary32: the biased exponent field minus 126 (so ``|a| = frexpm 2^frexpe`` for
        a normal ``a``; exact)."""
        return self._mk("frexpe", a)

    def rowmax(self, *vals: Term) -> Term:
        """The maximum of ``vals`` (n-ary, exact in value for every association; the sign of a zero maximum is
        unspecified and, where the chains use it, immaterial: docs/moe_scoping.md section 3.1)."""
        return self._mk("rowmax", *vals)

    def where_nan(self, x: Term, a: float, b: Term) -> Term:
        """The routing's NaN rule (``a`` where the logit ``x`` is NaN, else ``b``): a row rule outside the term algebra,
        so the symbolic term is ``b`` (the terms and the Lean statements are over non-NaN inputs)."""
        return b


_SFU_TABLES = None


def bind_sfu_tables(tables) -> None:
    """Bind the part's SFU tables (:class:`flashinfer.batch_invariant.fp_interface.sfu.SfuTables`) for the evaluation of the
    fp4 classes' ``ex2`` / ``rcp`` nodes (``None`` unbinds; unbound, the references take the current CUDA device's)."""
    global _SFU_TABLES
    _SFU_TABLES = tables


def sfu_tables():
    """The bound tables, or a clear error."""
    if _SFU_TABLES is None:
        raise RuntimeError("no SFU tables bound: the fp4 classes' ex2 / rcp evaluate on a part's tables " "(mterm.bind_sfu_tables(sfu.tables_for(device)))")
    return _SFU_TABLES


def size(t: Term) -> int:
    """Number of distinct nodes reachable from ``t``."""
    seen = set()
    stack = [t]
    while stack:
        c = stack.pop()
        if c.uid in seen:
            continue
        seen.add(c.uid)
        stack.extend(a for a in c.args if isinstance(a, Term))
    return len(seen)


def sexpr(t: Term) -> str:
    """Canonical S-expression of a term, the operands of the commutative nodes (``add``, ``mul``) sorted by their own
    S-expression, ``fmin`` / ``fmax`` / ``div`` in operand order, ``rowmax`` n-ary, a leaf as its name followed by its
    coordinates (``(l 3)``, ``(y 1 0)``); identical on the Lean side (``Term.sexpr``), so the two implementations
    compare textually."""
    memo: Dict[int, str] = {}
    stack = [t]
    while stack:
        cur = stack[-1]
        if cur.uid in memo:
            stack.pop()
            continue
        deps = [a for a in cur.args if isinstance(a, Term) and a.uid not in memo]
        if deps:
            stack.extend(deps)
            continue
        stack.pop()
        op = cur.op
        A = [memo[a.uid] if isinstance(a, Term) else a for a in cur.args]
        if op == "const":
            out = f"(const {A[0]!r})" if isinstance(A[0], str) else f"(const {float(A[0])!r})"
        elif op == "sym":
            out = f"(sym {A[0]})"
        elif op in ("add", "mul", "fmaxc"):
            a, b = sorted(A[:2])
            out = f"({op} {a} {b})"
        elif op in ("neg", "exp2i", "fabs", "sqrt", "frexpm", "frexpe", "ex2", "rcp"):
            out = f"({op} {A[0]})"
        elif op in ("div", "fmin", "fmax"):
            out = f"({op} {A[0]} {A[1]})"
        elif op == "rowmax":
            out = "(rowmax " + " ".join(A) + ")"
        elif op.startswith("leaf:"):
            out = "(" + op[5:] + "".join(f" {a}" for a in A) + ")"
        elif op == "cvt_out":
            out = f"(cvt {A[1]} {A[0]})"
        else:
            out = "(" + op + " " + " ".join(map(str, A)) + ")"
        memo[cur.uid] = out
    return memo[t.uid]
