# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Canonical dataflow of the bf16 MoE FFN classes ``moe.bf16.swiglu`` and ``moe.bf16.relu2`` (docs/moe_scoping.md,
section 3).

Everything numeric of the op that is not a tensor-core K-step lives here once, parameterised by an ``fp`` backend
(:class:`.mterm.TermAlgebra` symbolic, :class:`.reference.ExactF32` exact CPU, :class:`.reference.TorchF32`
vectorised CPU, the CuTe-DSL primitives inside the kernels):

* ``exp_term``: the *declared* exponential, a fixed sequence of ``.rn`` ops (clamp, round to the nearest integer with
  the 1.5 * 2^23 shift, Cody-Waite range reduction, a Horner polynomial with separate ``mul`` / ``add``, an exact
  power-of-two scale);
* ``silu_term`` / ``swiglu_elem``: the GEMM1 epilogue chain on the two fp32 accumulators; ``gelu_tanh_term`` /
  ``act_term`` / ``glu_elem``: the gated activation as a class parameter (``act`` in ``ACTS``); ``relu2_term`` /
  ``act_elem``: the ungated chain on one accumulator (``act`` in ``UNGATED_ACTS``);
* ``sigmoid_term``, ``softmax_reduction``, ``routing_weights``: the router;
* ``combine_reduction`` / ``combine_elem``: the weighted fold over the k slots.

A NaN logit is a row rule outside the term algebra, like the fill rule of :func:`select_topk`: the row maximum skips
it, its softmax term is ``+0`` (it contributes nothing to the normalisation, where a ``-inf`` logit's term is the
clamped ``exp``), and its selection score is NaN, so it is never selected. The backends implement the rule through
``where_nan``; the symbolic algebra returns the finite branch (its terms and the Lean statements are over non-NaN
inputs), so the rule moves no fingerprint.

The per-element GEMM folds are the dense bf16 class's (:mod:`flashinfer.gemm.batch_invariant.spec`, the opaque
``mma16`` K-step); the grouped GEMM is a placement of that class, not a new one. The quantized classes
(docs/moe_quant_scoping.md) are outside this module.

Every S-expression this module builds is the reference model's (the Lean cases compare them textually). The class
identifier :func:`spec_fingerprint` is not: it hashes the dense GEMM class's identifiers at ``K = H`` and ``K = I``
(:func:`flashinfer.gemm.batch_invariant.spec.spec_fingerprint`), whose hash parts are FlashInfer's.
"""

from __future__ import annotations

import dataclasses

from dataclasses import dataclass

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cudnn.quantize.batch_invariant.canon import Digit, Reduction
from cudnn.quantize.batch_invariant.fp_interface import exact as fp32

EXP_MAX = 88.0  # exp(88) = 1.65e38 < FLT_MAX; k <= 127

EXP_MIN = -87.0  # exp(-87) = 1.6e-38 > the smallest normal; k >= -126

LOG2E = 1.44269504088896341

SHIFT = 12582912.0  # 1.5 * 2^23: add(v, SHIFT) - SHIFT rounds v to the nearest even integer for |v| < 2^22

LN2_HI = 0.693359375  # 355 / 512: 10 significant bits, so k * LN2_HI is exact for |k| <= 2^14

LN2_LO = -2.12194440e-4

EXP_COEFFS = tuple(
    fp32.to_f32(c)
    for c in (
        1.9875691500e-4,
        1.3981999507e-3,
        8.3334519073e-3,
        4.1665795894e-2,
        1.6666665459e-1,
        5.0000001201e-1,
        1.0,
        1.0,
    )
)

HW_ACTS = ("silu", "gelu_tanh", "gelu", "swiglu_oai", "swiglu_step", "situ")

HW_UNGATED_ACTS = ("silu", "gelu")


def hw_arith_applies(act: str, gated: bool) -> bool:
    """Whether the chain ``act`` has an exponential or a division (the fp4 classes compute them in the hardware arithmetic)."""
    return act in (HW_ACTS if gated else HW_UNGATED_ACTS)


def _rdiv(fp: Any, a: Any, b: Any, hw: bool) -> Any:
    """``div(a, b)``: the correctly rounded division, or the hardware form ``mul(a, rcp(b))``."""
    return fp.mul(a, fp.rcp(b)) if hw else fp.div(a, b)


def exp_term(fp: Any, x: Any, hw: bool = False) -> Any:
    """``exp(x)`` as the fixed op sequence of docs/moe_scoping.md section 3.4. Every op is a single correctly rounded
    binary32 operation or exact, so the CPU reproduces the device bit for bit. ``hw``: the hardware form
    ``ex2(mul(x, log2 e))`` (``ex2.approx.ftz``: it saturates to ``+inf`` and flushes to ``+0`` on its own)."""
    if hw:
        return fp.ex2(fp.mul(x, fp.const(LOG2E)))
    x = fp.fmax(fp.fmin(x, fp.const(EXP_MAX)), fp.const(EXP_MIN))
    t = fp.add(fp.mul(x, fp.const(LOG2E)), fp.const(SHIFT))
    kf = fp.add(t, fp.const(-SHIFT))
    r = fp.add(x, fp.mul(kf, fp.const(-LN2_HI)))
    r = fp.add(r, fp.mul(kf, fp.const(-LN2_LO)))
    p = fp.const(EXP_COEFFS[0])
    for c in EXP_COEFFS[1:]:
        p = fp.add(fp.mul(p, r), fp.const(c))
    return fp.mul(p, fp.exp2i(kf))


def sigmoid_term(fp: Any, x: Any, hw: bool = False) -> Any:
    """``1 / (1 + exp(-x))`` with the declared exp and one correctly rounded division; ``hw``: ``rcp(1 + ex2(-x log2 e))``."""
    if hw:
        return fp.rcp(fp.add(fp.const(1.0), exp_term(fp, fp.neg(x), True)))
    return fp.div(fp.const(1.0), fp.add(fp.const(1.0), exp_term(fp, fp.neg(x))))


def silu_term(fp: Any, g: Any, hw: bool = False) -> Any:
    """``g / (1 + exp(-g))``: one division, no separate sigmoid multiply; ``hw``: ``mul(g, rcp(1 + ex2(-g log2 e)))``."""
    if hw:
        return fp.mul(g, sigmoid_term(fp, g, True))
    return fp.div(g, fp.add(fp.const(1.0), exp_term(fp, fp.neg(g))))


@dataclass(frozen=True)
class RoutingMethod:
    """``score``: the selection score -- ``softmax`` (selection on the logits, weights = probabilities), ``sigmoid``
    (selection on ``sigmoid(l) + bias``, weights = the unbiased sigmoid) or ``logit`` (selection on the logits with no
    normalisation; the weights are the logits themselves, ``weight = "logit"``: FlashInfer ``TopK``, or their sigmoid,
    ``weight = "sigmoid"``: FlashInfer ``Llama4`` at k = 1 and ``TopKSigmoid``). ``renormalize`` divides the k weights by
    their slot-order sum; ``bias`` says a per-expert bias enters the selection score; ``scaled`` multiplies the weights by
    a runtime scalar (DeepSeek's routed_scaling_factor). ``n_group > 1`` (the sigmoid score only): the group-limited
    selection of DeepSeek-V3 -- the experts form ``n_group`` contiguous groups, a group's score is ``add`` of its two
    largest selection scores, the ``topk_group`` best groups are kept and the k slots are selected among their experts
    (docs/moe_scoping.md 3.1 and 12.3); the weight terms are those of the ungrouped method."""

    score: str = "softmax"
    renormalize: bool = True
    bias: bool = False
    scaled: bool = False
    weight: Optional[str] = None
    n_group: int = 0
    topk_group: int = 0

    def __post_init__(self):
        assert self.score in ("softmax", "sigmoid", "logit"), self.score
        assert not (self.bias and self.score != "sigmoid"), "a selection bias is a sigmoid-routing feature"
        w = self.weight_kind
        assert w == self.score or (self.score == "logit" and w == "sigmoid"), (
            self.score,
            w,
        )
        if self.n_group > 1:
            assert self.score == "sigmoid", "the group-limited selection is a sigmoid-routing feature"
            assert 1 <= self.topk_group <= self.n_group, (self.n_group, self.topk_group)
        else:
            assert self.n_group == 0 and self.topk_group == 0, (
                self.n_group,
                self.topk_group,
            )

    @property
    def weight_kind(self) -> str:
        """What the weights are: ``softmax`` (probabilities), ``sigmoid`` (the unbiased sigmoid) or ``logit`` (the logits)."""
        return self.weight if self.weight is not None else self.score

    @property
    def grouped(self) -> bool:
        return self.n_group > 1

    def with_groups(self, n_group: int, topk_group: int) -> "RoutingMethod":
        """The method with the group-limited selection stage (``n_group`` groups, ``topk_group`` of them kept)."""
        return dataclasses.replace(self, n_group=n_group, topk_group=topk_group)

    @property
    def name(self) -> str:
        if self.score == "logit":
            base = "topk" if self.weight_kind == "logit" else "topk_sigmoid"
        else:
            base = self.score
        return (
            base
            + ("_renorm" if self.renormalize else "")
            + ("_bias" if self.bias else "")
            + ("_scaled" if self.scaled else "")
            + (f"_g{self.n_group}x{self.topk_group}" if self.grouped else "")
        )


SOFTMAX = RoutingMethod("softmax", renormalize=False)  # FlashInfer Default

SOFTMAX_RENORM = RoutingMethod("softmax", renormalize=True)  # FlashInfer Renormalize (torch reference form)

SIGMOID = RoutingMethod("sigmoid", renormalize=False)

SIGMOID_RENORM = RoutingMethod("sigmoid", renormalize=True)  # FlashInfer SigmoidRenorm

SIGMOID_BIAS_RENORM_SCALED = RoutingMethod("sigmoid", True, True, True)  # DeepSeek-V3 (n_group <= 1), noaux

TOPK = RoutingMethod("logit", renormalize=False)  # FlashInfer TopK: the logits as weights

TOPK_SIGMOID = RoutingMethod("logit", renormalize=False, weight="sigmoid")  # FlashInfer Llama4 (k = 1) and TopKSigmoid

DEEPSEEK_V3_GROUPED = SIGMOID_BIAS_RENORM_SCALED.with_groups(8, 4)  # DeepSeek-V3 with its group-limited selection

MAX_GROUPS = 16

MAX_E = 1024  # Expert limit of the grouped scheduler's shared memory tables.
MAX_TOP_K = 16


def group_shape_error(E: int, top_k: int, n_group: int, topk_group: int) -> Optional[str]:
    """The shape rule of a group-limited selection (``n_group`` groups, ``topk_group`` of them kept) over ``E`` experts
    for ``top_k`` slots: ``None`` when it holds, else the rule as text (the runner, the fingerprint and the routing entry
    points raise with it). The kernels hold at most ``MAX_GROUPS`` group scores, a group's score is the sum of its two
    largest scores (so a group holds at least two experts), and the kept groups hold at least ``top_k`` experts."""
    if 1 <= topk_group <= n_group <= MAX_GROUPS and E % n_group == 0 and E // n_group >= 2 and top_k <= topk_group * (E // n_group):
        return None
    return (
        f"1 <= topk_group <= n_group <= {MAX_GROUPS}, n_group dividing num_experts into groups of at least two "
        "experts, top_k <= topk_group * (num_experts / n_group)"
    )


def group_rule_error(method: RoutingMethod, E: int, top_k: int) -> Optional[str]:
    """The rule of a method's expert groups over ``E`` experts for ``top_k`` slots, or ``None``: the group-limited stage is a
    term of the DeepSeekV3 method alone (``SIGMOID_BIAS_RENORM_SCALED``), under :func:`group_shape_error`; an ungrouped method
    passes. The fingerprint and the routing entry points raise ``ValueError`` with it, the runner its unsupported error."""
    if not method.grouped:
        return None
    if method.with_groups(0, 0) != SIGMOID_BIAS_RENORM_SCALED:
        return "expert groups (n_group / topk_group) are a parameter of the DeepSeekV3 routing term"
    return group_shape_error(E, top_k, method.n_group, method.topk_group)


def _parse_group_suffix(name: str) -> Tuple[str, int, int]:
    """``<base>_g<n>x<t>`` -> ``(base, n, t)``; ``(name, 0, 0)`` without the suffix."""
    base, sep, grp = name.rpartition("_g")
    if sep and "x" in grp:
        n, t = grp.split("x", 1)
        if n.isdigit() and t.isdigit():
            return base, int(n), int(t)
    return name, 0, 0


def method_named(name: str) -> RoutingMethod:
    """The method of a name: a table entry, or ``<method>_g<n>x<t>`` -- the named method with the group-limited stage
    (``RoutingMethod.with_groups``; its shape over the experts and slots is the callers' :func:`group_rule_error`). Any other
    name, and a group suffix the dataclass could not hold (fewer than two groups, more kept than groups, groups on a method
    without the sigmoid score), is a ``ValueError``: no public input reaches an assertion."""
    if dict.__contains__(METHODS, name):
        return dict.__getitem__(METHODS, name)
    base, n, t = _parse_group_suffix(name)
    if n == 0 or not dict.__contains__(METHODS, base):
        raise ValueError(f"no routing method named {name!r}")
    m = dict.__getitem__(METHODS, base)
    if m.score != "sigmoid":
        raise ValueError(f"routing method {name!r}: the group-limited selection is a sigmoid-routing feature ({base!r} selects on the " f"{m.score})")
    if n < 2 or not 1 <= t <= n:
        raise ValueError(f"routing method {name!r}: a group suffix takes at least two groups and 1 <= topk_group <= n_group")
    return m.with_groups(n, t)


class _Methods(dict):
    """The named methods; a grouped name ``<method>_g<n>x<t>`` not in the table resolves to the named method with the
    group-limited stage (:func:`method_named`), so every grouped configuration has a name (the kernels' key); an unknown
    name is a ``KeyError`` as for any table, a malformed group suffix on a known method the ``ValueError`` of ``method_named``."""

    def __missing__(self, name: str) -> RoutingMethod:
        base, n, _ = _parse_group_suffix(name)
        if n == 0 or not dict.__contains__(self, base):
            raise KeyError(name)
        return method_named(name)


METHODS: Dict[str, RoutingMethod] = _Methods(
    {
        m.name: m
        for m in (
            SOFTMAX,
            SOFTMAX_RENORM,
            SIGMOID,
            SIGMOID_RENORM,
            SIGMOID_BIAS_RENORM_SCALED,
            RoutingMethod("sigmoid", True, True, False),
            RoutingMethod("sigmoid", False, True, False),
            TOPK,
            TOPK_SIGMOID,
            DEEPSEEK_V3_GROUPED,
        )
    }
)


def pow2ceil(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def softmax_reduction(E: int, leaf_z: Callable[[Any, int], Any]) -> Reduction:
    """``S = sum_e z_e`` over the ``expert`` digit (radix ``pow2ceil(E)``, pairwise ``add.rn``,
    experts ``>= E`` absent). ``leaf_z(fp, e)`` returns ``z_e = exp(l_e - m)``. A kernel may pad
    absent experts with ``+0``: every ``z_e`` is ``> +0`` (``exp`` is clamped below at ``e^-87``), so
    ``add(v, +0) = v`` holds for every partial."""
    expert = Digit(
        "expert",
        pow2ceil(E),
        "pairwise",
        combine=lambda fp, a, b: fp.add(a, b),
        identity_note="add(v, +0) == v for v > +0; every z_e = exp(.) >= e^-87 > +0",
    )

    def leaf(fp, idx):
        e = idx["expert"]
        return leaf_z(fp, e) if e < E else None

    return Reduction(f"moe.softmax_sum[E={E}]", (expert,), leaf)


def group_score_term(fp: Any, q_a: Any, q_b: Any) -> Any:
    """The group stage's score: ``add`` of a group's two largest selection scores (one rounding; ``add`` is commutative, so
    the order of the two is immaterial to the bits)."""
    return fp.add(q_a, q_b)


def slot_weights(
    fp: Any,
    weight_of: Sequence[Any],
    selected: Sequence[int],
    method: RoutingMethod,
    scale: Any = None,
) -> List[Any]:
    """The k routing weights in slot order: ``w_r = weight_of[e_r]``; with renormalisation
    ``S_k = fold_r add(acc, w_r)`` from ``+0`` and ``w_r = div(w_r, S_k)``; with scaling
    ``w_r = mul(w_r, scale)``."""
    ws = [weight_of[e] for e in selected]
    if method.renormalize:
        acc = fp.const(0.0)
        for w in ws:
            acc = fp.add(acc, w)
        ws = [fp.div(w, acc) for w in ws]
    if method.scaled:
        assert scale is not None
        ws = [fp.mul(w, scale) for w in ws]
    return ws


def combine_reduction(k: int, leaf_yw: Callable[[Any, int], Any]) -> Reduction:
    """``acc_{r+1} = add(acc_r, yw_r)`` from ``+0`` over the ``slot`` digit (radix ``k``, a fold in
    slot order). ``leaf_yw(fp, r)`` returns ``mul(f32(y_r), w_r)``."""
    slot = Digit(
        "slot",
        k,
        "fold",
        init=lambda fp: fp.const(0.0),
        step=lambda fp, acc, yw: fp.add(acc, yw),
        identity_note="the fold starts at +0: add(+0, P) == P except -0 -> +0, which every config performs alike",
    )
    return Reduction(f"moe.combine[k={k}]", (slot,), lambda fp, idx: leaf_yw(fp, idx["slot"]))


GELU_C1 = 0.7978845608028654  # sqrt(2 / pi)

GELU_C2 = 0.044715

INV_SQRT2 = 0.7071067811865476

ERF_P = 0.3275911

ERF_COEFFS = (
    1.061405429,
    -1.453152027,
    1.421413741,
    -0.284496736,
    0.254829592,
)  # a5 .. a1, Horner order

LOG_SQRTHF = 0.70710678118654752440

LOG_COEFFS = (
    7.0376836292e-2,
    -1.1514610310e-1,
    1.1676998740e-1,
    -1.2420140846e-1,
    1.4249322787e-1,
    -1.6668057665e-1,
    2.0000714765e-1,
    -2.4999993993e-1,
    3.3333331174e-1,
)

LOG_LN2_HI = 0.693359375

LOG_LN2_LO = -2.12194440e-4

HUGE = 1.2676506002282294e30  # 2^100: scales a sign or a positive part into a clamp's saturation range (exact)

LOG_MIN_NORMAL = 2.0**-126

LOG_SUB_SCALE = 2.0**24 - 1.0  # add(1, mul(sub, .)) is 2^24 for a subnormal x and 1 otherwise, both exact

LOG_SUB_EXP = -24.0

ACTS = ("silu", "gelu_tanh", "gelu", "swiglu_oai", "swiglu_step", "situ", "powlu")

UNGATED_ACTS = ("relu2", "identity", "relu", "silu", "gelu")

ACT_PARAMS: Dict[str, Tuple[str, ...]] = {
    "swiglu_oai": ("alpha", "beta", "limit"),
    "swiglu_step": ("limit",),
    "situ": ("gate_scale", "linear_scale", "clamp_limit"),
    "powlu": ("m", "limit"),
}


def _horner(fp: Any, x: Any, coeffs: Sequence[float]) -> Any:
    p = fp.const(coeffs[0])
    for cc in coeffs[1:]:
        p = fp.add(fp.mul(p, x), fp.const(cc))
    return p


def gelu_tanh_term(fp: Any, x: Any, hw: bool = False) -> Any:
    """``mul(x, sigmoid(mul(2, mul(C1, add(x, mul(C2, mul(x, mul(x, x))))))))`` with the declared sigmoid (hence the
    declared exp, clamped at [-87, 88]: the tail saturates at ``x / (1 + e^88)``, below any output format's
    resolution). FlashInfer's ``GeGLUTanh``. ``hw``: the hardware sigmoid."""
    x3 = fp.mul(x, fp.mul(x, x))
    y = fp.mul(fp.const(GELU_C1), fp.add(x, fp.mul(fp.const(GELU_C2), x3)))
    return fp.mul(x, sigmoid_term(fp, fp.mul(fp.const(2.0), y), hw))


def tanh_term(fp: Any, z: Any, hw: bool = False) -> Any:
    """``2 sigmoid(2 z) - 1`` with the declared sigmoid: saturates exactly at +-1 through the exp clamp (``hw``: the
    hardware sigmoid, which saturates through ``ex2``'s overflow and flush)."""
    return fp.add(
        fp.mul(fp.const(2.0), sigmoid_term(fp, fp.mul(fp.const(2.0), z), hw)),
        fp.const(-1.0),
    )


def erf_pos_term(fp: Any, a: Any, hw: bool = False) -> Any:
    """The declared erf of ``a >= 0``: ``1 - t p(t) exp(-a^2)``, ``t = 1 / (1 + P a)`` (``hw``: ``t`` by ``rcp``, the
    exponential by ``ex2``)."""
    t = _rdiv(fp, fp.const(1.0), fp.add(fp.const(1.0), fp.mul(fp.const(ERF_P), a)), hw)
    e = exp_term(fp, fp.neg(fp.mul(a, a)), hw)
    return fp.add(fp.const(1.0), fp.neg(fp.mul(fp.mul(t, _horner(fp, t, ERF_COEFFS)), e)))


def gelu_term(fp: Any, x: Any, hw: bool = False) -> Any:
    """``0.5 (x + |x| erf(|x| / sqrt 2))``: the exact GELU's form written on ``|x|`` (``x erf(x / sqrt 2)`` is even),
    with the declared erf. FlashInfer's ``GELU`` / ``GeGLU``."""
    ax = fp.fabs(x)
    y = erf_pos_term(fp, fp.mul(ax, fp.const(INV_SQRT2)), hw)
    return fp.mul(fp.const(0.5), fp.add(x, fp.mul(ax, y)))


def log_term(fp: Any, x: Any) -> Any:
    """The declared natural log of a positive ``x`` (Cephes logf): ``x = m 2^e`` with ``m`` in [1/2, 1) (``frexpm`` /
    ``frexpe``, exact bit operations), recentred by the exact select ``lt = clamp((sqrt(1/2) - m) 2^100, 0, 1)`` into
    ``z = m + lt m - 1``, ``e' = e - lt``; ``z + (z^3 P(z) + e' ln2_lo - z^2 / 2) + e' ln2_hi``. ``frexpm`` / ``frexpe``
    read the raw fields, so a positive subnormal ``x`` is first scaled into the normal range by the exact select
    ``sub = clamp((2^-126 - x) 2^100 2^100, 0, 1)``: ``x' = mul(x, add(1, mul(sub, 2^24 - 1)))`` (``x 2^24``, exact)
    and the exponent takes ``mul(sub, -24)`` back; the split is then the normalised mantissa and exponent of every
    positive ``x`` (at ``x = 0`` the PowLU chain's clamp ``gp 2^100`` zeroes the branch whatever the log's value)."""
    sub = fp.fmax(
        fp.fmin(
            fp.mul(
                fp.mul(fp.add(fp.const(LOG_MIN_NORMAL), fp.neg(x)), fp.const(HUGE)),
                fp.const(HUGE),
            ),
            fp.const(1.0),
        ),
        fp.const(0.0),
    )
    xn = fp.mul(x, fp.add(fp.const(1.0), fp.mul(sub, fp.const(LOG_SUB_SCALE))))
    m = fp.frexpm(xn)
    ex = fp.add(fp.frexpe(xn), fp.mul(sub, fp.const(LOG_SUB_EXP)))
    lt = fp.fmax(
        fp.fmin(
            fp.mul(fp.add(fp.const(LOG_SQRTHF), fp.neg(m)), fp.const(HUGE)),
            fp.const(1.0),
        ),
        fp.const(0.0),
    )
    z = fp.add(fp.add(m, fp.mul(lt, m)), fp.const(-1.0))
    ex = fp.add(ex, fp.neg(lt))
    z2 = fp.mul(z, z)
    y = fp.mul(fp.mul(z2, z), _horner(fp, z, LOG_COEFFS))
    y = fp.add(y, fp.mul(ex, fp.const(LOG_LN2_LO)))
    y = fp.add(y, fp.mul(z2, fp.const(-0.5)))
    return fp.add(fp.add(z, y), fp.mul(ex, fp.const(LOG_LN2_HI)))


def relu2_term(fp: Any, x: Any) -> Any:
    """``mul(r, r)`` with ``r = fmax(x, 0)``: ReLU^2 of one fp32 accumulator (FlashInfer ``ActivationType.Relu2``);
    the clamp is the order-preserving ``fmax`` of the routing."""
    r = fp.fmax(x, fp.const(0.0))
    return fp.mul(r, r)


def _clamp_sym(fp: Any, u: Any, limit: float) -> Any:
    """``fmin(fmax(u, -limit), limit)``: the linear branch's symmetric clamp."""
    return fp.fmin(fp.fmax(u, fp.const(-limit)), fp.const(limit))


def act_term(fp: Any, act: str, g: Any, hw: bool = False) -> Any:
    """The gated chains' activation of the gate alone (``silu``, ``gelu_tanh``, ``gelu``): ``glu_pre`` multiplies it
    by the up accumulator. The parameterised chains (``swiglu_oai``, ``swiglu_step``, ``situ``, ``powlu``) mix the two
    branches and live in :func:`glu_pre`. ``hw``: the hardware arithmetic of the transcendental steps."""
    assert act in ("silu", "gelu_tanh", "gelu"), act
    if act == "silu":
        return silu_term(fp, g, hw)
    return gelu_tanh_term(fp, g, hw) if act == "gelu_tanh" else gelu_term(fp, g, hw)


def ungated_term(fp: Any, act: str, x: Any, hw: bool = False) -> Any:
    """The ungated chains on one accumulator: ReLU^2, the identity, ReLU (``fmaxc(x, 0)``: the device's zero rule, so an
    accumulator of ``-0`` gives ``+0``), SiLU, GELU (the last two in the hardware arithmetic under ``hw``)."""
    assert act in UNGATED_ACTS, act
    if act == "relu2":
        return relu2_term(fp, x)
    if act == "identity":
        return x
    if act == "relu":
        return fp.fmaxc(x, fp.const(0.0))
    if act == "silu":
        return silu_term(fp, x, hw)
    return gelu_term(fp, x, hw)


def act_elem(
    fp: Any,
    acc: Any,
    act: str = "relu2",
    out_fmt: str = "bf16",
    params: Sequence[Optional[float]] = (),
    hw: bool = False,
) -> Any:
    """The ungated GEMM1 epilogue chain: ``cvt(act(acc))`` from one fp32 accumulator, ``act`` in ``UNGATED_ACTS``
    (no ungated chain takes parameters)."""
    assert not tuple(params), (act, params)
    return fp.cvt_out(ungated_term(fp, act, acc, hw), out_fmt)


def glu_pre(
    fp: Any,
    g: Any,
    u: Any,
    act: str = "silu",
    params: Sequence[Optional[float]] = (),
    hw: bool = False,
) -> Any:
    """The gated activation before any rounding, in fp32, on the (gate, up) accumulator pair:

    * ``silu`` / ``gelu_tanh`` / ``gelu``: ``mul(act(g), u)`` (FlashInfer's default ``SwiGLU``, ``GeGLUTanh``,
      ``GeGLU``);
    * ``swiglu_oai (alpha, beta, limit)``: ``g' = fmin(g, limit)``, ``u' = clamp(u, +-limit)``,
      ``mul(mul(g', sigmoid(mul(alpha, g'))), add(u', beta))`` (``SwiGLU`` with other parameters);
    * ``swiglu_step (limit,)``: ``mul(fmin(silu(g), limit), clamp(u, +-limit))`` (``SwiGLUStep``);
    * ``situ (gate_scale, linear_scale, clamp_limit)``: the optional clamps first (``fmin(g, cl)``, ``clamp(u, +-cl)``),
      then ``mul(mul(mul(gs, tanh(div(g, gs))), sigmoid(g)), mul(ls, tanh(div(u, ls))))`` (``u`` as is without a
      linear scale) (``SiTU``); small gate and linear accumulators round through the declared tanh form, whose
      subtraction from ``2 sigmoid(2 z)`` rounds the smallest magnitudes to zero;
    * ``powlu (m, limit)``: ``gp = fmaxc(g, 0)`` (the device's zero rule), ``e = div(m, add(sqrt(gp), 1))``, the positive branch
      ``pos = fmin(exp(mul(e, log(gp))), mul(gp, 2^100))`` (zero exactly at ``gp = 0``), the activation
      ``mul(add(pos, fmin(g, 0)), sigmoid(g))`` (SiLU on the negative side), ``fmin(., limit)`` when a limit is given,
      times ``clamp(u, +-limit)`` (``PowLU``).

    Every operation is a single correctly rounded binary32 operation, an exact one, or the declared ``exp`` / ``log``
    / ``erf`` chains above. ``hw``: the hardware arithmetic of the exponential and the divisions (``HW_ACTS``; the PowLU
    chain has no hardware form)."""
    assert act in ACTS, act
    params = tuple(params)
    assert not hw or act in HW_ACTS, (act, "no hardware form")
    if act in ("silu", "gelu_tanh", "gelu"):
        assert not params, (act, params)
        return fp.mul(act_term(fp, act, g, hw), u)
    if act == "swiglu_oai":
        alpha, beta, limit = params
        gl = fp.fmin(g, fp.const(limit))
        ul = _clamp_sym(fp, u, limit)
        return fp.mul(
            fp.mul(gl, sigmoid_term(fp, fp.mul(fp.const(alpha), gl), hw)),
            fp.add(ul, fp.const(beta)),
        )
    if act == "swiglu_step":
        (limit,) = params
        return fp.mul(fp.fmin(silu_term(fp, g, hw), fp.const(limit)), _clamp_sym(fp, u, limit))
    if act == "situ":
        gs, ls, cl = params
        if cl is not None:
            g = fp.fmin(g, fp.const(cl))
            u = _clamp_sym(fp, u, cl)
        gt = fp.mul(
            fp.mul(fp.const(gs), tanh_term(fp, _rdiv(fp, g, fp.const(gs), hw), hw)),
            sigmoid_term(fp, g, hw),
        )
        ut = u if ls is None else fp.mul(fp.const(ls), tanh_term(fp, _rdiv(fp, u, fp.const(ls), hw), hw))
        return fp.mul(gt, ut)
    m, limit = params
    gp = fp.fmaxc(g, fp.const(0.0))
    e = fp.div(fp.const(m), fp.add(fp.sqrt(gp), fp.const(1.0)))
    pos = fp.fmin(exp_term(fp, fp.mul(e, log_term(fp, gp))), fp.mul(gp, fp.const(HUGE)))
    a = fp.mul(fp.add(pos, fp.fmin(g, fp.const(0.0))), sigmoid_term(fp, g))
    if limit is None:
        return fp.mul(a, u)
    return fp.mul(fp.fmin(a, fp.const(limit)), _clamp_sym(fp, u, limit))


def glu_elem(
    fp: Any,
    g: Any,
    u: Any,
    act: str = "silu",
    out_fmt: str = "bf16",
    params: Sequence[Optional[float]] = (),
    hw: bool = False,
) -> Any:
    """``cvt(glu_pre(g, u))``: ``swiglu_elem`` for ``act = "silu"`` (the same term), the other gated chains otherwise."""
    return fp.cvt_out(glu_pre(fp, g, u, act, params, hw), out_fmt)


def params_key(params: Sequence[Optional[float]]) -> Tuple[Optional[float], ...]:
    """The parameters as binary32 values (``None`` kept): what the terms, the fingerprint and the kernel names carry."""
    return tuple(None if v is None else fp32.to_f32(float(v)) for v in params)
