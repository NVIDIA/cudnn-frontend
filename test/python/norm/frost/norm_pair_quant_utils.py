# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the norm pair + quantize decode step's test modules: the launch arms, the operand builders (built on the
HOST), the host references and the device gate.  Not a test module (no ``test_`` prefix); imported by name from the sibling
modules (pytest puts their directory on ``sys.path``).

THE REFERENCES are statements about BYTES, in two parts that the step composes.

1. *The per-row FP8 rule* (:func:`quantize_rows`), on the host in fp64 with every fp32 rounding point spelled::

       amax    = max |y_j|                                  over the row of BOTH halves: exact
       scale   = max( fp32(amax / 448), FLOOR )             FLOOR = the fp32 bits 0x36924925 = fp32(1 / (448 * 512))
       inv     = fp32( 1 / scale )
       p_j     = fp32( y_j * inv )
       code_j  = e4m3( p_j )                                nearest E4M3 value, ties to the even code, saturating at +-448, sign kept

   It is the rule of ``cudnn.RowQuantizeFp8Decode``, restated here from that step's test reference
   (``test/python/row_quantize/frost/row_quantize_fp8_decode_utils.py``: ``f32``, ``e4m3_values``, ``e4m3_encode``, ``row_scales``,
   ``reference`` -- keep the two in step).  A quotient or a product of two fp32 values formed in fp64 and rounded once to fp32 is
   the correctly rounded fp32 result, so no fp32 kernel of the host is trusted for a division.

2. *The normalized values* ``y`` the rule is applied to.  The step's normalization holds an approximate reciprocal root, so ``y``
   of arbitrary operands is not a host statement: for those the device cells take each half's ``y`` from the public
   ``cudnn.AddNormQuantDecode`` in its form ``add=False, bf16=True, quant=None`` (the composition the step replaces) and compare
   every byte.  For CONSTRUCTED operands ``y`` is decided on the host (:func:`decided_y`): with ``y* = v (1 + w) /
   sqrt(mean(v^2) + eps)`` in fp64 (``eps`` and ``1 + w`` at their fp32 values), the kernel's fp32 value before its ONE rounding to
   bf16 is within ``17 x 2^-24`` relative of ``y*``, in units of 2^-24 (one fp32 rounding): 18 roundings on the deepest path of
   the all-positive sum of squares (8 fused steps, 5 + 5 butterfly levels) and one each for the division and the ``eps``
   addition, the twenty halved by the root (10); the approximate root itself, 2^-22 (4) -- ``rsqrt.approx.f32`` is specified to
   a relative error of at most 2^-22.9 over the positive finite range, the bound ``test_tile_dsl_rowwise.py`` holds a device
   to; one for ``1 + w`` (1); two multiplications (2) -- so wherever ``y* (1 - m)`` and ``y* (1 + m)`` round to ONE bf16 value
   for ``m = DECIDED_MARGIN = 2^-16 = 256 x 2^-24`` (fifteen times that distance) the kernel's ``y`` is that value, and the
   builder refuses every operand set where an element is not decided.  Nothing is compared under a tolerance.

EXACT OPERANDS (:func:`exact_operands`): rows of ``v = +-1`` have a sum of squares of exactly ``hidden`` and a mean of exactly 1, so
``y_j`` is exactly ``+-(1 + w_j)`` for every bf16 target ``t_j = 1 + w_j`` whose ``w_j`` is a bf16 value: the WEIGHT places ``y`` on
chosen values, and :func:`decided_y` confirms it.
"""

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from cudnn.norm.frost import norm_pair_quant_decode as entry  # noqa: E402

HIDDEN = 5120
WIDTH = 2 * HIDDEN
EPS = 1e-6
VEC = 8
BF16, U8, I16, E4M3, FP32, FP64 = torch.bfloat16, torch.uint8, torch.int16, torch.float8_e4m3fn, torch.float32, torch.float64
E4M3_MAX = 448.0
FLOOR_BITS = 0x36924925  # fp32(1 / (448 * 512))
KNEE_PATTERN = 0x3B00  # the bf16 pattern of 2**-9: the row maximum at which amax / 448 equals the floor
EPS_BITS = 0x358637BD  # fp32(1e-6): the constant the kernel adds
#: the relative margin :func:`decided_y` requires around the fp64 value of every element (the module docstring)
DECIDED_MARGIN = 2.0**-16
#: the served launch arms as ``(pdl, pdl_release)``: off; wait only; release + wait
LAUNCH_ARMS = ((None, None), (True, False), (True, None))
LAUNCH_ARM_IDS = ("plain", "wait", "release-wait")


def make_entry(device, arm=(None, None), hidden=HIDDEN, eps=EPS):
    return entry.NormPairQuantDecode(device, hidden, eps, pdl=arm[0], pdl_release=arm[1])


def f32(bits):
    """The fp32 value of a bit pattern, as a 0-d host tensor."""
    return torch.tensor(bits, dtype=torch.int32).view(FP32)


def bf16_from_patterns(patterns):
    """bf16 values from their 16-bit patterns (an integer tensor of values 0 .. 0xFFFF)."""
    return (patterns.to(torch.int32) & 0xFFFF).to(I16).view(BF16)


# ---------------------------------------------------------------------------------------------------------------------------
# the per-row FP8 rule (the module docstring's part 1)
# ---------------------------------------------------------------------------------------------------------------------------
def e4m3_values():
    """The 127 finite non-negative E4M3 magnitudes by code ``0 .. 0x7E`` (fp64, increasing): ``m / 8 x 2**-6`` at exponent field 0,
    ``(1 + m / 8) x 2**(e - 7)`` otherwise; code ``0x7E`` is 448."""
    code = torch.arange(0x7F, dtype=torch.int64)
    e, m = code >> 3, (code & 7).to(FP64)
    return torch.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * torch.exp2((e - 7).to(FP64)))


def e4m3_encode(p):
    """The E4M3 code bytes (host uint8) of fp32 values without a NaN: the nearest E4M3 magnitude, an exact tie to the EVEN code,
    saturation at 448, the sign bit of the value kept (a negative value that rounds to zero is the code ``0x80``)."""
    values = e4m3_values()
    a = p.abs().to(FP64).clamp(max=E4M3_MAX)
    hi = torch.searchsorted(values, a).clamp(max=0x7E)  # the first code whose magnitude is not below a
    lo = (hi - 1).clamp(min=0)
    below, above = a - values[lo], values[hi] - a
    take_hi = (above < below) | ((above == below) & (hi % 2 == 0))
    code = torch.where(take_hi, hi, lo)
    return (code | (torch.signbit(p).to(torch.int64) << 7)).to(U8)


def row_scales(amax):
    """``(scale, inv)`` (host fp32) of row maxima ``amax`` (host fp32, finite, non-negative): the two correctly rounded
    divisions and the floor."""
    floor = f32(FLOOR_BITS)
    scale = torch.maximum((amax.to(FP64) / E4M3_MAX).to(FP32), floor)
    inv = (1.0 / scale.to(FP64)).to(FP32)
    return scale, inv


def quantize_rows(y):
    """``(codes uint8 [rows, columns], scales fp32 [rows, 1])`` of finite bf16 rows ``y`` (any device; the arithmetic runs on the
    host): the five lines of the module docstring's part 1, ONE scale per row over all of its columns."""
    yf = y.detach().cpu().to(FP32)
    assert bool(torch.isfinite(yf).all()), "the rule is defined for finite rows"
    scale, inv = row_scales(yf.abs().amax(dim=1))
    product = (yf.to(FP64) * inv.to(FP64)[:, None]).to(FP32)
    return e4m3_encode(product), scale[:, None].contiguous()


def assert_bytes(codes, scales, want_codes, want_scales, label=""):
    """Every code byte and every scale bit of the live rows equals the wanted one (host tensors of :func:`quantize_rows`); a
    mismatch names its count and its first position."""
    rows = want_codes.shape[0]
    got_codes = codes.detach()[:rows].view(U8).cpu()
    got_scales = scales.detach()[:rows].cpu()
    assert got_scales.shape == want_scales.shape and got_scales.dtype == FP32, f"{label}: scales are {tuple(got_scales.shape)} {got_scales.dtype}"
    assert got_codes.shape == want_codes.shape, f"{label}: codes are {tuple(got_codes.shape)}"
    differ = got_scales.view(torch.int32) != want_scales.view(torch.int32)
    if bool(differ.any()):
        row = int(differ.nonzero()[0, 0])
        got, want = int(got_scales.view(torch.int32)[row, 0]) & 0xFFFFFFFF, int(want_scales.view(torch.int32)[row, 0]) & 0xFFFFFFFF
        raise AssertionError(f"{label}: {int(differ.sum())} of {rows} scales differ; row {row}: got 0x{got:08x}, want 0x{want:08x}")
    differ = got_codes != want_codes
    if bool(differ.any()):
        row, column = (int(v) for v in differ.nonzero()[0])
        raise AssertionError(
            f"{label}: {int(differ.sum())} of {differ.numel()} codes differ; first at ({row}, {column}): got "
            f"0x{int(got_codes[row, column]):02x}, want 0x{int(want_codes[row, column]):02x}"
        )


# ---------------------------------------------------------------------------------------------------------------------------
# the composition the step replaces: each half through the public RMSNorm decode step, then the rule (a device reference)
# ---------------------------------------------------------------------------------------------------------------------------
_NORMS = {}


def norms_side_by_side(a, b, weight_a, weight_b):
    """``y`` bf16 ``[rows, 2 x hidden]`` (host), ``a``'s half first: the normalized values ``cudnn.AddNormQuantDecode`` writes for
    each half in its form ``add=False, bf16=True, quant=None`` (one entry per device, built through the public class; each call
    writes a fresh caller-owned output).  The operands are device tensors; a half that is the rows of a wider slab is passed
    as a contiguous copy of its values."""
    dev = a.device
    if str(dev) not in _NORMS:
        _NORMS[str(dev)] = cudnn.AddNormQuantDecode(dev, HIDDEN, EPS, add=False, bf16=True, quant=None)
    norm = _NORMS[str(dev)]
    halves = []
    for x, w in ((a, weight_a), (b, weight_b)):
        out = torch.full((x.shape[0], HIDDEN), float("nan"), dtype=BF16, device=dev)
        y, _, _ = norm(x.contiguous(), None, w, None, out=out)
        torch.cuda.synchronize(dev)
        halves.append(y.cpu())
    return torch.cat(halves, dim=1)


def assert_composition(codes, scales, operands, label=""):
    """Every code byte and every scale bit of the live rows equals the per-row rule applied on the host to the two norms' outputs
    side by side (``operands`` = ``(a, b, weight_a, weight_b)`` on the device): the statement of record, without a bracket."""
    want_codes, want_scales = quantize_rows(norms_side_by_side(*operands))
    assert_bytes(codes, scales, want_codes, want_scales, label)


# ---------------------------------------------------------------------------------------------------------------------------
# the normalized values of constructed operands, decided on the host (the module docstring's part 2)
# ---------------------------------------------------------------------------------------------------------------------------
def decided_y(a, b, weight_a, weight_b):
    """``y`` bf16 ``[rows, 2 x hidden]`` (host), ``a``'s half first: the normalized values of operands on which the kernel's
    rounding chain leaves no choice.  Refuses (``AssertionError``) an operand set that holds a value outside ``2^-40 .. 2^40`` (the
    stated distance needs every fp32 intermediate normal) or an element whose fp64 value is within ``DECIDED_MARGIN`` of a bf16
    rounding boundary.  A zero keeps the sign of ``v`` times the sign of ``1 + w``, as the kernel's two multiplications give it."""
    eps = float(f32(EPS_BITS))
    halves = []
    for name, v, w in (("a", a, weight_a), ("b", b, weight_b)):
        v64 = v.detach().cpu().to(FP64)
        gain = (w.detach().cpu().reshape(-1).to(FP32) + 1.0).to(FP64)  # one fp32 addition: the kernel's own 1 + w
        for what, t in ((name, v64), (f"1 + weight_{name}", gain)):
            size = t.abs()
            assert bool(((size == 0) | ((size >= 2.0**-40) & (size <= 2.0**40))).all()), f"{what} holds a value outside 2^-40 .. 2^40"
        inv = 1.0 / torch.sqrt((v64 * v64).sum(dim=1, keepdim=True) / v64.shape[1] + eps)
        exact = (v64 * inv) * gain
        y = exact.to(BF16)
        for side in (1.0 - DECIDED_MARGIN, 1.0 + DECIDED_MARGIN):
            undecided = (exact * side).to(BF16).view(I16) != y.view(I16)
            assert not bool(undecided.any()), f"{int(undecided.sum())} element(s) of {name}'s half are not decided on the host"
        halves.append(y)
    return torch.cat(halves, dim=1)


def bf16_exact(values):
    """``values`` (fp32 tensor) as bf16 after asserting that every one IS a bf16 value."""
    out = values.float().to(BF16)
    assert bool((out.float() == values.float()).all()), "a value of an exact cell is not a bf16 value"
    return out


def exact_operands(targets_a, targets_b, signs_a, signs_b, device="cpu"):
    """``(a, b, weight_a, weight_b, y)`` of the EXACT construction: ``targets_*`` ``[hidden]`` non-negative bf16-valued fp32 (the
    wanted ``|y|`` per column of a half), ``signs_*`` ``[rows, hidden]`` of +-1.  ``a = signs_a``, ``weight_a = targets_a - 1`` (and
    the same for ``b``); ``y = cat(signs_a x targets_a, signs_b x targets_b)`` on the host (a zero target gives the signed zero of the
    operand's sign), confirmed by :func:`decided_y`."""
    operands, wanted = [], []
    for targets, signs in ((targets_a, signs_a), (targets_b, signs_b)):
        assert targets.shape == (HIDDEN,) and signs.shape[1] == HIDDEN and bool((signs.abs() == 1).all()) and bool((targets >= 0).all())
        weight = bf16_exact(targets.float() - 1.0)
        assert bool((weight.float() + 1.0 == bf16_exact(targets).float()).all()), "1 + w is not the target in fp32"
        operands.append((bf16_exact(signs.float()), weight))
        wanted.append(bf16_exact(signs.float() * targets.float()))
    (a, weight_a), (b, weight_b) = operands
    y = torch.cat(wanted, dim=1)
    assert torch.equal(decided_y(a, b, weight_a, weight_b).view(I16), y.view(I16)), "the exact construction is not what the chain decides"
    return a.to(device), b.to(device), weight_a.to(device), weight_b.to(device), y


def exact_signs(rows, seed=0):
    """``[rows, hidden]`` of +-1 from a CPU generator."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.where(torch.rand(rows, HIDDEN, generator=gen) < 0.5, -1.0, 1.0)


def exact_targets(peak, block=()):
    """``[hidden]`` targets of an exact cell: 1.0 everywhere, ``peak`` in the first and in the last column, ``block`` (a sequence of
    values) from column 64 on, a stretch of zeros at columns 320 .. 335."""
    t = torch.ones(HIDDEN)
    t[0], t[-1] = peak, peak
    t[64 : 64 + len(block)] = torch.tensor(block, dtype=FP32)
    t[320:336] = 0.0
    return t


#: the constructed rows (:func:`constructed_rows`): the columns of each half whose gain ``1 + w`` is not zero, as ``column -> gain``
#: (the first and the last column of each half among them); every other column has ``w = -1`` and writes a signed zero
GAINS_A = {0: 224.0, 1: 216.0, 2: 200.0, **{c: 1.0 for c in range(8, 16)}, HIDDEN - 1: 224.0}
GAINS_B = {0: 224.0, **{c: 1.0 for c in range(HIDDEN - 16, HIDDEN - 8)}, HIDDEN - 1: 224.0}
#: the first of the eight unit-gain columns of each half: a value placed there is the row's ``y`` at that column
PLACED_A, PLACED_B = 8, HIDDEN - 16
#: values placed in the eight unit-gain columns of ``a`` and of ``b`` in the row "ties": under the row scale 0.5 their products are
#: values on the E4M3 grid, exact rounding ties, subnormal codes and signed zeros
TIES_A = (0.5, 0.5625, 0.53125, 0.59375, -0.53125, 2.0**-8, 2.0**-10, 2.0**-11)
TIES_B = (-(2.0**-11), 1.5 * 2.0**-10, 2.0**-12, 0.0, -0.0, 1.0, -1.0, 0.75)
#: the row maxima of the rows "a row maximum of ...": bf16 values whose scale is not a power of two
ODD_MAXIMA = tuple((129 + 5 * i) / 256 for i in range(24))


def constructed_rows(device="cpu"):
    """``(a, b, weight_a, weight_b, y, names)``: rows whose normalized values are decided by construction (``y`` bf16
    ``[rows, 2 x hidden]`` on the host, by :func:`decided_y`; ``names`` the rows in order).  The weights give every column the gain
    zero but the columns of ``GAINS_A`` / ``GAINS_B``; a row is +1 at its even and -1 at its odd columns (signed zeros behind the
    zero gain, a mean of squares next to 1), zero at the gain columns, and holds the values its name says there: a value at a
    unit-gain column is ``y`` itself, a +-1 at a column of gain ``g`` is ``y = +-g``.  The first two rows are zero and negative
    zero throughout."""
    knee = [float(bf16_from_patterns(torch.tensor([KNEE_PATTERN + step])).float()) for step in (-1, 0, 1)]
    ties = {("a", 0): 1.0, ("a", 1): 1.0, ("a", 2): -1.0, ("b", HIDDEN - 1): -1.0}
    ties.update({("a", PLACED_A + i): v for i, v in enumerate(TIES_A)})
    ties.update({("b", PLACED_B + i): v for i, v in enumerate(TIES_B)})
    rows = [
        ("a zero row", 0.0, {}),
        ("a row of negative zeros", -0.0, {}),
        ("a row maximum below the knee", None, {("a", PLACED_A): knee[0]}),
        ("a row maximum at the knee", None, {("a", PLACED_A): knee[1]}),
        ("a row maximum above the knee", None, {("a", PLACED_A): knee[2]}),
        ("a negative row maximum at the knee, in b", None, {("b", PLACED_B): -knee[1]}),
        ("one value in the first column of a", None, {("a", 0): 1.0}),
        ("one value in the last column of a", None, {("a", HIDDEN - 1): -1.0}),
        ("one value in the first column of b", None, {("b", 0): -1.0}),
        ("one value in the last column of b", None, {("b", HIDDEN - 1): 1.0}),
        ("ties", None, ties),
    ]
    rows += [(f"a row maximum of {value!r}", None, {("a", PLACED_A): value}) for value in ODD_MAXIMA]
    a, b = torch.zeros(len(rows), HIDDEN), torch.zeros(len(rows), HIDDEN)
    alternating = torch.where(torch.arange(HIDDEN) % 2 == 0, 1.0, -1.0)
    for r, (_, everywhere, placed) in enumerate(rows):
        for half, gains in ((a, GAINS_A), (b, GAINS_B)):
            if everywhere is None:
                half[r] = alternating
                half[r, list(gains)] = 0.0
            else:
                half[r] = everywhere
        for (which, column), value in placed.items():
            (a if which == "a" else b)[r, column] = value
    weights = []
    for gains in (GAINS_A, GAINS_B):
        weight = torch.full((HIDDEN,), -1.0)
        weight[list(gains)] = torch.tensor(list(gains.values())) - 1.0
        weights.append(bf16_exact(weight))
    a, b = bf16_exact(a), bf16_exact(b)
    y = decided_y(a, b, *weights)
    return a.to(device), b.to(device), weights[0].to(device), weights[1].to(device), y, [name for name, _, _ in rows]


# ---------------------------------------------------------------------------------------------------------------------------
# operands (built on the host: one seed gives one set of tensors on every GPU)
# ---------------------------------------------------------------------------------------------------------------------------
def make_operands(rows, device="cpu", seed=0, kind="random"):
    """``(a, b, weight_a, weight_b)`` bf16, finite, from a CPU generator and moved to ``device``.  ``random``: per half, normal
    values under a per-row magnitude spread over twenty octaves and a per-vector magnitude spread over six (so a row's largest
    normalized value varies and sits in either half), weights ``0.3 N(0, 1)``.  ``structured``: the same draw with, cycling over
    the rows, a zero row, a row of negative zeros, a half of tiny values whose squares underflow fp32, a half of huge values whose
    sum of squares overflows it, ONE non-zero element in the first / the last column of either half beside a zero or a random
    other half, and a row of two values of opposite sign; and weights with a stretch of ``-1`` (zero outputs), a stretch below
    ``-1`` (a negative gain) and a stretch of large gains at the end of ``b``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def half():
        base = torch.randn(rows, HIDDEN // VEC, VEC, generator=gen)
        row_mag = torch.exp2(torch.empty(rows, 1, 1).uniform_(-12.0, 8.0, generator=gen))
        vec_mag = torch.exp2(torch.empty(rows, HIDDEN // VEC, 1).uniform_(-6.0, 0.0, generator=gen))
        return (base * vec_mag * row_mag).reshape(rows, HIDDEN).to(BF16)

    a, b = half(), half()
    weight_a = (torch.randn(HIDDEN, generator=gen) * 0.3).to(BF16)
    weight_b = (torch.randn(HIDDEN, generator=gen) * 0.3).to(BF16)
    if kind == "structured":
        weight_a[300:316] = -1.0  # 1 + w == 0: a stretch of zero outputs
        weight_a[400:408] = -2.5  # a negative (1 + w)
        weight_b[HIDDEN - 8 :] = 5.0
        for row in range(rows):
            shape = row % 12
            if shape == 0:
                a[row], b[row] = 0.0, 0.0
            elif shape == 1:
                a[row], b[row] = -0.0, -0.0
            elif shape == 2:
                a[row] = (a[row].float() * 1e-25).to(BF16)  # every square underflows: the mean is below eps
            elif shape == 3:
                b[row] = (b[row].float().sign() * 1.0e25).to(BF16)  # the sum of squares overflows fp32
            elif shape in (4, 5, 6, 7):
                spiked, other = (a, b) if shape in (4, 5) else (b, a)
                spiked[row] = 0.0
                spiked[row, 0 if shape in (4, 6) else HIDDEN - 1] = -700.0 if row % 2 else 300.0
                if shape in (5, 6):
                    other[row] = 0.0
            elif shape == 8:
                a[row] = torch.tensor([1.5, -1.5]).to(BF16).repeat(HIDDEN // 2)
                b[row] = torch.tensor([-0.75, 0.75]).to(BF16).repeat(HIDDEN // 2)
            elif shape == 9:
                b[row] = a[row]  # one row in both halves, under the two weights
    elif kind != "random":
        raise ValueError(kind)
    assert all(bool(torch.isfinite(t.float()).all()) for t in (a, b, weight_a, weight_b))
    return a.to(device), b.to(device), weight_a.to(device), weight_b.to(device)


def rows_of_a_slab(t, device, extra=24, fill=3.0e38):
    """The rows of ``t`` (host ``[rows, hidden]``) as the leading columns of a WIDER slab on ``device``: a view that is contiguous
    along its last axis with a row stride of ``hidden + extra`` elements; the columns between two rows hold ``fill``."""
    slab = torch.full((t.shape[0], t.shape[1] + extra), fill, dtype=t.dtype)
    slab[:, : t.shape[1]] = t
    view = slab.to(device)[:, : t.shape[1]]
    assert view.stride() == (t.shape[1] + extra, 1) and (t.shape[0] == 1 or not view.is_contiguous())
    return view


def kept_token_rows(t, device, tokens=3, kept=1, fill=3.0e38):
    """The rows of ``t`` (host ``[rows, hidden]``) as token ``kept`` of every sequence of a ``[rows, tokens, hidden]`` slab on
    ``device`` -- the view ``slab[:, kept]``: contiguous along its last axis, a row stride of ``tokens x hidden`` elements; the
    other tokens hold ``fill``."""
    slab = torch.full((t.shape[0], tokens, t.shape[1]), fill, dtype=t.dtype)
    slab[:, kept] = t
    view = slab.to(device)[:, kept]
    assert view.stride() == (tokens * t.shape[1], 1)
    return view


def _device_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if not entry.cc_supported(cc):
        pytest.skip(f"the norm pair + quantize decode step serves cc 10.x; this device is {cc[0]}.{cc[1]}")
    msg = entry._dsl_error(cc)
    if msg is not None:
        pytest.skip(msg)
    return dev
