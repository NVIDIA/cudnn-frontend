# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the attention gate + quantize decode step's test modules: the operand builders, the fp64 reference with its two
assertions (the bracket and the true-nearest margin rule), the torch model of the rounding convention on the device, and the device gate.
Not a test module (no ``test_`` prefix); imported by name from the sibling modules (pytest puts their directory on ``sys.path``).

THE REFERENCE.  The step's contract is a rounding CHAIN (``e4m3(bf16(a / (1 + exp(-g))) * (1 / s))``), so a tolerance on values is the
wrong tool; the reference is three statements about BYTES, strongest last:

1. *The bracket* (independent of any GPU arithmetic).  With ``t = a / (1 + exp(-g))`` in fp64 on the bf16 operands (``exp(-g)`` = +inf where
   it exceeds the fp32 maximum, the kernel's fp32 overflow) and ``lo``, ``hi`` the two bf16 values that bracket ``t`` (equal where ``t`` is a
   bf16 value), EVERY byte is ``q(lo)`` or ``q(hi)``, ``q(v) = e4m3(clamp(fp32(v) * inv, +-448))`` with ``inv`` the correctly rounded fp32
   reciprocal of the scale: one fp32 multiply and one nearest-even cast, both exactly reproducible in torch.  The kernel's fp32 chain
   (the exponential, one add, one division) stays within a few fp32 units of ``t``, 2^-16 of a bf16 unit, so its bf16 rounding can only land on
   a neighbour of ``t``; after that the kernel and ``q`` do the same two exact operations.
2. *The true-nearest margin rule* (catches a kernel that truncates, or rounds the other way, which the bracket alone would pass).  Wherever
   ``t`` is further than ``MARGIN_ULP32`` fp32 units from the midpoint of its bracket, the byte is ``q`` of the TRUE nearest bf16 of ``t``
   (chosen by comparing ``t`` with the midpoint in fp64, never by a cast that rounds twice).  No share, no floor: inside the margin the fp32
   quotient may sit on the other side of (or exactly on) the midpoint, which is the chain's own behaviour, and statement 1 still holds there.
3. *The torch model on the device* (``device_model``): the same chain spelled with torch's CUDA ``exp``, asserted BITWISE under the recorded
   flag ``DEVICE_MODEL_BITWISE``.  It is not independent of the toolchain (both exponentials are the same algorithm), which is why it comes
   last; if the two lowerings ever part, the flag changes with the measurement and statements 1 and 2 stand.
"""

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from cudnn.attention_gate.frost import gate_quant_decode as entry  # noqa: E402
from cudnn.attention_gate.frost.kernel import gate_quant_decode_config as kcfg  # noqa: E402

FLT_MAX = 3.4028234663852886e38
E4M3_MAX = 448.0
SCALES = (0.01, 0.02, 1.0, 2.0**-10, 37.5)  # the scales of the reference cells (a small, a typical, unit, a power of two, a large one)

# MEASURED on a cc 10.3 part (CuTe DSL 4.8.0) over EVERY (attn, gate) bf16 pair, 2^32 pairs per scale, at the five SCALES -- the census
# module beside this one is the measurement and its command (``pytest -m L2 attention_gate/frost/test_gate_quant_decode_census.py``):
# 0 bytes outside the bracket; the bytes that are not q(true nearest) number 2 / 2 / 32 / 32 / 0 and sit at most 0.82 fp32 units from
# the bracket's midpoint; the torch model's bf16 value leaves the true nearest on 998,698 of the 4,261,478,400 finite pairs, at most 1.17
# fp32 units from the midpoint.  The rule's margin is the larger measurement DOUBLED, rounded up.  Never widen it to pass a cell: a byte
# beyond the margin that is not q(true nearest) is a finding, and the census module fails when a runtime measures more than half of it.
MARGIN_ULP32 = 2.5

# RECORDED (same measurement): the torch model on the device equals the entry on every finite pair at every scale (5 x 4,261,478,400 bytes).
# Only a commit that carries a measurement showing the two exponential lowerings part (another compiler flavour, another torch) may set
# this False; statements 1 and 2 of the module docstring are then the whole reference.
DEVICE_MODEL_BITWISE = True


def scale_tensor(value, device, zero_d=False):
    return torch.tensor(value if zero_d else [value], dtype=torch.float32, device=device)


# every (attn, gate) pair of these lands in the first elements of an ``adversarial`` slab: saturation (|a| / scale >= 448 at the small scales),
# signed zeros, tiny and near-maximal magnitudes, E4M3 rounding midpoints at scale 1 (1.0625, 17), gates that saturate the sigmoid on either
# side (+-40), sit at the fp32 overflow of the exponential (+-88.5 / +-89, +-104) or far beyond it (+-700)
ADVERSARIAL_ATTN = (448.0, -448.0, 1e4, -1e4, 0.0, -0.0, 1e-30, -1e-30, 3.3895e38, -3.3895e38, 1.0625, -1.0625, 17.0, -17.0, 0.0146484375, 4.4765625)
ADVERSARIAL_GATE = (40.0, -40.0, 0.0, -0.0, 88.5, -88.5, 89.0, -89.0, 1e-30, 20.0, -20.0, 0.5, -0.5, 104.0, -104.0, 700.0, -700.0, 16.625, -16.625, 2.0)


def make_operands(rows, width, device, seed=0, kind="random"):
    """``attn`` / ``gate`` ``[rows, width]`` bf16, NaN-free and finite, from a CPU generator (the same values on every GPU): ``random`` =
    attn N(0, 1), gate 3 N(0, 1); ``adversarial`` = the same draw with every pair of the two special lists written from element 0 (and,
    where the slab holds it, once more three elements later so the pairs meet other positions inside a thread's eight elements), plus the
    smallest bf16 subnormals of both signs."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    attn = torch.randn(rows, width, generator=gen).to(device).bfloat16()
    gate = (torch.randn(rows, width, generator=gen) * 3).to(device).bfloat16()
    if kind == "adversarial":
        sa = torch.tensor(ADVERSARIAL_ATTN, device=device).bfloat16()
        sa = torch.cat([sa, torch.tensor([1, -32767], dtype=torch.int16, device=device).view(torch.bfloat16)])  # +-(smallest subnormal)
        sg = torch.tensor(ADVERSARIAL_GATE, device=device).bfloat16()
        pa, pg = sa.repeat_interleave(sg.numel()), sg.repeat(sa.numel())
        n = min(pa.numel(), attn.numel())
        attn.view(-1)[:n] = pa[:n]
        gate.view(-1)[:n] = pg[:n]
        if attn.numel() > 2 * pa.numel() + 3:
            attn.view(-1)[pa.numel() + 3 : 2 * pa.numel() + 3] = pa
            gate.view(-1)[pa.numel() + 3 : 2 * pa.numel() + 3] = pg
    elif kind != "random":
        raise ValueError(kind)
    assert bool(torch.isfinite(attn.float()).all()) and bool(torch.isfinite(gate.float()).all())
    return attn, gate


def _bits(v):
    return v.view(torch.int16).to(torch.int32) & 0xFFFF


def _from_bits(b):
    return b.to(torch.int16).view(torch.bfloat16)


def quantize(v_bf16, scale):
    """``q(v)``: the static E4M3 quantization of a bf16 value -- one fp32 multiply by the correctly rounded fp32 reciprocal of ``scale``, a
    clamp to +-448 (torch's cast reads NaN from 480 up where the hardware convert saturates; the clamp makes the two one function on every
    finite value) and torch's nearest-even E4M3 cast.  uint8 codes."""
    inv = torch.ones((), dtype=torch.float32, device=v_bf16.device) / scale.float().reshape(())
    return (v_bf16.float() * inv).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


def fp64_bracket(attn, gate):
    """The fp64 gated value ``t`` of finite bf16 operands with its bf16 bracket: ``(t, v, other, nearest, margin)`` -- ``v`` and ``other``
    are the two bf16 values that bracket ``t`` (equal where ``t`` is a bf16 value), ``nearest`` the TRUE round-to-nearest-even bf16 of
    ``t``, ``margin`` the distance of ``t`` from the bracket's midpoint in fp32 units of ``t`` (+inf where ``t`` is a bf16 value)."""
    ex = torch.exp(-gate.double())
    ex = torch.where(ex > FLT_MAX, torch.full_like(ex, float("inf")), ex)  # the kernel's fp32 exponential overflows there: the gated value is +-0
    t = attn.double() / (1.0 + ex)
    v = t.float().bfloat16()  # ONE end of the bracket (both roundings are monotone); which one is decided below, in fp64
    vb = _bits(v)
    sign, mag = vb & 0x8000, vb & 0x7FFF
    v64 = v.double()
    away = _from_bits(sign | (mag + 1).clamp(max=0x7F80))
    toward = _from_bits(sign | (mag - 1).clamp(min=0))
    other = torch.where(t.abs() > v64.abs(), away, torch.where(t.abs() < v64.abs(), toward, v))
    o64 = other.double()
    exact = t == v64
    dv, do = (t - v64).abs(), (t - o64).abs()
    tie = (dv == do) & ~exact  # t on the midpoint at fp64 resolution (e.g. an odd subnormal halved by a gate of 0): nearest-even decides
    nearest = torch.where(exact | (dv < do) | (tie & ((vb & 1) == 0)), v, other)
    _, exponent = torch.frexp(t.abs())
    ulp32 = torch.ldexp(torch.ones_like(t), exponent.clamp(min=-125) - 24)
    margin = torch.where(exact, torch.full_like(t, float("inf")), (t - (v64 + o64) * 0.5).abs() / ulp32)
    return t, v, other, nearest, margin


def device_model(attn, gate, scale):
    """The torch model of the convention on the operands' device: ``e4m3(bf16(a / (1 + exp(-g))) * inv)`` -- the sigmoid as a DIVISION (the
    product ``a * sigmoid(g)`` is another rounding), torch's ``exp``, the bf16 rounding of the quotient, then :func:`quantize`.  The same
    spelling as the staged-store model of the split-KV combine's suite (``test/python/sdpa/frost/test_split_combine_gate_e4m3.py``); keep
    the two in step.  uint8 codes."""
    a, g = attn.float(), gate.float()
    return quantize((a / (1.0 + torch.exp(-g))).to(torch.bfloat16), scale)


def product_form_model(attn, gate, scale):
    """NOT the convention: the PRODUCT form ``e4m3(bf16(a * sigmoid(g)) * inv)``.  One code apart from the step on rare elements; kept so a
    cell can pin that the two are different functions."""
    return quantize((attn.float() * torch.sigmoid(gate.float())).to(torch.bfloat16), scale)


def assert_reference(out, attn, gate, scale, label=""):
    """The three statements of the module docstring on one launch's bytes (``out``: E4M3 or its uint8 view; finite operands).  Call it
    with the operands' device CURRENT: the helper is plain torch math, and ``torch.ldexp`` (the fp32 unit of the margin rule) faults with
    an illegal memory access on a tensor of a non-current CUDA device (measured with torch 2.14.0 on two cc 10.7 devices)."""
    got = out.view(torch.uint8)
    assert got.shape == attn.shape, f"{label}: output shape {tuple(got.shape)} for operands {tuple(attn.shape)}"
    _, v, other, nearest, margin = fp64_bracket(attn, gate)
    q_v, q_o = quantize(v, scale), quantize(other, scale)
    outside = (got != q_v) & (got != q_o)
    n_out = int(outside.sum())
    assert (
        n_out == 0
    ), f"{label}: {n_out} of {got.numel()} bytes outside the bf16 bracket of the fp64 gated value (first at flat index {int(outside.reshape(-1).nonzero()[0])})"
    off = (margin > MARGIN_ULP32) & (got != quantize(nearest, scale))
    n_off = int(off.sum())
    assert n_off == 0, (
        f"{label}: {n_off} bytes are not the code of the true nearest bf16 although the gated value is more than {MARGIN_ULP32} fp32 units "
        f"from its bracket's midpoint (first at flat index {int(off.reshape(-1).nonzero()[0])}, margin {float(margin[off].min()):.3f})"
    )
    if DEVICE_MODEL_BITWISE:
        model = device_model(attn, gate, scale)
        n_model = int((got != model).sum())
        assert n_model == 0, f"{label}: {n_model} bytes differ from the torch model of the convention on the device (recorded bitwise)"


def _device_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if not entry.cc_supported(cc):
        pytest.skip(f"the attention gate + quantize decode step serves cc 10.x; this device is {cc[0]}.{cc[1]}")
    msg = entry._dsl_error(cc)
    if msg is not None:
        pytest.skip(msg)
    return dev


# ---------------------------------------------------------------------------------------------------------------------------
# The gate + ROW quantize decode step (``cudnn.AttentionGateRowQuantDecode``): another function than the step above -- the
# PRODUCT ``y = bf16(a x sigmoid(g))`` through two approximate instructions, then the row's own FP8 scale and the codes of ``y``.
#
# THE ROW REFERENCE.  The step stores no ``y``, only a scale and the codes of a row, so its reference is an EXISTENCE statement
# on those outputs, built from two host-side parts:
#
# 1. *The gated value*, by the gate's zone.  ``fp64_bracket`` above serves as it is (the product and the quotient are one real
#    number), with :func:`row_margin` in the place of ``MARGIN_ULP32``: an element is DECIDED -- its ``y`` is the true nearest
#    bf16 of ``t`` -- where ``t`` lies farther than the margin from its bracket's midpoint, and otherwise ``y`` is either end of
#    the bracket.  A gate at or below the fp32 overflow of the exponential (``g <= -89`` on the bf16 grid, ``-inf`` included) is
#    the bracket's overflow line: ``t`` is the signed zero of ``a``, a bf16 value, decided.
# 2. *The per-row FP8 rule*, exact on the host in fp64 with every fp32 rounding spelled (:func:`row_scales`,
#    :func:`e4m3_encode`): ``scale = max(fp32(amax / 448), FLOOR)``, ``inv = fp32(1 / scale)``, ``code = e4m3(fp32(y * inv))``.
#
# :func:`assert_row_reference` then states: every code is the code of a member of its element's set under the STORED scale's
# reciprocal, and the stored scale is the rule's scale of a row maximum formed from members that explain the codes.  A row whose
# elements are all decided is therefore bitwise ``row_quantize`` of the true nearest values.
#
# THE MARGIN IS DECLARED, NOT MEASURED: it follows from the documented bound of the two instructions (2 units in the last place
# each).  Never widen it to pass a cell -- a decided element off the true nearest is a finding.
# ---------------------------------------------------------------------------------------------------------------------------
from cudnn.attention_gate.frost import gate_row_quant_decode as row_entry  # noqa: E402

ROW_WIDTH = 6144
#: the served launch arms as ``(pdl, pdl_release)``: off; wait only; release + wait
ROW_LAUNCH_ARMS = ((None, None), (True, False), (True, None))
ROW_LAUNCH_ARM_IDS = ("plain", "wait", "release-wait")
ROW_FLOOR_BITS = 0x36924925  # fp32(1 / (448 * 512)): the floor of a row's scale
ROW_KNEE_PATTERN = 0x3B00  # the bf16 pattern of 2**-9: the row maximum at which amax / 448 equals the floor
#: the bf16 gates whose sigmoid is an fp32 subnormal, as a closed value range (the patterns 0xC2AF, 0xC2B0, 0xC2B1)
ROW_SUBNORMAL_GATES = (-88.5, -87.5)


def make_row_entry(device, arm=(None, None), width=ROW_WIDTH):
    return row_entry.AttentionGateRowQuantDecode(device, width, pdl=arm[0], pdl_release=arm[1])


def bf16_from_patterns(patterns):
    """bf16 values from their 16-bit patterns (an integer tensor of values 0 .. 0xFFFF)."""
    return (patterns.to(torch.int32) & 0xFFFF).to(torch.int16).view(torch.bfloat16)


def e4m3_values():
    """The 127 finite non-negative E4M3 magnitudes by code ``0 .. 0x7E`` (fp64, increasing): ``m / 8 x 2**-6`` at exponent field 0,
    ``(1 + m / 8) x 2**(e - 7)`` otherwise; code ``0x7E`` is 448."""
    code = torch.arange(0x7F, dtype=torch.int64)
    e, m = code >> 3, (code & 7).to(torch.float64)
    return torch.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * torch.exp2((e - 7).to(torch.float64)))


def e4m3_encode(p):
    """The E4M3 code bytes (host uint8) of fp32 values without a NaN: the nearest E4M3 magnitude, an exact tie to the EVEN code,
    saturation at 448, the sign bit of the value kept (a negative value that rounds to zero is the code ``0x80``)."""
    values = e4m3_values()
    a = p.abs().to(torch.float64).clamp(max=E4M3_MAX)
    hi = torch.searchsorted(values, a).clamp(max=0x7E)  # the first code whose magnitude is not below a
    lo = (hi - 1).clamp(min=0)
    below, above = a - values[lo], values[hi] - a
    take_hi = (above < below) | ((above == below) & (hi % 2 == 0))
    return (torch.where(take_hi, hi, lo) | (torch.signbit(p).to(torch.int64) << 7)).to(torch.uint8)


def row_scales(amax):
    """``(scale, inv)`` (host fp32) of row maxima ``amax`` (host fp32, finite, non-negative): the two correctly rounded divisions
    (formed in fp64, rounded once) and the floor."""
    floor = torch.tensor(ROW_FLOOR_BITS, dtype=torch.int32).view(torch.float32)
    scale = torch.maximum((amax.to(torch.float64) / E4M3_MAX).to(torch.float32), floor)
    return scale, (1.0 / scale.to(torch.float64)).to(torch.float32)


def row_quantize(y):
    """``(codes uint8 [rows, width], scales fp32 [rows, 1])`` of finite bf16 rows ``y`` (any device; the arithmetic runs on the
    host): the per-row FP8 rule, each row under its own scale."""
    yf = y.detach().cpu().to(torch.float32)
    assert bool(torch.isfinite(yf).all()), "the per-row rule is defined for finite rows"
    scale, inv = row_scales(yf.abs().amax(dim=1))
    return e4m3_encode((yf.to(torch.float64) * inv.to(torch.float64)[:, None]).to(torch.float32)), scale[:, None].contiguous()


def row_margin(attn, gate, t):
    """The declared margin of the gated value in fp32 units of ``t`` (host tensors): ``2 (|g| + 5)``, and at the gates whose
    sigmoid is an fp32 subnormal (``ROW_SUBNORMAL_GATES``) ``|a| x 2**-148`` more, expressed in the same units."""
    g = gate.double()
    margin = 2.0 * (g.abs() + 5.0)
    _, exponent = torch.frexp(t.abs())
    ulp32 = torch.ldexp(torch.ones_like(t), exponent.clamp(min=-125) - 24)
    subnormal = (g >= ROW_SUBNORMAL_GATES[0]) & (g <= ROW_SUBNORMAL_GATES[1])
    return torch.where(subnormal, margin + attn.double().abs() * 2.0**-148 / ulp32, margin)


def row_members(attn, gate):
    """``(first, second, nearest, decided)`` on the host: the bf16 values the gated value of each element may be -- ``first`` and
    ``second`` are the two ends of the bracket, both the true nearest where the element is ``decided`` (the gated value is a bf16
    value, or lies beyond :func:`row_margin` from the bracket's midpoint)."""
    a, g = attn.detach().cpu(), gate.detach().cpu()
    assert bool(torch.isfinite(a.float()).all()) and not bool(torch.isnan(g.float()).any()), "the reference needs a finite attn and a gate without a NaN"
    t, v, other, nearest, margin = fp64_bracket(a, g)
    decided = torch.isinf(margin) | (margin > row_margin(a, g, t))
    return torch.where(decided, nearest, v), torch.where(decided, nearest, other), nearest, decided


def _row_verdict(got_codes, got_scales, first, second):
    """``(outside, formed, inv, least)`` of host outputs whose scales are finite and at or above the floor: the codes that are
    not the code of a member of their element's set under the STORED scale's reciprocal ``inv`` (per row, fp64 of the fp32
    value), and per row whether the stored scale is the rule's scale of a row maximum that the members which explain the codes
    can form -- the largest of the smallest such magnitudes, ``least``, bounds it from below, and some member at or above that
    bound has the stored scale."""
    inv = (1.0 / got_scales.to(torch.float64)).to(torch.float32).to(torch.float64)
    explains = [got_codes == e4m3_encode((member.to(torch.float64) * inv).to(torch.float32)) for member in (first, second)]
    outside = ~(explains[0] | explains[1])
    inf = torch.full(first.shape, float("inf"))
    magnitudes = [torch.where(ok, member.float().abs(), inf) for ok, member in zip(explains, (first, second))]
    least = torch.minimum(*magnitudes).amax(dim=1, keepdim=True)
    stored = got_scales.view(torch.int32)
    formed = torch.zeros(first.shape[0], dtype=torch.bool)
    for magnitude in magnitudes:
        reach = torch.isfinite(magnitude) & (magnitude >= least)
        formed |= (reach & (row_scales(torch.where(reach, magnitude, torch.zeros_like(magnitude)))[0].view(torch.int32) == stored)).any(dim=1)
    return outside, formed, inv, least


def rows_off_the_row_reference(codes, scales, attn, gate):
    """Per row (a host bool tensor), without raising: True where the row's codes and scale are NOT held to the existence form
    -- what :func:`assert_row_reference` raises on.  For a cell that shows what the reference REFUSES."""
    rows = attn.shape[0]
    first, second, _, _ = row_members(attn, gate)
    got_codes = codes.detach()[:rows].view(torch.uint8).cpu()
    got_scales = scales.detach()[:rows].cpu()
    floor = torch.tensor(ROW_FLOOR_BITS, dtype=torch.int32).view(torch.float32)
    valid = (torch.isfinite(got_scales) & (got_scales >= floor)).reshape(-1)
    outside, formed, _, _ = _row_verdict(got_codes, torch.where(valid[:, None], got_scales, floor), first, second)
    return ~valid | outside.any(dim=1) | ~formed


def assert_row_reference(codes, scales, attn, gate, label=""):
    """The existence form of the section's comment on the live rows of one launch's outputs (``attn`` finite, ``gate`` without a
    NaN; any device and any strides -- the arithmetic runs on the host).  Returns the counts a cell reports: the rows, the rows
    that are bitwise the per-row rule of the true nearest values, the elements whose code is not that of the true nearest, and
    the undecided elements."""
    rows = attn.shape[0]
    first, second, nearest, decided = row_members(attn, gate)
    got_codes = codes.detach()[:rows].view(torch.uint8).cpu()
    got_scales = scales.detach()[:rows].cpu()
    assert got_codes.shape == first.shape, f"{label}: codes are {tuple(got_codes.shape)} for operands {tuple(first.shape)}"
    assert got_scales.shape == (rows, 1) and got_scales.dtype == torch.float32, f"{label}: scales are {tuple(got_scales.shape)} {got_scales.dtype}"
    floor = torch.tensor(ROW_FLOOR_BITS, dtype=torch.int32).view(torch.float32)
    bad = ~(torch.isfinite(got_scales) & (got_scales >= floor))
    assert not bool(bad.any()), f"{label}: {int(bad.sum())} of {rows} scales are below the floor or not finite (first at row {int(bad.nonzero()[0, 0])})"
    outside, formed, inv, least = _row_verdict(got_codes, got_scales, first, second)  # under the STORED scale's reciprocal, per row
    if bool(outside.any()):
        row, column = (int(i) for i in outside.nonzero()[0])
        raise AssertionError(
            f"{label}: {int(outside.sum())} of {outside.numel()} codes are not the code of a bf16 neighbour of the gated value under the row's stored "
            f"scale ({int((outside & decided).sum())} of them decided: not the code of the true nearest); first at ({row}, {column}): got "
            f"0x{int(got_codes[row, column]):02x} for attn = {float(attn[row, column])!r}, gate = {float(gate[row, column])!r}"
        )
    stored = got_scales.view(torch.int32)
    if not bool(formed.all()):
        row = int((~formed).nonzero()[0, 0])
        raise AssertionError(
            f"{label}: {int((~formed).sum())} of {rows} scales are not the rule's scale of a row maximum formed from the gated values that explain the "
            f"row's codes; first at row {row}: stored bits 0x{int(stored[row, 0]) & 0xFFFFFFFF:08x}, the row maximum is at least {float(least[row, 0])!r}"
        )
    want_codes, want_scales = row_quantize(nearest)
    of_nearest = e4m3_encode((nearest.to(torch.float64) * inv).to(torch.float32))
    bitwise = (got_codes == want_codes).all(dim=1) & (stored == want_scales.view(torch.int32)).reshape(-1)
    return dict(rows=rows, rows_bitwise=int(bitwise.sum()), off_nearest=int((got_codes != of_nearest).sum()), undecided=int((~decided).sum()))


def assert_row_bitwise(codes, scales, y, label=""):
    """Every code byte and every scale bit of the live rows equals the per-row FP8 rule of the bf16 rows ``y`` (rows whose gated
    value is stated exactly); a mismatch names its count and its first position."""
    rows = y.shape[0]
    want_codes, want_scales = row_quantize(y)
    got_codes = codes.detach()[:rows].view(torch.uint8).cpu()
    got_scales = scales.detach()[:rows].cpu()
    assert got_scales.shape == want_scales.shape and got_scales.dtype == torch.float32, f"{label}: scales are {tuple(got_scales.shape)} {got_scales.dtype}"
    differ = got_scales.view(torch.int32) != want_scales.view(torch.int32)
    if bool(differ.any()):
        row = int(differ.nonzero()[0, 0])
        got, want = (int(s.view(torch.int32)[row, 0]) & 0xFFFFFFFF for s in (got_scales, want_scales))
        raise AssertionError(f"{label}: {int(differ.sum())} of {rows} scales differ from the rule's; row {row}: got 0x{got:08x}, want 0x{want:08x}")
    differ = got_codes != want_codes
    if bool(differ.any()):
        row, column = (int(i) for i in differ.nonzero()[0])
        raise AssertionError(
            f"{label}: {int(differ.sum())} of {differ.numel()} codes differ from the rule's; first at ({row}, {column}): got "
            f"0x{int(got_codes[row, column]):02x}, want 0x{int(want_codes[row, column]):02x} for y = {float(y[row, column])!r}"
        )


def make_row_operands(rows, device="cpu", seed=0, kind="random", width=ROW_WIDTH):
    """``(attn, gate)`` bf16 ``[rows, width]`` built on the host and moved to ``device``.  ``random`` and ``adversarial`` are
    :func:`make_operands`.  ``structured`` is the random draw with, cycling over the rows: a zero row, a row of negative zeros,
    a row far below the floor's knee, a row whose ONE dominant element sits in the last column and one where it sits in the
    first (under a gate that passes it), a row gated off entirely (every gated value a signed zero), a row of two values of
    opposite sign under a passing gate, and a row under a gate of 0."""
    attn, gate = make_operands(rows, width, "cpu", seed=seed, kind="random" if kind == "structured" else kind)
    if kind == "structured":
        for row in range(rows):
            shape = row % 10
            if shape == 0:
                attn[row] = 0.0
            elif shape == 1:
                attn[row] = -0.0
            elif shape == 2:
                attn[row] = (attn[row].float() * 2.0**-30).bfloat16()
            elif shape in (3, 4):
                column = width - 1 if shape == 3 else 0
                attn[row] = (attn[row].float() * 2.0**-9).bfloat16()
                attn[row, column] = -700.0 if row % 2 else 300.0
                gate[row, column] = 40.0
            elif shape == 5:
                gate[row] = -104.0
            elif shape == 6:
                attn[row] = torch.tensor([1.5, -1.5]).bfloat16().repeat(width // 2)
                gate[row] = 40.0
            elif shape == 7:
                gate[row] = 0.0
    return attn.to(device), gate.to(device)


def _row_device_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if not row_entry.cc_supported(cc):
        pytest.skip(f"the attention gate + row quantize decode step serves cc 10.x; this device is {cc[0]}.{cc[1]}")
    msg = row_entry._dsl_error(cc)
    if msg is not None:
        pytest.skip(msg)
    return dev
