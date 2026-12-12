# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the FP8 projection decode entry's test modules: the operand builders (E4M3 codes, structured cases, exact-integer
cases) for both scale forms and the edge-scale set of the per-channel-row form with its set-up checks, the fp64 reference with its
per-element bound (one bound per scale form), the host's bytes for exact operands, the raw-byte view and the device gate.  Not a
test module (no ``test_`` prefix); imported by name from the sibling modules (pytest puts their directory on ``sys.path``).

AN OPERAND SET is a ``dict`` of tensors: ``weight``, ``activation`` and the scale operands of its class -- ``scale`` (one fp32 element)
in the per-tensor form, ``weight_scale`` [N] and ``activation_scale`` [rows] in the per-channel-row form.  :func:`scale_of` is what the
entry takes as ``scale`` for a set and :func:`launch` the call.  In the per-channel-row form the builders give every activation row a
scale that is a function of the row's own bytes (:func:`row_scales`), so a row keeps its scale wherever a cell places it: alone, in a
batch, permuted, or inserted into another set's rows (:func:`with_activation`)."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from cudnn.gemm.frost.projection_decode import fp8_projection_decode as entry  # noqa: E402
from cudnn.gemm.frost.projection_decode.kernel import fp8_projection_decode_config as kcfg  # noqa: E402

G_IN = kcfg.Geometry(4608, 8192)
G_OUT = kcfg.Geometry(8192, 2048)
G_5K = kcfg.Geometry(5120, 6144)
G_16K = kcfg.Geometry(16384, 5120)
G_14K = kcfg.Geometry(14336, 5120)
G_10K = kcfg.Geometry(5120, 10240)
G_34K = kcfg.Geometry(34816, 5120)
G_17K = kcfg.Geometry(5120, 17408)
PER_CHANNEL_ROW = kcfg.SCALE_PER_CHANNEL_ROW
# in served order: (G_IN, 4), (G_IN, 2), (G_OUT, 2) -- the one-wave classes -- then (G_5K, 4), (G_5K, 2), (G_16K, 1), (G_14K, 1), run as
# written; then the per-channel-row scale form, run as written too: (G_10K, 2), (G_14K, 1), (G_5K, 2), (G_34K, 4), (G_17K, 2)
CLASSES = list(kcfg.SERVED_CLASSES)
PER_TENSOR_CLASSES = [c for c in CLASSES if c.SCALE_FORM == kcfg.SCALE_PER_TENSOR]
CHANNEL_ROW_CLASSES = [c for c in CLASSES if c.SCALE_FORM == PER_CHANNEL_ROW]
SM100_READING = dict(sm_count=kcfg.SM100_SM_COUNT, smem_per_sm=kcfg.SM100_SMEM_PER_SM_BYTES, smem_optin=kcfg.SM100_SMEM_OPTIN_BYTES)  # 152 / 233,472 / 232,448
E4M3 = torch.float8_e4m3fn
NAN_CODE = 0x7F  # the positive E4M3 NaN; 0xFF is the negative one
MAX_CODE = 0x7E  # +448, the largest finite E4M3 value


def per_channel_row(numerics):
    return numerics.SCALE_FORM == PER_CHANNEL_ROW


def cid(numerics):
    return f"n{numerics.GEOM.OUT_FEATURES}k{numerics.GEOM.IN_FEATURES}s{numerics.SPLIT_K}{'-chanrow' if per_channel_row(numerics) else ''}"


def build(device, numerics, **kw):
    """The entry of a served class: its geometry, its split and its scale form, each given explicitly."""
    return entry.Fp8ProjectionDecode(device, numerics.GEOM, split_k=numerics.SPLIT_K, scale_form=numerics.SCALE_FORM, **kw)


def class_arm(numerics, arm):
    """A constructor arm as a class takes it.  The per-channel-row form ships the late tensor-memory release only, so a given ``form``
    says ``HOLD_TMEM`` there; every other arm, and every arm of a per-tensor class, is taken as written."""
    form = arm.get("form")
    if form is None or not per_channel_row(numerics):
        return arm
    return dict(arm, form=replace(form, HOLD_TMEM=True))


def weight_tiles(numerics):
    """The weight tiles a class takes, the narrower first: both, except in the per-channel-row form at a split above one, which takes
    the 64-row tile only (a given ``form`` of the 128-row tile is declined there by name).  Stated here, not read off the config."""
    return (64,) if per_channel_row(numerics) and numerics.SPLIT_K > 1 else (64, 128)


def takes(numerics, arm):
    """Whether a class takes a constructor arm (as :func:`class_arm` hands it over): every arm but a given ``form`` of a weight tile
    the class declines."""
    form = arm.get("form")
    return form is None or form.MMA_M in weight_tiles(numerics)


def arm_cells(arms, ids):
    """One ``(class, arm)`` parameter per served class and arm the class takes, class by class; the id is the class's, then the arm's.
    An arm a class declines has no cell (its decline is a cell of its own in the functional module)."""
    return [pytest.param(numerics, arm, id=f"{cid(numerics)}-{name}") for numerics in CLASSES for arm, name in zip(arms, ids) if takes(numerics, arm)]


def from_codes(codes):
    """uint8 E4M3 codes as an E4M3 tensor (a view: the bytes are the operand)."""
    return codes.contiguous().view(E4M3)


def finite_codes(codes):
    """Random bytes with the two NaN codes folded onto the largest finite magnitude."""
    return torch.where((codes & 0x7F) == NAN_CODE, codes - 1, codes)


def row_scales(activation):
    """One fp32 scale per activation row, in [2^-9, 2^-8): a function of the row's own first bytes, so the same row has the same scale
    in every operand set and at every position (251 distinct values; integer arithmetic, then one exact conversion)."""
    codes = activation.view(torch.uint8)[:, :16].to(torch.int64)
    mix = (codes * torch.arange(1, 17, device=codes.device)).sum(dim=1) % 251
    return ((1.0 + mix.double() / 251.0) * 2.0**-9).float()


def _what(what):
    """``(geometry, per-channel-row?)`` of a builder's first argument: a served class, or a geometry (the per-tensor form)."""
    return (what.GEOM, per_channel_row(what)) if isinstance(what, kcfg.Numerics) else (what, False)


def _scales(chanrow, scale, n, activation, gen):
    """The scale operands of a built set: ``scale`` as one fp32 element, or -- per-channel-row -- ``weight_scale`` [N] with random
    mantissas and ``activation_scale`` = :func:`row_scales`, whose products lie in ``scale x [1, 4)``."""
    device = activation.device
    if not chanrow:
        return dict(scale=torch.tensor([scale], dtype=torch.float32, device=device))
    weight_scale = (scale * 2.0**9 * (1.0 + torch.rand(n, generator=gen, dtype=torch.float64))).float()
    return dict(weight_scale=weight_scale.to(device), activation_scale=row_scales(activation))


def make_operands(what, rows, device="cpu", seed=0, kind="random"):
    """``weight`` [N, K] and ``activation`` [rows, K] in E4M3 and the scale operands of ``what`` -- a geometry (the per-tensor form:
    ``scale`` fp32 [1]) or a served class (per-channel-row: ``weight_scale`` fp32 [N], ``activation_scale`` fp32 [rows]).  ``random``:
    codes below one in magnitude with random signs (sums of a few units); ``wide``: every finite code (magnitudes up to 448: large
    partial sums and cancellation); ``structured``: index patterns (every column and row distinct, long runs of equal signs)."""
    geometry, chanrow = _what(what)
    n, k = geometry.OUT_FEATURES, geometry.IN_FEATURES
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rnd(lo, hi, *shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, generator=gen)

    if kind == "random":
        w = rnd(0, 64, n, k) | (rnd(0, 2, n, k) << 7)
        x = rnd(8, 72, rows, k) | (rnd(0, 2, rows, k) << 7)
        scale = 0.02 * 0.03
    elif kind == "wide":
        w, x = finite_codes(rnd(0, 256, n, k)), finite_codes(rnd(0, 256, rows, k))
        scale = 2.0**-14 * 1.37
    elif kind == "structured":
        ni, ki, ti = torch.arange(n)[:, None], torch.arange(k)[None, :], torch.arange(rows)[:, None]
        w = finite_codes(((ni * 7 + ki * 13) % 251).to(torch.uint8))
        x = finite_codes((((ti + 1) * 31 + ki * 5) % 251).to(torch.uint8))
        scale = 2.0**-12
    else:
        raise ValueError(kind)
    activation = from_codes(x).to(device)
    return dict(weight=from_codes(w).to(device), activation=activation, **_scales(chanrow, scale, n, activation, gen))


def integer_operands(what, rows, device="cpu", seed=0):
    """Operands whose every partial sum is exact in fp32 under ANY summation order: integer values in -8 .. 8 (products up to 64 in
    magnitude, sums below 2^24 for every served K: 17408 x 64 = 1,114,112).  Per-tensor: a power-of-two scale.  Per-channel-row (``what``
    a class of that form): ARBITRARY scales -- the host forms the scale product and the scaled sum in fp32, in the kernel's order
    (:func:`host_bytes`).  The kernel's bytes must then equal the host's."""
    geometry, chanrow = _what(what)
    n, k = geometry.OUT_FEATURES, geometry.IN_FEATURES
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randint(-8, 9, (n, k), generator=gen).float().to(device).to(E4M3)
    x = torch.randint(-8, 9, (rows, k), generator=gen).float().to(device).to(E4M3)
    return dict(weight=w, activation=x, **_scales(chanrow, 2.0**-6, n, x, gen))


def constant_scale(numerics, rows, device, value, weight_part=1.0):
    """The scale operands of a class that scale every sum alike: the fp32 element ``value``, or -- per-channel-row -- the constant
    vectors ``weight_scale == weight_part`` and ``activation_scale == value / weight_part`` (the caller picks a part whose fp32
    product with the other is the value it means)."""
    if not per_channel_row(numerics):
        return dict(scale=torch.tensor([value], dtype=torch.float32, device=device))
    return dict(
        weight_scale=torch.full((numerics.GEOM.OUT_FEATURES,), weight_part, dtype=torch.float32, device=device),
        activation_scale=torch.full((rows,), value / weight_part, dtype=torch.float32, device=device),
    )


def take_rows(ops, index):
    """``ops`` at the activation rows ``index`` (a slice or an index tensor): in the per-channel-row form each row with its own scale
    (a slice is a view of the set's buffers)."""
    sub = dict(ops, activation=ops["activation"][index].contiguous())
    if "activation_scale" in ops:
        sub["activation_scale"] = ops["activation_scale"][index].contiguous()
    return sub


def with_activation(ops, activation):
    """``ops`` with ANOTHER activation tensor (rows of this set or of another one, in any order): in the per-channel-row form the rows
    bring their scales (:func:`row_scales`, which is also what the builders stored)."""
    sub = dict(ops, activation=activation)
    if "activation_scale" in ops:
        sub["activation_scale"] = row_scales(activation)
    return sub


def scale_of(ops):
    """What the entry takes as ``scale`` for an operand set: the one fp32 element, or the pair ``(weight_scale, activation_scale)``."""
    return ops["scale"] if "scale" in ops else (ops["weight_scale"], ops["activation_scale"])


def launch(k, ops, out):
    """One launch of an entry on an operand set into ``out``; returns what the entry returns."""
    return k(ops["weight"], ops["activation"], scale_of(ops), out)


def new_out(geometry, rows, device, fill=float("nan")):
    return torch.full((rows, geometry.OUT_FEATURES), fill, dtype=torch.bfloat16, device=device)


def reference(ops):
    """(ref, s_abs) in fp64 from the E4M3 operands: ``ref = scale * sum_k activation * weight`` (every product of two E4M3 values is
    exact in fp64) and ``s_abs = sum_k |activation| |weight|``.  Per-channel-row: ``scale[t, n] = activation_scale[t] * weight_scale[n]``
    formed in fp64 (the product of two fp32 values is exact there)."""
    x, w = ops["activation"].float().double(), ops["weight"].float().double()
    if "scale" in ops:
        scale = ops["scale"].double().reshape(())
    else:
        scale = ops["activation_scale"].double().reshape(-1, 1) * ops["weight_scale"].double().reshape(1, -1)
    return scale * (x @ w.t()), x.abs() @ w.abs().t()


def host_bytes(ops):
    """The bytes of an operand set whose every partial sum is exact in fp32 in any order (the exact-integer and the exact-code cells;
    the cell states why its sums are exact): the sum formed in fp64 (exact), then the kernel's own steps.  Per-tensor: the scaled sum
    and ONE cast (the cells use a power-of-two scale, so the product is exact).  Per-channel-row: fp32 throughout, in the kernel's
    order -- ``m = fp32(weight_scale[n] * activation_scale[t])`` first, ``p = fp32(sum * m)``, then the cast -- for ARBITRARY scales,
    zeros, subnormal products, infinities and NaN included.  Returns ``(bf16 bytes, the exact sums)``, both on the CPU (subnormal
    products are kept there)."""
    exact = (ops["activation"].float().double() @ ops["weight"].float().double().t()).cpu()
    if "scale" in ops:
        return (exact * ops["scale"].double().reshape(()).cpu()).float().to(torch.bfloat16), exact
    m = ops["activation_scale"].float().reshape(-1, 1).cpu() * ops["weight_scale"].float().reshape(1, -1).cpu()
    return (exact.float() * m).to(torch.bfloat16), exact


def bf16_half_ulp(v):
    """Half a bf16 unit in the last place at ``v`` (8 significant bits; the subnormal spacing below 2^-126)."""
    _, e = torch.frexp(v.double().abs().clamp(min=2.0**-126))  # |v| = m * 2^e, m in [0.5, 1)
    return torch.ldexp(torch.ones_like(v, dtype=torch.float64), e - 1 - 7) * 0.5


def error_over_bound(out, ops, split_k):
    """max over the finite elements of ``|out - ref| / bound`` with ``bound = half a bf16 ulp at out + |scale| * s_abs * (K + split_k + 1) *
    2^-23``: the products are exact in fp32, an any-order fp32 sum of K exact terms errs by at most ``(K - 1) * 2^-24 * s_abs`` to first
    order (doubled here to cover an adder that truncates), the ``split_k - 1`` slice adds and the one scale multiply add one unit each,
    and the cast adds half a bf16 unit at the kernel's own value.  Never widened.  Returns (ratio, non-finite mismatches)."""
    ref, s_abs = reference(ops)
    o = out.double()
    k = ops["weight"].shape[1]
    bound = bf16_half_ulp(o) + ops["scale"].double().abs().reshape(()) * s_abs * (k + split_k + 1) * 2.0**-23
    finite = torch.isfinite(o) & torch.isfinite(ref) & (ref.abs() < 3.0e38)
    ratio = float(((o - ref).abs()[finite] / bound[finite]).max()) if bool(finite.any()) else 0.0
    # where the reference leaves the bf16 range the kernel must write an infinity of the reference's sign
    over = ref.abs() >= 3.4e38
    bad = int((over & ~(torch.isinf(o) & (torch.sign(o) == torch.sign(ref)))).sum()) + int((~over & ~torch.isfinite(o)).sum())
    return ratio, bad


#: the smallest magnitude of an fp32 scale product for which ``sum x product`` is a normal fp32 for EVERY nonzero sum the kernel can
#: form: the sums are fp32 values built from products of two E4M3 values, i.e. multiples of 2^-18
BAND_PRODUCT_FLOOR = 2.0**-126 * 2.0**18


def error_over_band(out, ops, split_k):
    """The per-channel-row form's band: max over the elements of ``|out - ref| / bound`` with ``bound = half a bf16 ulp at out +
    |weight_scale[n] activation_scale[t]| * s_abs * (K + split_k + 2) * 2^-23`` -- the sum's terms of :func:`error_over_bound`, the
    ``split_k - 1`` slice adds, and one unit for EACH of the form's two fp32 multiplies (the scale product, then the scaled sum), each
    a relative rounding.  Never widened.

    THE BAND HAS A DOMAIN, and this helper asserts it on its own operands before it compares anything -- outside it a multiply rounds
    absolutely (a subnormal result) or not at all (an infinity), the band says nothing, and those cases are asserted through the
    host's bytes on exact operands instead (:func:`host_bytes`): (1) both scale vectors finite; (2) the fp32 scale product is zero only
    where a scale is zero, and elsewhere at least ``BAND_PRODUCT_FLOOR`` in magnitude, so that neither it nor its product with a
    nonzero sum is subnormal; (3) ``s_abs x |product| < 1e38``, so the scaled sum is finite; (4) ``|ref| < 3e38``, the bf16 range.
    There is no overflow rule: an element of ``out`` that is not finite is counted.  Returns (ratio, non-finite elements of out)."""
    ref, s_abs = reference(ops)
    ws, xs = ops["weight_scale"].float().reshape(1, -1), ops["activation_scale"].float().reshape(-1, 1)
    assert bool(torch.isfinite(ws).all()) and bool(torch.isfinite(xs).all()), "the band is stated for finite scales"
    m = (xs * ws).double().abs()
    zero = (xs == 0) | (ws == 0)
    assert bool(((m == 0) == zero).all()) and bool((m[~zero] >= BAND_PRODUCT_FLOOR).all()), "a scale product of this cell is subnormal or underflows"
    assert bool((s_abs * m < 1.0e38).all()) and bool((ref.abs() < 3.0e38).all()), "a scaled sum of this cell leaves the fp32 or the bf16 range"
    o = out.double()
    k = ops["weight"].shape[1]
    exact_product = xs.double().abs() * ws.double().abs()
    bound = bf16_half_ulp(o) + exact_product * s_abs * (k + split_k + 2) * 2.0**-23
    finite = torch.isfinite(o)
    ratio = float(((o - ref).abs()[finite] / bound[finite]).max()) if bool(finite.any()) else 0.0
    return ratio, int((~finite).sum())


def error_over_reference(out, ops, split_k):
    """``(ratio, bad)`` of an operand set against its fp64 reference under the bound of ITS scale form: :func:`error_over_bound`
    (per-tensor) or :func:`error_over_band` (per-channel-row)."""
    return error_over_bound(out, ops, split_k) if "scale" in ops else error_over_band(out, ops, split_k)


def raw(t):
    """The raw bits of a bf16 tensor (NaN payloads and signed zeros included)."""
    return t.contiguous().view(torch.int16)


def assert_same_bytes(got, want, label=""):
    assert got.shape == want.shape and got.dtype == want.dtype, f"{label}: shape or dtype changed"
    diff = raw(got) != raw(want)
    count = int(diff.sum())
    if count:
        first = int(torch.nonzero(diff.reshape(-1))[0])
        raise AssertionError(f"{label}: {count} of {diff.numel()} bf16 elements differ in their raw bytes; first flat index {first}")


def assert_same_bytes_nan_by_position(got, want, label=""):
    """:func:`assert_same_bytes` for results that hold NaN: a NaN is compared by its POSITION (a NaN's payload is not part of the
    contract), every other element by its raw bytes."""
    nan = torch.isnan(want.float())
    count = int((torch.isnan(got.float()) != nan).sum())
    assert count == 0, f"{label}: {count} of {nan.numel()} elements are a NaN on one side only"
    zero = torch.zeros((), dtype=want.dtype, device=want.device)
    assert_same_bytes(torch.where(nan, zero, got), torch.where(nan, zero, want), label)


def association_scales(sums, row_scale, seed=0, tries=1 << 18):
    """Weight scales for which the association shows in the bf16 result.  ``sums`` [n]: one row's exact sums (integers below 2^24);
    ``row_scale``: that row's fp32 scale.  For each column a bounded seeded search over fp32 candidates ``c`` in [8, 16) for one whose
    two associations round to DIFFERENT bf16 values: ``bf16(fp32(s * fp32(c * row_scale)))`` -- the kernel's -- against
    ``bf16(fp32(fp32(s * c) * row_scale))``.  Returns ``(weight scales fp32 [n], found bool [n])``; a column without a hit keeps its
    first candidate.  Host arithmetic only (fp32 on the CPU, one multiply per rounding point)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s = sums.detach().cpu().float().reshape(-1, 1)
    x = torch.tensor(float(row_scale), dtype=torch.float32)
    candidates = 8.0 * (1.0 + torch.rand(s.shape[0], tries, generator=gen, dtype=torch.float32))
    kernel_order = (s * (candidates * x)).to(torch.bfloat16)
    other_order = ((s * candidates) * x).to(torch.bfloat16)
    differ = raw(kernel_order) != raw(other_order)
    found = differ.any(dim=1)
    first = torch.where(found, differ.to(torch.int8).argmax(dim=1), torch.zeros(s.shape[0], dtype=torch.int64))
    return candidates.gather(1, first.reshape(-1, 1)).reshape(-1), found


def edge_scale_operands(base):
    """``(ops, want)``: the operand set of the edge-scale cell and the host's bytes for it (:func:`host_bytes`), built from the first
    nine rows of ``base``, the exact-integer set of a per-channel-row class (:func:`integer_operands`) on any device.  One scale per
    row: +0, -0, the row quantiser's floor ``0x36924925``, ``1.5 x 2^-125`` (a subnormal product with every ordinary weight scale),
    ``1.5 x 2^127`` (scaled sums past the bf16 range), +inf, -inf, a NaN and 0.75.  The weight scales alternate in sign; those of the
    columns 100, 101 and 102 are +0, -0 and +inf -- so the two zero row scales meet an infinite weight scale in column 102, where the
    scale product ``0 x inf`` and with it the element is a NaN, whatever the sum.  Weight row 7 sums to an exact zero against the
    two rows scaled by an infinity.  Every case the cell names is asserted HERE, on the host's result and before anything is
    launched, so the set-up is checked wherever the function is called -- with or without a device the kernel serves."""
    n, device, rows = base["weight"].shape[0], base["weight"].device, 9
    weight = base["weight"].float().clone()
    activation = base["activation"][:rows].float().clone()
    weight[7, 0::2], weight[7, 1::2] = 1.0, -1.0  # against a row of ones this weight row sums to an exact zero (nonzero products that cancel)
    activation[5:7] = 1.0  # the two rows scaled by an infinity
    gen = torch.Generator(device="cpu").manual_seed(11)
    weight_scale = (1.0 + torch.rand(n, generator=gen, dtype=torch.float64)).float() * 2.0**-10
    weight_scale[1::2] *= -1.0
    weight_scale[100], weight_scale[101], weight_scale[102] = 0.0, -0.0, float("inf")
    floor = float(torch.tensor([0x36924925], dtype=torch.int32).view(torch.float32))
    row_scale = torch.tensor([0.0, -0.0, floor, 1.5 * 2.0**-125, 1.5 * 2.0**127, float("inf"), float("-inf"), float("nan"), 0.75], dtype=torch.float32)
    ops = dict(weight=weight.to(E4M3), activation=activation.to(E4M3), weight_scale=weight_scale.to(device), activation_scale=row_scale.to(device))
    want, exact = host_bytes(ops)
    assert float(exact.abs().max()) < 2**24 and float(exact[5, 7]) == 0.0 and float(exact[6, 7]) == 0.0
    w = want.float()
    product = row_scale.reshape(-1, 1) * weight_scale.reshape(1, -1)
    ordinary = torch.ones(n, dtype=torch.bool)
    ordinary[100:103] = False
    # rows 0 and 1: a zero wherever the weight scale is finite (its two zeros included); zero times the infinite one is a NaN, not a zero
    finite = torch.isfinite(weight_scale)
    negative_zeros = int((raw(want[:2][:, finite]) == raw(torch.tensor(-0.0, dtype=torch.bfloat16))).sum())
    assert bool((w[:2][:, finite] == 0).all()) and 0 < negative_zeros < 2 * int(finite.sum()), "zeros of both signs"
    assert int(finite.sum()) == n - 1 and bool(torch.isnan(w[:2, 102]).all()), "a zero scale times an infinite one is a NaN"
    assert bool(((product[3].abs() < 2.0**-126) & (product[3] != 0))[ordinary].all()), "the scale products of row 3 are subnormal"
    assert int((w[3] != 0).sum()) > n // 2, "the subnormal products of row 3 are not a zero test"
    assert bool(torch.isfinite(product[4][ordinary]).all()) and 0 < int(torch.isinf(w[4]).sum()) and int(torch.isfinite(w[4]).sum()) > 0
    assert bool(torch.isnan(w[5, 7])) and bool(torch.isnan(w[6, 7])) and int(torch.isinf(w[5]).sum()) > n // 2
    assert bool(torch.isnan(w[7]).all()) and bool(torch.isfinite(w[8][ordinary]).all()) and bool(torch.isnan(w[5, 100]))
    return ops, want


def device_or_skip():
    """A cc 10.x CUDA device with a CuTe DSL the kernel can be compiled on, or a skip that names what is missing."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if not entry.cc_supported(cc):
        pytest.skip(f"the FP8 projection decode kernel serves cc 10.x; this device is {cc[0]}.{cc[1]}")
    msg = entry.dsl_error(cc)
    if msg is not None:
        pytest.skip(msg)
    return dev
