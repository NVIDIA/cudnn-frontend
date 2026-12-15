# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the gated RMSNorm + quantize prefill step's test modules: the operand builders (built on the HOST), the
references and the device gate.  Not a test module (no ``test_`` prefix); imported by name from the sibling modules (pytest puts
their directory on ``sys.path``).

THE REFERENCES are statements about BYTES.  Nothing is compared under a tolerance.

1. *The decode twin* (:func:`decode_twin`): the step's contract is that its bytes are those of the fused decode step
   (``cudnn.GdnDecodeFused``) on the same ``o``, ``z``, ``weight``, ``scale`` and ``eps``.  That step holds the same chain behind
   its state update -- the attention output rounded to bf16, the balanced 128-leaf sum of squares of a head, the approximate
   reciprocal root, the gate, ONE rounding to bf16, the static FP8 rule -- and in its debug form it also writes the attention
   output it normalized (``raw``).  A device cell runs that step on seeded operands, takes ``raw`` as ``o``, and compares every byte
   of ``out`` and of the codes.  The chain holds an approximate reciprocal root and an approximate exponential, so its values for
   arbitrary operands are not a host statement; the twin is what pins the rounding chain.  It is a comparison over DRAWN
   operands: a change of one last bit shows in a few elements per million, so the twin holds the chain over its sample, not by
   construction (the association of the sum is held exactly by part 4).

2. *The static FP8 rule* (:func:`static_codes`), on the host in fp64 with every fp32 rounding point spelled, applied to the bf16
   ``out`` a launch wrote::

       inv     = fp32( 1 / scale )
       p_j     = fp32( out_j * inv )
       code_j  = e4m3( p_j )                                nearest E4M3 value, ties to the even code, saturating at +-448, sign kept

   A quotient or a product of two fp32 values formed in fp64 and rounded once to fp32 is the correctly rounded fp32 result, so no
   fp32 kernel of the host is trusted.  The E4M3 encoder is the one of the sibling module (``norm_pair_quant_utils.e4m3_encode``).

3. *Rows decided by construction* (:func:`exact_operands`, :func:`decided_out`).  Heads of ``o = +-1`` have a sum of squares of
   exactly 128 and a mean of exactly 1; ``z = 32`` everywhere makes the gate exactly 32 (``exp(-32)`` is far below half an fp32
   unit of 1, so ``1 + exp(-z)`` is 1 and the division returns ``z``); so with ``y* = +-(32 w_j) / sqrt(1 + eps)`` in fp64 the
   kernel's fp32 value before its ONE rounding to bf16 is within ``2**-21`` relative of ``y*`` (one fused rounding of the mean plus
   ``eps``, the approximate root -- specified to ``2**-22.9`` relative -- and three multiplications).  Wherever ``y* (1 - m)`` and
   ``y* (1 + m)`` round to ONE bf16 value for ``m = DECIDED_MARGIN = 2**-16`` (thirty times that distance) the kernel's ``out`` is
   that value, and the builder refuses every operand set where an element is not decided.  The WEIGHT places ``out`` on chosen
   values (``w_j = t_j / 32``), a zero in ``z`` on a signed zero.  Heads of ``o = +-a`` for a power of two ``a`` (or zero) are
   decided the same way with ``y* = +-(32 w_j) a / sqrt(m)``, ``m = fp32(a * a) + eps``: the square of a power of two is an
   fp32 value or underflows to zero, the 128 equal squares sum exactly, and a subnormal ``m`` is formed without a rounding.

4. *Heads decided by the association of the sum* (:func:`tree_heads`, :func:`head_sum`).  With ``u = 2**104`` the largest
   finite fp32 value is ``(2**24 - 1) u``.  ``B = (4080 x 2**52)**2 = 16646400 u`` has a last place of ``1 u``; four more
   squares (of 255, 253, 34 and 25 times ``2**52``) add ``130815 u``, so ``B`` and they sum to the largest finite value in ANY
   order.  A square of ``2**51`` is ``u / 4`` and one of ``2**50`` is ``u / 16``: added to a partial sum of at least ``2**23 u``
   one at a time (or two quarters at once, a tie to the even ``B``) they are absorbed; summed among themselves first they are
   ``1 u``, and the largest finite value plus ``1 u`` is ``+inf``, whose reciprocal root is zero: the head's ``out`` is signed
   zeros.  So whether such a head is zeros or values is decided by the order of the additions, and by nothing approximate.
"""

import math

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from norm_pair_quant_utils import bf16_from_patterns, e4m3_encode, e4m3_values, f32  # noqa: E402, F401  (re-exported to the test modules)

from cudnn.norm.frost import gated_norm_quant_prefill as entry  # noqa: E402
from cudnn.norm.frost.kernel import gated_norm_quant_prefill_config as kcfg  # noqa: E402

BF16, FP32, FP64, E4M3, U8, I16 = torch.bfloat16, torch.float32, torch.float64, torch.float8_e4m3fn, torch.uint8, torch.int16
HEADS = 48
HEAD_DIM = kcfg.HEAD_DIM
WIDTH = HEADS * HEAD_DIM
EPS = 1e-6
EPS_BITS = 0x358637BD  # fp32(1e-6): the constant the kernel adds
QUANT = "e4m3_static"
DECIDED_MARGIN = 2.0**-16
GATE = 32.0  # the z of a constructed row: the gate is exactly this value
CODES_FILL, OUT_FILL = 0xA5, 0x7FC0  # the sentinels of a fresh output: a code byte, a bf16 pattern


def make_entry(device, bf16=False, heads=HEADS, eps=EPS):
    return entry.GatedNormQuantPrefill(device, heads, eps, bf16=bf16, quant=QUANT)


def _device_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if not entry.cc_supported(cc):
        pytest.skip(f"the gated RMSNorm + quantize prefill step serves cc 10.x; this device is {cc[0]}.{cc[1]}")
    msg = entry._dsl_error(cc)
    if msg is not None:
        pytest.skip(msg)
    return dev


# ---------------------------------------------------------------------------------------------------------------------------
# operands
# ---------------------------------------------------------------------------------------------------------------------------
def make_operands(rows, device="cpu", seed=0, kind="random"):
    """``(o, z, weight, scale)`` on ``device``, drawn on the host from ``seed``: ``o`` and ``z`` bf16 ``[rows, 6144]``, ``weight``
    bf16 ``[128]`` near 1, ``scale`` fp32 ``[1]``.  ``kind="structured"`` overwrites, in row ``r``, heads chosen by ``r % 8`` with
    edge values that keep every output finite: a head of zeros, of negative zeros, of values whose squares underflow, of values
    whose sum of squares overflows (the root is zero: the head's output is signed zeros), ONE value in the first / the last
    column of a head, a gate of zeros / of the largest negative magnitude (signed zeros) / of 40 (the gate is ``z``), and a
    gate that sweeps -20 .. 20."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    o = (torch.randn(rows, WIDTH, generator=g) * 2).to(BF16)
    z = (torch.randn(rows, WIDTH, generator=g) * 2).to(BF16)
    weight = (1 + 0.2 * torch.randn(HEAD_DIM, generator=g)).to(BF16)
    scale = torch.tensor([0.02], dtype=FP32)
    if kind == "structured":
        oh, zh = o.view(rows, HEADS, HEAD_DIM), z.view(rows, HEADS, HEAD_DIM)
        for r in range(rows):
            case = r % 8
            if case == 0:
                oh[r, 0] = 0.0
            elif case == 1:
                oh[r, 1] = -0.0
            elif case == 2:
                oh[r, 2] = 1.0e-30
            elif case == 3:
                oh[r, 3] = 3.0e38
            elif case == 4:
                oh[r, 4] = 0.0
                oh[r, 4, 0] = 5.0
            elif case == 5:
                oh[r, HEADS - 1] = 0.0
                oh[r, HEADS - 1, HEAD_DIM - 1] = -5.0
            elif case == 6:
                zh[r, 5] = 0.0
                zh[r, 6] = -3.0e38
                zh[r, 7] = 40.0
            else:
                zh[r, 8] = torch.linspace(-20.0, 20.0, HEAD_DIM).to(BF16)
    else:
        assert kind == "random", kind
    return o.to(device), z.to(device), weight.to(device), scale.to(device)


def fresh_outputs(rows, device, bf16, extra=0):
    """FRESH caller-owned outputs of ``rows + extra`` rows, sentinel-filled: ``{"codes"}`` and, with ``bf16``, ``{"out"}``."""
    outs = dict(codes=torch.full((rows + extra, WIDTH), CODES_FILL, dtype=U8, device=device).view(E4M3))
    if bf16:
        outs["out"] = torch.full((rows + extra, WIDTH), OUT_FILL, dtype=I16, device=device).view(BF16)
    return outs


def run(k, operands, extra=0):
    """One launch on ``operands`` (``o, z, weight, scale``) into FRESH caller-owned, sentinel-filled buffers.  Returns the
    buffers by name (``codes``, and ``out`` on the form that writes it)."""
    outs = fresh_outputs(operands[0].shape[0], operands[0].device, k.cfg.BF16_OUT, extra)
    got_out, got_codes = k(*operands, **outs)
    assert got_codes is outs["codes"] and got_out is outs.get("out"), "the call returns the caller's tensors as given"
    return outs


def as_bytes(results):
    """A launch's results as integers: the codes as uint8, ``out`` as its int16 patterns (what the cells index and compare)."""
    return {name: t.view(U8) if t.dtype == E4M3 else t.view(I16) for name, t in results.items()}


# ---------------------------------------------------------------------------------------------------------------------------
# reference 2: the static FP8 rule on the bf16 output
# ---------------------------------------------------------------------------------------------------------------------------
def static_codes(out, scale):
    """The code bytes (host uint8, the shape of ``out``) of finite bf16 values ``out`` under ``scale`` (one fp32 element): the
    three lines of the module docstring's part 2."""
    values = out.detach().cpu().to(FP32)
    assert bool(torch.isfinite(values).all()), "the rule is stated for finite values"
    inv = (1.0 / scale.detach().cpu().reshape(()).to(FP64)).to(FP32)
    return e4m3_encode((values.to(FP64) * inv.to(FP64)).to(FP32))


def assert_static_codes(results, scale, label=""):
    """Every code byte of a launch of the form that writes ``out`` equals the static rule on that ``out``."""
    want = static_codes(results["out"], scale)
    got = results["codes"].detach().cpu().view(U8)
    bad = int((got != want).sum())
    assert bad == 0, f"{label}: {bad} of {got.numel()} code bytes differ from the static rule on the bf16 output"


# ---------------------------------------------------------------------------------------------------------------------------
# reference 3: rows decided by construction
# ---------------------------------------------------------------------------------------------------------------------------
def exact_operands(targets, signs, device="cpu", scale=0.25, zero_columns=(), amplitude=None):
    """``(o, z, weight, scale)`` whose ``out`` is decided on the host: ``o = signs`` (+-1, ``[rows, 48, 128]``), ``z = 32`` except
    the columns ``zero_columns`` (``z = +0``: the gate is +0), ``weight = targets / 32`` for the 128 bf16 ``targets`` (so
    ``out[r, h, j]`` is ``signs[r, h, j] * targets[j]``, a signed zero in a zero column).  ``amplitude`` (one value per row: a
    power of two, or zero) makes row ``r`` hold ``o = signs * amplitude[r]``."""
    targets = torch.as_tensor(targets, dtype=FP64)
    assert targets.shape == (HEAD_DIM,) and bool((targets.to(BF16).to(FP64) == targets).all()), "the targets are bf16 values"
    weight = (targets / GATE).to(BF16)
    assert bool((weight.to(FP64) * GATE == targets).all()), "a target over the gate is a bf16 value"
    signs = torch.as_tensor(signs, dtype=FP32)
    assert signs.shape[1:] == (HEADS, HEAD_DIM) and bool((signs.abs() == 1).all())
    z = torch.full(tuple(signs.shape), GATE, dtype=FP32)
    z[..., list(zero_columns)] = 0.0
    rows = signs.shape[0]
    if amplitude is not None:
        signs = signs.to(FP64) * torch.as_tensor(amplitude, dtype=FP64).view(rows, 1, 1)
        assert bool((signs.to(BF16).to(FP64) == signs).all()), "an amplitude is not a bf16 value"
    return (
        signs.to(BF16).reshape(rows, WIDTH).to(device),
        z.to(BF16).reshape(rows, WIDTH).to(device),
        weight.to(device),
        torch.tensor([scale], dtype=FP32).to(device),
    )


def decided_out(operands, eps=EPS):
    """The bf16 ``out`` (host, ``[rows, 6144]``) of operands built by :func:`exact_operands`, or an ``AssertionError`` naming how
    many elements are not decided (the module docstring's part 3)."""
    o, z, weight, _ = (t.detach().cpu() for t in operands)
    rows = o.shape[0]
    of, zf = o.to(FP64).view(rows, HEADS, HEAD_DIM), z.to(FP64).view(rows, HEADS, HEAD_DIM)
    size = of.abs().amax(dim=-1, keepdim=True)  # the one magnitude of a head: a power of two, or zero
    assert bool((of.abs() == size).all()) and bool(((zf == GATE) | (zf == 0)).all()) and not bool(torch.signbit(zf).any())
    assert bool(((size == 0) | (torch.frexp(size)[0] == 0.5)).all()) and bool((size <= 2.0**60).all()), "128 equal squares that sum exactly"
    mean = (size * size).to(FP32).to(FP64) + float(torch.tensor(eps, dtype=FP32))  # the fp32 square (zero where it underflows) + eps
    y = of * weight.to(FP64) * zf / mean.sqrt()
    assert not bool(((y != 0) & (y.abs() < 2.0**-90)).any()), "a product of the chain would be subnormal"
    low, high = (y * (1 - DECIDED_MARGIN)).to(BF16), (y * (1 + DECIDED_MARGIN)).to(BF16)
    undecided = int((low.view(I16) != high.view(I16)).sum())
    assert undecided == 0, f"{undecided} elements are not decided on the host"
    return low.reshape(rows, WIDTH)


def signs_of(rows, seed=0):
    """``[rows, 48, 128]`` of +-1: row 0 all +1, row 1 all -1, the others seeded."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.where(torch.rand(rows, HEADS, HEAD_DIM, generator=g) < 0.5, -1.0, 1.0)
    signs[0] = 1.0
    if rows > 1:
        signs[1] = -1.0
    return signs


# ---------------------------------------------------------------------------------------------------------------------------
# reference 1: the decode twin
# ---------------------------------------------------------------------------------------------------------------------------
def decode_operands(rows, device, seed=0):
    """The fused decode step's operand set at its default geometry, in its serving layout (the layout of that step's own suite:
    ``x`` the leading part of a ``[rows, 16384]`` slab and ``z`` its trailing 6144 columns viewed ``[rows, 48, 128]``, one state
    slot per row behind a null slot): made-up values drawn on the host from ``seed``."""
    from cudnn.linear_attention.frost.kernel import gdn_decode_fused_config as dcfg

    geo = dcfg.DEFAULT_GEOMETRY
    qkv, heads, hidden, slots = geo.QKV_CHANNELS, geo.V_HEADS, geo.HIDDEN, rows + 1
    assert (heads, geo.OUT_ROW) == (HEADS, WIDTH)
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rn(*shape):
        return torch.randn(*shape, generator=g).to(device)

    slab = (rn(rows, qkv + geo.OUT_ROW) * 2).to(BF16)
    return dict(
        rows=rows,
        x=slab[:, :qkv],
        cs=rn(slots, 3, qkv).to(BF16).transpose(-1, -2),
        cw=(0.3 * rn(qkv, 4)).to(BF16),
        al=rn(heads) * 0.5,
        dt=(rn(heads) * 0.5).to(BF16),
        state=rn(slots, heads, HEAD_DIM, HEAD_DIM) * 0.1,
        idx=torch.arange(1, rows + 1, dtype=torch.int32).to(device),
        z=slab[:, qkv:].view(rows, heads, HEAD_DIM),
        w=(1 + 0.2 * rn(HEAD_DIM)).to(BF16),
        scale=torch.tensor([0.02]).to(device),
        hidden=rn(rows, hidden).to(BF16),
        baw=(rn(2 * heads, hidden) / math.sqrt(hidden)).to(BF16),
    )


def decode_step(device, eps=EPS):
    """The fused decode step in its debug form with its own pick of the thread-block policy: ONE entry that a cell passes to
    :func:`decode_twin` for several operand sets of one row count."""
    from cudnn.linear_attention.frost import gdn_decode_fused as decode

    return decode.GdnDecodeFused(device, eps, debug=True)


def decode_twin(device, rows, seed=0, eps=EPS, form=None, z=None, step=None):
    """One launch of the fused decode step in its debug form on :func:`decode_operands` (``z``, a host ``[rows, 48, 128]`` bf16
    tensor, replaces the drawn gate values in place when given).  ``form``: None = the step's own pick for the row count,
    ``"one-cta"`` / ``"pair"`` = that thread-block policy at every row count.  Returns ``(operands, want, policy)``:
    ``operands = (o, z, weight, scale)`` for the prefill step -- ``o`` is the attention output the decode step normalized, ``z``
    its gate operand as it is served (the rows of the wider slab) -- ``want = {"out", "codes"}`` the decode step's bytes, and
    ``policy`` whether the launch ran two thread blocks per head.  ``step`` (:func:`decode_step`) is launched instead of a new
    entry when given."""
    from cudnn.linear_attention.frost import gdn_decode_fused as decode
    from cudnn.linear_attention.frost.kernel import gdn_decode_fused_config as dcfg

    ops = decode_operands(rows, device, seed)
    if z is not None:
        ops["z"].copy_(z.to(device))
    cfg = None
    if form == "pair":
        cfg = dcfg.make_cfg(TWO_CTAS_PER_HEAD=True, CTAS_PER_SM=0)
    elif form == "one-cta":
        cfg = decode.GdnDecodeFused(device, eps).cfg  # the one-CTA form this part holds: the form the entry starts from
    k = step if step is not None else decode.GdnDecodeFused(device, eps, cfg=cfg, debug=True)
    q = k(*(ops[name] for name in ("rows", "x", "cs", "cw", "al", "dt", "state", "idx", "z", "w", "scale", "hidden", "baw")))
    torch.cuda.synchronize(device)
    bufs = k.outputs(rows)
    want = dict(out=bufs["out"].reshape(rows, WIDTH).view(I16).clone(), codes=q.reshape(rows, WIDTH).view(U8).clone())
    operands = (bufs["raw"].reshape(rows, WIDTH).clone(), ops["z"], ops["w"], ops["scale"])
    return operands, want, bool(k.cfg_for(rows).TWO_CTAS_PER_HEAD)


def every_finite_bf16(rows=11):
    """Host ``[rows, 48, 128]`` bf16 holding EVERY finite bf16 pattern at least once (the 65536 patterns in order, the non-finite
    ones replaced by zero, the tail repeating from pattern 0); ``rows x 6144`` must hold them all."""
    count = rows * WIDTH
    assert count >= 1 << 16
    patterns = torch.arange(count, dtype=torch.int32) & 0xFFFF
    patterns = torch.where((patterns & 0x7F80) == 0x7F80, torch.zeros_like(patterns), patterns)
    return bf16_from_patterns(patterns).view(rows, HEADS, HEAD_DIM)


# ---------------------------------------------------------------------------------------------------------------------------
# reference 4: heads decided by the association of the sum of squares
# ---------------------------------------------------------------------------------------------------------------------------
_UNIT_ROOT = 2.0**52  # the square of this is u = 2**104 (the module docstring's part 4)
_BIG, _REST, _QUARTER, _SIXTEENTH = 4080 * _UNIT_ROOT, tuple(v * _UNIT_ROOT for v in (255, 253, 34, 25)), 2.0**51, 2.0**50


def tree_heads():
    """Three heads of ``o`` (host fp64 ``[128]``, every element a bf16 value) by name (the module docstring's part 4):

    * ``"x"``: thread 0 holds ``B, 0, 0, 0`` and four quarters, thread 8 the four rest squares.  The balanced tree of a thread adds
      the quarters among themselves: the head sums to ``+inf`` and its ``out`` is ZEROS.  A thread that adds its eight squares one
      after another absorbs each quarter: the largest finite value, and the nine elements keep VALUES.
    * ``"y"``: the values of ``"x"`` with the quarters one leaf earlier (``B``, four quarters, ``0, 0, 0``).  Finite in every
      association: the control that the zeros of ``"x"`` are not an overflow of the head's values.
    * ``"z"``: thread 0 holds ``B`` and the rest squares (the largest finite value), lanes 4 and 6 six sixteenths each, lanes 5
      and 7 two each.  The offsets 1, 2, 4, 8 pair those lanes to ``1 u`` before they meet lane 0: ``+inf``, ZEROS.  The offsets
      8, 4, 2, 1 let lane 0 absorb them piece by piece: VALUES."""
    heads = {name: torch.zeros(HEAD_DIM, dtype=FP64) for name in ("x", "y", "z")}
    rest = torch.tensor(_REST, dtype=FP64)
    for name, quarters in (("x", slice(4, 8)), ("y", slice(1, 5))):
        heads[name][0], heads[name][quarters], heads[name][64:68] = _BIG, _QUARTER, rest
    heads["z"][0], heads["z"][1:5] = _BIG, rest
    for lane, count in ((4, 6), (6, 6), (5, 2), (7, 2)):
        heads["z"][kcfg.VEC * lane : kcfg.VEC * lane + count] = _SIXTEENTH
    return heads


def head_sum(head, sequential=False, offsets=(1, 2, 4, 8)):
    """The fp32 sum of squares of one head on the host, in IEEE fp32 products and additions: each thread's eight squares as the
    balanced tree (``sequential``: one after another), then the sixteen lanes paired at ``offsets``, in that order."""
    parts = (head.to(FP32) * head.to(FP32)).view(kcfg.HEAD_LANES, kcfg.VEC)
    if sequential:
        total = parts[:, 0]
        for j in range(1, kcfg.VEC):
            total = total + parts[:, j]
    else:
        while parts.shape[1] > 1:
            parts = parts[:, 0::2] + parts[:, 1::2]
        total = parts[:, 0]
    lanes = torch.arange(kcfg.HEAD_LANES)
    for offset in offsets:
        total = total + total[lanes ^ offset]
    return float(total[0])
