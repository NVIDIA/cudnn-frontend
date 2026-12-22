# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every block of a model in plain PyTorch: the reference of the tie-out, and the provider of the blocks that have no kernel yet
-- among them every block of a drafter's pass that no kernel row serves.

The functions keep the quantisation rules and every intermediate cast of the kernels on the stored formats (a norm output,
a SiLU, a gate, the conv taps and the core output of the linear-attention step are each rounded to bf16 where those round them), and they
accumulate every multiply and every reduction in ``acc`` -- fp64 by default.  fp64 is deliberate: an fp32 reference changes with
the matmul precision mode of the environment, and a small accumulation error can cross a bf16 rounding midpoint.  The
linear-attention step rounds its gate logits, its rows in front of the gated norm and its gated norm to bf16 ONCE from
that precision (:func:`round_bf16`), and so does the twin of a prompt pass on its entries for its gated norm: a cast of
an fp64 tensor rounds twice, and takes the even bf16 neighbour of a value near a midpoint whichever side the value
stands on.  The SiLU behind the step's conv is the exception.  The reference chain rounds that value to fp32 and the
fp32 value to bf16 (:func:`silu_rounded_to_fp32`) -- two roundings, in the step and in the twin of a pass alike: a
rule of its own, which is what it computes wherever it serves a block.  No rounding rule is what the fused step
writes there: that kernel forms the SiLU in fp32 through two approximate instructions, a few fp32 units from the exact
value, so where the exact value stands that near the midpoint of two bf16 values it writes either of them.  The twin
of the fused step therefore holds the kernel's own values at that site to the site's bar and goes on with them
(:func:`silu_site_bracket`, :class:`SiluSite`, :class:`GdnStepAtSite`).

A block that runs here is not fast and is not meant to be: one launch per PyTorch operator, temporaries allocated per call.
"""

from __future__ import annotations

import struct
from typing import Optional

import torch
import torch.nn.functional as F

from ..census import Kernel
from ..sampling import greedy
from ..state import RecurrentSlots, TokenSlots
from ..weights import (
    BLOCK,
    E4M3_MAX,
    PER_ROW_FLOOR,
    BlockScaledTensor,
    Dequantized,
    ScaledTensor,
    _e2m1,
    _e4m3,
    _e4m3_values,
    dequantize,
    quantize_fp8,
    quantize_fp8_per_row,
    quantize_nvfp4,
)
from . import FP8_ROW, PYTORCH_CHAIN, PYTORCH_CHAIN_WITH_MULTIPLY, BlockBase, acc_dtype, attention_rows

BF16 = torch.bfloat16


def round_bf16(t: torch.Tensor) -> torch.Tensor:
    """A value held in the reference's accumulation precision, rounded to bf16 ONCE: to the nearest bf16 value, a tie to
    the even one.

    A cast of an fp64 tensor to bf16 rounds twice, to fp32 and then to bf16.  A value within half an fp32 unit of the
    midpoint of two bf16 values becomes that midpoint in fp32, and the second rounding then takes the even neighbour,
    whichever side of the midpoint the value stood on.  Here the fp32 value in between is formed by rounding to odd: where
    the value is not an fp32 value, the one of the two fp32 values around it whose last bit is odd.  That value is on the
    same side of every bf16 midpoint as the fp64 value, and it is a midpoint or a bf16 value only where the fp64 value is
    one, so the single rounding to nearest-even that follows decides as the fp64 value does -- for subnormal values and
    at the overflow threshold as well.  A NaN stays a NaN.  A tensor of any other dtype is cast as it is: an fp32 value
    takes one rounding to bf16 already."""
    if t.dtype != torch.float64:
        return t.to(BF16)
    nearest = t.float()
    bits = nearest.view(torch.int32)  # sign and magnitude: the pattern of an fp32 value grows by one from a value to the next larger magnitude
    back = nearest.double()
    between = (back != t) & ~torch.isnan(t)  # not an fp32 value: the cast took one of the two around it
    toward = torch.where(back.abs() < t.abs(), bits + 1, bits - 1)  # the other of the two
    odd = torch.where(between & ((bits & 1) == 0), toward, bits)
    return odd.view(torch.float32).to(BF16)


def quantize(y: torch.Tensor, quant):
    """The quantised operand of a consumer, from a bf16 activation: static 8-bit, 4-bit with a static global scale, or
    8-bit with one scale per row that is formed from the row (``weights.quantize_fp8_per_row``)."""
    if quant is None:
        return None
    if quant.fmt == "fp8":
        return quantize_fp8(y, quant.scale)
    if quant.fmt == "nvfp4":
        return quantize_nvfp4(y, quant.scale)
    if quant.fmt == FP8_ROW:
        return quantize_fp8_per_row(y)
    raise ValueError(f"unknown quantisation format {quant.fmt!r}")


def rms_norm(h: torch.Tensor, weight: torch.Tensor, eps: float, acc) -> torch.Tensor:
    """RMSNorm over the last dimension with the weight stored as an offset (the norm multiplies by ``1 + w``), rounded to bf16 once."""
    v = h.to(acc)
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * (1.0 + weight.to(acc))).to(BF16)


def add_norm_quantize(branch, residual, weight, quant, eps: float, acc):
    """Residual add, RMSNorm, quantise.  The norm reads the fp32 sum; the residual stream keeps its bf16 rounding.  Returns
    ``(quantised operand or None, normed bf16, new residual)``; the first layer of a model has no residual yet."""
    if residual is None:
        h, new_residual = branch.float(), branch
    else:
        h = residual.float() + branch.float()
        new_residual = h.to(BF16)
    y = rms_norm(h, weight, eps, acc)
    return quantize(y, quant), y, new_residual


def linear(qx, weight: Dequantized, acc, columns_per_chunk: int = 8192) -> torch.Tensor:
    """A multiply on quantised operands: the code values of both sides multiplied and accumulated in ``acc``, the scales applied
    to the result, one rounding to bf16.  Chunked over the weight's rows so the wide copy is never held twice in ``acc``.
    It reads the weight's bf16 copy: the one a load kept, or -- in the checks of a run that keeps the weight on its stored
    format alone -- the one the checks made for this call (``weights.OnDemand``).  An operand whose rows were each
    quantised at a scale of their own brings one scale per row: element ``[i, j]`` of the result then takes the scale of
    row ``i`` of the operand times the scale of row ``j`` of the weight (or the weight's one scale)."""
    x, copy = dequantize(qx), weight.bf16()
    xa = x.data.to(acc)
    out = torch.empty((xa.shape[0], copy.shape[0]), dtype=acc, device=xa.device)
    for a in range(0, copy.shape[0], columns_per_chunk):
        out[:, a : a + columns_per_chunk] = xa @ copy[a : a + columns_per_chunk].to(acc).T
    if isinstance(x.scale, torch.Tensor) and x.scale.dim() == 1 and x.scale.shape[0] == xa.shape[0]:
        # one scale per row of the operand, beside the weight's own: the two are multiplied in ``acc``, like the sums they scale
        per_weight = weight.scale.to(acc) if isinstance(weight.scale, torch.Tensor) else float(weight.scale)
        scale = x.scale.to(acc).unsqueeze(1) * per_weight
    else:  # one scale for every row of the operand: a float, or a tensor of one element
        scale = weight.scale.to(acc) * x.scale if isinstance(weight.scale, torch.Tensor) else float(weight.scale) * float(x.scale)
    return (out * scale).to(BF16)


def silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """``SiLU(gate) * up`` on the two halves of a merged gate/up output, with the chain's two bf16 roundings: the SiLU is
    formed in fp32 and rounded, and so is its product with ``up``."""
    half = gate_up.shape[-1] // 2
    return (F.silu(gate_up[:, :half].float()).to(BF16).float() * gate_up[:, half:].float()).to(BF16)


def silu_mul_quantize(gate_up: torch.Tensor, quant):
    """:func:`silu_mul`, then quantise."""
    return quantize(silu_mul(gate_up), quant)


def pre_fc_norm_quantize(embedding: torch.Tensor, hidden: torch.Tensor, weight_embedding, weight_hidden, quant, eps: float, acc):
    """The operand of a drafter's first multiply: the embedding rows and the hidden rows, each normed with its own weight and
    rounded to bf16 (:func:`rms_norm`), laid side by side -- the embedding half first -- and quantised as ONE row
    ``[rows, 2 * hidden]``: under a scale per row both halves of a row share it."""
    return quantize(torch.cat((rms_norm(embedding, weight_embedding, eps, acc), rms_norm(hidden, weight_hidden, eps, acc)), dim=-1), quant)


def rope_cos_sin(position: int, rotary_dim: int, theta: float, device):
    """cos and sin of the rotary angles of one position, rounded to bf16 as the table a kernel reads is."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    angle = position * inv_freq
    return angle.cos().to(BF16), angle.sin().to(BF16)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary embedding on the first ``2 * len(cos)`` dims of every head (the two halves pair up), in bf16 arithmetic."""
    half = cos.shape[0]
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest), dim=-1)


def attention_prepare(qkv: torch.Tensor, cache, position: int, p, eps: float, acc):
    """Split the in-projection's row into query, gate, key and value, norm query and key per head, rotate both, and insert key and
    value at ``position`` of the layer's cache (``cache.write``).  The row is ``[q | gate]`` per query head, then the keys, then
    the values -- or, written on codes a load kept in a provider's band order, in that order, which it carries
    (``attention_rows``).  Returns ``(q [rows, heads, D] bf16, gate [rows, heads * D] bf16)``."""
    rows, H, D = qkv.shape[0], p.heads, p.head_dim
    q, gate, k, v = attention_rows(qkv, H, p.kv_heads, D)
    cos, sin = rope_cos_sin(position, p.rotary_dim, p.rope_theta, qkv.device)
    q = rotate(rms_norm(q.float(), p.q_norm, eps, acc), cos, sin)
    k = rotate(rms_norm(k.float(), p.k_norm, eps, acc), cos, sin)
    cache.write(position, k, v)
    return q, gate.reshape(rows, H * D)


def bf16_unit(value: torch.Tensor) -> torch.Tensor:
    """One bf16 unit in the last place at the magnitude of ``value`` (fp64): ``2 ** (e - 7)`` for ``2 ** e <= |value| < 2 **
    (e + 1)``, and not below the unit of the smallest normal fp32 value.  Exact on every device: the power of two is built
    from its bits.  (A power function is not: on a CUDA device ``torch.pow(2.0, k)`` is one fp64 unit low for some whole
    ``k``, and a band with such a unit refuses an element that is exactly one unit away.)"""
    exponent = torch.frexp(value.abs().double()).exponent.clamp(min=-125)
    return ((exponent.to(torch.int64) + (1023 - 8)) << 52).view(torch.float64)  # 2 ** (exponent - 8): the fp64 with that exponent field


def prepare_rows(x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float, order: str = "3d"):
    """The norm and the rotation of head rows at the rounding points of a kernel that normalises in fp32, rounds the normalised
    value ONCE to bf16 and each rotated value once more (``cudnn.AttentionPrepareDecode``): ``(out, band)`` for rows ``x``
    ``[rows, heads, D]`` bf16 with one ``weight`` ``[D]`` and per row the cosines and sines of its position ``[rows, 1,
    half]`` bf16.  The twin of that entry's own suite, statement by statement
    (``test/python/attention_prepare/frost/attention_prepare_utils.py``): the mean of squares and its reciprocal root
    are evaluated in fp64 and rounded to fp32 once -- whatever precision the run's reference accumulates in: the
    kernel's contract is stated against that evaluation -- the two products of the norm are fp32 products, and a
    rotated value is one fp32 product and one fused sum (formed exactly, rounded to fp32 and then to bf16).  ``order``
    is the position form of the kernel, which decides which product of the second rotary half is the fused one.
    ``band`` (fp64) is what the two normalised operands of a rotated element may move it by, each one bf16 unit off:
    ``|cos| unit(n1) + |sin| unit(n2)`` with the units taken one unit up; zero for an element that is not rotated."""
    half = cos.shape[-1]
    xf = x.float()
    eps32 = float(torch.tensor(eps, dtype=torch.float32).double())  # the fp32 value the kernel adds
    mean = (xf.double() ** 2).sum(dim=-1, keepdim=True) / x.shape[-1]
    inv = (1.0 / torch.sqrt(mean + eps32)).float()  # the root in fp64, rounded to fp32 once
    normed = ((xf * inv) * (weight.float().reshape(1, 1, -1) + 1.0)).to(BF16)  # fp32 products, ONE rounding to bf16
    n1, n2 = normed[..., :half].float(), normed[..., half : 2 * half].float()
    c, s = cos.float(), sin.float()
    first = (n1.double() * c.double() - (n2 * s).double()).float().to(BF16)  # one fp32 product, the fused sum, one bf16 rounding
    if order == "3d":
        second = (n2.double() * c.double() + (n1 * s).double()).float().to(BF16)
    else:
        second = (n1.double() * s.double() + (n2 * c).double()).float().to(BF16)
    n = normed.double()

    def up(v):  # the unit one unit up: the kernel's operand may be the neighbour
        return bf16_unit(v.abs() + bf16_unit(v))

    spread = c.double().abs() * up(n[..., :half]) + s.double().abs() * up(n[..., half : 2 * half])
    band = torch.cat((spread, spread, torch.zeros_like(n[..., 2 * half :])), dim=-1)
    return torch.cat((first, second, normed[..., 2 * half :]), dim=-1), band


def attention_prepare_rounded(qkv: torch.Tensor, cache, position: int, tokens: int, p, eps: float, order: str = "3d"):
    """:func:`attention_prepare` at the rounding points of ``cudnn.AttentionPrepareDecode``, for a step of ``tokens`` tokens
    per sequence whose rows are sequence by sequence: ``(q, gate, terms)``.  Token ``t`` of every sequence is prepared
    for ``position + t`` -- the host integer the step hands the block, with the cosines and sines the reference chain
    forms for it (:func:`rope_cos_sin`) -- and its key and value rows are inserted there through the cache's own
    accessor (``cache.write``): nothing of this function reads a table of the state.  ``terms`` is what the band of the
    entry is judged with beside the outputs: the band of every query element, the key rows it wrote with their band
    and the value rows, in the step's row order, and the position and the tokens per sequence of the call."""
    from types import SimpleNamespace

    rows, H, D = qkv.shape[0], p.heads, p.head_dim
    q, gate, k, v = attention_rows(qkv, H, p.kv_heads, D)
    pairs = [rope_cos_sin(position + token, p.rotary_dim, p.rope_theta, qkv.device) for token in range(tokens)]
    cos = torch.stack([pair[0] for pair in pairs]).repeat(rows // tokens, 1)[:, None]  # row (sequence, token): the position of its token
    sin = torch.stack([pair[1] for pair in pairs]).repeat(rows // tokens, 1)[:, None]
    q_out, q_band = prepare_rows(q, p.q_norm, cos, sin, eps, order)
    k_out, k_band = prepare_rows(k, p.k_norm, cos, sin, eps, order)
    keys, values = k_out.unflatten(0, (-1, tokens)), v.unflatten(0, (-1, tokens))
    for token in range(tokens):
        cache.write(position + token, keys[:, token], values[:, token])
    terms = SimpleNamespace(q_band=q_band, k=k_out, k_band=k_band, v=v, position=int(position), tokens=int(tokens))
    return q_out, gate.reshape(rows, H * D), terms


def attention(q: torch.Tensor, cache, position: int, acc) -> torch.Tensor:
    """Scaled dot-product attention of one new token per sequence over the cached keys and values up to ``position``; every
    query head reads the key/value head of its group.  Returns ``[rows, heads * D]`` bf16.  The cache is read through its
    own accessors (``keys`` / ``values``: ``[rows, kv heads, positions, D]`` in ``acc``), whatever its layout."""
    rows, H, D = q.shape
    k = cache.keys(position + 1, acc)
    v = cache.values(position + 1, acc)
    HK = k.shape[1]
    qg = q.to(acc).view(rows, HK, H // HK, D)
    p = torch.softmax(torch.einsum("bhgd,bhtd->bhgt", qg, k) * D**-0.5, dim=-1)
    return torch.einsum("bhgt,bhtd->bhgd", p, v).reshape(rows, H * D).to(BF16)


def attention_prepare_tokens(qkv: torch.Tensor, cache, position: int, tokens: int, p, eps: float, acc):
    """:func:`attention_prepare` for a step of ``tokens`` tokens per sequence, whose rows are sequence by sequence: token ``t``
    of every sequence is prepared and inserted at ``position + t``, one call per token -- the arithmetic of ``tokens``
    decode steps at their own shapes.  Returns ``(q, gate)`` in the step's row order."""
    rows = qkv.unflatten(0, (-1, tokens))
    parts = [attention_prepare(rows[:, t], cache, position + t, p, eps, acc) for t in range(tokens)]
    return tuple(torch.stack([part[output] for part in parts], dim=1).flatten(0, 1) for output in (0, 1))


def attention_tokens(q: torch.Tensor, cache, position: int, tokens: int, acc) -> torch.Tensor:
    """:func:`attention` for a step of ``tokens`` tokens per sequence: token ``t`` of every sequence attends to the cached
    keys and values up to ``position + t`` (its own included, the later tokens' not), one call per token."""
    rows = q.unflatten(0, (-1, tokens))
    return torch.stack([attention(rows[:, t], cache, position + t, acc) for t in range(tokens)], dim=1).flatten(0, 1)


def attention_bound(q: torch.Tensor, cache, position: int, tokens: int = 1):
    """The reference attention of a step BEFORE its rounding to bf16, and the weighted magnitude of the values it attends to:
    ``(chain, spread)``, each ``[rows, heads * D]`` in fp64.  For token ``t`` of a sequence, a query head and an element
    ``d``, with ``p_j`` the softmax weight of the attended position ``j = 0 .. position + t`` of that sequence (its own
    included, the later tokens' of the step not), formed as :func:`attention` forms it::

        chain  = sum_j p_j * v[j, d]
        spread = sum_j p_j * |v[j, d]|

    The operand terms of the band ``attention_bf16_weights`` (``tie_out``).  Both are formed in fp64 on the bf16 operands
    cast exactly, whatever precision the run's reference accumulates in: the band is stated against this evaluation, and
    the chain is never rounded here.  The cache is read through its own accessors with host integers, on either layout,
    and through no table of the state.  The rows of a step of several tokens stand sequence by sequence."""
    rows = q.unflatten(0, (-1, tokens))
    sequences, _, H, D = rows.shape
    chains, spreads = [], []
    for token in range(tokens):
        count = position + token + 1  # the positions this token attends to: every earlier one and its own
        k = cache.keys(count, torch.float64)
        v = cache.values(count, torch.float64)
        HK = k.shape[1]
        qg = rows[:, token].to(torch.float64).reshape(sequences, HK, H // HK, D)
        p = torch.softmax(torch.einsum("bhgd,bhtd->bhgt", qg, k) * D**-0.5, dim=-1)
        chains.append(torch.einsum("bhgt,bhtd->bhgd", p, v).reshape(sequences, H * D))
        spreads.append(torch.einsum("bhgt,bhtd->bhgd", p, v.abs()).reshape(sequences, H * D))
    return torch.stack(chains, dim=1).flatten(0, 1), torch.stack(spreads, dim=1).flatten(0, 1)


def gate_quantize(o: torch.Tensor, gate: torch.Tensor, quant):
    """``sigmoid(gate) * attention output`` with the chain's bf16 roundings, then the static 8-bit quantisation."""
    return quantize((o.float() * torch.sigmoid(gate.float()).to(BF16).float()).to(BF16), quant)


def gate_row_quantize(o: torch.Tensor, gate: torch.Tensor, quant):
    """``attention output * sigmoid(gate)`` formed in fp32 and rounded to bf16 ONCE, then quantised.  Not
    :func:`gate_quantize`, which rounds the sigmoid to bf16 before the product: another function, and another byte on
    some elements."""
    return quantize((o.float() * torch.sigmoid(gate.float())).to(BF16), quant)


def listed_argmax(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The token of every row of ``logits`` ``[rows, listed]``, the logits of a head cut to listed rows: the column of the
    largest value, the first of equal ones, then the token id of that column (``ids`` ``[listed]``, in the dtype the ids
    are returned in).  The id is read by indexing ``ids``: a gather of a step is its embedding lookup alone."""
    return ids[torch.argmax(logits, dim=-1)]


#: the largest fp32 value: an fp32 exponential beyond it is +inf, and the value it divides is then +-0
FP32_MAX = 3.4028234663852886e38


def _bf16_bits(v: torch.Tensor) -> torch.Tensor:
    return v.view(torch.int16).to(torch.int32) & 0xFFFF


def _bf16_from_bits(bits: torch.Tensor) -> torch.Tensor:
    return bits.to(torch.int16).view(BF16)


def bf16_bracket(t: torch.Tensor):
    """The bf16 bracket of a value ``t`` held in the reference's accumulation precision: ``(nearest, other, margin)``.
    ``nearest`` is the round-to-nearest-even bf16 of ``t``, decided by comparing ``t`` with the midpoint of the two bf16
    values around it (never by a cast that rounds twice); ``other`` is the bf16 value on the other side of ``t``
    (``nearest`` itself where ``t`` is a bf16 value); ``margin`` is the distance of ``t`` from the midpoint of the two, in
    fp32 units of ``t`` (+inf where it is a bf16 value).  A kernel that forms the same value in fp32 rounds to ``nearest``
    wherever the margin exceeds its own fp32 error, and to one of the two everywhere."""
    acc = t.dtype
    v = t.float().to(BF16)  # one end of the bracket (both roundings are monotone); which end is decided below, in ``acc``
    bits = _bf16_bits(v)
    sign, magnitude = bits & 0x8000, bits & 0x7FFF
    away = _bf16_from_bits(sign | (magnitude + 1).clamp(max=0x7F80))
    toward = _bf16_from_bits(sign | (magnitude - 1).clamp(min=0))
    va = v.to(acc)
    other = torch.where(t.abs() > va.abs(), away, torch.where(t.abs() < va.abs(), toward, v))
    oa = other.to(acc)
    exact = t == va
    to_v, to_other = (t - va).abs(), (t - oa).abs()
    # ``v`` unless the other end is strictly nearer.  A value ON the midpoint is exact in fp32, so the cast above has
    # already rounded it to the even end: at equal distances ``v`` is the nearest-even value
    at_v = exact | (to_v <= to_other)
    nearest = torch.where(at_v, v, other)
    # ... and where the other end is the nearer one, ``v`` stays in the bracket as its second value.  That happens where the
    # value rounds to the midpoint itself in fp32 and the even end is the farther one: ``v`` is then what an fp32 chain
    # rounds to, and a bracket without it would hold the nearest value twice
    second = torch.where(at_v, other, v)
    exponent = torch.frexp(t.abs()).exponent.clamp(min=-125)
    unit = torch.pow(torch.tensor(2.0, dtype=acc, device=t.device), (exponent - 24).to(acc))  # one fp32 unit of the value
    margin = torch.where(exact, torch.full_like(t, float("inf")), (t - (va + oa) * 0.5).abs() / unit)
    return nearest, second, margin


def gate_quotient_bracket(o: torch.Tensor, gate: torch.Tensor, acc):
    """The gated attention output formed as the QUOTIENT ``o / (1 + exp(-gate))``, accumulated in ``acc`` on the bf16 operands,
    with its bf16 bracket (:func:`bf16_bracket`): ``(nearest, other, margin)``.  The exponential is formed as the kernel
    forms it: where it overflows fp32 it is +inf and the gated value +-0, whatever ``acc`` could still represent."""
    exponential = torch.exp(-gate.to(acc))
    exponential = torch.where(exponential > FP32_MAX, torch.full_like(exponential, float("inf")), exponential)
    return bf16_bracket(o.to(acc) / (1.0 + exponential))


#: the margin of ``cudnn.AttentionGateRowQuantDecode``'s contract, in fp32 units of the gated value: beyond ``FACTOR x (|gate| +
#: BASE)`` units from the midpoint of the two bf16 values around it the kernel rounds to the nearest one
#: (``docs/operations/attention/gate_row_quant_decode.md``: the documented bounds of its two approximate instructions).  From
#: ``GATE_ROW_SUBNORMAL`` down the gate's sigmoid is an fp32 subnormal and the margin grows by ``|attn| x 2**-148``; from
#: ``GATE_ROW_ZERO`` down the kernel's exponential overflows and the gated value is exactly the zero of ``attn``'s sign.  Not
#: tolerances of this sample: they move only with that page
GATE_ROW_MARGIN_FACTOR = 2.0
GATE_ROW_MARGIN_BASE = 5.0
GATE_ROW_SUBNORMAL = -87.0
GATE_ROW_ZERO = -89.0
GATE_ROW_SUBNORMAL_TERM = 2.0**-148


def gate_product_bracket(o: torch.Tensor, gate: torch.Tensor):
    """The gated attention output formed as the PRODUCT ``o * sigmoid(gate)`` in fp64 on the bf16 operands, with its bf16
    bracket (:func:`bf16_bracket`) and the margin of the contract of a kernel that forms the sigmoid through two approximate
    instructions and rounds the product ONCE to bf16 (``cudnn.AttentionGateRowQuantDecode``): ``(nearest, other, margin,
    limit)``.  ``limit`` is, per element, the distance from the midpoint (in fp32 units of the gated value) beyond which
    that kernel writes the nearest value.  Where the contract says the kernel's value is exactly a signed zero (a gate at or
    below ``GATE_ROW_ZERO``) the gated value here is that zero, whatever fp64 could still represent."""
    a, g = o.double(), gate.double()
    t = a * torch.sigmoid(g)
    zero = g <= GATE_ROW_ZERO
    t = torch.where(zero, torch.copysign(torch.zeros_like(t), a), t)
    nearest, other, margin = bf16_bracket(t)
    limit = GATE_ROW_MARGIN_FACTOR * (g.abs() + GATE_ROW_MARGIN_BASE)
    exponent = torch.frexp(t.abs()).exponent.clamp(min=-125)
    unit = torch.pow(torch.tensor(2.0, dtype=torch.float64, device=t.device), (exponent - 24).double())  # one fp32 unit of the gated value
    limit = torch.where((g < GATE_ROW_SUBNORMAL) & ~zero, limit + a.abs() * GATE_ROW_SUBNORMAL_TERM / unit, limit)
    return nearest, other, margin, limit


def fp8_row_scale(largest: torch.Tensor) -> torch.Tensor:
    """The scale of the 8-bit quantisation with one scale per row (``weights.quantize_fp8_per_row``) for rows whose largest
    magnitudes are ``largest``: ``max(largest / 448, 1 / (448 * 512))``, the division and the floor formed in fp32."""
    one = torch.tensor(1.0, dtype=torch.float32, device=largest.device)
    top = torch.tensor(E4M3_MAX, dtype=torch.float32, device=largest.device)
    return torch.maximum(largest.float() / top, one / (top * PER_ROW_FLOOR))


def fp8_row_codes(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The codes of that quantisation for the bf16 rows ``values`` ``[rows, width]`` under GIVEN row scales ``[rows]`` (a
    kernel's own, which may be those of another row maximum than these values have): ``e4m3(value * (1 / scale))``, the
    reciprocal formed in fp32 and the product an fp32 multiplication."""
    one = torch.tensor(1.0, dtype=torch.float32, device=values.device)
    return _e4m3(values.to(BF16).float() * (one / scale.float()).reshape(-1, 1))


def with_row_scales(out):
    """A block's result as a check compares it where its quantised operand has one scale per row: the scales stand behind
    the codes (the operand's own tensors are its codes alone, which is what a block hands a kernel), then whatever else the
    block returned.  Any other result as it is."""
    first, rest = (out[0], tuple(out[1:])) if isinstance(out, tuple) else (out, ())
    if isinstance(first, ScaledTensor) and isinstance(first.scale, torch.Tensor):
        return (first.codes, first.scale, *rest)
    return out


#: an NVFP4 kernel scales a block by its largest magnitude times this constant: fp32(1 / 6), by its bits
FP4_SIXTH_BITS = 0x3E2AAAAB
#: the relative bound of the encode scale of ``cudnn.AddNormQuantDecode``'s NVFP4 codes, which goes through two approximate
#: reciprocals: one unit in the last place each, doubled, and one fp32 unit for the two multiplications -- the bound the
#: entry's own suite holds its codes to (``test/python/norm/frost/add_norm_quant_utils.py``).  ``cudnn.RowQuantizeFp4Decode``
#: writes the same codes by the same chain, and its page states the same bound
#: (``docs/operations/block_scaling/row_quantize_fp4_decode.md``)
NVFP4_ENCODE_BOUND = 5 * 2.0**-23


def norm_bracket(branch: torch.Tensor, residual, weight: torch.Tensor, eps: float):
    """The residual add and the RMSNorm at the rounding points of a kernel that normalises in fp32 and rounds ONCE to bf16
    (``cudnn.AddNormQuantDecode``): ``(new residual, nearest, other, margin)``.  The new residual is ``bf16(fp32(branch) +
    fp32(residual))`` (the branch itself where there is no residual yet).  The normalised value is evaluated in fp64 on
    the bf16 operands -- ``v (1 + w) / sqrt(mean(v^2) + eps)`` with ``v`` the exact sum and ``eps`` the fp32 value the kernel
    adds -- whatever precision the run's reference accumulates in: the kernel's contract is stated against that
    evaluation; then its bf16 bracket (:func:`bf16_bracket`)."""
    if residual is None:
        v, new_residual = branch.double(), branch
    else:
        v, new_residual = residual.double() + branch.double(), (residual.float() + branch.float()).to(BF16)
    eps32 = struct.unpack("<f", struct.pack("<f", eps))[0]
    t = v * (1.0 + weight.double()) / torch.sqrt(v.square().mean(-1, keepdim=True) + eps32)
    nearest, other, margin = bf16_bracket(t)
    return new_residual, nearest, other, margin


def nvfp4_global_scale(scale: float, device) -> torch.Tensor:
    """The global scale an NVFP4 kernel takes for an operand whose consumer reads ``code * block_scale * scale``: the fp32
    reciprocal of ``scale``, correctly rounded (the consumer of the kernel's bytes reads ``code * block_scale / global``)."""
    return torch.ones((), dtype=torch.float32, device=device) / torch.tensor(float(scale), dtype=torch.float32, device=device)


def nvfp4_block_scales(largest: torch.Tensor, scale: float) -> torch.Tensor:
    """The E4M3 block-scale bytes of blocks whose largest magnitudes are ``largest`` (fp32), as the kernel forms them:
    ``e4m3(global * (largest * fp32(1 / 6)))`` -- two fp32 multiplications and one nearest-even rounding."""
    sixth = torch.tensor(FP4_SIXTH_BITS, dtype=torch.int32, device=largest.device).view(torch.float32)
    return _e4m3(nvfp4_global_scale(scale, largest.device) * (largest.float() * sixth))


def nvfp4_code_bracket(y: torch.Tensor, scale_bytes: torch.Tensor, scale: float):
    """``(low, high)``: the two E2M1 codes (one nibble per element, the sign kept on a zero) the kernel can write for the bf16
    values ``y`` under the stored block scales ``scale_bytes``.  Its encode scale goes through two approximate
    reciprocals, so with ``q = global / block_scale`` in fp64 a code is ``e2m1(y q (1 - r))`` or ``e2m1(y q (1 + r))``,
    ``r`` = :data:`NVFP4_ENCODE_BOUND`: two adjacent codes at most, and one wherever ``y q`` is not within ``r`` of a
    rounding midpoint.  A block whose scale byte is zero holds the codes of the signed zero."""
    stored = _e4m3_values(scale_bytes, torch.float64).repeat_interleave(BLOCK, dim=-1)
    live = stored != 0
    quotient = torch.where(live, nvfp4_global_scale(scale, y.device).double() / torch.where(live, stored, torch.ones_like(stored)), torch.zeros_like(stored))
    exact = y.double() * quotient  # under a zero block scale: the signed zero of y
    return _e2m1(exact * (1.0 - NVFP4_ENCODE_BOUND), signed_zero=True), _e2m1(exact * (1.0 + NVFP4_ENCODE_BOUND), signed_zero=True)


#: the error bound of ``cudnn.SwigluFp4Decode`` against an fp64 evaluation of its chain, term by term as the entry's own
#: suite derives it (``test/python/gemm/frost/swiglu_decode/swiglu_fp4_decode_utils.py``; the entry's page states the
#: contract): one rounding to bf16 (relative), one fp32 unit per product of the accumulation, SiLU's Lipschitz constant,
#: what the approximate exponential, division and reciprocals add to the second rounding, a floor for a value of zero,
#: and the relative slack of the three fp32 multiplications of a block scale.  Not tolerances of this sample: they move
#: only with that suite
SWIGLU_ROUNDING = 2.0**-8
SWIGLU_SUM_UNIT = 2.0**-23
SWIGLU_SILU_LIPSCHITZ = 1.1
SWIGLU_APPROXIMATE = 2.0**-19
SWIGLU_FLOOR = 2.0**-120
SWIGLU_SCALE_SLACK = 2.0**-21


def fp32_product(a: float, b: float) -> torch.Tensor:
    """``fp32(a) * fp32(b)`` as one fp32 element on the host: the scalar a kernel reads for the product of two static
    scales, formed once per pair of values and never inside a step."""
    return torch.tensor([float(a)], dtype=torch.float32) * torch.tensor([float(b)], dtype=torch.float32)


def e4m3_nearest(x: torch.Tensor) -> torch.Tensor:
    """Non-negative fp64 values -> E4M3 code bytes, round to nearest even, saturating at 448: a search over the 127 finite
    non-negative codes, whose values ascend with the byte.  No cast is involved, so a value is rounded once."""
    values = _e4m3_values(torch.arange(0, 0x7F, dtype=torch.uint8, device=x.device), torch.float64)
    x = x.clamp(max=E4M3_MAX).contiguous()
    high = torch.searchsorted(values, x).clamp(max=0x7E)
    low = (high - 1).clamp(min=0)
    below, above = x - values[low], values[high] - x
    return torch.where((above < below) | ((above == below) & (high % 2 == 0)), high, low).to(torch.uint8)


def gate_up_bound(qx, weight: Dequantized, rows_per_chunk: int = 4096):
    """The fused gate / up step of an MLP evaluated in fp64 on the exactly dequantised operands, with the error bound a
    kernel that accumulates the two products in fp32, rounds each once to bf16, forms ``silu(gate) * up`` with an
    approximate exponential and division and rounds once more stays inside (``cudnn.SwigluFp4Decode``):
    ``(value, error, gate, up)``, each ``[rows, intermediate]`` in fp64.  With ``alpha`` the fp32 product of the two
    scales and ``K`` the input width::

        gate = alpha * sum_k x_k Wg_k          spread_g = |alpha| * sum_k |x_k Wg_k|          (up, spread_u likewise)
        value = silu(gate) * up
        d_g = 2^-8 |gate| + (1 + 2^-8) (K + 1) 2^-23 spread_g                                  (d_u likewise)
        a = 1.1 d_g (|up| + d_u) + |silu(gate)| d_u
        error = a + (2^-8 + 2^-19) (|value| + a) + 2^-120

    The weight is read as its bf16 copy in the checkpoint's row order: every gate row, then every up row."""
    x, copy = dequantize(qx), weight.bf16()
    alpha = float(fp32_product(x.scale, weight.scale))
    xa = x.data.double()
    magnitudes = xa.abs()
    width, half = copy.shape[1], copy.shape[0] // 2
    sums = torch.empty((2, xa.shape[0], copy.shape[0]), dtype=torch.float64, device=xa.device)
    for a in range(0, copy.shape[0], rows_per_chunk):  # chunked: the wide copy is never held twice in fp64
        rows = copy[a : a + rows_per_chunk].double()
        sums[0, :, a : a + rows_per_chunk] = xa @ rows.T
        sums[1, :, a : a + rows_per_chunk] = magnitudes @ rows.abs().T
    gate, up = alpha * sums[0, :, :half], alpha * sums[0, :, half:]
    silu = gate * torch.sigmoid(gate)
    value = silu * up
    unit = (1.0 + SWIGLU_ROUNDING) * (width + 1) * SWIGLU_SUM_UNIT * abs(alpha)
    d_gate = SWIGLU_ROUNDING * gate.abs() + unit * sums[1, :, :half]
    d_up = SWIGLU_ROUNDING * up.abs() + unit * sums[1, :, half:]
    spread = SWIGLU_SILU_LIPSCHITZ * d_gate * (up.abs() + d_up) + silu.abs() * d_up
    error = spread + (SWIGLU_ROUNDING + SWIGLU_APPROXIMATE) * (value.abs() + spread) + SWIGLU_FLOOR
    return value, error, gate, up


def silu_rounded_to_fp32(total: torch.Tensor) -> torch.Tensor:
    """The SiLU behind the causal conv of a linear-attention layer, rounded to fp32: the SiLU of the conv's sum
    ``total`` is evaluated in the precision of ``total``, as every value of the reference is, and that value is rounded
    to fp32 -> an fp32 tensor, which the caller rounds to bf16.  Two roundings, the order a kernel's output goes
    through that holds this value in fp32 before it rounds it to bf16.  It is the rule of the reference chain, the one
    value of the step it does not take from its accumulation precision to bf16 in a single rounding -- and it is not
    the value of the fused step at every element: that kernel's fp32 value is a few fp32 units from the correctly
    rounded one, so near the midpoint of two bf16 values it writes either of them, which neither one rounding nor two
    reproduce (:func:`silu_site_bracket`: the bar its values are held to where a check compares them).  Where the
    rule matters: a sum of four bf16 values is often exactly the midpoint
    of two bf16 values, and from a sum of 17 on the SiLU lies less than half an fp32 unit under its argument.  The fp32
    value then IS that midpoint and its rounding takes the even neighbour.  One rounding of the fp64 value takes the
    lower neighbour for as long as that value still lies under the midpoint, so the two orders return different bf16
    values wherever the upper neighbour is the even one -- at every second such midpoint up to 36.375, not by chance.
    From a sum of about 36.7 on, ``1 + exp(-x)`` rounds to 1 in fp64, the fp64 SiLU is the sum itself, and one rounding
    takes the even neighbour as two do.  For an fp32 ``total`` the cast changes nothing."""
    return F.silu(total).float()


#: the bar of the SiLU behind the conv of the fused linear-attention step (``cudnn.GdnDecodeFused``, ``cudnn.GdnVerifyFused``): how
#: far the kernel's fp32 value can stand from the exact SiLU ``x / (1 + exp(-x))`` of its own fp32 sum ``x``, in fp32 units of
#: that value -- ``BASE + (EXPONENTIAL + PER_SUM * |x|) / (1 + exp(x))``.  The kernel forms it in four fp32 operations, and the
#: terms are their documented errors (the PTX manual; one fp32 unit of a value is at least ``2**-24`` of it): the product
#: ``x * -log2(e)`` rounds once and its constant is 0.224 units off, which the base-2 exponential multiplies by ``|x|`` (``PER_SUM``);
#: ``ex2.approx`` is within 2 units of the correctly rounded exponential, so 2.5 of the exact one, and a unit there is up
#: to ``2**-23`` of the value (``EXPONENTIAL``); the denominator ``1 + exp(-x)`` takes both scaled by ``exp(-x) / (1 + exp(-x))``
#: and rounds once; and ``div.full`` is within 2 units of the correctly rounded quotient (``BASE``: its 5 and the 1 of the
#: denominator's rounding).  Below ``FLOOR`` the kernel's exponential may overflow fp32 and the bound does not hold: there
#: the value is held to its sign and its magnitude alone.  Not tolerances of this sample: they move only with that kernel
SILU_SITE_BASE = 6.0
SILU_SITE_EXPONENTIAL = 5.0
SILU_SITE_PER_SUM = 1.25
SILU_SITE_FLOOR = -88.5


def conv_sum_fp32(taps: torch.Tensor, x: torch.Tensor, cw: torch.Tensor) -> torch.Tensor:
    """The sum the fused linear-attention step hands its SiLU, bit for bit: ``taps`` ``[rows, channels, history]`` and the
    token's rows ``x`` ``[rows, channels]`` times the conv weight ``cw`` ``[channels, history + 1]``, every product
    rounded to bf16 and added in fp32 from +0, the oldest tap first and the token's own row last -> ``[rows, channels]``
    fp32.  Every operation is one IEEE rounding, so a host forms the kernel's value; the reference chain adds the same
    products in its accumulation precision, where the sum is exact, and the two differ wherever an fp32 addition
    rounds."""
    weight = cw.float()
    products = (taps.float() * weight[:, : taps.shape[-1]]).to(BF16).float()
    total = torch.zeros_like(products[..., 0])
    for tap in range(products.shape[-1]):
        total = total + products[..., tap]
    return total + (x.float() * weight[:, -1]).to(BF16).float()


def silu_site_bracket(total: torch.Tensor):
    """The SiLU of the fp32 sum ``total`` (:func:`conv_sum_fp32`) as the bar of the fused step's site holds it: ``(nearest,
    other, margin, limit, low)``.  The exact value ``x / (1 + exp(-x))`` is formed in fp64 on the fp32 sum; ``nearest``
    is its ONE rounding to bf16, ``other`` the bf16 value on its other side and ``margin`` its distance from the
    midpoint of the two in fp32 units of the value (:func:`bf16_bracket`).  ``limit`` is, per element, how far the
    kernel's fp32 value can stand from the exact one (``SILU_SITE_BASE`` and the constants beside it): beyond that
    distance from the midpoint the kernel writes ``nearest``, within it either of the two.  ``low`` marks the sums
    below ``SILU_SITE_FLOOR``, where the bound is not stated."""
    x = total.double()
    nearest, other, margin = bf16_bracket(x / (1.0 + torch.exp(-x)))
    limit = SILU_SITE_BASE + (SILU_SITE_EXPONENTIAL + SILU_SITE_PER_SUM * x.abs()) / (1.0 + torch.exp(x))
    return nearest, other, margin, limit, x < SILU_SITE_FLOOR


class SiluSiteCount:
    """What the bar of the SiLU site counted over the calls it judged: the ``elements``; those of them whose exact value
    stands within the bar's distance of a midpoint (``in_band``); of those, the ones the kernel wrote as the other
    neighbour and not as the one rounding (``other``), with the largest distance of such an element from its midpoint
    in fp32 units and the bar at that element (``furthest``); and the elements outside the bar (``outside``), the
    first of them named (``first``)."""

    def __init__(self):
        self.elements = self.in_band = self.other = self.outside = 0
        self.furthest = (0.0, 0.0)
        self.first = ""

    def add(self, more: "SiluSiteCount") -> None:
        self.elements += more.elements
        self.in_band += more.in_band
        self.other += more.other
        self.outside += more.outside
        self.furthest = max(self.furthest, more.furthest)
        self.first = self.first or more.first


class SiluSite:
    """The values one launch of the fused linear-attention step wrote at the SiLU behind its conv, held to the site's
    bar: ``values`` ``[rows, channels]`` bf16 in the step's row order, as the entry's own form that writes them returns
    them, and ``where``, the call in the words of the check that names an element outside the bar.

    The bar, element by element, on the sum the kernel itself formed (:func:`conv_sum_fp32`): the kernel's value is the
    ONE rounding to bf16 of the exact SiLU of that sum, except where the exact value stands within the bar's distance
    of the midpoint of the two bf16 values around it (:func:`silu_site_bracket`); there it is one of the two.
    Anything else is outside the bar -- a value that is not finite always.  Below ``SILU_SITE_FLOOR`` a value is held
    to what is left of the statement: finite, not above zero, and no larger in magnitude than the two.

    :meth:`take` returns what the reference goes on with behind the site: the kernel's value wherever it is inside
    the bar -- which is the one rounding itself at every element away from a midpoint -- and the one rounding where it
    is not.  So the kernel's value enters the reference at the elements near a midpoint and nowhere else, and an
    element outside the bar is counted and named, never taken.  ``count`` holds what the calls counted."""

    def __init__(self, values: torch.Tensor, where: str = "", count: Optional[SiluSiteCount] = None, rows=None):
        self.values, self.where, self.rows = values, where, rows
        self.count = SiluSiteCount() if count is None else count

    def of(self, rows: torch.Tensor) -> "SiluSite":
        """The site of the rows ``rows`` of the step alone (a token of a step of several): the same values and count."""
        return SiluSite(self.values, self.where, self.count, rows)

    def take(self, total: torch.Tensor) -> torch.Tensor:
        """Judge the kernel's values of these rows against the fp32 sums ``total`` ``[rows, channels]`` and return the
        values the reference goes on with, bf16."""
        kernel = self.values if self.rows is None else self.values[self.rows]
        if kernel.dtype != BF16 or kernel.shape != total.shape:
            raise ValueError(
                f"the values at the SiLU site are bf16 [rows, channels] of the step's own rows; got {kernel.dtype} {tuple(kernel.shape)} "
                f"for sums of shape {tuple(total.shape)}"
            )
        nearest, other, margin, limit, low = silu_site_bracket(total)
        in_band = (margin <= limit) | low
        bits = _bf16_bits(kernel)
        rounded_once = bits == _bf16_bits(nearest)
        magnitude = torch.maximum(nearest.double().abs(), other.double().abs())
        below = (kernel <= 0) & (kernel.double().abs() <= magnitude)
        held = torch.isfinite(kernel) & torch.where(low, below, rounded_once | (in_band & (bits == _bf16_bits(other))))
        moved = held & ~rounded_once & ~low
        count = self.count
        count.elements += kernel.numel()
        count.in_band += int(in_band.sum())
        count.other += int(moved.sum())
        if bool(moved.any()):
            at = int(torch.where(moved, margin, torch.full_like(margin, -1.0)).argmax())
            count.furthest = max(count.furthest, (float(margin.flatten()[at]), float(limit.flatten()[at])))
        if not bool(held.all()):
            count.outside += int((~held).sum())
            if not count.first:
                at = int((~held).flatten().int().argmax())
                row, channel = divmod(at, kernel.shape[1])
                row = row if self.rows is None else int(self.rows[row])
                pick = [float(t.flatten()[at]) for t in (kernel, total, nearest, other, margin, limit)]
                count.first = (
                    f"{self.where + ', ' if self.where else ''}row {row}, channel {channel}: the kernel wrote {pick[0]!r} for the sum {pick[1]!r}; "
                    f"one rounding of its SiLU is {pick[2]!r}, the other value around it {pick[3]!r}, {pick[4]:.3f} fp32 units from their "
                    f"midpoint (bar {pick[5]:.3f})"
                )
        return torch.where(held, kernel, nearest)


def gdn_conv(x, slot_ids, p, slots, acc, rounded: bool = True, site: Optional[SiluSite] = None) -> torch.Tensor:
    """The causal conv of one token of a gated delta-rule linear-attention layer, for ``rows`` sequences whose slots are
    ``slot_ids``: every tap's product rounded to bf16, their sum over the slot's history and the token's own row, SiLU,
    that value rounded to fp32 (:func:`silu_rounded_to_fp32`), one more rounding, to bf16.  Moves the history of every
    slot on by the token, in place, and returns ``[rows, channels]`` in ``acc``, every value a bf16 value.
    ``rounded=False`` leaves that last rounding to the caller and returns the values as they stand in front of it --
    the fp32 values, held in ``acc``: for a pass that rounds the values of many tokens in one call of
    :func:`round_bf16`, which is elementwise and takes an fp32 value to bf16 in one rounding in either dtype.  The
    history moves on all the same.

    ``site``, for the twin of a fused step alone, is what that kernel's launch wrote at this SiLU (:class:`SiluSite`):
    the sum is then formed as the kernel forms it (:func:`conv_sum_fp32`), the kernel's values are held to the site's
    bar against it and the values the site hands back are returned, bf16 values whatever ``rounded`` says.  Without
    it nothing here reads a kernel: the chain's own two roundings."""
    idx = slot_ids.long()
    taps = slots.conv[idx].float()
    cw = p.conv_weight.float()
    if site is None:
        conv = (taps * cw[:, : taps.shape[-1]]).to(BF16).to(acc).sum(-1) + (x.float() * cw[:, -1]).to(BF16).to(acc)
        c = silu_rounded_to_fp32(conv)
        c = round_bf16(c).to(acc) if rounded else c.to(acc)
    else:
        c = site.take(conv_sum_fp32(taps, x, cw)).to(acc)
    history = slots.conv_storage
    for tap in range(history.shape[1] - 1):
        history[idx, tap] = history[idx, tap + 1]
    history[idx, -1] = x
    return c


def gdn_conv_rows(x, history, p, tokens: int, acc, tap_rounding: bool = False) -> torch.Tensor:
    """The causal conv of every token of a pass at once: ``x`` ``[rows, channels]`` bf16, sequence by sequence, and
    ``history`` ``[sequences, channels, taps]``, the columns in front of the pass -> ``[rows, channels]`` bf16.  Every
    tap's product of two bf16 values is exact in ``acc``; they are summed there without a rounding, then SiLU, that
    value rounded to fp32 (:func:`silu_rounded_to_fp32`) and ONE rounding to bf16: the rounding points of a kernel that
    sums the products in fp32 and rounds once (``cudnn.ops.causal_conv1d``), where the chain rounds every product to
    bf16 first (:func:`gdn_conv`).  ``tap_rounding`` adds that rounding of every product: the chain's own values, for a
    line that prints how many of a kernel's bytes are the chain's.  Reads the history and moves nothing."""
    line = torch.cat((history, x.unflatten(0, (-1, tokens)).transpose(1, 2)), dim=2)  # [sequences, channels, taps + tokens]
    cw = p.conv_weight.to(acc)
    total = None
    for tap in range(cw.shape[1]):  # token t reads the columns t .. t + taps of the line: its history, then its own row
        product = line[:, :, tap : tap + tokens].to(acc) * cw[:, tap, None]
        if tap_rounding:
            product = product.to(BF16).to(acc)
        total = product if total is None else total.add_(product)
    return round_bf16(silu_rounded_to_fp32(total)).transpose(1, 2).flatten(0, 1)


def gdn_gates(hidden, p, acc, rounded: bool = True) -> torch.Tensor:
    """The beta / alpha projection of the normed hidden rows: ``[rows, 2 V]`` in ``acc``, the beta logits first, every value
    rounded to bf16.  ``rounded=False`` leaves that rounding to the caller and returns the products as they stand in
    front of it (:func:`gdn_conv`)."""
    ba = hidden.to(acc) @ p.ba_weight.to(acc).T
    return round_bf16(ba).to(acc) if rounded else ba


def gdn_recurrence(c, ba, slot_ids, p, slots, acc) -> torch.Tensor:
    """The delta rule of one token on the conv's rows ``c`` (:func:`gdn_conv`) and the gate logits ``ba`` (:func:`gdn_gates`):
    the scaled query and key, the decay and the write gate of every value head, the state update ``S <- S * decay +
    ((v - S k) * beta) k^T`` in the slots ``slot_ids``, in place, and the rows ``S q`` ``[rows, V, D]`` rounded to bf16."""
    rows, D, NV, NK = c.shape[0], p.head_dim, p.value_heads, p.key_heads
    K0, V0 = NK * D, 2 * NK * D
    idx = slot_ids.long()
    av = ba[:, NV:] + p.dt_bias.to(acc)
    soft = torch.where(av <= 20, torch.log1p(torch.exp(av.clamp(max=20))), av)
    decay = torch.exp(-torch.exp(p.a_log.to(acc)) * soft)
    beta = torch.sigmoid(ba[:, :NV])
    q, k, v = c[:, :K0].view(rows, NK, D), c[:, K0:V0].view(rows, NK, D), c[:, V0:].view(rows, NV, D)
    q = (q * (D**-0.5 / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6))).repeat_interleave(NV // NK, dim=1)
    k = (k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(NV // NK, dim=1)
    S = slots.state[idx].to(acc) * decay[:, :, None, None]
    inner = (v - torch.einsum("bhij,bhj->bhi", S, k)) * beta[:, :, None]
    S = S + inner[:, :, :, None] * k[:, :, None, :]
    slots.state[idx] = S.float()
    return round_bf16(torch.einsum("bhij,bhj->bhi", S, q))


def gdn_norm_quantize(o, z, p, eps: float, acc) -> ScaledTensor:
    """The gated RMSNorm of the recurrence's rows ``o`` ``[rows, V, D]`` bf16 over their last axis, times the norm weight and
    ``SiLU(z)``, rounded to bf16, and its static 8-bit quantisation: ``[rows, V * D]`` codes.  Row by row: a row has the
    bytes it has in a call of its own."""
    o = o.to(acc)
    inv = torch.rsqrt(o.square().mean(-1, keepdim=True) + eps)
    gate = z.to(acc)
    out = round_bf16(((o * inv) * p.norm_weight.to(acc)) * (gate / (1 + torch.exp(-gate))))
    codes = _e4m3(out.float() / p.out_scale.float())
    return ScaledTensor(codes.reshape(o.shape[0], p.value_heads * p.head_dim), p.out_scale_value)


def gdn_decode_step(x, z, hidden, slot_ids, p, slots, eps: float, acc, rows: Optional[list] = None, site: Optional[SiluSite] = None) -> ScaledTensor:
    """One decode step of a gated delta-rule linear-attention layer, for ``rows`` sequences whose slots are ``slot_ids``:
    the causal conv over the slot's history with SiLU (:func:`gdn_conv`), the beta / alpha projection of the normed hidden
    state (:func:`gdn_gates`), the scaled query and key and the state update ``S <- S * decay + ((v - S k) * beta) k^T``
    (:func:`gdn_recurrence`), the gated RMSNorm of ``S q`` and the static 8-bit quantisation (:func:`gdn_norm_quantize`).
    Updates the slot's state and conv history in place and returns the 8-bit output ``[rows, V * D]``.  ``rows``, a
    list, is handed the rows ``S q`` in front of the gated norm, ``[rows, V, D]`` bf16: what a kernel of the recurrence
    alone returns.  ``site``: what a fused step's launch wrote at the conv's SiLU, for that kernel's twin
    (``gdn_conv(site=)``)."""
    c = gdn_conv(x, slot_ids, p, slots, acc, site=site)
    o = gdn_recurrence(c, gdn_gates(hidden, p, acc), slot_ids, p, slots, acc)
    if rows is not None:
        rows.append(o)
    return gdn_norm_quantize(o, z, p, eps, acc)


def gdn_verify_step(x, z, hidden, table: TokenSlots, p, slots, eps: float, acc, anchor=None, site: Optional[SiluSite] = None) -> ScaledTensor:
    """One verify step of a gated delta-rule linear-attention layer: ``tokens`` decode steps (:func:`gdn_decode_step`) per
    sequence in one call, on rows that are sequence by sequence, each token's state kept in a slot of its own.  A sequence
    starts from the slot of the token the last step kept (``table.accept``) and from the three history columns that
    token left; the state after token ``t`` is written to the slot of (sequence, ``t``), and the history becomes ``[the
    last two taps, x of token 0, .., x of token T - 1]``.  So the state a step leaves for token ``t`` is the state of
    ``t + 1`` decode steps, and a run that keeps ``t`` tokens behind the first goes on from exactly that.  Returns the
    8-bit output ``[rows, V * D]`` in the step's row order.

    ``anchor`` is for the check of a kernel that makes this step in one launch: the state pool as that kernel left it.
    Every token after the first then starts from the state the KERNEL wrote for the token before it, so each token is
    one decode step compared on its own -- the comparison the decode step's band is stated for, in which a rounding
    that falls on the other side of a midpoint is seen at the token where it happens and not again at every later one.
    ``site`` is for the same check: what that kernel's launch wrote at the conv's SiLU of every row of the step, in the
    step's row order; token ``t`` of every sequence is judged against its rows of it (``gdn_conv(site=)``)."""
    sequences, tokens = table.sequences, table.tokens
    slot, kept = table.indices.long(), table.accept
    home = slot[:, 0]  # a sequence's history lives in its plain slot
    taps = slots.conv_storage.shape[1] - tokens + 1
    work = RecurrentSlots(torch.zeros_like(slots.state[: sequences + 1]), torch.zeros_like(slots.conv_storage[: sequences + 1, :taps]))
    work.state[1:] = slots.state[slot[:, kept]]
    work.conv_storage[1:] = slots.conv_storage[home, kept : kept + taps]
    last = work.conv_storage[1:, 1:].clone()  # the taps that stay in front of the step's own rows
    ids = torch.arange(1, sequences + 1, dtype=torch.int32, device=x.device)
    xs, zs, hs = (rows.unflatten(0, (sequences, tokens)) for rows in (x, z, hidden))
    codes = []
    for t in range(tokens):
        if anchor is not None and t:
            work.state[1:] = anchor[slot[:, t - 1]]
        of_token = None if site is None else site.of(torch.arange(sequences, device=x.device) * tokens + t)
        codes.append(gdn_decode_step(xs[:, t], zs[:, t], hs[:, t], ids, p, work, eps, acc, site=of_token).codes)
        slots.state[slot[:, t]] = work.state[1:]
    slots.conv_storage[home] = torch.cat((last, xs), dim=1)
    return ScaledTensor(torch.stack(codes, dim=1).flatten(0, 1), p.out_scale_value)


def gdn_prompt(x, z, hidden, slot_ids, p, slots, tokens: int, eps: float, acc, rows: Optional[list] = None) -> ScaledTensor:
    """The linear-attention layer of a prompt pass: ``tokens`` decode steps (:func:`gdn_decode_step`) per sequence in one
    call, on rows that are sequence by sequence.  Token ``t`` of every sequence is one decode step at the decode step's
    own shapes -- one row per sequence, the slots ``slot_ids`` -- on the pool itself, so the state and the history of
    every sequence move on in its slot, token by token, and stand behind the call where ``tokens`` decode steps over the
    same rows leave them.  Returns the 8-bit output ``[rows, V * D]`` in the pass's row order.  ``rows``, a list, is
    handed the rows in front of the gated norm of every token in turn (``gdn_decode_step(rows=)``)."""
    xs, zs, hs = (each.unflatten(0, (-1, tokens)) for each in (x, z, hidden))
    codes = [gdn_decode_step(xs[:, t], zs[:, t], hs[:, t], slot_ids, p, slots, eps, acc, rows).codes for t in range(tokens)]
    return ScaledTensor(torch.stack(codes, dim=1).flatten(0, 1), p.out_scale_value)


def attention_prompt(q, in_proj: Dequantized, p, out_quant, out_proj: Dequantized, cache, position: int, tokens: int, eps: float, acc) -> torch.Tensor:
    """An attention layer of a prompt pass, from its 8-bit operand to its branch ``[rows, hidden]`` bf16: the in-projection
    (:func:`linear`); token by token the preparation and the core at the decode step's own shapes -- token ``t`` of every
    sequence is prepared, inserted at ``position + t`` and attends to the cache up to there, its own position included
    and no later one (:func:`attention_prepare_tokens`, :func:`attention_tokens`) --; the gate with its static 8-bit
    quantisation (:func:`gate_quantize`); the out-projection.  Behind the call the cache holds ``tokens`` positions more
    per sequence, the rows that many decode steps insert."""
    row = linear(q, in_proj, acc)
    qh, gate = attention_prepare_tokens(row, cache, position, tokens, p, eps, acc)
    attended = attention_tokens(qh, cache, position, tokens, acc)
    return linear(gate_quantize(attended, gate, out_quant), out_proj, acc)


def attention_prompt_stages(q, in_proj: Dequantized, p, out_quant, out_proj: Dequantized, cache, position: int, tokens: int, eps: float, acc):
    """:func:`attention_prompt` with what it forms on the way: ``(branch, terms)``, the branch byte for byte that function's.
    ``terms`` keeps the gated attention output ``[rows, heads x D]`` bf16 before its 8-bit cast (the expression of
    :func:`gate_quantize`) and the code bytes of that cast, with the position, the tokens per sequence and the
    sequences of the call: what a block that serves the whole layer in one call is judged with beside its branch."""
    from types import SimpleNamespace

    row = linear(q, in_proj, acc)
    qh, gate = attention_prepare_tokens(row, cache, position, tokens, p, eps, acc)
    attended = attention_tokens(qh, cache, position, tokens, acc)
    gated = (attended.float() * torch.sigmoid(gate.float()).to(BF16).float()).to(BF16)
    codes = quantize(gated, out_quant)
    terms = SimpleNamespace(gated=gated, codes=codes.codes, position=int(position), tokens=int(tokens), sequences=int(row.shape[0]) // int(tokens))
    terms.scale = float(out_quant.scale)
    return linear(codes, out_proj, acc), terms


class _Reference(BlockBase):
    """A block served by this module.  ``eps`` is the model's norm epsilon; ``acc`` the accumulation dtype of the run.  Its
    census entry is the family of PyTorch's own kernels; a chain that multiplies (``matmul``, ``einsum``) adds cuBLAS's."""

    kernels = PYTORCH_CHAIN

    def __init__(self, row, model, facts, options):
        super().__init__(row, model, facts, options)
        self.acc = acc_dtype(options)
        self.eps = float(getattr(model, "norm_eps", 1e-6))


class Embedding(_Reference):
    """One gather per call: an exact kernel, known by its name.  Its launch shape is PyTorch's and is declared nowhere."""

    kernels = (Kernel("embedding_gather", "PyTorch", "exact", launches=1),)
    captures = True  # one gather on the ids it is handed

    def __call__(self, ids, table):
        return table.index_select(0, ids)


class TokenChoice(_Reference):
    """The sample's host path: what it launches is listed by the kernel check and compared with nothing."""

    kernels = (Kernel("pytorch", "PyTorch", "host"),)
    captures = True  # the reduction and the cast, on the device: greedy choice holds no state on the host

    def __call__(self, logits):
        return greedy(logits)


class ListedTokenChoice(_Reference):
    """The token choice of a head cut to listed rows, with the lookup of the chosen row's token id: a block of a drafter's
    pass.  Two launches of PyTorch's on the device -- the reduction over a row, then the read of the chosen column's id --
    on the operands they are handed, with nothing formed on the host: a recorded launch sequence holds them.  It is the
    twin of the entry that serves a list of its width, and the block itself for a list of any other size."""

    captures = True  # the reduction and the indexed read, on the device

    def __call__(self, logits, ids):
        return listed_argmax(logits, ids)


class PreFcNormQuantize(_Reference):
    per_row = (0, 1)

    def __call__(self, embedding, hidden, weight_embedding, weight_hidden, quant):
        return pre_fc_norm_quantize(embedding, hidden, weight_embedding, weight_hidden, quant, self.eps, self.acc)


class Quantize(_Reference):
    def __call__(self, rows, quant):
        return quantize(rows, quant)


class QuantizePerRow(_Reference):
    """The 8-bit quantisation of bf16 rows each under a scale formed from the row -- the reference chain's own
    (``weights.quantize_fp8_per_row``) -- as the twin of an adapter whose entry does those three fp32 operations
    (``cudnn.RowQuantizeFp8Decode``).  Not a row of any table.  It differs from the chain in one thing: the comparison is
    handed the scales beside the codes, so the band of that adapter -- bytes -- holds both halves of what the consumer
    reads."""

    entry = "torch_ref.quantize, its codes and its scales"

    def __call__(self, rows, quant):
        if quant is None or quant.fmt != FP8_ROW:
            raise ValueError("this twin quantises rows each under a scale formed from the row; it is asked for another operand")
        return quantize(rows, quant)

    def compared(self, out):
        return out.codes, out.scale


class QuantizeBracket(_Reference):
    """The 4-bit quantisation of bf16 rows at the rounding points of a kernel that scales a block by ``fp32(1 / 6)`` of its
    largest magnitude under the global scale and encodes through two approximate reciprocals
    (``cudnn.RowQuantizeFp4Decode``).  The reference chain (``quantize``) divides where that kernel multiplies by
    reciprocals and writes the code 0 for a negative value that rounds to zero, where the kernel keeps the sign: its own
    codes are not inside the entry's contract.  This block is the twin of that entry's adapter, not a row of any table:
    per block of sixteen it writes the block-scale byte of the kernel's rule (:func:`nvfp4_block_scales`) and the LOW code
    of every element's bracket under that byte (:func:`nvfp4_code_bracket`), and keeps of the last call what the band of
    the entry is judged with (``tie_out``: ``row_quantize_fp4``): ``bracket`` = the low and the high code of every element,
    one nibble each.  At an exact rounding tie the bracket holds the two codes around the midpoint, and the low one is
    not always the kernel's."""

    entry = "torch_ref.quantize at the kernel's rounding points"
    bracket = None

    def __call__(self, rows, quant):
        scales = nvfp4_block_scales(rows.float().abs().unflatten(-1, (-1, BLOCK)).amax(-1), quant.scale)
        low, high = nvfp4_code_bracket(rows, scales, quant.scale)
        self.bracket = (low, high)
        return BlockScaledTensor(low[..., 0::2] | (low[..., 1::2] << 4), scales, float(quant.scale))


class SiluMul(_Reference):
    """``SiLU(gate) * up`` of a drafter's pass: PyTorch's elementwise launches on the two halves of the row it is handed,
    with the chain's two bf16 roundings and nothing formed on the host: a recorded launch sequence holds them."""

    captures = True  # elementwise launches on the device, at addresses that do not move from step to step

    def __call__(self, gate_up):
        return silu_mul(gate_up)


class AddNormQuantize(_Reference):
    per_row = (0, 1)

    def __call__(self, branch, residual, weight, quant, site=""):  # the chain is one function at every call site
        return add_norm_quantize(branch, residual, weight, quant, self.eps, self.acc)


class AddNormQuantizeBracket(_Reference):
    """The residual add + RMSNorm + quantise at the rounding points of a kernel that normalises in fp32, rounds the normed
    value ONCE to bf16 and forms its codes from that bf16 value (``cudnn.AddNormQuantDecode``).  The reference chain
    (``add_norm_quantize``) is the same function with its one rounding taken from fp64; the kernel's fp32 value may fall
    on the other side of a bf16 midpoint, and its 4-bit codes follow its own block scales and reciprocals.  This block is
    the twin of that entry's adapter, not a row of any table: it writes what the form of the call site writes (``forms``:
    site -> the fields of the adapter's row there) from the NEAREST bf16 value, and keeps of the last call what the band
    of the entry is judged with (``tie_out``: ``add_norm_quant``): the names of the outputs it compares (``outputs``),
    ``bracket`` = the nearest bf16 value, the other one around the normalised value and that value's distance from their
    midpoint, and the quantisation of the call (``quant``)."""

    entry = "torch_ref.add_norm_quantize at the kernel's rounding points"
    per_row = (0, 1)
    forms: dict = {}
    bracket = None
    outputs: tuple = ()
    quant = None

    def __call__(self, branch, residual, weight, quant, site=""):
        form = self.forms[site]
        new_residual, nearest, other, margin = norm_bracket(branch, residual, weight, self.eps)
        self.bracket, self.quant = (nearest, other, margin), quant
        q, names = None, []
        if form.get("QUANT") == "e4m3_static":
            q, names = quantize_fp8(nearest, quant.scale), ["codes"]
        elif form.get("QUANT") == "nvfp4":
            scales = nvfp4_block_scales(nearest.float().abs().unflatten(-1, (-1, BLOCK)).amax(-1), quant.scale)
            low, _ = nvfp4_code_bracket(nearest, scales, quant.scale)
            q, names = BlockScaledTensor(low[..., 0::2] | (low[..., 1::2] << 4), scales, float(quant.scale)), ["codes", "scales"]
        elif form.get("QUANT") == "e4m3_row":  # one scale per row, formed from the row: the row scales stand behind the codes
            q, names = quantize_fp8_per_row(nearest), ["codes", "scales"]
        normed = nearest if form.get("BF16_OUT") else None
        self.outputs = (*names, *(["normed"] if normed is not None else []), "residual")
        return q, normed, new_residual

    def compared(self, out):
        return with_row_scales(out)


class PreFcNormQuantizeBracket(_Reference):
    """The two norms in front of a drafter's first multiply and the quantisation of the pair, at the rounding points of a
    kernel that normalises each half in fp32, rounds it ONCE to bf16 and forms ONE scale per row over both halves from those
    bf16 values (``cudnn.NormPairQuantDecode``).  The reference chain (``pre_fc_norm_quantize``) is the same function with
    each rounding taken from the run's accumulation; the kernel's fp32 value may fall on the other side of a bf16 midpoint.
    This block is the twin of that entry's adapter, not a row of any table: it writes the codes and the row scales of the
    NEAREST bf16 values and keeps of the last call what the band of the entry is judged with (``tie_out``:
    ``norm_row_fp8``): ``bracket`` = the nearest bf16 value, the other one around the normalised value and that value's
    distance from their midpoint, the embedding half first; ``outputs`` names what it compares."""

    entry = "torch_ref.pre_fc_norm_quantize at the kernel's rounding points"
    per_row = (0, 1)
    bracket = None
    outputs: tuple = ("codes", "scales")

    def __call__(self, embedding, hidden, weight_embedding, weight_hidden, quant):
        if quant is None or quant.fmt != FP8_ROW:
            raise ValueError("the twin of the norm pair quantises both halves of a row at one scale formed from the row")
        halves = [norm_bracket(rows, None, weight, self.eps)[1:] for rows, weight in ((embedding, weight_embedding), (hidden, weight_hidden))]
        self.bracket = tuple(torch.cat(parts, dim=-1) for parts in zip(*halves))
        return quantize_fp8_per_row(self.bracket[0])

    def compared(self, out):
        return with_row_scales(out)


class Linear(_Reference):
    kernels = PYTORCH_CHAIN_WITH_MULTIPLY

    def __call__(self, qx, weight, site=""):  # the chain is one function at every call site
        return linear(qx, weight, self.acc)


class GateUp(_Reference):
    kernels = PYTORCH_CHAIN_WITH_MULTIPLY

    def __call__(self, qx, weight, quant):
        self.product = linear(qx, weight, self.acc)
        return silu_mul_quantize(self.product, quant)

    def compared(self, out):
        return self.product


class GateUpFp4Bound(_Reference):
    """The gate / up multiply, ``SiLU(gate) * up`` and the 4-bit quantisation as the contract of a kernel that fuses the
    three is stated (``cudnn.SwigluFp4Decode``): against an fp64 evaluation on the exactly dequantised operands, with a
    propagated error bound.  The kernel accumulates both products in fp32 over the whole input width, rounds each once
    to bf16, forms the SiLU with an approximate exponential and division, rounds the product to bf16 and writes 4-bit
    codes under block scales it forms from that value; the reference pair of this block (``linear``, then
    ``silu_mul_quantize``) rounds at the same points from fp64, and no bracket of two values holds the distance of an
    fp32 sum of thousands of products.  This block is the twin of that entry's adapter, not a row of any table.  It
    returns the codes and block scales of the fp64 chain at the kernel's rounding points and keeps of the last call
    what the band of the entry is judged with (``tie_out``: ``swiglu_fp4``): ``bound`` = the fp64 value of every
    element and its error bound, ``quant`` = the quantisation of the call."""

    entry = "torch_ref.linear + torch_ref.silu_mul_quantize at the kernel's rounding points"
    kernels = PYTORCH_CHAIN_WITH_MULTIPLY
    bound = None
    quant = None

    def __call__(self, qx, weight, quant):
        if quant is None or quant.fmt != "nvfp4":
            raise ValueError("the fused gate / up kernel's twin quantises to 4-bit codes")
        value, error, gate, up = gate_up_bound(qx, weight)
        self.bound, self.quant = (value, error), quant
        gate, up = bf16_bracket(gate)[0].double(), bf16_bracket(up)[0].double()  # each product rounded once to bf16
        nearest = bf16_bracket(gate * torch.sigmoid(gate) * up)[0]  # SiLU x up, the second rounding
        scales = nvfp4_block_scales(nearest.float().abs().unflatten(-1, (-1, BLOCK)).amax(-1), quant.scale)
        low, _ = nvfp4_code_bracket(nearest, scales, quant.scale)
        return BlockScaledTensor(low[..., 0::2] | (low[..., 1::2] << 4), scales, float(quant.scale))


class AttentionPrepare(_Reference):
    per_row = (0, 1)
    state_args = (1,)

    def __call__(self, qkv, cache, position, params):
        tokens = getattr(cache, "tokens", 1)  # of the steps that write this cache: a step of several inserts that many positions
        if tokens > 1:
            return attention_prepare_tokens(qkv, cache, position, tokens, params, self.eps, self.acc)
        return attention_prepare(qkv, cache, position, params, self.eps, self.acc)


class AttentionPrepareRounded(_Reference):
    """The attention preparation at the rounding points of a kernel that normalises in fp32, rounds the normalised value ONCE
    to bf16 and each rotated value once more, and writes the keys and values of a step's rows into the cache in one
    launch (``cudnn.AttentionPrepareDecode``).  The reference chain (``attention_prepare``) rounds a rotated value
    three times and takes its norm from the run's accumulation precision: another function.  This block is the twin of
    that entry's adapter, not a row of any table.  It works from the host integer the step hands it and writes through
    the cache's accessor, on either layout of the cache; it reads no table of the state, so a wrong position or slot row
    cannot move it.  ``order`` is the position form of the adapter's row; ``terms`` keeps of the last call what the
    band of the entry is judged with (``tie_out``: ``attention_prepare``)."""

    entry = "torch_ref.attention_prepare at the kernel's rounding points"
    per_row = (0, 1)
    state_args = (1,)
    order = "3d"
    terms = None

    def __call__(self, qkv, cache, position, params):
        q, gate, self.terms = attention_prepare_rounded(qkv, cache, position, getattr(cache, "tokens", 1), params, self.eps, self.order)
        return q, gate


class Attention(_Reference):
    kernels = PYTORCH_CHAIN_WITH_MULTIPLY
    per_row = (0, 1)

    def __call__(self, q, cache, position):
        tokens = getattr(cache, "tokens", 1)
        if tokens > 1:
            return attention_tokens(q, cache, position, tokens, self.acc)
        return attention(q, cache, position, self.acc)


class AttentionBound(_Reference):
    """The attention core as the reference chain itself, which also keeps the operand terms of a bound: the twin of an
    adapter to a library attention kernel that documents no numerics contract and whose rounding points are not
    established.  No reference block can be written at rounding points nobody has stated, so this block returns the
    bytes of the reference chain (``attention`` / ``attention_tokens``, in the run's accumulation precision) and keeps
    of the last call what the band of such a kernel is judged with (``tie_out``: ``attention_bf16_weights``): ``bound`` =
    the chain of every element before its rounding to bf16 and the weighted magnitude of the values it attends to, both
    in fp64 (:func:`attention_bound`).  It works from the host integer the step hands it and reads the cache through
    its accessors, on either layout; it reads no table of the state, so a wrong length or page-table row cannot move
    it.  It writes nothing.  Not a row of any table."""

    entry = "torch_ref.attention with the operand terms of its bound"
    kernels = PYTORCH_CHAIN_WITH_MULTIPLY
    per_row = (0, 1)
    bound = None

    def __call__(self, q, cache, position):
        tokens = getattr(cache, "tokens", 1)
        self.bound = attention_bound(q, cache, position, tokens)
        if tokens > 1:
            return attention_tokens(q, cache, position, tokens, self.acc)
        return attention(q, cache, position, self.acc)


class GateQuantize(_Reference):
    per_row = (0, 1)

    def __call__(self, o, gate, quant):
        return gate_quantize(o, gate, quant)


class GateRowQuantize(_Reference):
    per_row = (0, 1)

    def __call__(self, o, gate, quant):
        return gate_row_quantize(o, gate, quant)


class GateQuantizeQuotient(_Reference):
    """The gate + quantise at the rounding points of a kernel that forms the gated value as a quotient
    (``cudnn.AttentionGateQuantDecode``): ``code = e4m3(bf16(o / (1 + exp(-gate))) * (1 / scale))``, the quotient accumulated
    in ``acc`` and rounded ONCE to bf16.  The reference chain (``gate_quantize``) rounds the sigmoid to bf16 first and then
    the product: another function, one code apart on rare elements.  This block is the twin of that entry's adapter, not a
    row of any table; ``bracket`` keeps, of the last call, the codes of the other bf16 value around each quotient and the
    quotient's distance from the midpoint, which the band of the entry is judged with (``tie_out``: ``gate_fp8``)."""

    entry = "torch_ref.gate_quantize at the kernel's rounding points"
    per_row = (0, 1)
    bracket = None

    def __call__(self, o, gate, quant):
        if quant is None or quant.fmt != "fp8":
            raise ValueError("the gate's twin quantises to static 8-bit codes")
        nearest, other, margin = gate_quotient_bracket(o, gate, self.acc)
        self.bracket = (quantize_fp8(other, quant.scale).codes, margin)
        return quantize_fp8(nearest, quant.scale)


class GateRowQuantizeBracket(_Reference):
    """The gate + quantise per row at the rounding points of a kernel that forms the gated value ``attn * sigmoid(gate)`` in
    fp32 through two approximate instructions, rounds it ONCE to bf16 and forms the row's scale and codes from those bf16
    values (``cudnn.AttentionGateRowQuantDecode``).  The reference chain (``gate_row_quantize``) is the same function with
    an fp32 sigmoid of the host.  This block is the twin of that entry's adapter, not a row of any table: it writes the
    codes and the row scales of the NEAREST bf16 values of the fp64 product and keeps of the last call what the band of
    the entry is judged with (``tie_out``: ``gate_row_fp8``): ``bracket`` (the nearest bf16 value, the other one, the
    distance from their midpoint), ``limit`` (per element, the distance beyond which the entry's contract names the
    nearest value) and ``outputs``."""

    entry = "torch_ref.gate_row_quantize at the kernel's rounding points"
    per_row = (0, 1)
    bracket = None
    limit = None
    outputs: tuple = ("codes", "scales")

    def __call__(self, o, gate, quant):
        if quant is None or quant.fmt != FP8_ROW:
            raise ValueError("the twin of the gate with a scale per row quantises each row at a scale formed from the row")
        nearest, other, margin, limit = gate_product_bracket(o, gate)
        self.bracket, self.limit = (nearest, other, margin), limit
        return quantize_fp8_per_row(nearest)

    def compared(self, out):
        return with_row_scales(out)


class GdnDecodeStep(_Reference):
    kernels = PYTORCH_CHAIN_WITH_MULTIPLY
    per_row = (0, 1, 2, 3)
    state_args = (5,)

    tokens = 1  # per sequence, of the last call: a check names the state slots of a step of several by token and sequence
    #: set by the block check for ONE call, where this block is compared with a kernel: what that kernel's call left in
    #: the state the call updates (per state operand its tensors).  A step of several tokens then follows the kernel
    #: token by token (``gdn_verify_step(anchor=)``).  ``None`` everywhere else: the reference stack runs its own chain
    anchor = None

    def __call__(self, x, z, hidden, slot_ids, params, slots):
        anchor, self.anchor = self.anchor, None
        if isinstance(slot_ids, TokenSlots):  # a step of several tokens per sequence hands its slot table over: the verify step
            self.tokens = slot_ids.tokens
            pool = None if anchor is None else anchor[0][0]  # of the one state operand, its recurrent states
            return gdn_verify_step(x, z, hidden, slot_ids, params, slots, self.eps, self.acc, pool)
        self.tokens = 1
        return gdn_decode_step(x, z, hidden, slot_ids, params, slots, self.eps, self.acc)


class GdnStepAtSite(GdnDecodeStep):
    """The twin of a fused linear-attention step (``cudnn.GdnDecodeFused``, ``cudnn.GdnVerifyFused``): the reference chain
    of the step with the SiLU behind its conv taken at the kernel's own site.  That kernel forms the SiLU in fp32
    through two approximate instructions, so near the midpoint of two bf16 values it writes either of them, and no
    rounding rule of a reference reproduces which.  One such element is a whole bf16 unit of a query, a key or a value,
    and the delta rule carries it into whole rows of the state.  So the twin does not guess: the block check hands it,
    for ONE call, what the entry's own form that writes its values at the site returned for the judged operands
    (``at_site``), the chain holds every one of them to the site's bar on the sum the kernel formed
    (:class:`SiluSite`) and goes on with them behind the site.  A value outside the bar is counted and named and the
    chain goes on with its own rounding there: the band behind the site then sees it as well.  ``site_count`` is what
    the last call counted; a call that was handed no values raises -- this block computes nothing of its own at the
    site and is no row of a table."""

    entry = "torch_ref.gdn_decode_step at the kernel's SiLU site"
    site = None  # set by the block check for ONE call (``at_site``)
    site_count = None  # of the last call: ``SiluSiteCount``

    def at_site(self, values: torch.Tensor, where: str = "") -> None:
        """Hand the next call what the kernel wrote at the SiLU site for its operands: ``values`` ``[rows, channels]`` bf16
        in the step's row order; ``where`` names the call in the sentence of an element outside the bar."""
        self.site = SiluSite(values, where)

    def __call__(self, x, z, hidden, slot_ids, params, slots):
        site, self.site = self.site, None
        if site is None:
            raise ValueError(
                "the twin of the fused linear-attention step is handed the kernel's values at the SiLU site for every call "
                "(GdnStepAtSite.at_site); it was called without them"
            )
        anchor, self.anchor = self.anchor, None
        self.site_count = site.count
        if isinstance(slot_ids, TokenSlots):
            self.tokens = slot_ids.tokens
            pool = None if anchor is None else anchor[0][0]
            return gdn_verify_step(x, z, hidden, slot_ids, params, slots, self.eps, self.acc, pool, site)
        self.tokens = 1
        return gdn_decode_step(x, z, hidden, slot_ids, params, slots, self.eps, self.acc, site=site)


class GdnPrompt(_Reference):
    """The linear-attention layer of a prompt pass: the decode step's chain, token by token, on the slots of the sequences."""

    kernels = PYTORCH_CHAIN_WITH_MULTIPLY
    per_row = (0, 1, 2)
    state_args = (5,)

    def __call__(self, x, z, hidden, slot_ids, params, slots, tokens):
        return gdn_prompt(x, z, hidden, slot_ids, params, slots, tokens, self.eps, self.acc)


class GdnPromptRecurrence(_Reference):
    """The linear-attention layer of a prompt pass as the reference chain itself, which also keeps what a kernel of the
    recurrence alone returns: the twin of an adapter that runs the recurrence of a whole pass in one call of such a
    kernel between the chain's own conv, beta / alpha projection and gated norm (``cudnn.linear_attention.gated_delta_net``).
    That kernel accumulates the state of every token in its own precision and order where the chain rounds it to fp32
    token by token, so no bracket of two values holds its distance; the band its own tests hold it to is an rms ratio
    against the recurrence in the run's accumulation precision.  This block is not a row of any table.  It returns the
    bytes of the reference chain (``gdn_prompt``) and keeps of the last call ``rows``: the rows ``S q`` of every token
    in front of the gated norm, ``[rows, V, D]`` bf16 in the pass's row order -- what the band of such a kernel is
    judged with (``tie_out``: ``gdn_prompt_op``) --, ``slot_ids``, the slots of the pool the call addressed, and the
    gate rows and the parameters the chain behind the recurrence read (``codes_of``)."""

    entry = "torch_ref.gdn_prompt with its rows in front of the gated norm"
    returns_chain = True  # what a call returns and leaves in the state is the chain's, byte for byte: a held pass goes on with it
    kernels = PYTORCH_CHAIN_WITH_MULTIPLY
    per_row = (0, 1, 2)
    state_args = (5,)
    rows = None
    slot_ids = None
    gate = None  # of the last call: the gate rows ``z`` and the layer's parameters, as the chain behind the recurrence read them
    params = None

    def __call__(self, x, z, hidden, slot_ids, params, slots, tokens):
        kept: list = []
        out = gdn_prompt(x, z, hidden, slot_ids, params, slots, tokens, self.eps, self.acc, kept)
        self.rows, self.slot_ids = torch.stack(kept, dim=1).flatten(0, 1), slot_ids
        self.gate, self.params = z, params
        return out

    def compared(self, out):
        return (self.rows, out.codes)

    def codes_of(self, rows) -> torch.Tensor:
        """The 8-bit codes the chain behind the recurrence makes of ``rows`` -- ``[rows, V, D]``, the rows another
        recurrence returned for the tokens of the last call -- with that call's gate rows and parameters: the chain's
        own gated norm and quantisation (:func:`gdn_norm_quantize`), which is row-wise.  What a block that runs that
        chain behind a kernel of the recurrence must return, byte for byte."""
        return gdn_norm_quantize(rows, self.gate, self.params, self.eps, self.acc).codes


class GdnPromptEntries(GdnPromptRecurrence):
    """The twin of an adapter that runs three parts of the linear-attention layer of a prompt pass on entries of cuDNN
    Frontend, one call each for the whole pass: the causal conv (``cudnn.ops.causal_conv1d``), the recurrence
    (``cudnn.linear_attention.gated_delta_net``) and the gated norm + quantise (``cudnn.GatedNormQuantPrefill``).  It
    returns the bytes of the reference chain and leaves the chain's state and history, as the twin above, and keeps
    of the last call what each part is judged with (``tie_out``: ``gdn_prompt_entries``), every part from the operands
    its entry was handed:

    * ``conv_rows`` -- the conv of the pass at the conv entry's rounding points (:func:`gdn_conv_rows`), and
      ``chain_conv``, the chain's own conv rows (a printed share);
    * ``forced_rows`` / ``forced_state`` -- the chain's recurrence, token by token from the state the call started
      from, on the conv rows the BLOCK made in the same call (``block.conv``): the rows in front of the gated norm and
      the state of the call's sequences.  The band of the recurrence is that operation's own, on its own operands;
    * ``normed_of(rows)`` -- the chain's gated norm of handed rows before the quantisation, bf16.

    ``block`` is the adapter this twin was made for; without one the conv rows fed are this twin's own."""

    entry = "torch_ref.gdn_prompt with every part at its entry's rounding points"
    conv_rows = None
    chain_conv = None
    forced_rows = None
    forced_state = None

    def __init__(self, row, model, facts, options, block=None):
        super().__init__(row, model, facts, options)
        self.block = block

    def __call__(self, x, z, hidden, slot_ids, params, slots, tokens):
        idx = slot_ids.long()
        history = slots.conv[idx]  # advanced indexing: a copy, taken before the chain moves the history on
        self.conv_rows = gdn_conv_rows(x, history, params, tokens, self.acc)
        self.chain_conv = gdn_conv_rows(x, history, params, tokens, self.acc, tap_rounding=True)
        fed = getattr(self.block, "conv", None)
        self.forced_rows, self.forced_state = self._recurrence(self.conv_rows if fed is None else fed, hidden, idx, params, slots, tokens)
        return super().__call__(x, z, hidden, slot_ids, params, slots, tokens)

    def _recurrence(self, c, hidden, idx, p, slots, tokens: int):
        """The chain's recurrence on the conv rows ``c`` ``[rows, channels]``, token by token at the decode step's shapes
        from the state the slots ``idx`` hold, on a pool of its own -> ``(rows [rows, V, D] bf16, state [sequences, V, D,
        D])``.  The pool of the call is read and left as it is."""
        sequences = int(idx.shape[0])
        work = RecurrentSlots(torch.cat((torch.zeros_like(slots.state[:1]), slots.state[idx])), torch.zeros_like(slots.conv_storage[:1]))
        ids = torch.arange(1, sequences + 1, dtype=torch.int32, device=c.device)
        cs, hs = c.unflatten(0, (sequences, tokens)), hidden.unflatten(0, (sequences, tokens))
        rows = [gdn_recurrence(cs[:, t].to(self.acc), gdn_gates(hs[:, t], p, self.acc), ids, p, work, self.acc) for t in range(tokens)]
        return torch.stack(rows, dim=1).flatten(0, 1), work.state[1:]

    def normed_of(self, rows) -> torch.Tensor:
        """The chain's gated norm of ``rows`` ``[rows, V, D]`` with the last call's gate rows and parameters, rounded to
        bf16 and not yet quantised: ``[rows, V * D]`` (the first half of :func:`gdn_norm_quantize`)."""
        p = self.params
        o = rows.to(self.acc)
        inv = torch.rsqrt(o.square().mean(-1, keepdim=True) + self.eps)
        gate = self.gate.to(self.acc).reshape(o.shape)
        return round_bf16(((o * inv) * p.norm_weight.to(self.acc)) * (gate / (1 + torch.exp(-gate)))).flatten(1)


class AttentionPrompt(_Reference):
    """An attention layer of a prompt pass: the chains of its five decode blocks, the two in the middle token by token."""

    kernels = PYTORCH_CHAIN_WITH_MULTIPLY
    state_args = (5,)

    def __call__(self, q, in_proj, params, out_quant, out_proj, cache, position, tokens):
        return attention_prompt(q, in_proj, params, out_quant, out_proj, cache, position, tokens, self.eps, self.acc)


class AttentionPromptStages(_Reference):
    """An attention layer of a prompt pass as the reference chain forms it, kept stage by stage: the twin of a block that
    serves the whole layer in one call (``cudnn.GatedAttentionBlockFwd``).  The branch is the chain's; ``terms`` holds
    the gated attention output before its 8-bit cast and the codes of that cast, which the band of such a block is
    judged with beside the branch and the rows of the cache (``tie_out``: ``attention_block_extend``)."""

    entry = "torch_ref.attention_prompt with its stages"
    returns_chain = True  # the branch a call returns and the cache rows it leaves are the chain's, byte for byte: a held pass goes on with them
    kernels = PYTORCH_CHAIN_WITH_MULTIPLY
    state_args = (5,)
    terms = None

    def __call__(self, q, in_proj, params, out_quant, out_proj, cache, position, tokens):
        out, self.terms = attention_prompt_stages(q, in_proj, params, out_quant, out_proj, cache, position, tokens, self.eps, self.acc)
        return out

    def compared(self, out):
        return (out, self.terms.gated, self.terms.codes)
