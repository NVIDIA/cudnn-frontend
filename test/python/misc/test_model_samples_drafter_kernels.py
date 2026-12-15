# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the kernel rows of a checkpoint's drafter (``samples/models/model_samples``): the nine block calls of a
draft pass that the two checked stacks serve with cuDNN Frontend entries on compute capability 10.0 -- the norm pair in
front of the first multiply, the five multiplies with a scale per weight row and per row of the step, the two norm +
quantise calls and the gate.

* The twins of the three row-scaled entries and the judge of their bands (``norm_row_fp8``, ``gate_row_fp8``): the per-row
  rule under given scales against the quantiser of the format, the bracket of each twin, and every way a call can fail
  the judge, each planted and seen to fail with its own count.
* The adapters over stand-in entries that compute the entries' functions on the CPU: the row's form as the entry's own
  constructor arguments, the operands of every call (the two scale vectors of the multiply among them), buffers of the
  call's own, both row counts of a drafter's passes at the claim, the first use and the compile stage, and every decline.
  One pass of the drafter through the plan's blocks is then judged block by block through the tap of a run's checks.
* The kernel check of a pass whose first pass has more rows than the plan: the facts of the first pass at its own row
  count, and the launches that fail it.
* The plan of a session's drafter: one row per block for every pass, the chain where a kernel row does not serve the
  rows of the first pass.

No GPU, no weights beside seeded ones."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.L0]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
if str(MODELS) not in sys.path:
    sys.path.insert(0, str(MODELS))

BF16 = torch.bfloat16
HOST_READ = "Memcpy DtoH (Device -> Pageable)"
GATHER = "void at::native::(anonymous namespace)::indexSelectSmallIndex<BFloat16, int, unsigned int, 2, 2, -2>(at::cuda::detail::TensorInfo<...>)"
#: the four blocks of a pass with a kernel row, with the calls of a pass each has
ON_KERNELS = {"draft.pre_fc_norm": 1, "draft.projection": 5, "draft.norm_quantize": 2, "draft.gate_quantize": 1}


def _bytes(t) -> bytes:
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def _norm64(rows, weight, eps):
    """RMSNorm in fp64 on the bf16 operands, as a kernel that normalises in fp32 would leave it: the fp32 value, rounded
    ONCE to bf16."""
    import struct

    v = rows.double()
    eps32 = struct.unpack("<f", struct.pack("<f", eps))[0]
    return (v * (1.0 + weight.double()) / torch.sqrt(v.square().mean(-1, keepdim=True) + eps32)).float().to(BF16)


def _write(q, codes, scales):
    codes.view(torch.uint8).copy_(q.codes)
    scales.view(-1).copy_(q.scale)
    return codes, scales


class _StandIn:
    """What the stand-in entries share: every instance and every call is recorded, and the launch facts are stated."""

    built: list = []
    symbol = ""
    limit = 1024
    threads = 640

    def _made(self, **arguments):
        self.arguments, self.calls = arguments, []
        type(self).built.append(self)

    def compile(self, rows=None):
        self.calls.append(("compile", rows))

    def kernel_symbols_for(self, rows):
        return (f"cudnn_kernel_cutlass_frost_{self.symbol}_Cfg_0",)

    def launch_shape_for(self, rows):
        if rows > self.limit:
            raise NotImplementedError(f"this stand-in serves at most {self.limit} rows per call; got {rows}")
        return ((rows, 1, 1), (self.threads, 1, 1), 80)

    def form_for(self, rows):
        return {"PDL": bool(self.arguments["pdl"]), "PDL_RELEASE": bool(self.arguments["pdl_release"])}


class _Pair(_StandIn):
    built: list = []
    symbol = "norm_pair_quant"

    def __init__(self, device, hidden, eps, *, pdl=None, pdl_release=None):
        self._made(hidden=hidden, eps=eps, pdl=pdl, pdl_release=pdl_release)

    def __call__(self, a, b, weight_a, weight_b, codes=None, scales=None):
        from model_samples.weights import quantize_fp8_per_row

        self.calls.append(("launch", tuple(a.shape), codes, scales))
        eps = self.arguments["eps"]
        return _write(quantize_fp8_per_row(torch.cat((_norm64(a, weight_a, eps), _norm64(b, weight_b, eps)), dim=-1)), codes, scales)


class _Norm(_StandIn):
    built: list = []
    symbol = "add_rms_norm_quant"

    def __init__(self, device, hidden, eps, *, add, bf16, quant, store_residual=False, pdl=None, pdl_release=None):
        self._made(hidden=hidden, eps=eps, add=add, bf16=bf16, quant=quant, store_residual=store_residual, pdl=pdl, pdl_release=pdl_release)

    def kernel_symbols_for(self, rows):
        a = self.arguments
        return (f"cudnn_kernel_cutlass_frost_add_rms_norm_quant_h{a['hidden']}_{'add' if a['add'] else 'start'}_{a['quant']}_0",)

    def form_for(self, rows):
        a = self.arguments
        return dict(ADD=a["add"], STORE_RESIDUAL=a["store_residual"], BF16_OUT=a["bf16"], QUANT=a["quant"], **super().form_for(rows))

    def __call__(self, x, residual, weight, scale, out=None, codes=None, scales=None):
        """The exact sum of the two bf16 operands is what is normalised; the stream keeps its bf16 rounding (``add``), or
        starts from the operand (``store_residual``)."""
        from model_samples.weights import quantize_fp8_per_row

        self.calls.append(("launch", tuple(x.shape), residual, scale, out, codes, scales))
        a = self.arguments
        summed = x.double()
        if a["add"]:
            summed = residual.double() + x.double()
            residual.copy_((residual.float() + x.float()).to(BF16))  # in place, as the kernel does
        elif a["store_residual"]:
            residual.copy_(x)
        _write(quantize_fp8_per_row(_norm64(summed, weight, a["eps"])), codes, scales)
        return out, codes, scales


class _Gate(_StandIn):
    built: list = []
    symbol = "attention_gate_row_quant"
    limit = 160

    def __init__(self, device, width, *, pdl=None, pdl_release=None):
        self._made(width=width, pdl=pdl, pdl_release=pdl_release)

    def __call__(self, attn, gate, codes=None, scales=None):
        from model_samples.weights import quantize_fp8_per_row

        self.calls.append(("launch", tuple(attn.shape), codes, scales))
        return _write(quantize_fp8_per_row((attn.double() * torch.sigmoid(gate.double())).float().to(BF16)), codes, scales)


class _Multiply(_StandIn):
    built: list = []
    symbol = "fp8_projection_decode"
    limit = 32
    threads = 256

    def __init__(self, device, geometry=None, split_k=None, form=None, pdl=None, pdl_release=None, scale_form=None):
        if scale_form == "per_channel_row" and not form.HOLD_TMEM:
            raise ValueError("this stand-in takes the per-channel-row scale form with the late tensor-memory release only")
        self._made(geometry=geometry, split_k=split_k, form=form, pdl=pdl, pdl_release=pdl_release, scale_form=scale_form)

    def kernel_symbols_for(self, rows):
        g = self.arguments["geometry"]
        return (f"cudnn_kernel_cutlass_frost_fp8_projection_decode_n{g.OUT_FEATURES}_k{g.IN_FEATURES}_s{self.arguments['split_k']}_r{rows}_v1_0",)

    def launch_shape_for(self, rows):
        if rows > self.limit:
            raise NotImplementedError(f"this stand-in serves at most {self.limit} rows per call; got {rows}")
        g, form = self.arguments["geometry"], self.arguments["form"]
        return ((g.OUT_FEATURES // form.MMA_M, self.arguments["split_k"], 1), (self.threads, 1, 1), 4096)

    def form_for(self, rows):
        a = self.arguments
        form = {name: getattr(a["form"], name) for name in ("MMA_M", "STAGES", "TMEM_COLS", "PREWAIT_WEIGHTS", "HOLD_TMEM")}
        geometry = {"OUT_FEATURES": a["geometry"].OUT_FEATURES, "IN_FEATURES": a["geometry"].IN_FEATURES}
        return {**form, "GEOM": geometry, "SPLIT_K": a["split_k"], "SCALE_FORM": a["scale_form"] or "per_tensor", **super().form_for(rows)}

    def __call__(self, weight, activation, scale, out):
        self.calls.append(("launch", tuple(activation.shape), scale))
        sums = (activation.to(torch.float64) @ weight.to(torch.float64).T).float()  # the code values of both, an fp32 sum
        if isinstance(scale, tuple):  # one scale per weight row, one per row of the step: the fp32 product, then the fp32 product with the sum
            weight_scale, activation_scale = scale
            sums = sums * (weight_scale.reshape(1, -1) * activation_scale.reshape(-1, 1)[: sums.shape[0]])
        else:
            sums = sums * scale
        out.copy_(sums.to(BF16))
        return out


def _stand_ins(monkeypatch):
    """The four entries of the drafter's kernel rows replaced by stand-ins that compute their functions on the CPU, the
    process's entries emptied, and the geometry of the multiply read as the stand-in reads it."""
    import cudnn

    from model_samples.providers import fe

    for name, entry in (
        ("NormPairQuantDecode", _Pair),
        ("AddNormQuantDecode", _Norm),
        ("AttentionGateRowQuantDecode", _Gate),
        ("Fp8ProjectionDecode", _Multiply),
    ):
        entry.built = []
        monkeypatch.setattr(cudnn, name, entry, raising=False)
    monkeypatch.setattr(fe, "_ENTRIES", {})
    monkeypatch.setattr(fe.EntryBlock, "first_use_devices", ("cpu",))
    return {"pair": _Pair, "norm": _Norm, "gate": _Gate, "multiply": _Multiply}


def _drafter(seed: int = 7):
    """The seeded drafter of the reduced model -- the published widths, which the kernel rows serve -- loaded on the CPU."""
    from model_samples import Checkpoint
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    drafter = QwenDenseDrafter.seeded(QwenDense.reduced(), seed=seed)
    return drafter, drafter.load(Checkpoint.synthetic(drafter, seed=seed), "cpu")


def _plan(drafter, stack: str = "native", tokens: int = 1, total_bytes: int = 0, **options):
    from model_samples.blocks import DeviceFacts, plan

    facts = DeviceFacts((10, 0), "stated device", 148, total_bytes, total_bytes)
    options = {"device": "cpu", "check_kernels": True, **options}
    return plan(drafter.provider_table, drafter.regimes, facts, 1, tokens, stack, model=drafter, options=options, source=drafter.table_source)


def _rows(drafter, rows: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    hidden = (torch.randn((rows, drafter.geometry.hidden), generator=generator) * 1.5).to(BF16)
    return hidden, torch.randint(0, drafter.geometry.vocab, (rows,), generator=generator, dtype=torch.int32)


# ------------------------------------------------------------------------------------------------- the twins and the judge
def test_the_per_row_rule_under_given_scales_and_the_twins_of_the_row_scaled_entries():
    """The two halves of the per-row 8-bit rule as the judge applies them -- the scale of a row maximum, the codes under a
    GIVEN scale -- are the quantiser of the format when the scale is the row's own; a result is compared with its row
    scales behind its codes; and each twin keeps the bracket its band is judged with: the two norms side by side, the
    embedding half first, and the gate as a product in fp64 with the margin of the entry's contract."""
    from model_samples.providers import ROW_QUANT, Quant, torch_ref
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter
    from model_samples.weights import ScaledTensor, quantize_fp8_per_row

    generator = torch.Generator().manual_seed(3)
    x = (torch.randn((6, 512), generator=generator) * torch.tensor([[1e-4], [0.02], [1.0], [30.0], [0.0], [448.0]])).to(BF16)
    q = quantize_fp8_per_row(x)
    scale = torch_ref.fp8_row_scale(x.float().abs().amax(dim=1))
    assert _bytes(scale) == _bytes(q.scale) and _bytes(torch_ref.fp8_row_codes(x, scale)) == _bytes(q.codes), "the rule, in its two halves"
    assert scale[4].item() == pytest.approx(1.0 / (448 * 512)) and scale[0] == scale[4], "a row of zeros and a row below the floor have the floor scale"
    doubled = torch_ref.fp8_row_codes(x, scale * 2.0)
    assert _bytes(doubled) != _bytes(q.codes), "under another scale the codes are others: the scale handed over decides"
    # what a check compares: the row scales behind the codes; a static scale, a plain tensor and a tuple without one as they are
    plain, static = torch.zeros(2), ScaledTensor(q.codes, 0.5)
    assert torch_ref.with_row_scales(plain) is plain and torch_ref.with_row_scales(static) is static
    kept = torch_ref.with_row_scales((q, None, plain))
    assert kept[0] is q.codes and kept[1] is q.scale and kept[2:] == (None, plain) and torch_ref.with_row_scales(q) == (q.codes, q.scale)

    drafter = QwenDenseDrafter.seeded(QwenDense.reduced())
    row = drafter.provider_table["draft.pre_fc_norm"][-1]
    eps, width = drafter.norm_eps, 256
    embedding = (torch.randn((5, width), generator=generator) * 0.05).to(BF16)
    hidden = (torch.randn((5, width), generator=generator) * 3.0).to(BF16)
    weight_embedding = (torch.randn(width, generator=generator) * 0.02).to(BF16)
    weight_hidden = (torch.randn(width, generator=generator) * 0.02 + 2.0).to(BF16)
    pair = torch_ref.PreFcNormQuantizeBracket(row, drafter, None, {})
    out = pair(embedding, hidden, weight_embedding, weight_hidden, ROW_QUANT)
    nearest, other, margin = pair.bracket
    assert pair.outputs == ("codes", "scales") and tuple(nearest.shape) == (5, 2 * width) and nearest.dtype == other.dtype == BF16
    first = torch_ref.norm_bracket(embedding, None, weight_embedding, eps)[1]
    second = torch_ref.norm_bracket(hidden, None, weight_hidden, eps)[1]
    assert _bytes(nearest[:, :width]) == _bytes(first) and _bytes(nearest[:, width:]) == _bytes(second), "the embedding half first, each with its weight"
    assert _bytes(out.codes) == _bytes(quantize_fp8_per_row(nearest).codes) and pair.compared(out) == (out.codes, out.scale)
    chain = torch_ref.pre_fc_norm_quantize(embedding, hidden, weight_embedding, weight_hidden, ROW_QUANT, eps, torch.float64)
    assert (out.codes == chain.codes).float().mean() > 0.999, "the reference chain is the same function: its codes are the twin's but on rare elements"
    assert bool((margin > 0).all()) and bool(torch.isfinite(nearest.float()).all())
    with pytest.raises(ValueError, match="one scale formed from the row"):
        pair(embedding, hidden, weight_embedding, weight_hidden, Quant("fp8", 0.5))

    # the gate: the stated element of the reference chain's test (0.19921875 with one rounding), the margin 2 (|g| + 5), the
    # exact zero from a gate of -89 down, and the wider margin where the sigmoid is an fp32 subnormal
    gate_row = drafter.provider_table["draft.gate_quantize"][-1]
    twin = torch_ref.GateRowQuantizeBracket(gate_row, drafter, None, {})
    o = torch.tensor([[1.2109375, -3.0, 2.0, -2.0, 5.0, 7.0]], dtype=BF16)
    gate = torch.tensor([[-1.625, 0.0, -89.0, -120.0, -88.0, 17.0]], dtype=BF16)
    out = twin(o, gate, ROW_QUANT)
    nearest, other, margin = twin.bracket
    assert nearest[0, 0].item() == 0.19921875 and nearest[0, 1].item() == -1.5 and nearest[0, 5].item() == 7.0
    assert twin.limit[0, :2].tolist() == [2.0 * (1.625 + 5.0), 10.0] and twin.limit[0, 5].item() == 2.0 * (17.0 + 5.0)
    zeros = nearest[0, 2:4].float()
    assert zeros.tolist() == [0.0, 0.0] and torch.signbit(zeros).tolist() == [False, True], "exactly the zero of attn's sign"
    assert margin[0, 2:4].tolist() == [float("inf")] * 2, "nothing is left to a margin there"
    assert twin.limit[0, 4].item() > 2.0 * (88.0 + 5.0) and nearest[0, 4].float().item() > 0.0, "the subnormal sigmoid: a wider margin, no zero"
    assert out.scale.tolist() == torch_ref.fp8_row_scale(nearest.float().abs().amax(dim=1)).tolist() and twin.compared(out) == (out.codes, out.scale)
    with pytest.raises(ValueError, match="a scale formed from the row"):
        twin(o, gate, None)

    # the norm's twin in the per-row form: codes and row scales of the nearest values, then the residual stream
    norm_row = drafter.provider_table["draft.norm_quantize"][-1]
    norm = torch_ref.AddNormQuantizeBracket(norm_row, drafter, None, {})
    norm.forms = {"mlp": {"ADD": True, "BF16_OUT": False, "QUANT": "e4m3_row"}}
    branch, residual = hidden, (torch.randn((5, width), generator=generator)).to(BF16)
    result = norm(branch, residual, weight_hidden, ROW_QUANT, "mlp")
    assert norm.outputs == ("codes", "scales", "residual") and result[1] is None
    compared = norm.compared(result)
    assert compared[0] is result[0].codes and compared[1] is result[0].scale and tuple(compared[1].shape) == (5,)
    assert _bytes(result[2]) == _bytes((residual.float() + branch.float()).to(BF16))


def test_the_judge_of_a_row_scaled_entry_and_every_way_a_call_fails_it():
    """The judge of the bands ``norm_row_fp8`` and ``gate_row_fp8`` on a constructed bracket: a row's scale is the rule's
    scale of a row maximum the bracket admits, and under the kernel's own scale every code is that of the nearest value,
    or of the other one inside the margin.  Each defect is planted alone and fails with its own count: a scale no admitted
    maximum gives, a code of neither value, the other value's code beyond the margin, a residual stream that differs,
    another set of outputs, a twin without a bracket."""
    from model_samples import tie_out
    from model_samples.providers import torch_ref

    def twin(margins, limit=None, outputs=("codes", "scales")):
        # scale 1: the row maximum is 448.  Element 1 sits between two codes: 1.0546875 has the code of 1.0, 1.0703125 that of 1.125
        nearest = torch.tensor([[448.0, 1.0546875, 0.5], [448.0, 1.0546875, 0.5]], dtype=BF16)
        other = torch.tensor([[448.0, 1.0703125, 0.5], [448.0, 1.0703125, 0.5]], dtype=BF16)
        margin = torch.tensor([[float("inf"), margins[0], float("inf")], [float("inf"), margins[1], float("inf")]], dtype=torch.float64)
        return SimpleNamespace(bracket=(nearest, other, margin), outputs=outputs, **({} if limit is None else {"limit": limit}))

    def judged(band, of, codes, scales, more=(), ref_more=()):
        stats = tie_out.BlockStats(band)
        nearest = of.bracket[0]
        ref = (torch_ref.fp8_row_codes(nearest, torch.ones(2)), torch.ones(2), *ref_more)
        tie_out.BlockTap._judge(stats, (codes, scales, *more), ref, [], [], 0, of)
        return stats

    one = torch.ones(2, dtype=torch.float32)
    beyond = twin((50.0, 50.0))
    nearest, other, _ = beyond.bracket
    of_nearest, of_other = torch_ref.fp8_row_codes(nearest, one), torch_ref.fp8_row_codes(other, one)
    assert of_nearest[0, 1] != of_other[0, 1] and bool((of_nearest[:, (0, 2)] == of_other[:, (0, 2)]).all()), "one element whose two values have two codes"
    for band in tie_out.ROW_SCALED_BANDS:
        good = judged(band, beyond, of_nearest, one)
        assert good.ok and (good.blocks, good.blocks_equal, good.total_bytes, good.equal_bytes, good.outside, good.off_nearest) == (2, 2, 6, 6, 0, 0)
        assert "2 row scales, 0 of them not that of the nearest values; 6 codes, 0 of them not those of the nearest value" in good.line()
        assert band in tie_out.BANDS and "the nearest one wherever" in tie_out.BANDS[band]
    # the other value's code: beyond the margin it fails, inside it is the kernel's to choose (norm: 20 fp32 units)
    mixed = of_nearest.clone()
    mixed[0, 1] = of_other[0, 1]
    off = judged("norm_row_fp8", beyond, mixed, one)
    assert not off.ok and (off.off_nearest, off.outside, off.equal_bytes) == (1, 0, 5) and "1 off the nearest value beyond the margin" in off.line()
    inside = judged("norm_row_fp8", twin((20.0, 50.0)), mixed, one)
    assert inside.ok and (inside.off_nearest, inside.outside, inside.equal_bytes) == (0, 0, 5), "at the margin the value may lie on either side"
    assert not judged("norm_row_fp8", twin((20.5, 50.0)), mixed, one).ok, "the norm's margin is 20 fp32 units and no more"
    # the gate's margin is the twin's, per element: the same call holds under a limit above the distance and fails under one below it
    wide = torch.tensor([[0.0, 60.0, 0.0], [0.0, 60.0, 0.0]], dtype=torch.float64)
    assert judged("gate_row_fp8", twin((50.0, 50.0), limit=wide), mixed, one).ok
    assert not judged("gate_row_fp8", twin((50.0, 50.0), limit=wide - 20.0), mixed, one).ok
    # a code of neither value
    neither = of_nearest.clone()
    neither[1, 2] += 2
    wrong = judged("norm_row_fp8", beyond, neither, one)
    assert not wrong.ok and (wrong.outside, wrong.off_nearest) == (1, 0) and "1 outside" in wrong.line()
    # a scale no admitted row maximum gives: the next fp32 value, and the scale of another row
    bumped = torch.nextafter(one, torch.tensor(2.0))
    scaled = judged("norm_row_fp8", beyond, torch_ref.fp8_row_codes(nearest, bumped), bumped)
    assert not scaled.ok and scaled.outside >= 2 and scaled.blocks_equal == 0
    # ... but where the element that holds the maximum is inside its margin, the scale of either maximum is admitted
    top = twin((50.0, 50.0))
    top.bracket[1][0, 0] = 446.0  # the other value of the row's largest element (constructed: the judge reads the two values as given)
    top.bracket[2][0, 0] = 5.0
    smaller = torch_ref.fp8_row_scale(torch.tensor([446.0, 448.0]))
    assert (
        smaller[0] < 1.0
        and judged("norm_row_fp8", top, torch_ref.fp8_row_codes(torch.where(top.bracket[2] <= 20.0, top.bracket[1], top.bracket[0]), smaller), smaller).ok
    )
    top.bracket[2][0, 0] = 50.0  # the same scale with that element beyond its margin: no admitted maximum gives it
    assert not judged("norm_row_fp8", top, torch_ref.fp8_row_codes(top.bracket[0], smaller), smaller).ok
    # the residual stream of a call that updates it: byte for byte
    stream = torch.ones((2, 3), dtype=BF16)
    with_stream = twin((50.0, 50.0), outputs=("codes", "scales", "residual"))
    assert judged("norm_row_fp8", with_stream, of_nearest, one, (stream,), (stream.clone(),)).ok
    differs = judged("norm_row_fp8", with_stream, of_nearest, one, (stream,), (stream * 2,))
    assert not differs.ok and not differs.state_equal and differs.line().startswith("residual stream DIFFERS; ")
    # non-finite codes and scales, other outputs than the twin names, a twin that keeps no bracket
    nan = of_nearest.clone()
    nan[0, 2] = 0x7F
    assert not judged("norm_row_fp8", beyond, nan, one).finite and not judged("norm_row_fp8", beyond, of_nearest, one * float("inf")).finite
    short = tie_out.BlockStats("norm_row_fp8")
    tie_out.BlockTap._judge(short, (of_nearest,), (of_nearest, one), [], [], 0, beyond)
    assert not short.ok and short.outside == 1
    with pytest.raises(ValueError, match="the band gate_row_fp8 is judged against the block at the kernel's rounding points"):
        tie_out.BlockTap._judge(tie_out.BlockStats("gate_row_fp8"), (of_nearest, one), (of_nearest, one), [], [], 0, SimpleNamespace())


# ------------------------------------------------------------------------------------------------- the adapters
def test_the_band_of_the_drafters_multiply_judges_every_row_as_a_call_of_its_own():
    """The drafter's multiply reads a scale per row of the step, so each of its rows is judged at its own size
    (``bf16_rounding_row``): the unit of a distance is not taken below 2**-8 of the ROW's largest value, where
    ``bf16_rounding`` takes that floor from the largest value of the whole call.  A call of two rows, one 65,536 times
    smaller than the other: the small row written as zeros is under one unit of the call's floor from its reference --
    inside ``bf16_rounding`` -- and more than a hundred units of its own, exactly as when it is judged as a call of its
    own; the row's band fails it.  One unit off is inside both, two units in the small row inside the call's floor
    alone.  At one row the two bands are one judgement, and a value that is not finite fails either."""
    from model_samples import tie_out

    generator = torch.Generator().manual_seed(11)
    large = (torch.randn((1, 512), generator=generator) * 40.0).to(BF16)
    small = (large.float() * 2.0**-16).to(BF16)  # a power of two: the same row, 65,536 times smaller
    ref = torch.cat((large, small))

    def judged(band, out, reference=ref):
        stats = tie_out.BlockStats(band)
        tie_out.BlockTap._judge(stats, (out,), (reference,), [], [])
        return stats

    for band in ("bf16_rounding", "bf16_rounding_row"):
        assert judged(band, ref.clone()).ok and judged(band, ref.clone()).worst_units == 0.0 and "bf16 rounding" in tie_out.BANDS[band]
    assert "row" in tie_out.BANDS["bf16_rounding_row"] and "row" not in tie_out.BANDS["bf16_rounding"]
    zeroed = torch.cat((large, torch.zeros_like(small)))
    by_call, by_row, alone = judged("bf16_rounding", zeroed), judged("bf16_rounding_row", zeroed), judged("bf16_rounding", zeroed[1:], ref[1:])
    assert by_call.ok and 0.5 <= by_call.worst_units < 1.0, "one floor for the call: a row of zeros is inside the band"
    assert not by_row.ok and by_row.worst_units > 100.0 and "largest distance" in by_row.line()
    assert not alone.ok and alone.worst_units == by_row.worst_units, "the row as a call of its own: the same distance"
    # the largest element of the small row one bf16 unit off, then two: the second is outside the row's band and inside the call's floor
    at = int(small.abs().argmax())
    unit = 2.0 ** (torch.frexp(small.float().abs()[0, at]).exponent.item() - 8)
    one_off, two_off = ref.clone(), ref.clone()
    one_off[1, at], two_off[1, at] = small[0, at].float() + unit, small[0, at].float() + 2 * unit
    assert judged("bf16_rounding_row", one_off).ok and judged("bf16_rounding_row", one_off).worst_units == 1.0
    assert not judged("bf16_rounding_row", two_off).ok and judged("bf16_rounding_row", two_off).worst_units == 2.0 and judged("bf16_rounding", two_off).ok
    # the large row is judged as it was: a defect there fails both bands
    wrong = ref.clone()
    wrong[0, int(large.abs().argmax())] *= 1.5
    assert not judged("bf16_rounding", wrong).ok and not judged("bf16_rounding_row", wrong).ok
    # one row: one judgement; a value that is not finite fails
    for out in (one_off[1:], two_off[1:], zeroed[1:]):
        assert judged("bf16_rounding", out, ref[1:]).worst_units == judged("bf16_rounding_row", out, ref[1:]).worst_units
    nan = ref.clone()
    nan[1, 3] = float("nan")
    assert not judged("bf16_rounding_row", nan).ok and not judged("bf16_rounding_row", nan).finite
    assert torch.equal(tie_out.bf16_units(wrong, ref, by_row=True)[:1], tie_out.bf16_units(wrong[:1], ref[:1])), "row 0 is judged as a call of its own"


def test_the_drafters_kernel_rows_over_stand_in_entries(monkeypatch):
    """The four adapters of the drafter's kernel rows over stand-in entries: each row's form reaches the constructor as the
    entry's own arguments, one entry instance per form and call site; a call hands the entry the operands of the step and
    buffers of its own, and the multiply the two scale vectors as the device holds them -- the weight's and the operand's,
    in that order; the claim, the first use and the compile stage ask for both row counts of a drafter's passes; the call
    log reads the instance that served.  Every decline is a sentence of its own."""
    from model_samples import census
    from model_samples.providers import ROW_QUANT, Quant, fe, torch_ref
    from model_samples.qwen_dense import configs
    from model_samples.weights import Dequantized, ScaledTensor, quantize_fp8, quantize_fp8_per_row

    entries = _stand_ins(monkeypatch)
    drafter, weights = _drafter()
    plan = _plan(drafter, total_bytes=1 << 30, pass_tokens=4)  # a device with memory: the claim is asked, at both row counts
    assert {name: type(plan[name]).__name__ for name in ON_KERNELS} == {
        "draft.pre_fc_norm": "NormPairQuantDecodeBlock",
        "draft.projection": "Fp8ProjectionDecodeBlock",
        "draft.norm_quantize": "AddNormQuantDecodeBlock",
        "draft.gate_quantize": "AttentionGateRowQuantDecodeBlock",
    }
    assert all(plan[name]._run_rows(1, 1) == (1, 4) for name in ON_KERNELS), "one row per sequence, and the first pass behind a verify step"
    assert _plan(drafter)["draft.projection"]._run_rows(1, 1) == (1,) and _plan(drafter, pass_tokens=1)["draft.projection"]._run_rows(2, 3) == (2, 6)
    # the forms, as the entries' own arguments: one instance per form and site, built once
    multiply = plan["draft.projection"]
    assert len(entries["multiply"].built) == 5 and len(entries["norm"].built) == 2 and len(entries["pair"].built) == len(entries["gate"].built) == 1
    by_site = {site: multiply._build("cpu", site) for site in ("fc", "qkv", "o", "gate_up", "down")}
    assert len(entries["multiply"].built) == 5, "asked again, the same instances"
    stated = {site: entry.arguments for site, entry in by_site.items()}
    assert all(a["scale_form"] == "per_channel_row" and a["pdl"] is False and a["pdl_release"] is False for a in stated.values())
    # ... field by field what the row states for the site (the row's own values are pinned where the table is held: test_model_samples_plan.py)
    fields = ("OUT_FEATURES", "IN_FEATURES", "SPLIT_K", "MMA_M", "STAGES")
    assert {site: (a["geometry"].OUT_FEATURES, a["geometry"].IN_FEATURES, a["split_k"], a["form"].MMA_M, a["form"].STAGES) for site, a in stated.items()} == {
        site: tuple(dict(form)[name] for name in fields) for site, form in configs.DRAFT_PROJECTION_FORMS
    }
    assert all(a["form"].HOLD_TMEM is True and a["form"].TMEM_COLS == 32 and a["form"].PREWAIT_WEIGHTS is True for a in stated.values())
    norms = {site: plan["draft.norm_quantize"]._build("cpu", site).arguments for site in ("input", "mlp")}
    assert norms["input"] == dict(hidden=5120, eps=1e-6, add=False, bf16=False, quant="e4m3_row", store_residual=True, pdl=False, pdl_release=False)
    assert norms["mlp"] == dict(hidden=5120, eps=1e-6, add=True, bf16=False, quant="e4m3_row", store_residual=False, pdl=False, pdl_release=False)
    assert entries["pair"].built[0].arguments == dict(hidden=5120, eps=1e-6, pdl=False, pdl_release=False)
    assert entries["gate"].built[0].arguments == dict(width=6144, pdl=False, pdl_release=False)
    # the launch facts at both row counts: a row-wise kernel's grid is its rows, the multiply's symbol carries them
    assert plan["draft.pre_fc_norm"].launch_facts(4).shape == ((4, 1, 1), (640, 1, 1), 80) and plan["draft.gate_quantize"].launch_facts(1).shape[0] == (1, 1, 1)
    assert multiply.launch_facts(1, "qkv").symbols != multiply.launch_facts(4, "qkv").symbols and multiply.launch_facts(4, "qkv").shape[0] == (112, 1, 1)
    assert multiply.launch_facts(1, "fc").form["SCALE_FORM"] == "per_channel_row" and multiply.launch_facts(1, "fc").form["OUT_FEATURES"] == 5120
    assert [(kernel.id, kernel.relation, kernel.launches, kernel.shape) for name in ON_KERNELS for kernel in plan[name].kernels] == [
        ("norm_pair_quant", "exact", 1, "entry"),
        ("fp8_projection", "exact", 1, "entry"),
        ("add_norm_quant", "exact", 1, "entry"),
        ("gate_row_quant", "exact", 1, "entry"),
    ]
    for name, site in (("draft.pre_fc_norm", ""), ("draft.projection", "fc"), ("draft.norm_quantize", "mlp"), ("draft.gate_quantize", "")):
        launch = census.Launch(plan[name].launch_facts(1, site).symbols[0], "kernel", 0.0, 1.0)
        assert census.canonical(launch) == plan[name].kernels[0].id, f"{name}: the entry's symbol is a kernel of its own family"

    # the first use and the compile stage: both row counts of the passes, the multiply's kernel once per count and site
    plan.first_use()
    assert all(entry.calls == [("compile", 1), ("compile", 4)] for entry in entries["multiply"].built), "the row count is part of that kernel"
    assert entries["pair"].built[0].calls == entries["gate"].built[0].calls == [("compile", None)] and all(
        e.calls == [("compile", None)] for e in entries["norm"].built
    )
    for name in ON_KERNELS:
        plan[name].compile(1, 1)
    shapes = [call[1] for call in entries["multiply"].built[1].calls if call[0] == "launch"]
    assert shapes == [(1, 5120), (4, 5120)] and [call[1] for call in entries["pair"].built[0].calls if call[0] == "launch"] == [(1, 5120), (4, 5120)]
    scratch = [call[2] for call in entries["multiply"].built[1].calls if call[0] == "launch"]
    assert all(isinstance(pair, tuple) and tuple(pair[0].shape) == (14336,) and pair[0].dtype == torch.float32 for pair in scratch), "a scale per weight row"
    assert [tuple(pair[1].shape) for pair in scratch] == [(1,), (4,)], "... and one per row of the step"
    assert [call[1] for call in entries["gate"].built[0].calls if call[0] == "launch"] == [(1, 6144), (4, 6144)]
    assert all([call[1] for call in entry.calls if call[0] == "launch"] == [(1, 5120), (4, 5120)] for entry in entries["norm"].built)

    # a call of each: the operands of the step, buffers of the call's own, a scale per row back
    hidden, ids = _rows(drafter, 3, seed=11)
    embedded = weights.embedding.index_select(0, ids)
    pair = plan["draft.pre_fc_norm"]
    q = pair(embedded, hidden, weights.pre_fc_norm_embedding, weights.pre_fc_norm_hidden, ROW_QUANT)
    again = pair(embedded, hidden, weights.pre_fc_norm_embedding, weights.pre_fc_norm_hidden, ROW_QUANT)
    assert isinstance(q, ScaledTensor) and q.codes.dtype == torch.uint8 and tuple(q.codes.shape) == (3, 10240) and tuple(q.scale.shape) == (3,)
    assert (
        q.scale.dtype == torch.float32 and q.codes.data_ptr() != again.codes.data_ptr() and q.scale.data_ptr() != again.scale.data_ptr()
    ), "never the entry's one buffer"
    launch = entries["pair"].built[0].calls[-1]
    assert (
        launch[2].dtype == torch.float8_e4m3fn
        and tuple(launch[3].shape) == (3, 1)
        and pair.serving() == ("cudnn.NormPairQuantDecode #1", (("PDL", False), ("PDL_RELEASE", False)))
    )
    want = quantize_fp8_per_row(torch.cat((_norm64(embedded, weights.pre_fc_norm_embedding, 1e-6), _norm64(hidden, weights.pre_fc_norm_hidden, 1e-6)), dim=-1))
    assert _bytes(q.codes) == _bytes(want.codes) and _bytes(q.scale) == _bytes(want.scale), "the embedding half first, each with its own weight"
    assert pair.compared(q) == (q.codes, q.scale) and isinstance(pair.twin(SimpleNamespace(row=None)), torch_ref.PreFcNormQuantizeBracket)

    stream = multiply(q, weights.copies["fc"], "fc")
    fc = by_site["fc"].calls[-1]
    held = weights.copies["fc"].stored
    assert (
        fc[2][0] is held.scale and fc[2][1] is q.scale
    ), "the weight's scale per row as the loader holds it, then the operand's as the block in front wrote it"
    assert stream.dtype == BF16 and tuple(stream.shape) == (3, 5120) and multiply.serving()[0] == "cudnn.Fp8ProjectionDecode #1"
    assert dict(multiply.serving()[1])["SCALE_FORM"] == "per_channel_row" and dict(multiply.serving()[1])["IN_FEATURES"] == 10240
    reference = torch_ref.linear(q, weights.copies["fc"], torch.float64)
    assert float((stream.float() - reference.float()).abs().max()) <= float(
        torch_ref.bf16_unit(reference).max()
    ), "the multiply, within a bf16 unit of the chain"
    assert multiply.twin("the reference block") == "the reference block", "its twin is the reference multiply itself"

    norm = plan["draft.norm_quantize"]
    q2, normed, residual = norm(stream, None, weights.input_norm, ROW_QUANT, "input")
    assert normed is None and residual is not stream and _bytes(residual) == _bytes(stream), "the stream starts from the rows: a tensor of this call's own"
    assert isinstance(q2.scale, torch.Tensor) and tuple(q2.scale.shape) == (3,) and tuple(q2.codes.shape) == (3, 5120)
    started = entries["norm"].built[0].calls[-1]
    assert started[3] is None and tuple(started[6].shape) == (3, 1) and started[4] is None, "no scale is handed over; no bf16 rows are written"
    branch = (torch.randn((3, 5120), generator=torch.Generator().manual_seed(2)) * 0.5).to(BF16)
    before = residual.clone()
    q3, _, same = norm(branch, residual, weights.post_norm, ROW_QUANT, "mlp")
    assert same is residual and _bytes(residual) == _bytes((before.float() + branch.float()).to(BF16)), "the stream is updated in place"
    assert dict(norm.serving()[1])["QUANT"] == "e4m3_row" and dict(norm.serving()[1])["ADD"] is True
    assert norm.compared((q3, None, residual)) == (q3.codes, q3.scale, None, residual)

    gate = plan["draft.gate_quantize"]
    attended = (torch.randn((3, 6144), generator=torch.Generator().manual_seed(4)) * 2.0).to(BF16)
    gates = (torch.randn((3, 6144), generator=torch.Generator().manual_seed(5)) * 3.0).to(BF16)
    q4 = gate(attended, gates, ROW_QUANT)
    assert _bytes(q4.codes) == _bytes(quantize_fp8_per_row((attended.double() * torch.sigmoid(gates.double())).float().to(BF16)).codes)
    assert gate.serving() == ("cudnn.AttentionGateRowQuantDecode #1", (("PDL", False), ("PDL_RELEASE", False)))
    assert isinstance(gate.twin(SimpleNamespace(row=None)), torch_ref.GateRowQuantizeBracket)

    # the declines of a call, each by name
    static = quantize_fp8(hidden, 0.25)
    with pytest.raises(ValueError, match=r"its form is SCALE_FORM 'per_channel_row'.*the operand of this call has no scale per row"):
        multiply(static, weights.copies["qkv"], "qkv")
    one_scale = Dequantized(None, 0.5, ScaledTensor(held.codes, 0.5))
    with pytest.raises(ValueError, match="the weight of this call has no scale per row"):
        multiply(q, one_scale, "fc")
    with pytest.raises(
        ValueError, match="cudnn.NormPairQuantDecode writes 8-bit codes with one scale per row, formed from the row; this block is asked for 'fp8'"
    ):
        pair(embedded, hidden, weights.pre_fc_norm_embedding, weights.pre_fc_norm_hidden, Quant("fp8", 0.5))
    with pytest.raises(ValueError, match="cudnn.AttentionGateRowQuantDecode writes 8-bit codes with one scale per row.*no quantised operand"):
        gate(attended, gates, None)
    with pytest.raises(ValueError, match="its form at input writes e4m3_row codes; the step asks for a fp8 operand there"):
        norm(stream, None, weights.input_norm, Quant("fp8", 0.5), "input")
    # the per-tensor form of the multiply is not handed a row-scaled operand either: the model's row, on its own entry
    from model_samples.qwen_dense import QwenDense, configs

    model_row = configs.PROVIDERS["projection.fp8.in"][0]
    per_tensor = fe.Fp8ProjectionDecodeBlock(model_row, QwenDense.reduced(), plan.facts, {"device": "cpu"})
    with pytest.raises(ValueError, match="cudnn.Fp8ProjectionDecode multiplies static 8-bit codes; this block is handed one scale per row"):
        per_tensor(q, one_scale, "full_attention.qkv")
    # a form the adapter cannot pass, and an entry that declines a row count the row claims: wrong tables
    bad = replace(plan.rows["draft.gate_quantize"], form=(("THREADS", 128),))
    with pytest.raises(ValueError, match="provider row fe.attention_gate_row_quant_decode: its form names THREADS; this adapter passes PDL, PDL_RELEASE"):
        fe.AttentionGateRowQuantDecodeBlock(bad, drafter, plan.facts, {"device": "cpu"}).check_support(1, 1)
    monkeypatch.setattr(_Gate, "limit", 3)
    with pytest.raises(
        ValueError, match=r"the row of fe.attention_gate_row_quant_decode claims this run \(4 rows.*declines it: this stand-in serves at most 3 rows"
    ):
        fe.AttentionGateRowQuantDecodeBlock(plan.rows["draft.gate_quantize"], drafter, plan.facts, {"device": "cpu", "pass_tokens": 4}).check_support(1, 1)
    # the merge rule is not asked of a per-channel-row row: it reads the scale of every weight row
    fe.Fp8ProjectionDecodeBlock(plan.rows["draft.projection"], drafter, plan.facts, {"device": "cpu", "merge_rule": "per_row"}).check_support(1, 1)


def test_a_pass_of_the_drafter_on_its_kernel_rows_is_judged_block_by_block(monkeypatch):
    """One pass of the drafter through the plan of the stack ``native`` -- nine calls on the stand-in entries, nine on their
    chains -- under the tap of a run's checks, against the drafter's plan on the reference stack: every kernel block is
    judged against its twin inside its band, at one row and at the rows of a first pass; the chains are not judged.  A
    stand-in that rounds twice, one that exchanges the two scale vectors and one that forms the scale from the wrong
    half each fail the block they are in, and no other."""
    from model_samples import tie_out

    _stand_ins(monkeypatch)
    drafter, weights = _drafter()
    plan, reference = _plan(drafter, pass_tokens=3), _plan(drafter, "reference")

    def judged(rows: int, position: int = 0):
        tap = tie_out.BlockTap(plan, reference)
        cache = drafter.state(1, 8, "cpu")
        hidden, ids = _rows(drafter, rows, seed=20 + rows)
        out = drafter.body(lambda name, index, *operands: tap(name, index, plan[name], operands), weights, cache, hidden, ids, position)
        return tap, out

    for rows in (1, 3):
        tap, out = judged(rows)
        assert set(tap.stats) == set(ON_KERNELS) and tap.calls == 15, "the four blocks on entries are judged; a chain is its own reference"
        assert {name: stats.calls for name, stats in tap.stats.items()} == ON_KERNELS
        assert {name: stats.band for name, stats in tap.stats.items()} == {
            "draft.pre_fc_norm": "norm_row_fp8",
            "draft.projection": "bf16_rounding_row",
            "draft.norm_quantize": "norm_row_fp8",
            "draft.gate_quantize": "gate_row_fp8",
        }
        assert all(stats.ok and stats.finite for stats in tap.stats.values()), {name: stats.line() for name, stats in tap.stats.items()}
        assert tap.stats["draft.pre_fc_norm"].blocks == rows and tap.stats["draft.pre_fc_norm"].total_bytes == rows * 10240
        assert tap.stats["draft.norm_quantize"].blocks == 2 * rows and tap.stats["draft.gate_quantize"].total_bytes == rows * 6144
        assert tap.stats["draft.projection"].elements == rows * (5120 + 14336 + 5120 + 34816 + 5120) and tap.stats["draft.projection"].worst_units <= 1.0
        held, count, lines = tie_out._block_lines(tap, "fp64", "the drafter's passes: ")
        assert held and count == 4 and lines[0].startswith("  blocks            the drafter's passes: 4 of 4 provider blocks inside their bands")
        assert sum(line.startswith("    band ") for line in lines) == 3 and tuple(out.shape) == (rows, 5120)

    # a gate that rounds the sigmoid to bf16 first (the model's chain): codes of neither value, in that block alone
    def twice(self, attn, gate, codes=None, scales=None):
        from model_samples.weights import quantize_fp8_per_row

        return _write(quantize_fp8_per_row((attn.float() * torch.sigmoid(gate.float()).to(BF16).float()).to(BF16)), codes, scales)

    with monkeypatch.context() as patch:
        patch.setattr(_Gate, "__call__", twice)
        tap, _ = judged(3)
        gate = tap.stats["draft.gate_quantize"]
        assert not gate.ok and gate.outside + gate.off_nearest > 0 and all(stats.ok for name, stats in tap.stats.items() if name != "draft.gate_quantize")
        assert not tie_out._block_lines(tap, "fp64", "the drafter's passes: ")[0]

    # a norm pair whose scale is formed from the hidden half alone: the scale of no admitted row maximum
    def one_half(self, a, b, weight_a, weight_b, codes=None, scales=None):
        from model_samples.providers import torch_ref

        eps = self.arguments["eps"]
        halves = torch.cat((_norm64(a, weight_a, eps), _norm64(b, weight_b, eps)), dim=-1)
        scale = torch_ref.fp8_row_scale(halves[:, : a.shape[1]].float().abs().amax(dim=1)) * 0.5
        codes.view(torch.uint8).copy_(torch_ref.fp8_row_codes(halves, scale))
        scales.view(-1).copy_(scale)
        return codes, scales

    with monkeypatch.context() as patch:
        patch.setattr(_Pair, "__call__", one_half)
        tap, _ = judged(1)
        pair = tap.stats["draft.pre_fc_norm"]
        assert not pair.ok and pair.outside >= 1 and pair.blocks_equal == 0

    # a multiply that reads the operand's scales where the weight's stand (constant vectors of the right lengths): outside its band
    def exchanged(self, weight, activation, scale, out):
        weight_scale, activation_scale = scale
        sums = (activation.to(torch.float64) @ weight.to(torch.float64).T).float()
        out.copy_((sums * (weight_scale.mean() * activation_scale.mean())).to(BF16))
        return out

    with monkeypatch.context() as patch:
        patch.setattr(_Multiply, "__call__", exchanged)
        tap, _ = judged(1)
        assert not tap.stats["draft.projection"].ok and tap.stats["draft.projection"].worst_units > 1.0


# ------------------------------------------------------------------------------------------------- the kernel check of a pass
def _pass_step(sites, log, wrong=None):
    """Constructed launch records of one step for ``sites``: per exact kernel of a site one record, named and shaped as the
    entry states for the rows the call log holds for that call; then the host read.  ``wrong(index, name, shape)``
    returns another name and shape for a record."""
    from model_samples.census import Launch

    records = []
    for index, (site, call) in enumerate(zip(sites, log)):
        for kernel in site.kernels:
            if kernel.relation != "exact":
                continue
            facts = site.at_rows.get(call.rows, site.facts) if site.facts is not None else None
            name, shape = (GATHER, ((1, 1, 1), (128, 1, 1), 0)) if facts is None else (facts.symbols[0], facts.shape)
            if wrong is not None:
                name, shape = wrong(index, name, shape)
            records.append(Launch(name, "kernel", float(len(records)), len(records) + 0.5, *shape))
    return records + [Launch(HOST_READ, "copy", float(len(records)), len(records) + 0.5, bytes=48)]


def test_the_kernel_check_of_a_pass_whose_first_pass_has_more_rows(monkeypatch):
    """The first pass of a step behind a verify step runs on every row of that step, behind the prompt on one row per
    sequence, and the drafter's plan is resolved at one.  The sites of pass 0 carry the entries' facts at the wide count
    beside the plan's, and a logged call is held to the facts of ITS rows: a row-wise kernel's grid is its row count,
    and the multiply is another kernel per count.  A wide first pass launched with the one-row kernel, a one-row first
    pass with the wide grid, and the sites of a plan that was not told the wide count each fail by name."""
    from model_samples import census
    from model_samples.census import Call

    _stand_ins(monkeypatch)
    drafter, _ = _drafter()
    plan = _plan(drafter, pass_tokens=4)
    narrow, sites = census.passes(plan, drafter, 2), census.passes(plan, drafter, 2, 4)
    assert len(sites) == len(narrow) == 36 and [site.layer for site in sites] == [0] * 18 + [1] * 18
    on_entries = [index for index, site in enumerate(sites[:18]) if site.block in ON_KERNELS]
    assert len(on_entries) == 9 and all(set(sites[index].at_rows) == {4} for index in on_entries), "the nine calls of the first pass, at its rows"
    assert all(not site.at_rows for index, site in enumerate(sites) if index not in on_entries) and all(not site.at_rows for site in narrow)
    assert all(site.facts == other.facts and site.form == other.form and not site.wrong for site, other in zip(sites, narrow)), "the plan's facts stay"
    assert census.passes(plan, drafter, 2, 1) == narrow, "a first pass at the plan's rows adds nothing"
    pair, qkv = sites[1], sites[4]
    assert (pair.block, qkv.block, qkv.site) == ("draft.pre_fc_norm", "draft.projection", "qkv")
    assert pair.facts.shape[0] == (1, 1, 1) and pair.at_rows[4].shape[0] == (4, 1, 1) and pair.facts.symbols == pair.at_rows[4].symbols
    assert qkv.facts.symbols != qkv.at_rows[4].symbols and qkv.facts.shape == qkv.at_rows[4].shape, "the multiply: another kernel, the same grid"
    assert census.check_forms(sites) == []
    # the lines under the check say both: what the entry states at the plan's rows and in a call of the first pass's
    said = {line.split(": ", 1)[0]: line for line in census.Traced(sites, []).details()}
    assert said["draft.pre_fc_norm"].endswith(
        "2 launches per step (2 calls x 1 per call); the entry states grid (1, 1, 1), block (640, 1, 1), shared memory 80 B and the kernel "
        "cudnn_kernel_cutlass_frost_norm_pair_quant_Cfg_0; in a call of 4 rows grid (4, 1, 1), block (640, 1, 1), shared memory 80 B and the kernel "
        "cudnn_kernel_cutlass_frost_norm_pair_quant_Cfg_0"
    )
    assert "_s1_r1_v1_0; in a call of 4 rows " in said["draft.projection at qkv"] and said["draft.projection at qkv"].endswith("_s1_r4_v1_0")
    assert not any("in a call of" in line for line in census.Traced(narrow, []).details())

    def log(first_rows):
        return [Call(site.block, site.layer, first_rows if site.layer == 0 else 1, "", tuple(site.form)) for site in sites]

    behind_verify, behind_prompt = log(4), log(1)
    steps = [_pass_step(sites, behind_prompt), _pass_step(sites, behind_verify)]
    result = census.compare(steps, sites, [behind_prompt, behind_verify])
    assert result.ok and result.exact == 2 * 10 and result.launches == [20, 20], result.sentences()

    # the wide first pass launched with the kernel of one row: the multiply by its symbol, a row-wise kernel by its grid
    def one_row(index, name, shape):
        return (sites[index].facts.symbols[0], sites[index].facts.shape) if index in (1, 4) else (name, shape)

    failed = census.compare([_pass_step(sites, behind_verify, one_row)], sites, [behind_verify])
    said = failed.sentences()
    assert not failed.ok and len(said) == 2
    assert said[0].startswith("step 0: draft.pre_fc_norm (layer 0) launched norm_pair_quant with grid (1, 1, 1)") and "states grid (4, 1, 1)" in said[0]
    assert said[1].startswith("step 0: draft.projection (layer 0) launched 'cudnn_kernel_cutlass_frost_fp8_projection_decode_n14336_k5120_s1_r1_v1_0'")
    assert "names 'cudnn_kernel_cutlass_frost_fp8_projection_decode_n14336_k5120_s1_r4_v1_0' for this run" in said[1]
    # ... and a first pass behind the prompt launched at the wide count
    wide = census.compare([_pass_step(sites, behind_verify)], sites, [behind_prompt])
    assert not wide.ok and any(
        "launched norm_pair_quant with grid (4, 1, 1)" in sentence and "states grid (1, 1, 1)" in sentence for sentence in wide.sentences(20)
    )
    # the sites of a plan that was not told the wide count hold a wide first pass to the facts of one row: the check fails
    untold = census.compare([_pass_step(sites, behind_verify)], narrow, [behind_verify])
    assert not untold.ok and len(untold.failures) == 9, "each of the nine calls of the first pass"
    assert len(untold.sentences(40)) == 8, "the two norms of a pass fail with one sentence, said once"
    # an entry that states no launch for the wide count: a wrong table, said on the site
    monkeypatch.setattr(_Gate, "limit", 3)
    declined = [site for site in census.passes(plan, drafter, 2, 4) if site.wrong]
    assert [(site.block, site.layer) for site in declined] == [("draft.gate_quantize", 0)] and "serves at most 3 rows" in declined[0].wrong
    assert census.check_forms(declined)[0].startswith("draft.gate_quantize: cudnn.AttentionGateRowQuantDecode states no launch for this run")


# ------------------------------------------------------------------------------------------------- the session's plan
def test_the_plan_of_a_sessions_drafter_serves_every_pass_with_one_row_per_block(monkeypatch):
    """A session resolves ONE plan for its drafter, at one row per sequence, and tells it the tokens of the first pass behind
    a verify step.  Where that pass has more rows than a kernel row serves, the block is on its chain in every pass --
    the multiply from 33 rows, the gate from 161 --; on the reference stack every block is.  The plan's table says which
    row counts its rows serve.  An override of the session that names a block of the drafter selects that block's row in the
    drafter's plan -- the chain in place of the kernel row -- and in no other plan: not in the model's, not in the
    reference of a run's checks."""
    from model_samples import Session, TextIO, blocks
    from model_samples import loop
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    _stand_ins(monkeypatch)
    model = QwenDense.reduced()
    drafter = QwenDenseDrafter.seeded(model)
    asked = []

    def stated(self, tokens, model=None, overrides=None, stack=None, **more):
        """``Session._resolve`` on the stated facts of the class the kernel rows serve: a host has no such device."""
        asked.append((tokens, dict(overrides or {}), stack, more))
        facts = blocks.DeviceFacts((10, 0), "stated device", 148)
        options = {"device": "cpu", **more}
        return blocks.plan(
            model.provider_table, model.regimes, facts, self.sequences, tokens, stack or self.stack, overrides or {}, model=model, options=options
        )

    own_resolve = Session._resolve
    monkeypatch.setattr(Session, "_resolve", stated)

    def resolved(draft_tokens, stack="native", of=None):
        session = Session(model, TextIO.synthetic(model.geometry.vocab), draft_tokens=draft_tokens, drafter=drafter, stack=stack, device="cpu")
        del asked[:]
        plan = session._resolve_drafter(of)
        return plan, {name for name in ON_KERNELS if plan[name].provider == "cuDNN FE"}

    plan, served = resolved(3)
    assert served == set(ON_KERNELS) and (plan.sequences, plan.tokens) == (1, 1) and plan.overridden == ()
    assert [(tokens, overrides) for tokens, overrides, _, _ in asked] == [(1, {}), (4, {})] and all(more == {"pass_tokens": 4} for *_, more in asked)
    assert plan["draft.projection"]._run_rows(1, 1) == (1, 4), "the plan was told the tokens of the first pass"
    plan, served = resolved(31)
    assert served == set(ON_KERNELS), "32 rows: the multiply's last"
    plan, served = resolved(32)
    assert served == set(ON_KERNELS) - {"draft.projection"} and plan.rows["draft.projection"].key == "torch_ref.linear" and plan.tokens == 1
    assert asked[-1][:2] == (1, {"draft.projection": "torch_ref.linear"}), "one row for every pass: the chain, selected by its key"
    assert plan.overridden == (), "the stack's own choice at these rows, not a row --provider selected"
    plan, served = resolved(160)
    assert served == {"draft.pre_fc_norm", "draft.norm_quantize"} and plan.rows["draft.gate_quantize"].key == "torch_ref.gate_row_quantize"
    plan, served = resolved(3, of="reference")
    assert served == set() and all(stack == "reference" for _, _, stack, _ in asked), "the reference of a run's checks: every block on its chain"
    plan, served = resolved(3, stack="fe-cublas")
    assert served == set()

    # an override that names a block of the drafter: its row in the drafter's plan, at both row counts; the model's stay the model's
    both = {"draft.projection": "torch_ref.linear", "mlp.down": "torch_ref.linear"}
    text = TextIO.synthetic(model.geometry.vocab)
    session = Session(model, text, draft_tokens=3, drafter=drafter, stack="native", device="cpu", overrides=both)
    assert (session._overrides(drafter=True), session._overrides(drafter=False)) == ({"draft.projection": "torch_ref.linear"}, {"mlp.down": "torch_ref.linear"})
    del asked[:]
    plan = session._resolve_drafter()
    assert plan.rows["draft.projection"].key == "torch_ref.linear" and plan.overridden == ("draft.projection",)
    assert {name for name in ON_KERNELS if plan[name].provider == "cuDNN FE"} == set(ON_KERNELS) - {"draft.projection"}
    assert [(tokens, overrides) for tokens, overrides, _, _ in asked] == [
        (1, {"draft.projection": "torch_ref.linear"}),
        (4, {"draft.projection": "torch_ref.linear"}),
    ]
    del asked[:]
    session._resolve_drafter("reference")
    assert all(overrides == {} and stack == "reference" for _, overrides, stack, _ in asked), "the reference of the checks takes no override"
    # a session without a drafter knows no block of one: every override is the model's plans', where a name no table holds is refused
    alone = Session(model, text, stack="native", device="cpu", overrides=both)
    assert (alone._overrides(drafter=True), alone._overrides(drafter=False)) == ({}, both)
    # ... and a session with a drafter refuses a name neither table holds with the blocks of BOTH: the model's plan would answer a
    # misspelt block of the drafter with the model's blocks alone
    misspelt = Session(model, text, draft_tokens=3, drafter=drafter, stack="native", device="cpu", overrides={"draft.projektion": "torch_ref.linear"})
    refusal = r"^--provider draft\.projektion=\.\.\.: no such block; blocks: embedding, .*, token_choice; blocks of the drafter: draft\.embedding, .*draft\.projection, .*$"
    with pytest.raises(ValueError, match=refusal):
        misspelt._resolve_drafter()
    monkeypatch.setattr(Session, "_resolve", own_resolve)  # the session's own: the model's plan is the first it resolves
    with pytest.raises(ValueError, match=refusal):
        misspelt.resolve()
    assert "every row of this table serves both row counts of this run" in loop.DRAFTER_ROWS


def test_the_last_line_of_a_run_says_what_served_the_drafter_and_what_the_run_selected(monkeypatch):
    """The line of a run with draft tokens that says what served the drafter's passes is read from the drafter's plan: the
    calls on kernels and the calls on reference blocks.  A block on its reference block is there for one of three
    reasons, each said of the blocks it is true of: the run selected the reference block with ``--provider`` where the
    table has a kernel row; the table's kernel row does not serve the run (its stack, its GPU class, the rows of its
    passes); the table has no provider row -- "no provider serves ... yet" is said of those alone.  And "compared" is
    read from the run's checks: it is said of the blocks a call of which they judged, and of no other."""
    import importlib.util

    from model_samples import Session, TextIO, blocks
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    spec = importlib.util.spec_from_file_location("the_program_of_the_drafter_line", MODELS / "run.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    _stand_ins(monkeypatch)
    model = QwenDense.reduced()
    drafter = QwenDenseDrafter.seeded(model)

    def stated(self, tokens, model=None, overrides=None, stack=None, **more):
        facts = blocks.DeviceFacts((10, 0), "stated device", 148)
        options = {"device": "cpu", **more}
        return blocks.plan(
            model.provider_table, model.regimes, facts, self.sequences, tokens, stack or self.stack, overrides or {}, model=model, options=options
        )

    monkeypatch.setattr(Session, "_resolve", stated)

    def line(stack="native", draft_tokens=3, judged=tuple(ON_KERNELS), **overrides):
        text = TextIO.synthetic(model.geometry.vocab)
        named = {name.replace("__", "."): key for name, key in overrides.items()}
        session = Session(model, text, draft_tokens=draft_tokens, drafter=drafter, stack=stack, device="cpu", overrides=named)
        return program._drafter_line(SimpleNamespace(drafter=drafter, draft_plan=session._resolve_drafter()), judged)

    names = ", ".join(ON_KERNELS)
    on = f"the drafter ran 9 of the 18 block calls of a pass on kernels of cuDNN Frontend ({names}), "
    kernels = on + "each compared with its reference block by the checks above; "
    assert line() == kernels + "the other 9 ran on reference blocks, which no provider serves yet"
    # a kernel row that does not serve the run -- another stack, a first pass of more rows than the row serves -- is named with its block
    beyond = "not serve this run's stack, GPU class or row counts"
    nowhere = "the drafter ran on reference blocks: none of its blocks was compared with a provider "
    assert line("fe-cublas") == nowhere + f"(the kernel rows of {names} do {beyond}; no provider serves the others yet)"
    wide = line(draft_tokens=32)
    assert wide.startswith(
        "the drafter ran 4 of the 18 block calls of a pass on kernels of cuDNN Frontend (draft.pre_fc_norm, draft.norm_quantize, draft.gate_quantize), each"
    )
    assert wide.endswith(f"; the other 14 ran on reference blocks, draft.projection whose kernel row does {beyond} and the rest served by no provider yet")
    # a block the run put on its reference block with --provider is named as selected ...
    chains = {
        "draft__pre_fc_norm": "torch_ref.pre_fc_norm_quantize",
        "draft__projection": "torch_ref.linear",
        "draft__norm_quantize": "torch_ref.add_norm_quantize",
        "draft__gate_quantize": "torch_ref.gate_row_quantize",
    }
    assert line(**chains) == nowhere + f"(this run selected the reference block of {names} with --provider; no provider serves the others yet)"
    one = line(draft__projection="torch_ref.linear")
    assert one.startswith(
        "the drafter ran 4 of the 18 block calls of a pass on kernels of cuDNN Frontend (draft.pre_fc_norm, draft.norm_quantize, draft.gate_quantize)"
    )
    assert one.endswith("; the other 14 ran on reference blocks, draft.projection selected there with --provider and the rest served by no provider yet")
    # ... where the table has a kernel row for it: naming the one row of a block is no reason for anything, and the line is the stack's
    assert line("fe-cublas", draft__silu_mul="torch_ref.silu_mul") == line("fe-cublas")
    assert line("fe-cublas", draft__projection="torch_ref.linear") == nowhere + (
        "(this run selected the reference block of draft.projection with --provider; the kernel rows of draft.pre_fc_norm, draft.norm_quantize, "
        f"draft.gate_quantize do {beyond}; no provider serves the others yet)"
    )
    # "compared" follows the checks: said of the blocks they judged a call of, never of a block the plan alone names
    rest = "; the other 9 ran on reference blocks, which no provider serves yet"
    three = ("draft.pre_fc_norm", "draft.projection", "draft.norm_quantize")
    assert (
        line(judged=three)
        == on + f"{', '.join(three)} compared with the reference block by the checks above, no call of draft.gate_quantize judged by them" + rest
    )
    assert line(judged=()) == on + "none of them compared with its reference block: the checks above judged no call of them" + rest
    assert program._drafter_line.__defaults__ == ((),), "a caller that hands no judged block over is told that none was compared"
