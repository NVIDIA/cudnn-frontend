# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the kernels that serve blocks of a drafter's pass (``samples/models/model_samples``): the adapter of
the per-row 8-bit row quantise entry over a stand-in of that entry, and what a session does once a row of the drafter's
table is an entry's.

* The adapter (``providers.fe.RowQuantizeFp8DecodeBlock``): the row's form is the entry's whole config, the width is the
  one field of the model's geometry the row names, a call converts nothing and writes buffers of its own, and what it
  hands on is the reference's bytes -- the codes and the scales.  Every wrong table is named.
* The adapter of the token choice (``providers.fe.RowArgmaxDecodeBlock``): the row's form is the one width the entry is
  built with, the width is the size of the drafter's list, a call hands the entry the logits and the id table as they
  are and a vector of its own in the table's dtype, and what it returns is the reference's bytes.  Every wrong table is
  named, and so is a list of a size the entry declines.
* The session: the drafter's table is resolved once at one row per sequence and once at the rows of a verify step, the
  two answers are held to one another, every block makes its first launch at both row counts before the first step, and
  a call of a pass is served by the plan of its rows.
* The checks: the blocks of the passes that a provider serves are judged against the drafter's own plan on the reference
  stack, on a line of their own; a stand-in that writes one code, one scale or one token id wrong fails that line.  A request that
  ends at its first new token ran the head of no pass, and its checks ask for no judged call of the head's blocks.
* The kernel check: the body of the first pass of a step has two row counts -- one row per sequence behind the prompt,
  the rows of a verify step behind one -- and a traced call is held to the entry's facts at the rows it logged.

* The program: what a run with draft tokens says of its drafter, before the plan and behind the run.

The stand-ins run their entry's rule on the CPU.  No GPU, no weights, no checkpoint.

Behind them, the kernel rows that take or form one scale per row, which the two checked stacks serve on the GPU classes
the rows name -- the norm pair in front of the first multiply, the five multiplies with a scale per weight row and per row of
the step, the two norm + quantise calls and the gate:

* The twins of the three row-scaled entries and the judge of their bands (``norm_row_fp8``, ``gate_row_fp8``): the per-row
  rule under given scales against the quantiser of the format, the bracket of each twin, and every way a call can fail
  the judge, each planted and seen to fail with its own count.
* The adapters over stand-in entries that compute the entries' functions on the CPU: the row's form as the entry's own
  constructor arguments, the operands of every call (the two scale vectors of the multiply among them), buffers of the
  call's own, the claim, the first use and the compile stage of the drafter's two plans, and every decline -- among them
  the compiler an entry asks for on compute capability 10.7, which is the installation's.  One pass
  of the drafter through a plan's blocks is then judged block by block through the tap of a run's checks.
* The kernel check of a pass whose first pass has more rows than the plan of one row per sequence: the facts of the
  first pass at its own row count, and the launches that fail it.
* The plans of a session's drafter: one row per block for every pass, the chain where a kernel row does not serve the
  rows of the first pass; and what the last line of a run says of the blocks a run selected and of the blocks its
  checks judged.

These run on seeded weights of the reduced model, whose widths the kernel rows name."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
#: a launch of the lookup as the profiler names it: PyTorch's index-select kernel, its template arguments left out
GATHER = "void at::native::(anonymous namespace)::indexSelectLargeIndex<bf16 rows, int ids>"
BF16 = torch.bfloat16
HOST_READ = "Memcpy DtoH (Device -> Pageable)"
#: the four blocks of a pass whose kernel rows take or form one scale per row, with the calls of a pass each has
ON_KERNELS = {"draft.pre_fc_norm": 1, "draft.projection": 5, "draft.norm_quantize": 2, "draft.gate_quantize": 1}


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path and every ``model_samples`` module leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
        del sys.modules[name]


def _tiny_model():
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=("linear_attention", "full_attention"),
        hidden=64,
        vocab=272,
        mlp=96,
        la_key_heads=1,
        la_value_heads=2,
        la_head_dim=8,
        attn_heads=2,
        attn_kv_heads=1,
        attn_head_dim=8,
        rotary_dim=4,
    )
    return QwenDense(geometry, reductions=("tiny geometry",))


def _symbol(built) -> str:
    """The symbol a stand-in instance states: the kernel's name, then the row width and the launch arm of its form."""
    arm = ("wait_release" if built["pdl_release"] in (None, True) else "wait") if built["pdl"] else "plain"
    return f"cudnn_kernel_cutlass_frost_row_quantize_fp8_w{built['width']}_{arm}_0"


def _shape(rows: int) -> tuple:
    """The launch shape the stand-in states for ``rows``: one thread block per row."""
    return ((rows, 1, 1), (128, 1, 1), 16)


def _entry(calls, defect=""):
    """A stand-in for ``cudnn.RowQuantizeFp8Decode`` on the CPU, at any width, with the entry's signature and defaults.  It
    keeps what it was built with (``built``: a knob that was not passed stays ``None``), states the entry's facts from it
    and writes its compiles and its launches into ``calls`` (a launch: the operands it was handed, by name).  A call runs
    the entry's rule with fp32 operations written out here -- the scale ``max(largest / 448, 1 / (448 * 512))``, its
    reciprocal, the product, the nearest E4M3 code -- into the outputs it is handed.  ``defect`` makes every call write
    one ``"code"`` one step off, or one ``"scale"`` one unit of fp32 off."""

    class RowQuantize:
        limit = 1024

        def __init__(self, device, width, *, pdl=None, pdl_release=None):
            self.built = dict(device=str(device), width=width, pdl=pdl, pdl_release=pdl_release)

        def compile(self, rows=None):
            calls.append(("compile", rows))

        def kernel_symbols_for(self, rows):
            return (_symbol(self.built),)

        def form_for(self, rows):
            b, wait = self.built, bool(self.built["pdl"])
            return dict(WIDTH=b["width"], PDL=wait, PDL_RELEASE=wait if b["pdl_release"] is None else b["pdl_release"])

        def launch_shape_for(self, rows):
            if not 1 <= rows <= self.limit:
                raise NotImplementedError(f"this stand-in serves 1 to {self.limit} rows per call; got {rows}")
            return _shape(rows)

        def __call__(self, x, codes=None, scales=None):
            width = self.built["width"]
            calls.append(("launch", dict(x=x, codes=codes, scales=scales)))
            if x.dtype != torch.bfloat16 or tuple(x.shape[1:]) != (width,):
                raise ValueError(f"x must be bf16 [rows, {width}]")
            if codes.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32 or tuple(scales.shape) != (x.shape[0], 1):
                raise TypeError("codes must be E4M3 [rows, width] and scales fp32 [rows, 1]")
            values = x.float()
            floor = torch.tensor(1.0, dtype=torch.float32) / (torch.tensor(448.0, dtype=torch.float32) * 512)
            scale = torch.maximum(values.abs().amax(dim=1, keepdim=True) / torch.tensor(448.0, dtype=torch.float32), floor)
            inverse = torch.tensor(1.0, dtype=torch.float32) / scale
            codes.copy_((values * inverse).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            scales.copy_(scale)
            if defect == "code":
                codes.view(torch.uint8)[0, 1] ^= 1
            if defect == "scale":
                scales.view(torch.int32)[0, 0] += 1
            return codes, scales

    return RowQuantize


def _head_entry(calls):
    """A stand-in for ``cudnn.RowQuantizeFp4Decode`` on the CPU, at any width: the constructor and the stated facts of the
    stand-in above, under the 4-bit kernel's name, and its launches written into ``calls`` under ``"head launch"``.  A
    call runs the kernel's rule in fp32 -- per block of sixteen elements the scale ``e4m3(scale * (largest * fp32(1 / 6)))``,
    the codes under the reciprocal of that scale, the sign kept on a zero -- into the outputs it is handed: the packed
    codes of the rows, and their block-scale bytes at their places of the 128 x 4 layout."""
    from model_samples.weights import BLOCK, _e2m1, _e4m3, _e4m3_values, tile_scale_index

    class RowQuantizeFp4(_entry(calls)):
        def kernel_symbols_for(self, rows):
            return (_symbol(self.built).replace("row_quantize_fp8", "row_quantize_fp4"),)

        def __call__(self, x, scale, codes=None, scales=None):
            calls.append(("head launch", dict(x=x, scale=scale, codes=codes, scales=scales)))
            if x.dtype != torch.bfloat16 or tuple(x.shape[1:]) != (self.built["width"],) or scale.dtype != torch.float32 or scale.numel() != 1:
                raise ValueError(f"x must be bf16 [rows, {self.built['width']}] and scale one fp32 element")
            blocks = x.float().unflatten(-1, (-1, BLOCK))
            stored = _e4m3(scale * (blocks.abs().amax(-1) * torch.tensor(0x3E2AAAAB, dtype=torch.int32).view(torch.float32)))
            value = _e4m3_values(stored)
            live = value != 0
            encode = torch.where(live, 1.0 / (torch.where(live, value, torch.ones_like(value)) * (1.0 / scale)), torch.zeros_like(value))
            nibbles = _e2m1(blocks * encode.unsqueeze(-1), signed_zero=True).flatten(-2)
            codes[: x.shape[0]] = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
            scales.view(torch.uint8).view(-1)[tile_scale_index(x.shape[0], stored.shape[-1], "cpu")] = stored
            return codes, scales

    return RowQuantizeFp4


def test_the_per_row_quantise_entrys_adapter_over_a_stand_in_entry(monkeypatch):
    """``fe.row_quantize_fp8_decode`` over a stand-in entry.  The row's form is the entry's whole config: the constructor is
    handed the device, the row width and the two launch knobs, each knob by name.  The width is the one field of the
    model's geometry the row names.  A call converts nothing: the rows are the tensor it was handed and the outputs are
    buffers of the call's own, E4M3 ``[rows, width]`` and fp32 ``[rows, 1]``, handed on as the reference hands them on --
    bytes ``[rows, width]`` and one fp32 scale per row -- and they ARE the reference's bytes.  The comparison is handed
    both halves, by the adapter and by its twin.  A wrong table, another quantisation and a row count the entry declines
    are each named."""
    import cudnn

    from model_samples import census, providers
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import ROW_QUANT, Quant, fe, torch_ref
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter, configs
    from model_samples.weights import ScaledTensor, quantize_fp8_per_row

    calls = []
    monkeypatch.setattr(cudnn, "RowQuantizeFp8Decode", _entry(calls), raising=False)
    monkeypatch.setattr(fe, "_ENTRIES", {})
    drafter = QwenDenseDrafter.seeded(QwenDense.reduced(2))
    row = configs.DRAFTER_PROVIDERS["draft.activation_quantize"][0]
    assert (row.key, providers.ENTRY_NAMES[row.key], providers.factories()[row.key]) == (
        "fe.row_quantize_fp8_decode",
        "cudnn.RowQuantizeFp8Decode",
        fe.RowQuantizeFp8DecodeBlock,
    )
    stated = DeviceFacts((10, 0), "stated device", 148, 0, 0)
    options = {"device": "cpu", "check_kernels": True}
    block = fe.RowQuantizeFp8DecodeBlock(row, drafter, stated, options)
    block.check_support(1, 6)
    assert fe._ENTRIES == {} and block.serving() == ("cudnn.RowQuantizeFp8Decode", ()), "on stated facts nothing is built; before a call nothing has served"
    assert block.kernels == (census.Kernel("row_quantize_fp8", "cuDNN FE", "exact", launches=1, shape="entry"),)
    assert block.per_row == (0,) and block.state_args == () and not block.stored_weights and block.entry == "cudnn.RowQuantizeFp8Decode"
    assert block.first_version == "1.34.0" and block.compiles and block.captures, "a call is one launch: a recorded sequence can hold it"
    facts = block.launch_facts(1)
    (built,) = fe._ENTRIES.values()
    assert built.built == dict(device="cpu", width=17408, pdl=False, pdl_release=False), "the device, the row width and both knobs: nothing left to the entry"
    assert facts.form == dict(row.form) == {"WIDTH": 17408, "PDL": False, "PDL_RELEASE": False} and facts.shape == _shape(1)
    assert facts.symbols == ("cudnn_kernel_cutlass_frost_row_quantize_fp8_w17408_plain_0",), "the form is in the symbol"
    assert census.canonical(census.Launch(facts.symbols[0], "kernel", 0.0, 1.0)) == "row_quantize_fp8", "the kernel's family, by the head of its symbol"
    assert block.launch_facts(6).shape == _shape(6) and len(fe._ENTRIES) == 1, "one instance, whatever the row count"

    generator = torch.Generator().manual_seed(7)
    x = (torch.randn((6, 17408), generator=generator) * 3).to(torch.bfloat16)
    x[2] = 0  # a row of zeros: the floor scale
    x[3, 5] = -0.0
    out = block(x, ROW_QUANT)
    kind, handed = calls[-1]
    assert kind == "launch" and handed["x"] is x, "the rows are the tensor it was handed: no copy, no cast"
    assert handed["codes"].dtype == torch.float8_e4m3fn and tuple(handed["codes"].shape) == (6, 17408)
    assert handed["scales"].dtype == torch.float32 and tuple(handed["scales"].shape) == (6, 1)
    assert isinstance(out, ScaledTensor) and out.codes.dtype == torch.uint8 and tuple(out.codes.shape) == (6, 17408)
    assert out.codes.data_ptr() == handed["codes"].data_ptr() and out.scale.data_ptr() == handed["scales"].data_ptr(), "what the entry wrote, handed on"
    assert out.scale.dtype == torch.float32 and tuple(out.scale.shape) == (6,), "one scale per row, as the reference chain hands them on"
    reference = quantize_fp8_per_row(x)
    assert torch.equal(out.codes, reference.codes) and torch.equal(out.scale.view(torch.int32), reference.scale.view(torch.int32)), "the reference's bytes"
    again = block(x, ROW_QUANT)
    assert len({out.codes.data_ptr(), again.codes.data_ptr(), out.scale.data_ptr(), again.scale.data_ptr()}) == 4, "buffers of each call's own"
    assert block.serving() == ("cudnn.RowQuantizeFp8Decode #1", row.form), "the instance that was called, and the row's fields as it states them"
    block.compile(1, 6)
    assert [call[0] for call in calls[-2:]] == ["compile", "launch"] and calls[-2][1] is None and tuple(calls[-1][1]["x"].shape) == (6, 17408)

    # the comparison is handed the codes and the scales, by the adapter and by its twin: the band is bytes of both
    chain = torch_ref.Quantize(configs.DRAFTER_PROVIDERS["draft.activation_quantize"][-1], drafter, stated, options)
    twin = block.twin(chain)
    assert type(twin) is torch_ref.QuantizePerRow and block.twin(chain) is twin and twin.kernels == chain.kernels
    mine, theirs = block.compared(out), twin.compared(twin(x, ROW_QUANT))
    assert len(mine) == len(theirs) == 2 and all(torch.equal(a, b) for a, b in zip(mine, theirs))
    assert mine[0] is out.codes and mine[1] is out.scale and row.band == "bitwise"
    assert len(tuple(chain.compared(chain(x, ROW_QUANT)).tensors())) == 1, "the chain itself shows its codes alone: why the adapter names a twin"
    with pytest.raises(ValueError, match=r"^this twin quantises rows each under a scale formed from the row; it is asked for another operand$"):
        twin(x, Quant("fp8", 0.0625))

    # what it does not write is named: another quantisation, and none
    with pytest.raises(ValueError, match=r"^cudnn.RowQuantizeFp8Decode writes 8-bit codes under a scale formed from each row; this block is asked for 'fp8'$"):
        block(x, Quant("fp8", 0.0625))
    with pytest.raises(ValueError, match=r"this block is asked for no quantised operand$"):
        block(x, None)
    # a wrong table: a field left to the entry, a field this adapter cannot pass, a width that is not the model's, a row that names no width
    for changed, said in (
        (dict(form=tuple(field for field in row.form if field[0] != "PDL_RELEASE")), "its form does not name PDL_RELEASE"),
        (dict(form=tuple(field for field in row.form if field[0] != "PDL")), "its form does not name PDL"),
        (dict(form=tuple(field for field in row.form if field[0] != "WIDTH")), "its form does not name WIDTH"),
        (dict(form=(*row.form, ("THREADS", 128))), "its form names THREADS"),
        (dict(form=(("WIDTH", 5120), *row.form[1:])), "its form names WIDTH 5120; the rows this block quantises have the width mlp of the model, 17408"),
        (dict(widths=()), "it names 0 widths of the model's geometry"),
        (dict(widths=(("mlp", 17408), ("hidden", 5120))), "it names 2 widths of the model's geometry"),
    ):
        with pytest.raises(ValueError) as wrong:
            fe.RowQuantizeFp8DecodeBlock(replace(row, **changed), drafter, stated, options).check_support(1, 1)
        assert str(wrong.value).startswith("provider row fe.row_quantize_fp8_decode: ") and said in str(wrong.value), changed
    # on a real device the row's claim is held while the run is planned: an entry that declines the row count is a wrong table
    real = DeviceFacts((10, 0), "stated device", 148, 180 * 2**30, 80 * 2**30)
    with pytest.raises(
        ValueError, match=r"^the provider table is wrong: the row of fe.row_quantize_fp8_decode claims this run \(1025 rows on compute capability 10.0\)"
    ):
        fe.RowQuantizeFp8DecodeBlock(replace(row, rows=(1, 1025)), drafter, real, options).check_support(1025, 1)


def _argmax_entry(calls, defect="", served=None):
    """A stand-in for ``cudnn.RowArgmaxDecode`` on the CPU, with the entry's signature: built with a device and a width (any
    width, or the widths ``served`` alone -- another is declined as the entry declines it), it states the entry's facts and
    writes its builds and its launches into ``calls`` (a launch: the operands it was handed, by name).  A build compiles
    one kernel per kind of id table; a symbol names the width and the kind.  A call writes, per row, the id the table holds
    for the lowest column of the row's largest value -- found here without an argmax -- into the vector it is handed.
    ``defect="id"`` makes every call write the id of the next column for its first row."""

    class RowArgmax:
        limit = 1024
        kinds = {None: "none", torch.int32: "int32", torch.int64: "int64"}

        def __init__(self, device, width):
            if served is not None and width not in served:
                raise NotImplementedError(f"this stand-in serves width {', '.join(str(w) for w in served)}; got width {width}")
            self.built, self.compiled = dict(device=str(device), width=width), []

        def compile(self, rows=None):
            calls.append(("compile", rows))
            self.compiled += [kind for kind in self.kinds.values() if kind not in self.compiled]

        def kernel_symbols_for(self, rows):
            return tuple(f"cudnn_kernel_cutlass_frost_row_argmax_w{self.built['width']}_{kind}_0" for kind in self.compiled)

        def form_for(self, rows):
            return dict(WIDTH=self.built["width"])

        def launch_shape_for(self, rows):
            if not 1 <= rows <= self.limit:
                raise NotImplementedError(f"this stand-in serves 1 to {self.limit} rows per call; got {rows}")
            return ((rows, 1, 1), (1024, 1, 1), 256)

        def __call__(self, x, ids=None, out=None):
            width = self.built["width"]
            calls.append(("launch", dict(x=x, ids=ids, out=out)))
            if x.dtype != torch.bfloat16 or tuple(x.shape[1:]) != (width,):
                raise ValueError(f"x must be bf16 [rows, {width}]")
            if ids.dtype not in self.kinds or tuple(ids.shape) != (width,) or out.dtype != ids.dtype or tuple(out.shape) != (x.shape[0],):
                raise TypeError("ids must be int32 or int64 [width] and out [rows] in the table's dtype")
            if self.kinds[ids.dtype] not in self.compiled:
                self.compiled.append(self.kinds[ids.dtype])
            values = x.float()
            columns = torch.arange(width).expand_as(values)
            lowest = torch.where(values == values.amax(dim=1, keepdim=True), columns, width).amin(dim=1)
            if defect == "id":
                lowest[0] = (lowest[0] + 1) % width
            out.copy_(ids[lowest])
            return out

    return RowArgmax


def test_the_row_argmax_entrys_adapter_over_a_stand_in_entry(monkeypatch):
    """``fe.row_argmax_decode`` over a stand-in entry.  The row's form is the one argument the entry is built with beside its
    device: the width, which is the size of the drafter's list -- the one width of the model the row names, and no field
    of a layer.  A call converts nothing: the logits and the id table are the tensors it was handed, and the result is a
    vector of the call's own in the table's dtype -- the reference's bytes, where a row holds its largest value twice
    and where it is all zeros too.  The comparison is the reference chain's own.  A wrong table is named; a list of a
    size the entry declines is a wrong table, by the entry's own sentence; a row count it declines is one too."""
    import cudnn

    from model_samples import census, providers
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe, torch_ref
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter, configs

    calls = []
    monkeypatch.setattr(cudnn, "RowArgmaxDecode", _argmax_entry(calls, served=(65536,)), raising=False)
    monkeypatch.setattr(fe, "_ENTRIES", {})
    drafter = QwenDenseDrafter.seeded(QwenDense(), rows=65536)  # the published widths, stated: nothing of the model is drawn
    row, chain_row = configs.DRAFTER_PROVIDERS["draft.token_choice"]
    assert (row.key, providers.ENTRY_NAMES[row.key], providers.factories()[row.key]) == (
        "fe.row_argmax_decode",
        "cudnn.RowArgmaxDecode",
        fe.RowArgmaxDecodeBlock,
    )
    assert (row.widths, row.form, row.band, row.rows) == ((("listed_ids", 65536),), (("WIDTH", 65536),), "bitwise", (1, 1024))
    stated = DeviceFacts((10, 0), "stated device", 148, 0, 0)
    options = {"device": "cpu", "check_kernels": True}
    block = fe.RowArgmaxDecodeBlock(row, drafter, stated, options)
    block.check_support(1, 6)
    assert fe._ENTRIES == {} and block.serving() == ("cudnn.RowArgmaxDecode", ()), "on stated facts nothing is built; before a call nothing has served"
    assert block.kernels == (census.Kernel("row_argmax", "cuDNN FE", "exact", launches=1, shape="entry"),)
    assert block.state_args == () and not block.stored_weights and block.entry == "cudnn.RowArgmaxDecode"
    assert block.first_version == "1.34.0" and block.compiles and block.captures, "a call is one launch: a recorded sequence can hold it"
    facts = block.launch_facts(1)
    (built,) = fe._ENTRIES.values()
    assert built.built == dict(device="cpu", width=65536), "the device and the width: the entry has no other argument"
    assert facts.form == dict(row.form) == {"WIDTH": 65536} and facts.shape == ((1, 1, 1), (1024, 1, 1), 256)
    assert facts.symbols == () and calls == [], "nothing is compiled before the entry is asked to"
    block.compile(1, 6)
    assert [call[0] for call in calls] == ["compile", "launch"] and calls[0][1] is None, "the build takes no operand; then one launch at the run's rows"
    first = calls[1][1]
    assert tuple(first["x"].shape) == (6, 65536) and first["ids"].dtype == first["out"].dtype == torch.int32 and tuple(first["out"].shape) == (6,)
    facts = block.launch_facts(6)
    assert facts.shape == ((6, 1, 1), (1024, 1, 1), 256) and len(fe._ENTRIES) == 1, "one instance, whatever the row count"
    assert facts.symbols == tuple(
        f"cudnn_kernel_cutlass_frost_row_argmax_w65536_{kind}_0" for kind in ("none", "int32", "int64")
    ), "one kernel per kind of table"
    assert {census.canonical(census.Launch(symbol, "kernel", 0.0, 1.0)) for symbol in facts.symbols} == {
        "row_argmax"
    }, "the kernel's family, by the head of its symbol"

    generator = torch.Generator().manual_seed(11)
    x = (torch.randn((6, 65536), generator=generator) * 3).to(torch.bfloat16)
    x[1, 70], x[1, 40000] = 99.0, 99.0  # the largest value twice: the lower column
    x[2] = 0  # a row of zeros: its first column
    x[3, 65535] = 77.0  # the last column
    x[4, 0], x[4, 9] = -0.0, 0.0  # the two zeros are one value
    x[4, 1:9], x[4, 10:] = -1.0, -1.0
    for dtype in (torch.int32, torch.int64):
        ids = torch.tensor(drafter.vocabulary.ids, dtype=dtype)
        out = block(x, ids)
        kind, handed = calls[-1]
        assert kind == "launch" and handed["x"] is x and handed["ids"] is ids, "the logits and the table are the tensors it was handed: no copy, no cast"
        assert out is handed["out"] and out.dtype == dtype and tuple(out.shape) == (6,), "a vector of the call's own, in the table's dtype"
        reference = torch_ref.listed_argmax(x, ids)
        assert reference.dtype == dtype and torch.equal(out, reference), "the reference's bytes"
        assert out.tolist()[1:5] == [drafter.vocabulary.ids[column] for column in (70, 0, 65535, 0)]
        again = block(x, ids)
        assert again.data_ptr() != out.data_ptr() and torch.equal(again, out), "a vector of each call's own: the next call does not overwrite it"
    assert block.serving() == ("cudnn.RowArgmaxDecode #1", row.form), "the instance that was called, and the row's fields as it states them"

    # the comparison is the reference chain's own: the row's fallback is the block the entry is held to, and its band is bytes
    chain = torch_ref.ListedTokenChoice(chain_row, drafter, stated, options)
    assert block.twin(chain) is chain and chain.captures and chain_row.key == "torch.argmax+lookup" and not chain_row.fallback
    ids = torch.tensor(drafter.vocabulary.ids, dtype=torch.int32)
    mine, theirs = block.compared(block(x, ids)), chain.compared(chain(x, ids))
    assert torch.equal(mine, theirs) and mine.dtype == torch.int32

    # a wrong table: a form that leaves the width to the entry, a field this adapter cannot pass, a width that is not the list's, a row
    # that names no width, several, or one the model does not have
    for changed, said in (
        (dict(form=()), "its form does not name WIDTH; this adapter passes WIDTH to cudnn.RowArgmaxDecode and nothing else"),
        (dict(form=(*row.form, ("THREADS", 1024))), "its form names THREADS; this adapter passes WIDTH to cudnn.RowArgmaxDecode and nothing else"),
        (dict(form=(("WIDTH", 4096),)), "its form names WIDTH 4096; the rows this block reduces have the width listed_ids of the model, 65536"),
        (dict(widths=()), "it names 0 widths of the model; this adapter reduces rows of one width and reads which from the row"),
        (dict(widths=(("listed_ids", 65536), ("hidden", 5120))), "it names 2 widths of the model"),
        (dict(widths=(("listed", 65536),)), "it names the width listed, which the model of this plan does not have"),
    ):
        with pytest.raises(ValueError) as wrong:
            fe.RowArgmaxDecodeBlock(replace(row, **changed), drafter, stated, options).check_support(1, 1)
        assert str(wrong.value).startswith("provider row fe.row_argmax_decode: ") and said in str(wrong.value), changed
    # on a real device the row's claim is held while the run is planned: a list of a size the entry declines is a wrong table, in the
    # entry's own words, and so is a row count it declines
    real = DeviceFacts((10, 0), "stated device", 148, 180 * 2**30, 80 * 2**30)
    short = QwenDenseDrafter.seeded(QwenDense(), rows=4096)
    assert not row.serves_model(short) and row.serves_model(drafter), "the family's own table does not hand the entry this list"
    moved = replace(row, widths=(("listed_ids", 4096),), form=(("WIDTH", 4096),))
    with pytest.raises(ValueError) as declined:
        fe.RowArgmaxDecodeBlock(moved, short, real, options).check_support(1, 1)
    assert str(declined.value) == (
        "the provider table is wrong: cudnn.RowArgmaxDecode declines the width of the row of fe.row_argmax_decode: "
        "this stand-in serves width 65536; got width 4096"
    )
    with pytest.raises(
        ValueError, match=r"^the provider table is wrong: the row of fe.row_argmax_decode claims this run \(1025 rows on compute capability 10.0\)"
    ):
        fe.RowArgmaxDecodeBlock(replace(row, rows=(1, 1025)), drafter, real, options).check_support(1025, 1)
    # the first use, while a run is planned on a device of the entry's: the build alone, with no operand
    held = fe.RowArgmaxDecodeBlock(row, drafter, real, options)
    held.first_use(1, 6)
    before = len(calls)
    monkeypatch.setattr(fe.RowArgmaxDecodeBlock, "first_use_devices", ("cpu",))
    held.first_use(1, 6)
    assert calls[before:] == [("compile", None)], "on another device nothing is built; on the entry's the build, and no launch"


def _served_table(model, entries=("draft.activation_quantize",)):
    """The drafter's table with the entry row of every block of ``entries`` moved to this model's widths and to every GPU
    class, so a plan on the CPU takes it on a checked stack: the row an entry serves, in the tiny geometry.  ``model``:
    the drafter, where a row names a width that is the drafter's own (the size of its list)."""
    from model_samples.blocks import width_of
    from model_samples.qwen_dense import configs

    table = dict(configs.DRAFTER_PROVIDERS)
    for name in entries:
        row = table[name][0]
        ((field, _),) = row.widths
        width = width_of(model, field)
        form = tuple((key, width if key == "WIDTH" else value) for key, value in row.form)
        table[name] = [replace(row, classes=("any",), widths=((field, width),), form=form), *table[name][1:]]
    return table


def _on_chains(model):
    """The model's table with every block on its row of the reference stack, in every stack: the model's part of a session of
    a checked stack then runs on the CPU, and what is under test is the drafter's."""
    from model_samples.qwen_dense import configs

    return {block: [replace(next(row for row in rows if "reference" in row.stacks), stack=configs.EVERY)] for block, rows in model.provider_table.items()}


def _session(monkeypatch, calls, drafted=3, new=12, prompt=4, defect="", entries=("draft.activation_quantize",), page=None, ends=None):
    """A plain session and a session with a drafter on its weights -- the stack ``native`` on the CPU, the tiny geometry,
    the model's blocks on their chains and the blocks ``entries`` of the drafter on the stand-in entry -- both loaded;
    the prompt; the plain run's new tokens.  ``page``: the attention preparation of the drafter's plans asks for a cache
    in pages of that many positions, as the adapter of a kernel that writes a pool does.  ``ends``: the end tokens of
    the text side, and both sessions are told to keep them out of the token choice, as the program tells the sessions
    of a run that forces its count of new tokens."""
    import cudnn

    from model_samples import Session, TextIO
    from model_samples.providers import fe
    from model_samples.qwen_dense import QwenDenseDrafter

    monkeypatch.setattr(cudnn, "RowQuantizeFp8Decode", _entry(calls, defect), raising=False)
    monkeypatch.setattr(cudnn, "RowArgmaxDecode", _argmax_entry(calls, defect), raising=False)
    monkeypatch.setattr(fe, "_ENTRIES", {})
    model = _tiny_model()
    model.provider_table = _on_chains(model)
    drafter = QwenDenseDrafter.seeded(model)
    drafter.provider_table = _served_table(drafter, entries)
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=1, stack="native", device="cpu", capacity=prompt + new + drafted)
    if ends is not None:
        text.eos_ids = tuple(int(i) for i in ends)
        common["end_tokens_out"] = True
    plain = Session(model, text, **common)
    session = Session(model, text, share=plain, draft_tokens=drafted, drafter=drafter, **common)
    if page is not None:
        for plan, _ in session._draft_kinds():
            plan["draft.attention.prepare"].cache_page = page
    plain.plan_table([session])
    plain.load()
    session.load()
    generator = torch.Generator().manual_seed(1)
    prompts = [torch.randint(0, model.geometry.vocab, (prompt,), generator=generator)]
    ids = plain.prefill(prompts)
    stream = [plain.read(ids)[0]]
    for _ in range(new + drafted - 1):
        ids = plain.step(ids)
        stream.append(plain.read(ids)[0])
    plain.reset(fresh=True)
    return plain, session, prompts, stream


def _loop(session, prompts, stream, new=12):
    """The loop a caller writes around a session with a drafter, the drafted tokens of every step scheduled: the counts."""
    from model_samples import sampling, tie_out

    drafted, vocab = session.draft_tokens, session.model.geometry.vocab
    out = session.read(session.prefill(prompts))
    schedule, done = [], 1
    while done < new:
        length = len(schedule) % (drafted + 1)
        force = torch.tensor([tie_out.forced_drafts(stream[done:], length, drafted, vocab)], dtype=torch.int32)
        ((window, greedy),) = session.read(session.speculate(force))
        kept = sampling.accepted(window, greedy)
        session.accept(kept)
        out += greedy[: kept + 1]
        schedule.append(length)
        done += kept + 1
    return out, schedule


def test_a_drafter_is_planned_at_both_row_counts_and_a_call_is_served_by_the_plan_of_its_rows(monkeypatch):
    """A session with a drafter whose table has an entry's row.  The table is resolved at one row per sequence and at the
    rows of a verify step; both are first-used with the session's own plans; every block of both makes its first launch
    before the first step, each at its rows; the body of the first pass behind a verify step is served by the plan of
    that step's rows and every other call by the plan of one row per sequence; and the run's ids are the plain run's.
    A row that serves one row per sequence and not the rows of a verify step leaves its block to the row that serves
    both, the chain, in every pass; two plans that still answer with two rows for one block are a wrong table, named."""
    from model_samples import Session, TextIO, loop
    from model_samples.providers import fe
    from model_samples.qwen_dense import QwenDenseDrafter, configs

    calls = []
    plain, session, prompts, stream = _session(monkeypatch, calls)
    one, first = session.draft_plan, session.draft_first_plan
    assert (one.sequences, one.tokens, first.sequences, first.tokens, one.stack, first.stack) == (1, 1, 1, 4, "native", "native")
    assert [row.key for row in one.rows.values()] == [row.key for row in first.rows.values()], "one table: the same row for a block at both row counts"
    assert one.rows["draft.activation_quantize"].key == "fe.row_quantize_fp8_decode" and one.provider_parts() == ["draft.activation_quantize"]
    assert session._first_used()[-2:] == [first, one] and first.first_used and one.first_used and first not in session._plans()
    assert session._draft_kinds() == [(first, 4), (one, 1)]
    line = "the drafter: 18 block calls a pass; the first pass of a step behind a verify step runs at S x T rows, every other pass "
    line += "and every pass over the prompt at S rows; every row of this table serves both row counts of this run"
    assert loop.DRAFTER_ROWS.format(calls=18) == line and session._tables().endswith(f"\n{line}\n{one.table()}"), "one table is printed for both"
    # the load: one entry instance for both plans; its first launch at 1 row and at 4 rows, in front of the warm-up's own launches
    assert len(fe._ENTRIES) == 1 and one["draft.activation_quantize"] is not first["draft.activation_quantize"]
    launches = [tuple(call[1]["x"].shape) for call in calls if call[0] == "launch"]
    assert [call[0] for call in calls[:4]] == ["compile", "launch", "compile", "launch"] and launches[:2] == [(1, 96), (4, 96)]
    assert launches[2:] == [(1, 96)] * 3, "the warm-up step: three passes behind no verify step, at one row"
    # a run: the prompt's passes at one row; then per step pass 0 at one row behind the prompt and at 4 rows behind a verify step
    del calls[:]
    served = []  # per block call of a pass: whether the block of the plan of a verify step's rows served it, and whether the other plan's did
    session.draft_tap = lambda name, index, block, operands: (served.append((block is first[name], block is one[name])), block(*operands))[1]
    out, schedule = _loop(session, prompts, stream)
    session.draft_tap = None
    assert out[:12] == stream[:12] and set(schedule) == {0, 1, 2, 3}, "the ids are the plain session's; every count was kept"
    launches = [call[1]["x"].shape[0] for call in calls if call[0] == "launch"]
    steps = len(schedule)
    assert launches == [1] * 3 + [1, 1, 1] + [4, 1, 1] * (steps - 1), "3 passes over the prompt, then 3 passes a step: the first at the step's rows"
    assert not any(call[0] == "compile" for call in calls), "nothing is built inside a run"
    # ... and which plan served: both plans share one entry, so the rows of a launch are the same whichever plan's block made it;
    # the block object tells them apart.  The body of pass 0 behind a verify step is the plan of that step's rows, every other call the other
    body, head = session.drafter.body_calls(), session.drafter.calls_per_pass() - session.drafter.body_calls()
    behind_the_prompt = [False] * (3 * body + 3 * (body + head))  # the passes over the prompt are bodies; then the first step's three passes
    behind_a_verify_step = [True] * body + [False] * (head + 2 * (body + head))
    assert [by_first for by_first, _ in served] == behind_the_prompt + behind_a_verify_step * (steps - 1)
    assert all(by_first != by_one for by_first, by_one in served), "every call is served by a block of exactly one of the two plans"

    # a kernel row that serves one row per sequence and not the 4 rows of a verify step: the chain below it, in both plans
    model = _tiny_model()
    drafter = QwenDenseDrafter.seeded(model)
    table = _served_table(model)
    table["draft.activation_quantize"] = [
        replace(table["draft.activation_quantize"][0], rows=(1, 3)),
        configs.DRAFTER_PROVIDERS["draft.activation_quantize"][-1],
    ]
    drafter.provider_table = table
    model.provider_table = _on_chains(model)
    other = Session(model, TextIO.synthetic(272), sequences=1, stack="native", device="cpu", capacity=24, draft_tokens=3, drafter=drafter)
    other.resolve()
    assert other.draft_plan.rows["draft.activation_quantize"].key == other.draft_first_plan.rows["draft.activation_quantize"].key == "torch_ref.quantize"
    assert other.draft_plan.provider_parts() == [] and other.draft_plan.overridden == (), "the stack's own choice at these rows"
    # two plans that do not agree: the block and both rows are named
    narrow = other._resolve(1, drafter, {})
    assert narrow.rows["draft.activation_quantize"].key == "fe.row_quantize_fp8_decode"
    with pytest.raises(
        ValueError,
        match=r"^the drafter's table is wrong: draft.activation_quantize is served by fe.row_quantize_fp8_decode at 1 row\(s\) and by torch_ref.quantize at 4, "
        r"the rows of the first pass behind a verify step; one row serves a block at both row counts$",
    ):
        Session._one_table(narrow, other.draft_first_plan)


@pytest.mark.parametrize("defect", ["", "code", "scale"])
def test_the_checks_judge_the_drafters_provider_blocks_on_a_line_of_their_own(monkeypatch, defect):
    """The checks of a run with a drafter whose plan has an entry's row: the blocks of its passes a provider serves are
    judged against the drafter's plan on the reference stack, under ``the drafter's passes:``, in the row's band -- bytes
    of the codes and of the scales.  A stand-in that writes one code one step off, or one scale one unit off, fails that
    line and the run's checks; the same run with every block of the drafter on its chain prints no such line."""
    from model_samples import tie_out

    calls = []
    plain, session, prompts, stream = _session(monkeypatch, calls, defect=defect)
    _, schedule = _loop(session, prompts, stream)
    checks = tie_out.run_checks(session, prompt_tokens=4)
    lines = [line for line in checks.lines if line.startswith("  blocks  ")]
    assert len(lines) == 3 and lines[2].startswith("  blocks            the drafter's passes: "), checks.text()
    judged = next(line for line in checks.lines if line.strip().startswith("draft.activation_quantize"))
    at = checks.lines.index(lines[2])
    assert checks.lines[at + 1] == judged and checks.lines[at + 2] == f"    band bitwise: {tie_out.BANDS['bitwise']}"
    passes = 3 + 3 * len(schedule)  # over the prompt (one in front of every prompt step but the first), then three a step
    rows = 3 + (3 + 6 * (len(schedule) - 1))  # ... at one row each, but the first pass behind a verify step, which has that step's four
    total = rows * (96 + 4)  # a row's 96 codes and its fp32 scale
    assert judged.split()[1:3] == [str(passes), "calls"] and f"  {total:,} bytes, " in judged and "[band: bitwise]" in judged, judged
    inside = "provider blocks inside their bands against the fp64-accumulated reference, teacher-forced"
    if defect:
        # one byte of every call: the low bit of one code, or of one scale -- the scales are held with the codes
        assert f" bytes, {passes} of them not the reference's  [band: bitwise]  FAIL" in judged, judged
        assert not checks.ok and lines[2].endswith(f"0 of 1 {inside}    FAIL"), checks.text()
    else:
        assert checks.ok, checks.text()
        assert f" bytes, 0 of them not the reference's  [band: bitwise]  PASS" in judged and lines[2].endswith(f"1 of 1 {inside}    PASS"), judged
    assert session.draft_tap is None and session.tap is None, "the hooks leave with the checks"
    # what the blocks are judged against: the drafter's own table on the reference stack, where every block is its chain
    reference = session.draft_reference_plan()
    assert (reference.stack, reference.sequences, reference.tokens, reference.provider_parts()) == ("reference", 1, 1, [])


@pytest.mark.parametrize("defect", ["", "id"])
def test_the_checks_judge_the_drafters_token_choice_by_the_bytes_of_its_ids(monkeypatch, defect):
    """The same checks where the row of the token choice is an entry's: every call of it is judged against the drafter's
    plan on the reference stack -- the reduction over a row and the read of the chosen column's id, as PyTorch launches
    them -- by the bytes of the ids it returns.  A stand-in that returns the id of the next column for one row of every
    call fails that line and the run's checks."""
    from model_samples import tie_out

    calls = []
    plain, session, prompts, stream = _session(monkeypatch, calls, defect=defect, entries=("draft.token_choice",))
    for plan in (session.draft_plan, session.draft_first_plan):
        assert [type(plan[name]).__name__ for name in plan.provider_parts()] == ["RowArgmaxDecodeBlock"], plan.provider_parts()
    first = len(calls)  # in front of the loop: the builds and the first launches, at both row counts
    _, schedule = _loop(session, prompts, stream)
    launched = [handed for kind, handed in calls[first:] if kind == "launch"]
    listed = session.drafter.listed_ids
    assert launched and all(tuple(handed["x"].shape[1:]) == (listed,) and handed["out"].dtype == handed["ids"].dtype for handed in launched)
    checks = tie_out.run_checks(session, prompt_tokens=4)
    lines = [line for line in checks.lines if line.startswith("  blocks  ")]
    assert len(lines) == 3 and lines[2].startswith("  blocks            the drafter's passes: "), checks.text()
    judged = next(line for line in checks.lines if line.strip().startswith("draft.token_choice"))
    at = checks.lines.index(lines[2])
    assert checks.lines[at + 1] == judged and checks.lines[at + 2] == f"    band bitwise: {tie_out.BANDS['bitwise']}"
    passes = 3 * len(schedule)  # one token choice ends each pass of a step, at one row; a pass over the prompt has no head
    assert judged.split()[1:3] == [str(passes), "calls"] and f"  {passes * 4:,} bytes, " in judged and "[band: bitwise]" in judged, judged
    assert len(launched) == passes, "the run itself made as many launches of the entry"
    inside = "provider blocks inside their bands against the fp64-accumulated reference, teacher-forced"
    if defect:
        # another id in every call: one byte of it or more
        assert judged.endswith(" of them not the reference's  [band: bitwise]  FAIL"), judged
        assert passes <= int(judged.split(" bytes, ")[1].split()[0]) <= 4 * passes, judged
        assert not checks.ok and lines[2].endswith(f"0 of 1 {inside}    FAIL"), checks.text()
    else:
        assert checks.ok, checks.text()
        assert f" bytes, 0 of them not the reference's  [band: bitwise]  PASS" in judged and lines[2].endswith(f"1 of 1 {inside}    PASS"), judged


def test_a_drafter_on_chains_alone_has_no_line_of_its_own_in_the_checks(monkeypatch):
    """The same run on the family's own table, in the tiny geometry: no entry's row serves a block of the drafter there,
    its plan is the chains and the lookup, the checks tap none of its calls and print no line for its passes."""
    from model_samples import tie_out
    from model_samples.qwen_dense import configs

    calls = []
    plain, session, prompts, stream = _session(monkeypatch, calls, entries=())
    assert session.drafter.provider_table == configs.DRAFTER_PROVIDERS, "the family's table: its entry rows name the published widths"
    assert session.draft_plan.provider_parts() == [] and session.draft_first_plan.provider_parts() == []
    _loop(session, prompts, stream)
    assert calls == [], "nothing of this run reached the entry"
    checks = tie_out.run_checks(session, prompt_tokens=4)
    assert checks.ok, checks.text()
    assert not any("the drafter's passes" in line for line in checks.lines) and len([line for line in checks.lines if line.startswith("  blocks  ")]) == 2


def test_the_checks_of_a_request_that_ends_at_its_first_new_token_ask_no_call_of_the_head(monkeypatch):
    """The checks of a run ask for a judged call of every block of the drafter's plan that a provider serves -- of the blocks
    a pass ran in front of a step they held.  The body of a pass runs in front of every prompt step but the first and in
    front of every verify step, its head in front of a verify step alone.  A drafter with one block of the body and the
    head's quantise on entries' rows (stand-ins), in a session on the CPU.  A request that ends at its first new token
    ran the body over its prompt and the head of no pass: its checks judge the body's block, ask nothing about the
    head's, and hold.  The checks of a run that made steps judge both.  With the passes run untapped the first fail by
    the body's block alone and the second by both: the rule is not relaxed for a block a pass ran."""
    import cudnn

    from model_samples import tie_out

    calls, both = [], ("draft.activation_quantize", "draft.head.quantize")
    monkeypatch.setattr(cudnn, "RowQuantizeFp4Decode", _head_entry(calls), raising=False)
    _, session, prompts, stream = _session(monkeypatch, calls, entries=both)
    assert [name for name, row in session.draft_plan.rows.items() if row.band != "same"] == list(both)
    assert session.draft_plan.rows["draft.head.quantize"].band == "row_quantize_fp4"
    of_the_passes = "  blocks            the drafter's passes: "
    inside = "provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
    unjudged = "was judged against its reference block, and the drafter's plan serves"

    def checked(whole):
        """One request on the session -- to its first new token, or a whole run -- and its checks: what they say of the passes."""
        session.reset(fresh=True)
        del calls[:]
        if whole:
            _loop(session, prompts, stream)
        else:
            session.read(session.prefill(prompts))
        steps, launched = session.record.count, [what for what, _ in calls]  # of the request alone: the checks replay it behind this line
        checks = tie_out.run_checks(session, prompt_tokens=4)
        return checks, steps, launched, [line[len(of_the_passes) :] for line in checks.lines if line.startswith(of_the_passes)]

    # the request ends at its first new token: three passes over the prompt, each a body, and no head
    ended, steps, launched, said = checked(whole=False)
    assert steps == 0 and launched == ["launch"] * 3, "no step behind the prompt, and no launch of the head's entry"
    assert ended.ok and ended.drafter_judged == both[:1] and said == [f"1 of 1 {inside}"], ended.text()
    assert not any(line.endswith("    FAIL") for line in ended.lines), ended.text()
    # a run that made steps behind its prompt: every pass in front of a verify step has a head, and both blocks are judged
    run, steps, launched, said = checked(whole=True)
    assert steps > 0 and "head launch" in launched
    assert run.ok and run.drafter_judged == both and said == [f"2 of 2 {inside}"], run.text()

    # the passes run untapped: a block a pass ran in front of a held step is owed a judged call, and no other block is
    class Untapped(tie_out.BlockTap):
        def __call__(self, name, layer, block, operands):
            if self.plan is session.draft_plan:
                return block(*operands)
            return super().__call__(name, layer, block, operands)

    monkeypatch.setattr(tie_out, "BlockTap", Untapped)
    ended, _, _, said = checked(whole=False)
    assert not ended.ok and ended.drafter_judged == (), ended.text()
    assert said[1:] == [f"no call of draft.activation_quantize {unjudged} it on a provider    FAIL"], ended.text()
    run, _, _, said = checked(whole=True)
    assert not run.ok and said[1:] == [f"no call of {', '.join(both)} {unjudged} them on a provider    FAIL"], run.text()


def test_the_drafters_cache_is_a_pool_of_pages_where_a_block_of_its_plans_asks_for_one(monkeypatch):
    """A session whose drafter's plans hold a block that asks for a paged cache builds the DRAFTER's cache as a pool of
    pages with tables of its own -- for the rows of a verify step and for one row -- and leaves the model's state as its
    own plans ask.  A pass takes the pool at its row count; the run's ids, the drafter's proposals and what its cache
    holds are those of the same run on a plain cache; the two lines that write the passes out a second time hold on the
    pool; the memory sentence counts whole pages and the tables; a pass of a third row count, and two blocks that ask
    for two pages, are named."""
    from model_samples import tie_out
    from model_samples.state import KvCache, PagedKvCache

    bf16, runs = torch.bfloat16, {}
    for page in (None, 4):
        plain, session, prompts, stream = _session(monkeypatch, [], entries=(), page=page)
        out, schedule = _loop(session, prompts, stream)
        assert out[:12] == stream[:12] and set(schedule) == {0, 1, 2, 3}
        runs[page] = (plain, session, session.record.proposals[: len(schedule)].clone(), schedule)
    (_, flat, flat_drafts, _), (plain, session, drafts, schedule) = runs[None], runs[4]
    cache, g = session.state.draft, session.drafter.geometry
    assert isinstance(flat.state.draft, KvCache) and flat.cache_page(drafter=True) is None and flat._paged(drafter=True) == {}
    assert isinstance(cache, PagedKvCache) and session.cache_page(drafter=True) == 4 and session._paged(drafter=True) == {"page": 4}
    assert session.cache_page() is None and all(isinstance(layer, KvCache) for layer in session.state.layers[1::2]), "the model's state is its own plans'"
    pages = -(-session.capacity // 4)
    assert (cache.page, cache.pages, cache.tokens, cache.sequences, cache.capacity) == (4, pages, 4, 1, session.capacity)
    assert tuple(cache.pool.shape) == (pages, g.attn_kv_heads, 4, 2 * g.attn_head_dim) and cache.table.blocks is None
    assert (cache.table.tokens, cache.table.first_token().tokens) == (4, 1) and cache.table is not session.state.table
    # the same run on either layout: the proposals, and every position the passes wrote, read through the accessors
    assert torch.equal(drafts, flat_drafts) and schedule == runs[None][3]
    held = session.state.position
    assert bytes(cache.keys(held, bf16).contiguous().view(torch.uint8).flatten().tolist()) == bytes(
        flat.state.draft.keys(held, bf16).contiguous().view(torch.uint8).flatten().tolist()
    )
    assert torch.equal(cache.values(held, bf16), flat.state.draft.values(held, bf16)) and cache.keys(held, bf16).abs().sum() > 0

    # a pass takes the cache at its rows per sequence: the pool itself at the rows of a verify step, its token-0 form at one
    assert cache.for_pass(4) is cache and (cache.for_pass(1).tokens, cache.for_pass(1).pool is cache.pool) == (1, True)
    assert cache.for_pass(1).table is cache.table.first_token() and flat.state.draft.for_pass(4).k is flat.state.draft.k
    assert (flat.state.draft.for_pass(4).tokens, flat.state.draft.sequences, flat.state.draft.capacity) == (4, 1, session.capacity)
    sentence = "^this attention cache has the position and slot tables of passes of 4 tokens per sequence and of 1; a pass of 2 was handed it$"
    with pytest.raises(ValueError, match=sentence):
        cache.for_pass(2)
    with pytest.raises(ValueError, match=sentence):
        hidden = torch.zeros((2, g.hidden), dtype=bf16)
        session.drafter.body(session._draft_call, session.draft_weights, cache, hidden, torch.zeros(2, dtype=torch.int32), 0)
    with pytest.raises(ValueError, match=rf"^the drafter's cache was built for {session.capacity} positions per sequence; this pass writes"):
        session.drafter.body(session._draft_call, session.draft_weights, cache, hidden[:1], torch.zeros(1, dtype=torch.int32), session.capacity)

    # the state's own book-keeping reaches the pool: a snapshot, a clear, a restore
    snap = session.state.snapshot()
    session.state.clear()
    assert not cache.pool.any()
    session.state.restore(snap)  # the position and the kept count with it: the checks below replay the record
    assert torch.equal(cache.pool, snap["draft"][0]) and cache.pool.any()

    # the passes written out a second time, at one row per position, on a pool of the same layout
    checks = tie_out.speculative_checks(session, plain, schedule)
    lines = {line.split("  ")[1].strip(): line for line in checks.lines if line.startswith(("  drafter cache", "  draft proposals"))}
    steps = len(schedule)
    assert lines["drafter cache"].startswith(f"  drafter cache     after the passes of {steps} of {steps} steps") and lines["drafter cache"].endswith("PASS")
    assert f"in {steps} of {steps} steps" in lines["draft proposals"] and lines["draft proposals"].endswith("PASS"), checks.text()

    # the arithmetic of the memory sentence is the cache that was built: whole pages, and the tables of both row counts
    drafter, capacity = session.drafter, session.capacity
    built = cache.pool.numel() * 2 + cache.table.bytes()
    assert drafter.cache_bytes(1, capacity, tokens=4, page=4) == built != drafter.cache_bytes(1, capacity)
    assert drafter.cache_bytes(1, capacity) == sum(t.numel() * 2 for t in flat.state.draft.tensors())
    assert session._drafter_bytes() - flat._drafter_bytes() == built - drafter.cache_bytes(1, capacity)
    listed = drafter.state(2, 9, "cpu", tokens=3, page=4, max_model_len=40)  # with the tables of a kernel that reads the pool through a page table
    assert listed.table.blocks is not None and drafter.cache_bytes(2, 9, tokens=3, page=4, max_model_len=40) == listed.pool.numel() * 2 + listed.table.bytes()
    with pytest.raises(ValueError, match="^a pass of the drafter has at least one row per sequence; got tokens=0$"):
        drafter.state(1, 9, "cpu", tokens=0, page=4)

    # two blocks of the drafter's plans that ask for two pages: a wrong table, named with the cache it is about
    session.draft_plan["draft.attention.core"].cache_page = 8
    with pytest.raises(ValueError, match="ask for two layouts of the drafter's attention cache -- .* a drafter has one cache, in one layout$"):
        session.cache_page(drafter=True)


def test_the_kernel_check_holds_the_first_pass_to_the_entrys_facts_at_the_rows_of_the_call(monkeypatch):
    """The sites of a step's passes when the drafter has both plans: the body of pass 0 carries the entry's facts at the
    rows of a verify step beside its facts at one row per sequence, the head and every later pass the facts at one row
    alone.  The kernel check holds a traced call to the facts of the rows it logged: a step behind the prompt (pass 0 at
    one row) and a step behind a verify step (pass 0 at that step's rows) both hold, and a launch whose grid is the other
    row count's is named with the shape the entry states for the call's rows.  The row's form is held at both."""
    from model_samples import census

    calls = []
    plain, session, prompts, stream = _session(monkeypatch, calls)
    drafter, one, first = session.drafter, session.draft_plan, session.draft_first_plan
    assert drafter.body_calls() == 15 and drafter.calls_per_pass() == 18
    plainly = census.passes(one, drafter, 3)
    sites = census.passes(one, drafter, 3, first=first)
    assert len(sites) == len(plainly) == 54 and [site.layer for site in sites] == [index for index in range(3) for _ in range(18)]
    at = [index for index, site in enumerate(sites) if site.block == "draft.activation_quantize"]
    assert at == [12, 30, 48] and all(not site.at_rows for site in plainly)
    assert [bool(site.at_rows) for site in sites] == [index == 12 for index in range(54)], "of pass 0's body, the one call an entry states its launch for"
    quantise = sites[12]
    assert quantise.facts.shape == _shape(1) and quantise.at_rows == ((4, census.Facts(quantise.facts.symbols, quantise.facts.form, _shape(4))),)
    assert quantise.facts_at(4).shape == _shape(4) and quantise.facts_at(1) is quantise.facts and quantise.facts_at(None) is quantise.facts
    assert sites[30].facts_at(4) is sites[30].facts, "a later pass runs at one row per sequence: its site names no other row count"
    assert census.passes(one, drafter, 3, first=one) == plainly and census.passes(one, drafter, 0, first=first) == []
    assert census.check_forms(sites) == []

    symbol = quantise.facts.symbols[0]

    def step(rows):
        """The launch records of the three passes of a step whose first pass's body ran at ``rows`` rows, and their call log."""
        records, log = [], []
        for index in range(3):
            body = rows if index == 0 else 1
            for place, site in enumerate(sites[:18]):
                count = body if place < 15 else 1
                log.append(census.Call(site.block, index, count, "cudnn.RowQuantizeFp8Decode #1" if place == 12 else "", site.form if place == 12 else ()))
                for kernel in site.kernels:
                    if kernel.relation != "exact":
                        continue
                    name, shape = (symbol, _shape(count)) if place == 12 else (GATHER, ((1, 1, 1), (128, 1, 1), 0))
                    records.append(census.Launch(name, "kernel", 0.0, 0.5, *shape, 32))
        return records, log

    behind_prompt, behind_verify = step(1), step(4)
    held = census.compare([behind_prompt[0], behind_verify[0]], sites, [behind_prompt[1], behind_verify[1]])
    assert held.ok and held.failures == [], held.sentences()
    # the launch of pass 0 with the grid of one row, in a step whose call logged four: named, with what the entry states for four
    wrong = census.compare([behind_prompt[0]], sites, [behind_verify[1]])
    assert not wrong.ok and len(wrong.failures) == 1
    assert wrong.failures[0][1] == (
        "draft.activation_quantize (layer 0) launched row_quantize_fp8 with grid (1, 1, 1), block (128, 1, 1), shared memory 16 B; "
        "cudnn.RowQuantizeFp8Decode states grid (4, 1, 1), block (128, 1, 1), shared memory 16 B"
    ), wrong.failures
    # ... and the other way round; without a call log a step is held to the facts at one row per sequence
    assert not census.compare([behind_verify[0]], sites, [behind_prompt[1]]).ok
    assert census.compare([behind_prompt[0]], sites).ok and not census.compare([behind_verify[0]], sites).ok
    # the row's form is held at both row counts: an entry that states another form at the rows of a verify step is named, once
    other = dict(quantise.facts.form, PDL=True)
    moved = [replace(site, at_rows=((4, census.Facts(site.facts.symbols, other, _shape(4))),)) if site.at_rows else site for site in sites]
    assert census.check_forms(moved) == ["draft.activation_quantize: the row's form says PDL False, cudnn.RowQuantizeFp8Decode states PDL True for this run"]
    # an entry that states no launch at the rows of a verify step: a wrong table, on the site of pass 0
    monkeypatch.setattr(type(first["draft.activation_quantize"]._build("cpu")), "limit", 3)
    declined = census.passes(one, drafter, 3, first=first)
    assert declined[12].wrong == "this stand-in serves 1 to 3 rows per call; got 4" and not declined[30].wrong and not declined[12].at_rows
    assert census.check_forms(declined) == [
        "draft.activation_quantize: cudnn.RowQuantizeFp8Decode states no launch for this run (this stand-in serves 1 to 3 rows per call; got 4): "
        "the provider table is wrong"
    ]


def test_the_kernel_check_lists_the_window_behind_a_token_choice_on_an_entry(monkeypatch):
    """Behind the last pass of a step the loop forms the window of the verify step -- the proposals side by side, then the
    kept token in front of them: concatenations of PyTorch's own, between the last pass's token choice and the model's
    lookup.  A token choice on its chain declares PyTorch's kernels there itself.  A token choice on an entry is an exact
    kernel, and so is the lookup behind it: the site of the LAST pass's token choice then carries the loop's host path, so
    a step with the window's launches holds -- and the same launch behind an earlier pass is a kernel no row declares."""
    from model_samples import census

    plain, session, prompts, stream = _session(monkeypatch, [], entries=("draft.activation_quantize", "draft.token_choice"))
    passes = census.passes(session.draft_plan, session.drafter, 3, first=session.draft_first_plan)
    choice = [index for index, site in enumerate(passes) if site.block == "draft.token_choice"]
    assert choice == [17, 35, 53] and session.draft_plan.rows["draft.token_choice"].key == "fe.row_argmax_decode"
    assert [[kernel.relation for kernel in passes[index].kernels] for index in choice] == [["exact"], ["exact"], ["exact", "host"]]
    assert passes[53].kernels[1] is census.WINDOW and census.WINDOW == census.Kernel("pytorch", "PyTorch", "host")
    sites = passes + census.expected(session.plan, session.model)
    assert sites[54].block == "embedding" and [kernel.relation for kernel in sites[54].kernels] == ["exact"]
    cat = "void at::native::(anonymous namespace)::CatArrayBatchedCopy_contig<at::native::(anonymous namespace)::OpaqueType<4u>, unsigned int, 2, 64, 64>(...)"

    def step(behind):
        """The launch records of one step: the exact kernels of every call in wiring order and, behind the calls ``behind``
        names (site index -> count), that many concatenations."""
        records = []
        for index, site in enumerate(sites):
            for kernel in site.kernels:
                if kernel.relation == "exact":
                    name, shape = (site.facts.symbols[0], site.facts.shape) if site.facts is not None else (GATHER, ((1, 1, 1), (128, 1, 1), 0))
                    records.append(census.Launch(name, "kernel", 0.0, 0.5, *shape, 32))
            records += [census.Launch(cat, "kernel", 0.0, 0.5, (1, 1, 1), (128, 1, 1), 0, 32)] * behind.get(index, 0)
        return records

    assert census.check_forms(sites) == []
    bare, held = census.compare([step({})], sites), census.compare([step({53: 2})], sites)
    assert bare.ok and held.ok, held.sentences()
    assert held.launches[0] == bare.launches[0] + 2 and held.families["pytorch"][0] == bare.families["pytorch"][0] + 2
    early = census.compare([step({17: 1, 53: 2})], sites)
    assert len(early.failures) == 1 and early.failures[0][1].endswith(
        " between draft.token_choice (layer 0) and draft.embedding (layer 1): a kernel of the fallback family pytorch, which no row there declares; "
        "nothing may sit between two exact rows"
    ), early.sentences()

    # a token choice on its chain: the row's own entry declares the family, and its sites are the row's in every pass
    chains = _session(monkeypatch, [])[1]
    on_chain = census.passes(chains.draft_plan, chains.drafter, 3)
    assert chains.draft_plan.rows["draft.token_choice"].key != "fe.row_argmax_decode"
    assert [kernel.relation for kernel in on_chain[53].kernels] == ["fallback"] and on_chain[53].kernels == on_chain[17].kernels


def test_the_kernel_check_lists_the_launch_in_front_of_a_token_choice_that_keeps_the_end_tokens_out(monkeypatch):
    """A session that keeps the end tokens out of its drafter's proposals -- a run that forces its count of new tokens --
    forms, in front of every token choice of a pass, the logits without those ids: one launch of PyTorch's own, between
    the call in front of the token choice and the token choice.  A token choice on an entry is an exact kernel: its site
    of EVERY pass then carries the session's host path (``census.passes(kept_out=True)``, which a session hands its own
    word to), so a step with that launch holds -- and where the word is not given, the same launch in front of an exact
    token choice behind an exact kernel is a kernel no row declares.  A token choice on its chain declares PyTorch's
    kernels itself, and its sites are the row's with the word and without it."""
    from model_samples import census

    plain, session, prompts, stream = _session(monkeypatch, [], entries=("draft.activation_quantize", "draft.token_choice"))
    assert session.end_tokens_out is False and session.draft_kept_out is None, "a session that was not told keeps nothing out"
    bare = census.passes(session.draft_plan, session.drafter, 3, first=session.draft_first_plan)
    told = census.passes(session.draft_plan, session.drafter, 3, first=session.draft_first_plan, kept_out=True)
    choice = [index for index, site in enumerate(told) if site.block == "draft.token_choice"]
    assert choice == [17, 35, 53]
    assert [[kernel.relation for kernel in told[index].kernels] for index in choice] == [["exact", "host"], ["exact", "host"], ["exact", "host", "host"]]
    assert told[17].kernels[1] is census.CHOICE_LOGITS and told[53].kernels[1:] == (census.CHOICE_LOGITS, census.WINDOW)
    assert census.CHOICE_LOGITS == census.Kernel("pytorch", "PyTorch", "host")
    assert [site for index, site in enumerate(told) if index not in choice] == [site for index, site in enumerate(bare) if index not in choice]
    assert census.recorded_passes(session.draft_plan, session.drafter, 3, None, True) == census.passes(session.draft_plan, session.drafter, 3, kept_out=True)
    select = (
        "void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespace)::where_kernel_impl(...)>(...)>(...)"
    )

    def step(sites, front):
        """The launch records of one step on ``sites``: the exact kernels of every call in wiring order and, in front of
        the calls ``front`` names (site index -> count), that many selects of PyTorch's own."""
        records = []
        for index, site in enumerate(sites):
            records += [census.Launch(select, "kernel", 0.0, 0.5, (1, 1, 1), (128, 1, 1), 0, 32)] * front.get(index, 0)
            for kernel in site.kernels:
                if kernel.relation == "exact":
                    name, shape = (site.facts.symbols[0], site.facts.shape) if site.facts is not None else (GATHER, ((1, 1, 1), (128, 1, 1), 0))
                    records.append(census.Launch(name, "kernel", 0.0, 0.5, *shape, 32))
        return records

    model = census.expected(session.plan, session.model)
    with_word = told + model
    assert census.check_forms(with_word) == []
    quiet, held = census.compare([step(with_word, {})], with_word), census.compare([step(with_word, {17: 1, 35: 1, 53: 1})], with_word)
    assert quiet.ok and held.ok, held.sentences()
    assert held.launches[0] == quiet.launches[0] + 3 and held.families["pytorch"][0] == quiet.families["pytorch"][0] + 3

    # the head of a pass on an exact kernel, as the table of a checkpoint has it (the library's multiply), stated here with the
    # facts of the token choice's own entry: the select then stands between two exact kernels, and only the word declares it
    def on_a_kernel(sites):
        return [replace(site, kernels=sites[17].kernels[:1], facts=sites[17].facts) if site.block == "draft.head" else site for site in sites]

    said, unsaid = on_a_kernel(told) + model, on_a_kernel(bare) + model
    assert [[kernel.relation for kernel in said[index - 1].kernels] for index in choice] == [["exact"]] * 3
    selects = {17: 1, 35: 1, 53: 1}
    held = census.compare([step(said, selects)], said)
    assert held.ok, held.sentences()
    refused = census.compare([step(unsaid, selects)], unsaid)
    assert [sentence.split(" between ", 1)[1] for _, sentence in refused.failures] == [
        f"draft.head (layer {index}) and draft.token_choice (layer {index}): a kernel of the fallback family pytorch, which no row there declares; "
        "nothing may sit between two exact rows"
        for index in (0, 1)  # the last pass's token choice carries the window's host path, which is the same family
    ], refused.sentences()

    # a token choice on its chain: the row's own entry declares the family, with the word and without it
    chains = _session(monkeypatch, [])[1]
    assert chains.draft_plan.rows["draft.token_choice"].key != "fe.row_argmax_decode"
    assert census.passes(chains.draft_plan, chains.drafter, 3, kept_out=True) == census.passes(chains.draft_plan, chains.drafter, 3)


def test_a_session_hands_the_kernel_check_its_own_word_about_the_drafters_proposals(monkeypatch):
    """The sites a session's traced pass is held against are the session's own statement: one that keeps an end token out
    of its drafter's proposals -- told so, with an end token in the list its drafter's head is cut to -- makes the launch
    in front of every token choice of a pass, and the sites of its traced pass list it in every pass.  A session that
    was not told lists none, and neither does one that was told and whose list holds no end token: it makes no such
    launch, so its kernel check allows none."""
    from model_samples import census

    entries = ("draft.activation_quantize", "draft.token_choice")

    def traced_passes(ends):
        _, session, prompts, stream = _session(monkeypatch, [], entries=entries, ends=ends)
        _loop(session, prompts, stream)
        session.trace(2, records=True)  # on the CPU nothing is observed: what the pass would be held against is kept
        assert session.traced is not None and session.traced.missing
        count = session.draft_tokens * session.drafter.calls_per_pass()
        assert session.traced.sites[count:] == census.expected(session.plan, session.model)
        return session, session.traced.sites[:count]

    untold, bare = traced_passes(None)
    assert untold.end_tokens_out is False and untold.draft_kept_out is None
    listed = untold.draft_weights.head_ids.tolist()
    inside, outside = listed[0], next(index for index in range(untold.model.geometry.vocab) if index not in set(listed))

    told, sites = traced_passes((inside,))
    assert told.end_tokens_out is True and told.draft_kept_out is not None
    assert told.draft_weights.head_ids[told.draft_kept_out[0].nonzero().flatten()].tolist() == [inside]
    assert sites == census.passes(told.draft_plan, told.drafter, 3, first=told.draft_first_plan, kept_out=True)
    choice = [index for index, site in enumerate(sites) if site.block == "draft.token_choice"]
    assert choice == [17, 35, 53] and all(sites[index].kernels[1] is census.CHOICE_LOGITS for index in choice), "the launch, listed in every pass"
    assert [[kernel.relation for kernel in sites[index].kernels] for index in choice] == [["exact", "host"], ["exact", "host"], ["exact", "host", "host"]]
    assert bare == census.passes(untold.draft_plan, untold.drafter, 3, first=untold.draft_first_plan)
    assert [[kernel.relation for kernel in bare[index].kernels] for index in choice] == [["exact"], ["exact"], ["exact", "host"]], "the window alone"

    nothing, none = traced_passes((outside,))
    assert nothing.end_tokens_out is True and nothing.kept_out is not None and nothing.draft_kept_out is None, "the list holds no end token"
    assert none == bare, "no launch is made in front of the drafter's token choice, and none is listed"


def test_a_run_says_which_blocks_of_its_drafter_a_provider_served(monkeypatch):
    """The two sentences of ``run.py --draft-tokens N`` about its drafter.  The first line of a run on a checked stack says
    that the drafter runs on the rows of its own table -- the plan, printed below it, decides them -- and the last line of
    its report counts every block of a pass once -- the blocks a provider's kernel served, by name, the chains, and the
    blocks that are PyTorch's own launches, which a recorded step can hold (the lookup, SiLU x up, and the token choice
    over a list no entry serves), by name; where the plan put every block of the drafter on its chain the last line is the
    sentence of a drafter on reference blocks.  A chain is said to have no kernel row in this run, not that no kernel
    exists."""
    monkeypatch.setattr(sys, "path", list(sys.path))  # the program puts its folder, samples/models, on the path
    spec = importlib.util.spec_from_file_location("model_sample_run_drafter_kernels", MODELS / "run.py")
    sample = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sample)
    assert sample.DRAFTER_BY_TABLE == "the drafter runs on the rows of its own table" and sample.DRAFTER_ON_CHAINS == "the drafter runs on reference blocks"

    calls = []
    _, session, prompts, stream = _session(monkeypatch, calls)
    judged, unrowed = ("draft.activation_quantize",), "the drafter's table names no kernel for them in this run"
    every = (
        "the drafter ran 1 of its 13 blocks on provider kernels (draft.activation_quantize: judged against the reference on the line of the "
        f"drafter's passes), 9 on reference chains ({unrowed}) and 3 on PyTorch's own launches, which a recorded step can hold (draft.embedding, "
        "draft.silu_mul, draft.token_choice)"
    )
    assert sample._drafter_line(session, judged, tuple(session.draft_plan)) == every

    # "ran" follows the calls a pass of the run made (``Session.draft_called``), not the plan.  The load's warm-up step called every
    # block and is no request's; a request that ends at its first new token behind a prompt of one token makes no pass ...
    def said(judged=judged):
        return sample._drafter_line(session, judged, tuple(session.draft_called))

    assert session.draft_called == set() and len(session.draft_plan) == 13
    session.read(session.prefill([prompts[0][:1]]))
    assert session.draft_called == set() and session.record.count == 0
    nothing = (
        "the drafter made no pass in this run and none of its blocks was called: its plan selected provider kernels for 1 of its 13 blocks "
        f"(draft.activation_quantize), reference chains for 9 ({unrowed}) and PyTorch's own launches for 3 (draft.embedding, draft.silu_mul, "
        "draft.token_choice)"
    )
    assert (
        said(()) == nothing == sample._drafter_line(session, judged) and "ran" not in nothing
    ), "a caller that hands no called block over is told that none ran"
    # ... behind a longer prompt it makes the passes over the prompt, which have no head: the three blocks of the head are named as not called ...
    session.reset(fresh=True)
    session.read(session.prefill(prompts))
    head = ("draft.head.quantize", "draft.head", "draft.token_choice")
    assert session.draft_called == set(session.draft_plan) - set(head) and session.record.count == 0
    assert said() == (
        "the drafter ran 1 of its 13 blocks on provider kernels (draft.activation_quantize: judged against the reference on the line of the "
        f"drafter's passes), 7 on reference chains ({unrowed}) and 2 on PyTorch's own launches, which a recorded step can hold (draft.embedding, "
        "draft.silu_mul); no pass of this run called the other 3 blocks of its plan (draft.head.quantize, draft.head, draft.token_choice)"
    )
    # ... and a run with a step behind its prompt called every block: the sentence of a run, as it was
    session.reset(fresh=True)
    _loop(session, prompts, stream)
    assert session.draft_called == set(session.draft_plan) and said() == every

    _, chains, _, _ = _session(monkeypatch, calls, entries=())
    on_chains = f"the drafter ran on reference blocks: none of its blocks was compared with a provider ({unrowed})"
    assert sample._drafter_line(chains, called=tuple(chains.draft_plan)) == on_chains
    assert sample._drafter_line(chains, called=tuple(name for name in chains.draft_plan if name not in head)) == (
        on_chains + "; no pass of this run called the other 3 blocks of its plan (draft.head.quantize, draft.head, draft.token_choice)"
    )
    assert chains.draft_called == set() and sample._drafter_line(chains) == (
        "the drafter made no pass in this run and none of its blocks was called: its plan selected no provider kernel, reference chains for 10 "
        f"({unrowed}) and PyTorch's own launches for 3 (draft.embedding, draft.silu_mul, draft.token_choice)"
    )


# =================================================================================================
# the kernel rows that take or form one scale per row (on the stated facts of compute capability 10.0)
# =================================================================================================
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
    """The drafter's plan on the stated facts of compute capability 10.0, at ``tokens`` rows -- 1: the plan of one row per
    sequence; more: the plan of a verify step's rows, which serves the body of the first pass behind one.  The table is
    the drafter's with the four blocks under test as it has them and every other block on its row of the reference
    stack: the entries of those other blocks have no stand-in here."""
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.qwen_dense import configs

    table = {
        name: rows if name in ON_KERNELS else [replace(next(row for row in rows if "reference" in row.stacks), stack=configs.EVERY)]
        for name, rows in drafter.provider_table.items()
    }
    facts = DeviceFacts((10, 0), "stated device", 148, total_bytes, total_bytes)
    options = {"device": "cpu", "check_kernels": True, **options}
    return plan(table, drafter.regimes, facts, 1, tokens, stack, model=drafter, options=options, source=drafter.table_source)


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


@pytest.mark.parametrize("band", ["norm_row_fp8", "gate_row_fp8"])
def test_row_scales_of_other_rows_than_the_twins_fail_their_block(band):
    """The judge of a row-scaled entry holds a call to one scale per row of its twin.  A call of ONE row that hands scales of
    no row is compared with nothing -- no scale, and under no scale no code --, and one that hands the scales of two
    rows is held to codes its twin never made: each fails its block, read from the block line of a run.  The same
    call with its one scale holds, whichever shape the scale has."""
    from model_samples import tie_out
    from model_samples.providers import torch_ref

    nearest = torch.tensor([[448.0, 1.0546875, 0.5]], dtype=BF16)  # ONE row, at scale 1
    other = torch.tensor([[448.0, 1.0703125, 0.5]], dtype=BF16)
    margin = torch.tensor([[float("inf"), 50.0, float("inf")]], dtype=torch.float64)
    limit = {"limit": torch.tensor([[0.0, 60.0, 0.0]], dtype=torch.float64)} if band == "gate_row_fp8" else {}
    twin = SimpleNamespace(bracket=(nearest, other, margin), outputs=("codes", "scales"), **limit)
    one = torch.ones(1, dtype=torch.float32)
    codes = torch_ref.fp8_row_codes(nearest, one)

    def judged(scales):
        stats = tie_out.BlockStats(band)
        stats.calls = 1
        tie_out.BlockTap._judge(stats, (codes, scales), (codes, one), [], [], 0, twin)
        held, _, lines = tie_out._block_lines(SimpleNamespace(calls=1, stats={"a block": stats}), "fp64")
        return stats, held, lines[1]

    for what, scales in (("of no row", one[:0]), ("of two rows", torch.ones(2))):
        stats, held, line = judged(scales)
        assert not stats.ok and not held and line.endswith(f"[band: {band}]  FAIL"), (what, line)
        assert (stats.outside, stats.blocks, stats.total_bytes) == (1, 0, 0), (what, line)
    for what, scales in (("the twin's", one), ("the twin's, as a column", one.reshape(1, 1))):
        stats, held, line = judged(scales)
        assert stats.ok and held and line.endswith(f"[band: {band}]  PASS"), (what, line)
        assert (stats.outside, stats.blocks, stats.blocks_equal, stats.total_bytes, stats.equal_bytes) == (0, 1, 1, 3, 3), (what, line)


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
    in that order; the claim, the first use and the compile stage of the drafter's two plans -- one row per sequence, and
    the rows of a verify step -- ask each for its row count, on the same entries; the call log reads the instance that
    served.  Every decline is a sentence of its own."""
    from model_samples import census
    from model_samples.providers import ROW_QUANT, Quant, fe, torch_ref
    from model_samples.qwen_dense import configs
    from model_samples.weights import Dequantized, ScaledTensor, quantize_fp8, quantize_fp8_per_row

    entries = _stand_ins(monkeypatch)
    drafter, weights = _drafter()
    plan = _plan(drafter, total_bytes=1 << 30)  # a device with memory: the claim is asked, at the plan's rows
    assert {name: type(plan[name]).__name__ for name in ON_KERNELS} == {
        "draft.pre_fc_norm": "NormPairQuantDecodeBlock",
        "draft.projection": "Fp8ProjectionDecodeBlock",
        "draft.norm_quantize": "AddNormQuantDecodeBlock",
        "draft.gate_quantize": "AttentionGateRowQuantDecodeBlock",
    }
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

    # the first use and the compile stage of the drafter's two plans, one row per sequence and the rows of a verify step, on
    # the same entries: the multiply's kernel once per count and site, a row-wise kernel one for every count
    first = _plan(drafter, tokens=4, total_bytes=1 << 30)
    assert len(entries["multiply"].built) == 5 and len(entries["norm"].built) == 2 and len(entries["pair"].built) == len(entries["gate"].built) == 1
    plan.first_use()
    first.first_use()
    assert all(entry.calls == [("compile", 1), ("compile", 4)] for entry in entries["multiply"].built), "the row count is part of that kernel"
    assert entries["pair"].built[0].calls == entries["gate"].built[0].calls == [("compile", None)] * 2 and all(
        e.calls == [("compile", None)] * 2 for e in entries["norm"].built
    )
    for name in ON_KERNELS:
        plan[name].compile(1, 1)
        first[name].compile(1, 4)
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
        fe.AttentionGateRowQuantDecodeBlock(plan.rows["draft.gate_quantize"], drafter, plan.facts, {"device": "cpu"}).check_support(1, 4)
    # the merge rule is not asked of a per-channel-row row: it reads the scale of every weight row
    fe.Fp8ProjectionDecodeBlock(plan.rows["draft.projection"], drafter, plan.facts, {"device": "cpu", "merge_rule": "per_row"}).check_support(1, 1)


def test_a_compiler_the_entry_declines_on_compute_capability_10_7_is_the_installations(monkeypatch):
    """The entries of the norm pair, of the gate and of the multiply ask one thing more of the installation on compute
    capability 10.7 than on the other classes they serve: a CuTe DSL whose compiler is CUDA 13.4 or later (their pages).
    Their adapters ask the same question.  So a typed decline of the entry's build is the installation's there: at the
    first use, while the run is planned, the entry's own sentence -- a SKIP -- and at load, behind the plan, an error
    that says whose the decline is.  With that compiler, or on a class either flavour of the CuTe DSL serves, the same
    decline is no answer about the installation an adapter can name: an ERROR about what the adapter built.  A CuTe DSL
    that does not say which compiler it bound is not unmet by that for the multiply, whose entry declines nothing on a
    value it could not read.

    Each adapter is built on its row, on the stated facts of a class, without a plan: the question is the adapter's, and
    it is asked whichever classes the row names."""
    import cudnn.frost

    pytest.importorskip("cutlass", reason="the CuTe DSL is not installed: this case states the compiler a CuTe DSL bound on the DSL's own module")
    import cutlass.base_dsl.version_info as dsl_version

    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe

    entries = _stand_ins(monkeypatch)
    drafter, _ = _drafter()
    decline, recorded = [""], _StandIn.compile

    def build(self, rows=None):  # the entry's build: recorded as the stand-in records it, then the entry's typed decline
        recorded(self, rows)
        if decline[0]:
            raise NotImplementedError(decline[0])

    monkeypatch.setattr(_StandIn, "compile", build)
    monkeypatch.setattr(cudnn.frost, "cutedsl_runtime_available", lambda cc=None: True)  # the part's target is there on every class
    table = drafter.provider_table
    adapters = (
        ("draft.pre_fc_norm", fe.NormPairQuantDecodeBlock, "cudnn.NormPairQuantDecode", "pair", "the norm pair + quantize decode step"),
        (
            "draft.gate_quantize",
            fe.AttentionGateRowQuantDecodeBlock,
            "cudnn.AttentionGateRowQuantDecode",
            "gate",
            "the attention gate + row quantize decode step",
        ),
        ("draft.projection", fe.Fp8ProjectionDecodeBlock, "cudnn.Fp8ProjectionDecode", "multiply", "the FP8 projection decode kernel"),
    )
    cases = (  # (compute capability, SMs, the compiler the CuTe DSL bound, whether the adapter can name an unmet requirement)
        ((10, 7), 212, (12, 9), True),
        ((10, 7), 212, (13, 3), True),
        ((10, 7), 212, (13, 4), False),
        ((10, 7), 212, (14, 0), False),
        ((10, 0), 148, (12, 9), False),  # either flavour serves 10.0 and 10.3: there the flavour explains nothing
        ((10, 3), 152, (12, 9), False),
    )
    for block, adapter, entry, stand_in, name in adapters:
        row = table[block][0]
        assert row.key.startswith("fe.") and not row.fallback, f"{block}: its kernel row"
        needs = f"{name} on compute capability 10.7 requires a CuTe DSL whose compiler is CUDA 13.4 or later"

        def made(cc, sms):  # the adapter of a run on a real device of that class: the claim holds, nothing is built yet
            monkeypatch.setattr(fe, "_ENTRIES", {})
            entries[stand_in].built = []
            block_ = adapter(row, drafter, DeviceFacts(cc, "stated device", sms, 1 << 30, 1 << 30), {"device": "cpu"})
            block_.check_support(1, 1)
            return block_

        for cc, sms, compiler, unmet in cases:
            monkeypatch.setattr(dsl_version, "CUDA_VERSION", SimpleNamespace(major=compiler[0], minor=compiler[1]))
            # while the run is planned: the entry's own sentence where the adapter can name the requirement, else the adapter's
            decline[0] = needs
            planned = made(cc, sms)
            with pytest.raises(NotImplementedError if unmet else ValueError) as declined:
                planned.first_use(1, 1)
            own = needs if unmet else f"{entry} declined the operands this adapter built for its first use: {needs}"
            assert str(declined.value) == own, (block, cc, compiler)
            assert [kind for built in entries[stand_in].built for kind, *_ in built.calls] == ["compile"], f"{block}: declined by the first build"
            # behind the plan nothing skips: the same decline at load is an error of the run, and its sentence says whose it is
            decline[0] = ""
            loaded = made(cc, sms)
            loaded.first_use(1, 1)
            decline[0] = needs
            with pytest.raises(RuntimeError) as declined:
                loaded.compile(1, 1)
            whose = "declines this installation at" if unmet else "declined the operands this adapter built for"
            assert str(declined.value) == f"{entry} {whose} its first launch: {needs}", (block, cc, compiler)
            assert type(declined.value.__cause__) is NotImplementedError and str(declined.value.__cause__) == needs, "raised from the entry's own decline"
        decline[0] = ""
    # a CuTe DSL that does not say which compiler it bound: the multiply's entry declines nothing by that, and its adapter's
    # question does not raise -- a decline there is about what the adapter built
    multiply = adapters[-1]
    needs = "the FP8 projection decode kernel is written on cutlass.cute.experimental; the installed CuTe DSL does not export tma_load"
    with monkeypatch.context() as installed:
        installed.delattr(dsl_version, "CUDA_VERSION")
        monkeypatch.setattr(fe, "_ENTRIES", {})
        block_ = multiply[1](table[multiply[0]][0], drafter, DeviceFacts((10, 7), "stated device", 212, 1 << 30, 1 << 30), {"device": "cpu"})
        block_.check_support(1, 1)
        decline[0] = needs
        with pytest.raises(ValueError) as declined:
            block_.first_use(1, 1)
    assert str(declined.value) == f"cudnn.Fp8ProjectionDecode declined the operands this adapter built for its first use: {needs}"


def test_a_pass_of_the_drafter_on_its_kernel_rows_is_judged_block_by_block(monkeypatch):
    """One pass of the drafter through the plan of the stack ``native`` -- nine calls on the stand-in entries, nine on their
    chains -- under the tap of a run's checks, against the drafter's plan on the reference stack: every kernel block is
    judged against its twin inside its band, at one row and at the rows of a first pass; the chains are not judged.  A
    stand-in that rounds twice, one that exchanges the two scale vectors and one that forms the scale from the wrong
    half each fail the block they are in, and no other."""
    from model_samples import tie_out

    _stand_ins(monkeypatch)
    drafter, weights = _drafter()
    plans, reference = {1: _plan(drafter), 3: _plan(drafter, tokens=3)}, _plan(drafter, "reference")

    def judged(rows: int, position: int = 0):
        plan = plans[rows]  # the plan of the call's rows, as a session picks it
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
            facts = site.facts_at(call.rows) if site.facts is not None else None
            name, shape = (GATHER, ((1, 1, 1), (128, 1, 1), 0)) if facts is None else (facts.symbols[0], facts.shape)
            if wrong is not None:
                name, shape = wrong(index, name, shape)
            records.append(Launch(name, "kernel", float(len(records)), len(records) + 0.5, *shape))
    return records + [Launch(HOST_READ, "copy", float(len(records)), len(records) + 0.5, bytes=48)]


def test_the_kernel_check_of_a_pass_whose_first_pass_has_more_rows(monkeypatch):
    """The body of the first pass of a step behind a verify step runs on every row of that step, behind the prompt on one
    row per sequence, and the drafter has a plan at each.  The sites of pass 0 carry the entries' facts at the wide count
    beside the facts at one row, and a logged call is held to the facts of ITS rows: a row-wise kernel's grid is its row
    count, and the multiply is another kernel per count.  A wide first pass launched with the one-row kernel, a one-row
    first pass with the wide grid, and the sites made without the plan of the wide count each fail by name."""
    from model_samples import census
    from model_samples.census import Call

    _stand_ins(monkeypatch)
    drafter, _ = _drafter()
    plan, first = _plan(drafter), _plan(drafter, tokens=4)
    narrow, sites = census.passes(plan, drafter, 2), census.passes(plan, drafter, 2, first=first)
    assert len(sites) == len(narrow) == 36 and [site.layer for site in sites] == [0] * 18 + [1] * 18
    on_entries = [index for index, site in enumerate(sites[:18]) if site.block in ON_KERNELS]
    assert len(on_entries) == 9 and all(
        [rows for rows, _ in sites[index].at_rows] == [4] for index in on_entries
    ), "the nine calls of the first pass, at its rows"
    assert all(not site.at_rows for index, site in enumerate(sites) if index not in on_entries) and all(not site.at_rows for site in narrow)
    assert all(site.facts == other.facts and site.form == other.form and not site.wrong for site, other in zip(sites, narrow)), "the plan's facts stay"
    assert census.passes(plan, drafter, 2, first=plan) == narrow, "a first pass at the plan's rows adds nothing"
    pair, qkv = sites[1], sites[4]
    assert (pair.block, qkv.block, qkv.site) == ("draft.pre_fc_norm", "draft.projection", "qkv")
    assert pair.facts.shape[0] == (1, 1, 1) and pair.facts_at(4).shape[0] == (4, 1, 1) and pair.facts.symbols == pair.facts_at(4).symbols
    assert qkv.facts.symbols != qkv.facts_at(4).symbols and qkv.facts.shape == qkv.facts_at(4).shape, "the multiply: another kernel, the same grid"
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

    body = drafter.body_calls()

    def log(first_rows):
        """The call log of a step: the body of pass 0 at ``first_rows`` rows, its head and every later pass at one row."""
        return [Call(site.block, site.layer, first_rows if index < body else 1, "", tuple(site.form)) for index, site in enumerate(sites)]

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
    # the sites made without the plan of the wide count hold a wide first pass to the facts of one row: the check fails
    untold = census.compare([_pass_step(sites, behind_verify)], narrow, [behind_verify])
    assert not untold.ok and len(untold.failures) == 9, "each of the nine calls of the first pass"
    assert len(untold.sentences(40)) == 8, "the two norms of a pass fail with one sentence, said once"
    # an entry that states no launch for the wide count: a wrong table, said on the site
    monkeypatch.setattr(_Gate, "limit", 3)
    declined = [site for site in census.passes(plan, drafter, 2, first=first) if site.wrong]
    assert [(site.block, site.layer) for site in declined] == [("draft.gate_quantize", 0)] and "serves at most 3 rows" in declined[0].wrong
    assert census.check_forms(declined)[0].startswith("draft.gate_quantize: cudnn.AttentionGateRowQuantDecode states no launch for this run")


# ------------------------------------------------------------------------------------------------- the session's plans
def _on_stated_facts(monkeypatch, asked=None, total_bytes=1 << 36):
    """``Session._resolve`` answers for a drafter on the stated facts of the class the kernel rows serve -- a host has no such
    device -- and for the model as it does.  ``asked`` gathers ``(tokens, overrides, stack)`` of every plan of a drafter.
    The facts state a device with memory, as a real one has: an adapter then asks its entry for the launch of the plan's
    rows (the claim of its row), which facts without memory never reach."""
    from model_samples import Session, blocks

    own_resolve = Session._resolve

    def stated(self, tokens, model=None, overrides=None, stack=None, **more):
        if model is None or model is not self.drafter:
            return own_resolve(self, tokens, model, overrides, stack, **more)
        if asked is not None:
            asked.append((tokens, dict(overrides), stack))
        facts = blocks.DeviceFacts((10, 0), "stated device", 148, total_bytes, total_bytes)
        options = {"device": "cpu", **more}
        return blocks.plan(model.provider_table, model.regimes, facts, self.sequences, tokens, stack or self.stack, overrides, model=model, options=options)

    monkeypatch.setattr(Session, "_resolve", stated)


def test_the_plans_of_a_sessions_drafter_serve_every_pass_with_one_row_per_block(monkeypatch):
    """A session resolves its drafter's table at one row per sequence and at the rows of a verify step, and the two plans
    hold one row per block.  Where the first pass behind a verify step has more rows than a kernel row serves, the block
    is on its chain in every pass -- the multiply from 33 rows, the gate from 161 --, the stack's own choice and not a
    selected row; on the reference stack every block is.  The plan's table says which row counts its rows serve.  An
    override of the session that names a block of the drafter selects that block's row in both plans of the drafter --
    the chain in place of the kernel row -- and in no other plan: not in the model's, not in the reference of a run's
    checks.

    The facts state a device with memory, so every kernel row is held to its entry at the rows of the plan that selected
    it: an entry is asked for the launch of one row by the plan of one row and for the rows of a verify step by the
    plan of those rows, and it is never asked about rows its row does not serve -- the chain is selected first."""
    from model_samples import Session, TextIO, loop
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    _stand_ins(monkeypatch)
    model = QwenDense.reduced()
    drafter = QwenDenseDrafter.seeded(model)
    model.provider_table = _on_chains(model)  # the model's plans of a checked stack, resolved on the CPU
    text = TextIO.synthetic(model.geometry.vocab)
    asked = []
    _on_stated_facts(monkeypatch, asked)
    claimed = {}  # stand-in entry -> the row counts its launch was asked for: the claims of the kernel rows

    def recorded(own):
        def launch_shape_for(self, rows):
            claimed.setdefault(type(self), []).append(rows)
            return own(self, rows)

        return launch_shape_for

    for entry in (_Multiply, _Gate):
        monkeypatch.setattr(entry, "launch_shape_for", recorded(entry.launch_shape_for))

    def resolved(draft_tokens, stack="native", **more):
        session = Session(model, text, draft_tokens=draft_tokens, drafter=drafter, stack=stack, device="cpu", **more)
        del asked[:]
        claimed.clear()
        session.resolve()
        one, first = session.draft_plan, session.draft_first_plan
        assert [row.key for row in one.rows.values()] == [row.key for row in first.rows.values()], "one row per block, whatever the pass"
        assert (one.sequences, one.tokens, first.sequences, first.tokens) == (1, 1, 1, draft_tokens + 1)
        return session, one, {name for name in ON_KERNELS if one[name].provider == "cuDNN FE"}

    _, plan, served = resolved(3)
    assert served == set(ON_KERNELS) and plan.overridden == ()
    assert asked == [(1, {}, None), (4, {}, None)], "one row per sequence, then the rows of a verify step"
    assert sum(block.provider == "cuDNN FE" for block in plan.values()) == 8, "with the four blocks whose rows serve every GPU of the class"
    assert claimed == {
        _Multiply: [1] * 5 + [4] * 5,
        _Gate: [1, 4],
    }, "the claim of a kernel row: each plan asks at its own rows, the multiply at its five call sites"
    _, plan, served = resolved(31)
    assert served == set(ON_KERNELS), "32 rows: the multiply's last"
    assert set(claimed[_Multiply]) == {1, 32} and claimed[_Gate] == [1, 32]
    _, plan, served = resolved(32)
    assert served == set(ON_KERNELS) - {"draft.projection"} and plan.rows["draft.projection"].key == "torch_ref.linear"
    assert asked[-1] == (1, {"draft.projection": "torch_ref.linear"}, None), "one row for every pass: the chain, selected by its key"
    assert plan.overridden == (), "the stack's own choice at these rows, not a row --provider selected"
    assert set(claimed[_Multiply]) == {1}, "the multiply's entry is asked about one row and never about the 33 its row does not serve"
    assert claimed[_Gate] == [1, 33, 1], "the gate's row serves both counts: asked by each plan, and by the plan of one row again"
    _, plan, served = resolved(160)
    assert served == {"draft.pre_fc_norm", "draft.norm_quantize"} and plan.rows["draft.gate_quantize"].key == "torch_ref.gate_row_quantize"
    assert sum(block.provider == "cuDNN FE" for block in plan.values()) == 6
    assert set(claimed[_Multiply]) == set(claimed[_Gate]) == {1}, "neither entry is asked about the 161 rows of the first pass"
    session, _, _ = resolved(3)
    del asked[:]
    reference = session.draft_reference_plan()
    assert asked == [(1, {}, "reference")] and not any(block.provider == "cuDNN FE" for block in reference.values()), "the reference of a run's checks"
    _, plan, served = resolved(3, stack="fe-cublas")
    assert served == set() and not any(block.provider == "cuDNN FE" for block in plan.values())

    # an override that names a block of the drafter: its row in the drafter's plans, at both row counts; the model's stay the model's
    both = {"draft.projection": "torch_ref.linear", "mlp.down": "torch_ref.linear"}
    session, plan, served = resolved(3, overrides=both)
    assert (session._overrides(drafter=True), session._overrides(drafter=False)) == ({"draft.projection": "torch_ref.linear"}, {"mlp.down": "torch_ref.linear"})
    assert plan.rows["draft.projection"].key == "torch_ref.linear" and plan.overridden == session.draft_first_plan.overridden == ("draft.projection",)
    assert served == set(ON_KERNELS) - {"draft.projection"}
    assert asked == [(1, {"draft.projection": "torch_ref.linear"}, None), (4, {"draft.projection": "torch_ref.linear"}, None)]
    assert session.plan.rows["mlp.down"].key == "torch_ref.linear" and "draft.projection" not in session.plan.rows
    del asked[:]
    session.draft_reference_plan()
    assert asked == [(1, {}, "reference")], "the reference of the checks takes no override"
    # a session without a drafter knows no block of one: every override is the model's plans', where a name no table holds is refused
    alone = Session(model, text, stack="native", device="cpu", overrides=both)
    assert (alone._overrides(drafter=True), alone._overrides(drafter=False)) == ({}, both)
    # ... and a session with a drafter refuses a name neither table holds with the blocks of BOTH: the model's plan would answer a
    # misspelt block of the drafter with the model's blocks alone
    misspelt = Session(model, text, draft_tokens=3, drafter=drafter, stack="native", device="cpu", overrides={"draft.projektion": "torch_ref.linear"})
    refusal = r"^--provider draft\.projektion=\.\.\.: no such block; blocks: embedding, .*, token_choice; blocks of the drafter: draft\.embedding, .*draft\.projection, .*$"
    with pytest.raises(ValueError, match=refusal):
        misspelt._overrides(drafter=True)
    with pytest.raises(ValueError, match=refusal):
        misspelt.resolve()  # the model's plan is the first a session resolves
    assert "every row of this table serves both row counts of this run" in loop.DRAFTER_ROWS


def test_the_bytes_of_a_draft_pass_in_a_report_follow_the_format_its_multiply_reads(monkeypatch):
    """The ``bytes per step`` line of a run with draft tokens charges a draft pass the bytes its blocks read.  Where the
    drafter's plan serves the five multiplies on the kernel row, which multiplies on the stored 8-bit codes and the fp32
    row scales, the report is handed those bytes for the five weights and not their bf16 copies -- about half.  On
    ``native`` the head is the library's multiply, on the stored 4-bit codes of its listed rows, and is charged those as
    well; on the other checked stack the head stays on the copy of its listed rows.  Where the multiply is on its chain
    -- another stack, a first pass of more rows than the kernel row serves, a run that selected the chain -- the copies
    are counted, as before."""
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    _stand_ins(monkeypatch)
    model = QwenDense.reduced()
    drafter = QwenDenseDrafter.seeded(model)
    model.provider_table = _on_chains(model)  # the model's plans of a checked stack, resolved on the CPU
    text = TextIO.synthetic(model.geometry.vocab)
    _on_stated_facts(monkeypatch)
    held, copied = drafter.load_bytes(), drafter.copy_bytes()
    assert copied["weights"] == 2 * (held["weights"] - 4 * 64512), "a copy: two bytes per element; the codes: one, and an fp32 scale per weight row"

    def reported(draft_tokens=5, stack="native", position=7, **overrides):
        session = Session(model, text, draft_tokens=draft_tokens, drafter=drafter, stack=stack, device="cpu", overrides=overrides)
        session.resolve()
        # the arithmetic of a report reads where the session stands and what its record kept: stated here, nothing is loaded or run
        session.state, session.record = SimpleNamespace(position=position), session._record(0)
        return session, session.report()

    session, report = reported()  # native: the five multiplies on the kernel row and the head on the library's multiply
    assert session.draft_plan["draft.projection"].stored_weights and session.draft_plan["draft.head"].stored_weights
    assert report.pass_bytes == drafter.bytes_per_pass(7, stored=("draft.projection", "draft.head"))
    copies = drafter.bytes_per_pass(7)
    saved = copied["weights"] - held["weights"] + copied["head"] - held["head"]
    assert report.pass_bytes["weights"] == copies["weights"] and copies["copies"] - report.pass_bytes["copies"] == saved
    entries_alone = reported(stack="fe-entries")  # the other checked stack: the head stays on the copy of its listed rows
    assert entries_alone[0].draft_plan["draft.projection"].stored_weights and not entries_alone[0].draft_plan["draft.head"].stored_weights
    assert entries_alone[1].pass_bytes == drafter.bytes_per_pass(7, stored=("draft.projection",))
    assert copies["copies"] - entries_alone[1].pass_bytes["copies"] == copied["weights"] - held["weights"]
    moved = report.bytes["copies"] + report.bytes["state"]
    line = next(line for line in report.text().splitlines() if line.startswith("bytes per step "))
    assert line.endswith(
        f"+ drafter 5 x {copies['weights'] / 1e9:.2f} GB; this stack moves {(moved + 5 * report.pass_bytes['copies']) / 1e9:.2f} GB (arithmetic, not a measurement)"
    )
    # the multiply on its chain reads the copies: the stack's own choice at the rows of a wide first pass, a selected chain, another stack
    # (on native the head stays the library's, on its stored codes, whatever the five multiplies run on)
    for chain in (dict(draft_tokens=32), dict(stack="fe-cublas"), {"draft.projection": "torch_ref.linear"}):
        session, report = reported(**chain)
        on_library = ("draft.head",) if chain.get("stack", "native") == "native" else ()
        assert not session.draft_plan["draft.projection"].stored_weights and report.pass_bytes == drafter.bytes_per_pass(7, stored=on_library), chain


def test_the_last_line_of_a_run_says_what_served_the_drafter_and_what_the_run_selected(monkeypatch):
    """The line of a run with draft tokens that says what served the drafter's passes is read from the drafter's plan: the
    blocks on provider kernels, the blocks on reference chains, and PyTorch's own call.  A block is on its chain for one
    of two reasons, each said of the blocks it is true of: the run selected the chain with ``--provider`` where the
    table has a kernel row; or the rows of the table that serve the run -- its stack, its GPU class, the rows of its
    passes -- name no kernel for it.  And "judged" is read from the run's checks: it is said of the blocks a call of
    which they judged, and of no other."""
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    monkeypatch.setattr(sys, "path", list(sys.path))  # the program puts its folder, samples/models, on the path
    spec = importlib.util.spec_from_file_location("the_program_of_the_drafter_line", MODELS / "run.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    _stand_ins(monkeypatch)
    model = QwenDense.reduced()
    drafter = QwenDenseDrafter.seeded(model)
    model.provider_table = _on_chains(model)  # the model's plans of a checked stack, resolved on the CPU
    text = TextIO.synthetic(model.geometry.vocab)
    _on_stated_facts(monkeypatch)

    def line(stack="fe-entries", draft_tokens=3, judged=None, called=None, **overrides):
        named = {name.replace("__", "."): key for name, key in overrides.items()}
        session = Session(model, text, draft_tokens=draft_tokens, drafter=drafter, stack=stack, device="cpu", overrides=named)
        session.resolve()
        on = tuple(session.draft_plan.provider_parts())
        # a run that made a step behind its prompt called every block of the plan; ``called`` states another run's calls
        return program._drafter_line(session, on if judged is None else judged, tuple(session.draft_plan) if called is None else called)

    scaled = ", ".join(ON_KERNELS)
    every = "draft.pre_fc_norm, draft.projection, draft.norm_quantize, draft.attention.prepare, draft.gate_quantize, draft.activation_quantize, "
    every += "draft.final_norm, draft.head.quantize"
    judged = "judged against the reference on the line of the drafter's passes"
    unrowed = "the drafter's table names no kernel for them in this run"
    own = " and 3 on PyTorch's own launches, which a recorded step can hold (draft.embedding, draft.silu_mul, draft.token_choice)"
    assert line() == f"the drafter ran 8 of its 13 blocks on provider kernels ({every}: {judged}), 2 on reference chains ({unrowed})" + own
    # on native the attention core and the head are the library's calls: no block the line counts is on a chain, and it says so
    ten = every.replace("draft.attention.prepare, ", "draft.attention.prepare, draft.attention.core, ") + ", draft.head"
    assert line("native") == f"the drafter ran 10 of its 13 blocks on provider kernels ({ten}: {judged}), none on a reference chain" + own
    # a kernel row that does not serve the run -- another stack, a first pass of more rows than the row serves -- is a chain of this run
    nowhere = "the drafter ran on reference blocks: none of its blocks was compared with a provider "
    assert line("fe-cublas") == nowhere + f"({unrowed})"
    wide = line(draft_tokens=32)
    assert wide.startswith("the drafter ran 7 of its 13 blocks on provider kernels (draft.pre_fc_norm, draft.norm_quantize, draft.attention.prepare, ")
    assert wide.endswith(f": {judged}), 3 on reference chains ({unrowed})" + own)
    # a block the run put on its chain with --provider is named as selected ...
    chains = {
        "draft__pre_fc_norm": "torch_ref.pre_fc_norm_quantize",
        "draft__projection": "torch_ref.linear",
        "draft__norm_quantize": "torch_ref.add_norm_quantize",
        "draft__gate_quantize": "torch_ref.gate_row_quantize",
    }
    others = unrowed.replace("for them", "for the others")
    four = "draft.attention.prepare, draft.activation_quantize, draft.final_norm, draft.head.quantize"
    assert line(**chains) == (
        f"the drafter ran 4 of its 13 blocks on provider kernels ({four}: {judged}), 6 on reference chains ({scaled} selected there with --provider; {others})"
        + own
    )
    # ... and so is each of the eight: with every kernel row put aside, nothing of the drafter is on a provider
    chains.update({"draft__attention__prepare": "torch_ref.attention_prepare", "draft__activation_quantize": "torch_ref.quantize"})
    chains.update({"draft__final_norm": "torch_ref.add_norm_quantize", "draft__head__quantize": "torch_ref.quantize"})
    assert line(**chains) == nowhere + f"(this run selected the reference block of {every} with --provider; {others})"
    one = line(draft__projection="torch_ref.linear")
    assert one.startswith("the drafter ran 7 of its 13 blocks on provider kernels (draft.pre_fc_norm, draft.norm_quantize, draft.attention.prepare, ")
    assert one.endswith(f": {judged}), 3 on reference chains (draft.projection selected there with --provider; {others})" + own)
    # ... where the table has a kernel row for it: naming the one row of a block is no reason for anything, and the line is the stack's
    assert line("fe-cublas", draft__silu_mul="torch_ref.silu_mul") == line("fe-cublas")
    assert (
        line("fe-cublas", draft__projection="torch_ref.linear")
        == nowhere + f"(this run selected the reference block of draft.projection with --provider; {others})"
    )
    # "judged" follows the checks: said of the blocks they judged a call of, never of a block the plan alone names
    rest = f", 2 on reference chains ({unrowed})" + own
    on = f"the drafter ran 8 of its 13 blocks on provider kernels ({every}: "
    seven = tuple(name for name in every.split(", ") if name != "draft.gate_quantize")
    assert line(judged=seven) == on + f"{', '.join(seven)} {judged}, no call of draft.gate_quantize judged there)" + rest
    assert line(judged=()) == on + "no call of them was judged against the reference by the checks above)" + rest
    assert program._drafter_line.__defaults__ == ((), ()), "a caller that hands no judged and no called block over is told that none was"
    # "ran" follows the calls of the run: where no pass ran the line says what the plan SELECTED, with the reason of every chain, and
    # that none of it was called; the blocks no pass called behind a prompt alone -- the head's -- are named as not called
    selected = "the drafter made no pass in this run and none of its blocks was called: its plan selected "
    own_selected = " and PyTorch's own launches for 3 (draft.embedding, draft.silu_mul, draft.token_choice)"
    assert line(called=()) == selected + f"provider kernels for 8 of its 13 blocks ({every}), reference chains for 2 ({unrowed})" + own_selected
    assert line("native", called=()) == selected + f"provider kernels for 10 of its 13 blocks ({ten}), a reference chain for none" + own_selected
    assert line("fe-cublas", called=()) == selected + f"no provider kernel, reference chains for 10 ({unrowed})" + own_selected
    assert line(called=(), draft__projection="torch_ref.linear").startswith(selected + "provider kernels for 7 of its 13 blocks (draft.pre_fc_norm, ")
    assert f", reference chains for 3 (draft.projection selected there with --provider; {others}) and " in line(called=(), draft__projection="torch_ref.linear")
    body = tuple(name for name in every.split(", ") + ["draft.embedding", "draft.attention.core", "draft.silu_mul"] if name != "draft.head.quantize")
    seven = ", ".join(name for name in every.split(", ") if name != "draft.head.quantize")
    own_body = " and 2 on PyTorch's own launches, which a recorded step can hold (draft.embedding, draft.silu_mul)"
    assert line(called=body, judged=body) == (
        f"the drafter ran 7 of its 13 blocks on provider kernels ({seven}: {judged}), 1 on reference chains ({unrowed})" + own_body + "; no pass of this "
        "run called the other 3 blocks of its plan (draft.head.quantize, draft.head, draft.token_choice)"
    )
    assert line(called=tuple(name for name in every.split(", ") + ["draft.embedding", "draft.attention.core", "draft.silu_mul", "draft.head"])).endswith(
        own_body + "; no pass of this run called the other 1 block of its plan (draft.token_choice)"
    )


# =================================================================================================
# a draft vocabulary whose count of ids the library's head multiply does not take
# =================================================================================================
def test_a_draft_vocabulary_of_ids_off_a_multiple_of_8_keeps_the_head_on_its_reference_multiply(monkeypatch, tmp_path):
    """The library's 4-bit multiply takes a weight whose row count is a multiple of 8, and the rows of the drafter's head
    are the ids its draft vocabulary keeps -- each once -- not the entries of its file.  The library's row of
    ``draft.head`` serves a drafter of such a count alone.  A file of 65,536 entries that names one id twice gives 65,535
    ids: on ``native`` the head is then the reference multiply and the token choice PyTorch's own launches -- in the
    plan on every GPU class of the rows, in the printed table and in the last line of a run -- while the list of 65,536
    distinct ids keeps the library's row and the entry of the token choice.  And a head on such a plan runs: the seeded
    drafter on a list of 3,879 ids, loaded on the CPU, proposes the tokens its reference plan proposes."""
    import json

    from model_samples import Checkpoint, Session, TextIO
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter, configs
    from model_samples.qwen_dense.drafter import DraftVocab

    model = QwenDense()
    aligned = list(range(4096, 4096 + 65536))
    files = {"aligned": aligned, "one id twice": aligned[:-1] + aligned[:1]}  # 65,536 entries each; the second names its first id a second time
    drafters = {}
    for name, listed in files.items():
        path = tmp_path / f"{name.replace(' ', '_')}.json"
        path.write_text(json.dumps(listed))
        drafters[name] = replace(QwenDenseDrafter.seeded(model), vocabulary=DraftVocab.read(str(path), model.geometry.vocab))
    kept, short = drafters["aligned"], drafters["one id twice"]
    assert (kept.vocabulary.listed, kept.vocabulary.repeated, kept.listed_ids) == (65536, 0, 65536)
    assert (short.vocabulary.listed, short.vocabulary.repeated, short.listed_ids) == (65536, 1, 65535), "the ids a list keeps, not its entries"
    head, choice = "draft.head", "draft.token_choice"

    def planned(drafter, stack="native", cc=(10, 0)):
        return plan(drafter.provider_table, drafter.regimes, DeviceFacts(cc), 1, 1, stack, model=drafter, source=drafter.table_source)

    for cc in ((10, 0), (10, 3), (10, 7)):
        on_kernels, on_chain = planned(kept, cc=cc), planned(short, cc=cc)
        assert (on_kernels.rows[head].key, on_kernels.rows[choice].key) == ("flashinfer.mm_fp4_head", "fe.row_argmax_decode"), cc
        assert (on_chain.rows[head].key, on_chain.rows[head].fallback) == ("torch_ref.linear", "reference chain"), (cc, "65,535 rows: not the library's")
        assert (on_chain.rows[choice].key, on_chain.rows[choice].fallback) == ("torch.argmax+lookup", ""), "a list of another size: PyTorch's own launches"
        others = [name for name in on_kernels.rows if name not in (head, choice)]
        assert [on_chain.rows[name] for name in others] == [on_kernels.rows[name] for name in others], "no other block moves with the list"
        assert head in on_kernels.provider_parts() and head not in on_chain.provider_parts() and choice not in on_chain.provider_parts()
        assert planned(short, "fe-entries", cc).rows[head] == planned(kept, "fe-entries", cc).rows[head], "the other stacks never had the library's row"
    # the row says what it serves, and the width it names is the drafter's own: the count of its ids past a multiple of 8
    library = kept.provider_table[head][0]
    assert library.key == "flashinfer.mm_fp4_head" and ("listed_ids_modulo_8", 0) in library.widths and configs.DRAFT_HEAD_IDS_MULTIPLE == 8
    assert library.serves == "any row count, hidden 5120, a draft vocabulary of a multiple of 8 ids"
    assert (kept.listed_ids_modulo_8, short.listed_ids_modulo_8) == (0, 7) and library.serves_model(kept) and not library.serves_model(short)
    # the printed table of the plan: the head on its chain, counted as a fallback
    text = planned(short).table().splitlines()
    lines = {line.split()[0]: line for line in text[1:14]}
    assert lines[head].split()[1:4] == ["1", "PyTorch", "torch_ref.linear"] and lines[head].endswith("fallback: reference chain"), lines[head]
    assert text[-2] == "  by provider: cuDNN FE 8 | FlashInfer 1 | fallbacks 1 (PyTorch chains 1) | PyTorch 3 | unverified in CI: 1", text[-2]
    assert planned(kept).table().splitlines()[-2] == "  by provider: cuDNN FE 9 | FlashInfer 2 | PyTorch 2 | unverified in CI: 3"

    # the last line of a run, and the bytes of a pass: the seeded drafter of the reduced model on a list of 3,879 ids, and on its own of 3,880
    monkeypatch.setattr(sys, "path", list(sys.path))  # the program puts its folder, samples/models, on the path
    spec = importlib.util.spec_from_file_location("the_program_of_the_unaligned_list", MODELS / "run.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    _stand_ins(monkeypatch)
    reduced = QwenDense.reduced()
    reduced.provider_table = _on_chains(reduced)  # the model's plans of a checked stack, resolved on the CPU
    seeded = QwenDenseDrafter.seeded(reduced, seed=7)
    odd = replace(seeded, vocabulary=DraftVocab.seeded(reduced.geometry.vocab, rows=3879, seed=7))
    assert (seeded.listed_ids, odd.listed_ids, odd.listed_ids_modulo_8) == (3880, 3879, 7)
    _on_stated_facts(monkeypatch)
    io = TextIO.synthetic(reduced.geometry.vocab)

    def last_line(drafter):
        session = Session(reduced, io, draft_tokens=3, drafter=drafter, stack="native", device="cpu")
        session.resolve()
        return session, program._drafter_line(session, tuple(session.draft_plan.provider_parts()), tuple(session.draft_plan))

    judged = "judged against the reference on the line of the drafter's passes"
    own = " and 3 on PyTorch's own launches, which a recorded step can hold (draft.embedding, draft.silu_mul, draft.token_choice)"
    nine = "draft.pre_fc_norm, draft.projection, draft.norm_quantize, draft.attention.prepare, draft.attention.core, draft.gate_quantize, "
    nine += "draft.activation_quantize, draft.final_norm, draft.head.quantize"
    session, line = last_line(odd)
    assert session.draft_plan.rows[head].key == "torch_ref.linear" and not session.draft_plan[head].stored_weights
    assert line == (
        f"the drafter ran 9 of its 13 blocks on provider kernels ({nine}: {judged}), 1 on reference chains (the drafter's table names no kernel for "
        "them in this run)" + own
    )
    session, line = last_line(seeded)
    assert session.draft_plan.rows[head].key == "flashinfer.mm_fp4_head" and session.draft_plan[head].stored_weights
    assert line == f"the drafter ran 10 of its 13 blocks on provider kernels ({nine}, draft.head: {judged}), none on a reference chain" + own

    # and the head of a pass on such a plan runs, on the CPU: the head's blocks as the table has them, every other block on its reference row
    weights = odd.load(Checkpoint.synthetic(odd, seed=7), "cpu")
    table = {
        name: rows if name in (head, choice) else [replace(next(row for row in rows if "reference" in row.stacks), stack=configs.EVERY)]
        for name, rows in odd.provider_table.items()
    }
    facts = DeviceFacts((10, 0), "stated device", 148, 0, 0)
    native, reference = (
        plan(table, odd.regimes, facts, 1, 1, stack, model=odd, options={"device": "cpu"}, source=odd.table_source) for stack in ("native", "reference")
    )
    assert (native.rows[head].key, native.rows[choice].key) == ("torch_ref.linear", "torch.argmax+lookup")
    rows = (torch.randn((2, odd.geometry.hidden), generator=torch.Generator().manual_seed(5)) * 1.5).to(BF16)
    proposed = odd.propose(lambda name, index, *operands: native[name](*operands), weights, rows)
    assert tuple(proposed.shape) == (2,) and all(token in odd.vocabulary.ids for token in proposed.tolist())
    assert proposed.tolist() == odd.propose(lambda name, index, *operands: reference[name](*operands), weights, rows).tolist()


def test_the_checks_of_a_request_that_ends_at_its_first_new_token_ask_no_call_of_the_token_choice(monkeypatch):
    """The rule of the checks that asks for a judged call only of the blocks a pass ran, for the head's block this table
    serves on an entry of its own: the token choice.  A drafter with one block of the body and the token choice on
    entries' rows (stand-ins), in a session on the CPU.  A request that ends at its first new token ran the body over
    its prompt and the head of no pass: its checks judge the body's block, ask nothing about the token choice, and
    hold.  The checks of a run that made steps judge both.  With the passes run untapped the first fail by the body's
    block alone and the second by both.  The library's two calls of ``native`` have no stand-in on the CPU; the rule
    reads the wiring, where the attention core is a call of the body and the head's multiply stands between the
    head's quantise and the token choice."""
    from model_samples import tie_out

    calls, both = [], ("draft.activation_quantize", "draft.token_choice")
    _, session, prompts, stream = _session(monkeypatch, calls, entries=both)
    assert [name for name, row in session.draft_plan.rows.items() if row.band != "same"] == list(both)
    assert session.draft_plan.rows["draft.token_choice"].band == "bitwise"
    wiring = [block for block, _ in session.drafter.wiring()]
    body, head = wiring[: session.drafter.body_calls()], wiring[session.drafter.body_calls() :]
    assert head == ["draft.head.quantize", "draft.head", "draft.token_choice"] and "draft.attention.core" in body and not set(head) & set(body)
    of_the_passes = "  blocks            the drafter's passes: "
    inside = "provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
    unjudged = "was judged against its reference block, and the drafter's plan serves"

    def checked(whole):
        """One request on the session -- to its first new token, or a whole run -- and its checks: what they say of the passes."""
        session.reset(fresh=True)
        del calls[:]
        if whole:
            _loop(session, prompts, stream)
        else:
            session.read(session.prefill(prompts))
        # of the request alone (the checks replay it behind this line): the launches of the two entries, told apart by what they were handed
        steps, launched = session.record.count, ["choice" if "ids" in handed else "quantise" for what, handed in calls if what == "launch"]
        checks = tie_out.run_checks(session, prompt_tokens=4)
        return checks, steps, launched, [line[len(of_the_passes) :] for line in checks.lines if line.startswith(of_the_passes)]

    # the request ends at its first new token: three passes over the prompt, each a body, and no head -- no launch of the token choice
    ended, steps, launched, said = checked(whole=False)
    assert steps == 0 and launched == ["quantise"] * 3, launched
    assert ended.ok and ended.drafter_judged == both[:1] and said == [f"1 of 1 {inside}"], ended.text()
    assert not any(line.endswith("    FAIL") for line in ended.lines), ended.text()
    # a run that made steps behind its prompt: every pass in front of a verify step has a head, and both blocks are judged
    run, steps, launched, said = checked(whole=True)
    assert steps > 0 and "choice" in launched
    assert run.ok and run.drafter_judged == both and said == [f"2 of 2 {inside}"], run.text()

    # the passes run untapped: a block a pass ran in front of a held step is owed a judged call, and no other block is
    class Untapped(tie_out.BlockTap):
        def __call__(self, name, layer, block, operands):
            if self.plan is session.draft_plan:
                return block(*operands)
            return super().__call__(name, layer, block, operands)

    monkeypatch.setattr(tie_out, "BlockTap", Untapped)
    ended, _, _, said = checked(whole=False)
    assert not ended.ok and ended.drafter_judged == (), ended.text()
    assert said[1:] == [f"no call of draft.activation_quantize {unjudged} it on a provider    FAIL"], ended.text()
    run, _, _, said = checked(whole=True)
    assert not run.ok and said[1:] == [f"no call of {', '.join(both)} {unjudged} them on a provider    FAIL"], run.text()
