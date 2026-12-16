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
  stack, on a line of their own; a stand-in that writes one code, one scale or one token id wrong fails that line.
* The kernel check: the body of the first pass of a step has two row counts -- one row per sequence behind the prompt,
  the rows of a verify step behind one -- and a traced call is held to the entry's facts at the rows it logged.

* The program: what a run with draft tokens says of its drafter, before the plan and behind the run.

The stand-ins run their entry's rule on the CPU.  No GPU, no weights, no checkpoint."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.L0]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
#: a launch of the lookup as the profiler names it: PyTorch's index-select kernel, its template arguments left out
GATHER = "void at::native::(anonymous namespace)::indexSelectLargeIndex<bf16 rows, int ids>"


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


def _session(monkeypatch, calls, drafted=3, new=12, prompt=4, defect="", entries=("draft.activation_quantize",), page=None):
    """A plain session and a session with a drafter on its weights -- the stack ``native`` on the CPU, the tiny geometry,
    the model's blocks on their chains and the blocks ``entries`` of the drafter on the stand-in entry -- both loaded;
    the prompt; the plain run's new tokens.  ``page``: the attention preparation of the drafter's plans asks for a cache
    in pages of that many positions, as the adapter of a kernel that writes a pool does."""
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
    Two plans that answer with two rows for one block are a wrong table, named."""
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
    line += "and every pass over the prompt at S rows; every row of this table serves both row counts"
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

    # two plans that do not agree: the block and both rows are named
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
    with pytest.raises(
        ValueError,
        match=r"^the drafter's table is wrong: draft.activation_quantize is served by fe.row_quantize_fp8_decode at 1 row\(s\) and by torch_ref.quantize at 4, "
        r"the rows of the first pass behind a verify step; one row serves a block at both row counts$",
    ):
        other.resolve()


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
    _, session, _, _ = _session(monkeypatch, calls)
    assert sample._drafter_line(session) == (
        "the drafter ran 1 of its 13 blocks on provider kernels (draft.activation_quantize: judged against the reference on the line of the "
        "drafter's passes), 9 on reference chains (the drafter's table names no kernel for them in this run) and 3 on PyTorch's own launches, "
        "which a recorded step can hold (draft.embedding, draft.silu_mul, draft.token_choice)"
    )
    _, chains, _, _ = _session(monkeypatch, calls, entries=())
    assert sample._drafter_line(chains) == (
        "the drafter ran on reference blocks: none of its blocks was compared with a provider " "(the drafter's table names no kernel for them in this run)"
    )
