# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the MLP and the head of a prompt pass of the model sample (``samples/models``) on the decode step's
kernel rows: the gate / up entry up to its 64 rows and, as an interim, in one launch at every row count of a pass above
them; the library's 4-bit multiply for the down projection at every row count of a pass, the head's quantise entry for
one sequence and the library's multiply for the head.

Nothing of a kernel runs here -- the GPU cells of ``test/python/linear_attention/frost`` judge the rows in their bands:

* the rows: the decode step's row above the chain of each block, in key, band, form, call sites and widths; its range;
* where each row serves: per stack, GPU class, row count and sequence count, and where the chain below it does; every
  row count of a pass on exactly one row of the gate / up, and one row more than a pass declined;
* the head of a pass is planned at the rows it is called with -- one per sequence -- by the four readers of the count
  (the row and the entry's own check, the first use, the compile, the census), and a plan of a step is as it was;
* a step's override of the gate / up block selects no row of a pass: the full chunk is on the interim row, the load
  keeps the entry's stored codes and every part runs the entry; on a table without the interim row -- the full chunk on
  the chain by its rows -- a short part behind such a load runs on the row of the full chunk's plan, the chain;
* what a run says served the passes of a prompt it fed is read from the plan of every part: the gate / up block of a
  short prompt, of a full chunk with a short remainder, of several sequences;
* stack ``native`` without the library declines, by name: it does not fall to a chain;
* both kinds of 4-bit operand a pass hands the library's multiply, and the launch that brings a chain's block scales
  into its layout in the census of such a call and in the planned kernel table of the run;
* the bars beside the band of a row-wise block of a pass -- of a bf16 output, and of the rows the codes of a 4-bit
  output stand for, with faults planted in those codes, also above the first token tile of a pass on the interim row
  -- and a held pass that goes on with the chain's bytes where the twin of a row is written at a kernel's rounding
  points;
* the cosine of the gate / up's code rows reads the twin's own bracket where the twin lists two codes for an element:
  the second code under the twin's block scale is read as the twin's and counted on the line; a code off the bracket,
  a code under another block scale, a block scale that is no finite value and a row written one row late read as
  they did, and a call without such an element gives the figure of the bytes alone; the rows the bar reads keep the
  twin's block scales and, in a block of another scale byte, the twin's codes; the count of a pass is the sum of its
  calls, and what the twin lists two codes for is a value within the bound of the encode scale of a midpoint, at
  which the bar takes either code; the second codes are the twin's for the comparison of a call alone: behind a
  judged call of a pass or of a step the twin holds none and none it formed is allocated;
* the second rounding of the gate / up twin, SiLU x up to bf16: where an fp32 ``1 + exp(-gate)`` is 1 -- a kernel's
  fp32 SiLU is then the gate itself -- the exact product, a tie to the even neighbour, so that the row an fp32 chain
  writes at tied products of a large gate is the twin's and the row rounded toward zero there is under the bar; the
  bar tells the two rows apart whichever the twin holds; the band, judged against the fp64 value, takes both and
  fails a block scale beyond its interval, and a step holds the block to that band alone; at every other gate the
  twin's value is the fp64 one rounded once;
* the lines the table renders of these rows for a README (``configs.readme_table``): the row of that pass, and at any
  length of a pass the row the plan of that pass selects.

No GPU, no weights on disk, no profiler."""

import contextlib
import dataclasses
import gc
import math
import re
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

pytestmark = [pytest.mark.L0]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
ROUTE = "prompt-pass"
BLOCKS = ("mlp.gate_up", "mlp.down", "output_head.quantize", "output_head")
HEAD = ("output_head.quantize", "output_head", "token_choice")  # called on the last row of every sequence
KERNEL = {
    "mlp.gate_up": "fe.swiglu_fp4_decode",
    "mlp.down": "flashinfer.mm_fp4",
    "output_head.quantize": "fe.row_quantize_fp4_decode",
    "output_head": "flashinfer.mm_fp4_head",
}
CHAIN = {
    "mlp.gate_up": "torch_ref.linear+torch_ref.silu_mul_quantize",
    "mlp.down": "torch_ref.linear",
    "output_head.quantize": "torch_ref.quantize",
    "output_head": "torch_ref.linear",
}
BAND = {"mlp.gate_up": "swiglu_fp4", "mlp.down": "bf16_rounding", "output_head.quantize": "row_quantize_fp4", "output_head": "bf16_rounding"}
IN_AT_ATTENTION = "projection.fp8.in at full_attention.qkv"  # the weight the attention block of a pass multiplies on, in the row order it keeps
STACKS = {block: ("native", "fe-entries") if key.startswith("fe.") else ("native",) for block, key in KERNEL.items()}
SIZES = (2, 32, 33, 64, 65, 1024, 8192)  # tokens of a pass of one sequence: around the last row of the gate / up entry's token tiles, and two long passes
ONE_TILE = 64  # the rows one token tile of the gate / up entry holds: the last row of its rows of the step
OTHER_CLASSES = ((10, 3), (10, 7), (12, 0), (8, 0))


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
        layer_kinds=(LA, FA, LA),
        hidden=64,
        vocab=272,
        mlp=96,
        la_key_heads=1,
        la_value_heads=2,
        la_head_dim=8,
        attn_heads=4,
        attn_kv_heads=2,
        attn_head_dim=8,
        rotary_dim=4,
    )
    return QwenDense(geometry, reductions=("tiny geometry",))


def _recording(asked):
    """The registry of provider keys with every adapter under a type that notes what the plan, the load and the census ask
    it: ``(what, the adapter, ...)`` in ``asked``.  Nothing is built or launched."""
    from model_samples import providers

    def noting(base):
        class Noting(base):
            compiles = True

            def check_support(self, sequences, tokens):
                asked.append(("check", self, sequences, tokens))

            def first_use(self, sequences, tokens):
                asked.append(("first use", self, sequences, tokens))

            def compile(self, sequences, tokens):
                asked.append(("compile", self, sequences, tokens))

            def recording_only(self, rows, site=""):
                asked.append(("census", self, rows))
                return ()

        return Noting

    return {key: noting(base) for key, base in providers.factories().items()}


def _counts(asked, what, plan):
    """Block -> the ``(sequences, tokens)`` (the rows, for the census) the adapter of the block in ``plan`` was asked ``what`` with."""
    return {block: {noted[2:] for noted in asked if noted[0] == what and noted[1] is adapter} for block, adapter in plan.items()}


# ---------------------------------------------------------------------- the rows
@pytest.mark.cpu_only_test
def test_the_rows_above_the_chains_are_the_decode_steps():
    """Each of the four blocks has the decode step's kernel row above its chain: the row of the step in key, stack, band, form,
    call sites and widths, on compute capability 10.0 alone, with no record and no fallback.  The gate / up entry
    keeps its four rows, one per token tile, in the step's own ranges from two rows, and has one row more behind them,
    the interim row: the step's last row once more -- the same form, the 64-token tile -- for every row count of a pass
    above it, in one launch.  The down multiply takes every row count of a pass; the head's quantise names one
    sequence; the head's multiply takes one row per sequence, up to the sequences a pass has.  The keys are the step's:
    the closed list of provider keys is as it was."""
    from model_samples import providers, tie_out
    from model_samples.providers import fe, flashinfer_calls
    from model_samples.qwen_dense import configs

    table, step = configs.PROMPT_PROVIDERS, configs.PROVIDERS
    for block in BLOCKS:
        *rows, chain = table[block]
        of_step = [row for row in step[block] if not row.fallback and row.key == KERNEL[block]]
        assert (chain.key, chain.band, chain.stacks) == (CHAIN[block], "same", configs.EVERY) and chain.fallback.startswith("reference chain"), block
        if block == "mlp.gate_up":  # the interim row: the last row of the step once more
            assert rows[-1] is configs.GATE_UP_INTERIM_ROW and len(rows) == len(configs.GATE_UP_TILES) + 1
            of_step = [*of_step, of_step[-1]]
        assert [row.key for row in rows] == [KERNEL[block]] * len(of_step) and len(rows) == (len(configs.GATE_UP_TILES) + 1 if block == "mlp.gate_up" else 1)
        for row, served in zip(rows, of_step):
            same = ("key", "stacks", "band", "form", "sites", "widths", "ci")
            assert all(getattr(row, name) == getattr(served, name) for name in same), (block, row)
            assert (row.classes, row.band, row.stacks) == (("cc10.0",), BAND[block], STACKS[block]), block
            assert (row.measured, row.batch_invariant, row.fallback, row.passed) == ((), (), "", ()), block
            assert row.interim == (row is configs.GATE_UP_INTERIM_ROW) and not served.interim and not chain.interim, (block, row)
            assert row.band in tie_out.BANDS and row.band in tie_out.ROW_WISE_BANDS, "a row-wise block: the cosine beside its band"
            assert row.key in providers.KEYS and row.serves_class((10, 0)) and not any(row.serves_class(cc) for cc in OTHER_CLASSES), block
    gate_up = table["mlp.gate_up"][:-1]
    ranges = [(2, 8), (9, 16), (17, 32), (33, ONE_TILE), (ONE_TILE + 1, configs.PASS_ROWS)]
    assert [row.rows for row in gate_up] == ranges, "the step's ranges from two rows, then the interim row's: no row count is two rows'"
    assert [dict(row.form)["TOKEN_TILE"] for row in gate_up] == [8, 16, 32, 64, 64] and all(row.tokens == (2, None) for row in gate_up)
    assert [row.serves for row in gate_up[:-1]] == [f"rows {low}-{high} of 2-8,192" for low, high in ranges[:-1]]
    interim, last = gate_up[-1], gate_up[-2]
    assert interim.serves == "rows 65-8,192 of 2-8,192, one launch" and interim.form == last.form, "the form of the step's last row: nothing of it is another"
    assert interim.interim and not last.interim, "the row says of itself that it is an interim row"
    assert (
        dataclasses.replace(interim, rows=last.rows, serves=last.serves, interim=False) == last
    ), "... and no other field differs: the band, the stacks, the class, the widths"
    assert (interim.sequences, interim.classes, interim.stacks, interim.band, interim.widths) == (
        (1, None),
        ("cc10.0",),
        STACKS["mlp.gate_up"],
        "swiglu_fp4",
        last.widths,
    )
    assert configs.PASS_ROWS == 8192 and configs.GATE_UP_TILES[-1][1:] == (ONE_TILE, ONE_TILE)
    assert [row.rows for row in configs._step_rows("mlp.gate_up")] == ranges[:-1], "without it: the four rows of the step, as they were"
    assert [row.serves for row in configs._step_rows("mlp.gate_up")] == [f"rows {low}-{high} of 2-64" for low, high in ranges[:-1]]
    (down,), (quantise,), (head,) = (table[block][:-1] for block in BLOCKS[1:])
    assert (down.sequences, down.tokens, down.rows, down.serves) == ((1, None), (2, None), (2, configs.PASS_ROWS), "rows 2-8,192")
    assert (quantise.sequences, quantise.tokens, quantise.rows, quantise.serves) == ((1, 1), (1, None), (1, 1024), "rows 1-1,024, sequences 1")
    most_sequences = configs.PASS_ROWS // configs.ATTENTION_PAGE  # of a pass: one page of the attention cache each
    assert (head.sequences, head.tokens, head.rows, head.serves) == ((1, None), (1, None), (1, most_sequences), "rows 1-128")
    registry = providers.factories()
    assert [registry[KERNEL[block]] for block in BLOCKS] == [
        fe.SwigluFp4DecodeBlock,
        flashinfer_calls.MmFp4Block,
        fe.RowQuantizeFp4DecodeBlock,
        flashinfer_calls.MmFp4HeadBlock,
    ]
    assert {row.key for block in BLOCKS for row in table[block]} <= {row.key for rows in step.values() for row in rows}, "no key of a pass alone"


@pytest.mark.cpu_only_test
def test_where_each_row_serves():
    """On compute capability 10.0 the gate / up entry serves a pass of 2 to 8,192 rows in the stacks ``native`` and
    ``fe-entries``: up to 64 rows each row count on the row of its token tile, above them on the interim row; the library's
    multiply serves the down projection at every row count of a pass and the head at every sequence count, in the
    stack ``native``; the quantise entry serves the head of one sequence in ``native`` and ``fe-entries``, and the
    chain the head of two or more.  The rows of a pass are its sequences x its tokens per sequence, and the head's
    are its sequences.  On every other GPU class, and in the stacks ``reference`` and ``fe-cublas``, each block is on
    its chain; an override of a block puts it back there; a kernel row asked for by its key where it does not serve
    declines by name."""
    from model_samples.blocks import DeviceFacts, select_row
    from model_samples.qwen_dense import QwenDense, configs

    table, passes = configs.PROMPT_PROVIDERS, QwenDense().pass_model()

    def selected(block, tokens, sequences=1, stack="native", cc=(10, 0), key=None):
        return select_row(block, table[block], DeviceFacts(cc), sequences, passes.tokens_of(block, tokens), stack, key, passes)

    for tokens in SIZES:
        for stack in configs.EVERY:
            gate_up = selected("mlp.gate_up", tokens, stack=stack)
            on_entry = stack in STACKS["mlp.gate_up"]
            assert gate_up.key == (KERNEL if on_entry else CHAIN)["mlp.gate_up"], (stack, tokens)
            if on_entry and tokens <= ONE_TILE:  # the row of the token tile that holds the rows of the pass
                assert gate_up.rows[0] <= tokens <= gate_up.rows[1] == dict(gate_up.form)["TOKEN_TILE"], (stack, tokens)
            elif on_entry:  # above one token tile: the interim row, on the widest tile
                assert gate_up is configs.GATE_UP_INTERIM_ROW and dict(gate_up.form)["TOKEN_TILE"] == ONE_TILE, (stack, tokens)
            for block in BLOCKS[1:]:
                assert selected(block, tokens, stack=stack).key == (KERNEL if stack in STACKS[block] else CHAIN)[block], (block, stack, tokens)
        for cc in OTHER_CLASSES:
            assert [selected(block, tokens, cc=cc).key for block in BLOCKS] == [CHAIN[block] for block in BLOCKS], (cc, tokens)
    # several sequences: the rows of a pass decide for the MLP, the sequences for the head
    assert selected("mlp.gate_up", 16, sequences=4).rows == (33, 64) and selected("mlp.gate_up", 17, sequences=4) is configs.GATE_UP_INTERIM_ROW
    assert (
        selected("mlp.gate_up", 64, sequences=128) is selected("mlp.gate_up", 2048, sequences=4) is configs.GATE_UP_INTERIM_ROW
    ), "8,192 rows of several sequences"
    assert selected("mlp.down", 64, sequences=128).key == selected("mlp.down", 2048, sequences=4).key == KERNEL["mlp.down"]
    for sequences in (2, 4, 16, 128):
        tokens = passes.chunk(sequences)
        assert selected("output_head.quantize", tokens, sequences=sequences).key == CHAIN["output_head.quantize"], "one sequence alone is the entry's"
        assert selected("output_head.quantize", tokens, sequences=sequences, stack="fe-entries").key == CHAIN["output_head.quantize"]
        assert selected("output_head", tokens, sequences=sequences).key == KERNEL["output_head"], "the chain's codes are the library's operand too"
    for block in BLOCKS:
        assert selected(block, 64, key=CHAIN[block]).key == CHAIN[block], "an override of the block: the chain"
    assert selected("mlp.gate_up", 65, key=KERNEL["mlp.gate_up"]) is configs.GATE_UP_INTERIM_ROW, "asked for by its key: the same row"
    assert selected("mlp.gate_up", 65, key=CHAIN["mlp.gate_up"]).key == CHAIN["mlp.gate_up"], "an override of the block above 64 rows: the chain"
    with pytest.raises(NotImplementedError, match=r"cudnn\.SwigluFp4Decode serves rows 2-8 of 2-8,192; this run has 1 sequences x 8193 tokens per sequence"):
        selected("mlp.gate_up", configs.PASS_ROWS + 1, key=KERNEL["mlp.gate_up"])
    with pytest.raises(NotImplementedError, match=r"cudnn\.RowQuantizeFp4Decode serves rows 1-1,024, sequences 1; this run has 2 sequences x 1 tokens"):
        selected("output_head.quantize", 64, sequences=2, key=KERNEL["output_head.quantize"])
    with pytest.raises(NotImplementedError, match=r"serves compute capability 10\.0; this device is 10\.3"):
        selected("mlp.down", 64, cc=(10, 3), key=KERNEL["mlp.down"])


@pytest.mark.cpu_only_test
def test_every_row_count_of_a_pass_is_on_exactly_one_row_of_the_gate_up():
    """Every row count a pass can have, 2 to 8,192, is served by exactly one row of the gate / up: in the stacks ``native``
    and ``fe-entries`` on compute capability 10.0 by one of the entry's five rows -- no row count is two rows', none is
    left out, and the chain below them is never reached --, in the stacks ``reference`` and ``fe-cublas`` and on every
    other GPU class by the chain.  A row count holds as one sequence and as several: what decides is sequences x tokens
    per sequence.  One row more than a pass, 8,193, is no row's: the stack declines it, and so does the entry asked for
    by its key, by the range of all its rows.  The entry itself states one launch for every row count the rows claim,
    on the form of the row: its own check of the rows, read on the host."""
    from cudnn.gemm.frost.swiglu_decode.kernel import swiglu_fp4_decode_config as entry_config

    from model_samples.blocks import DeviceFacts, select_row
    from model_samples.qwen_dense import QwenDense, configs

    table, passes = configs.PROMPT_PROVIDERS["mlp.gate_up"], QwenDense().pass_model()
    *rows, chain = table
    assert chain.key == CHAIN["mlp.gate_up"] and all(row.key == KERNEL["mlp.gate_up"] for row in rows)
    for count in range(2, configs.PASS_ROWS + 1):
        serving = [row for row in rows if row.serves_run(1, count)]
        assert len(serving) == 1, (count, [row.serves for row in serving])
        (row,) = serving
        tile = dict(row.form)["TOKEN_TILE"]
        assert tile == entry_config.token_tile_for(count), (count, tile)  # the tile the entry runs these rows on is the row's
        assert entry_config.check_rows_fit(entry_config.Cfg(TOKEN_TILE=tile), count) == count, count
        assert chain.serves_run(1, count)
    assert entry_config.MAX_ROWS == configs.PASS_ROWS, "the entry's last row count is a pass's"
    with pytest.raises(NotImplementedError, match="serves at most 8192 rows per call"):
        entry_config.token_tile_for(configs.PASS_ROWS + 1)

    def selected(stack, cc, sequences, tokens, key=None):
        return select_row("mlp.gate_up", table, DeviceFacts(cc), sequences, tokens, stack, key, passes)

    shapes = [(1, count) for count in range(2, configs.PASS_ROWS + 1)]
    shapes += [
        (sequences, count // sequences)
        for count in range(2, configs.PASS_ROWS + 1)
        for sequences in (2, 4, 128)
        if count % sequences == 0 and count >= 2 * sequences
    ]
    for stack in configs.EVERY:
        on_entry = stack in STACKS["mlp.gate_up"]
        for sequences, tokens in shapes:
            row = selected(stack, (10, 0), sequences, tokens)
            if on_entry:
                assert row.key == KERNEL["mlp.gate_up"] and row.rows[0] <= sequences * tokens <= row.rows[1], (stack, sequences, tokens)
                assert (row is configs.GATE_UP_INTERIM_ROW) == (sequences * tokens > ONE_TILE), (stack, sequences, tokens)
            else:
                assert row is chain, (stack, sequences, tokens)
        for cc in OTHER_CLASSES:
            assert all(selected(stack, cc, 1, count) is chain for count in (2, ONE_TILE, ONE_TILE + 1, 1024, configs.PASS_ROWS)), (stack, cc)
        # one row more than a pass: no row of the stack, and none of the entry's
        for sequences, tokens in ((1, configs.PASS_ROWS + 1), (4, configs.PASS_ROWS // 4 + 1)):
            with pytest.raises(NotImplementedError, match=r"serves .*; this run has \d+ sequences x \d+ tokens per sequence"):
                selected(stack, (10, 0), sequences, tokens)
            with pytest.raises(NotImplementedError, match=r"cudnn\.SwigluFp4Decode serves rows 2-8 of 2-8,192; this run has"):
                selected(stack, (10, 0), sequences, tokens, key=KERNEL["mlp.gate_up"])
    for cc in OTHER_CLASSES:  # the entry asked for by its key on a class its rows of a pass do not name: declined by the class
        with pytest.raises(NotImplementedError, match=r"cudnn\.SwigluFp4Decode serves compute capability 10\.0; this device is"):
            selected("native", cc, 1, 1024, key=KERNEL["mlp.gate_up"])


# ---------------------------------------------------------------------- the rows the head of a pass is called with
@pytest.mark.cpu_only_test
def test_the_head_of_a_pass_is_planned_at_one_row_per_sequence():
    """A pass calls its head on the last row of every sequence, so the three blocks of the head are called with one token per
    sequence whatever the pass holds (``PromptPass.tokens_of``).  The plan of a pass selects their rows and asks their
    entries at that count and keeps it (``Plan.tokens_of``), makes their first use at it, and the census asks their
    entries at the rows of their own calls; every other block is asked at the tokens of the pass.  A row of the head
    that holds 128 rows therefore serves a pass of 8,192."""
    from model_samples import census
    from model_samples.blocks import DeviceFacts, plan, select_row
    from model_samples.qwen_dense import PromptPass, QwenDense, configs

    passes = QwenDense().pass_model()
    table = configs.PROMPT_PROVIDERS
    assert isinstance(passes, PromptPass) and [passes.tokens_of(block, 256) for block in table] == [1 if block in HEAD else 256 for block in table]
    assert passes.rows(4, 256)[-3:] == (4, 4, 4) and set(passes.rows(4, 256)[:-3]) == {1024}, "the rows of every call: what tokens_of says, times the sequences"
    asked = []
    resolved = plan(table, passes.regimes, DeviceFacts((10, 0)), 4, 256, "reference", model=passes, factories=_recording(asked))
    assert resolved.tokens == 256 and resolved.block_tokens == {block: 1 for block in HEAD}
    assert [resolved.tokens_of(block) for block in table] == [1 if block in HEAD else 256 for block in table]
    expected = {block: {(4, 1 if block in HEAD else 256)} for block in table}
    assert _counts(asked, "check", resolved) == expected, "the entry's own check: at the count the block is called with"
    resolved.first_use()
    assert _counts(asked, "first use", resolved) == expected, "the first use: no scratch call of the head at the rows of the pass"
    census.expected(resolved, passes)
    assert _counts(asked, "census", resolved) == {block: {(4 if block in HEAD else 1024,)} for block in table}
    del asked[:]
    census.expected(resolved, passes, rows=7)  # a caller that names the rows is asked at them, for every block
    assert _counts(asked, "census", resolved) == {block: {(7,)} for block in table}
    # the row: the head of a pass of 8,192 tokens is selected at one row, where its row serves; at the pass's count it would not
    head = table["output_head"]
    assert select_row("output_head", head, DeviceFacts((10, 0)), 1, passes.tokens_of("output_head", 8192), "native", None, passes).key == KERNEL["output_head"]
    assert select_row("output_head", head, DeviceFacts((10, 0)), 1, 8192, "native", None, passes).key == CHAIN["output_head"]


@pytest.mark.cpu_only_test
def test_a_plan_of_a_step_is_as_it_was():
    """The model of a decode step says nothing of the count its blocks are called with, so its plan is resolved as before: every
    block, the head included, at the tokens of the step -- a verify step of four tokens per sequence calls its head on
    every row --, the plan keeps no count of a block, and the census asks every entry at the rows of the step."""
    from model_samples import census
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.qwen_dense import QwenDense, configs

    model = QwenDense()
    assert not hasattr(model, "tokens_of")
    for tokens in (1, 4):
        asked = []
        resolved = plan(configs.PROVIDERS, model.regimes, DeviceFacts((10, 0)), 2, tokens, "reference", model=model, factories=_recording(asked))
        assert resolved.block_tokens == {} and all(resolved.tokens_of(block) == tokens for block in configs.PROVIDERS)
        resolved.first_use()
        census.expected(resolved, model)
        at_the_step = {block: {(2, tokens)} for block in configs.PROVIDERS}
        assert _counts(asked, "check", resolved) == _counts(asked, "first use", resolved) == at_the_step
        assert _counts(asked, "census", resolved) == {block: {(2 * tokens,)} for block in configs.PROVIDERS}


@pytest.mark.cpu_only_test
def test_the_load_compiles_the_head_of_a_pass_at_one_row_per_sequence(monkeypatch):
    """The load of a session of the route compiles each block of its pass at the count the block is called with: the head at
    one token per sequence, every other block at the chunk of the session; the blocks of its step at one token."""
    from model_samples import Session, TextIO, providers

    asked = []
    recording = _recording(asked)
    monkeypatch.setattr(providers, "factories", lambda: recording)
    model = _tiny_model()
    session = Session(model, TextIO.synthetic(model.geometry.vocab), sequences=2, stack="reference", device="cpu", capacity=40, prefill=ROUTE, pass_rows=1024)
    session.load()
    of_pass, chunk = session.pass_plans[session.pass_chunk], session.pass_chunk
    assert chunk == 512 and of_pass.block_tokens == {block: 1 for block in HEAD} and session.plan.block_tokens == {}
    assert _counts(asked, "compile", of_pass) == {block: {(2, 1 if block in HEAD else chunk)} for block in of_pass.rows}
    assert _counts(asked, "compile", session.plan) == {block: {(2, 1)} for block in session.plan.rows}


# ---------------------------------------------------------------------- a short part behind a step's override
def _without_the_interim_row(monkeypatch):
    """The table of a pass with the gate / up's rows of the step alone above its chain, for one test: a full chunk is then
    on the chain by its rows, which is where a part behind a load that kept no stored codes has a row to run on."""
    from model_samples.qwen_dense import configs

    block = "mlp.gate_up"
    monkeypatch.setitem(configs.PROMPT_PROVIDERS, block, [*configs._step_rows(block), configs.PROMPT_PROVIDERS[block][-1]])
    assert configs.GATE_UP_INTERIM_ROW not in configs.PROMPT_PROVIDERS[block] and len(configs.PROMPT_PROVIDERS[block]) == len(configs.GATE_UP_TILES) + 1


@pytest.mark.cpu_only_test
def test_a_steps_override_of_the_gate_up_leaves_every_part_of_a_pass_on_the_entry(monkeypatch):
    """A step's override of the gate / up block -- onto its chain, or onto the library's multiply over a bf16 copy --
    selects no row of a pass.  The full chunk is on the interim row, a plan of the load: the load keeps the block's
    4-bit codes in the entry's row order (``stored_weights``, ``stored_layouts``) beside the bf16 copy the step's row
    reads, every part of a prompt -- two rows, a tile, one row above a tile, a full chunk -- is on the entry, as the
    stack's own choice, and what a run says served the passes names the block among the kernels of every pass.
    Stated device facts, no load."""
    from model_samples import Session, TextIO, blocks, loop
    from model_samples.qwen_dense import QwenDense, configs

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    monkeypatch.setattr(blocks.Plan, "make_scale_elements", lambda self, scales: None)  # ... and nothing is made on the stated device
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)
    block, entry, chain = "mlp.gate_up", KERNEL["mlp.gate_up"], CHAIN["mlp.gate_up"]
    for stack in ("fe-entries", "native"):
        for named in (chain, "cublas.bf16_dequantized+torch_ref.silu_mul_quantize"):
            moved = Session(full, text, sequences=1, stack=stack, device="cuda:0", capacity=600, prefill=ROUTE, overrides={block: named})
            moved.plan_table()
            moved.weights = SimpleNamespace(stored=moved.stored_weights(), uncopied=moved.uncopied_weights(), laid_out=tuple(moved.stored_layouts()))
            assert moved.pass_chunk == 8192 and moved.plan.rows[block].key == named, "the step by the override"
            assert moved.pass_plans[moved.pass_chunk].rows[block] is configs.GATE_UP_INTERIM_ROW, "the full chunk by its rows: the interim row"
            assert block in moved.weights.stored and block in moved.weights.laid_out, f"{stack}: the load keeps the entry's form of the weight"
            assert block not in moved.weights.uncopied, "... beside the bf16 copy the step's row reads"
            parts = [moved.pass_plan(tokens) for tokens in (2, 26, ONE_TILE, ONE_TILE + 1, 1024)]
            assert [part.rows[block].key for part in parts] == [entry] * 5 and all(part.overridden == () for part in parts), stack
            assert [part.rows[block].rows[1] for part in parts] == [8, 32, ONE_TILE, 8192, 8192], "each on the row of its rows"
            moved._check_forms()  # every form a block of the session's plans reads is one the load kept
            for prompt in (26, 8192 + 26):
                fed = moved.fed_blocks(moved.prompt_parts(prompt))
                assert block in fed["kernels"] and block not in loop.pass_fallbacks(fed), (stack, named, prompt)


@pytest.mark.cpu_only_test
def test_a_short_part_behind_a_steps_override_of_the_gate_up_runs_on_the_row_of_the_full_chunk(monkeypatch):
    """A part of a pass that is planned behind the load runs a block on the row of the full chunk's plan where its own row
    reads a stored form the load did not keep.  The table of a pass has no such block while the gate / up has its
    interim row (the test above), so this test states the table without that row: the gate / up entry's four rows of
    the step, and the chain above 64 rows.  There a step's override of the gate / up block
    (``--provider mlp.gate_up=torch_ref.linear+torch_ref.silu_mul_quantize``)
    selects no row of a pass, and it takes the block's 4-bit codes out of what the load keeps: the step is on the chain
    by the override and the full chunk by its rows, so no plan the load is planned with multiplies on the weight in
    the entry's row order (``stored_weights``, ``stored_layouts``).  The table still has the entry's rows for a pass of
    2 to 64 rows.  A short prompt -- or the short last part of a long one --, planned at its first pass behind the
    load, runs the block on the row of the full chunk's plan, the chain: called on what such a load holds, a bf16 copy
    and no stored codes, it computes, where the entry would stop at the weight, and the forms the session checks
    before a step hold with the plan of that part among its plans.  Without the override the load keeps the codes and
    the part is on the entry; a part planned before the load is a plan of the load, which then keeps them too; a part
    of more than 64 rows is on the chain by its rows.  Stated device facts, no load."""
    from model_samples import Session, TextIO, blocks
    from model_samples.providers import Quant
    from model_samples.qwen_dense import QwenDense
    from model_samples.weights import BlockScaledTensor, dequantize, quantize_nvfp4

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    monkeypatch.setattr(blocks.Plan, "make_scale_elements", lambda self, scales: None)  # ... and nothing is made on the stated device
    _without_the_interim_row(monkeypatch)
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)
    block, entry, chain = "mlp.gate_up", KERNEL["mlp.gate_up"], CHAIN["mlp.gate_up"]

    def planned(stack, overrides):
        session = Session(full, text, sequences=1, stack=stack, device="cuda:0", capacity=600, prefill=ROUTE, overrides=overrides)
        session.plan_table()
        return session

    def loaded(stack, overrides):
        session = planned(stack, overrides)  # ... and what its load keeps: the forms and the layouts its plans name
        session.weights = SimpleNamespace(stored=session.stored_weights(), uncopied=session.uncopied_weights(), laid_out=tuple(session.stored_layouts()))
        return session

    # a call of the block on what such a load holds of the weight: the 4-bit operand, a bf16 copy without stored codes, the 4-bit output
    torch.manual_seed(11)
    width = 64
    copy = dequantize(quantize_nvfp4(torch.randn(128, width) * width**-0.5, 6.5 * width**-0.5 / (448 * 6)))
    operands = (quantize_nvfp4(torch.randn(26, width), 8.0 / (448 * 6)), copy, Quant("nvfp4", 32.0 / (448 * 6)))
    assert getattr(copy, "stored", None) is None

    for stack in ("fe-entries", "native"):
        plain = loaded(stack, {})
        assert block in plain.weights.stored and block in plain.weights.laid_out, f"{stack}: without the override the load keeps the entry's form"
        assert plain.pass_plan(26).rows[block].key == entry and plain.pass_plans[plain.pass_chunk].rows[block].key == chain, stack
        moved = loaded(stack, {block: chain})
        full_chunk = moved.pass_plans[moved.pass_chunk]
        assert moved.pass_chunk == 8192 and (moved.plan.rows[block].key, full_chunk.rows[block].key) == (
            chain,
            chain,
        ), "the step by the override, the full chunk by its rows"
        assert block not in moved.weights.stored and block not in moved.stored_layouts(), "no plan of the load multiplies on the entry's form of the weight"
        part = moved.pass_plan(26)
        codes = part[block](*operands)  # behind the load: the entry stops here, at a weight with no stored 4-bit codes
        assert isinstance(codes, BlockScaledTensor) and tuple(codes.shape) == (26, 64), "the chain's call: 26 rows of 4-bit codes"
        assert part.rows[block].key == chain and not getattr(
            part[block], "stored_weights", False
        ), f"{stack}: the part runs the block on the row of the full chunk's plan"
        assert part.overridden == () and moved.pass_plans[26] is part, "the stack's own choice, kept as the plan of that part"
        moved._check_forms()  # every form a block of the session's plans reads is one the load kept: the plan of the part among them
        assert [moved.pass_plan(tokens).rows[block].key for tokens in (2, 64, 65)] == [chain] * 3, "every part of the entry's rows, and one above them"
        early = planned(stack, {block: chain})
        assert early.pass_plan(26).rows[block].key == entry, "a part planned before the load is a plan of the load"
        assert block in early.stored_weights() and block in early.stored_layouts(), "... which then keeps the entry's form, in the entry's row order"
    # the stack of the entries alone keeps no weight of the MLP in a row order of its own: the one layout of its load is the attention block's
    assert list(loaded("fe-entries", {block: chain}).stored_layouts()) == [IN_AT_ATTENTION], "the stack of the entries alone: the attention block's weight"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("prompt", [26, 8192 + 26], ids=["a short prompt", "a short tail behind a full pass"])
def test_a_prompt_behind_a_steps_override_of_the_gate_up_onto_the_copys_row_is_fed_on_the_chain(monkeypatch, prompt):
    """On the table of a pass without the gate / up's interim row (``_without_the_interim_row``: the entry's four rows of
    the step, the chain above 64 rows), a step's override of the gate / up block onto the library's multiply over a
    bf16 copy (``--provider
    mlp.gate_up=cublas.bf16_dequantized+torch_ref.silu_mul_quantize``): the step is on the named row and the full chunk
    on the chain by its rows, so the load keeps no 4-bit codes of the weight (``stored_weights``).  The table still
    has the entry's rows for a pass of 2 to 64 rows.  A prompt of 26 tokens alone, and a prompt of 8,218 tokens -- one
    full chunk and a remainder of 26, planned at its first pass behind the load and behind the full pass -- feed
    every part on the chain: the block of each part, called in the order a run feeds the parts on what such a load
    holds of the weight (a bf16 copy and no stored codes), computes its rows, where the entry would stop at the
    weight; the forms the session checks before a step hold with the plans of the parts among its plans; and what a
    run says served the passes names the block under its chains, for every pass alike.  Stated device facts, no load."""
    from model_samples import Session, TextIO, blocks, loop
    from model_samples.providers import Quant
    from model_samples.qwen_dense import QwenDense
    from model_samples.weights import BlockScaledTensor, dequantize, quantize_nvfp4

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    _without_the_interim_row(monkeypatch)
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)
    block, entry, chain = "mlp.gate_up", KERNEL["mlp.gate_up"], CHAIN["mlp.gate_up"]
    over_a_copy = "cublas.bf16_dequantized+torch_ref.silu_mul_quantize"
    torch.manual_seed(13)
    width = 64
    copy = dequantize(quantize_nvfp4(torch.randn(128, width) * width**-0.5, 6.5 * width**-0.5 / (448 * 6)))
    assert getattr(copy, "stored", None) is None

    for stack in ("fe-entries", "native"):
        session = Session(full, text, sequences=1, stack=stack, device="cuda:0", capacity=600, prefill=ROUTE, overrides={block: over_a_copy})
        session.plan_table()
        assert (session.plan.rows[block].key, session.pass_plans[session.pass_chunk].rows[block].key) == (over_a_copy, chain), stack
        assert any(row.key == entry for row in session.pass_model.provider_table[block]), "the table of a pass still has the entry's rows"
        # what its load keeps: the forms and the layouts its plans name -- no 4-bit codes of the gate / up weight
        session.weights = SimpleNamespace(stored=session.stored_weights(), uncopied=session.uncopied_weights(), laid_out=tuple(session.stored_layouts()))
        assert block not in session.weights.stored and block not in session.weights.laid_out, stack
        parts = session.prompt_parts(prompt)
        assert session.pass_chunk == 8192 and loop.parts_text(parts) == {26: "26 tokens", 8192 + 26: "8,192 + 26 tokens"}[prompt]
        for _, tokens in parts:  # in the order a run feeds them: the full pass first, the remainder behind it
            part = session.pass_plan(tokens)
            operands = (quantize_nvfp4(torch.randn(tokens, width), 8.0 / (448 * 6)), copy, Quant("nvfp4", 32.0 / (448 * 6)))
            codes = part[block](*operands)  # the entry stops here, at a weight with no stored 4-bit codes
            assert isinstance(codes, BlockScaledTensor) and tuple(codes.shape) == (tokens, 64), (stack, tokens)
            assert part.rows[block].key == chain and not getattr(part[block], "stored_weights", False), f"{stack}: the part of {tokens} tokens is on the chain"
        assert session.pass_plans[26].overridden == (), "the stack's own choice for the short part, not a selected row"
        session._check_forms()  # every form a block of the session's plans reads is one the load kept
        fed = session.fed_blocks(parts)
        assert block in fed["chains"] and not any(label.startswith(block) for label in fed["kernels"] + fed["copies"]), f"{stack}: named as every pass ran it"
        assert block in loop.pass_fallbacks(fed), "the block of every pass on a fallback row: the time of that prompt is no figure of record"


# ---------------------------------------------------------------------- what served the passes of a prompt
@pytest.mark.cpu_only_test
def test_what_served_the_mlp_and_the_head_in_the_passes_of_a_prompt_is_read_from_the_parts_it_was_fed_in(monkeypatch):
    """The gate / up entry serves every pass of 2 to 8,192 rows: up to 64 rows on its rows of the step, above them on the
    interim row.  The full chunk's plan -- the table of a pass a run prints before the load, ``Session.pass_blocks`` --
    therefore names the entry for the block, as the plan of a prompt of 26 tokens of one sequence does.  What a run
    says served the passes of a prompt it fed (``Session.fed_blocks``, the list of a performance report and of its
    first-token line) is read from the plan of every part: a short prompt, a prompt of a full chunk and a short
    remainder and a prompt whose passes are all above 64 rows name the block once, among the kernels.  A pass above 64
    rows names it once more, in the list of the interim rows -- with the passes that ran it there where a shorter part
    did not --, by the attribute of its row and not by what the row says it serves: a time of such a prompt is no
    figure of record, though none of its blocks is on a fallback row.  A prompt of one token is a decode step and ran
    no pass: its lists are the full chunk's three, and no interim row is named for a request that ran on none.  The down
    multiply and the head, whose rows serve every pass, are named alike for every part, and so is the
    in-projection: its entry serves up to 32 rows and the graph's row behind it every pass above them, a kernel either
    way.  On the stack of the entries the out-projection is on its chain below the graph's first row count and is
    named with its own passes; the down multiply and the head stay on their chains there, the blocks such a pass
    keeps on a fallback row.  Rows count, not tokens, and the head's quantise entry serves one
    sequence.  A step's override selects no row of a pass: the part behind it is named on the entry it ran.  The
    attention block of a pass, whose row
    serves every pass of one and of four sequences on the two stacks that run it, is named alike for every part.  So is
    the norm, whose row of a pass serves those two stacks at every row count and leads the kernels of every part there.
    A block that is served two ways among the passes of a prompt is named in both lists, each time with the passes it
    is said of: the out-projection on the stack of the entries and, on the table without the interim row, the gate /
    up -- there a full chunk keeps the block on its chain and a part behind a step's override runs on that row.
    The two sentences of a pass above 64 rows that the sample's README shows are the printed ones.
    Stated device facts, no load."""
    from model_samples import Session, TextIO, blocks, loop
    from model_samples.qwen_dense import QwenDense, configs

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    monkeypatch.setattr(blocks.Plan, "make_scale_elements", lambda self, scales: None)  # ... and nothing is made on the stated device
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)
    gate_up, down, quantise, head = BLOCKS
    in_projection, recurrence, out_projection, attention = "projection.fp8.in", "linear_attention.prompt", "projection.fp8.out", "attention.prompt"
    norm = "add_norm_quantize"  # this branch's row of a pass: a kernel in the stacks ``native`` and ``fe-entries`` at every row count

    def loaded(stack, sequences=1, **more):
        session = Session(full, text, sequences=sequences, stack=stack, device="cuda:0", capacity=600, **{"prefill": ROUTE, **more})
        session.plan_table()
        session.weights = SimpleNamespace(stored=session.stored_weights(), uncopied=session.uncopied_weights())  # what its load keeps
        return session

    def fed(session, tokens):
        """``(the parts of a prompt of ``tokens`` tokens as a run prints them, what served the passes among them)``."""
        parts = session.prompt_parts(tokens)
        return loop.parts_text(parts), session.fed_blocks(parts)

    def of_passes(label, tokens):
        return f"{label} (passes of {tokens} tokens)"

    native = loaded("native")
    nominal = native.pass_blocks()  # of the full chunk: what the table of a pass and the line before the load say
    on_kernels = [norm, in_projection, recurrence, out_projection, gate_up, down, attention, quantise, head]
    on_the_steps_rows = {"kernels": on_kernels, "copies": [], "chains": []}  # a kernel row under every block, none of them an interim row
    assert native.pass_chunk == 8192 and nominal == {**on_the_steps_rows, "interim": [gate_up]}, "the gate / up of a full chunk is on the interim row"
    assert native.pass_plans[8192].rows[gate_up] is configs.GATE_UP_INTERIM_ROW
    assert loop.pass_fallbacks(nominal) == [] and loop.pass_interim(nominal) == [gate_up], "no block on a fallback row, one on an interim row"
    # a short prompt: its one pass ran the entry on the row of its token tile -- the kernels the full chunk's list names, and no interim row
    parts, short = fed(native, 26)
    assert parts == "26 tokens" and short == on_the_steps_rows
    assert native.pass_plans[26].rows[gate_up].key == KERNEL[gate_up] and native.pass_plans[26].rows[gate_up] is not configs.GATE_UP_INTERIM_ROW
    assert short == loop.served_by(native.pass_plans[26]), "read from the plan the pass runs on"
    said = loop.pass_blocks_text(short)
    assert said == f"of a pass a kernel serves {', '.join(short['kernels'])}", "with the norm's row no block of this pass is left on a chain"
    assert gate_up not in loop.pass_fallbacks(short) and loop.pass_fallbacks(short) == short["chains"], "a block on a fallback row is named; this pass has none"
    assert loop.pass_interim(short) == [], "... and none on an interim row: the one shape of a pass whose time no row keeps from being a figure of record"
    # 2 to 8,192 rows: the graph's row serves the in-projection behind its entry's last row count, the library's the out-projection in
    # front of the graph's first, the interim row the gate / up above its last token tile -- a kernel row under every block of the pass,
    # at either end and on either side of each row's limit; and above the last token tile one of them is the interim row
    for tokens in (2, 32, 33, 40, 63, ONE_TILE, ONE_TILE + 1, 130, 1024, 8192):
        wider = fed(native, tokens)[1]
        assert (
            wider == (short if tokens <= ONE_TILE else nominal) and loop.pass_fallbacks(wider) == []
        ), f"a pass of {tokens} rows has no block on a fallback row"
        assert loop.pass_interim(wider) == (
            [gate_up] if tokens > ONE_TILE else []
        ), f"a pass of {tokens} rows: the gate / up on the interim row above {ONE_TILE}"
    above = f"{said}; of them on an interim row: {gate_up}"
    assert loop.pass_blocks_text(fed(native, ONE_TILE + 1)[1]) == above, "one row above a token tile: the line of a pass names no chain, and the interim row"
    for tokens, parts in ((65, "65 tokens"), (8192, "8,192 tokens"), (8192 + 65, "8,192 + 65 tokens"), (2 * 8192 + 1, "2 x 8,192 tokens + 1 decode step")):
        assert fed(native, tokens) == (parts, nominal), tokens
    # a prompt of one token is a decode step: no pass ran, so its lists are the full chunk's three without the interim row -- what a
    # pass would run on, and no row that keeps the time of a request that ran on none from being a figure of record
    parts, of_none = fed(native, 1)
    assert parts == "1 decode step" and loop.fed_counts(native.prompt_parts(1)) == (0, 1), "one decode step, no pass"
    assert of_none == on_the_steps_rows and loop.pass_interim(of_none) == [] == loop.pass_fallbacks(of_none), "the kernels of a full chunk, no interim row"
    assert loop.pass_blocks_text(of_none) == said and native.pass_blocks() == nominal, "the full chunk's own list, of the line before the load, keeps the row"
    # a full chunk and a short remainder: the block is on the interim row in one pass and on a row of the step in the other -- the entry in
    # both, named once among the kernels, and on the interim row with the pass that ran it there; so is the in-projection named once, on its
    # entry in the remainder and on the graph in the full chunk
    for tokens, parts in ((8192 + 26, "8,192 + 26 tokens"), (8192 + 40, "8,192 + 40 tokens"), (3 * 8192 + 2, "3 x 8,192 + 2 tokens")):
        assert fed(native, tokens) == (parts, {**on_the_steps_rows, "interim": [of_passes(gate_up, "8,192")]}), tokens
    assert loop.pass_blocks_text(fed(native, 8192 + 26)[1]) == f"{said}; of them on an interim row: {of_passes(gate_up, '8,192')}"
    # the mark is the row's attribute, not what the row says it serves: the same row without it -- its range, its form and its words kept --
    # is a kernel row like the others, and the list of a full chunk names no interim row
    unmarked = dataclasses.replace(configs.GATE_UP_INTERIM_ROW, interim=False)
    assert unmarked.serves == configs.GATE_UP_INTERIM_ROW.serves and unmarked.serves.endswith(", one launch")
    with monkeypatch.context() as patched:
        patched.setitem(
            configs.PROMPT_PROVIDERS, gate_up, [unmarked if row is configs.GATE_UP_INTERIM_ROW else row for row in configs.PROMPT_PROVIDERS[gate_up]]
        )
        dropped = loaded("native")
        assert dropped.pass_plans[8192].rows[gate_up] is unmarked and dropped.pass_blocks() == on_the_steps_rows == fed(dropped, 8192)[1]
        assert loop.pass_interim(dropped.pass_blocks()) == [] and loop.pass_blocks_text(dropped.pass_blocks()) == said
    # ... and it is the one row of the tables that carries it
    tables = (configs.PROVIDERS, configs.PROMPT_PROVIDERS, configs.DRAFTER_PROVIDERS, configs.DRAFT_WRITE_PROVIDERS)
    assert [row for table in tables for rows in table.values() for row in rows if row.interim] == [configs.GATE_UP_INTERIM_ROW]
    # rows, not tokens: at four sequences a pass of 16 tokens is 64 rows and one of 17 tokens 68; the quantise entry of the head serves one sequence
    four = loaded("native", sequences=4)
    assert four.pass_chunk == 2048 and four.pass_blocks()["kernels"] == [norm, in_projection, recurrence, out_projection, gate_up, down, attention, head]
    assert four.pass_blocks()["chains"] == [quantise] and four.pass_blocks()["interim"] == [gate_up]
    assert fed(four, 17)[1] == four.pass_blocks(), "68 rows: the entry, on the interim row as in the full chunk"
    assert (
        fed(four, 16)[1] == fed(four, 8)[1] == {kind: labels for kind, labels in four.pass_blocks().items() if kind != "interim"}
    ), "64 rows, 32 rows: the entry"
    assert four.pass_plans[16].rows[gate_up].rows == (33, ONE_TILE) and four.pass_plans[17].rows[gate_up] is configs.GATE_UP_INTERIM_ROW
    # the stack of the entries alone: the two entries of the MLP and of the head beside the in-projection's, the recurrence and the attention
    # block; the down multiply and the head on their chains, at every row count: the blocks a pass of this stack keeps on a fallback row;
    # the out-projection on its chain in a pass below 64 rows and on the graph from there on, named with its passes
    entries = loaded("fe-entries")
    assert entries.pass_blocks() == {
        "kernels": [norm, in_projection, recurrence, out_projection, gate_up, attention, quantise],
        "copies": [],
        "chains": [down, head],
        "interim": [gate_up],
    }
    assert fed(entries, 26)[1]["kernels"] == [norm, in_projection, recurrence, gate_up, attention, quantise]
    assert fed(entries, 26)[1]["chains"] == [out_projection, down, head] == loop.pass_fallbacks(fed(entries, 26)[1])
    assert fed(entries, 65)[1] == fed(entries, 8192)[1] == entries.pass_blocks() and loop.pass_fallbacks(entries.pass_blocks()) == [down, head]
    # one token on this stack: the three lists of the full chunk as they are, its chains among them, and no interim row
    assert fed(entries, 1) == ("1 decode step", {kind: labels for kind, labels in entries.pass_blocks().items() if kind != "interim"})
    said = loop.pass_blocks_text(entries.pass_blocks())
    assert said == (
        f"of a pass a kernel serves {', '.join(entries.pass_blocks()['kernels'])}; of them on an interim row: {gate_up}; a reference chain serves {down}, {head}"
    )
    # the sample's README shows the words of a run for a pass above 64 rows: this stack's sentence whole, and that of the stack
    # ``native`` at four sequences with the kernels between the first and the last left out -- both as they are printed here
    page = " ".join((MODELS / "README.md").read_text(encoding="utf-8").split())
    shortened = loop.pass_blocks_text(four.pass_blocks()).replace(", ".join(four.pass_blocks()["kernels"][1:-1]), "...")
    assert said in page, "the README's sentence of this stack is the printed one"
    assert shortened.startswith(f"of a pass a kernel serves {norm}, ..., {head}; ") and shortened in page, "... and so is the one of four sequences"
    assert "interim" not in fed(entries, 26)[1], "a pass of 26 rows: the entry on the row of its token tile"
    both = fed(entries, 8192 + 26)[1]
    assert both["kernels"] == [norm, in_projection, recurrence, of_passes(out_projection, "8,192"), gate_up, attention, quantise]
    assert both["chains"] == [of_passes(out_projection, 26), down, head], "the remainder ran the out-projection on its chain"
    assert both["interim"] == [of_passes(gate_up, "8,192")] == loop.pass_interim(both), "the full chunk ran the gate / up on the interim row"
    assert of_passes(out_projection, 26) in loop.pass_fallbacks(both), "a block of one pass on a fallback row: the time of that prompt is no figure of record"
    for stack in ("fe-cublas", "reference"):  # a stack without the rows: no change
        other = loaded(stack)
        assert fed(other, 26)[1] == fed(other, 8192 + 26)[1] == other.pass_blocks() and gate_up in other.pass_blocks()["chains"], stack
    # a step's override selects no row of a pass: the part behind it runs the entry, and is named as it ran
    moved = loaded("native", overrides={gate_up: CHAIN[gate_up]})
    assert moved.plan.rows[gate_up].key == CHAIN[gate_up] and moved.pass_blocks() == nominal and moved.pass_plan(26).rows[gate_up].key == KERNEL[gate_up]
    assert fed(moved, 26)[1] == short and fed(moved, 8192 + 26)[1] == fed(native, 8192 + 26)[1]
    # route decode-step has no pass: no parts, no list
    steps = loaded("native", prefill="decode-step")
    assert steps.prompt_parts(26) == [] and steps.fed_blocks([]) is None and steps.pass_blocks() is None

    # a block served two ways among the passes of a prompt, on the table without the interim row: the gate / up of a full chunk is on its
    # chain there and that of a short part on its entry, and each list says of which passes
    _without_the_interim_row(monkeypatch)
    without = loaded("native")
    lists = without.pass_blocks()
    assert lists == {"kernels": [label for label in on_kernels if label != gate_up], "copies": [], "chains": [gate_up]}
    assert fed(without, 26)[1] == short and fed(without, ONE_TILE)[1] == short, "up to 64 rows: the entry, a kernel row under every block"
    # one row more: the entry's rows of the step end at 64 rows, the line names the chain and the pass keeps a block on a fallback row
    beyond = fed(without, ONE_TILE + 1)[1]
    said = loop.pass_blocks_text(beyond)
    assert beyond == lists and said == f"of a pass a kernel serves {', '.join(beyond['kernels'])}; a reference chain serves {gate_up}"
    assert loop.pass_fallbacks(beyond) == beyond["chains"] == [gate_up], "a block on a fallback row remains: no figure of record"
    parts, both = fed(without, 8192 + 26)
    assert parts == "8,192 + 26 tokens" and both["copies"] == []
    assert both["kernels"] == [norm, in_projection, recurrence, out_projection, of_passes(gate_up, 26), down, attention, quantise, head]
    assert both["chains"] == [of_passes(gate_up, "8,192")]
    said = loop.pass_blocks_text(both)
    assert f", {of_passes(gate_up, 26)}, {down}, " in said.split("; ")[0] and said.split("; ")[1] == f"a reference chain serves {of_passes(gate_up, '8,192')}"
    assert of_passes(gate_up, "8,192") in loop.pass_fallbacks(both), "the full chunk ran the block on its chain: the time of that prompt is no figure of record"
    longer = fed(without, 8192 + 40)[1]  # ... a remainder of 33 to 64 tokens: the gate / up block alone is served two ways
    assert longer["kernels"] == [norm, in_projection, recurrence, out_projection, of_passes(gate_up, 40), down, attention, quantise, head]
    assert fed(without, 3 * 8192 + 2)[1]["kernels"][4] == of_passes(gate_up, 2), "three full chunks and a remainder of two tokens: 3 x 8,192 + 2"
    four = loaded("native", sequences=4)
    assert fed(four, 16)[1]["kernels"] == [norm, in_projection, recurrence, out_projection, gate_up, down, attention, head]
    assert fed(four, 17)[1] == four.pass_blocks() and gate_up in four.pass_blocks()["chains"], "68 rows of four sequences: the chain"
    # ... and behind a step's override the part runs on the row of the full chunk's plan, the chain: named as it ran
    moved = loaded("native", overrides={gate_up: CHAIN[gate_up]})
    assert moved.pass_blocks() == lists and moved.pass_plan(26).rows[gate_up].key == CHAIN[gate_up]
    assert fed(moved, 26)[1] == lists


# ---------------------------------------------------------------------- the library's rows
@pytest.mark.cpu_only_test
def test_stack_native_without_the_library_declines_and_does_not_fall_to_a_chain(monkeypatch):
    """Where the plan of a pass is for a device the library launches on and the package is not installed, the row of the
    library's multiply declines by its name: the plan raises, and no chain serves in its place.  The stack that runs
    without the package has no such row.  The first row of the library a plan of a pass meets is the out-projection's
    8-bit multiply in a pass below 64 rows, which declines the same way; with that block on its chain, and from 64
    rows, where the graph the sample builds serves it, the decline is the 4-bit multiply's."""
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.providers import flashinfer_calls
    from model_samples.qwen_dense import QwenDense, configs

    passes = QwenDense().pass_model()
    facts = DeviceFacts((10, 0), "stated device", 148, 200 << 30, 200 << 30)
    monkeypatch.setattr(flashinfer_calls.LibraryBlock, "first_use_devices", ("cpu",))  # this test's device: nothing is launched
    monkeypatch.setattr(flashinfer_calls, "installed", lambda: None)
    out_on_chain = {"projection.fp8.out": "torch_ref.linear"}  # the out-projection's row is not this module's
    for sequences, tokens in ((1, 8192), (1, 64), (4, 16)):
        with pytest.raises(NotImplementedError, match=r"flashinfer\.gemm\.mm_fp4 needs .* which is not installed"):
            plan(configs.PROMPT_PROVIDERS, passes.regimes, facts, sequences, tokens, "native", out_on_chain, model=passes, options={"device": "cpu"})
        with pytest.raises(NotImplementedError, match=r"flashinfer\.gemm\.mm_fp4 needs .* which is not installed"):
            plan(configs.PROMPT_PROVIDERS, passes.regimes, facts, sequences, tokens, "native", model=passes, options={"device": "cpu"})
    for sequences, tokens in ((1, 63), (1, 33), (4, 10)):  # below the graph's first row count the library's 8-bit multiply is met first
        with pytest.raises(NotImplementedError, match=r"flashinfer\.gemm\.mm_fp4 needs .* which is not installed"):
            plan(configs.PROMPT_PROVIDERS, passes.regimes, facts, sequences, tokens, "native", out_on_chain, model=passes, options={"device": "cpu"})
        with pytest.raises(NotImplementedError, match=r"flashinfer\.gemm\.bmm_fp8 needs .* which is not installed"):
            plan(configs.PROMPT_PROVIDERS, passes.regimes, facts, sequences, tokens, "native", model=passes, options={"device": "cpu"})
    resolved = plan(configs.PROMPT_PROVIDERS, passes.regimes, facts, 1, 8192, "fe-entries", model=passes, options={"device": "cpu"})
    assert (resolved.rows["mlp.down"].key, resolved.rows["output_head"].key) == (CHAIN["mlp.down"], CHAIN["output_head"])


@pytest.mark.cpu_only_test
def test_the_operand_of_the_librarys_multiply_and_the_launch_of_a_chains_scales():
    """The library's multiply reads its 4-bit operand in the layout of its kernel.  From the entry in front of it the block
    scales come in that layout and are handed over as they are; from a reference chain they come row by row, and the
    block brings them into the layout -- the same bytes, by a launch of PyTorch's.  A bf16 operand is refused by name.
    The census of a call follows the plan: behind a chain it names PyTorch's launches beside the library's kernel --
    the down multiply of a pass whose gate / up an override put back on its chain, the head of a pass of several
    sequences --, behind the entry the library's one launch alone, which is the decode step's pair: at 64 rows and,
    behind the interim row, at 1,024.  The planned kernel table of a run prints the same entries the kernel check
    holds a call to."""
    from model_samples import census
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.qwen_dense import QwenDense, configs
    from model_samples.weights import BlockScaledTensor, TiledBlockScaledTensor, tile_scales

    model = QwenDense()
    passes = model.pass_model()

    def of_pass(sequences, tokens, stack="native", overrides=None):
        return plan(configs.PROMPT_PROVIDERS, passes.regimes, DeviceFacts((10, 0)), sequences, tokens, stack, overrides, model=passes)

    large, small, several = of_pass(1, 1024), of_pass(1, 64), of_pass(4, 16)
    chained = of_pass(1, 1024, overrides={"mlp.gate_up": CHAIN["mlp.gate_up"]})  # the gate / up put back on its chain: the operand comes row by row
    down = large["mlp.down"]
    generator = torch.Generator().manual_seed(3)
    codes = torch.randint(0, 256, (128, 16), dtype=torch.uint8, generator=generator)
    scales = torch.randint(0, 256, (128, 4), dtype=torch.uint8, generator=generator)
    by_row, tiled = BlockScaledTensor(codes, scales, 0.5), TiledBlockScaledTensor(codes, tile_scales(scales), 0.5)
    for operand in (by_row, tiled):
        got = down._operand(operand)
        assert got[0] is codes and torch.equal(got[1], tiled.tiled_scales) and got[2] == 0.5, type(operand).__name__
    assert down._operand(tiled)[1] is tiled.tiled_scales, "the entry's operand is handed over as it is"
    with pytest.raises(ValueError, match="multiplies packed 4-bit codes with their block scales; this block is handed Tensor"):
        down._operand(torch.zeros(2, 32, dtype=torch.bfloat16))

    def ids(block, resolved):
        return [(kernel.id, kernel.origin, kernel.relation) for kernel in resolved[block].kernels_in(resolved)]

    library, layout = ("fi_mm_fp4", "FlashInfer", "exact"), ("pytorch", "PyTorch", "fallback")
    assert large.rows["mlp.gate_up"] is configs.GATE_UP_INTERIM_ROW and small.rows["mlp.gate_up"].key == KERNEL["mlp.gate_up"]
    assert chained.rows["mlp.gate_up"].key == CHAIN["mlp.gate_up"] and chained.overridden == ("mlp.gate_up",)
    assert ids("mlp.down", chained) == [library, layout] and ids("mlp.down", large) == ids("mlp.down", small) == [library]
    assert (large.rows["output_head.quantize"].key, several.rows["output_head.quantize"].key) == (KERNEL["output_head.quantize"], CHAIN["output_head.quantize"])
    assert ids("output_head", large) == [library] and ids("output_head", several) == [library, layout]
    assert ids("mlp.down", several) == [library], "64 rows of four sequences: behind the entry"
    step = plan(configs.PROVIDERS, model.regimes, DeviceFacts((10, 0)), 4, 1, "native", model=model)
    assert ids("mlp.down", step) == ids("output_head", step) == [library], "the decode step's pair: as it was"
    # the gate / up entry reads the row of the norm in front of the MLP the same way.  Behind the norm's chain -- an override of the
    # block, here -- the scales come row by row; behind its kernel, in a pass as in a step, the call is the entry's one launch
    entry = ("swiglu_fp4", "cuDNN FE", "exact")
    norm_on_chain = {"add_norm_quantize": "torch_ref.add_norm_quantize"}
    behind_chain = [
        plan(configs.PROMPT_PROVIDERS, passes.regimes, DeviceFacts((10, 0)), *shape, "native", norm_on_chain, model=passes) for shape in ((1, 64), (4, 16))
    ]
    assert [resolved.rows["add_norm_quantize"].band for resolved in behind_chain] == ["same", "same"] != [step.rows["add_norm_quantize"].band] * 2
    assert [ids("mlp.gate_up", resolved) for resolved in behind_chain] == [[entry, layout]] * 2 and ids("mlp.gate_up", step) == [entry]
    assert (small.rows["add_norm_quantize"].band, several.rows["add_norm_quantize"].band) == (step.rows["add_norm_quantize"].band,) * 2
    assert (
        ids("mlp.gate_up", small) == ids("mlp.gate_up", several) == ids("mlp.gate_up", large) == [entry]
    ), "behind the norm's kernel row of a pass: the decode step's pair"
    assert large["mlp.gate_up"].kernels[0].launches == 1, "the interim row: one launch of the entry's kernel per call, at every row count of a pass"
    behind_chain.append(plan(configs.PROMPT_PROVIDERS, passes.regimes, DeviceFacts((10, 0)), 1, 1024, "native", norm_on_chain, model=passes))
    assert behind_chain[-1].rows["mlp.gate_up"] is configs.GATE_UP_INTERIM_ROW and ids("mlp.gate_up", behind_chain[-1]) == [
        entry,
        layout,
    ], "... as on a row of the step"
    assert all(step[block].kernels_in(step) is step[block].kernels for block in step.rows), "a decode step on its kernels: every census entry as it was"

    # the planned kernel table names, per block, the entries of the plan: the same ones ``expected`` holds a call to
    def planned(resolved):
        lines = [line.split("  ") for line in census.table(resolved).splitlines()[2:]]
        return {cells[1].strip(): [cell.strip() for cell in cells[2:] if cell.strip()] for cells in lines if cells[1].strip() in resolved.rows}

    for resolved in (large, small, several, step, chained):
        printed = planned(resolved)
        for block in ("mlp.gate_up", "mlp.down", "output_head"):
            assert ", ".join(kernel.id for kernel in resolved[block].kernels_in(resolved)) in printed[block], (block, printed[block])
    assert "fi_mm_fp4, pytorch" in planned(chained)["mlp.down"] and not any("fi_mm_fp4, pytorch" in planned(behind)["mlp.down"] for behind in (large, small))
    assert "fi_mm_fp4, pytorch" in planned(several)["output_head"] and "fi_mm_fp4, pytorch" not in planned(large)["output_head"]
    assert not any(
        "pytorch" in cell for block in ("mlp.gate_up", "mlp.down", "output_head") for cell in planned(step)[block]
    ), "a decode step's table: as it was"

    # the census of a pass asks a block that states its entries for the plan, and no other
    asked, mark = [], census.Kernel("pytorch", "a stand-in's own launches")
    recording = _recording(asked)
    recording[CHAIN["mlp.down"]] = type("Stating", (recording[CHAIN["mlp.down"]],), {"kernels_in": lambda self, of: (*self.kernels, mark)})
    chains = plan(configs.PROMPT_PROVIDERS, passes.regimes, DeviceFacts((10, 0)), 1, 64, "reference", model=passes, factories=recording)
    sites = census.expected(chains, passes)
    assert all((mark in site.kernels) == (chains.rows[site.block].key == CHAIN["mlp.down"]) for site in sites) and len(sites) == passes.calls_per_pass()
    assert all(site.kernels == chains[site.block].kernels for site in sites if mark not in site.kernels)


# ---------------------------------------------------------------------- the bars beside the band, and the held pass
@pytest.mark.cpu_only_test
def test_the_cosine_beside_the_band_of_a_row_wise_block():
    """Every bf16 output of a call of a row-wise block of a pass is held, row by row, to its twin's at a cosine above
    ``BLOCK_COSINE``; the largest distance of an element is counted against ``BLOCK_ABSOLUTE`` and gates nothing.  A
    row that is its twin's byte for byte is at 1; a row of another direction, and a cosine that is not a number, fail
    the row and stay: no later call and no later output of the same call that holds puts its figure, or a pass, in
    their place.  Codes and block scales are no bf16 output, and this judge reads none of them."""
    from model_samples import tie_out

    assert (tie_out.BLOCK_COSINE, tie_out.BLOCK_ABSOLUTE) == (0.999, 0.02) and set(BAND.values()) <= set(tie_out.ROW_WISE_BANDS)
    assert "gdn_prompt_op" not in tie_out.ROW_WISE_BANDS and "same" not in tie_out.ROW_WISE_BANDS
    generator = torch.Generator().manual_seed(5)
    rows = torch.randn(4, 32, generator=generator).to(torch.bfloat16)
    stats = tie_out.BlockStats("bf16_rounding")
    tie_out._judge_rows(stats, (rows,), (rows.clone(),))
    assert (stats.row_outputs, stats.row_cosine, stats.row_distance, stats.row_beyond, stats.ok) == (1, 1.0, 0.0, 0, True)
    near = (rows.float() * 1.004).to(torch.bfloat16)  # every element moved by a rounding or two: the direction of a row holds
    tie_out._judge_rows(stats, (near,), (rows,))
    assert stats.row_outputs == 2 and tie_out.BLOCK_COSINE < stats.row_cosine <= 1.0 and stats.row_distance > 0.0 and stats.ok
    assert "gated above 0.999" in stats.line() and "printed, not gated" in stats.line()
    far = rows.clone()
    far[2] = -far[2]  # one row of four points the other way: the smallest cosine of a row is what is gated
    tie_out._judge_rows(stats, (far,), (rows,))
    assert stats.row_cosine == pytest.approx(-1.0) and not stats.ok and stats.row_beyond > 0
    tie_out._judge_rows(stats, (rows,), (rows.clone(),))
    assert not stats.ok, "a row that failed stays failed"
    zeros = tie_out.BlockStats("bf16_rounding")
    tie_out._judge_rows(zeros, (torch.zeros(2, 8, dtype=torch.bfloat16),), (torch.zeros(2, 8, dtype=torch.bfloat16),))
    assert zeros.ok and zeros.row_cosine == 1.0, "two rows of zeros are equal"
    tie_out._judge_rows(zeros, (torch.zeros(2, 8, dtype=torch.bfloat16),), (torch.ones(2, 8, dtype=torch.bfloat16),))
    assert not zeros.ok and math.isnan(zeros.row_cosine), "a row of zeros against one that is not has no angle"
    tie_out._judge_rows(zeros, (rows,), (rows.clone(),))
    assert (
        not zeros.ok and math.isnan(zeros.row_cosine) and zeros.row_outputs == 3
    ), "a later call that holds does not print over a cosine that was not a number"
    both = tie_out.BlockStats("bf16_rounding")
    tie_out._judge_rows(both, (torch.zeros(2, 8, dtype=torch.bfloat16), rows), (torch.ones(2, 8, dtype=torch.bfloat16), rows.clone()))
    assert not both.ok and math.isnan(both.row_cosine), "two bf16 outputs of one call: the second, which holds, does not pass the first, which is not a number"
    codes = tie_out.BlockStats("row_quantize_fp4")
    tie_out._judge_rows(codes, (torch.zeros(2, 8, dtype=torch.uint8),), (torch.ones(2, 8, dtype=torch.uint8),))
    assert (codes.row_outputs, codes.ok) == (0, True) and "gated above" not in codes.line()


@pytest.mark.cpu_only_test
def test_an_output_of_the_twin_that_no_row_is_held_to_fails_the_bar():
    """The bar of a row-wise block of a pass holds every bf16 output of the twin, row by row, to the block's output in its
    place.  Where the block hands none there, or a tensor of another shape or dtype, no row of that output is held to
    anything: the cosine stays at 1 and the line prints no figure of a pass.  Such an output is counted and fails the
    bar; the line names the count beside the figures of the outputs that were held, and a later call that holds does
    not pass the block.  Through the hook of a checked pass: a block that hands one row where its twin hands four
    equal rows is inside the band, element against element, and fails by the bar.  An output of the twin that is no
    bf16 tensor is not this bar's, as before."""
    from model_samples import tie_out

    generator = torch.Generator().manual_seed(5)
    rows = torch.randn(4, 32, generator=generator).to(torch.bfloat16)
    unheld = "OF THE TWIN HELD TO NO ROW OF THE BLOCK"
    for out, what in (((rows[:1].clone(),), "another shape"), ((), "none handed"), ((rows.float(),), "another dtype")):
        stats = tie_out.BlockStats("bf16_rounding")
        tie_out._judge_rows(stats, out, (rows,))
        assert not stats.ok, (what, stats.line())
        assert (stats.row_outputs, stats.row_unheld, stats.row_cosine) == (0, 1, 1.0) and stats.line().endswith(f"; of a pass: 1 OUTPUT {unheld}"), what
        tie_out._judge_rows(stats, (rows.clone(),), (rows,))
        assert not stats.ok and (stats.row_outputs, stats.row_unheld) == (1, 1), "a later call that holds does not pass the block"
        assert "the cosine of a row of a bf16 output >= 1.000000000 (gated above 0.999)" in stats.line() and stats.line().endswith(
            f"; of a pass: 1 OUTPUT {unheld}"
        )
    two = tie_out.BlockStats("bf16_rounding")
    tie_out._judge_rows(two, (rows.clone(),), (rows, rows.clone()))
    tie_out._judge_rows(two, (rows.clone(), rows[:0].clone()), (rows, rows.clone()))
    assert not two.ok and (two.row_outputs, two.row_unheld) == (2, 2) and two.line().endswith(f"; of a pass: 2 OUTPUTS {unheld}")
    codes = tie_out.BlockStats("row_quantize_fp4")
    tie_out._judge_rows(codes, (), (rows,))  # what the codes of a call stand for, where they are no pair of codes and block scales
    assert not codes.ok and codes.row_unheld == 1 and codes.line().endswith(f"; of a pass: 1 OUTPUT {unheld}")
    other = tie_out.BlockStats("bf16_rounding")
    tie_out._judge_rows(other, (), (torch.ones(2, 8, dtype=torch.uint8), torch.ones(2, 8)))
    tie_out._judge_rows(other, (rows.clone(), rows.clone()), (rows,))
    assert other.ok and (other.row_outputs, other.row_unheld) == (1, 0) and unheld not in other.line(), "no bf16 output of the twin went unheld"

    # through the hook: the twin hands four equal rows, the block one of them -- element against element every row is the twin's
    equal = rows[:1].repeat(4, 1)

    class Twin:
        def __call__(self, x):
            return x.clone()

        def compared(self, out):
            return out

    class Entry(Twin):
        """A stand-in for a block of a pass: the first ``handed`` rows of what its twin writes."""

        state_args = ()

        def __init__(self, handed):
            self.handed = handed

        def __call__(self, x):
            return x[: self.handed].clone()

        def twin(self, reference):
            return Twin()

    session = SimpleNamespace(_running=SimpleNamespace(rows={"a block": SimpleNamespace(band="bf16_rounding")}, tokens=4))
    for handed in (4, 1):
        tap = tie_out.PassTap(session, lambda tokens: {"a block": None})
        tap("a block", 0, Entry(handed), (equal,))
        stats = tap.stats["a block"]
        assert (stats.worst_units, stats.elements) == (0.0, 128), "inside the band, element against element"
        assert stats.ok == (handed == 4), (handed, stats.line())
        assert (stats.row_outputs, stats.row_unheld) == ((1, 0) if handed == 4 else (0, 1)), (handed, stats.line())


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("block", ["mlp.gate_up", "output_head.quantize"])
def test_the_cosine_of_the_rows_the_codes_of_a_block_stand_for(block):
    """The gate / up entry and the head's quantise entry write 4-bit codes with their block scales and no bf16 output.  Beside
    its band the hook of a checked pass holds such a call at the same bar on the rows the codes stand for -- every code
    times the scale of its block of sixteen -- row by row against the twin's.  The twin's own bytes are at 1 and pass.
    Planted in the block's output, one each, in its last four rows: two rows exchanged, one row with every sign turned,
    and a block scale that is no finite value.  Each fails the call, and each fails the bar where the rows are judged
    alone, without the band; the block's line prints the figure, or that it is not a number.  Four rows here."""
    _the_code_rows_of_a_block_are_held(block, 4)


@pytest.mark.cpu_only_test
def test_the_cosine_of_the_code_rows_of_a_pass_on_the_interim_row_reads_every_row():
    """The same bar on a pass of the gate / up on its interim row: 130 rows -- three token tiles of the entry and two bands
    of block scales --, with the row of the plan the interim row itself.  The faults stand in the last four rows of the
    call, above the first token tile and above the second: the bar reads every row of a pass, not the first tile's."""
    _the_code_rows_of_a_block_are_held("mlp.gate_up", 130)


def _the_code_rows_of_a_block_are_held(block, rows):
    """The hook of a checked pass on one call of ``block`` of ``rows`` rows whose output is 4-bit codes with their block
    scales: the control at 1, and each of three faults planted in the last four rows fails the call and the bar."""
    from model_samples import tie_out
    from model_samples.providers import Quant, torch_ref
    from model_samples.qwen_dense import configs
    from model_samples.weights import BlockScaledTensor, dequantize, quantize_nvfp4

    band = BAND[block]
    assert band in tie_out.CODE_ROW_BANDS and set(tie_out.CODE_ROW_BANDS) < set(tie_out.ROW_WISE_BANDS) and "bf16_rounding" not in tie_out.CODE_ROW_BANDS
    torch.manual_seed(11)
    width = 256
    first, second, turned, lost = range(rows - 4, rows)  # the rows the faults are planted in: the last four of the call
    of_row = SimpleNamespace(band=band)
    if rows > ONE_TILE:  # a pass above one token tile: the row of the plan is the interim row, and the faults are above the first tile
        of_row = configs.GATE_UP_INTERIM_ROW
        assert block == "mlp.gate_up" and of_row.serves_run(1, rows) and of_row.band == band and first > ONE_TILE
    if block == "mlp.gate_up":  # rows of a 256-wide activation on a merged weight of 64 gate and 64 up rows
        merged = dequantize(quantize_nvfp4(torch.randn(128, width) * width**-0.5, 6.5 * width**-0.5 / (448 * 6)))
        operands = (quantize_nvfp4(torch.randn(rows, width), 8.0 / (448 * 6)), merged, Quant("nvfp4", 32.0 / (448 * 6)))
        twin, written = (torch_ref.GateUpFp4Bound(None, None, None, {}) for _ in range(2))
    else:  # four bf16 rows
        operands = ((torch.randn(rows, width) * 1.7).to(torch.bfloat16), Quant("nvfp4", 0.0205544))
        twin, written = (torch_ref.QuantizeBracket(None, None, None, {}) for _ in range(2))

    class Entry:
        """A stand-in for the entry's adapter: the bytes its twin writes -- inside the band -- with one fault planted in them."""

        state_args = ()

        def __init__(self, fault=""):
            self.fault = fault

        def __call__(self, *handed):
            out = written(*handed)
            codes, scales = out.codes.clone(), out.block_scales.clone()
            if self.fault == "two rows exchanged":
                codes[[first, second]], scales[[first, second]] = codes[[second, first]], scales[[second, first]]
            elif self.fault == "one row with every sign turned":
                codes[turned] ^= 0x88  # the sign bit of both codes of a byte
            elif self.fault == "a block scale that is no finite value":
                scales[lost, 0] = 0x7F
            return BlockScaledTensor(codes, scales, out.scale)

        def compared(self, out):
            return out

        def twin(self, reference):
            return twin

    session = SimpleNamespace(_running=SimpleNamespace(rows={block: of_row}, tokens=rows))

    def checked(fault=""):
        held = tie_out.PassTap(session, lambda tokens: {block: None})
        held(block, 0, Entry(fault), operands)
        return held.stats[block]

    control = checked()
    assert (control.ok, control.calls, control.row_outputs, control.row_cosine) == (True, 1, 1, 1.0), control.line()
    # the gate / up's line says behind the bar how many codes it read through the twin's bracket; the head's quantise has no such clause
    behind = _read_at_ties(0) if block == "mlp.gate_up" else ""
    assert control.line().endswith("; of a pass: the cosine of a dequantised row >= 1.000000000 (gated above 0.999)" + behind), control.line()
    assert "bf16 output" not in control.line() and ("rounding tie" in control.line()) == (block == "mlp.gate_up")
    dequantised = tie_out._code_rows(written(*operands).tensors())
    assert len(dequantised) == 1 and dequantised[0].dtype == torch.bfloat16 and tuple(dequantised[0].shape) == (rows, written(*operands).shape[-1])
    figures = {}
    for fault in ("two rows exchanged", "one row with every sign turned", "a block scale that is no finite value"):
        stats = checked(fault)
        assert not stats.ok and stats.row_outputs == 1 and not stats.row_cosine > tie_out.BLOCK_COSINE, (fault, stats.line())
        alone = tie_out.BlockStats(band)  # the rows alone, without the band: the bar itself fails them
        if block == "mlp.gate_up":  # ... the twin's read through its bracket, as the hook reads them: the bracket of a twin called in front of the reading
            tie_out._judge_code_rows(alone, Entry(fault)(*operands).tensors(), written(*operands).tensors(), written)
        else:
            tie_out._judge_rows(alone, tie_out._code_rows(Entry(fault)(*operands).tensors()), dequantised)
        assert alone.row_outputs == 1 and not alone.ok, fault
        assert alone.row_cosine == stats.row_cosine or (math.isnan(alone.row_cosine) and math.isnan(stats.row_cosine)), fault
        figures[fault] = stats
    assert abs(figures["two rows exchanged"].row_cosine) < 0.5, "two rows of drawn values have no direction in common"
    assert figures["one row with every sign turned"].row_cosine == pytest.approx(-1.0)
    lost = figures["a block scale that is no finite value"]
    assert math.isnan(lost.row_cosine) and "the cosine of a dequantised row >= nan (gated above 0.999)" in lost.line()
    # what is no pair of packed codes and block scales gives no rows: the band of the row has failed such a call
    assert tie_out._code_rows((torch.zeros(2, 8, dtype=torch.bfloat16),)) == () and tie_out._code_rows(()) == ()
    assert tie_out._code_rows((torch.zeros(2, 8, dtype=torch.uint8), torch.zeros(2, 2, dtype=torch.uint8))) == (), "8 bytes of codes are 16 elements: one block"


TIES = 82  # the elements of one row of a made-up gate / up call at which the twin's bracket holds two codes
SECOND = "the second code at every tie"
OFF = "as many codes one step off where the bracket holds one code"
BEYOND = "the code beyond the second at every tie"
SCALED = "the second code at every tie under another block scale"
LOST = "the second code at every tie beside a block scale that is no finite value"
LATE = "a row written one row late"
MIXED = "the second code at every tie beside codes one step off the bracket"
APART = "the second code at every tie beside another block scale in a block without a tie"
AMONG = "the second code at every tie beside other codes in a block of two ties under another block scale"
EVEN = "the code round to nearest even names at every tie"
UNEVEN = "the code round to nearest even does not name at every tie"


def _read_at_ties(count):
    """The end of the gate / up's line of a pass: how many codes its cosine read through the twin's own bracket."""
    plural = "s" if count != 1 else ""
    return f", with {count:,} code{plural} at a rounding tie of the fp64 chain read as the chain's: the second code of its own bracket, under its block scale"


def _a_gate_up_call(monkeypatch, ties, static=1.0):
    """One made-up call of the gate / up twin whose rows are known element by element: six rows of 64 blocks of sixteen.
    The products the twin evaluates are put in the place of its multiply (``torch_ref.gate_up_bound``), so that
    ``SiLU(gate) * up`` is a chosen bf16 value at every element -- the gate at 32, where its sigmoid is 1 to the last bit
    of a bf16 value -- and the twin's own rounding, block scales and bracket run on them.  Under a static scale of 1 a
    block whose largest magnitude is ``6 x 2**k`` has the block scale ``2**k``: every other element is a code value
    times that scale, where the bracket holds one code, and in row 3 ``ties`` elements -- two a block -- are the
    midpoint of two code values, where it holds two.  Under a ``static`` scale of 3 every value is three times that:
    the block scales are the same, and a scaled value is its code value or midpoint times ``3 x fp32(1 / 3)`` -- a
    few 1e-8 off it.  -> the twin, the operands of the call, the chosen values, the nibbles and the block scales the
    twin returns, the columns of the ties and as many columns of row 3 without one, and ``read``: per call of the
    reader of the bracket (``tie_out._at_ties``, which the hook of a pass reaches in its comparison), a copy of the
    second codes the twin held there.  The twin holds them for that comparison alone: a cell that judges what the
    bracket is reads ``read``, not the twin behind the hook."""
    from model_samples import tie_out
    from model_samples.providers import Quant, torch_ref
    from model_samples.weights import BLOCK, E2M1_VALUES

    rows, blocks, tied = 6, 64, 3
    generator = torch.Generator().manual_seed(23)
    values = torch.tensor(E2M1_VALUES, dtype=torch.float64)[torch.randint(0, 8, (rows, blocks, BLOCK), generator=generator)]
    values = values * torch.where(torch.rand(rows, blocks, BLOCK, generator=generator) < 0.5, -1.0, 1.0)
    values[:, :, 0] = 6.0  # the largest magnitude of every block: its block scale is the power of two below
    number = torch.arange(TIES)
    block, slot = number % (TIES // 2), 1 + number // (TIES // 2)
    values[tied, block, slot + 2] = torch.where(number % 2 == 0, -2.0, 2.0).double()  # a code value with a code above it
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5], dtype=torch.float64)  # each with two codes above the lower one
    if ties:
        assert ties == TIES
        values[tied, block, slot] = midpoints[number % len(midpoints)] * torch.where(number % 3 == 0, -1.0, 1.0)
    values = (values * static * 2.0 ** torch.randint(-2, 3, (rows, blocks, 1), generator=generator)).flatten(1)
    assert bool((values.to(torch.bfloat16).double() == values).all()), "every chosen value is a bf16 value"
    gate = torch.full_like(values, 32.0)
    up = values / 32.0
    chain = gate * torch.sigmoid(gate) * up
    monkeypatch.setattr(torch_ref, "gate_up_bound", lambda qx, weight: (chain, chain.abs() * 2.0**-8 + 2.0**-20, gate, up))
    read, at_ties = [], tie_out._at_ties

    def reader(stats, out, ref, twin):
        second = getattr(twin, "second_code", None)
        read.append(None if second is None else second.clone())
        return at_ties(stats, out, ref, twin)

    monkeypatch.setattr(tie_out, "_at_ties", reader)
    twin = torch_ref.GateUpFp4Bound(None, None, None, {})
    operands = (None, None, Quant("nvfp4", static))
    codes, scales = twin(*operands).tensors()
    first = torch.stack((codes & 0xF, codes >> 4), dim=-1).flatten(-2)
    at, plain = block * BLOCK + slot, block * BLOCK + slot + 2
    return SimpleNamespace(twin=twin, operands=operands, values=values, first=first, scales=scales, tied=tied, at=at, plain=plain, read=read)


def _the_gate_up_call_is_checked(call, fault, calls=1, step=False):
    """The hook of a checked pass on the made-up call, ``calls`` times as the layers of one pass, the block a stand-in
    that writes the twin's bytes with ``fault`` planted in row 3 -> ``(the block's figures, the figure of the bytes
    alone, the bytes the stand-in wrote)``.  The figure of the bytes alone is the cosine of the rows the stand-in's
    codes stand for against the rows the codes the twin returned stand for, with no bracket read.  With ``step`` the
    hook is the one of a checked step of one sequence: it judges the band of the row and forms no cosine."""
    from model_samples import tie_out
    from model_samples.weights import BLOCK

    codes, scales, tied = call.first.clone(), call.scales.clone(), call.tied
    if fault in (SECOND, SCALED, LOST, MIXED, APART, AMONG):
        codes[tied, call.at] += 1
    if fault in (EVEN, UNEVEN):  # the low bit of a code is its mantissa bit: of the two codes of a tie, the even one has none
        codes[tied, call.at] += ((call.first[tied, call.at] & 1) == (fault == EVEN)).to(codes.dtype)
    if fault == OFF:
        codes[tied, call.plain] += 1
    if fault == MIXED:
        codes[tied, call.plain[:6]] += 1
    if fault == BEYOND:
        codes[tied, call.at] += 2
    if fault == SCALED:
        scales[tied, call.at // BLOCK] += 8  # the next power of two, in every block that holds a tie
    if fault == APART:
        scales[tied, -1] += 8  # the next power of two, in the last block of the row: it holds no tie
    if fault == AMONG:
        last = int(call.at[-1]) // BLOCK  # the block of the last tie of the row: it holds two, behind its largest element
        scales[tied, last] += 8  # the next power of two there ...
        codes[tied, last * BLOCK + 3 : (last + 1) * BLOCK] ^= 1  # ... and the mantissa bit of the thirteen codes behind its ties
    if fault == LOST:
        scales[tied, 0] = 0x7F
    if fault == LATE:
        codes[tied], scales[tied] = call.first[tied - 1], call.scales[tied - 1]
    wrote = (codes[..., 0::2] | (codes[..., 1::2] << 4), scales)
    stats = _under_the_hook(call.twin, call.operands, wrote, calls, step)
    alone = tie_out.BlockStats("swiglu_fp4")
    tie_out._judge_rows(alone, tie_out._code_rows(wrote), tie_out._code_rows((call.first[..., 0::2] | (call.first[..., 1::2] << 4), call.scales)))
    return stats, alone.row_cosine, wrote


def _under_the_hook(twin, operands, wrote, calls=1, step=False):
    """The hook of a checked pass on a call of the gate / up, ``calls`` times as the layers of one pass, the block a
    stand-in that writes the packed codes and block scales ``wrote`` and names ``twin`` -> the block's figures.  With
    ``step`` the hook is the one of a checked step of one sequence: it judges the band of the row and forms no cosine."""
    from model_samples import tie_out
    from model_samples.weights import BlockScaledTensor

    class Entry:
        state_args = ()

        def __call__(self, *handed):
            return BlockScaledTensor(*wrote, float(operands[2].scale))

        def compared(self, out):
            return out

        def twin(self, reference):
            return twin

    plan = SimpleNamespace(rows={"mlp.gate_up": SimpleNamespace(band="swiglu_fp4")}, tokens=int(wrote[1].shape[0]), sequences=1)
    held = tie_out.BlockTap(plan, {"mlp.gate_up": None}) if step else tie_out.PassTap(SimpleNamespace(_running=plan), lambda tokens: {"mlp.gate_up": None})
    for layer in range(calls):
        held("mlp.gate_up", layer, Entry(), operands)
    return held.stats["mlp.gate_up"]


@pytest.mark.cpu_only_test
def test_the_cosine_of_the_gate_up_reads_the_twins_bracket_at_a_tie(monkeypatch):
    """Where the scaled value of the gate / up twin is at the midpoint of two codes, the twin lists both and returns
    the first; a kernel's encode may write either.  A row whose codes are the twin's but for the second code at 82 such
    elements is under the bar against the bytes the twin returned, and above it as the bar of a pass reads it: those
    elements stand at the kernel's code, the row is the twin's, and the line says that 82 codes were read so.  The band
    of the row holds beside it: at a midpoint both codes are half a step from the value.  The count of the line is of
    the pass: two calls on one hook with 82 such codes each read 164.  The second code the twin hands the comparison
    of a call is formed from its own values: it is the code above the first at the 82 elements and the first at every
    other one, whatever the block wrote -- read where the reader of the bracket is handed it, in each of the four
    calls of this cell."""
    from model_samples import tie_out

    call = _a_gate_up_call(monkeypatch, TIES)
    stats, of_bytes, _ = _the_gate_up_call_is_checked(call, SECOND)
    assert of_bytes < tie_out.BLOCK_COSINE, "against the bytes the twin returned the row is under the bar"
    assert stats.row_cosine > tie_out.BLOCK_COSINE and stats.ok, f"82 codes, each one of the two the twin lists: {stats.line()}"
    assert stats.row_cosine == 1.0 and stats.outside == 0 and stats.total_bytes - stats.equal_bytes == TIES, stats.line()
    assert stats.line().endswith(f"; of a pass: the cosine of a dequantised row >= 1.000000000 (gated above 0.999){_read_at_ties(TIES)}"), stats.line()
    twice, _, _ = _the_gate_up_call_is_checked(call, SECOND, calls=2)
    assert (twice.calls, twice.row_ties, twice.ok) == (2, 2 * TIES, True), f"the count of a pass is the sum of its calls: {twice.line()}"
    assert twice.line().endswith(f" (gated above 0.999){_read_at_ties(2 * TIES)}"), twice.line()
    control, of_bytes, _ = _the_gate_up_call_is_checked(call, "")
    assert (control.ok, control.row_cosine, of_bytes) == (True, 1.0, 1.0) and control.line().endswith(_read_at_ties(0)), control.line()
    assert len(call.read) == 4 and all(second is not None for second in call.read), "every comparison was handed the twin's second code"
    second = call.read[-1]
    two = second != call.first
    assert int(two.sum()) == TIES and bool(two[call.tied, call.at].all()) and bool((second[two] == call.first[two] + 1).all())
    assert all(
        bool((beside == second).all()) for beside in call.read[:3]
    ), "the bracket is the twin's: it is the same beside a block that wrote the second codes"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fault", [OFF, BEYOND, SCALED, LOST, LATE, MIXED, APART, AMONG])
def test_the_bracket_of_the_gate_up_takes_nothing_but_its_second_code_under_its_block_scale(monkeypatch, fault):
    """What the bracket does not take, in the row of the 82 ties.  As many codes one step off where the twin lists one
    code; the code beyond the second at every tie; the second code in blocks whose scale byte is not the twin's --
    under another scale the nibble is another value --: each reads the figure of the bytes alone, under the bar, with
    0 codes read through the bracket.  A block scale that is no finite value leaves no number, with the ties of the
    other blocks read.  A row written one row late is under the bar, and no more codes are read than the twin lists
    ties.  And with the second code at every tie beside six codes off the bracket in the same row, the figure is that
    of the twin's bytes with the 82 elements at the kernel's code: the six are compared as they were, they keep the
    row off 1, and the band of the row fails them.  So it is with the second code at every tie beside another finite
    block scale in a block of the row that holds no tie: the 82 are read, and the rows the bar reads keep the twin's
    block scales -- the figure is that of the twin's codes with the 82 at the kernel's code under the TWIN's scales,
    under the bar, not the 1 it would be under the kernel's.  Those rows keep the twin's codes in a block of another
    scale byte as well: where such a block holds two of the ties and thirteen other codes than the twin's, the 80 ties
    of the other blocks are read and every element of that block stands at the code the twin returned -- its two
    second codes and its thirteen other codes alike."""
    from model_samples import tie_out
    from model_samples.weights import BLOCK

    call = _a_gate_up_call(monkeypatch, TIES)
    stats, of_bytes, wrote = _the_gate_up_call_is_checked(call, fault)
    figure = re.search(
        r"the cosine of a dequantised row >= (\S+) \(gated above 0.999\), with ([\d,]+) codes? at a rounding tie of the fp64 chain read as", stats.line()
    )
    assert figure, f"the line says how many codes the bar read through the bracket: {stats.line()}"
    read = int(figure.group(2).replace(",", ""))
    assert not stats.ok and (fault == MIXED or not stats.row_cosine > tie_out.BLOCK_COSINE), (fault, stats.line())
    if fault in (OFF, BEYOND, SCALED):
        assert (stats.row_cosine, read) == (of_bytes, 0) and figure.group(1) == f"{of_bytes:.9f}", (fault, of_bytes, stats.line())
    elif fault == LOST:
        in_lost = int((call.at // BLOCK == 0).sum())  # the ties of the block without a scale
        assert math.isnan(stats.row_cosine) and math.isnan(of_bytes) and figure.group(1) == "nan" and read == TIES - in_lost > 0, stats.line()
    elif fault == LATE:
        assert abs(stats.row_cosine) < 0.5 and read <= TIES, stats.line()
    elif fault == AMONG:
        apart = call.at // BLOCK == call.at[-1] // BLOCK  # the ties of the block of the other scale byte
        taken = call.first.clone()
        taken[call.tied, call.at[~apart]] += 1  # the twin's codes with the ties of every other block at the kernel's code
        as_read = tie_out.BlockStats("swiglu_fp4")
        tie_out._judge_rows(as_read, tie_out._code_rows(wrote), tie_out._code_rows((taken[..., 0::2] | (taken[..., 1::2] << 4), call.scales)))
        assert int(apart.sum()) == 2 and (stats.row_cosine, read) == (as_read.row_cosine, TIES - 2), (as_read.row_cosine, stats.line())
        assert of_bytes < stats.row_cosine < tie_out.BLOCK_COSINE and stats.outside > 0, (of_bytes, stats.line())
    else:
        mixed = call.first.clone()
        mixed[call.tied, call.at] += 1  # the twin's codes with the 82 elements at the kernel's code
        as_read = tie_out.BlockStats("swiglu_fp4")
        tie_out._judge_rows(as_read, tie_out._code_rows(wrote), tie_out._code_rows((mixed[..., 0::2] | (mixed[..., 1::2] << 4), call.scales)))
        assert (stats.row_cosine, read) == (as_read.row_cosine, TIES), (as_read.row_cosine, stats.line())
        if fault == MIXED:
            assert of_bytes < tie_out.BLOCK_COSINE < stats.row_cosine < 1.0, (of_bytes, stats.line())
            assert stats.outside == 6, "the six codes off the bracket are outside the band of the row"
        else:  # the block of the other scale holds the row under the bar, with the 82 read: above the figure of the bytes alone
            assert of_bytes < stats.row_cosine < tie_out.BLOCK_COSINE and stats.outside > 0, (of_bytes, stats.line())


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("static", [3.0, 1.0], ids=["a static scale whose reciprocal is rounded", "power-of-two scales"])
def test_a_tie_of_the_gate_up_is_a_value_within_the_encode_bound_of_a_midpoint(monkeypatch, static):
    """What the twin of the gate / up lists two codes for: a scaled value within the bound of the encode scale of the
    midpoint of two codes (``torch_ref.NVFP4_ENCODE_BOUND``, relative), the midpoint itself included -- and one code for
    every other value.  Under a static scale of 3 the fp32 reciprocal of the scale is rounded, so no element of the
    call is at a midpoint: the 82 are a few 1e-8 off one, the twin lists two codes for each, and the bar reads the
    second code there as at an exact tie.  Under power-of-two scales the 82 are exact ties, where round to nearest
    even names one code -- the first at half of them, the second at the others.  The bar reads a block that wrote
    that code at every tie and a block that wrote the other one at every tie alike, as the twin's: it takes either,
    so the tie rule is not judged by this line."""
    from model_samples.providers import torch_ref
    from model_samples.weights import BLOCK, _e4m3_values

    call = _a_gate_up_call(monkeypatch, TIES, static)
    stored = _e4m3_values(call.scales, torch.float64).repeat_interleave(BLOCK, dim=-1)
    scaled = (call.values * torch_ref.nvfp4_global_scale(static, call.values.device).double() / stored).abs()
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float64)
    off = ((scaled.unsqueeze(-1) - midpoints).abs() / midpoints).amin(-1)  # the relative distance from the nearest midpoint
    tie = torch.zeros_like(scaled, dtype=torch.bool)
    tie[call.tied, call.at] = True
    stats, _, _ = _the_gate_up_call_is_checked(call, SECOND)
    assert len(call.read) == 1 and call.read[0] is not None, "the reader of the call was handed the twin's second code"
    two = call.read[0] != call.first
    assert bool((two == tie).all()) and int(two.sum()) == TIES, "the twin lists two codes at the 82 elements and one at every other"
    assert bool((off[tie] <= torch_ref.NVFP4_ENCODE_BOUND).all()) and bool((off[~tie] > 0.1).all()), "two codes within the bound of a midpoint, one far from it"
    assert bool((off[tie] == 0).all() if static == 1.0 else (off[tie] > 0).all()), "exact ties under power-of-two scales; under a static scale of 3 none"
    assert (stats.ok, stats.row_cosine, stats.row_ties, stats.outside) == (True, 1.0, TIES, 0), stats.line()
    if static != 1.0:
        return
    even_is_first = (call.first[call.tied, call.at] & 1) == 0
    for fault, read in ((EVEN, int((~even_is_first).sum())), (UNEVEN, int(even_is_first.sum()))):
        stats, _, _ = _the_gate_up_call_is_checked(call, fault)
        assert 0 < read < TIES and (stats.ok, stats.row_cosine, stats.row_ties, stats.outside) == (True, 1.0, read, 0), (fault, stats.line())


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fault", ["", OFF])
def test_a_gate_up_call_without_a_tie_reads_the_figure_of_its_bytes(monkeypatch, fault):
    """A call in which the twin lists one code for every element: its second code is its first everywhere, nothing is
    read through a bracket, and the figure of the line is the figure of the bytes alone to the last digit -- the
    twin's own bytes at 1, and codes one step off at their figure under the bar."""
    from model_samples import tie_out

    call = _a_gate_up_call(monkeypatch, 0)
    stats, of_bytes, _ = _the_gate_up_call_is_checked(call, fault)
    assert stats.row_cosine == of_bytes and (of_bytes == 1.0 if not fault else of_bytes < tie_out.BLOCK_COSINE), (of_bytes, stats.line())
    assert stats.ok == (not fault)
    assert stats.line().endswith(f"; of a pass: the cosine of a dequantised row >= {of_bytes:.9f} (gated above 0.999){_read_at_ties(0)}"), stats.line()
    assert len(call.read) == 1, "the reader of the call was handed the bracket once"
    second = call.read[0]
    assert second is not None and bool((second == call.first).all()), "no element of this call has two codes"


@contextlib.contextmanager
def _second_codes_watched(monkeypatch):
    """Inside: Python's collection of reference cycles is off, so a tensor that a cycle keeps stays alive and is counted.
    -> ``(made, alive)``: ``made`` gets, per bracket of codes a twin forms, a weak reference to its second codes;
    ``alive()`` is how many of them still exist."""
    from model_samples.providers import torch_ref

    formed, made = torch_ref.nvfp4_code_bracket, []

    def watched(*operands):
        result = formed(*operands)
        made.append(weakref.ref(result[1]))
        return result

    monkeypatch.setattr(torch_ref, "nvfp4_code_bracket", watched)
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield made, lambda: sum(second() is not None for second in made)
    finally:
        if collecting:
            gc.enable()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("step", [False, True], ids=["the hook of a checked pass", "the hook of a checked step"])
def test_a_judged_call_leaves_no_second_code_of_the_gate_up_allocated(monkeypatch, step):
    """The twin of the gate / up keeps, of a call, the second code of its bracket for the cosine of that call: one byte
    an element.  The twin is kept by the adapter, the adapter by the plan of its step or of its pass size and the plan
    by the session, so second codes that outlived their comparison would stay allocated for the session's life, once
    for every pass size a prompt was fed in.  A call of the twin alone leaves them with the twin.  Behind a call under
    the hook of a check the twin holds none and none it formed is alive, call after call -- and in the comparison of
    a pass the reader of the bracket was handed them, with the 82 ties, which the line counts.  The hook of a step
    forms no cosine and reads no bracket; it drops the second codes of its call the same way.  Held by weak
    references to the tensors the twin formed."""
    with _second_codes_watched(monkeypatch) as (made, alive):
        call = _a_gate_up_call(monkeypatch, TIES)
        assert len(made) == 1 and alive() == 1 and call.twin.second_code is made[0](), "the twin's own call: it holds the second codes it formed"
        for calls in (1, 2):
            stats, _, _ = _the_gate_up_call_is_checked(call, SECOND, step=step)
            assert stats.calls == 1 and stats.ok and len(made) == 1 + calls, f"the hook called the twin once: {stats.line()}"
            kept = call.twin.second_code is not None
            assert not kept and not alive(), f"behind judged call {calls}: second codes held by the twin {kept}, alive {alive()} of the {len(made)} it formed"
            if step:
                assert not call.read and (stats.row_outputs, stats.row_ties) == (0, 0), "a step forms no cosine: nothing reads the bracket"
            else:
                assert len(call.read) == calls and int((call.read[-1] != call.first).sum()) == TIES, "the comparison was handed the 82 ties"
                assert (stats.row_cosine, stats.row_ties) == (1.0, TIES), stats.line()


#: made-up products of a gate / up call at a large gate, each ``(gate, up, nearer zero, even)``: two bf16 values whose
#: exact product is the midpoint of two neighbouring bf16 values, the even one of them the farther from zero.  From the
#: first of these gates on an fp32 ``1 + exp(-gate)`` is 1; up to the last of them an fp64 sigmoid is under 1
LARGE = {
    "the first bf16 gate at which the fp32 sum is 1": (16.75, 1.25, 20.875, 21.0),
    "a gate of 17": (17.0, 3.375, 57.25, 57.5),
    "a gate of 20": (20.0, 0.859375, 17.125, 17.25),
    "the last bf16 gate at which the fp64 sigmoid is under 1": (36.5, 1.75, 63.75, 64.0),
}
#: ... and three such products at which a rounding of the fp64 value and an fp32 kernel agree, each ``(gate, up, nearer
#: zero, farther, the one both take)``: under the first of those gates, where the kernel's fp32 SiLU is under its gate
#: as the fp64 one is; above the last of them, where the fp64 sigmoid is 1; and a product whose even neighbour is the
#: one nearer zero
SETTLED = {
    "the last bf16 gate under them": (16.625, 1.5, 24.875, 25.0, 24.875),
    "a gate of 40": (40.0, 0.859375, 34.25, 34.5, 34.5),
    "a gate of 18 whose even neighbour is the nearer one": (18.0, 0.90625, 16.25, 16.375, 16.25),
}
#: made-up products under a large gate, each ``(gate, up, the fp64 value rounded once, its neighbour)``: the fp64 value
#: of ``SiLU(gate) * up`` stands so near the midpoint of the two bf16 values that a SiLU formed in fp32 gives the
#: neighbour.  At the third a cast of the fp64 value through fp32 gives the neighbour as well
NEAR = (
    (0.78515625, 1.7421875, 0.94140625, 0.9375),
    (-0.1923828125, 1.0078125, -0.08740234375, -0.087890625),
    (-0.7578125, 1.5546875, -0.376953125, -0.375),
    (-7.0625, 1.234375, -0.0074462890625, -0.007476806640625),
)
SCALE_ONE, SCALE_NEXT = 0x38, 0x39  # the bytes of the block scales 1.0 and 1.125


def _a_scale_that_tells_apart(midpoint):
    """The static scale under which a block whose largest magnitude is one of the two bf16 values around ``midpoint``
    has the block scale 1.0 for the one nearer zero and 1.125 for the other: ``midpoint`` over six static scales is
    the rounding midpoint of those two block scales.  One bf16 unit of that element is then one scale byte."""
    return abs(midpoint) / (6 * 1.0625)


def _quantised(rows, static):
    """``(packed 4-bit codes, block scales)`` of the bf16 ``rows`` under the static scale ``static``, by the rule the
    gate / up twin quantises with: the block scale of a block's largest magnitude and, under it, the first code of
    every element's bracket."""
    from model_samples.providers import torch_ref
    from model_samples.weights import BLOCK

    scales = torch_ref.nvfp4_block_scales(rows.float().abs().unflatten(-1, (-1, BLOCK)).amax(-1), static)
    codes = torch_ref.nvfp4_code_bracket(rows, scales, static)[0]
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scales


def _in_fp32(gate, up):
    """The bf16 rows a kernel that forms ``SiLU(gate) * up`` in fp32 holds in front of its quantise:
    ``gate / (1 + exp(-gate))`` in fp32, times ``up``, one rounding to bf16."""
    g, u = gate.float(), up.float()
    return (g / (1 + torch.exp(-g)) * u).to(torch.bfloat16)


def _the_gate_up_twin_on(monkeypatch, gate, up, static):
    """One call of the gate / up twin on made-up products ``gate`` and ``up``, ``[rows, elements]`` in fp64 and every
    element a bf16 value, put in the place of its multiply (``torch_ref.gate_up_bound``) with the fp64 value of
    ``SiLU(gate) * up`` and 2**-8 of it as its error bound -> the twin, the operands of the call, that fp64 value and
    the packed codes and block scales the twin returned.  The twin reads the products where it is called: every call
    of it, also under a hook, is made in front of the next call of this function."""
    from model_samples.providers import Quant, torch_ref

    assert all(bool((products.to(torch.bfloat16).double() == products).all()) for products in (gate, up)), "every made-up product is a bf16 value"
    value = gate * torch.sigmoid(gate) * up
    monkeypatch.setattr(torch_ref, "gate_up_bound", lambda qx, weight: (value, value.abs() * 2.0**-8 + 2.0**-20, gate, up))
    twin = torch_ref.GateUpFp4Bound(None, None, None, {})
    operands = (None, None, Quant("nvfp4", static))
    return SimpleNamespace(twin=twin, operands=operands, value=value, returned=twin(*operands).tensors())


def _the_second_rounding_of(monkeypatch, gate, up, nearer, farther):
    """The bf16 value the gate / up twin rounds ``SiLU(gate) * up`` to, read from the bytes it returns: one call of one
    block whose first element is that product and whose other elements are zero, under the static scale that tells
    the neighbouring bf16 values ``nearer`` (to zero) and ``farther`` apart by the block's scale byte."""
    from model_samples.weights import BLOCK

    static = _a_scale_that_tells_apart((nearer + farther) / 2)
    by_byte = {}
    for value, byte in ((nearer, SCALE_ONE), (farther, SCALE_NEXT)):
        row = torch.zeros(1, BLOCK, dtype=torch.bfloat16)
        row[0, 0] = value
        assert float(row[0, 0]) == value and int(_quantised(row, static)[1][0, 0]) == byte, "a bf16 value, told from its neighbour by the scale byte"
        by_byte[byte] = value
    products = torch.zeros(2, 1, BLOCK, dtype=torch.float64)
    products[0, 0, 0], products[1, 0, 0] = gate, up
    scales = _the_gate_up_twin_on(monkeypatch, products[0], products[1], static).returned[1]
    assert tuple(scales.shape) == (1, 1) and int(scales[0, 0]) in by_byte, f"the block scale of neither neighbour: byte {int(scales[0, 0]):#x}"
    return by_byte[int(scales[0, 0])]


def _rows_of_a_tied_product(gate, up, nearer, even):
    """Made-up products of a gate / up call of two rows of eight blocks, every element zero but the first of each
    block, which is its block's largest magnitude.  In the first four blocks of the second row that element is the
    product ``gate * up`` -- the midpoint of the bf16 values ``nearer`` (to zero) and ``even`` --, with the sign of
    ``up`` turned in every other block; in every other block it is ``nearer`` itself, as an exact product at a gate
    of 32, which is no tie.  The static scale of the call tells the two neighbours apart by the scale byte of their
    block (``_a_scale_that_tells_apart``).  -> the products, that scale, and the bf16 rows in front of the quantise
    with the four tied products rounded to ``nearer`` (``toward``) and to ``even`` (``even``): they differ in those
    four elements, by one bf16 unit each."""
    from model_samples.weights import BLOCK

    blocks, tied = 8, 4
    products = torch.zeros(2, 2, blocks * BLOCK, dtype=torch.float64)  # the gates, then the ups
    rounded = torch.zeros(2, 2, blocks * BLOCK, dtype=torch.float64)  # the tied products to ``nearer``, then to ``even``
    first = torch.arange(blocks) * BLOCK
    products[0, :, first], products[1, :, first] = 32.0, nearer / 32.0
    rounded[:, :, first] = nearer
    sign = torch.where(torch.arange(tied) % 2 == 0, 1.0, -1.0).double()
    products[0, 1, first[:tied]], products[1, 1, first[:tied]] = gate, sign * up
    rounded[0, 1, first[:tied]], rounded[1, 1, first[:tied]] = sign * nearer, sign * even
    toward, to_even = rounded[0].to(torch.bfloat16), rounded[1].to(torch.bfloat16)
    assert bool((toward.double() == rounded[0]).all()) and bool((to_even.double() == rounded[1]).all()) and int((toward != to_even).sum()) == tied
    assert float(products[0, 1, 0] * products[1, 1, 0]) == (nearer + even) / 2, "the exact product is the midpoint of the two bf16 values"
    return SimpleNamespace(gate=products[0], up=products[1], static=_a_scale_that_tells_apart(gate * up), toward=toward, even=to_even, blocks=blocks, tied=tied)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("product", list(LARGE))
def test_the_gate_up_twin_takes_the_even_neighbour_of_a_tied_product_at_a_large_gate(monkeypatch, product):
    """A kernel forms the SiLU of the gate / up as ``gate / (1 + exp(-gate))`` in fp32.  From a gate of 16.75 on that
    fp32 sum is 1: the kernel's SiLU is the gate itself and what it rounds is the exact product ``gate * up``.  The
    fp64 value of ``SiLU(gate) * up`` lies just under that product, so at a product that is the midpoint of two bf16
    values a rounding of the fp64 value takes the neighbour toward zero and the kernel the even one -- one bf16
    unit, and under the static scale of this cell the scale byte of a block whose largest magnitude it is.  The twin
    rounds the exact product there.

    Held on a row with four such blocks among eight, each product a made-up pair of bf16 values: the row an fp32
    chain writes is the twin's row, byte for byte, and reads 1 under the bar of a pass; the row with those four
    products rounded toward zero differs from it in four scale bytes and no code, is inside the band, and is the one
    under the bar.  The step's line counts no block scale and no code of the fp32 chain's row as another than the
    twin's.  Element by element the twin's value is the even neighbour, read from the bytes of a call of one block,
    and so is the value of the function that makes the second rounding."""
    from model_samples import tie_out
    from model_samples.providers import torch_ref

    gate, up, nearer, even = LARGE[product]
    rows = _rows_of_a_tied_product(gate, up, nearer, even)
    in_fp32 = _in_fp32(rows.gate, rows.up)
    assert torch.equal(in_fp32.view(torch.int16), rows.even.view(torch.int16)), "an fp32 chain holds the even neighbour at each of the four products"
    kernel, other = _quantised(rows.even, rows.static), _quantised(rows.toward, rows.static)
    assert torch.equal(kernel[0], other[0]) and int((kernel[1] != other[1]).sum()) == rows.tied, "the two rows differ in the scale bytes of the four blocks"
    assert set(kernel[1][1, : rows.tied].tolist()) == {SCALE_NEXT} and set(other[1].flatten().tolist()) == {SCALE_ONE}
    call = _the_gate_up_twin_on(monkeypatch, rows.gate, rows.up, rows.static)
    stats = _under_the_hook(call.twin, call.operands, kernel)
    assert stats.ok and stats.row_cosine == 1.0, f"the row an fp32 chain writes is the twin's row: {stats.line()}"
    control = _under_the_hook(call.twin, call.operands, other)
    assert not control.ok and control.row_cosine < tie_out.BLOCK_COSINE, f"the row rounded toward zero at its four ties is under the bar: {control.line()}"
    assert (control.outside, control.finite) == (0, True), "... by the bar alone: every byte of it is inside the band"
    assert all(torch.equal(a, b) for a, b in zip(call.returned, kernel)), "the bytes the twin returns are the fp32 chain's"
    step = _under_the_hook(call.twin, call.operands, kernel, step=True)
    assert step.ok and (step.blocks - step.blocks_equal, step.total_bytes - step.equal_bytes) == (0, 0), step.line()
    assert step.line().startswith(f"{2 * rows.blocks} block scales, 0 of them another byte than the fp64 chain's; "), step.line()
    for sign in (1.0, -1.0):
        assert _the_second_rounding_of(monkeypatch, gate, sign * up, sign * nearer, sign * even) == sign * even, "the even neighbour, under either sign"
    rounded = torch_ref.silu_up_bf16(torch.tensor([gate, gate], dtype=torch.float64), torch.tensor([up, -up], dtype=torch.float64))
    assert rounded.dtype == torch.bfloat16 and rounded.tolist() == [even, -even]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("product", list(LARGE))
def test_the_bar_of_a_pass_tells_one_bf16_unit_of_a_tied_product_apart(monkeypatch, product):
    """The bar of a pass is where it was, and as sharp: 0.999 on the cosine of every row.  Of the two rows a tied
    product of a large gate can be rounded to -- the even neighbour in four blocks of eight, or the one toward zero --
    one is the twin's and reads 1, and the other reads under the bar, at the figure the row's make-up gives: four
    blocks whose one element stands under a block scale of 1.125 against 1.0, beside four that are the same.  Which
    of the two is the twin's is not this cell's to say."""
    from model_samples import tie_out

    gate, up, nearer, even = LARGE[product]
    rows = _rows_of_a_tied_product(gate, up, nearer, even)
    call = _the_gate_up_twin_on(monkeypatch, rows.gate, rows.up, rows.static)
    read = [_under_the_hook(call.twin, call.operands, _quantised(written, rows.static)) for written in (rows.even, rows.toward)]
    assert tie_out.BLOCK_COSINE == 0.999 and all(stats.row_outputs == 1 and stats.calls == 1 for stats in read)
    same, apart = rows.blocks - rows.tied, rows.tied
    moved = (apart * 1.125 + same) / math.sqrt((apart * 1.125**2 + same) * rows.blocks)  # of the tied row; every element is the largest code under its scale
    assert moved < tie_out.BLOCK_COSINE, "one bf16 unit of four of a row's eight largest magnitudes is beyond the bar"
    assert sorted(stats.row_cosine for stats in read) == [pytest.approx(moved, abs=1e-12), 1.0], [stats.line() for stats in read]
    assert sorted(stats.ok for stats in read) == [False, True] and all(stats.ok == (stats.row_cosine == 1.0) for stats in read)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("step", [False, True], ids=["the hook of a checked pass", "the hook of a checked step"])
def test_the_band_of_the_gate_up_takes_either_neighbour_of_a_tied_product_at_a_large_gate(monkeypatch, step):
    """The band of the gate / up is judged against the fp64 value of ``SiLU(gate) * up`` with its error bound, at a
    large gate as at any other: at a tied product that value is under the exact product, and the row rounded to the
    even neighbour and the row rounded toward zero are both inside, each with the same figures under the hook of a
    pass and under the hook of a step.  One bf16 unit of the product is what the band cannot see; a block scale one
    byte beyond either end of its interval is what it fails.  A decode step holds the block to this band alone: it
    forms no cosine, so both rows pass it, and how many block scales are another byte than the twin's is printed on
    its line and gates nothing -- none for one of the two rows, the four of the tied blocks for the other."""
    gate, up, nearer, even = LARGE["a gate of 17"]
    rows = _rows_of_a_tied_product(gate, up, nearer, even)
    call = _the_gate_up_twin_on(monkeypatch, rows.gate, rows.up, rows.static)
    value, error = call.twin.bound
    tied = torch.arange(rows.tied) * 16
    assert value is call.value and bool((value[1, tied].abs() < abs(gate * up)).all()) and bool((error == value.abs() * 2.0**-8 + 2.0**-20).all())
    written = {name: _quantised(row, rows.static) for name, row in (("even", rows.even), ("toward zero", rows.toward))}
    read = {name: _under_the_hook(call.twin, call.operands, wrote, step=step) for name, wrote in written.items()}
    for name, stats in read.items():
        assert (stats.outside, stats.finite, stats.blocks, stats.total_bytes) == (0, True, 2 * rows.blocks, 2 * rows.blocks * 16), (name, stats.line())
        assert 0.0 < stats.worst_share < 1.0 and stats.line().endswith("; 0 outside their bounds") == step, (name, stats.line())
    others = sorted(stats.blocks - stats.blocks_equal for stats in read.values())
    assert others == [0, rows.tied], "printed: the four scale bytes of the row that is not the twin's"
    assert all(stats.total_bytes == stats.equal_bytes for stats in read.values()), "no code of either row is another than the twin's"
    if step:
        assert all(stats.ok and stats.row_outputs == 0 for stats in read.values()), "a step forms no cosine: its gate is the band, and both rows are inside"
    else:
        assert all(stats.row_outputs == 1 for stats in read.values()), "a pass has its bar beside the band"
        assert sorted(stats.ok for stats in read.values()) == [False, True], "... and one of the two rows is under it"
    for name, beyond in (("even", SCALE_NEXT + 1), ("toward zero", SCALE_ONE - 1)):
        codes, scales = written[name][0], written[name][1].clone()
        scales[1, 0] = beyond
        stats = _under_the_hook(call.twin, call.operands, (codes, scales), step=step)
        assert not stats.ok and stats.outside == 1, f"a block scale one byte beyond the {name} neighbour's is outside the interval: {stats.line()}"


@pytest.mark.cpu_only_test
def test_the_gate_up_twin_rounds_the_fp64_value_once_where_no_fp32_sum_is_one(monkeypatch):
    """Away from the tied products of a large gate the second rounding of the gate / up twin is what it was: the fp64
    value of ``SiLU(gate) * up`` rounded to bf16 once.

    * Under a large gate, at four made-up products whose fp64 value stands next to the midpoint of two bf16 values,
      the twin's value is the rounding of the fp64 value.  A SiLU formed in fp32 gives the neighbour at each of the
      four, and a cast of the fp64 value through fp32 does at one: neither is the twin's rule.
    * At three tied products the twin's value is the one a rounding of the fp64 value and an fp32 kernel agree on:
      under the first large gate the neighbour toward zero, where an fp64 sigmoid is 1 the even one, and the even
      one where it is the nearer.
    * On drawn products -- bf16 gates from -40 to the last one under a large gate, with gates at both ends -- and on
      drawn operands through the twin's own multiply, every byte the twin returns is the byte of the fp64 value
      rounded once, written out here by the reference's other single rounding."""
    from model_samples.providers import Quant, torch_ref
    from model_samples.weights import dequantize, quantize_nvfp4

    for gate, up, once, neighbour in NEAR:
        nearer, farther = sorted((once, neighbour), key=abs)
        products = torch.tensor([[gate], [up]], dtype=torch.float64)
        assert (1 + torch.exp(-products[0]).float()).item() != 1.0, "under a large gate"
        in_fp32 = (torch_ref.conv_silu_fp32(products[0].float()) * products[1].float()).to(torch.bfloat16)
        assert float(torch_ref.round_bf16(products[0] * torch.sigmoid(products[0]) * products[1])) == once and float(in_fp32) == neighbour
        assert float(_in_fp32(products[0], products[1])) in (once, neighbour)
        assert _the_second_rounding_of(monkeypatch, gate, up, nearer, farther) == once, f"gate {gate}, up {up}: the fp64 value rounded once"
    gate, up, once, neighbour = NEAR[2]
    through_fp32 = (torch.tensor(gate, dtype=torch.float64) * torch.sigmoid(torch.tensor(gate, dtype=torch.float64)) * up).float().to(torch.bfloat16)
    assert float(through_fp32) == neighbour, "two roundings give the neighbour there"

    for name, (gate, up, nearer, farther, both) in SETTLED.items():
        products = torch.tensor([[gate], [up]], dtype=torch.float64)
        assert float(products[0] * products[1]) == (nearer + farther) / 2, name
        once = torch_ref.round_bf16(products[0] * torch.sigmoid(products[0]) * products[1])
        assert float(_in_fp32(products[0], products[1])) == both and float(once) == both, name
        for sign in (1.0, -1.0):
            assert _the_second_rounding_of(monkeypatch, gate, sign * up, sign * nearer, sign * farther) == sign * both, name

    generator = torch.Generator().manual_seed(29)
    gate = (torch.randn(6, 256, generator=generator) * 8.0).clamp(-40.0, 16.625).to(torch.bfloat16).double()
    gate[0, :4] = torch.tensor([16.625, -16.75, -40.0, 0.0], dtype=torch.float64)
    up = (torch.randn(6, 256, generator=generator) * 3.0).to(torch.bfloat16).double()
    assert float(gate.max()) == 16.625 and int((gate == 16.625).sum()) > 4 and not bool(((1 + torch.exp(-gate).float()) == 1).any())
    call = _the_gate_up_twin_on(monkeypatch, gate, up, 0.37)
    once = _quantised(torch_ref.round_bf16(call.value), 0.37)
    assert all(torch.equal(a, b) for a, b in zip(call.returned, once)), "made-up products under a large gate: the fp64 value rounded once"
    monkeypatch.undo()  # the twin's own multiply again

    torch.manual_seed(7)  # 3 rows of a 256-wide activation on a merged weight of 64 gate and 64 up rows
    weight = dequantize(quantize_nvfp4(torch.randn(128, 256) * 256**-0.5, 6.5 * 256**-0.5 / (448 * 6)))
    qx, quant = quantize_nvfp4(torch.randn(3, 256), 8.0 / (448 * 6)), Quant("nvfp4", 32.0 / (448 * 6))
    twin = torch_ref.GateUpFp4Bound(None, None, None, {})
    returned = twin(qx, weight, quant).tensors()
    value, _, gate, up = torch_ref.gate_up_bound(qx, weight)
    gate, up = torch_ref.round_bf16(gate).double(), torch_ref.round_bf16(up).double()
    assert bool(torch.equal(twin.bound[0], value)) and float(gate.abs().max()) < 16.75, "drawn operands: no large gate"
    once = _quantised(torch_ref.round_bf16(gate * torch.sigmoid(gate) * up), quant.scale)
    assert all(torch.equal(a, b) for a, b in zip(returned, once)), "drawn operands through the twin's multiply: the fp64 value rounded once"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("twin", ["the chain", "at the kernel's rounding points", "returns the chain's bytes"])
def test_a_held_pass_goes_on_with_the_bytes_of_the_chain(twin):
    """A pass held with the reference's results going on is a pass of reference chains: behind a call of a kernel row it goes
    on with the chain's result.  Where the twin of the row is the chain, or says that it returns the chain's bytes,
    that is the twin's result; a twin written at a kernel's rounding points returns other bytes, so the chain is
    called once more from the same state and its result goes on.  The row is judged against its twin either way.
    The twin and the chain read a bf16 copy of a weight the load kept on its stored format alone, made for the call;
    the block is handed the weight as it is.  With the provider's results going on, the block's own result goes on."""
    from model_samples import tie_out

    calls = []
    rows = torch.arange(8, dtype=torch.float32).reshape(2, 4).to(torch.bfloat16)

    class Chain:
        state_args = ()

        def __init__(self, name, add):
            self.name, self.add = name, add

        def __call__(self, x, weight):
            calls.append((self.name, weight))
            return x + self.add

        def compared(self, out):
            return out

    chain = Chain("chain", 1.0)
    other = {"the chain": chain, "at the kernel's rounding points": Chain("twin", 1.0), "returns the chain's bytes": Chain("twin", 1.0)}[twin]
    if twin == "returns the chain's bytes":
        other.returns_chain = True
    block = Chain("block", 1.0)
    block.twin = lambda reference: other if reference is chain else None
    session = SimpleNamespace(_running=SimpleNamespace(rows={"mlp.down": SimpleNamespace(band="bf16_rounding")}, tokens=2))
    copies = SimpleNamespace(operands=lambda operands: tuple("a bf16 copy" if o == "stored" else o for o in operands))

    held = tie_out.PassTap(session, lambda tokens: {"mlp.down": chain}, "reference", copies)
    out = held("mlp.down", 0, block, (rows, "stored"))
    twice = [("chain", "a bf16 copy")] if twin == "at the kernel's rounding points" else []
    assert calls == [("block", "stored"), (other.name, "a bf16 copy"), *twice] and torch.equal(out, rows + 1.0)
    stats = held.stats["mlp.down"]
    assert (stats.calls, stats.row_outputs, stats.row_cosine, stats.ok) == (1, 1, 1.0, True) and held.rows["mlp.down"].band == "bf16_rounding"

    del calls[:]
    run = tie_out.PassTap(session, lambda tokens: {"mlp.down": chain}, "provider", copies)
    assert torch.equal(run("mlp.down", 0, block, (rows, "stored")), rows + 1.0) and [name for name, _ in calls] == ["block", other.name]


# ---------------------------------------------------------------------- the lines of the rows as the table renders them
@pytest.mark.cpu_only_test
def test_the_readme_lines_of_the_rows_are_the_rendered_table():
    """The lines the table of a pass renders for a README (``configs.readme_table``): the kernel rows of the MLP and the head
    stand in the place of the chains' lines on compute capability 10.0, in a pass of one sequence of 64 tokens, in the
    stacks ``native`` and ``fe-entries`` -- for the gate / up entry the row of that pass's token tile, and above 64
    tokens the same line, the interim row's: the entry in the form of its widest tile.  On another
    class, and in the other two stacks, the table of a pass holds the chains' lines.  The table of a pass of any length
    names for each of the four blocks the row a plan of that pass selects: the head is asked at the one row per sequence
    it is called with, so that a pass above the range of the head's rows still shows them."""
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.qwen_dense import QwenDense, configs

    passes = QwenDense().pass_model()

    def rendered(stack, cc=(10, 0), tokens=64):
        of_pass = dict(table=configs.PROMPT_PROVIDERS, titles=configs.PROMPT_BLOCK_TITLES, per="pass (64 layers)", tokens=tokens, tokens_of=passes.tokens_of)
        table = configs.readme_table(passes.calls_text(), stack, cc, **of_pass)
        return {block: line for block, line in zip(configs.PROMPT_PROVIDERS, table.splitlines()[2:])}

    chains = rendered("reference")
    for stack in ("native", "fe-entries"):
        lines = rendered(stack)
        for block in BLOCKS:
            on_row = stack in STACKS[block]
            assert (f"| `{KERNEL[block]}` | " in lines[block]) == on_row and (lines[block] == chains[block]) != on_row, (stack, block)
        assert "[TOKEN_TILE 64, " in lines["mlp.gate_up"], "the row of the pass's own token tile"
        assert "[TOKEN_TILE 8, " in rendered(stack, tokens=8)["mlp.gate_up"]
        assert all(
            rendered(stack, tokens=tokens)["mlp.gate_up"] == lines["mlp.gate_up"] for tokens in (65, 1024, 8192)
        ), "the interim row: the line of 64 tokens"
        assert all(rendered(stack, cc)[block] == chains[block] for cc in OTHER_CLASSES[:2] for block in BLOCKS), stack
    assert all(rendered("fe-cublas")[block] == chains[block] for block in BLOCKS)
    # the table of a pass is the plan of that pass: at every length, the row of each block -- the head's at one row per sequence
    for stack in ("native", "fe-entries"):
        for tokens in (*SIZES, 129):
            planned = plan(configs.PROMPT_PROVIDERS, passes.regimes, DeviceFacts((10, 0)), 1, tokens, stack, model=passes)
            lines = rendered(stack, tokens=tokens)
            assert all(f"| `{planned.rows[block].key}` | " in lines[block] for block in BLOCKS), (stack, tokens, [planned.rows[block].key for block in BLOCKS])
    for tokens in (129, 8192):  # above the last row the head's quantise entry serves: the head of such a pass is one row
        lines = rendered("native", tokens=tokens)
        assert all(f"| `{KERNEL[block]}` | " in lines[block] for block in ("output_head.quantize", "output_head")), tokens
