# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of two kernel rows of a prompt pass of the model sample (``samples/models``): the two projections of a
linear-attention layer, each on the decode step's own row at the rows of a pass.

* ``projection.fp8.out`` on the library's 8-bit multiply (``flashinfer.bmm_fp8``), stack ``native``, from 2 rows to
  the row in front of the first of the graph's row (``configs.GRAPH_OUT_FIRST``);
* ``projection.fp8.in`` on ``cudnn.Fp8ProjectionDecode`` (``fe.fp8_projection_decode``), stacks ``native`` and
  ``fe-entries``, 2 to 32 rows.

A pass of more rows runs both on a graph the sample builds (``fe.batch_invariant_matmul_fp8``), whose rows stand between
these and the chains: ``test_model_samples_prompt_graph_block.py`` holds those rows; here they are named where a
selection or a plan reaches them.

Stand-ins for the two adapters run here: the reference multiply under the row's key, on the bf16 copy of the weight.
With them a pass leaves the bytes of the reference chain, so these tests hold everything of the rows but the kernels'
own arithmetic -- which the GPU cells of ``test/python/linear_attention/frost`` judge in the band of the rows:

* the rows: each is the step's row in key, band, form, call sites, widths and stacks, on compute capability 10.0,
  10.3 and 10.7, from two rows of a pass up to the step's own ceiling; where each is selected and where the chain
  below it serves -- by rows, not by tokens --, in every stack and on the GPU classes the rows do not name;
* the plan of a pass on stated device facts: the adapters, what the run says of its prefill kernels, the kernels the
  kernel check expects at every call, and the library that is not installed -- a decline by name, never the chain;
* the checks of a pass on the rows: the held pass and its seven byte lines, one line per row with the band's words and
  the bars of a row-wise block behind them; a distance inside the band, and one beyond it; a pass of more rows than
  the in-projection's row;
* the bars of a row-wise block on their own: the cosine of every row, which is gated, what is printed, and what the
  bars leave alone;
* a part of a prompt behind a step's override of the in-projection: the row of the full chunk's plan, where the load
  kept no 8-bit codes for the entry -- selected before the entry is asked, so under a merge rule the entry does not
  take the part still runs, and the entry's decline stays where the entry was asked for;
* what a run says served the passes of a prompt it fed: read from the plan of every part, where the full chunk's plan
  -- the table a run prints before the load -- names the in-projection's chain: a short prompt, a full chunk with a
  short remainder, a prompt of one token;
* the lines the table renders of the rows for a README (``configs.readme_table``): the row of that pass.

No GPU, no weights on disk, no profiler."""

import contextlib
import dataclasses
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

pytestmark = [pytest.mark.L0]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
ROUTE = "prompt-pass"
IN, OUT, RECURRENCE = "projection.fp8.in", "projection.fp8.out", "linear_attention.prompt"
ATTENTION = "attention.prompt"  # the attention layer of a pass: on the gated attention block where a row of that block serves (one sequence and four)
ENTRY_KEY, LIBRARY_KEY, CHAIN_KEY = "fe.fp8_projection_decode", "flashinfer.bmm_fp8", "torch_ref.linear"
GRAPH_KEY = "fe.batch_invariant_matmul_fp8"  # the row behind each of the two: a graph the sample builds, to the rows of a pass
BAND = "bf16_rounding"
BYTE_LINES = ["recurrent state", "history", "attention cache", "last rows", "first new token"]
LAST_ROWS = 32  # the last row count of the in-projection's row
#: the blocks of the MLP and of the head, which have kernel rows of a pass of their own (``test_model_samples_prompt_mlp_head.py``):
#: where a test of this module states the whole list of what serves a pass, they are held to their chains
BEHIND = ("mlp.gate_up", "mlp.down", "output_head.quantize", "output_head")


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path and every ``model_samples`` module leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
        del sys.modules[name]


def _tiny_model(kinds=(LA, FA, LA)):
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=kinds,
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


@contextlib.contextmanager
def _the_rows_run_the_reference_multiply(calls=None, spoil=None):
    """Inside: the rows of the two projections serve every GPU class and the tiny model's widths, and their adapters are
    stand-ins -- the reference multiply on the bf16 copy of the weight, under the row's key.  ``calls`` is handed
    ``(key, call site, rows)`` of every call; ``spoil(key, out)`` changes what a call returns."""
    from model_samples import providers
    from model_samples.providers import torch_ref
    from model_samples.qwen_dense import configs

    table, registry = configs.PROMPT_PROVIDERS, providers.factories
    declared = {block: table[block][0] for block in (IN, OUT)}

    class OnTheCopy(torch_ref.Linear):
        def __call__(self, qx, weight, site=""):
            out = super().__call__(qx, weight)
            if calls is not None:
                calls.append((self.row.key, site, int(out.shape[0])))
            return out if spoil is None else spoil(self.row.key, out)

    class Entry(OnTheCopy):
        pass

    class Library(OnTheCopy):
        pass

    for block, row in declared.items():
        table[block][0] = dataclasses.replace(row, classes=("any",), widths=())
    providers.factories = lambda: dict(registry(), **{ENTRY_KEY: Entry, LIBRARY_KEY: Library})
    try:
        yield
    finally:
        for block, row in declared.items():
            table[block][0] = row
        providers.factories = registry


def _pair(sequences, capacity, **more):
    """Two sessions of the tiny model on one load, on the CPU: one feeds its prompt through decode steps of the reference
    stack, the other in prompt passes that are planned on the stack ``native`` -- so the rows of the projections serve
    them where their row counts hold the pass -- while its decode steps stay the reference stack's.  -> ``(decode,
    passes)``, loaded; to be used inside ``_the_rows_run_the_reference_multiply``, whose stand-ins the rows call."""
    from model_samples import Session, TextIO

    class PassesOnTheRows(Session):
        def _resolve(self, tokens, model=None, overrides=None, stack=None, **named):
            if model is not None and model is self.pass_model and stack is None:  # a pass of this session, not its reference plan
                stack = "native"
            return super()._resolve(tokens, model, overrides, stack, **named)

    model = _tiny_model()
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity)
    decode = Session(model, text, **common)
    passes = PassesOnTheRows(model, text, share=decode, prefill=ROUTE, **common, **more)
    decode.plan_table([passes])
    decode.load()
    passes.load()
    return decode, passes


def _prompts(sequences, tokens, seed=1, vocab=272):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (tokens,), generator=generator) for _ in range(sequences)]


def _line(checks, name):
    return next((line for line in checks.lines if line.startswith(f"  {name} ")), "")


def _verdicts(checks):
    """Line name -> the verdict the line ends in, for every line of a comparison behind its first."""
    return {line[2:20].strip(): line.rsplit("    ", 1)[-1] for line in checks.lines[1:] if line.startswith("  ") and not line.startswith("    ")}


def _judged(checks, block):
    """The lines of ``block`` under ``blocks of a pass``."""
    return [line for line in checks.lines if line.startswith(f"    {block} ")]


# ---------------------------------------------------------------------- the rows
@pytest.mark.cpu_only_test
def test_the_rows_of_the_projections_and_where_they_serve():
    """The first row of each projection of a pass is the decode step's own row -- key, band, form, call sites, widths,
    stacks -- on compute capability 10.0, 10.3 and 10.7, each class by its name, from two rows: to the
    step's own ceiling of 32 rows for the entry of the in-projection, and to the row in front of the graph's first for
    the library's multiply, whose step row names no ceiling.  No ceiling is lifted and no row of a verify step is a row
    of a pass.  Behind it stands the row of the graph, and the chain below serves everywhere else: the other stacks,
    the GPU classes the rows do not name, a 10.x class in between included, a model of other widths.  What counts is the rows of a
    pass, never its tokens."""
    from model_samples import blocks, providers, tie_out
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe, flashinfer_calls
    from model_samples.qwen_dense import QwenDense, configs

    step, table = configs.PROVIDERS, configs.PROMPT_PROVIDERS
    first_out = configs.GRAPH_OUT_FIRST["native"]  # the first row count of the graph's row of the out-projection on the library's stack
    declared = ((IN, ENTRY_KEY, ("native", "fe-entries"), (2, LAST_ROWS)), (OUT, LIBRARY_KEY, ("native",), (2, first_out - 1)))
    for block, key, stacks, rows in declared:
        keys = [row.key for row in table[block]]
        assert (keys[0], keys[-1]) == (key, CHAIN_KEY) and set(keys[1:-1]) == {GRAPH_KEY}, "the step's row, the graph's behind it, above the chain"
        row, chain = table[block][0], table[block][-1]
        assert chain.band == "same" and chain.stacks == configs.EVERY and chain.classes == ("any",) and chain.fallback == "reference chain"
        of_step = next(r for r in step[block] if r.key == key and r.stacks == stacks and r.tokens[0] == 1)
        same = ("key", "band", "form", "sites", "widths", "stacks", "fallback", "ci")
        assert all(getattr(row, field) == getattr(of_step, field) for field in same), "the step's row, field by field"
        assert row.band == BAND and row.band in tie_out.BANDS and row.fallback == ""
        assert row.batch_invariant == (), "no class on which the row of a pass is stated batch-invariant"
        assert row.classes == ("cc10.0", "cc10.3", "cc10.7"), "each class by its name: none the step's row does not serve"
        assert all(row.serves_class(cc) and of_step.serves_class(cc) for cc in ((10, 0), (10, 3), (10, 7)))
        assert not any(row.serves_class(cc) for cc in ((10, 1), (8, 0), (12, 0)))
        # the range: two tokens per sequence or more, from two rows; never past the step's own ceiling -- the rows of a pass where the step names none
        ceiling = configs.PASS_ROWS if of_step.rows[1] is None else of_step.rows[1]
        assert (row.sequences, row.tokens, row.rows) == ((1, None), (2, None), rows) and rows[1] <= ceiling <= configs.PASS_ROWS
        assert rows[1] == (ceiling if block == IN else first_out - 1), "the entry to its ceiling; the library to the row in front of the graph's first"
        assert row.serves == f"rows 2-{rows[1]:,}" and row.measured == ()
    assert providers.factories()[ENTRY_KEY] is fe.Fp8ProjectionDecodeBlock and providers.factories()[LIBRARY_KEY] is flashinfer_calls.BmmFp8Block
    assert any(row.key == ENTRY_KEY for row in step[OUT]), "the step has rows of the entry for the out-projection of a verify step ..."
    assert not any(row.key == ENTRY_KEY for row in table[OUT]), "... which are no rows of a pass"

    published, tiny = QwenDense().pass_model(), _tiny_model().pass_model()

    def selected(block, cc, sequences, tokens, stack, model=published):
        return blocks.select_row(block, table[block], DeviceFacts(cc), sequences, tokens, stack, None, model).key

    for stack in configs.EVERY:
        for cc in ((10, 0), (10, 3), (10, 7), (10, 1), (8, 0), (12, 0)):
            for tokens in (2, 32, 33, first_out - 1, first_out, 65, 1024, 8192):
                run = cc in ((10, 0), (10, 3), (10, 7)) and stack in ("native", "fe-entries")  # where a row above the chain serves
                of_in = CHAIN_KEY if not run else ENTRY_KEY if tokens <= LAST_ROWS else GRAPH_KEY
                assert selected(IN, cc, 1, tokens, stack) == of_in, (stack, cc, tokens)
                below = LIBRARY_KEY if stack == "native" else CHAIN_KEY  # in front of the graph's first row count: the library where it is a row
                of_out = CHAIN_KEY if not run else below if tokens < configs.GRAPH_OUT_FIRST[stack] else GRAPH_KEY
                assert selected(OUT, cc, 1, tokens, stack) == of_out, (stack, cc, tokens)
    # rows, not tokens: the same tokens per sequence on and off the in-projection's row; the longest pass of every sequence count behind both rows
    for sequences, tokens, key in ((4, 8, ENTRY_KEY), (4, 9, GRAPH_KEY), (16, 2, ENTRY_KEY), (17, 2, GRAPH_KEY), (2, 16, ENTRY_KEY), (2, 17, GRAPH_KEY)):
        assert selected(IN, (10, 0), sequences, tokens, "fe-entries") == selected(IN, (10, 0), sequences, tokens, "native") == key, (sequences, tokens)
    for sequences, tokens, key in (
        (1, first_out - 1, LIBRARY_KEY),
        (first_out // 2, 2, GRAPH_KEY),
        (2, first_out // 2 - 1, LIBRARY_KEY),
        (2, first_out // 2, GRAPH_KEY),
    ):
        assert selected(OUT, (10, 0), sequences, tokens, "native") == key, (sequences, tokens)
    for sequences in (1, 4, 16, 128):
        assert selected(OUT, (10, 0), sequences, published.chunk(sequences), "native") == GRAPH_KEY
        assert selected(OUT, (10, 0), sequences, published.chunk(sequences), "fe-entries") == GRAPH_KEY
    # a model of other widths than the weight shapes the rows name: the chains
    assert selected(IN, (10, 0), 1, 2, "native", model=tiny) == selected(OUT, (10, 0), 1, 2, "native", model=tiny) == CHAIN_KEY


@pytest.mark.cpu_only_test
def test_the_plan_of_a_pass_with_the_rows_on_stated_device_facts(monkeypatch):
    """A dry plan of a pass of the published model on compute capability 10.0.  On the stack ``native`` a pass of 32 rows
    has both projections on the adapters of the step's rows and a pass of 8,192 rows has both on the graph's; what a
    run says of its prefill kernels follows (``loop.served_by``), and a time on the route stays no figure of record
    while a block is on a fallback row.  The kernel check of a traced pass expects the entry's kernel at every call of
    the in-projection -- its launch facts asked once, at the rows of the pass and at the one call site a pass has --
    and the library's at every call of the out-projection; in the longest pass it expects a kernel of the graph's
    engine at every call of both, and asks no entry for a launch.  On a device, the library that is not installed is
    a decline by its name where its row serves: the plan does not fall to the chain, and the stack of the entries
    alone is the one that runs without it."""
    from model_samples import blocks, census, loop
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe, fe_graph, flashinfer_calls
    from model_samples.qwen_dense import QwenDense, configs

    passes = QwenDense().pass_model()
    table = configs.PROMPT_PROVIDERS
    # the linear-attention block, the attention layer, the MLP and the head on their chains: their rows are not this module's
    on_chain = {RECURRENCE: "torch_ref.gdn_prompt", ATTENTION: "torch_ref.attention_prompt", **{block: table[block][-1].key for block in BEHIND}}
    on_chain["add_norm_quantize"] = "torch_ref.add_norm_quantize"  # nor is the row of the norm of a pass: on its chain too

    def planned(sequences, tokens, stack="native", facts=DeviceFacts((10, 0)), **options):
        return blocks.plan(table, passes.regimes, facts, sequences, tokens, stack, on_chain, model=passes, options=options or None, source=passes.table_source)

    short, longest = planned(1, LAST_ROWS), planned(1, passes.chunk(1))
    assert (type(short[IN]), type(short[OUT])) == (fe.Fp8ProjectionDecodeBlock, flashinfer_calls.BmmFp8Block)
    assert (short.rows[IN].key, longest.rows[IN].key, longest.rows[OUT].key) == (ENTRY_KEY, GRAPH_KEY, GRAPH_KEY) and passes.chunk(1) == 8192
    assert (type(longest[IN]), type(longest[OUT])) == (fe_graph.MatmulFp8GraphBlock, fe_graph.MatmulFp8GraphBlock)
    assert short[IN].stored_weights and short[OUT].stored_weights and longest[IN].stored_weights and longest[OUT].stored_weights
    served = {tokens: loop.served_by(plan) for tokens, plan in ((LAST_ROWS, short), (8192, longest))}
    assert served[LAST_ROWS]["kernels"] == [IN, OUT] and served[8192]["kernels"] == [IN, OUT] and IN not in served[8192]["chains"]
    assert not served[8192]["copies"] and RECURRENCE in served[8192]["chains"]
    said = loop.pass_blocks_text(served[8192])
    assert said.startswith(f"of a pass a kernel serves {IN}, {OUT}; a reference chain serves ")
    assert loop.pass_fallbacks(served[LAST_ROWS]) and loop.pass_fallbacks(served[8192]), "blocks on a fallback row remain: no figure of record"
    lines = {line.split()[0]: line for line in short.table().splitlines()[2:13]}
    last_out = configs.GRAPH_OUT_FIRST["native"] - 1
    assert lines[IN].split()[1:5] == ["48", "cuDNN", "FE", "cudnn.Fp8ProjectionDecode"] and "  rows 2-32  " in lines[IN]
    assert lines[OUT].split()[1:4] == ["48", "FlashInfer", "flashinfer.gemm.bmm_fp8"] and f"  rows 2-{last_out}  " in lines[OUT]

    # the kernels a traced pass is held to, call by call.  (The entry states its launch from a kernel it has built: a stand-in answers here.)
    asked = []

    def stated(self, rows, site=""):
        asked.append((rows, site))
        return census.Facts(("the_kernel_of_the_entry",), {}, ((1, 1, 1), (1, 1, 1), 0))

    monkeypatch.setattr(fe.Fp8ProjectionDecodeBlock, "launch_facts", stated)
    sites = census.expected(short, passes)
    assert len(sites) == passes.calls_per_pass() == 421
    of_in, of_out = ([site for site in sites if site.block == block] for block in (IN, OUT))
    assert len(of_in) == len(of_out) == 48 and asked == [(LAST_ROWS, "linear_attention.qkvz")], "one call a linear-attention layer; the facts asked once"
    assert all(site.site == "linear_attention.qkvz" and not site.wrong and site.facts.symbols == ("the_kernel_of_the_entry",) for site in of_in)
    assert all([kernel.id for kernel in site.kernels] == ["fp8_projection"] and site.entry == "cudnn.Fp8ProjectionDecode" for site in of_in)
    assert all(site.site == "linear_attention.out" and not site.wrong and site.facts is None for site in of_out)
    assert all([kernel.id for kernel in site.kernels] == ["cublaslt_fp8_gemm", "cublas"] for site in of_out)
    asked.clear()
    on_the_graph = [site for site in census.expected(longest, passes) if site.block in (IN, OUT)]
    assert len(on_the_graph) == 96 and all(site.facts is None and not site.wrong for site in on_the_graph)
    assert all([(kernel.id, kernel.relation) for kernel in site.kernels] == [("batch_invariant_gemm", "engine")] for site in on_the_graph)
    assert asked == [], "on the graph a projection states no launch of an entry: its engine plans the call"

    # on a device: the library is asked for where its row serves, and its absence is a decline by name -- never the chain
    device = DeviceFacts((10, 0), "stated device", 152, 200 << 30, 200 << 30)  # with its memory stated: a device a plan launches on
    monkeypatch.setattr(flashinfer_calls, "installed", lambda: None)
    with pytest.raises(NotImplementedError, match=rf"needs {flashinfer_calls.DISTRIBUTION} .*which is not installed") as declined:
        planned(1, last_out, facts=device, device="cuda:0")
    assert isinstance(declined.value, flashinfer_calls.MissingPackage)
    without = planned(1, last_out, "fe-entries", facts=device, device="cuda:0")
    assert (without.rows[IN].key, without.rows[OUT].key) == (GRAPH_KEY, CHAIN_KEY), "the stack that runs without the library: the chain there, by its table"


# ---------------------------------------------------------------------- the checks of a pass
@pytest.mark.cpu_only_test
def test_the_checks_of_a_pass_with_the_rows():
    """``tie_out.prompt_checks`` on a session whose passes run the rows.  The seven lines are of a held pass: each row is
    called at every linear-attention layer and judged against its twin -- the chain -- on the same operands, the
    chain's result goes on, so every byte line is gated against decode steps of the reference stack and passes.  Under
    ``blocks of a pass`` each row has one line: the band's words, and behind them the bars of a row-wise block -- the
    smallest cosine of a row, the largest distance of an element.  The row of the linear-attention block is in a band
    that is not row-wise and carries no such bars.  A pass of more rows than the in-projection's row has the
    out-projection's line alone: the in-projection ran its chain -- the graph's row names the widths of the published
    model and is no row of this small one."""
    from model_samples import tie_out

    calls = []
    with _the_rows_run_the_reference_multiply(calls):
        decode, passes = _pair(2, 80)
        of_recurrence = passes.pass_model.provider_table[RECURRENCE][0].band
        assert BAND in tie_out.ROW_WISE_BANDS and of_recurrence not in tie_out.ROW_WISE_BANDS, "which band of a pass has the bars of a row-wise block"
        # 2 sequences x 16 tokens: 32 rows, the last row count of the in-projection's row
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 16, seed=5))
        plan = passes.pass_plans[16]
        assert (plan.rows[IN].key, plan.rows[OUT].key, plan.rows[RECURRENCE].key) == (ENTRY_KEY, LIBRARY_KEY, "torch_ref.gdn_prompt")
        sites = {(ENTRY_KEY, "linear_attention.qkvz", 32): 4, (LIBRARY_KEY, "linear_attention.out", 32): 4}
        assert {call: calls.count(call) for call in set(calls)} == sites, "the held pass and the pass as the run makes it: one call a layer each"
        verdicts = _verdicts(checks)
        assert checks.ok and checks.judged == 7 and (checks.kernels, checks.unobserved) == ("", ""), checks.text()
        assert list(verdicts) == ["parts", "position", *BYTE_LINES, "blocks of a pass", "hand-over"] and set(verdicts.values()) == {"PASS"}
        assert all("byte-identical    PASS" in _line(checks, name) for name in BYTE_LINES)
        assert _line(checks, "blocks of a pass").startswith("  blocks of a pass  2 of 2 kernel rows of the passes inside their bands against ")
        for block in (IN, OUT):
            judged = _judged(checks, block)
            assert len(judged) == 1 and judged[0].split()[1:3] == ["2", "calls"] and judged[0].endswith(f"[band: {BAND}]  PASS"), judged
            assert (
                "largest distance 0.00 bf16 units; 0.0% of elements differ by one unit; of a pass: the cosine of a row of a bf16 output >= 1.000000000 "
                "(gated above 0.999), the largest distance of an element 0, 0 beyond 0.02 (printed, not gated)  [band: " in judged[0]
            )
        assert f"    band {BAND}: {tie_out.BANDS[BAND]}" in checks.lines
        assert "the ids behind 1 of 1 parts equal; " in _line(checks, "hand-over")
        assert (passes.state.position, decode.state.position, passes.pass_tap) == (0, 0, None), "both sessions reset, the hook taken off"
        # 2 sequences x 24 tokens: 48 rows, behind the in-projection's row and inside the library's -- the in-projection on its
        # chain, the out-projection on its row
        calls.clear()
        longer = tie_out.prompt_checks(passes, decode, _prompts(2, 24, seed=6))
        plan = passes.pass_plans[24]
        assert (plan.rows[IN].key, plan.rows[OUT].key) == (CHAIN_KEY, LIBRARY_KEY)
        assert {call: calls.count(call) for call in set(calls)} == {(LIBRARY_KEY, "linear_attention.out", 48): 4}
        assert longer.ok and longer.judged == 7 and set(_verdicts(longer).values()) == {"PASS"}, longer.text()
        assert _line(longer, "blocks of a pass").startswith("  blocks of a pass  1 of 1 kernel row of the passes inside their bands against ")
        assert len(_judged(longer, OUT)) == 1 and not _judged(longer, IN), "no call of the in-projection's entry: nothing of it is judged"


def _one_unit_up(key, out):
    """The first element of every row of a call one bf16 value further from zero: inside the band of the rows."""
    out = out.clone()
    out.view(torch.int16)[:, 0] += 1
    return out


def _a_row_half_larger(key, out):
    """The first row of a call one and a half times its value: far beyond one bf16 rounding."""
    out = out.clone()
    out[0] = out[0] * 1.5
    return out


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("block, key", [(IN, ENTRY_KEY), (OUT, LIBRARY_KEY)], ids=["in-projection", "out-projection"])
def test_a_distance_inside_the_band_passes_and_one_beyond_it_fails_the_line_of_the_row(block, key):
    """A row whose results are one bf16 value off the twin's in one element of every row is inside its band: its line
    passes and says so, and the byte lines stay gated and pass -- behind the row the chain's result goes on.  A row
    whose first row is half larger fails its line, in the band's words, and the comparison with it; the other row's
    line and the byte lines still pass."""
    from model_samples import tie_out

    other = OUT if block == IN else IN
    with _the_rows_run_the_reference_multiply(spoil=lambda at, out: _one_unit_up(at, out) if at == key else out):
        decode, passes = _pair(2, 80)
        inside = tie_out.prompt_checks(passes, decode, _prompts(2, 16, seed=7))
    verdicts = _verdicts(inside)
    assert inside.judged == 7 and [verdicts[name] for name in ("parts", "position", *BYTE_LINES, "blocks of a pass")] == ["PASS"] * 8, inside.text()
    judged = _judged(inside, block)[0]
    assert judged.endswith(f"[band: {BAND}]  PASS") and "largest distance 1.00 bf16 units; " in judged and "0.0% of elements differ by one unit" not in judged
    cosine = float(judged.split("the cosine of a row of a bf16 output >= ", 1)[1].split(" ", 1)[0])
    assert tie_out.BLOCK_COSINE < cosine <= 1.0 and "the largest distance of an element 0, " not in judged, judged
    assert "largest distance 0.00 bf16 units; " in _judged(inside, other)[0]

    with _the_rows_run_the_reference_multiply(spoil=lambda at, out: _a_row_half_larger(at, out) if at == key else out):
        decode, passes = _pair(2, 80)
        beyond = tie_out.prompt_checks(passes, decode, _prompts(2, 16, seed=7))
    verdicts = _verdicts(beyond)
    assert not beyond.ok and verdicts["blocks of a pass"] == "FAIL" and [verdicts[name] for name in BYTE_LINES] == ["PASS"] * 5, beyond.text()
    assert _judged(beyond, block)[0].endswith(f"[band: {BAND}]  FAIL") and _judged(beyond, other)[0].endswith(f"[band: {BAND}]  PASS")


@pytest.mark.cpu_only_test
def test_the_bars_of_a_row_wise_block_of_a_pass():
    """The bars on their own (``tie_out._judge_rows``): every row of every bf16 output of a call against the same row of
    the twin's, in fp64.  The smallest cosine of a row is gated above 0.999: where it holds it leaves the verdict of
    the band alone and never mends one; one row turned beyond it fails the block at every row count of a pass -- where
    the cosine over the whole output of the call stays above the bar --, as do a row of the opposite sign, a row of
    zeros against one that is not and a value that is no number, which stays the block's figure.  A row that is the
    twin's byte for byte is at 1, a row of zeros included.  An output that is not bf16 -- the codes of a quantise --
    and an output of another shape are no rows of the bars.  The largest distance of an element is printed with the
    count of the elements beyond 0.02 and gates nothing, however large."""
    from model_samples import tie_out

    assert (tie_out.BLOCK_COSINE, tie_out.BLOCK_ABSOLUTE) == (0.999, 2e-2) and BAND in tie_out.ROW_WISE_BANDS

    def judged(out, ref, ok=True):
        stats = tie_out.BlockStats(BAND, ok=ok)
        tie_out._judge_rows(stats, out, ref)
        return stats

    def turned(out, row, by):  # ``row`` of ``out`` turned to a cosine of ``by`` against itself, inside the plane it spans with the row in front
        a, b = out[row].double(), out[row - 1].double()
        b = b - (a @ b) / (a @ a) * a
        other = out.clone()
        other[row] = (by * a + (1.0 - by * by) ** 0.5 * (a.norm() / b.norm()) * b).to(torch.bfloat16)
        return other

    generator = torch.Generator().manual_seed(3)
    ref = torch.randn(8, 96, generator=generator).to(torch.bfloat16)
    same = judged([ref.clone()], [ref])
    assert same.ok and (same.row_outputs, same.row_cosine, same.row_distance, same.row_beyond) == (1, 1.0, 0.0, 0)
    assert not judged([ref.clone()], [ref], ok=False).ok, "the bars never mend the verdict of the band"
    assert "of a pass" not in tie_out.BlockStats(BAND).line(), "a call of a decode step: no bar of a pass"
    # a distance of an element far above 0.02 at a cosine above the bar: printed and counted, the block passes
    far = ref.clone()
    far[0, 0] += 0.25
    printed = judged([far], [ref])
    assert printed.ok and tie_out.BLOCK_COSINE < printed.row_cosine < 1.0
    assert printed.row_distance == pytest.approx(0.25, abs=1e-2) and printed.row_distance > tie_out.BLOCK_ABSOLUTE and printed.row_beyond == 1
    assert printed.line().endswith(
        f"; of a pass: the cosine of a row of a bf16 output >= {printed.row_cosine:.9f} (gated above 0.999), the largest distance of an element "
        f"{printed.row_distance:.4g}, 1 beyond 0.02 (printed, not gated)"
    )
    # ONE row turned, at the row counts of a pass: inside the bar it passes, beyond it the block fails -- while the cosine over
    # the whole output of the call, which gates nothing, stays above the bar
    for rows in (32, 1024, 8192):
        wide = torch.randn(rows, 96, generator=generator).to(torch.bfloat16)
        inside, beyond = judged([turned(wide, rows - 1, 0.9997)], [wide]), judged([turned(wide, rows - 1, 0.99)], [wide])
        assert inside.ok and tie_out.BLOCK_COSINE < inside.row_cosine < 0.99985 and inside.row_distance > 0, (rows, inside.line())
        assert not beyond.ok and 0.98 < beyond.row_cosine < tie_out.BLOCK_COSINE, (rows, beyond.line())
        whole = torch.nn.functional.cosine_similarity(turned(wide, rows - 1, 0.99).double().flatten(), wide.double().flatten(), dim=0)
        assert float(whole) > tie_out.BLOCK_COSINE, f"{rows} rows: over the whole output the same fault is at {float(whole):.6f}"
    # the opposite sign; a row of zeros against one that is not, which has no angle; a value that is no number
    assert not judged([-ref], [ref]).ok and judged([-ref], [ref]).row_cosine == pytest.approx(-1.0, abs=1e-12)
    emptied = ref.clone()
    emptied[2] = 0
    assert not judged([emptied], [ref]).ok and math.isnan(judged([emptied], [ref]).row_cosine)
    assert judged([emptied.clone()], [emptied]).ok and judged([emptied.clone()], [emptied]).row_cosine == 1.0, "a row of zeros that is the twin's"
    nan = ref.clone()
    nan[1, 1] = float("nan")
    kept = judged([nan], [ref])
    assert not kept.ok and math.isnan(kept.row_cosine)
    tie_out._judge_rows(kept, [ref.clone()], [ref])
    assert not kept.ok and math.isnan(kept.row_cosine) and kept.row_outputs == 2, "a later call that holds does not print over a cosine that was no number"
    # several outputs of a call, and several calls of a block: the smallest cosine of a row is the block's
    low = judged([turned(ref, 5, 0.99)], [ref])
    both = judged([ref.clone(), turned(ref, 5, 0.99)], [ref, ref])
    assert not both.ok and both.row_cosine == pytest.approx(low.row_cosine) and both.row_outputs == 2
    later = judged([ref.clone()], [ref])
    tie_out._judge_rows(later, [turned(ref, 5, 0.99)], [ref])
    assert not later.ok and later.row_cosine == pytest.approx(low.row_cosine)
    # no rows of the bars: an output that is not bf16, and an output of another shape than the twin's
    codes = judged([torch.zeros(4, 4, dtype=torch.uint8)], [torch.ones(4, 4, dtype=torch.uint8)])
    assert codes.ok and codes.row_outputs == 0 and codes.line() == codes._band_line() and "cosine" not in codes.line()
    assert judged([ref[:, :12].clone()], [ref]).row_outputs == 0


# ---------------------------------------------------------------------- a part behind a step's override
@pytest.mark.cpu_only_test
def test_a_part_whose_row_reads_a_form_the_load_did_not_keep_runs_on_the_row_of_the_full_chunk(monkeypatch):
    """A step's override of the in-projection (``--provider projection.fp8.in=torch_ref.linear``) selects no row of a
    pass.  With the table as it is, the full chunk's plan multiplies on the stored 8-bit codes of both projections --
    its rows are the graph's --, so the load keeps them whatever the step's row is, and every part runs on the row
    the table names for its rows.

    Where the full chunk is on the chain by its rows -- a table with the step's rows alone above the chains, which a
    class the graph has not run on would have --, the override takes the block's 8-bit codes out of what the load
    keeps: no plan the load is planned with multiplies on them.  A part of 2 to 32 rows, planned at its first pass,
    then runs its in-projection on the row of the full chunk's plan and not on a row whose form of the weight the
    load does not hold; the out-projection, whose row serves every part there, stays on it.  Without the override,
    with one of another block, at a part the row does not serve, and for a part planned before the load, the rows of
    the part are the table's.  Stated device facts, no load."""
    import types

    from model_samples import Session, TextIO, blocks
    from model_samples.qwen_dense import QwenDense, configs

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    monkeypatch.setattr(blocks.Plan, "make_scale_elements", lambda self, scales: None)  # ... and nothing is made on the stated device
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)

    def planned(stack, overrides):
        session = Session(full, text, sequences=1, stack=stack, device="cuda:0", capacity=600, prefill=ROUTE, overrides=overrides)
        session.plan_table()
        return session

    def loaded(stack, overrides):
        session = planned(stack, overrides)
        session.weights = types.SimpleNamespace(stored=session.stored_weights(), uncopied=session.uncopied_weights())  # what its load keeps
        return session

    def keys(plan):
        return plan.rows[IN].key, plan.rows[OUT].key

    # the table as it is: the full chunk on the graph's rows, the stored codes of both projections kept, every part on its own row
    for stack, out in (("native", LIBRARY_KEY), ("fe-entries", CHAIN_KEY)):
        moved = loaded(stack, {IN: CHAIN_KEY})
        assert moved.plan.rows[IN].key == CHAIN_KEY and keys(moved.pass_plans[moved.pass_chunk]) == (GRAPH_KEY, GRAPH_KEY), stack
        assert IN in moved.weights.stored and OUT in moved.weights.stored, "the full chunk's plan multiplies on the stored codes of both"
        assert keys(moved.pass_plan(26)) == (ENTRY_KEY, out) and keys(moved.pass_plan(33)) == (GRAPH_KEY, out), stack
        assert moved.pass_plan(26).overridden == ()

    # a table with the step's rows alone above the chains: the full chunk of the in-projection on its chain, by its rows
    table = configs.PROMPT_PROVIDERS
    monkeypatch.setitem(table, IN, [*configs._step_rows(IN), table[IN][-1]])
    monkeypatch.setitem(table, OUT, [*configs._step_rows(OUT, keep=lambda row: row.key == LIBRARY_KEY), table[OUT][-1]])
    assert [[row.key for row in table[block]] for block in (IN, OUT)] == [[ENTRY_KEY, CHAIN_KEY], [LIBRARY_KEY, CHAIN_KEY]]
    for stack, out in (("native", LIBRARY_KEY), ("fe-entries", CHAIN_KEY)):
        plain = loaded(stack, {})
        assert IN in plain.weights.stored and keys(plain.pass_plan(26)) == (ENTRY_KEY, out), stack
        moved = loaded(stack, {IN: CHAIN_KEY})
        chunk = moved.pass_plans[moved.pass_chunk]
        assert moved.plan.rows[IN].key == CHAIN_KEY and keys(chunk) == (
            CHAIN_KEY,
            out,
        ), "the override is the step's; the full chunk is on the chain by its rows"
        assert IN not in moved.weights.stored, "no plan of the load multiplies on the stored codes of the in-projection"
        part = moved.pass_plan(26)
        assert keys(part) == (CHAIN_KEY, out), f"{stack}: the part runs the in-projection on the row of the full chunk's plan"
        assert part.overridden == () and moved.pass_plans[26] is part, "the stack's own choice, kept as the plan of that part"
        assert keys(moved.pass_plan(33)) == (CHAIN_KEY, out), "a part of more rows than the row's: the chain, by its rows"
        early = planned(stack, {IN: CHAIN_KEY})
        assert keys(early.pass_plan(26)) == (ENTRY_KEY, out) and IN in early.stored_weights(), "a part planned before the load is a plan of the load"
    other = loaded("native", {OUT: CHAIN_KEY})
    assert other.plan.rows[OUT].key == CHAIN_KEY and OUT in other.weights.stored, "the full chunk's plan multiplies on the stored codes"
    assert keys(other.pass_plan(26)) == (ENTRY_KEY, LIBRARY_KEY), "an override of the step's out-projection moves no row of a part"


@pytest.mark.cpu_only_test
def test_a_part_selects_the_row_of_the_full_chunk_before_an_entry_the_load_holds_no_codes_for_is_asked(monkeypatch):
    """The merge rule ``own_scale`` keeps one scale per weight row, which ``cudnn.Fp8ProjectionDecode`` does not take: a
    session with it names another row for the step's in-projection (``projection.fp8.in=cublas.bf16_dequantized``).
    Its full chunk is on the chain -- the graph's row above the chain names the weight it takes with one scale and is no row of
    such a run --, the load keeps no 8-bit codes of that weight, and a part of 2 to 32 rows runs the row of the full
    chunk's plan -- selected from the table before the entry is built: built, the entry is asked for its support and
    declines the merge rule on behalf of a call the part never makes.  The entry's decline stays where the entry is
    the row that was asked for: a part planned before the load, a load that holds the 8-bit codes, and a step without
    the override.  Under the default rule the graph's row serves the full chunk on the stored codes: the load keeps
    them and a short part runs its entry.  The table is the one the sample ships.  Stated device facts, no load."""
    import types

    from model_samples import Session, TextIO, blocks
    from model_samples.qwen_dense import QwenDense

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    monkeypatch.setattr(blocks.Plan, "make_scale_elements", lambda self, scales: None)  # ... and nothing is made on the stated device
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)
    other_row = "cublas.bf16_dequantized"

    def planned(merge_rule, overrides):
        session = Session(full, text, sequences=1, stack="fe-entries", device="cuda:0", capacity=600, prefill=ROUTE, overrides=overrides, merge_rule=merge_rule)
        session.plan_table()
        return session

    def loaded(merge_rule, stored=()):
        session = planned(merge_rule, {IN: other_row})
        session.weights = types.SimpleNamespace(stored=(*session.stored_weights(), *stored), uncopied=session.uncopied_weights())  # what its load keeps
        return session

    # the default rule: the graph's row serves the full chunk on the stored codes, so the load keeps them and a part runs its own row
    kept = loaded("largest_scale")
    assert kept.plan.rows[IN].key == other_row and kept.pass_plans[kept.pass_chunk].rows[IN].key == GRAPH_KEY and IN in kept.weights.stored
    assert (kept.pass_plan(33).rows[IN].key, kept.pass_plan(26).rows[IN].key) == (GRAPH_KEY, ENTRY_KEY) and kept.pass_plan(26).overridden == ()

    # the rule that keeps one scale per weight row: the graph's row is not the run's, the full chunk of the in-projection is on its chain
    for merge_rule in ("own_scale",):
        session = loaded(merge_rule)
        assert session.plan.rows[IN].key == other_row and IN not in session.weights.stored, merge_rule
        assert session.pass_plan(33).rows[IN].key == CHAIN_KEY, f"{merge_rule}: more rows than the row's, the chain by its rows"
        part = session.pass_plan(26)
        assert part.rows[IN].key == CHAIN_KEY, f"{merge_rule}: the part runs the in-projection on the row of the full chunk's plan"
        assert part.overridden == () and session.pass_plans[26] is part, "the stack's own choice, kept as the plan of that part"
    # where the entry is the row that was asked for, its decline is the answer
    with pytest.raises(NotImplementedError, match="own_scale"):
        planned("own_scale", {IN: other_row}).pass_plan(26)  # planned before the load: a plan the load is planned with
    with pytest.raises(NotImplementedError, match="own_scale"):
        loaded("own_scale", stored=(IN,)).pass_plan(26)  # a load that holds the 8-bit codes: the part's own row serves
    with pytest.raises(NotImplementedError, match="own_scale"):
        planned("own_scale", {})  # the step's own row is the entry
    assert planned("largest_scale", {IN: other_row}).pass_plan(26).rows[IN].key == ENTRY_KEY, "the entry's own rule: a part planned before the load"


# ---------------------------------------------------------------------- what served the passes of a prompt
@pytest.mark.cpu_only_test
def test_what_served_the_passes_of_a_prompt_is_read_from_the_parts_it_was_fed_in(monkeypatch):
    """On a table with the step's rows alone above the chains -- the graph's rows behind them, and what a run says with
    them, are held in ``test_model_samples_prompt_graph_block.py`` -- the in-projection has a row for 2 to 32 rows of a
    pass and its chain above them.  The full chunk's plan -- the table
    of a pass a run prints before the load, ``Session.pass_blocks`` -- therefore names the chain, and a prompt of 26
    tokens of one sequence runs the entry.  What a run says served the passes of a prompt it fed
    (``Session.fed_blocks``, the list of a performance report and of its first-token line) is read from the plan of
    every part: a short prompt names the entry; a prompt of a full chunk and a short remainder names the block in both
    lists, each time with the passes it is said of; a prompt whose passes are all served as the full chunk is, and a
    prompt of one token -- a decode step, no pass -- have the full chunk's lists; a part behind a step's override is
    named on the row it ran; a session on route ``decode-step`` has no list.  Rows count, not tokens.  Stated device
    facts, no load."""
    import types

    from model_samples import Session, TextIO, blocks, loop
    from model_samples.qwen_dense import QwenDense, configs

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    # the norm of a pass on its chain for this test: its row is not this module's, and a session takes no override of a block of the step for its passes
    monkeypatch.setitem(configs.PROMPT_PROVIDERS, "add_norm_quantize", configs.PROMPT_PROVIDERS["add_norm_quantize"][-1:])
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)
    for block in BEHIND:  # the MLP and the head on their chains: their rows are not this module's, and its lists are whole
        monkeypatch.setitem(configs.PROMPT_PROVIDERS, block, configs.PROMPT_PROVIDERS[block][-1:])
    # the step's rows alone above the chains: the full chunk of the in-projection on its chain, by its rows
    table = configs.PROMPT_PROVIDERS
    monkeypatch.setitem(table, IN, [*configs._step_rows(IN), table[IN][-1]])
    monkeypatch.setitem(table, OUT, [*configs._step_rows(OUT, keep=lambda row: row.key == LIBRARY_KEY), table[OUT][-1]])

    def loaded(stack, sequences=1, **more):
        session = Session(full, text, sequences=sequences, stack=stack, device="cuda:0", capacity=600, **{"prefill": ROUTE, **more})
        session.plan_table()
        session.weights = types.SimpleNamespace(stored=session.stored_weights(), uncopied=session.uncopied_weights())  # what its load keeps
        return session

    def fed(session, tokens):
        """``(the parts of a prompt of ``tokens`` tokens as a run prints them, what served the passes among them)``."""
        parts = session.prompt_parts(tokens)
        return loop.parts_text(parts), session.fed_blocks(parts)

    native = loaded("native")
    nominal = native.pass_blocks()  # of the full chunk: what the table of a pass and the line before the load say
    # (the attention layer is on the gated attention block in a pass of this stack at one sequence and at four: named behind the others, as the table orders them)
    assert native.pass_chunk == 8192 and nominal["kernels"] == [RECURRENCE, OUT, ATTENTION] and IN in nominal["chains"] and not nominal["copies"]
    chains = [label for label in nominal["chains"] if label != IN]
    assert ATTENTION not in chains, "the attention layer of this pass is no chain"
    # a short prompt: its one pass ran the entry, and the list names it -- the full chunk's names the chain of a pass that did not run
    parts, short = fed(native, 26)
    assert parts == "26 tokens" and short == {"kernels": [IN, RECURRENCE, OUT, ATTENTION], "copies": [], "chains": chains} and short != nominal
    assert native.pass_plans[26].rows[IN].key == ENTRY_KEY and short == loop.served_by(native.pass_plans[26]), "read from the plan the pass runs on"
    assert loop.pass_blocks_text(short) == f"of a pass a kernel serves {IN}, {RECURRENCE}, {OUT}, {ATTENTION}; a reference chain serves {', '.join(chains)}"
    assert loop.pass_fallbacks(short) == chains, "blocks on a fallback row remain: the time of that prompt is no figure of record"
    # a full chunk and a short remainder: the block is on its chain in one pass and on its entry in the other, and each list says of which
    parts, both = fed(native, 8192 + 26)
    assert parts == "8,192 + 26 tokens" and both["kernels"] == [f"{IN} (passes of 26 tokens)", RECURRENCE, OUT, ATTENTION] and both["copies"] == []
    assert both["chains"] == [f"{IN} (passes of 8,192 tokens)" if label == IN else label for label in nominal["chains"]]
    said = loop.pass_blocks_text(both)
    assert said.startswith(f"of a pass a kernel serves {IN} (passes of 26 tokens), {RECURRENCE}, {OUT}, {ATTENTION}; a reference chain serves ")
    assert f", {IN} (passes of 8,192 tokens), " in said and IN in " ".join(loop.pass_fallbacks(both))
    assert fed(native, 3 * 8192 + 2)[1]["kernels"][0] == f"{IN} (passes of 2 tokens)", "three full chunks and a remainder of two tokens: 3 x 8,192 + 2"
    # passes that are all served as the full chunk is: its lists, word for word
    for tokens, parts in ((33, "33 tokens"), (8192, "8,192 tokens"), (8192 + 33, "8,192 + 33 tokens"), (2 * 8192 + 1, "2 x 8,192 tokens + 1 decode step")):
        assert fed(native, tokens) == (parts, nominal), tokens
    # a prompt of one token is a decode step: no pass ran, and the lists are those of the pass the route has
    assert native.prompt_parts(1) == [(0, 1)] and fed(native, 1) == ("1 decode step", nominal)
    # rows, not tokens: at four sequences a pass of 8 tokens is 32 rows and one of 26 tokens 104
    four = loaded("native", sequences=4)
    assert fed(four, 8)[1] == short and fed(four, 26)[1] == four.pass_blocks() == nominal and four.pass_chunk == 2048
    # the stack of the entries alone: the in-projection beside the recurrence (and the attention layer behind them), the out-projection on its
    # chain; a stack without the rows: no change, and the attention layer on its chain there
    entries = loaded("fe-entries")
    assert fed(entries, 26)[1]["kernels"] == [IN, RECURRENCE, ATTENTION] and OUT in fed(entries, 26)[1]["chains"] and IN in entries.pass_blocks()["chains"]
    for stack in ("fe-cublas", "reference"):
        other = loaded(stack)
        assert fed(other, 26)[1] == fed(other, 8192 + 26)[1] == other.pass_blocks(), stack
        assert ATTENTION in other.pass_blocks()["chains"], stack
    # behind a step's override the part runs on the row of the full chunk's plan, the chain: named as it ran
    moved = loaded("native", overrides={IN: CHAIN_KEY})
    assert fed(moved, 26)[1] == moved.pass_blocks() and moved.pass_plans[26].rows[IN].key == CHAIN_KEY
    # route decode-step has no pass: no parts, no list
    steps = loaded("native", prefill="decode-step")
    assert steps.prompt_parts(26) == [] and steps.fed_blocks([]) is None and steps.pass_blocks() is None


# ---------------------------------------------------------------------- the lines of the rows as the table renders them
@pytest.mark.cpu_only_test
def test_the_table_renders_the_row_of_that_pass_for_each_projection():
    """The lines of the two rows as the table renders them for a README (``configs.readme_table``): a pass of 32 rows on
    the stack ``native`` and compute capability 10.0 shows both, a pass of 64 rows the graph's row of each -- a block
    with a row for a range of row counts shows the row of that pass -- and the stack ``reference`` the chains."""
    from model_samples.qwen_dense import QwenDense, configs

    calls = QwenDense().pass_model().calls_text()
    of_pass = dict(table=configs.PROMPT_PROVIDERS, titles=configs.PROMPT_BLOCK_TITLES, per="pass (64 layers)")
    titles = configs.PROMPT_BLOCK_TITLES

    def lines(stack, cc, tokens):
        rendered = configs.readme_table(calls, stack, cc, tokens=tokens, **of_pass).splitlines()
        return {block: line for block, line in zip(configs.PROMPT_PROVIDERS, rendered[2:])}

    short, longer = lines("native", (10, 0), LAST_ROWS), lines("native", (10, 0), 64)
    assert short[IN].startswith(f"| {titles[IN]} | 48 | `{ENTRY_KEY}` | cudnn.Fp8ProjectionDecode [") and short[IN].endswith(
        " + one of 2 forms, by call site |"
    )
    assert short[OUT] == f"| {titles[OUT]} | 48 | `{LIBRARY_KEY}` | flashinfer.gemm.bmm_fp8 [BACKEND auto] |"
    graph = f"`{GRAPH_KEY}` | cudnn.pygraph matmul x two scalar scales, numerical note BATCH_INVARIANT"
    assert longer[IN] == f"| {titles[IN]} | 48 | {graph} [OUT_FEATURES 16384, IN_FEATURES 5120] |"
    assert longer[OUT] == f"| {titles[OUT]} | 48 | {graph} [OUT_FEATURES 5120, IN_FEATURES 6144] |"
    on_chain = f"| {titles[OUT]} | 48 | `{CHAIN_KEY}` | torch_ref.linear, fallback: reference chain |"
    assert lines("fe-entries", (10, 0), LAST_ROWS)[IN] == short[IN] and lines("fe-entries", (10, 0), LAST_ROWS)[OUT] == on_chain
    layer = "linear_attention.prompt"  # its first row names compute capability 10.0 alone (``test_model_samples_prompt_op.py``)
    for cc in ((10, 3), (10, 7)):  # the other two classes the rows name: the lines of compute capability 10.0, but for that block's
        for tokens, on_10_0 in ((LAST_ROWS, short), (64, longer)):
            assert {**lines("native", cc, tokens), layer: on_10_0[layer]} == on_10_0 and lines("native", cc, tokens)[layer] != on_10_0[layer], (cc, tokens)
        assert lines("fe-entries", cc, LAST_ROWS)[IN] == short[IN] and lines("fe-entries", cc, LAST_ROWS)[OUT] == on_chain, cc
    for stack, cc in (("reference", (10, 0)), ("native", (10, 1)), ("native", (12, 0)), ("fe-cublas", (10, 0))):
        assert f"`{CHAIN_KEY}`" in lines(stack, cc, LAST_ROWS)[IN] and f"`{CHAIN_KEY}`" in lines(stack, cc, LAST_ROWS)[OUT], (stack, cc)
