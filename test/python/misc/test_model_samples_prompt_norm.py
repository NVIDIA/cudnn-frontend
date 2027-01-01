# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the kernel row of the residual add + RMSNorm + quantise of a prompt pass of the model sample
(``samples/models``): the decode step's entry (``cudnn.AddNormQuantDecode``, provider key ``fe.add_norm_quant_decode``)
called with every row of a pass, in the form of the call's site.

A stand-in for the entry runs here: the kernel's own chain in fp32 -- the sum, the normalised value rounded once to
bf16, the codes of that bf16 value -- in the form of the call's site.  With it these tests hold everything of the row
but the kernel's own arithmetic, which the GPU cells of ``test/python/linear_attention/frost`` judge in its band:

* the row: the decode step's row in key, stacks, band, form, call sites and widths; its own classes and rows; where it
  is selected and where the chain below it serves; what the plan declines;
* the call: every norm of a pass at its site, with all rows of the pass, the residual stream in place;
* the checks of a pass with the row: the pass held on reference chains under the hook goes on with the CHAIN's result
  (the twin of this entry returns other bytes), so the seven byte lines stay gated; the block's line and its two bars
  of a pass -- the cosine of a row, gated, and the distance of an element, printed; one defect per thing gated;
* the expected kernels of a pass; the byte lines of two pass sizes where a pass runs the row without the hook.

No GPU, no weights on disk, no profiler."""

import contextlib
import dataclasses
import gc
import math
import sys
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
ROUTE = "prompt-pass"
BLOCK = "add_norm_quantize"
KEY = "fe.add_norm_quant_decode"
CHAIN = "torch_ref.add_norm_quantize"
BAND = "add_norm_quant"
BYTE_LINES = ["recurrent state", "history", "attention cache", "last rows", "first new token"]
SYMBOL = "cudnn_kernel_cutlass_frost_add_rms_norm_quant_h64_stand_in_0"
#: the calls of one pass of the tiny model (linear attention, attention, linear attention), by call site
TINY_SITES = [f"{LA}.first", "mlp", FA, "mlp", LA, "mlp", "output_head"]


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
def _the_entry_is(calls=None, spoil=None):
    """Inside: the row of the entry serves every GPU class and the tiny model's width; its adapter runs the kernel's own
    chain in fp32 in place of the installed entry and asks nothing of the installation.  A session of ``_routed``
    selects the row for its passes by its key, whatever its stack.  ``calls`` is handed ``(site, rows, the residual stream it was given)``
    of every call; ``spoil(site, q, normed, residual)`` changes what a call returns or leaves, in place."""
    from model_samples import providers
    from model_samples.census import Facts
    from model_samples.providers import fe, torch_ref
    from model_samples.qwen_dense import configs
    from model_samples.weights import BLOCK as SCALE_BLOCK
    from model_samples.weights import BlockScaledTensor, _e2m1, _e4m3_values, quantize_fp8

    rows, registry = configs.PROMPT_PROVIDERS[BLOCK], providers.factories
    declared = rows[0]

    class OnAStandIn(fe.AddNormQuantDecodeBlock):
        def check_support(self, sequences, tokens):
            for site in self._named():
                self._arguments(site)

        def first_use(self, sequences, tokens):
            return None

        def compile(self, sequences, tokens):
            return None

        def launch_facts(self, rows, site=""):
            return Facts((SYMBOL,), dict(self.row.site_form(site)), ((rows, 1, 1), (640, 1, 1), 80))

        def serving(self):
            return f"a stand-in of cudnn.AddNormQuantDecode at {self._site}", tuple(self.row.site_form(self._site))

        def __call__(self, branch, residual, weight, quant, site=""):
            form = dict(self.row.site_form(site))
            self._site = site
            if calls is not None:
                calls.append((site, int(branch.shape[0]), residual))
            if residual is None:
                v, residual = branch.float(), branch.clone()
            else:
                v = residual.float() + branch.float()
                residual.copy_(v.to(torch.bfloat16))  # in place, as the kernel updates the stream
            y = ((v * torch.rsqrt(v.square().mean(-1, keepdim=True) + self.model.norm_eps)) * (1.0 + weight.float())).to(torch.bfloat16)
            q = None
            if form["QUANT"] == "e4m3_static":
                q = quantize_fp8(y, quant.scale)
            elif form["QUANT"] == "nvfp4":
                # the kernel's block scales, and the encode scale as the reference quantiser forms it (the reciprocal of
                # block scale x scale, in fp32), the sign kept on a zero: inside the bracket of the kernel's two
                # approximate reciprocals, and on an exact tie the reference's choice -- so the token line of the tiny
                # geometry (rows 64 wide, where one 4-bit code moves a logit by several units) is held to the family's band
                scales = torch_ref.nvfp4_block_scales(y.float().abs().unflatten(-1, (-1, SCALE_BLOCK)).amax(-1), quant.scale)
                step = _e4m3_values(scales).repeat_interleave(SCALE_BLOCK, dim=-1) * torch.tensor(float(quant.scale), dtype=torch.float32)
                encode = torch.where(step != 0, 1.0 / torch.where(step != 0, step, torch.ones_like(step)), torch.zeros_like(step))
                nibbles = _e2m1(y.float() * encode, signed_zero=True)
                q = BlockScaledTensor(nibbles[..., 0::2] | (nibbles[..., 1::2] << 4), scales, float(quant.scale))
            normed = y if form["BF16_OUT"] else None
            if spoil is not None:
                spoil(site, q, normed, residual)
            return q, normed, residual

    rows[0] = dataclasses.replace(declared, classes=("any",), widths=())
    providers.factories = lambda: dict(registry(), **{KEY: OnAStandIn})
    try:
        yield OnAStandIn
    finally:
        rows[0] = declared
        providers.factories = registry


def _routed():
    """A session whose PASSES take the row of the entry by its key.  The block is one of the decode step too, so an override
    of a session names the step's row and no row of a pass; here the key is handed to the plans of the passes alone,
    and the session's decode steps stay on the reference chains of its stack."""
    from model_samples import Session

    class OnTheRow(Session):
        def _overrides(self, drafter=False, of_pass=False):
            chosen = super()._overrides(drafter, of_pass)
            return dict(chosen, **{BLOCK: KEY}) if of_pass else chosen

    return OnTheRow


def _pair(sequences, capacity, **more):
    """Two sessions of the tiny model on one load, on the CPU, both of the reference stack: one feeds its prompt through
    decode steps, the other in prompt passes whose norms run on the row of the entry (``_routed``; to be used inside
    ``_the_entry_is``).  -> ``(decode, passes)``, loaded."""
    from model_samples import Session, TextIO

    model = _tiny_model()
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity)
    decode = Session(model, text, **common)
    passes = _routed()(model, text, share=decode, prefill=ROUTE, **common, **more)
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


def _judged(checks):
    return [line for line in checks.lines if line.startswith(f"    {BLOCK} ")]


# ---------------------------------------------------------------------- the row
def test_the_row_of_the_entry_in_a_pass_and_where_it_serves():
    """The first row of a pass's norm block is the decode step's kernel row: the same key, stacks, band, form, call sites
    and widths, so a pass calls the entry as the step does and is held to the step's band.  What it states for itself:
    compute capability 10.0 and 10.7 -- the classes the kernel rows of a pass name --, every pass (two tokens per sequence
    or more), 2 to ``PASS_ROWS`` rows: the one block of a pass whose ceiling is above its step row's.  It serves the
    stacks of the step's row at every row count of a pass; the chain below it serves the other stacks, every other
    GPU class -- a 10.x class the row does not name included --, another width, and an override of the block.  A step of one
    token per sequence and a pass of more rows than ``PASS_ROWS`` are no run of the row."""
    from model_samples import blocks, providers, tie_out
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe
    from model_samples.qwen_dense import QwenDense, configs
    from model_samples.qwen_dense.model import PASS_HEAD

    rows = configs.PROMPT_PROVIDERS[BLOCK]
    step = [row for row in configs.PROVIDERS[BLOCK] if not row.fallback]
    assert len(rows) == 2 and len(step) == 1, "one kernel row above the chain, as the step has one"
    row, chain = rows
    step = step[0]
    assert (row.key, chain.key) == (KEY, CHAIN) and chain.band == "same" and chain.stacks == configs.EVERY and chain.fallback == "reference chain"
    assert (row.key, row.stacks, row.band, row.form, row.sites, row.widths) == (step.key, step.stacks, step.band, step.form, step.sites, step.widths)
    assert row.band == BAND and row.band in tie_out.BANDS and row.sites == configs.NORM_FORMS and row.form == (("PDL", True), ("PDL_RELEASE", True))
    assert row.stacks == ("native", "fe-entries") and row.widths == (("hidden", 5120),)
    assert (row.classes, row.sequences, row.tokens, row.rows) == (("cc10.0", "cc10.7"), (1, None), (2, None), (2, configs.PASS_ROWS))
    assert row.serves == f"rows 2-{configs.PASS_ROWS:,}" and row.fallback == "" and row.measured == () and row.batch_invariant == ()
    assert step.rows[1] < configs.PASS_ROWS, "the step's row ends below a full pass: the ceiling of the pass row is its own"
    assert providers.factories()[KEY] is fe.AddNormQuantDecodeBlock
    # every kernel row of a pass that is a row of the step keeps the step row's own range from two rows on -- of a block with one row
    # per token tile, the step's row of the same form --; the norm alone is lifted, and the interim row of the MLP's gate / up is one
    # row more behind the rows of its step, from the row count behind the step row of its form.  One row ends below its step row's end: the
    # library's of the out-projection, in front of the first row count of the graph that serves the block from there.  The blocks of
    # the head are called with one row per sequence, never with the rows of the pass: their rows start at the step's one row and end
    # at or below the step's end.  Of two rows of the step in one form the first is the pass's: the in-projection's row of 33 to 64
    # sequences is a decode step's alone
    for block, pass_rows in configs.PROMPT_PROVIDERS.items():
        of_step = {}
        for r in configs.PROVIDERS.get(block, []):
            if not r.fallback:
                of_step.setdefault((r.key, r.form), r)
        for r in pass_rows:
            if r is configs.GATE_UP_INTERIM_ROW:
                assert block == "mlp.gate_up" and r.rows == (of_step[r.key, r.form].rows[1] + 1, configs.PASS_ROWS), (block, r.key)
            elif (r.key, r.form) in of_step and r.band != "same" and block != BLOCK:
                low, high = of_step[r.key, r.form].rows
                if block in PASS_HEAD:
                    assert r.rows[0] == low == 1 and r.rows[1] <= (high or configs.PASS_ROWS), (block, r.key)
                else:
                    end = min(high or configs.PASS_ROWS, configs.PASS_ROWS)
                    if (block, r.key) == ("projection.fp8.out", "flashinfer.bmm_fp8"):
                        end = min(end, configs.GRAPH_OUT_FIRST["native"] - 1)
                    assert r.rows == (max(2, low), end), (block, r.key)

    published, tiny = QwenDense().pass_model(), _tiny_model().pass_model()

    def selected(cc, sequences, tokens, stack, key=None, model=published):
        return blocks.select_row(BLOCK, rows, DeviceFacts(cc), sequences, tokens, stack, key, model).key

    for stack in configs.EVERY:
        mine = stack in row.stacks
        for cc in ((10, 0), (10, 7)):
            for count in (2, 32, 33, 64, 65, 1024, configs.PASS_ROWS):
                assert selected(cc, 1, count, stack) == (KEY if mine else CHAIN), (stack, cc, count)
            for sequences, tokens in ((4, 256), (16, 512), (3, 7), (128, 64)):
                assert selected(cc, sequences, tokens, stack) == (KEY if mine else CHAIN), (stack, cc, sequences, tokens)
        for cc in ((8, 0), (9, 0), (10, 1), (10, 2), (12, 0), (12, 1)):
            assert selected(cc, 1, 1024, stack) == CHAIN, "a GPU class the row does not name: the chain"
        assert selected((10, 0), 1, 1024, stack, model=tiny) == CHAIN, "another width: the chain"
        assert selected((10, 0), 1, 1024, stack, key=CHAIN) == CHAIN, "an override of the block: the chain"
    assert row.serves_run(1, 2) and row.serves_run(1, configs.PASS_ROWS) and row.serves_run(128, 64)
    for sequences, tokens in ((1, 1), (2, 1), (1, configs.PASS_ROWS + 1), (2, configs.PASS_ROWS // 2 + 1)):
        assert not row.serves_run(sequences, tokens), "a decode step, and a pass of more rows than the configuration's: not a run of this row"
    for cc in ((10, 1), (10, 2), (12, 0)):
        with pytest.raises(NotImplementedError, match=rf"serves compute capability 10\.0 or 10\.7; this device is {cc[0]}\.{cc[1]}"):
            selected(cc, 1, 1024, "native", key=KEY)
    with pytest.raises(NotImplementedError, match="serves hidden 5120; this model has"):
        selected((10, 0), 1, 1024, "native", key=KEY, model=tiny)

    # the README's table of a pass names the row where it serves, with the count of its calls in a pass, and the chain elsewhere
    calls = QwenDense().pass_model().calls_text()
    of_pass = dict(table=configs.PROMPT_PROVIDERS, titles=configs.PROMPT_BLOCK_TITLES, per="pass (64 layers)", tokens=64)
    title = configs.PROMPT_BLOCK_TITLES[BLOCK]
    served = f"| {title} | 129 | `{KEY}` | cudnn.AddNormQuantDecode [PDL True, PDL_RELEASE True] + one of 6 forms, by call site |"
    for stack in row.stacks:
        assert all(served in configs.readme_table(calls, stack, cc, **of_pass) for cc in ((10, 0), (10, 7))), stack
    assert served in (MODELS / "qwen_dense" / "README.md").read_text().splitlines(), "the line of the row in the family's README is the rendered one"
    for stack, cc in (("native", (10, 1)), ("native", (10, 3)), ("fe-entries", (12, 0)), ("fe-cublas", (10, 7)), ("reference", (10, 0))):
        assert f"| {title} | 129 | `{CHAIN}` | " in configs.readme_table(calls, stack, cc, **of_pass), (stack, cc)


def test_a_pass_has_a_kernel_row_under_every_block_on_the_samples_stack_at_one_sequence_and_nowhere_else(monkeypatch):
    """The rule of the first-token line of the performance mode, read from the family's table with this row in it: the
    line names a reference chain and ends in ``not a time to first token of record`` while a block of the pass is on
    a fallback row (``loop.pass_fallbacks``).  On a stated device of compute capability 10.0, at the published widths,
    the plan of a pass has a kernel row under every block on the stack ``native`` at one sequence, at every row count
    of a pass -- above 64 rows the MLP's gate / up is on its interim row --, and the line then names every block
    behind ``a kernel serves`` and no chain; above 64 rows the plan lists that block once more as on an interim row
    (``loop.pass_interim``) and the line says so.  It has one nowhere else: at two sequences or more the quantise of the
    head's operand is on its chain; on ``fe-entries`` the library's multiplies are; the other two stacks have this
    block on its chain.  The rule holds a pass by its last fallback row: on the table without the interim row a pass
    of 65 rows or more keeps the gate / up on its chain alone, and the line names that chain."""
    from model_samples import blocks, loop
    from model_samples.qwen_dense import QwenDense, configs

    view = QwenDense.reduced().pass_model()
    facts = blocks.DeviceFacts((10, 0), "stated device", 152, 2**36, 2**36)

    def served(stack, sequences, tokens):
        return loop.served_by(blocks.plan(configs.PROMPT_PROVIDERS, view.regimes, facts, sequences, tokens, stack, model=view))

    every = [block for block in configs.PROMPT_PROVIDERS if block not in ("embedding", "token_choice")]  # the blocks of a pass with a chain, in its order
    assert every[0] == BLOCK and len(every) == 9
    full = view.chunk(1)
    gate_up = "mlp.gate_up"
    for tokens in (*range(2, 67), 128, 1024, full):
        by = served("native", 1, tokens)
        stood_in = [gate_up] if tokens > 64 else []  # the rows of the step end at 64: above them the interim row
        assert by == {"kernels": every, "copies": [], "chains": [], **({"interim": stood_in} if stood_in else {})}, f"a pass of {tokens} rows"
        assert loop.pass_fallbacks(by) == [] and loop.pass_interim(by) == stood_in, f"a pass of {tokens} rows"
        said = f"of a pass a kernel serves {', '.join(every)}" + (f"; of them on an interim row: {gate_up}" if stood_in else "")
        assert loop.pass_blocks_text(by) == said, "every block behind the kernels, the interim row behind them, and no chain named"
    for sequences in (2, 3, 4, 16):  # rows on either side of every row's limit, and the full chunk
        for tokens in (*range(2, 64 // sequences + 3), view.chunk(sequences)):
            assert "output_head.quantize" in loop.pass_fallbacks(served("native", sequences, tokens)), (sequences, tokens)
    for sequences in (1, 4):
        for tokens in (*range(2, 64 // sequences + 3), view.chunk(sequences)):
            on_chains = loop.pass_fallbacks(served("fe-entries", sequences, tokens))
            assert {"mlp.down", "output_head"} <= set(on_chains) and BLOCK not in on_chains, (sequences, tokens)
    for stack in ("fe-cublas", "reference"):
        for tokens in (2, 26, 64, 65, full):
            assert BLOCK in loop.pass_fallbacks(served(stack, 1, tokens)), (stack, tokens)
    # the last fallback row of a pass decides: without the interim row the gate / up's rows end at 64, and one chain is enough
    monkeypatch.setitem(configs.PROMPT_PROVIDERS, gate_up, [*configs._step_rows(gate_up), configs.PROMPT_PROVIDERS[gate_up][-1]])
    assert loop.pass_fallbacks(served("native", 1, 64)) == []
    for tokens in (65, 66, 128, 1024, full):
        by = served("native", 1, tokens)
        assert loop.pass_fallbacks(by) == [gate_up] and loop.pass_interim(by) == [], f"a pass of {tokens} rows: the rows of the step end at 64"
        assert loop.pass_blocks_text(by).endswith(f"; a reference chain serves {gate_up}"), "the chain is named"


def test_a_plan_of_a_pass_declines_an_installation_without_the_entry_and_does_not_fall_to_the_chain(monkeypatch):
    """Where the row serves, the plan of a pass asks the installation for the entry: a cuDNN Frontend without it is a
    ``NotImplementedError`` that names the fix -- a SKIP of the cell, never a pass on the chain below the row -- on each
    of the two GPU classes the row names.  The same plan on a stack or a class whose row is the chain asks nothing of it."""
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.providers import fe
    from model_samples.qwen_dense import QwenDense, configs

    class Older:  # an installed package without the entry
        __version__ = "1.32.3"

        def __getattr__(self, name):
            raise AttributeError(name)

    passes = QwenDense().pass_model()
    monkeypatch.setattr(fe.AddNormQuantDecodeBlock, "_cudnn", lambda self: Older())
    for stack, cc in ((stack, cc) for stack in ("native", "fe-entries") for cc in ((10, 0), (10, 7))):
        with pytest.raises(
            NotImplementedError, match=r"needs nvidia-cudnn-frontend with the add \+ RMSNorm \+ quantise decode step \(>= 1.33.0\); this is 1.32.3"
        ):
            plan(
                configs.PROMPT_PROVIDERS,
                passes.regimes,
                DeviceFacts(cc),
                1,
                1024,
                stack,
                model=passes,
                overrides={"linear_attention.prompt": "torch_ref.gdn_prompt"},
            )
    for stack, cc in (("reference", (10, 0)), ("fe-cublas", (10, 7)), ("native", (10, 1)), ("native", (12, 0))):
        planned = plan(
            configs.PROMPT_PROVIDERS,
            passes.regimes,
            DeviceFacts(cc),
            1,
            1024,
            stack,
            model=passes,
            overrides={"linear_attention.prompt": "torch_ref.gdn_prompt"},
        )
        assert planned.rows[BLOCK].key == CHAIN, (stack, cc)


# ---------------------------------------------------------------------- the call
def test_a_pass_calls_the_entry_at_every_norm_with_all_its_rows():
    """A prompt of 70 tokens for two sequences through one pass of the tiny model: the entry is called once for every norm
    of the pass -- a layer's input norm, the norm in front of its MLP, the final norm --, each call with every row of
    the pass and at its own call site, so in the form the row names there.  The first call starts the residual stream
    (it is handed none); every later call is handed that one stream and updates it in place."""
    calls = []
    with _the_entry_is(calls):
        _, passes = _pair(2, 80)
        plan = passes.pass_plans[passes.pass_chunk]
        assert plan.rows[BLOCK].key == KEY and passes.plan.rows[BLOCK].key == CHAIN, "the row is the pass's; the session's decode step is on its chain here"
        assert [name for name, row in plan.rows.items() if row.band != "same"] == [BLOCK], "the one kernel row of this pass"
        passes.prefill(_prompts(2, 70))
    assert [site for site, _, _ in calls] == TINY_SITES and {rows for _, rows, _ in calls} == {140}
    assert calls[0][2] is None and all(residual is calls[1][2] and residual.shape == (140, 64) for _, _, residual in calls[1:])


def test_the_expected_kernels_of_a_pass_name_the_entry_at_every_norm():
    """``census.expected`` of a pass on the row: every norm of the pass is a call of the entry's one kernel -- an exact
    launch count of one a call --, with the form and the launch facts of its own call site at the rows of the pass.
    The published model makes 129 such calls a pass."""
    from model_samples import census
    from model_samples.qwen_dense import QwenDense

    with _the_entry_is() as stand_in:
        _, passes = _pair(2, 80)
        plan = passes.pass_plans[passes.pass_chunk]
        sites = census.expected(plan, passes.pass_model)
        mine = [site for site in sites if site.block == BLOCK]
        assert [site.site for site in mine] == TINY_SITES and not any(site.wrong for site in sites)
        for site in mine:
            assert [(k.id, k.origin, k.relation, k.launches, k.shape) for k in site.kernels] == [("add_norm_quant", "cuDNN FE", "exact", 1, "entry")]
            assert site.form == tuple(plan.rows[BLOCK].site_form(site.site)) and site.facts.symbols == (SYMBOL,)
            assert site.facts.shape == ((plan.sequences * plan.tokens, 1, 1), (640, 1, 1), 80)
        assert stand_in.kernels == mine[0].kernels
    assert [name for name, _ in QwenDense().pass_model().wiring()].count(BLOCK) == 129


# ---------------------------------------------------------------------- the checks of a pass
def test_the_checks_of_a_pass_with_the_row():
    """``tie_out.prompt_checks`` on a session whose passes run the row.  The seven lines are of a held pass: the entry is
    called at every norm and judged against its twin from the chain's own state, and the CHAIN's result goes on --
    not the twin's, which writes what the form of the site writes (no bf16 rows where the kernel writes none, the
    4-bit codes by the kernel's rule) -- so every byte line is gated against decode steps of the reference stack and
    passes.  ``blocks of a pass`` carries the block's line in the band of the step, with the two bars of a pass behind
    it: the smallest cosine of a row of a bf16 output, gated, and the largest distance of an element, printed."""
    from model_samples import tie_out

    calls = []
    with _the_entry_is(calls):
        decode, passes = _pair(2, 140)
        prompts = _prompts(2, 128, seed=5)
        checks = tie_out.prompt_checks(passes, decode, prompts)
        assert len(calls) == 2 * len(TINY_SITES), "the held pass and the pass as the run makes it: one call a norm each"
        verdicts = _verdicts(checks)
        assert checks.ok and checks.judged == 7 and (checks.kernels, checks.unobserved) == ("", ""), checks.text()
        assert list(verdicts) == ["parts", "position", *BYTE_LINES, "blocks of a pass", "hand-over"]
        assert set(verdicts.values()) == {"PASS"} and all("byte-identical    PASS" in _line(checks, name) for name in BYTE_LINES)
        on_rows = [name for name, row in passes.pass_plans[passes.pass_chunk].rows.items() if row.band != "same"]  # the kernel rows of the plan of the pass
        count = f"{len(on_rows)} of {len(on_rows)} kernel row{'s' if len(on_rows) != 1 else ''}"  # every one of them inside its band, and no other count
        assert BLOCK in on_rows and _line(checks, "blocks of a pass").startswith(f"  blocks of a pass  {count} of the passes inside their bands ")
        judged = _judged(checks)
        assert len(judged) == 1 and judged[0].split()[1:3] == [str(len(TINY_SITES)), "calls"] and judged[0].endswith(f"[band: {BAND}]  PASS"), judged
        bars = judged[0].split("; of a pass: ", 1)[1]
        assert bars.startswith("the cosine of a row of a bf16 output >= ") and "(gated above 0.999), the largest distance of an element " in bars
        assert " beyond 0.02 (printed, not gated)" in bars and float(bars.split(">= ", 1)[1].split(" ", 1)[0]) > 0.9999
        assert f"    band {BAND}: {tie_out.BANDS[BAND]}" in checks.lines
        assert (passes.state.position, decode.state.position, passes.pass_tap) == (0, 0, None), "both sessions reset, the hook taken off"


def test_a_held_pass_goes_on_with_the_chain_where_the_twin_returns_other_bytes():
    """The hook of a held pass, called as a pass calls it.  The twin of the entry is written at the kernel's rounding points
    and returns other things than the chain: at a site whose form writes no bf16 rows it returns none.  A pass held on
    reference chains goes on with what the CHAIN returns from the same state -- its bf16 rows and its codes, byte for
    byte, and the residual stream the chain left -- while the entry's own result is judged against the twin.  With
    the provider's results forced, the entry's own result and state go on."""
    from model_samples import tie_out
    from model_samples.providers import torch_ref

    with _the_entry_is():
        _, passes = _pair(2, 80)
        plan = passes.pass_plans[passes.pass_chunk]
        block, chain = plan[BLOCK], passes.reference_pass_plan(plan.tokens)[BLOCK]
        assert type(chain) is torch_ref.AddNormQuantize and type(block.twin(chain)) is torch_ref.AddNormQuantizeBracket
        # which twin's result a held pass goes on with: the recurrence's returns the chain's bytes and says so, this one does not
        assert torch_ref.GdnPromptRecurrence.returns_chain is True and not hasattr(torch_ref.AddNormQuantizeBracket, "returns_chain")
        assert torch_ref.AttentionPromptStages.returns_chain is True, "the staged twin of an attention layer returns the chain's bytes too, and says so"
        generator = torch.Generator().manual_seed(3)
        branch = torch.randn((140, 64), generator=generator).to(torch.bfloat16)
        stream = torch.randn((140, 64), generator=generator).to(torch.bfloat16)
        layer = passes.weights.layers[1]  # the attention layer: its input norm writes no bf16 rows, the norm of its MLP 4-bit codes alone
        passes._running = plan
        try:
            for forced in ("reference", "provider"):
                tap = tie_out.PassTap(passes, passes.reference_pass_plan, forced)
                for site, norm, quant in ((FA, layer.input_norm, layer.in_quant), ("mlp", layer.post_norm, layer.mlp_quant)):
                    mine, theirs, own = stream.clone(), stream.clone(), stream.clone()
                    out = tap(BLOCK, 1, block, (branch, mine, norm, quant, site))
                    want, kernel = chain(branch, theirs, norm, quant, site), block(branch, own, norm, quant, site)
                    if forced == "reference":
                        assert out[1] is not None and torch.equal(out[1], want[1]), "the chain's bf16 rows: the twin of this site returns none"
                        assert torch.equal(out[0].codes, want[0].codes) and torch.equal(mine, theirs), site
                    else:
                        assert out[1] is None and torch.equal(out[0].codes, kernel[0].codes) and torch.equal(mine, own), site
                stats = tap.stats[BLOCK]
                assert stats.calls == 2 and stats.ok and stats.row_outputs == 2, stats.line()
        finally:
            passes._running = None


@contextlib.contextmanager
def _brackets_watched(monkeypatch):
    """Inside: Python's collection of reference cycles is off, so a tensor that a cycle keeps stays alive and is counted.
    -> ``(made, alive)``: ``made`` gets, per bracket the twin of the entry forms, weak references to its three
    tensors; ``alive()`` is how many of them still exist."""
    from model_samples.providers import torch_ref

    formed, made = torch_ref.norm_bracket, []

    def watched(*operands):
        result = formed(*operands)
        made.append(tuple(weakref.ref(tensor) for tensor in result[1:]))
        return result

    monkeypatch.setattr(torch_ref, "norm_bracket", watched)
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield made, lambda: sum(tensor() is not None for bracket in made for tensor in bracket)
    finally:
        if collecting:
            gc.enable()


def _one_call(passes, tokens):
    """``(plan, block, twin, operands)`` of one call of the norm at the input of the attention layer, with the rows of a
    pass of ``tokens`` tokens per sequence: what a hook is handed."""
    plan = passes.pass_plan(tokens)
    block = plan[BLOCK]
    generator = torch.Generator().manual_seed(3)
    branch, stream = (torch.randn((plan.sequences * tokens, 64), generator=generator).to(torch.bfloat16) for _ in range(2))
    layer = passes.weights.layers[1]
    return plan, block, block.twin(passes.reference_pass_plan(tokens)[BLOCK]), (branch, stream, layer.input_norm, layer.in_quant, FA)


@pytest.mark.parametrize("forced", ["provider", "reference"])
def test_a_judged_call_leaves_no_bracket_of_the_norm_allocated(forced, monkeypatch):
    """The twin of the entry keeps, of a call, the bracket its band is judged with: three tensors with the rows of the
    call, two in bf16 and one in fp64.  The twin is kept by the adapter, the adapter by the plan of its pass size and
    the plan by the session, so a bracket that outlived its comparison would stay allocated for the session's life,
    once for every pass size a prompt was fed in.  A prompt fed under the hook of a pass in two calls, 64 tokens per
    sequence and 6 more: behind either pass no tensor of a bracket its calls formed is alive, while the session, the
    plans of both sizes, their adapters and their twins are -- in a pass that goes on with the provider's results, as
    the checks of a run feed it, and in one held on the chain's.  The hook of a step drops the bracket of its call the
    same way.  The twin stays the one its adapter keeps.  Held by weak references to the tensors the twin formed."""
    from model_samples import tie_out
    from model_samples.providers import torch_ref

    with _brackets_watched(monkeypatch) as (made, alive), _the_entry_is():
        _, passes = _pair(2, 80)
        prompts = _prompts(2, 70)
        tap = tie_out.PassTap(passes, passes.reference_pass_plan, forced)
        passes.pass_tap = tap
        try:
            passes.prefill([prompt[:64] for prompt in prompts])
            assert len(made) == len(TINY_SITES) and all(len(bracket) == 3 for bracket in made), "one bracket a norm of the pass"
            assert alive() == 0, f"behind a pass of 64 tokens per sequence {alive()} of {3 * len(made)} tensors of its brackets are alive"
            passes.prefill([prompt[64:] for prompt in prompts])
            assert len(made) == 2 * len(TINY_SITES)
            assert alive() == 0, f"behind the pass of the second size {alive()} of {3 * len(made)} tensors of the brackets of both are alive"
        finally:
            passes.pass_tap = None
        assert list(passes.prompt_record.parts) == [(0, 64), (64, 6)] and {64, 6} <= set(passes.pass_plans), "two pass sizes, a plan each"
        stats = tap.stats[BLOCK]
        assert stats.calls == 2 * len(TINY_SITES) and stats.ok and stats.row_outputs > 0, stats.line()
        plans = [passes.pass_plans[tokens] for tokens in (64, 6)]
        twins = [plan[BLOCK].twin(passes.reference_pass_plan(plan.tokens)[BLOCK]) for plan in plans]
        assert plans[0][BLOCK] is not plans[1][BLOCK] and twins[0] is not twins[1], "an adapter and a twin per pass size"
        assert all(type(twin) is torch_ref.AddNormQuantizeBracket and twin.bracket is None for twin in twins)
        assert all(twin.outputs and twin.forms for twin in twins), "the twins that were called: each still the one its adapter keeps"
        # the hook of a step, called as a step calls it, with the adapter and the twin of the first size
        plan, block, twin, operands = _one_call(passes, 64)
        assert twin is twins[0]
        step = tie_out.BlockTap(plan, passes.reference_pass_plan(plan.tokens))
        step(BLOCK, 1, block, operands)
        judged = step.stats[BLOCK]
        assert (judged.calls, judged.batch_calls) == (1, 1) and judged.ok, judged.line()
        assert len(made) == 2 * len(TINY_SITES) + 1 and twin.bracket is None
        assert alive() == 0, f"behind a judged call of a step {alive()} tensors of its bracket are alive"


def test_a_comparison_that_raises_leaves_no_bracket_of_the_norm_allocated(monkeypatch):
    """A comparison that ends in an exception keeps no bracket either: the hook of a pass and the hook of a step drop
    what the twin kept of the call on their way out.  The judge is replaced by one that raises, behind the twin's
    call; once the exception is gone, the twin holds no bracket and no tensor of the one it formed is alive."""
    from model_samples import tie_out

    def refused(*operands):
        raise RuntimeError("a judge that raises")

    monkeypatch.setattr(tie_out.BlockTap, "_judge", staticmethod(refused))
    with _brackets_watched(monkeypatch) as (made, alive), _the_entry_is():
        _, passes = _pair(2, 80)
        plan, block, twin, operands = _one_call(passes, 64)
        hooks = {"a pass": tie_out.PassTap(passes, passes.reference_pass_plan, "provider"), "a step": tie_out.BlockTap(plan, passes.reference_pass_plan(64))}
        passes._running = plan
        try:
            for count, (of, hook) in enumerate(hooks.items(), 1):
                with pytest.raises(RuntimeError, match="a judge that raises"):
                    hook(BLOCK, 1, block, operands)
                assert len(made) == count, f"the hook of {of}: the twin was called in front of the judge"
                assert twin.bracket is None, f"the hook of {of}: the twin holds the bracket of a comparison that raised"
                assert alive() == 0, f"the hook of {of}: {alive()} tensors of the bracket are alive behind a comparison that raised"
        finally:
            passes._running = None


DEFECTS = {
    # name -> (the defect of the entry, what the block's line then says)
    "a bf16 row of another row": (lambda site, q, normed, residual: normed.copy_(torch.roll(normed, 1, 0)) if normed is not None else None, "outside"),
    "the residual stream one element off": (lambda site, q, normed, residual: residual[0, 0].add_(1.0), "residual stream DIFFERENT"),
    "a code of no value near the normed one": (lambda site, q, normed, residual: q.codes[0, 0].fill_(0x7E) if site == FA else None, "outside"),
}


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_a_defect_of_the_entry_fails_its_line_of_a_pass(defect):
    """One defect per thing the band gates, planted in the stand-in: the bf16 rows of another row of the pass, the residual
    stream one element off, a code that is of no bf16 value near the normed one.  Each fails the block's line and
    the checks; the byte lines stay ``PASS`` -- the held pass goes on with the chain's result, so a wrong kernel
    cannot hide behind them, nor fail them."""
    from model_samples import tie_out

    spoil, _ = DEFECTS[defect]
    with _the_entry_is(spoil=spoil):
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    verdicts = _verdicts(checks)
    judged = _judged(checks)
    assert not checks.ok and verdicts["blocks of a pass"] == "FAIL" and [verdicts[name] for name in BYTE_LINES] == ["PASS"] * 5, checks.text()
    assert len(judged) == 1 and judged[0].endswith(f"[band: {BAND}]  FAIL"), judged


def test_the_bars_of_a_row_wise_block_of_a_pass():
    """``tie_out._judge_rows``: of every bf16 output of a call, row by row against the twin.  The cosine is gated above
    ``BLOCK_COSINE``: a row turned by more fails, a row turned by less passes; a row that is the twin's byte for byte
    is at 1 -- a row of zeros included --; a cosine that is not a number fails.  The distance of an element is printed
    with the count beyond ``BLOCK_ABSOLUTE`` and gates nothing.  An output that is not bf16 -- codes, scales -- and a
    pair of other shapes are not rows of this bar.  The bars are those of a pass: the band names them, the decode
    step's check of the same band prints none."""
    from model_samples import tie_out

    assert (tie_out.BLOCK_COSINE, tie_out.BLOCK_ABSOLUTE) == (0.999, 2e-2) and BAND in tie_out.ROW_WISE_BANDS
    generator = torch.Generator().manual_seed(11)
    ref = torch.randn((6, 64), generator=generator).to(torch.bfloat16)
    ref[2] = 0
    codes = torch.zeros((6, 64), dtype=torch.uint8)

    def judged(out, other=ref):
        stats = tie_out.BlockStats(BAND)
        stats.calls = 1
        tie_out._judge_rows(stats, (codes, out), (codes + 1, other))
        return stats

    same = judged(ref.clone())
    assert same.ok and (same.row_outputs, same.row_cosine, same.row_distance, same.row_beyond) == (1, 1.0, 0.0, 0), "the codes are not rows of this bar"
    assert (
        "; of a pass: the cosine of a row of a bf16 output >= 1.000000000 (gated above 0.999), the largest distance of an element 0, 0 beyond 0.02"
        in same.line()
    )
    assert "of a pass" not in tie_out.BlockStats(BAND).line(), "a call of a decode step: no bar of a pass"

    def turned(by):  # row 1 turned by an angle of cosine ``by`` inside the plane of rows 1 and 4
        a, b = ref[1].double(), ref[4].double()
        b = b - (a @ b) / (a @ a) * a
        out = ref.clone()
        out[1] = (by * a + (1.0 - by * by) ** 0.5 * (a.norm() / b.norm()) * b).to(torch.bfloat16)
        return out

    inside, beyond = judged(turned(0.9997)), judged(turned(0.997))
    assert inside.ok and 0.999 < inside.row_cosine < 0.99985 and inside.row_distance > 0, inside.line()
    assert inside.row_beyond > 0, "elements more than 0.02 apart are counted and gate nothing"
    assert not beyond.ok and 0.99 < beyond.row_cosine < 0.999, beyond.line()
    nan = ref.clone()
    nan[3, 0] = float("inf")
    assert not judged(nan).ok and judged(nan).row_cosine != judged(nan).row_cosine
    kept = judged(nan)
    tie_out._judge_rows(kept, (ref.clone(),), (ref,))
    assert not kept.ok and math.isnan(kept.row_cosine) and kept.row_outputs == 2, "a later call that holds does not print over a cosine that was not a number"
    both = tie_out.BlockStats(BAND)
    tie_out._judge_rows(both, (nan, ref.clone()), (ref, ref))
    assert not both.ok and math.isnan(both.row_cosine), "two bf16 outputs of one call: the second, which holds, does not pass the first, which is not a number"
    zero = ref.clone()
    zero[2, 5] = 1.0  # against a row of zeros there is no angle: not a number, and the bar fails
    assert not judged(zero).ok
    assert judged(ref[:, :32].clone()).row_outputs == 0 and judged(ref.float(), ref.float()).row_outputs == 0
    failed = tie_out.BlockStats(BAND)
    failed.ok = False
    tie_out._judge_rows(failed, (ref.clone(),), (ref,))
    assert not failed.ok, "a bar that holds does not repair a band that failed"


# ---------------------------------------------------------------------- two pass sizes
def test_two_pass_sizes_with_the_row_are_both_held_under_the_hook():
    """``tie_out.pass_size_checks`` between passes of 256 and of 64 rows that both run the row: either side is held under
    the hook, so its seven lines are gated bytes of passes that go on with the chain's results, and the row is judged
    on its own line at either size -- one call a norm of every part.  The hand-over line holds the larger passes as
    the run makes them, the row's own results going on."""
    from model_samples import Session, TextIO, tie_out

    with _the_entry_is():
        model = _tiny_model()
        text = TextIO.synthetic(model.geometry.vocab)
        common = dict(sequences=1, stack="reference", device="cpu", capacity=210)
        decode = Session(model, text, **common)
        larger, smaller = (_routed()(model, text, share=decode, prefill=ROUTE, pass_rows=size, **common) for size in (256, 64))
        decode.plan_table([larger, smaller])
        for session in (decode, larger, smaller):
            session.load()
        checks = tie_out.pass_size_checks(larger, smaller, _prompts(1, 200))
    verdicts = _verdicts(checks)
    assert checks.ok and checks.judged == 7 and set(verdicts.values()) == {"PASS"}, checks.text()
    assert all("byte-identical    PASS" in _line(checks, name) for name in BYTE_LINES)
    judged = _judged(checks)
    parts = {256: 1, 64: 4}  # 200 tokens: one part of the larger side, 3 x 64 + 8 of the smaller
    assert [line.split()[1:3] for line in judged] == [[str(len(TINY_SITES) * count), "calls"] for count in parts.values()], judged
    assert all(line.endswith(f"[band: {BAND}]  PASS") for line in judged) and "the kernel rows' own results going on" in _line(checks, "hand-over")
