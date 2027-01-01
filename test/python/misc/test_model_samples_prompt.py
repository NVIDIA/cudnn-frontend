# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the prompt pass of the model sample (``samples/models``): a prompt fed in passes -- a chunk of every
sequence at once -- instead of one decode step per token (``Session(prefill="prompt-pass")``).

On the reference stack, and on the host, every block of a pass is a reference chain, so the gate of these tests is
exact: a pass leaves on the state, byte for byte, what its tokens leave as decode steps.  (The kernel row of a pass --
the recurrence of a linear-attention layer on cuDNN Frontend's operation -- has its own host tests in
``test_model_samples_prompt_op.py``.)

* the reference chains a pass calls at ``sequences x C`` rows give a row the bytes it has in a call of its own;
* the parts a prompt is fed in (``loop.prompt_chunks``), the plan of a pass with its table and its two provider keys,
  the calls of a pass at the published depth;
* the two blocks a pass has and a step has not are decode steps token by token;
* a prompt fed in passes against the same prompt fed through decode steps: the recurrent states, the history, the
  attention caches, the position, the final-norm rows, the first new token and the decode steps behind it, for prompts
  around a page of the attention cache, at a pass of 1,024 rows, in several parts and in two ``prefill`` calls, on a
  plain and on a paged cache;
* the lines of that comparison (``tie_out.prompt_checks``), and a wrong loop for each: it fails its own line and no
  other;
* the checks of a run and its traced pass feed the prompt again by the route it was fed by;
* what the route refuses, by name and in front of the first call; the table, the memory arithmetic and the first-token
  line of a session with a pass.

No GPU, no weights on disk, no profiler."""

import contextlib
import dataclasses
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
PAGE = 64  # positions of a page of a paged attention cache
ROUTE = "prompt-pass"
GATED_ROWS = 1024  # the rows of a pass at most in the cells of this module: up to them a pass is held to the decode steps of its tokens


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path and every ``model_samples`` module leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
        del sys.modules[name]


def _tiny_model(kinds=(LA, FA, LA), cls=None):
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
    return (QwenDense if cls is None else cls)(geometry, reductions=("tiny geometry",))


@contextlib.contextmanager
def _a_block_asks_for_a_page(page=PAGE, key="torch_ref.attention_prepare"):
    """Inside: a plan that is resolved serves the block of ``key`` with a stand-in that runs the reference chain under another
    type, asks for an attention cache in pages of ``page`` positions and says that it reads the state's page table and
    lengths -- what the adapter of a kernel on a paged pool states.  A session whose plan has it builds a paged state
    with its tables."""
    from model_samples import providers

    registry = providers.factories
    served = registry()[key]

    class AsksForAPage(served):
        cache_page = page
        attended_tables = True

    providers.factories = lambda: dict(registry(), **{key: AsksForAPage})
    try:
        yield AsksForAPage
    finally:
        providers.factories = registry


def _on_provider_rows(session):
    """The decode step of ``session`` -- not yet planned -- on provider rows: a plan of the model's table for a stated device
    whose providers are stand-ins that run the reference's own arithmetic under another type.  Its plan names kernels and
    a library over copies, with their bands; its bytes are the reference chain's on any host."""
    from model_samples import blocks
    from model_samples.providers import factories, torch_ref

    class Step(torch_ref.GdnDecodeStep):
        pass

    class Multiply(torch_ref.Linear):
        def __call__(self, qx, weight, site=""):  # the in-projection is handed its call site; a multiply over a copy ignores it
            return super().__call__(qx, weight)

    class GateUp(torch_ref.GateUp):
        pass

    stand_ins = {"fe.gdn_decode_fused": Step, "cublas.bf16_dequantized": Multiply, "cublas.bf16_dequantized+torch_ref.silu_mul_quantize": GateUp}
    model = session.model
    facts = blocks.DeviceFacts((10, 0), "stated device", 148, 0, 0)
    options = {"reference_precision": session.reference_precision, "device": "cpu"}
    session.plan = blocks.plan(
        model.provider_table, model.regimes, facts, session.sequences, model=model, options=options, factories=dict(factories(), **stand_ins)
    )


#: overrides that put every block of a decode step of a provider stack on its reference row
REFERENCE_ROWS = (
    "projection.fp8.in=torch_ref.linear",
    "linear_attention.step=torch_ref.gdn_decode_step",
    "projection.fp8.out=torch_ref.linear",
    "mlp.gate_up=torch_ref.linear+torch_ref.silu_mul_quantize",
    "mlp.down=torch_ref.linear",
    "output_head=torch_ref.linear",
)


def _pair(sequences, capacity, paged=False, model=None, decode_keeps=None, decode_more=None, kernels=None, **more):
    """Two sessions of the tiny model on one load, the reference stack on the CPU: one feeds its prompt through decode
    steps, the other in prompt passes.  ``paged``: the attention cache of the second is paged, with its tables (the
    preparation of its decode step asks for pages); the first one's stays plain -- with ``"decode"`` the first one's
    is paged and the second one's stays plain.  ``decode_keeps``: the steps the first one records (default: every
    step).  ``decode_more`` / ``more``: further arguments of the first / the second (another stack, overrides, another
    capacity).  ``kernels``: ``"decode"`` or ``"passes"``, the session whose decode step is put on provider rows
    (``_on_provider_rows``).  The second feeds in passes of ``GATED_ROWS`` rows at most unless ``more`` names another
    ``pass_rows``.  -> ``(decode, passes)``, loaded."""
    from model_samples import Session, TextIO

    more.setdefault("pass_rows", GATED_ROWS)
    model = _tiny_model() if model is None else model
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity)
    decode = Session(model, text, record_steps=decode_keeps, **{**common, **(decode_more or {})})
    passes = Session(model, text, share=decode, prefill=ROUTE, **{**common, **more})
    if kernels is not None:
        _on_provider_rows({"decode": decode, "passes": passes}[kernels])
    if paged:
        with _a_block_asks_for_a_page():
            (decode if paged == "decode" else passes).resolve()
    decode.plan_table([passes])
    decode.load()
    passes.load()
    return decode, passes


def _prompts(sequences, tokens, seed=1, vocab=272):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (tokens,), generator=generator) for _ in range(sequences)]


def _bits(tensor):
    return tensor.contiguous().view(torch.uint8)


def _same(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _line(checks, name):
    """The line ``name`` of a comparison; nothing where it prints none."""
    return next((line for line in checks.lines if line.startswith(f"  {name} ")), "")


def _is_chain(block) -> bool:
    """Whether the block ``block`` of a pass is a reference chain: every one but the two plain PyTorch calls."""
    return block not in ("embedding", "token_choice")


def _verdicts(checks):
    """Line name -> the verdict the line ends in, for every line of a comparison behind its first."""
    return {line[2:20].strip(): line.rsplit("    ", 1)[-1] for line in checks.lines[1:] if line.startswith("  ") and not line.startswith("    ")}


# ---------------------------------------------------------------------- what a pass stands on: a row's bytes
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_row_of_a_reference_chain_does_not_depend_on_the_rows_beside_it():
    """A pass calls the row-wise reference chains at ``sequences x C`` rows where a decode step calls them at ``sequences``.
    Each chain, called once at 1,024 rows and again on single rows, on 64 rows off a border and on the rows a decode
    step of 16 and of 3 sequences would hold, hands back the same bytes for a row -- every tensor of it, the scales of
    an operand that is quantised per row included.  A chain that does read the rows beside a row (it subtracts the
    mean of its call) comes out as differing: the comparison sees such a dependence."""
    from model_samples.providers import ROW_QUANT, Quant, torch_ref
    from model_samples.weights import dequantize, quantize_fp8, quantize_nvfp4

    rows, hidden, qkvz, out, mlp, vocab = 1024, 64, 144, 48, 96, 272
    generator = torch.Generator().manual_seed(7)
    acc, eps = torch.float64, 1.0e-6

    def draw(*shape, scale=1.0):
        return (torch.randn(*shape, generator=generator) * scale).to(torch.bfloat16)

    def weight(height, width, fmt):
        raw = draw(height, width, scale=width**-0.5)
        return dequantize(quantize_fp8(raw, 0.01) if fmt == "fp8" else quantize_nvfp4(raw, 0.01))

    def leaves(made):
        if isinstance(made, torch.Tensor):
            return [made]
        if isinstance(made, (tuple, list)):
            return [leaf for each in made for leaf in leaves(each)]
        if dataclasses.is_dataclass(made):
            return [leaf for field in dataclasses.fields(made) for leaf in leaves(getattr(made, field.name))]
        return []

    def of(operand, index):
        if isinstance(operand, torch.Tensor) and operand.dim() and operand.shape[0] == rows:
            return operand.index_select(0, index)
        if dataclasses.is_dataclass(operand) and not hasattr(operand, "bf16"):
            return dataclasses.replace(operand, **{f.name: of(getattr(operand, f.name), index) for f in dataclasses.fields(operand)})
        return operand

    pieces = [[0], [63], [64], [1023], list(range(37, 101))]
    pieces += [[i * 64 + token for i in range(16)] for token in (0, 63)] + [[i * 341 + 340 for i in range(3)]]

    def differs(chain, *operands):
        whole, count = leaves(chain(*operands)), 0
        for numbers in pieces:
            index = torch.tensor(numbers)
            part = leaves(chain(*(of(operand, index) for operand in operands)))
            assert len(part) == len(whole)
            for mine, theirs in zip(part, whole):
                want = theirs.index_select(0, index) if theirs.dim() and theirs.shape[0] == rows else theirs
                count += not _same(mine, want)
        return count

    branch, residual, norm = draw(rows, hidden), draw(rows, hidden), draw(hidden, scale=0.1)
    for quant in (Quant("fp8", 0.05), Quant("nvfp4", 0.05), ROW_QUANT, None):
        for stream in (residual, None):
            assert not differs(lambda b, r, q=quant: torch_ref.add_norm_quantize(b, r, norm, q, eps, acc), branch, stream), quant
    normed = torch_ref.rms_norm(branch.float(), norm, eps, acc)
    q8, q4 = torch_ref.quantize(normed, Quant("fp8", 0.05)), torch_ref.quantize(normed, Quant("nvfp4", 0.05))
    assert not differs(lambda r: torch_ref.quantize(r, Quant("nvfp4", 0.05)), normed)
    w_in, w_gate_up, w_down = weight(qkvz, hidden, "fp8"), weight(2 * mlp, hidden, "nvfp4"), weight(hidden, mlp, "nvfp4")
    w_out, w_head = weight(hidden, out, "fp8"), weight(vocab, hidden, "nvfp4")
    assert not differs(lambda q: torch_ref.linear(q, w_in, acc), q8), "the in-projection"
    assert not differs(lambda q: torch_ref.linear(q, w_in, acc), torch_ref.quantize(normed, ROW_QUANT)), "an operand with a scale per row"
    gate_up = lambda q: torch_ref.silu_mul_quantize(torch_ref.linear(q, w_gate_up, acc), Quant("nvfp4", 0.05))  # noqa: E731
    assert not differs(gate_up, q4), "the MLP's gate and up"
    assert not differs(lambda q: torch_ref.linear(q, w_down, acc), gate_up(q4)), "the MLP's down"
    attended, gate = draw(rows, out), draw(rows, out)
    assert not differs(lambda o, g: torch_ref.gate_quantize(o, g, Quant("fp8", 0.05)), attended, gate), "the gate"
    assert not differs(lambda q: torch_ref.linear(q, w_out, acc), torch_ref.gate_quantize(attended, gate, Quant("fp8", 0.05))), "the out-projection"
    assert not differs(lambda q: torch_ref.linear(q, w_head, acc), q4), "the output head"
    # the head of a pass reads the last row of every sequence, a strided view: the bytes of the rows copied side by side
    view = normed.unflatten(0, (16, 64))[:, -1]
    strided = leaves(torch_ref.linear(torch_ref.quantize(view, Quant("nvfp4", 0.05)), w_head, acc))
    copied = leaves(torch_ref.linear(torch_ref.quantize(view.contiguous(), Quant("nvfp4", 0.05)), w_head, acc))
    assert not view.is_contiguous() and all(_same(a, b) for a, b in zip(strided, copied))
    assert differs(lambda r: (r.float() - r.float().mean()).to(torch.bfloat16), branch), "the control: this chain reads the rows beside a row"


# ---------------------------------------------------------------------- the parts of a prompt
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_chunks_of_a_prompt():
    """``loop.prompt_chunks``: the parts a ``prefill`` call is fed in, ``(position, tokens)`` in order.  A full chunk is whole
    pages of the attention cache at 8,192 rows a pass at most (``PromptPass.chunk``): 8,192 tokens at one sequence, 2,048
    at four, 512 at sixteen, 64 at 128, none above -- and by the same rule at the rows of a session that feeds in smaller
    passes (1,024: 1,024 tokens at one sequence, 64 at sixteen).  A call that starts on a page border is full chunks and then the rest; one
    that starts off a border -- the second call of a prompt -- first runs to the next border, or to its own end, so
    every border behind that part is one the same prompt has in one call.  A part of one token is a decode step, and
    the text of the parts says so."""
    from model_samples import loop
    from model_samples.qwen_dense import configs

    chunk = _tiny_model().pass_model().chunk
    assert (configs.PASS_ROWS, configs.ATTENTION_PAGE) == (8192, PAGE)
    assert [chunk(n) for n in (1, 2, 3, 4, 5, 8, 15, 16, 17, 64, 128, 129)] == [8192, 4096, 2688, 2048, 1600, 1024, 512, 512, 448, 128, 64, 0]
    assert all(chunk(n) % PAGE == 0 and n * chunk(n) <= 8192 for n in range(1, 140))
    chunk = _tiny_model().pass_model(GATED_ROWS).chunk  # of a session that feeds in smaller passes
    assert [chunk(n) for n in (1, 2, 3, 4, 5, 8, 15, 16, 17, 64)] == [1024, 512, 320, 256, 192, 128, 64, 64, 0, 0]
    assert all(chunk(n) % PAGE == 0 and n * chunk(n) <= 1024 for n in range(1, 40))
    cut = loop.prompt_chunks
    assert cut(0, 1, 1024, PAGE) == [(0, 1)] and cut(0, 2, 1024, PAGE) == [(0, 2)] and cut(0, 1024, 1024, PAGE) == [(0, 1024)]
    assert cut(0, 1025, 1024, PAGE) == [(0, 1024), (1024, 1)] and cut(0, 2051, 1024, PAGE) == [(0, 1024), (1024, 1024), (2048, 3)]
    assert cut(0, 128, 64, PAGE) == [(0, 64), (64, 64)] and cut(0, 192, 64, PAGE) == [(0, 64), (64, 64), (128, 64)]
    assert cut(0, 130, 64, PAGE) == [(0, 64), (64, 64), (128, 2)] and cut(0, 0, 64, PAGE) == []
    # a call that starts off a border: to the next border first, or to its own end
    assert cut(30, 98, 512, PAGE) == [(30, 34), (64, 64)] and cut(30, 20, 512, PAGE) == [(30, 20)] and cut(30, 34, 512, PAGE) == [(30, 34)]
    assert cut(63, 2, 64, PAGE) == [(63, 1), (64, 1)] and cut(64, 70, 64, PAGE) == [(64, 64), (128, 6)]
    assert cut(100, 1100, 1024, PAGE) == [(100, 28), (128, 1024), (1152, 48)]
    for position, tokens, size in ((0, 777, 256), (5, 777, 256), (64, 1, 64), (191, 300, 128)):
        parts = cut(position, tokens, size, PAGE)
        assert parts[0][0] == position and sum(count for _, count in parts) == tokens
        assert all(a + count == b for (a, count), (b, _) in zip(parts, parts[1:])), "contiguous, in order"
        assert all(start % PAGE == 0 for start, _ in parts[1:]) and all(0 < count <= size for _, count in parts)
    text = loop.parts_text
    assert text([(0, 5)]) == "5 tokens" and text([(0, 1024), (1024, 1)]) == "1,024 tokens + 1 decode step"
    assert text([(0, 1024), (1024, 1024), (2048, 3)]) == "2 x 1,024 + 3 tokens" and text([(0, 1)]) == "1 decode step"
    assert text([(0, 30), (30, 34), (64, 64)]) == "30 + 34 + 64 tokens" and text([(63, 1), (64, 1)]) == "2 decode steps"
    assert loop.PREFILL_ROUTES == ("decode-step", ROUTE) and loop.PROMPT_PASS == ROUTE


# ---------------------------------------------------------------------- the step's kernel rows as rows of a pass
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_kernel_rows_of_a_step_as_rows_of_a_pass():
    """How a kernel row of a pass is written from the decode step's table (``configs._step_rows``): the step's row in
    every field but the ones a pass states for itself -- the GPU classes of a pass's kernel rows, each by its name
    (``configs.PASS_KERNEL_CLASSES``: compute capability 10.0 and 10.7), every pass, no record and no
    batch-invariance gate of the step -- and no fallback row of the step.  Every row keeps its own range of rows: the
    rows of the gate / up entry stay one per token tile, a part is the row's of its tile, and behind the last tile, on
    another GPU class and in the two reference stacks it is the chain's.  A last row count other than the step's is
    asked for by name and refused where a block has several kernel rows, as is a row left without a row count.  One
    row more behind the step's rows -- the last of them once more, for the row counts above its own -- is asked for
    by name too (``beyond``), and refused where it would start inside the step's rows."""
    from model_samples.blocks import DeviceFacts, select_row
    from model_samples.qwen_dense import QwenDense, configs

    step, most = configs.PROVIDERS, configs.PASS_ROWS
    named = ("cc10.0", "cc10.7")  # each class by its name: no row of a pass names cc10.x
    head = dict(first=1, tokens=(1, None))  # the head of a pass is called on one row per sequence
    asked = {
        "add_norm_quantize": dict(last=most),
        "projection.fp8.in": dict(keep=lambda row: row.rows[1] < configs.GRAPH_IN_FIRST),  # the step's row of 33 to 64 sequences is no row of a pass
        "projection.fp8.out": dict(keep=lambda row: row.key == "flashinfer.bmm_fp8"),
        "mlp.gate_up": {},
        "mlp.down": {},
        "output_head.quantize": dict(head, sequences=(1, 1)),
        "output_head": head,
    }
    for block, how in asked.items():
        rows = configs._step_rows(block, **how)
        kernels = [row for row in step[block] if not row.fallback and how.get("keep", lambda row: True)(row)]
        assert rows and len(rows) == len(kernels), block
        for row, of_step in zip(rows, kernels):
            # the step's row in key, stack, band, form, call sites and widths, and in whether a test of this repository runs it
            stated = {name: getattr(of_step, name) for name in ("classes", "sequences", "tokens", "rows", "serves", "measured", "batch_invariant")}
            assert dataclasses.replace(row, **stated) == of_step, block
            assert (row.classes, row.sequences, row.tokens) == (named, how.get("sequences", (1, None)), how.get("tokens", (2, None))), block
            assert (row.measured, row.batch_invariant, row.fallback) == ((), (), ""), block
            assert row.rows == (max(how.get("first", 2), of_step.rows[0]), min(how.get("last") or of_step.rows[1] or most, most)), block
            assert row.serves.startswith(f"rows {row.rows[0]:,}-{row.rows[1]:,}"), block

    # one kernel row and a last row count of its own: every row count of a pass
    (norm,) = configs._step_rows("add_norm_quantize", last=most)
    assert norm.rows == (2, most) and norm.serves == f"rows 2-{most:,}" and norm.sites == configs.NORM_FORMS
    assert norm.serves_run(1, most) and norm.serves_run(4, most // 4) and not norm.serves_run(1, most + 1)
    # one row per token tile, each in its own range: no row count is two rows'
    tiles = configs._step_rows("mlp.gate_up")
    assert [(row.rows, dict(row.form)["TOKEN_TILE"]) for row in tiles] == [((max(2, low), high), tile) for low, high, tile in configs.GATE_UP_TILES]
    assert all(row.rows[1] + 1 == behind.rows[0] for row, behind in zip(tiles, tiles[1:]))
    widest = tiles[-1].rows[1]
    assert [row.serves for row in tiles] == [f"rows {row.rows[0]}-{row.rows[1]} of 2-{widest}" for row in tiles]
    # one sequence alone: the row says so, and holds no other count
    (quantise,) = configs._step_rows("output_head.quantize", **asked["output_head.quantize"])
    assert quantise.rows == step["output_head.quantize"][0].rows and quantise.serves.endswith(", sequences 1")
    assert quantise.serves_run(1, 1) and not quantise.serves_run(2, 1)

    # the rows above the block's chain, as a table of a pass holds them: which row a part is
    passes = QwenDense().pass_model()
    chain = configs.PROMPT_PROVIDERS["mlp.gate_up"][-1]

    def selected(tokens, sequences=1, stack="native", cc=(10, 0)):
        return select_row("mlp.gate_up", [*tiles, chain], DeviceFacts(cc), sequences, tokens, stack, None, passes)

    for stack in configs.CHECKED_STACKS:
        assert [selected(tokens, stack=stack) for row in tiles for tokens in row.rows] == [row for row in tiles for _ in row.rows], stack
    assert selected(widest // 4, sequences=4) is tiles[-1], "the rows of a pass are its sequences x its tokens per sequence"
    assert selected(widest + 1) is chain and selected(most) is chain
    assert all(selected(8, stack=stack) is chain for stack in configs.BOTH)
    assert selected(8, cc=(10, 7)) is tiles[0] and selected(widest, cc=(10, 7)) is tiles[-1], "the other class the rows name"
    assert all(selected(8, cc=cc) is chain for cc in ((10, 1), (10, 3), (12, 0), (8, 0)))

    with pytest.raises(ValueError, match=r"mlp\.gate_up.*one kernel row"):
        configs._step_rows("mlp.gate_up", last=most)
    with pytest.raises(ValueError, match=r"add_norm_quantize.*one kernel row"):
        configs._step_rows("add_norm_quantize", last=most, keep=lambda row: False)
    with pytest.raises(ValueError, match=r"mlp\.gate_up.*without a row count"):
        configs._step_rows("mlp.gate_up", first=tiles[0].rows[1] + 1)

    # one row more behind the step's, asked for by name: the last kernel row once more, for the row counts above its own
    *as_they_were, more = configs._step_rows("mlp.gate_up", beyond=most)
    assert [row.rows for row in as_they_were] == [row.rows for row in tiles] and more.rows == (widest + 1, most)
    assert more.interim and not any(row.interim for row in as_they_were), "the one row more says of itself that it stands in"
    assert (
        dataclasses.replace(more, rows=tiles[-1].rows, serves=tiles[-1].serves, interim=False) == tiles[-1]
    ), "the step's last row in every other field: its form, its band"
    assert more.serves == f"rows {widest + 1}-{most:,} of 2-{most:,}, one launch" and all(row.serves.endswith(f" of 2-{most:,}") for row in as_they_were)
    assert [
        dataclasses.replace(row, serves=of_step.serves) for row, of_step in zip(as_they_were, tiles)
    ] == tiles, "the step's rows: what they serve names the whole range"
    assert [selected(tokens) for tokens in (widest, widest + 1, most)] == [tiles[-1], chain, chain], "the table of this cell has no such row"
    below = configs._step_rows("mlp.gate_up", beyond=widest + 1)[-1]  # the least such row: one row count
    assert below.rows == (widest + 1, widest + 1) and below.serves == f"rows {widest + 1}-{widest + 1} of 2-{widest + 1}, one launch"
    assert configs._step_rows("mlp.gate_up", beyond=most + 1)[-1].rows == (widest + 1, most), "no row of a pass is above the rows of a pass"
    for wrong in (widest, 1):
        with pytest.raises(ValueError, match=r"mlp\.gate_up: a row beyond the step's rows starts above their last row count"):
            configs._step_rows("mlp.gate_up", beyond=wrong)
    with pytest.raises(ValueError, match=r"add_norm_quantize: a row beyond the step's rows starts above their last row count"):
        configs._step_rows("add_norm_quantize", keep=lambda row: False, beyond=most)


# ---------------------------------------------------------------------- the GPU classes of the kernel rows
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_every_kernel_row_of_a_pass_names_its_gpu_classes_and_serves_each_as_the_first():
    """The GPU classes of the kernel rows of a pass, per row and per class, on stated devices without a GPU.  Every row
    above a chain -- 18 rows of 9 blocks -- names compute capability 10.0 and 10.7, each by its name
    (``configs.PASS_KERNEL_CLASSES``), and no other class: a class of 10.x in between is not named.  One row names
    fewer: the first of the linear-attention layer, whose gate values are a bf16 multiply, names 10.0 alone.  At the
    first and the last row count of every row, at the two sequence counts of the attention layer's rows and at the
    largest of the head's, in every stack, the plan of a pass on 10.7 has the rows of the plan on 10.0 but
    for that layer, which is on the row below its first: every other kernel row is the row of its block on both
    classes, in each of its stacks and at both ends of its range, and the last row of the recurrence by an
    override of the block, as on 10.0.  On a class no row names, a class of 10.x included, every block of a pass is
    on its chain in every stack.  On the sample's stack at one sequence a pass has a kernel row under every block on
    both classes.  This holds what a plan selects on a stated device; that a kernel runs on a class and stays in
    its band there is the GPU cells' to hold, on a device of the class."""
    from model_samples import blocks
    from model_samples.qwen_dense import QwenDense, configs
    from model_samples.qwen_dense.model import PASS_HEAD

    table, view = configs.PROMPT_PROVIDERS, QwenDense().pass_model()
    named = {(10, 0): 152, (10, 7): 212}  # the classes the rows name, each with the SM count of its stated device
    others = ((8, 0), (9, 0), (10, 1), (10, 2), (10, 3), (10, 8), (12, 0))
    kernel = [(block, row) for block, rows in table.items() for row in rows if row.band != "same"]
    assert len(kernel) == 18 and len({block for block, _ in kernel}) == 9
    recurrence = "linear_attention.prompt"
    # the three rows of the layer: the gate values on a bf16 multiply; on the chain's function; the operation between the chain's functions
    on_one_class, below_it, by_override = table[recurrence][:3]
    assert on_one_class.classes == ("cc10.0",) and on_one_class.fallback == "", "the one row of a pass that names fewer classes"
    for block, row in kernel:
        if row is on_one_class:
            continue
        assert row.classes == ("cc10.0", "cc10.7") and row.fallback == "", (block, row.key, row.rows)
        assert all(row.serves_class(cc) for cc in named) and not any(row.serves_class(cc) for cc in others), (block, row.key, row.rows)
        assert row.classes_text() == "compute capability 10.0 or 10.7", (block, row.key, row.rows)
    assert configs.PASS_KERNEL_CLASSES == ("cc10.0", "cc10.7"), "the one list the rows of a pass read"
    assert all(row.classes == ("any",) for rows in table.values() for row in rows if row.band == "same"), "a chain serves every class"

    # the row counts at which a row starts or ends, as one sequence; the attention layer's second row at its four sequences; the head's last
    counts = sorted({count for _, row in kernel for count in row.rows if count >= 2})
    assert counts == [2, 8, 9, 16, 17, 32, 33, 63, 64, 65, 128, 1024, 8192]
    shapes = [(1, count) for count in counts] + [(4, 2), (4, 2048), (128, 64)]

    def rows_of(cc, stack, sequences, tokens, overrides=None):
        facts = blocks.DeviceFacts(cc, "stated device", named.get(cc, 152), 2**36, 2**36)
        return blocks.plan(table, view.regimes, facts, sequences, tokens, stack, overrides, model=view).rows

    served = {cc: {} for cc in named}  # per class: where each kernel row is the row of its block
    for stack in configs.EVERY:
        for sequences, tokens in shapes:
            first = rows_of((10, 0), stack, sequences, tokens)
            for cc in named:
                rows = rows_of(cc, stack, sequences, tokens)
                if cc != (10, 0) and first[recurrence] is on_one_class:  # a class that row does not name: the row below it
                    assert rows == {**first, recurrence: below_it}, (stack, cc, sequences, tokens)
                else:
                    assert rows == first, (stack, cc, sequences, tokens)
                for block, row in rows.items():
                    if row.band != "same":
                        served[cc].setdefault((block, id(row)), []).append((stack, sequences * tokens))
                if stack in by_override.stacks:
                    assert rows_of(cc, stack, sequences, tokens, {recurrence: by_override.key})[recurrence] is by_override, (stack, cc, sequences, tokens)
        for cc in others:  # a class no row names: the chains, at the ends of a pass and on either side of the graph's first rows
            for sequences, tokens in ((1, 2), (1, 32), (1, 64), (4, 2048), (1, 8192)):
                assert all(row.band == "same" for row in rows_of(cc, stack, sequences, tokens).values()), (stack, cc, sequences, tokens)
    for cc in named:
        for block, row in kernel:
            if row is by_override or row is (below_it if cc == (10, 0) else on_one_class):
                assert (block, id(row)) not in served[cc], "never the default of a pass on this class: a row above it serves, or the row does not name it"
                continue
            at = served[cc].get((block, id(row)), [])
            assert {stack for stack, _ in at} == set(row.stacks), (cc, block, row.key, row.rows)
            if block not in PASS_HEAD:  # a block of the head is called with one row per sequence, never with the rows of the pass
                ends = {max(row.rows[0], row.sequences[0] * row.tokens[0]), row.rows[1]}
                assert all(ends <= {count for name, count in at if name == stack} for stack in row.stacks), (cc, block, row.key, row.rows)
    # ... and under every block of a pass on the sample's stack at one sequence, on both classes
    every = [block for block in table if block not in ("embedding", "token_choice")]
    assert len(every) == 9
    for cc in named:
        for count in counts:
            rows = rows_of(cc, "native", 1, count)
            assert all(rows[block].band != "same" for block in every), (cc, count)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_pass_on_compute_capability_10_3_is_on_its_chains_and_a_kernel_row_asked_for_there_is_declined():
    """Compute capability 10.3 against the kernel rows of a pass, on a stated device without a GPU.  No row of a pass
    names the class (``configs.PASS_KERNEL_CLASSES``): none has been held on a device of it.  A pass on a part of 10.3
    is therefore where a pass on a class of 10.x in between is -- every block on its reference chain, in every stack,
    at the ends of a pass, on either side of the first row count of every kernel row, at one, four and 128 sequences:
    the plan of compute capability 10.1, row for row -- while the same pass on 10.7 has a kernel row under every
    block.  A kernel row asked for there by its key is declined by the class, in the words of the row's own classes,
    for every kernel row of the table and through the plan of a pass as through the selection of one block: an
    override does not put a pass of 10.3 on a kernel no pass has run with there."""
    from model_samples import blocks
    from model_samples.qwen_dense import QwenDense, configs

    table, view = configs.PROMPT_PROVIDERS, QwenDense().pass_model()
    part = blocks.DeviceFacts((10, 3), "stated device", 152, 2**36, 2**36)
    kernel = [(block, row) for block, rows in table.items() for row in rows if row.band != "same"]
    assert "cc10.3" not in configs.PASS_KERNEL_CLASSES and "cc10.x" not in configs.PASS_KERNEL_CLASSES
    assert len(kernel) == 18 and not any(row.serves_class(part.cc) for _, row in kernel), "no kernel row of a pass names the class"

    def rows_of(cc, stack, sequences, tokens):
        facts = blocks.DeviceFacts(cc, "stated device", 152, 2**36, 2**36)
        return blocks.plan(table, view.regimes, facts, sequences, tokens, stack, model=view).rows

    firsts = sorted({row.rows[0] for _, row in kernel if row.rows[0] >= 2})
    shapes = [(1, count) for count in sorted({2, 8192, *firsts, *(count - 1 for count in firsts if count > 2)})] + [(4, 2), (4, 2048), (128, 64)]
    assert (1, 64) in shapes and (1, 65) in shapes, "either side of the last token tile of the step's rows"
    for stack in configs.EVERY:
        for sequences, tokens in shapes:
            rows = rows_of(part.cc, stack, sequences, tokens)
            assert all(row.band == "same" for row in rows.values()), (stack, sequences, tokens)
            assert rows == rows_of((10, 1), stack, sequences, tokens), (stack, sequences, tokens)
    every = [block for block in table if block not in ("embedding", "token_choice")]
    assert all(rows_of((10, 7), "native", 1, 64)[block].band != "same" for block in every), "the same pass on a class the rows name"

    # a kernel row by its key, at a pass the row serves on a class it names: declined by the class
    asked = 0
    for block, row in kernel:
        stack, tokens = row.stacks[0], max(2, -(-row.rows[0] // row.sequences[0]))
        of_block = (row.sequences[0], view.tokens_of(block, tokens), stack, row.key, view)
        on_a_class_it_names = blocks.DeviceFacts((10, 0), "stated device", 152, 2**36, 2**36)
        assert blocks.select_row(block, table[block], on_a_class_it_names, *of_block).key == row.key, (block, row.key, row.rows)
        declined = rf"serves {re.escape(row.classes_text())}; this device is 10\.3$"
        with pytest.raises(NotImplementedError, match=declined):
            blocks.select_row(block, table[block], part, *of_block)
        with pytest.raises(NotImplementedError, match=declined):
            blocks.plan(table, view.regimes, part, row.sequences[0], tokens, stack, {block: row.key}, model=view)
        asked += 1
    assert asked == len(kernel)
    assert {row.classes_text() for _, row in kernel} == {"compute capability 10.0 or 10.7", "compute capability 10.0"}, "what the declines name"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_kernel_check_of_a_pass_reads_the_librarys_4_bit_multiply_on_every_class_its_rows_name():
    """The library's 4-bit multiply under a pass -- the MLP's down multiply and the output head on the stack ``native``
    -- on every class the kernel rows of a pass name, on stated devices without a GPU.  The library keeps the kernels
    of that multiply in one module per GPU class: every 10.x class launches from the module of 10.0, and on a newer
    class a call can launch a kernel of the class's own module instead.  A row of a pass that names a class therefore
    needs a kernel check that reads that module as the row's kernel on the class; without it a pass there fails its
    check by the kernel's name, where the chain it had before passed.  For each class of
    ``configs.PASS_KERNEL_CLASSES``, at 33 and at 8,192 rows of one sequence and at 64 sequences: the plan of a pass
    has both blocks on the library's rows, each call states the multiply as its one exact kernel, and the call-by-call
    check of a pass (``census.TracedPass``) holds a launch from the first module and one from the class's own, and
    fails by name on a launch from the module of a class the plan does not state.  The kernel names are formed from
    the library's naming, not read from a run."""
    from model_samples import census
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.qwen_dense import QwenDense, configs

    table, passes = configs.PROMPT_PROVIDERS, QwenDense().pass_model()
    library = {"mlp.down": "flashinfer.mm_fp4", "output_head": "flashinfer.mm_fp4_head"}
    # every other block of the pass on its chain, by name: the entries of their kernel rows state their launches from a device
    on_chains = {block: rows[-1].key for block, rows in table.items() if block not in library and len(rows) > 1}
    classes = [(major, minor) for major in (10, 12) for minor in range(10)]
    named = [cc for cc in classes if all(row.serves_class(cc) for block in library for row in table[block][:-1])]
    assert [f"cc{major}.{minor}" for major, minor in named] == list(configs.PASS_KERNEL_CLASSES), "the classes the library's rows of a pass name"

    def launch(cc):  # a kernel of the module the library names by a GPU class
        module = f"sm{cc[0]}{cc[1]}"
        name = f"kernel_cutlass_kernel_flashinfergemmkernelsdense_blockscaled_gemm_{module}{module.capitalize()}_a_made_up_tail"
        return census.Launch(name, "kernel", 0.0, 1.0)

    for cc in named:
        for sequences, tokens in ((1, 33), (1, 8192), (64, 64)):
            where = (cc, sequences, tokens)
            resolved = plan(table, passes.regimes, DeviceFacts(cc), sequences, tokens, "native", on_chains, model=passes)
            sites = census.expected(resolved, passes)
            for block, key in library.items():
                assert resolved.rows[block].key == key, (where, block)
                calls = [site for site in sites if site.block == block]
                assert calls and not any(site.wrong for site in calls), (where, block)
                for site in (calls[0], calls[-1]):
                    assert [(kernel.id, kernel.launches) for kernel in site.kernels if kernel.relation == "exact"] == [("fi_mm_fp4", 1)], (where, block)
                    for module in ((10, 0), cc):  # the first class's module, and the class's own
                        assert census.TracedPass([site], [[launch(module)]]).judge() == (census.PASS, []), (where, block, module)
                    for module in ((10, 3), (10, 7), (12, 0)):
                        if module != cc:  # the module of a class the plan does not state
                            status, sentences = census.TracedPass([site], [[launch(module)]]).judge()
                            assert status == census.FAIL and "launched a kernel that no pattern names" in sentences[0], (where, block, module)


# ---------------------------------------------------------------------- the plan of a pass
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_prompt_plan_its_table_and_its_keys():
    """The prompt pass of a model as a plan sees it (``QwenDense.pass_model()``): a provider table of its own, resolved on stated
    facts in every stack and for every GPU class; every block has a reference chain but the lookup and the token
    choice, named as one on its row, and it is the block's last row; the two provider keys a pass added to the closed
    list; 421 block calls at the published 64 layers, where a decode step has 485; the rows of every call; and the
    table rendered from the data.  The rows above a chain are kernel rows, on compute capability 10.0 and 10.7, and which
    of them serves follows the stack, the sequence count and the rows of the pass: the three of the linear-attention
    block in the provider stacks (``test_model_samples_prompt_op.py``); those of the two projections of a
    linear-attention layer -- the decode step's row in front of the graph's first row count (the out-projection's in
    the stack ``native`` alone), the graph from there on in ``native`` and ``fe-entries``
    (``test_model_samples_prompt_projections.py``, ``test_model_samples_prompt_graph_block.py``); the two of
    the block that serves the attention layer, one sequence and four in the two checked stacks
    (``test_model_samples_prompt_block.py``); the decode step's row of the add + RMSNorm + quantise entry, which
    serves the stacks of that row there (``test_model_samples_prompt_norm.py``); and the decode step's rows of the MLP
    and of the head -- the gate / up entry on the row of its token tile and on its interim row above them, the down
    multiply, the quantise of the head's operand at one sequence, the head's multiply
    (``test_model_samples_prompt_mlp_head.py``).  With those blocks overridden to their chains, and everywhere else,
    the plan is the chains' alone.  The model's own table and its calls are as they were."""
    from model_samples import providers
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.providers import torch_ref
    from model_samples.qwen_dense import PromptPass, QwenDense, configs, wiring

    model = QwenDense()
    passes = model.pass_model()
    table = configs.PROMPT_PROVIDERS
    assert isinstance(passes, PromptPass) and passes.provider_table is table and passes.regimes is configs.REGIMES
    assert passes.table_source == "model_samples/qwen_dense/configs.py" and not hasattr(passes, "checked_stacks")
    assert passes.geometry is model.geometry and passes.norm_eps == model.norm_eps and (passes.max_rows, passes.page) == (8192, PAGE)
    # the calls: 421 a pass at the published layers, block by block; a step's are untouched
    assert passes.calls() == {
        "embedding": (1,),
        "add_norm_quantize": (129,),
        "projection.fp8.in": (48,),
        "linear_attention.prompt": (48,),
        "projection.fp8.out": (48,),
        "mlp.gate_up": (64,),
        "mlp.down": (64,),
        "attention.prompt": (16,),
        "output_head.quantize": (1,),
        "output_head": (1,),
        "token_choice": (1,),
    }
    assert passes.calls_per_pass() == len(passes.wiring()) == len(passes.sites()) == 421 and model.calls_per_step() == 485
    assert passes.calls_text() == {block: str(count[0]) for block, count in passes.calls().items()}
    assert list(table) == list(dict.fromkeys(block for block, _ in passes.wiring())) == list(configs.PROMPT_BLOCK_TITLES), "one row per block, in pass order"
    assert set(table) - set(configs.PROVIDERS) == {"linear_attention.prompt", "attention.prompt"}
    assert set(configs.PROVIDERS) == set(configs.BLOCK_TITLES) == set(model.calls()), "the step's table, titles and calls as they were"
    assert passes.wiring() == wiring.pass_calls(model.geometry.layer_kinds)
    # the call sites are a step's names; the rows of a call: all rows of the pass, and one per sequence for the head
    sited = list(zip(passes.wiring(), passes.sites()))
    assert [site for call, site in sited if call == ("add_norm_quantize", 0)] == ["linear_attention.first", "mlp"]
    assert [site for call, site in sited if call == ("add_norm_quantize", 3)] == ["full_attention", "mlp"]
    assert [site for call, site in sited if call[1] == 64] == ["output_head"] and sited[0] == (("embedding", -1), "")
    assert {site for (block, _), site in sited if block == "projection.fp8.in"} == {"linear_attention.qkvz"}, "an attention layer's is inside its block"
    assert {site for (block, _), site in sited if block == "projection.fp8.out"} == {"linear_attention.out"}
    assert all(site == "" for (block, _), site in sited if block not in ("add_norm_quantize", "projection.fp8.in", "projection.fp8.out"))
    rows = passes.rows(4, 256)
    assert len(rows) == 421 and rows[:-3] == (1024,) * 418 and rows[-3:] == (4, 4, 4)
    assert [block for block, _ in passes.wiring()[-3:]] == ["output_head.quantize", "output_head", "token_choice"]

    # the last row of every block: every stack, any GPU class; a reference chain at up to 8,192 rows, named as one
    block_key = "fe.gated_attention_block_extend"  # the two rows in front of the attention layer's chain (held in the block's own module)
    keys = {
        "embedding": "torch.index_select",
        "add_norm_quantize": "torch_ref.add_norm_quantize",
        "projection.fp8.in": "torch_ref.linear",
        "linear_attention.prompt": "torch_ref.gdn_prompt",
        "projection.fp8.out": "torch_ref.linear",
        "mlp.gate_up": "torch_ref.linear+torch_ref.silu_mul_quantize",
        "mlp.down": "torch_ref.linear",
        "attention.prompt": "torch_ref.attention_prompt",
        "output_head.quantize": "torch_ref.quantize",
        "output_head": "torch_ref.linear",
        "token_choice": "torch.argmax",
    }
    entries_key = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16"  # the first kernel row of one block: a pass is on it where it serves
    gates_key = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates"  # ... the kernel row below it: the same entries, the gate values the chain's function
    op_key = "fe.gated_delta_net+torch_ref.gdn_chains"  # ... and the kernel row below that, above the chain
    in_key, out_key = "fe.fp8_projection_decode", "flashinfer.bmm_fp8"  # ... and the decode step's rows of two more, at the rows of a pass
    graph_key = "fe.batch_invariant_matmul_fp8"  # ... with a graph the sample builds above each of the two, at the rows behind them
    norm_key = "fe.add_norm_quant_decode"  # ... and the decode step's row of the add + RMSNorm + quantise, at the rows of a pass
    # ... and the decode step's kernel rows of the MLP and the head, above theirs (``test_model_samples_prompt_mlp_head.py``)
    above = {
        "linear_attention.prompt": [entries_key, gates_key, op_key],
        "projection.fp8.in": [in_key, graph_key],
        "projection.fp8.out": [out_key, graph_key],
        "attention.prompt": [block_key, block_key],
        "add_norm_quantize": [norm_key],
        "mlp.gate_up": ["fe.swiglu_fp4_decode"] * (len(configs.GATE_UP_TILES) + 1),  # the step's four rows and the interim row behind them
        "mlp.down": ["flashinfer.mm_fp4"],
        "output_head.quantize": ["fe.row_quantize_fp4_decode"],
        "output_head": ["flashinfer.mm_fp4_head"],
    }
    norm_stacks = table["add_norm_quantize"][0].stacks
    assert norm_stacks == ("native", "fe-entries") and table["linear_attention.prompt"][0].stacks == configs.PROVIDER_STACKS

    def kernel_rows(stack, sequences, tokens, cc=(10, 0)):
        """The blocks of a pass on a kernel row on a class the kernel rows name, by the stack and by the rows of the pass.  The
        first row of the linear-attention block names compute capability 10.0 alone: on the other class the row below it."""
        rows, served = sequences * tokens, {"linear_attention.prompt": entries_key if cc == (10, 0) else gates_key}
        if stack in ("native", "fe-entries"):  # the decode step's row at its rows, the graph behind them
            served["projection.fp8.in"] = in_key if rows < configs.GRAPH_IN_FIRST else graph_key
            if rows >= configs.GRAPH_OUT_FIRST[stack]:
                served["projection.fp8.out"] = graph_key
            elif stack == "native":
                served["projection.fp8.out"] = out_key
            served["mlp.gate_up"] = "fe.swiglu_fp4_decode"  # at every row count of a pass: the step's rows, the interim row above them
            served.update({"output_head.quantize": "fe.row_quantize_fp4_decode"} if sequences == 1 else {})
        if stack == "native":
            served.update({"mlp.down": "flashinfer.mm_fp4", "output_head": "flashinfer.mm_fp4_head"})
        if stack in norm_stacks:  # the norm's row: every pass of two rows or more, in the stacks of that row
            served["add_norm_quantize"] = norm_key
        return served

    assert {block: [row.key for row in rows] for block, rows in table.items()} == {block: [*above.get(block, []), key] for block, key in keys.items()}
    for block, rows in table.items():
        row = rows[-1]  # the chain: the last row of its block
        assert (
            row.stacks == ("fe-cublas", "reference", "native", "fe-entries") and row.classes == ("any",) and (row.form, row.sites, row.widths) == ((), (), ())
        )
        assert all(row.serves_class(cc) for cc in ((8, 0), (10, 0), (10, 3), (12, 1))) and row.serves_model(passes)
        if block in ("embedding", "token_choice"):
            assert (row.serves, row.fallback) == ("any", "")
        else:
            assert row.serves == "up to 8,192 rows" and row.fallback.startswith("reference chain") and row.rows == (1, 8192)
            assert row.serves_run(1, 8192) and row.serves_run(16, 512) and row.serves_run(1, 2) and not row.serves_run(1, 8193) and not row.serves_run(129, 64)
    assert table["linear_attention.prompt"][-1].fallback == "reference chain, the decode step's token by token"
    assert table["attention.prompt"][-1].fallback == "reference chain, its preparation and core token by token"
    new = ("torch_ref.gdn_prompt", "torch_ref.attention_prompt")
    assert all(key in providers.KEYS and providers.ENTRY_NAMES[key] == key for key in new)
    assert [providers.factories()[key] for key in new] == [torch_ref.GdnPrompt, torch_ref.AttentionPrompt]
    assert not {row.key for rows in configs.PROVIDERS.values() for row in rows} & set(new), "no row of a step names a key of a pass"
    assert torch_ref.GdnPrompt.state_args == torch_ref.AttentionPrompt.state_args == (5,), "the operand of each that is the layer's state"

    # a dry plan in every stack: the same rows and, but for the stack's name, the same table -- on compute capability 10.0
    # and 10.7 the provider stacks apart, where kernel rows serve their blocks; the overrides of those blocks give the
    # chains' plan there.  A class of 10.x the rows do not name (10.1, 10.3) has the chains' plan as it is
    tables = {}
    chains = {block: keys[block] for block in above}
    for stack in ("fe-cublas", "native", "fe-entries", "reference"):
        for cc, sequences, tokens in (
            ((10, 0), 1, 1024),
            ((12, 0), 4, 256),
            ((8, 0), 16, 64),
            ((10, 0), 3, 7),
            ((10, 3), 4, 256),
            ((10, 7), 1, 1024),
            ((10, 1), 4, 256),
            ((10, 0), 4, 256),
            ((10, 0), 8, 128),
        ):
            on_chains = chains if cc in ((10, 0), (10, 7)) and stack != "reference" else {}
            resolved = plan(table, passes.regimes, DeviceFacts(cc), sequences, tokens, stack, on_chains, model=passes, source=passes.table_source)
            assert {block: row.key for block, row in resolved.rows.items()} == keys and list(resolved) == list(table), (stack, cc)
            assert all(block.provider == "PyTorch" for block in resolved.values())
            assert all([k.relation for k in block.kernels] in (["fallback"], ["fallback", "fallback"]) for name, block in resolved.items() if _is_chain(name))
            if on_chains:  # ... and without the overrides each kernel row serves its block where it says so, every other block as it was
                served = plan(table, passes.regimes, DeviceFacts(cc), sequences, tokens, stack, model=passes, source=passes.table_source)
                # the attention layer's block rows serve one sequence and four, in the two checked stacks; no row of it serves three or eight
                on_block = sequences in (1, 4) and stack in configs.CHECKED_STACKS
                # ... beside the rows of the recurrence, of the two projections, of the MLP and of the head, which follow the stack and the rows of the pass
                on_rows = {**kernel_rows(stack, sequences, tokens, cc), **({"attention.prompt": block_key} if on_block else {})}
                assert {block: row.key for block, row in served.rows.items()} == {**keys, **on_rows}, (stack, cc, sequences)
                assert all(block.provider == "PyTorch" for name, block in served.items() if name not in on_rows)
                assert all(
                    [k.relation for k in block.kernels] in (["fallback"], ["fallback", "fallback"])
                    for name, block in served.items()
                    if _is_chain(name) and name not in on_rows
                )
                below = plan(
                    table,
                    passes.regimes,
                    DeviceFacts(cc),
                    sequences,
                    tokens,
                    stack,
                    {"linear_attention.prompt": op_key},
                    model=passes,
                    source=passes.table_source,
                )
                expected = {**keys, **on_rows, "linear_attention.prompt": op_key}
                assert {block: row.key for block, row in below.rows.items()} == expected, (stack, cc, sequences)
        text = plan(
            table, passes.regimes, DeviceFacts((10, 0)), 4, 256, stack, chains if stack != "reference" else {}, model=passes, source=passes.table_source
        )
        text = text.table().splitlines()
        assert (
            text[0]
            == f"served by (decided before the load from model_samples/qwen_dense/configs.py; stack {stack}, 4 sequences x 256 tokens per sequence, cc 10.0)"
        )
        assert text[-2] == "  by provider: fallbacks 8 (PyTorch chains 8) | PyTorch 2" and len(text) == 1 + 1 + 11 + 2
        tables[stack] = text[1:]
    assert tables["fe-cublas"] == tables["native"] == tables["fe-entries"] == tables["reference"]
    lines = {line.split()[0]: line for line in tables["native"][1:12]}
    assert lines["add_norm_quantize"].split()[1:4] == ["129", "PyTorch", "torch_ref.add_norm_quantize"]
    assert lines["linear_attention.prompt"].endswith("up to 8,192 rows  fallback: reference chain, the decode step's token by token")
    assert lines["attention.prompt"].split()[1:4] == ["16", "PyTorch", "torch_ref.attention_prompt"]
    assert lines["embedding"].split() == ["embedding", "1", "PyTorch", "torch.index_select", "any", "none"]
    # a pass of more rows than a row serves is a decline of the plan, by the block's name -- by its entry's where the stack has a kernel row
    with pytest.raises(NotImplementedError, match="add_norm_quantize"):
        plan(table, passes.regimes, DeviceFacts((10, 0)), 4, 2049, "reference", model=passes)
    with pytest.raises(NotImplementedError, match=r"cudnn\.AddNormQuantDecode serves rows 2-8,192; this run has 4 sequences x 2049 tokens per sequence"):
        plan(table, passes.regimes, DeviceFacts((10, 0)), 4, 2049, "native", model=passes)

    # the README's table of a pass is rendered from this data: the chains' table, the same in every stack and class where no
    # kernel row serves a full pass (a pass of 64 tokens per sequence: every row of the table holds it)
    def rendered_for(stack, cc):
        return configs.readme_table(
            passes.calls_text(), stack, cc, table, configs.PROMPT_BLOCK_TITLES, "pass (64 layers)", tokens=64, tokens_of=passes.tokens_of
        )

    rendered = rendered_for("reference", (10, 0))
    assert rendered.splitlines()[0] == "| block | calls per pass (64 layers) | provider key | entry [form] |" and len(rendered.splitlines()) == 2 + 11
    assert all(rendered == rendered_for(stack, cc) for stack in configs.EVERY for cc in ((10, 0), (12, 0)) if stack == "reference" or cc == (12, 0))
    assert "| linear-attention layer over the tokens of a pass | 48 | `torch_ref.gdn_prompt` | torch_ref.gdn_prompt, fallback: reference chain" in rendered
    # ... and on compute capability 10.0 the provider stacks' table differs from it in the line of each kernel row of the stack that
    # serves a pass of 64 rows: the recurrence's in all three; the MLP's down multiply's and the head's on the stack of the library; the
    # norm's, the MLP's gate / up's, the attention layer's and the head's quantise's in the two checked stacks and, on those two stacks of
    # the graph, the projections' -- the in-projection's entry row ends at 32 rows, so a pass of 64 shows the graph; the out-projection's
    # line is the graph's from the first row count of the stack, and in front of it the library's on its stack
    for stack in configs.PROVIDER_STACKS:
        served = rendered_for(stack, (10, 0)).splitlines()
        differs = [index for index, (mine, theirs) in enumerate(zip(served, rendered.splitlines())) if mine != theirs]
        # the keys of those lines in the table's order: a projection stands in front of the linear-attention block, so its line is no longer the first
        on_rows = {**kernel_rows(stack, 1, 64), **({"attention.prompt": block_key} if stack in configs.CHECKED_STACKS else {})}
        wanted = [key for block, key in ((block, on_rows.get(block)) for block in table) if key]
        kernel_lines = (
            [f"| 48 | `{entries_key}` | "]
            + [f"| 129 | `{norm_key}` | "] * (stack in norm_stacks)
            + ([f"| 48 | `{graph_key}` | "] if stack in configs.CHECKED_STACKS else [])
            + ([f"| 16 | `{block_key}` | "] if stack in configs.CHECKED_STACKS else [])
        )
        assert len(served) == 2 + 11 and len(differs) == len(on_rows) and kernel_lines[0] in served[differs[wanted.index(entries_key)]], stack
        assert all(any(line in served[index] for index in differs) for line in kernel_lines), stack
        assert all(f"| `{key}` | " in "\n".join(served[index] for index in differs) for key in on_rows.values()), stack
        # every line that differs, in the table's order: the first is the norm's in the stacks of its row, the recurrence's elsewhere
        assert [served[index].split("`")[1] for index in differs] == wanted, stack


# ---------------------------------------------------------------------- the two blocks of a pass
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_reference_chains_of_a_pass_are_decode_steps_token_by_token():
    """The two blocks a pass has and a step has not, called directly on the layers of a loaded model.  The linear-attention
    block over ``C`` tokens is the decode step's chain once per token on the slots of the sequences: its output rows,
    the recurrent state and the history are the bytes of ``C`` decode-step calls.  The attention block is the
    in-projection, per token the preparation and the core at the position of the token, the gate and the
    out-projection: its branch and the cache rows are the bytes of those calls.  Rows stand sequence by sequence."""
    from model_samples.providers import torch_ref
    from model_samples.state import DecodeState

    decode, _ = _pair(3, 40)
    model, weights = decode.model, decode.weights
    kinds, eps, acc = model.geometry.layer_kinds, model.norm_eps, torch.float64
    sequences, tokens, start = 3, 5, 2
    generator = torch.Generator().manual_seed(7)

    def states():
        return DecodeState(kinds, sequences, 40, model.state_shapes(), "cpu")

    def rows(width):
        return (torch.randn(sequences * tokens, width, generator=generator) * 0.5).to(torch.bfloat16)

    # the linear-attention layer 0: x, z and the normed rows of a pass
    w, gdn = weights.layers[0], weights.layers[0].gdn
    x, hidden = rows(gdn.qkv_channels), rows(model.geometry.hidden)
    z = rows(gdn.value_heads * gdn.head_dim).unflatten(1, (gdn.value_heads, gdn.head_dim))
    at_once, by_step = states(), states()
    made = torch_ref.gdn_prompt(x, z, hidden, at_once.slot_ids, gdn, at_once.layers[0], tokens, eps, acc)
    per_token = [
        torch_ref.gdn_decode_step(
            *(part.unflatten(0, (sequences, tokens))[:, t] for part in (x, z, hidden)), by_step.slot_ids, gdn, by_step.layers[0], eps, acc
        )
        for t in range(tokens)
    ]
    assert _same(made.codes, torch.stack([step.codes for step in per_token], dim=1).flatten(0, 1)) and made.scale == per_token[0].scale
    assert all(_same(a, b) for a, b in zip(at_once.layers[0].tensors(), by_step.layers[0].tensors())) and bool(at_once.layers[0].state.any())

    # the attention layer 1: from its 8-bit operand to its branch, at positions start .. start + tokens - 1
    w = weights.layers[1]
    q = torch_ref.quantize(rows(model.geometry.hidden).float(), w.in_quant)
    at_once, by_step = states(), states()
    branch = torch_ref.attention_prompt(q, w.in_proj, w.attn, w.out_quant, w.out_proj, at_once.layers[1], start, tokens, eps, acc)
    row = torch_ref.linear(q, w.in_proj, acc).unflatten(0, (sequences, tokens))
    attended, gates = [], []
    for t in range(tokens):
        qh, gate = torch_ref.attention_prepare(row[:, t], by_step.layers[1], start + t, w.attn, eps, acc)
        attended.append(torch_ref.attention(qh, by_step.layers[1], start + t, acc))
        gates.append(gate)
    mixed = torch_ref.gate_quantize(torch.stack(attended, dim=1).flatten(0, 1), torch.stack(gates, dim=1).flatten(0, 1), w.out_quant)
    assert _same(branch, torch_ref.linear(mixed, w.out_proj, acc)) and tuple(branch.shape) == (sequences * tokens, model.geometry.hidden)
    assert all(_same(a, b) for a, b in zip(at_once.layers[1].tensors(), by_step.layers[1].tensors()))
    k = at_once.layers[1].keys(start + tokens, torch.bfloat16)
    assert bool(k[:, :, start:].any()) and not bool(k[:, :, :start].any()), "the rows of the pass's positions, and no other"


# ---------------------------------------------------------------------- a pass against decode steps
def _left(session, first):
    """What a session stands on behind its prompt: the first new ids, the position, the final-norm rows, the ids the state
    keeps and per layer what the next step starts from (``DecodeState.standing``)."""
    state = session.state
    return SimpleNamespace(
        ids=session.read(first), position=state.position, hidden=state.hidden.clone(), greedy=state.greedy.clone(), standing=state.standing(), state=state
    )


CELLS = [
    # sequences, tokens, a paged cache, the parts: one cell per path
    (1, 2, False, [(0, 2)]),  # the smallest pass
    (3, 64, True, [(0, 64)]),  # one page
    (3, 65, False, [(0, 65)]),  # one token behind a page border
    (16, 128, True, [(0, 64), (64, 64)]),  # several passes
    (16, 65, True, [(0, 64), (64, 1)]),  # a pass and a decode step
    (1, 1025, True, [(0, 1024), (1024, 1)]),  # a pass of 1,024 rows, the most these cells feed
]
MORE_CELLS = [
    # the other lengths around a page, on the other layout, and three passes
    (1, 3, True, [(0, 3)]),
    (3, 3, False, [(0, 3)]),
    (1, 58, False, [(0, 58)]),
    (3, 58, True, [(0, 58)]),
    (1, 63, True, [(0, 63)]),
    (1, 64, False, [(0, 64)]),
    (1, 65, True, [(0, 65)]),
    (1, 128, False, [(0, 128)]),
    (3, 128, True, [(0, 128)]),
    (16, 192, False, [(0, 64), (64, 64), (128, 64)]),
]


def _cell_id(value):
    return str(value) if isinstance(value, (int, bool)) else ""


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("sequences, tokens, paged, parts", CELLS, ids=_cell_id)
def test_a_prompt_pass_leaves_what_decode_steps_leave(sequences, tokens, paged, parts):
    """A prompt fed in prompt passes against the same prompt fed through decode steps, two sessions of the reference stack on
    one load, one cell per path: the smallest pass, a prompt of one page and of one token more, at 16 sequences two
    passes of one page and a pass and a decode step, and 1,025 tokens at one sequence -- a pass of 1,024 rows and a part
    of one token.  Behind the prompt both stand on the same bytes: the first new ids and their logits, the position,
    the final-norm row and the kept ids of every sequence, every recurrent state with its three history taps and
    every cached key and value -- on a plain cache and on a paged one --; and three decode steps behind it choose the
    same ids from the same logits.  The session of the route keeps the prompt, its parts and one row per part; its
    record holds the steps behind the prompt alone."""
    _a_pass_against_decode_steps(sequences, tokens, paged, parts)


@pytest.mark.cpu_only_test
@pytest.mark.L1
@pytest.mark.parametrize("sequences, tokens, paged, parts", MORE_CELLS, ids=_cell_id)
def test_a_prompt_pass_leaves_what_decode_steps_leave_around_a_page(sequences, tokens, paged, parts):
    """The sweep behind the cells above: the same comparison for prompts of 3 tokens, around a page of the attention cache
    (58, 63, 64, 65, 128) on the layout the cells above leave out, and at 16 sequences in three passes of one page."""
    _a_pass_against_decode_steps(sequences, tokens, paged, parts)


def _a_pass_against_decode_steps(sequences, tokens, paged, parts):
    decode, passes = _pair(sequences, tokens + 4, paged=paged)
    prompts = _prompts(sequences, tokens, seed=tokens)
    theirs = _left(decode, decode.prefill(prompts))
    first = passes.prefill(prompts)
    mine = _left(passes, first)
    assert mine.ids == theirs.ids and mine.position == theirs.position == tokens
    assert _same(mine.hidden, theirs.hidden) and tuple(mine.hidden.shape) == (sequences, 64) and _same(mine.greedy, theirs.greedy)
    assert all(_same(a, b) for layer, other in zip(mine.standing, theirs.standing) for a, b in zip(layer, other))
    for layer, other in zip(mine.state.layers, theirs.state.layers):
        if type(layer) is type(other):  # one layout: every byte, the null slot and the rows behind the prompt included
            assert all(_same(a, b) for a, b in zip(layer.tensors(), other.tensors()))
    assert type(mine.state.layers[1]).__name__ == ("PagedKvCache" if paged else "KvCache") and type(theirs.state.layers[1]).__name__ == "KvCache"
    # what the session of the route keeps: the prompt, its parts, one row per part; the last row is the first new token
    record = passes.prompt_record
    assert record.parts == parts and record.calls == [tokens] and record.count == len(parts) and passes.record.count == 0
    assert _same(record.prompt, torch.stack(prompts).to(torch.int32)) and decode.record.count == tokens
    for index, (position, count) in enumerate(parts):
        last = position + count - 1
        assert _same(record.logits[index], decode.record.logits[last]) and _same(record.outputs[index], decode.record.outputs[last])
        assert _same(record.inputs[index], decode.record.inputs[last]), "the ids of the part's last token"
    # the decode steps behind the prompt: unchanged, on what the pass left
    a, b = decode.prefill_route, passes.prefill_route
    assert (a, b) == ("decode-step", ROUTE)
    ids, other = first, torch.tensor(theirs.ids, dtype=torch.int32)
    for step in range(3):
        ids, other = passes.step(ids), decode.step(other)
        assert passes.read(ids) == decode.read(other)
        assert _same(passes.record.logits[step], decode.record.logits[tokens + step])
    assert passes.state.position == decode.state.position == tokens + 3 and passes.record.count == 3
    assert all(_same(x, y) for layer, layer_b in zip(passes.state.standing(), decode.state.standing()) for x, y in zip(layer, layer_b))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_prompt_fed_in_two_calls():
    """A prompt in two ``prefill`` calls is one prompt.  A second call that starts off a page border first runs to the border
    (30 + 98 tokens: parts of 30, 34 and 64), one that starts on a border goes on in full chunks (64 + 64), and both
    leave the bytes the prompt leaves in one call and through decode steps.  The session keeps the whole prompt, the
    tokens of every call and the parts; a record made for fewer parts is given the rows in front of the first part of
    the call that needs them, with the rows it held.  The steps behind the prompt and the session's own checks follow
    as behind one call."""
    from model_samples import tie_out

    whole = _prompts(2, 128, seed=3)
    decode, once = _pair(2, 140)
    theirs = _left(decode, decode.prefill(whole))
    alone = _left(once, once.prefill(whole))
    assert once.prompt_record.parts == [(0, 128)] and once.prompt_record_rows() == 2 == int(once.prompt_record.inputs.shape[0])
    for cut, parts in ((30, [(0, 30), (30, 34), (64, 64)]), (64, [(0, 64), (64, 64)]), (127, [(0, 127), (127, 1)])):
        _, twice = _pair(2, 140)
        head = twice.prefill([prompt[:cut] for prompt in whole])
        kept = (twice.prompt_record.logits[0].clone(), twice.prompt_record.outputs[0].clone())
        assert twice.read(head) == decode.record.outputs[cut - 1].tolist() and twice.state.position == cut
        both = _left(twice, twice.prefill([prompt[cut:] for prompt in whole]))
        record = twice.prompt_record
        assert record.parts == parts and record.calls == [cut, 128 - cut] and record.count == len(parts)
        assert _same(record.prompt, torch.stack(whole).to(torch.int32)) and int(record.inputs.shape[0]) >= len(parts)
        assert _same(record.logits[0], kept[0]) and _same(record.outputs[0], kept[1]), "the rows the record held go with it"
        for mine in (both, alone):
            assert mine.ids == theirs.ids and mine.position == 128 and _same(mine.hidden, theirs.hidden) and _same(mine.greedy, theirs.greedy)
            assert all(_same(a, b) for layer, other in zip(mine.standing, theirs.standing) for a, b in zip(layer, other))
        assert _same(record.logits[len(parts) - 1], decode.record.logits[127])
        assert twice.report().text().splitlines()[1].split("prefill route: ")[1].startswith(f"prompt pass, 128 tokens as {tie_out.parts_text(parts)};")
        ids = torch.tensor(both.ids, dtype=torch.int32)
        for _ in range(4):
            ids = twice.step(ids)
        own = tie_out.run_checks(twice, prompt_tokens=128)
        assert (
            own.ok and own.lines[0] == f"checks (2 sequences, 4 steps: 4 decode; behind a prompt of 128 tokens fed as {tie_out.parts_text(parts)})"
        ), own.text()
    # the comparison of the two routes takes a prompt in several calls as it is handed them
    checks = tie_out.prompt_checks(once, decode, [[prompt[:30] for prompt in whole], [prompt[30:] for prompt in whole]])
    assert checks.ok and "a prompt of 128 tokens fed as 30 + 34 + 64 tokens" in checks.lines[0] and "the route's rule for 2 calls" in _line(checks, "parts")


# ---------------------------------------------------------------------- the comparison of the two routes, line by line
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_lines_of_the_cross_route_check():
    """``tie_out.prompt_checks``: a session of the route against a session that feeds decode steps, on one load, both fed
    the prompt from a fresh state.  One line per item a pass hands over -- the parts, the position, the recurrent
    states, the history, the attention caches, the last rows, the first new token -- each PASS on the reference
    stack, where every line is a gate, on a paged cache and on a plain one.  Both sessions are left reset.  What it
    does not compare is refused by name."""
    from model_samples import tie_out

    decode, passes = _pair(3, 80, paged=True)
    prompts = _prompts(3, 70)
    checks = tie_out.prompt_checks(passes, decode, prompts)
    assert checks.ok and checks.judged == 7, checks.text()
    assert checks.lines == [
        "prompt passes against decode steps (3 sequences, a prompt of 70 tokens fed as 70 tokens; 3 layers)",
        "  parts             the parts are those of the route's rule for 1 call, from host integers    PASS",
        "  position          the pass's state stands at 70, the decode steps' at 70, behind 70 tokens    PASS",
        "  recurrent state   the states of 2 linear-attention layers, the null slot included, byte-identical    PASS",
        "  history           the three history taps of every sequence byte-identical    PASS",
        "  attention cache   the rows of positions 0 to 69 of 1 attention layer, and every row behind them, byte-identical    PASS",
        "  last rows         the final-norm row of every sequence byte-identical    PASS",
        "  first new token   the ids behind the prompt and the row of each of its 1 part (the ids of its last token, the ids behind it, their logits) "
        "byte-identical    PASS",
    ]
    assert (passes.state.position, decode.state.position, passes.record.count, decode.record.count, passes.prompt_record.count) == (0, 0, 0, 0, 0)
    assert passes.prompt_record.prompt is None and passes.prompt_record.parts == [] and passes.prompt_record.calls == []
    # a plain cache, several parts: the same lines
    decode, passes = _pair(16, 140)
    checks = tie_out.prompt_checks(passes, decode, _prompts(16, 129))
    assert checks.ok and checks.judged == 7 and "fed as 2 x 64 tokens + 1 decode step; 3 layers)" in checks.lines[0]
    assert list(_verdicts(checks)) == ["parts", "position", "recurrent state", "history", "attention cache", "last rows", "first new token"]
    assert set(_verdicts(checks).values()) == {"PASS"} and "the row of each of its 3 parts (" in _line(checks, "first new token")
    # two sessions of one route, and sessions that do not share a load
    other, _ = _pair(16, 140)
    for a, b, sentence in ((decode, decode, "route prompt-pass with a session on route decode-step"), (passes, other, "on one load")):
        with pytest.raises(ValueError, match=sentence):
            tie_out.prompt_checks(a, b, _prompts(16, 4))
    with pytest.raises(ValueError, match="route prompt-pass with a session on route decode-step"):
        tie_out.prompt_checks(passes, passes, _prompts(16, 4))
    # a decode session whose record ends in front of the prompt's last token: the logits behind a part would be compared with nothing
    brief, routed = _pair(2, 80, decode_keeps=8)
    with pytest.raises(ValueError, match="record_steps"):
        tie_out.prompt_checks(routed, brief, _prompts(2, 70))
    assert routed.state.position == brief.state.position == 0, "refused in front of the first call"


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "paged, decode_more, held",
    [(True, None, (2 * PAGE, 80)), ("decode", None, (80, 2 * PAGE)), (True, {"capacity": 200}, (2 * PAGE, 200))],
    ids=["pass-paged", "decode-paged", "plain-longer"],
)
def test_a_row_written_behind_the_prompt_fails_the_cache_line_between_caches_of_two_layouts(monkeypatch, paged, decode_more, held):
    """A paged cache against a plain one has no bytes to compare whole, and the line still says "every row behind them".  So
    every position both caches hold is read position by position, and what one of them holds past the end of the other
    -- the rest of a paged cache's last page, or of a plain cache that is the longer one -- is held to the zeros of a
    reset state.  A row written behind the prompt fails the attention-cache line, and no other, wherever it lands: at
    the first position behind the prompt, at the last one both hold, and at the first and the last of what one cache
    alone holds.  That is so with the cache of the passes paged, with the cache of the decode steps paged, and with a
    plain cache that holds more positions than the paged one (``held``: the positions the two hold).  A write at the
    prompt's last position fails the line as a row of the prompt."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    decode, passes = _pair(3, 80, paged=paged, decode_more=decode_more)
    prompts = _prompts(3, 70)
    assert tie_out.prompt_checks(passes, decode, prompts).ok
    mine, theirs = passes.state.layers[1], decode.state.layers[1]
    positions = tuple(cache.pages * cache.page if hasattr(cache, "pool") else cache.k.shape[2] for cache in (mine, theirs))
    assert type(mine) is not type(theirs) and positions == held, "a paged cache and a plain one"
    both, longest = min(held), max(held)
    prompt_pass = QwenDense.prompt_pass

    def writes_at(position):
        def wrong(self, call, weights, state, ids, tokens):
            out = prompt_pass(self, call, weights, state, ids, tokens)
            row = torch.full((3, 2, 8), 0.5, dtype=torch.bfloat16)  # one key row and one value row of every sequence
            # into the cache that holds the position: that of the passes, and behind its end that of the decode steps, reset by then
            (state if position < held[0] else decode.state).layers[1].write(position, row, row)
            return out

        return wrong

    behind, past = "layer 1 (a row behind the prompt)", "layer 1 (a row behind the prompt, past the end of the other cache)"
    for position, where in ((69, "layer 1"), (70, behind), (both - 1, behind), (both, past), (longest - 1, past)):
        monkeypatch.setattr(QwenDense, "prompt_pass", writes_at(position))
        made = tie_out.prompt_checks(passes, decode, prompts)
        monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
        assert not made.ok and [name for name, verdict in _verdicts(made).items() if verdict == "FAIL"] == ["attention cache"], (position, made.text())
        assert _line(made, "attention cache").endswith(f"and every row behind them, differ at {where}    FAIL"), (position, made.text())
    assert tie_out.prompt_checks(passes, decode, prompts).ok


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_decode_session_built_with_draft_tokens_is_refused_in_front_of_the_first_reset():
    """The comparison holds two sessions whose states are of one layout: both built without draft tokens, or both with the same
    count.  A decode session built with draft tokens against a session on the route built without is refused by
    name, in front of the first reset -- both sessions stand where they stood.  A session of several tokens a step
    that has no draft tokens (``tokens=``) feeds no prompt at all: it is refused there too, and the message names
    what it was built with, not draft tokens."""
    from model_samples import Session, TextIO, tie_out

    model = _tiny_model()
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=16)
    drafted = Session(model, text, draft_tokens=1, **common)
    passes = Session(model, text, share=drafted, prefill=ROUTE, **common)
    drafted.plan_table([passes])
    drafted.load()
    passes.load()
    prompts = _prompts(1, 5)
    passes.prefill(prompts)
    with pytest.raises(
        ValueError,
        match="built with the same draft_tokens=, whose states are of one layout; got draft_tokens=None on route prompt-pass and draft_tokens=1 on route",
    ):
        tie_out.prompt_checks(passes, drafted, prompts)
    assert (passes.state.position, drafted.state.position) == (5, 0), "refused in front of the first reset"
    several = Session(model, text, tokens=3, **common)
    routed = Session(model, text, share=several, prefill=ROUTE, **common)
    several.plan_table([routed])
    several.load()
    routed.load()
    routed.prefill(prompts)
    with pytest.raises(ValueError, match=r"built with tokens=3 \(3 tokens per sequence a step\): it feeds no prompt through decode steps") as refused:
        tie_out.prompt_checks(routed, several, prompts)
    assert "draft" not in str(refused.value) and (routed.state.position, several.state.position) == (5, 0), "refused in front of the first reset"


# ---------------------------------------------------------------------- wrong loops
def _not_handed_over(state, before):
    for layer, kept in zip(state.layers, before):
        if hasattr(layer, "conv_storage"):
            layer.state.copy_(kept[0])  # the pass ran on the pool and its recurrent states were not written back


def _history_of_the_wrong_rows(state, before):
    for layer in state.layers:
        if hasattr(layer, "conv_storage"):
            layer.conv_storage[:, :3] = layer.conv_storage[:, :3].roll(1, dims=1)  # the three taps, of rows one off


def _last_page_missing(state, before):
    for layer in state.layers:
        if not hasattr(layer, "conv_storage"):
            layer.k[:, :, PAGE:] = 0  # the rows of the prompt's last page were never inserted
            layer.v[:, :, PAGE:] = 0


WRONG_LOOPS = {
    "the recurrent state is not handed over": (_not_handed_over, "recurrent state"),
    "the position is not moved": (lambda state, before: setattr(state, "position", 0), "position"),
    "the history of the wrong rows": (_history_of_the_wrong_rows, "history"),
    "the rows of the last page are missing": (_last_page_missing, "attention cache"),
    "the final-norm rows of another token": (lambda state, before: state.pass_hidden.copy_(state.pass_hidden.roll(1, dims=1)), "last rows"),
}


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("defect", list(WRONG_LOOPS))
def test_a_wrong_pass_fails_the_line_that_sees_it(monkeypatch, defect):
    """A pass that leaves one thing wrong, each on a prompt of 70 tokens in one pass: the recurrent states not handed over,
    the position not moved, the history of the wrong rows, the rows of the prompt's last page missing from the cache,
    the final-norm rows of another token.  The comparison of the two routes fails -- on the line of that item, and on
    no other line."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    spoil, failing = WRONG_LOOPS[defect]
    prompt_pass = QwenDense.prompt_pass

    def wrong(self, call, weights, state, ids, tokens):
        before = [tuple(t.clone() for t in layer.tensors()) for layer in state.layers]
        out = prompt_pass(self, call, weights, state, ids, tokens)
        spoil(state, before)
        return out

    decode, passes = _pair(2, 80)
    prompts = _prompts(2, 70)
    assert tie_out.prompt_checks(passes, decode, prompts).ok
    monkeypatch.setattr(QwenDense, "prompt_pass", wrong)
    checks = tie_out.prompt_checks(passes, decode, prompts)
    verdicts = _verdicts(checks)
    assert not checks.ok and verdicts[failing] == "FAIL", checks.text()
    assert [name for name, verdict in verdicts.items() if verdict == "FAIL"] == [failing], checks.text()
    assert all(verdict == "PASS" for name, verdict in verdicts.items() if name != failing), checks.text()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_wrong_pass_in_front_of_the_last_part_fails_the_first_new_token(monkeypatch):
    """Sixteen sequences of 65 tokens are one pass and one decode step, so behind the prompt the final-norm rows, the kept ids
    and the first new token are the decode step's.  The comparison holds the row of EVERY part against the decode
    steps' record: a pass that hands back the logits of another row, or ids it did not choose, fails ``first new
    token`` at its part -- the only line that sees it -- although everything behind the prompt is right."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    decode, passes = _pair(16, 70)
    prompts = _prompts(16, 65)
    prompt_pass = QwenDense.prompt_pass

    def other_logits(self, call, weights, state, ids, tokens):
        next_ids, logits = prompt_pass(self, call, weights, state, ids, tokens)
        return next_ids, logits.roll(1, dims=0)  # the logits of the sequence beside it

    def other_ids(self, call, weights, state, ids, tokens):
        next_ids, logits = prompt_pass(self, call, weights, state, ids, tokens)
        return next_ids + 1, logits  # ids the head did not choose

    for wrong, where in ((other_logits, "the logits behind part 0 (positions 0 to 63)"), (other_ids, "the ids behind part 0 (positions 0 to 63)")):
        monkeypatch.setattr(QwenDense, "prompt_pass", wrong)
        checks = tie_out.prompt_checks(passes, decode, prompts)
        verdicts = _verdicts(checks)
        assert not checks.ok and [name for name, verdict in verdicts.items() if verdict == "FAIL"] == ["first new token"], checks.text()
        assert _line(checks, "first new token").endswith(f"differ at {where}    FAIL"), checks.text()
    monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
    assert tie_out.prompt_checks(passes, decode, prompts).ok


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_byte_lines_are_reported_and_hold_finite_values_where_the_decode_steps_run_on_kernels(monkeypatch):
    """Where the two sessions are not both on the reference stack no band is declared for the distance between a pass and
    decode steps on kernels: a byte line is ``REPORTED`` there with its largest distance, never ``PASS`` -- equal bytes
    included -- and it holds finite values alone.  A value that is not finite fails its line: in the recurrent state,
    in the cache rows, in the final-norm rows, and in a tensor behind one whose distance is finite.  (The decode steps
    are on provider rows served by stand-ins that run the reference's own arithmetic: the plan names kernels, the
    bytes are equal on any host.)"""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    decode, passes = _pair(2, 80, decode_more={"stack": "fe-cublas"}, kernels="decode")
    prompts = _prompts(2, 70)
    byte_lines = ["recurrent state", "history", "attention cache", "last rows", "first new token"]
    assert decode.step_kernels() == ["projection.fp8.in", "linear_attention.step", "projection.fp8.out", "mlp.gate_up", "mlp.down", "output_head"]
    checks = tie_out.prompt_checks(passes, decode, prompts)
    verdicts = _verdicts(checks)
    assert checks.ok and checks.judged == 2 and (verdicts["parts"], verdicts["position"]) == ("PASS", "PASS"), checks.text()
    assert [verdicts[name] for name in byte_lines] == ["REPORTED"] * 5, "a line that cannot fail on a finite value never prints PASS"
    assert all("byte-identical (not gated: the decode steps run on kernels)" in _line(checks, name) for name in byte_lines)

    prompt_pass = QwenDense.prompt_pass

    def planted(spoil):
        def wrong(self, call, weights, state, ids, tokens):
            out = prompt_pass(self, call, weights, state, ids, tokens)
            spoil(state)
            return out

        monkeypatch.setattr(QwenDense, "prompt_pass", wrong)
        made = tie_out.prompt_checks(passes, decode, prompts)
        monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
        return made, _verdicts(made)

    def a_little_off(state):
        state.pass_hidden.add_(0.25)

    def nan_in_the_state(state):
        state.layers[0].state[1, 0, 0, 0] = float("nan")

    def nan_in_the_cache(state):
        state.layers[1].k[0, 0, 5, 0] = float("nan")

    def infinite_last_row(state):
        state.pass_hidden[1, 3] = float("inf")

    def nan_behind_a_finite_distance(state):  # layer 0 differs by a finite distance, layer 2 holds the NaN: a running maximum keeps the first
        state.layers[0].state[1, 0, 0, 0] += 0.5
        state.layers[2].state[1, 0, 0, 0] = float("nan")

    made, verdicts = planted(a_little_off)
    assert made.ok and [name for name in byte_lines if "differ" in _line(made, name)] == ["last rows"] and verdicts["last rows"] == "REPORTED", made.text()
    distance = _line(made, "last rows").split("differ (largest distance ", 1)[1].split("; the decode steps run on kernels)    REPORTED")[0]
    assert 0.2 < float(distance) < 0.3, "the largest distance of the line, printed"
    for spoil, failing, where in (
        (nan_in_the_state, "recurrent state", "at layer 0"),
        (nan_in_the_cache, "attention cache", "at layer 1"),
        (infinite_last_row, "last rows", ""),
        (nan_behind_a_finite_distance, "recurrent state", "at layer 2"),
    ):
        made, verdicts = planted(spoil)
        assert not made.ok and [name for name, verdict in verdicts.items() if verdict == "FAIL"] == [failing], made.text()
        assert f"hold a value that is not finite{' ' + where if where else ''}    FAIL" in _line(made, failing), made.text()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_pass_of_another_stack_is_held_to_the_bytes_of_decode_steps_of_the_reference_stack(monkeypatch):
    """Every block of a pass of the session of the route is a reference chain, on its provider stack too: on the CPU no
    kernel row of a pass serves.  So where the decode steps run on the reference stack and
    the prompt of the session of the route goes through passes alone, the byte lines are gated whatever stack that
    session is of: all seven lines are judged, and a pass that leaves a row a little off fails its line instead of
    being reported.  A part of one token is a decode step of the session's own stack: with one, the byte lines are
    reported again, and the reason is on the line.  (The decode step of that session is on provider rows served by
    stand-ins that run the reference's own arithmetic; its passes run on reference chains alone.)"""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    decode, passes = _pair(2, 140, stack="fe-cublas", kernels="passes")
    assert passes.step_kernels() and not passes.pass_blocks()["kernels"] and decode.step_kernels() == []
    byte_lines = ["recurrent state", "history", "attention cache", "last rows", "first new token"]
    prompts = _prompts(2, 128, seed=5)
    checks = tie_out.prompt_checks(passes, decode, prompts)
    assert checks.ok and checks.judged == 7 and set(_verdicts(checks).values()) == {"PASS"}, checks.text()
    assert checks.lines[0].endswith("a prompt of 128 tokens fed as 128 tokens; 3 layers)") and all(
        "byte-identical    PASS" in _line(checks, name) for name in byte_lines
    )

    prompt_pass = QwenDense.prompt_pass

    def a_little_off(self, call, weights, state, ids, tokens):
        out = prompt_pass(self, call, weights, state, ids, tokens)
        state.pass_hidden.add_(0.25)
        return out

    monkeypatch.setattr(QwenDense, "prompt_pass", a_little_off)
    wrong = tie_out.prompt_checks(passes, decode, prompts)
    monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
    assert not wrong.ok and [name for name, verdict in _verdicts(wrong).items() if verdict == "FAIL"] == ["last rows"], wrong.text()

    # the same prompt in a call of 127 tokens and a call of one: its last part is a decode step of the session's own stack
    calls = [[prompt[:127] for prompt in prompts], [prompt[127:] for prompt in prompts]]
    mixed = tie_out.prompt_checks(passes, decode, calls)
    verdicts = _verdicts(mixed)
    assert mixed.ok and mixed.judged == 2 and (verdicts["parts"], verdicts["position"]) == ("PASS", "PASS"), mixed.text()
    assert mixed.lines[0].endswith("a prompt of 128 tokens fed as 127 tokens + 1 decode step; 3 layers)"), mixed.lines[0]
    assert [verdicts[name] for name in byte_lines] == ["REPORTED"] * 5
    assert all("byte-identical (not gated: a part of one token is a decode step on kernels)" in _line(mixed, name) for name in byte_lines)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_byte_gate_is_read_from_the_plans_and_not_from_the_names_of_the_stacks(monkeypatch):
    """What gates the byte lines is what ran by the plans of the two sessions (``Session.step_kernels``), never the name of a
    stack.  A provider stack whose overrides put every block of its decode step on the reference row runs reference
    chains alone: its lines are gated -- as the decode steps of the comparison, and as a part of one token of the
    session of the route -- and a wrong pass fails its line there instead of being reported.  The other way round, a
    session named for the reference stack whose decode step is on provider rows is not gated byte for byte: its
    lines are ``REPORTED``, never ``PASS``."""
    from model_samples import blocks, tie_out
    from model_samples.qwen_dense import QwenDense

    rows = blocks.parse_overrides(list(REFERENCE_ROWS))
    byte_lines = ["recurrent state", "history", "attention cache", "last rows", "first new token"]
    prompts = _prompts(2, 128, seed=5)
    prompt_pass = QwenDense.prompt_pass

    def planted(spoil, passes, decode, fed):
        def wrong(self, call, weights, state, ids, tokens):
            out = prompt_pass(self, call, weights, state, ids, tokens)
            spoil(state)
            return out

        monkeypatch.setattr(QwenDense, "prompt_pass", wrong)
        made = tie_out.prompt_checks(passes, decode, fed)
        monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
        return made

    # the decode steps of a provider stack, every block on its reference row
    decode, passes = _pair(2, 140, decode_more={"stack": "fe-cublas", "overrides": rows})
    assert decode.stack == "fe-cublas" and decode.step_kernels() == []
    checks = tie_out.prompt_checks(passes, decode, prompts)
    assert checks.ok and checks.judged == 7 and set(_verdicts(checks).values()) == {"PASS"}, checks.text()
    wrong = planted(lambda state: state.pass_hidden.add_(0.25), passes, decode, prompts)
    assert not wrong.ok and [name for name, verdict in _verdicts(wrong).items() if verdict == "FAIL"] == ["last rows"], wrong.text()

    # a part of one token of a provider stack whose decode step is on its reference rows: gated too
    decode, passes = _pair(2, 140, stack="fe-cublas", overrides=rows)
    assert passes.stack == "fe-cublas" and passes.step_kernels() == []
    calls = [[prompt[:127] for prompt in prompts], [prompt[127:] for prompt in prompts]]
    mixed = tie_out.prompt_checks(passes, decode, calls)
    assert mixed.ok and mixed.judged == 7 and set(_verdicts(mixed).values()) == {"PASS"}, mixed.text()
    assert mixed.lines[0].endswith("a prompt of 128 tokens fed as 127 tokens + 1 decode step; 3 layers)"), mixed.lines[0]

    def a_state_a_little_off(state):
        state.layers[0].state[1, 0, 0, 0] += 0.5

    wrong = planted(a_state_a_little_off, passes, decode, calls)
    assert not wrong.ok and _verdicts(wrong)["recurrent state"] == "FAIL", wrong.text()

    # a session named for the reference stack whose decode step is on provider rows: reported, not gated
    decode, passes = _pair(2, 140, kernels="decode")
    assert decode.stack == "reference" and len(decode.step_kernels()) == 6
    named = tie_out.prompt_checks(passes, decode, prompts)
    verdicts = _verdicts(named)
    assert named.ok and named.judged == 2 and [verdicts[name] for name in byte_lines] == ["REPORTED"] * 5, named.text()
    assert all("byte-identical (not gated: the decode steps run on kernels)" in _line(named, name) for name in byte_lines)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_chunk_border_off_by_one_fails_the_parts_line(monkeypatch):
    """A prompt in two calls of 30 and 98 tokens whose second call is cut one token behind the page border -- parts of 35 and
    63 where the rule has 34 and 64.  On the reference stack every part leaves the bytes of its tokens, so no byte
    line can see it: the ``parts`` line holds the parts against the rule written out a second time, and fails alone.
    A session that says other tokens per call than it was fed fails the same line."""
    from model_samples import loop, tie_out

    decode, passes = _pair(2, 140)
    whole = _prompts(2, 128, seed=3)
    calls = [[prompt[:30] for prompt in whole], [prompt[30:] for prompt in whole]]
    cut = loop.prompt_chunks
    monkeypatch.setattr(
        loop, "prompt_chunks", lambda position, tokens, chunk, page: [(30, 35), (65, 63)] if position == 30 else cut(position, tokens, chunk, page)
    )
    checks = tie_out.prompt_checks(passes, decode, calls)
    verdicts = _verdicts(checks)
    assert not checks.ok and "fed as 30 + 35 + 63 tokens" in checks.lines[0], checks.text()
    assert [name for name, verdict in verdicts.items() if verdict == "FAIL"] == ["parts"], checks.text()
    monkeypatch.setattr(loop, "prompt_chunks", cut)
    assert tie_out.prompt_checks(passes, decode, calls).ok
    # the tokens of every call are part of what the line holds
    prefill = loop.Session._prefill_passes

    def miscounted(self, ids):
        out = prefill(self, ids)
        self.prompt_record.calls[-1] += 1
        return out

    monkeypatch.setattr(loop.Session, "_prefill_passes", miscounted)
    checks = tie_out.prompt_checks(passes, decode, calls)
    assert not checks.ok and [name for name, verdict in _verdicts(checks).items() if verdict == "FAIL"] == ["parts"]


# ---------------------------------------------------------------------- the checks of a run, and its traced pass
def _run(sequences=2, tokens=70, steps=6, capacity=None, **more):
    """A run of a session of the route: a prompt in passes and ``steps`` decode steps.  -> the session and its prompts."""
    _, session = _pair(sequences, tokens + steps + 2 if capacity is None else capacity, **more)
    prompts = _prompts(sequences, tokens)
    ids = session.prefill(prompts)
    for _ in range(steps):
        ids = session.step(ids)
    return session, prompts


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_checks_of_a_run_feed_its_prompt_by_its_route(monkeypatch):
    """``tie_out.run_checks`` on a run whose prompt was fed in passes.  The record of such a session holds the steps behind
    the prompt, so every replay of the checks -- the session's own and the reference stack's -- first feeds the kept
    prompt again by the route, in the parts the run fed it in and launched from Python, and the steps then stand on
    what that leaves.  ``replay`` holds the row of every part with the steps: the logits and the ids behind it, the
    first new token among them.  The first line names the prompt and its parts, and a line under ``tokens`` says what
    the two lines above it did not look at.  ``prompt_tokens`` is not read: the prompt is the one the session kept,
    and a judged position is a step behind it, printed with the position it stands at.  A replay that leaves the
    prompt out, and a row of a part that is not what the replay computes, each fail ``replay``."""
    from model_samples import loop, tie_out

    session, prompts = _run()
    fed, feed = [], loop.Session._feed_parts
    monkeypatch.setattr(
        loop.Session, "_feed_parts", lambda self, ids, parts, python=False: fed.append((self, list(parts), python)) or feed(self, ids, parts, python)
    )
    checks = tie_out.run_checks(session, prompt_tokens=70)
    assert checks.ok, checks.text()
    assert checks.lines[0] == "checks (2 sequences, 6 steps: 6 decode; behind a prompt of 70 tokens fed as 70 tokens)"
    assert checks.lines[1] == "  replay            ids and logits byte-identical on a second run from a fresh state    PASS"
    assert "14 of 14 greedy tokens equal to the reference stack's" in _line(checks, "tokens"), "the row of the part and six steps, of two sequences"
    assert [(parts, python) for _, parts, python in fed] == [([(0, 70)], True)] * 2, "the session's replay and the reference stack's, each by the route"
    assert fed[0][0] is session and fed[1][0] is not session and fed[1][0].prefill_route == ROUTE and fed[1][0].stack == "reference"
    assert (session.state.position, session.record.count, session.prompt_record.count) == (0, 0, 0), "the checks leave the session reset"
    assert checks.lines.index(f"    {tie_out.PASSES_NOT_HELD}") == [line[:10] for line in checks.lines].index("  tokens  ") + 1
    assert tie_out.PASSES_NOT_HELD.startswith("the prompt's passes: fed again by the route in the replay and by the reference stack, so a pass is not held")
    # judged positions are steps behind the prompt; what the caller says of the prompt's length is not read
    session, _ = _run()
    judged = tie_out.run_checks(session, prompt_tokens=3, positions=(0, 5))
    assert judged.ok and judged.positions == (0, 5), judged.text()
    assert judged.lines[0] == (
        "checks (2 sequences, 6 steps replayed: 6 decode; blocks judged at steps 0, 5 behind the prompt (positions 70, 75); tokens on the first 6 steps; "
        "behind a prompt of 70 tokens fed as 70 tokens)"
    )

    # a replay of the checks that leaves the prompt out: the steps then stand on a zero state
    session, _ = _run()
    monkeypatch.setattr(session, "_feed_parts", lambda ids, parts, python=False: None)
    failed = tie_out.run_checks(session, prompt_tokens=70)
    verdicts = _verdicts(failed)
    assert not failed.ok and verdicts["replay"] == "FAIL" and verdicts["tokens"] == "PASS", failed.text()
    # a row of a part that the replay does not compute: one logit of the first new token
    session, _ = _run()
    session.prompt_record.logits[0, 0, 0] += 1.0
    failed = tie_out.run_checks(session, prompt_tokens=70)
    assert not failed.ok and _verdicts(failed)["replay"] == "FAIL", failed.text()
    # a prompt of a pass and a decode step, with a second reference: the same lines
    session, _ = _run(sequences=16, tokens=65, steps=3)
    checks = tie_out.run_checks(session, prompt_tokens=65, second_reference=True)
    assert checks.ok and checks.lines[0] == "checks (16 sequences, 3 steps: 3 decode; behind a prompt of 65 tokens fed as 64 tokens + 1 decode step)"
    # a token stream is a record from the first token: the record of such a session is not one
    session, _ = _run()
    with pytest.raises(ValueError, match="the record of a session on route prompt-pass holds the steps behind its prompt alone"):
        tie_out.Stream.of(session)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_checks_of_a_run_do_not_hold_a_pass_against_decode_steps(monkeypatch):
    """What ``tie_out.run_checks`` cannot see on a run whose prompt was fed in passes, pinned as that: its replay and the
    reference stack's both feed the prompt by the route, so a pass that leaves something wrong -- here the recurrent
    states not handed over -- is wrong alike on both sides and every line of the run's checks holds.  The comparison
    of the two routes is what holds a pass against decode steps, and it fails on the line of that item."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    spoil, failing = WRONG_LOOPS["the recurrent state is not handed over"]
    prompt_pass = QwenDense.prompt_pass

    def wrong(self, call, weights, state, ids, tokens):
        before = [tuple(t.clone() for t in layer.tensors()) for layer in state.layers]
        out = prompt_pass(self, call, weights, state, ids, tokens)
        spoil(state, before)
        return out

    monkeypatch.setattr(QwenDense, "prompt_pass", wrong)
    decode, session = _pair(2, 80)
    prompts = _prompts(2, 70)
    ids = session.prefill(prompts)
    for _ in range(6):
        ids = session.step(ids)
    own = tie_out.run_checks(session, prompt_tokens=70)
    assert own.ok and f"    {tie_out.PASSES_NOT_HELD}" in own.lines, own.text()
    against = tie_out.prompt_checks(session, decode, prompts)
    assert not against.ok and [name for name, verdict in _verdicts(against).items() if verdict == "FAIL"] == [failing], against.text()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_traced_pass_feeds_the_prompt_by_the_route(monkeypatch):
    """The traced pass of a run whose prompt was fed in passes: in front of the window the kept prompt is fed again from a
    zero state by the route -- in the run's parts, launched from Python, ended by a host read -- and the traced steps
    are the first steps behind it, each from where the last stood.  No call of a pass is in a traced step's log, and
    the run's own state, record and prompt record are put back.  (A stand-in for the profiler runs the steps.)"""
    from model_samples import loop, tie_out

    session, _ = _run(sequences=16, tokens=65, steps=5, check_kernels=True)
    state, record, prompt = session.state, session.record, session.prompt_record
    held = (prompt.count, list(prompt.parts), prompt.logits[:2].clone())
    fed, read, feed = [], [], loop.Session._feed_parts

    def feeding(self, ids, parts, python=False):
        fed.append((list(parts), python, self.state.position, self.state is state))
        return feed(self, ids, parts, python)

    def stand_in(step, count, device=None, records=None, **more):
        for index in range(count):
            step(index)
            read.append(session.state.position)
        return None, "a stand-in ran the steps"

    monkeypatch.setattr(loop.Session, "_feed_parts", feeding)
    monkeypatch.setattr(loop, "trace_steps", stand_in)
    session.trace(4)
    assert fed == [([(0, 64), (64, 1)], True, 0, False)], "the prompt once, by the route, from a zero state of the pass's own"
    assert read == [66, 67, 68, 69], "the traced steps are the first steps behind the prompt"
    traced = session.traced
    calls = session.model.calls_per_step()
    assert [len(log) for log in traced.call_log] == [calls] * 4 and traced.missing == "a stand-in ran the steps"
    assert not any(call.block in ("linear_attention.prompt", "attention.prompt") for log in traced.call_log for call in log)
    assert session.state is state and session.record is record and session.prompt_record is prompt
    assert (prompt.count, prompt.parts) == held[:2] and _same(prompt.logits[:2], held[2]) and state.position == 70
    own = tie_out.run_checks(session, prompt_tokens=65)
    assert (
        own.ok and "    the prompt's passes: 65 tokens fed as 64 tokens + 1 decode step in front of the traced window, their kernels not observed" in own.lines
    )


# ---------------------------------------------------------------------- what the route refuses
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_what_the_route_refuses():
    """Each refusal is a ``ValueError`` that names what is asked, in front of the first block call.  Where the session is
    built: more sequences than a pass of one page has rows for (the sentence names route ``decode-step``), draft tokens
    without a drafter, a session of several tokens per sequence, a family without a prompt pass.  At ``prefill``: an
    empty prompt, prompts of several lengths, a prompt behind the first step, a prompt past the capacity.  At the pass
    itself (``QwenDense.prompt_pass``): fewer than two tokens, more rows than a pass has, ids that are not ``sequences
    x tokens`` rows, a chunk past the capacity, a state behind a verify step."""
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import QwenDense
    from model_samples.state import DecodeState

    model = _tiny_model()
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(stack="reference", device="cpu", capacity=80, prefill=ROUTE)
    built = {
        "129 sequences": (dict(sequences=129), r"it serves 1 to 128 sequences; got sequences=129 \(route decode-step feeds any number\)"),
        "17 sequences in smaller passes": (
            dict(sequences=17, pass_rows=GATED_ROWS),
            r"at 1,024 rows a pass at most: it serves 1 to 16 sequences; got sequences=17",
        ),
        "draft tokens without a drafter": (
            dict(draft_tokens=2),
            r"feeds the prompt of a session with draft tokens where the session has a drafter \(drafter=\)",
        ),
        "several tokens per sequence": (dict(tokens=3), "a session of 3 tokens per sequence feeds no prompt"),
    }
    for what, (more, sentence) in built.items():
        with pytest.raises(ValueError, match=sentence):
            Session(model, text, **common, **more)
    assert Session(model, text, sequences=16, **common).pass_chunk == 8 * PAGE and Session(model, text, **common).pass_chunk == 8192
    assert (
        Session(model, text, sequences=16, pass_rows=GATED_ROWS, **common).pass_chunk == PAGE
        and Session(model, text, pass_rows=GATED_ROWS, **common).pass_chunk == 1024
    )

    class WithoutAPass(QwenDense):
        pass_model = None

    with pytest.raises(ValueError, match="which this family of models does not have; route decode-step feeds any prompt"):
        Session(_tiny_model(cls=WithoutAPass), text, **common)
    with pytest.raises(ValueError, match="prefill"):
        Session(model, text, stack="reference", device="cpu", prefill="another-route")

    _, session = _pair(2, 40)
    calls = session._calls
    fed = {
        "an empty prompt": (
            [torch.zeros(0, dtype=torch.int64)] * 2,
            r"route prompt-pass feeds the prompts in lockstep: they need one non-zero length; got \[0\]",
        ),
        "two lengths": ([torch.zeros(3, dtype=torch.int64), torch.zeros(4, dtype=torch.int64)], r"one non-zero length; got \[3, 4\]"),
        "one prompt for two sequences": ([torch.zeros(3, dtype=torch.int64)], "this session has 2 sequences; got 1 prompts"),
        "a prompt past the capacity": (_prompts(2, 41), "the session was built for 40 positions per sequence"),
    }
    for what, (prompts, sentence) in fed.items():
        with pytest.raises(ValueError, match=sentence):
            session.prefill(prompts)
        assert session._calls == calls and session.state.position == 0 and session.prompt_record.prompt is None, what
    ids = session.step(session.prefill(_prompts(2, 6)))
    calls = session._calls
    with pytest.raises(ValueError, match="feeds the prompt of a session before its first step: this session stands at position 7 behind a prompt of 6 tokens"):
        session.prefill(_prompts(2, 6))
    assert session._calls == calls and session.state.position == 7 and session.read(ids)

    # the pass itself, on a state of its own: nothing is called and nothing moves
    kinds, made = model.geometry.layer_kinds, []
    state = DecodeState(kinds, 2, 16, model.state_shapes(), "cpu")
    weights = session.weights

    def call(*arguments):
        made.append(arguments)
        raise AssertionError("a refused pass calls no block")

    ids = torch.zeros(8, dtype=torch.int32)
    passes = {
        "one token": ((state, ids[:2], 1), r"a prompt pass feeds two tokens per sequence or more \(a chunk of one token is a decode step"),
        "no whole number of tokens": ((state, ids[:2], True), "got tokens=True"),
        "more rows than a pass has": (
            (state, torch.zeros(8194, dtype=torch.int32), 4097),
            "a prompt pass has 8,192 rows at most; 2 sequences x 4097 tokens per sequence are 8,194",
        ),
        "ids of other rows": ((state, ids[:7], 4), r"feeds 8 ids, sequence by sequence; got \(7,\)"),
        "ids of two axes": ((state, ids.view(2, 4), 4), r"got \(2, 4\)"),
        "a chunk past the capacity": (
            (state, torch.zeros(34, dtype=torch.int32), 17),
            "a prompt pass of 17 tokens from position 0 ends past the 16 positions of this state",
        ),
    }
    verified = DecodeState(kinds, 2, 16, model.state_shapes(), "cpu", tokens=3)
    verified.verify_steps = 1
    passes["a state behind a verify step"] = ((verified, ids, 4), "in front of its first verify step")
    for what, (arguments, sentence) in passes.items():
        with pytest.raises(ValueError, match=sentence):
            model.prompt_pass(call, weights, *arguments)
        assert made == [] and arguments[0].position == 0 and arguments[0].pass_hidden is None, what


# ---------------------------------------------------------------------- the table, the memory, the report
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_table_and_the_memory_arithmetic_of_a_session_with_a_pass(monkeypatch):
    """A session of the route prints, under the table of its step, one line and the table of a pass at its full chunk; the
    plan of a pass is one of the session's plans, so what the load keeps follows it; a part of another size gets a
    plan of its own at its first pass.  The need of its run holds the record of the prompt's parts -- the session's,
    and for its checks their copy and one per reference stack; none of those on the reference stack -- and the working
    memory of one full pass (the family's arithmetic), and the memory sentence carries the difference."""
    import model_samples
    from model_samples import blocks, loop
    from model_samples.qwen_dense import QwenDense

    decode, passes = _pair(2, 200)
    table = passes.plan_table().splitlines()
    step, chunk = decode.plan_table().splitlines(), passes.plan_table().splitlines()
    assert table[: len(step)] == step, "the table of the step, as a session without a pass prints it"
    line = table[len(step)]
    assert line == (
        "the prompt of this session goes through prompt passes of up to 512 tokens per sequence, 24 block calls a pass (a part of one token is a decode "
        "step); it keeps 2 rows of the prompt's parts for its checks.  A pass runs on these rows:"
    )
    assert table[len(step) + 1] == (
        "served by (decided before the load from model_samples/qwen_dense/configs.py; stack reference, 2 sequences x 512 tokens per sequence, cc 0.0)"
    )
    assert len(chunk) == len(step) + 1 + 15 and table[-2] == "  by provider: fallbacks 8 (PyTorch chains 8) | PyTorch 2"
    assert (passes.pass_chunk, passes.prompt_record_rows(), list(passes.pass_plans)) == (512, 2, [512])
    assert decode.pass_model is None and decode.pass_plans == {}
    assert passes.pass_plans[512] in passes._plans() and [tokens for _, tokens in passes._kinds()] == [512, 1]
    passes.prefill(_prompts(2, 70))
    assert list(passes.pass_plans) == [512, 70] and passes.pass_plan(70) is passes.pass_plans[70], "a part of another size: its plan at its first pass"
    assert any(name.startswith("compile") for name in passes.stages.seconds) is False, "reference chains compile nothing"

    # the arithmetic of the family, at the published widths
    full = QwenDense()
    g = full.geometry
    assert full.prompt_record_bytes(4, 10) == 10 * 4 * (2 * g.vocab + 8)
    rows = 1024  # the widest reference multiply of a pass and the row sets beside it, with a tenth of headroom
    gate_up = 8 * 8192 * g.hidden + 8 * rows * 8192 + 16 * rows * g.mlp + 10 * rows * g.hidden
    down = 8 * g.hidden * g.mlp + 8 * rows * g.hidden + 8 * rows * g.hidden + 10 * rows * g.mlp
    assert down > gate_up and full.pass_bytes(4, 256) == full.pass_bytes(1, 1024) == int(1.1 * (down + 20 * rows * g.hidden + 5 * rows * g.mlp))
    assert 1.1 * (1 << 30) < full.pass_bytes(1, 1024) < 1.3 * (1 << 30), "about 1.2 GiB for a pass of 1,024 rows on reference chains"
    assert full.pass_bytes(1, 2) < full.pass_bytes(1, 64) < full.pass_bytes(16, 64) and full.pass_bytes(1, 2) > 8 * g.hidden * g.mlp
    # a session of 200 positions feeds passes of 200 tokens per sequence at most, whatever a full chunk is: that pass is what it counts
    assert decode._pass_bytes() == 0 and passes._pass_bytes() == passes.model.prompt_record_bytes(2, 2) + passes.model.pass_bytes(2, 200)

    # through the sentence, on stated facts of a GPU: a run on the route against the same run on decode steps
    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    text = model_samples.TextIO.synthetic(g.vocab)
    needs, sessions = {}, {}
    for stack in ("reference", "native"):
        for route in loop.PREFILL_ROUTES:
            asked = []
            monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more, asked=asked: asked.append(need) or "sentence")
            sized = {"pass_rows": GATED_ROWS} if route == ROUTE else {}  # passes of 1,024 rows: 256 tokens at four sequences
            session = model_samples.Session(full, text, sequences=4, stack=stack, device="cuda:0", capacity=600, prefill=route, **sized)
            assert session.plan_table().splitlines()[-1].strip() == "sentence"
            needs[stack, route], sessions[stack, route] = asked[0], session
    routed = sessions["reference", ROUTE]
    assert (routed.pass_chunk, routed.prompt_record_rows()) == (256, 4)
    assert needs["reference", ROUTE] - needs["reference", "decode-step"] == routed._pass_bytes() == full.prompt_record_bytes(4, 4) + full.pass_bytes(4, 256)
    # a provider stack: the record three times (the run's, the checks' copy, one reference stack's), one pass, and the bf16
    # copies of the weights a step keeps on their stored format alone -- the reference chains of a pass multiply on copies
    routed, plain = sessions["native", ROUTE], sessions["native", "decode-step"]
    assert routed._pass_bytes(1) == 3 * full.prompt_record_bytes(4, 4) + full.pass_bytes(4, 256)
    assert routed._pass_bytes(2) - routed._pass_bytes(1) == full.prompt_record_bytes(4, 4), "a second reference stack: one record more"
    # ... but those a kernel multiplies on in the step AND in every pass: the down multiply's and the head's (the library), and the
    # gate / up's (the entry: up to 64 rows on the step's rows, above them on the interim row) stay on their stored format
    assert (
        set(routed.uncopied_weights()) == {"mlp.gate_up", "mlp.down", "output_head"} < set(plain.uncopied_weights())
    ), "a bf16 copy of every weight a chain of a pass reads"
    copies = full.memory_bytes(4, 600, **routed._kept(), **routed._paged()) - full.memory_bytes(4, 600, **plain._kept(), **plain._paged())
    assert needs["native", ROUTE] - needs["native", "decode-step"] == routed._pass_bytes(1) + copies
    assert (
        14 < copies / (1 << 30) < 16
    ), "the published model: the copies the chains of a pass still read (51 to 52 GiB with the gate / up's, the down multiply's and the head's)"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_first_token_line_names_the_parts():
    """The report of a run on the route: the ``first token`` line names the route and the parts the prompt was fed in -- a
    part of two tokens or more is one pass, never ``x one step`` -- and stays no time to first token of record.  A
    session that feeds decode steps prints the line it printed."""
    decode, passes = _pair(16, 140)
    prompts = _prompts(16, 129)
    decode.prefill(prompts)
    passes.prefill(prompts)
    line = passes.report().text().splitlines()[1]
    assert line.startswith(
        "first token           reduced model: prefill route: prompt pass, 129 tokens as 2 x 64 tokens + 1 decode step; not a time to first token of record ("
    )
    assert (
        decode.report()
        .text()
        .splitlines()[1]
        .startswith("first token           reduced model: prefill route: decode step, 129 tokens x one step; not a time to first token of record (")
    )
    passes.reset(fresh=True)
    passes.prefill(_prompts(16, 5))
    assert "prefill route: prompt pass, 5 tokens as 5 tokens; not a time" in passes.report().text().splitlines()[1]
