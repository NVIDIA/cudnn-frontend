# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the largest prompt pass of the model sample (``samples/models``): a pass has up to 8,192 rows, so a prompt
of one sequence of 8,192 tokens is ONE pass (``Session(prefill="prompt-pass")``).  The host tests of that pass are
``test/python/misc/test_model_samples_prompt_rows.py``; here it runs on the device, at the published layer widths.

Every cell is a small program in a fresh interpreter (the helper of ``test_model_sample_qwen_dense``), on seeded
weights, two layers:

* **the reference stack** -- one pass of 8,192 rows against the same prompt in eight passes of 1,024 rows
  (``tie_out.pass_size_checks``): every line byte for byte on the device.  A pass of up to 1,024 rows is held to the
  decode steps of its tokens (the prompt-pass cells of ``test_model_sample_qwen_dense``), so the eight passes are, and
  the one pass is held to them.  The measured peak of the pass is inside the allowance the memory sentence counts for
  it, and what is refused beyond 8,192 rows is refused on the device as on the host.
* **the reference stack, with a drafter** -- a session with draft tokens and a drafter feeds the same prompt as one pass
  with ONE call of its drafter of 8,191 rows behind it, a second one on the load in eight passes of 1,024 rows, each
  with its call of 1,023 rows (``tie_out.drafted_prompt_checks`` with a session on the route on both sides): the
  model's state, the last row, the first new token, the drafter's cache behind the prompt and the windows, the greedy
  ids, the kept counts and the drafter's proposals of the steps of speculative decoding behind it, byte for byte and
  id for id on the device.  Passes of up to 1,024 rows with a drafter are held to the decode steps of their tokens
  on the host (``test/python/misc/test_model_samples_prompt_drafts.py``, which also runs this cell's comparison on
  the CPU at tiny widths); no cell holds them to decode steps on a device.
* **the sample's stack** -- the same prompt as one pass, twelve decode steps on the kernels of the stack behind it under
  the run's own checks, and the pass against the eight smaller ones.  Where every block of a pass is a reference
  chain on this stack too, all seven lines are gated byte for byte.  Where a kernel row serves a block of a pass (on
  compute capability 10.0, 10.3 and 10.7: the recurrence of a linear-attention layer on cuDNN Frontend's operation, and the
  attention layer on ``cudnn.GatedAttentionBlockFwd`` -- ``BLOCK_CLASSES``) they are too: both sides are fed with
  the chain's result going on, every kernel row is judged in its band at every call of both sizes, and the one pass
  as the run makes it is held to the smaller ones on the line ``hand-over`` -- and, with the block, by its ids on
  the line ``next token``, one more gated line.
* **against decode steps** (``L1``) -- the pass of 8,192 rows held directly to 8,192 decode steps of the reference stack
  on the same load, the form the smaller passes are held in; and four sequences of 2,048 tokens against eight passes
  of 256.

Every cell takes the GPU alone (``gpu_exclusive``).  The memory sentence of a cell's run asks for about 11.1 GiB on the
stack ``reference`` and about 12.1 GiB on the stack ``native``, and it is a reading of what is free when the run is
planned: a cell of another worker that is planned beside it reads the same free memory, both are let through, and the
one that allocates later runs out of memory inside its load or its pass.  On a GPU of 16 GiB that the workers of one
run share, no second cell of a model sample fits beside one of these, so the reading has to last from the plan to the
last pass.  With the GPU to itself a cell still declines by its own ``SKIP`` where what is free does not hold its run
-- skipped is uncovered, not passing.  A host case holds the marker on every cell.

Every cell prints its run's lines to the test's captured output (``-rP`` shows them for a passing cell): the measured
peak and the seconds of a pass are read there.  They are functional figures, not a time to first token of record."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

# the GPU alone, from setup to teardown (the protocol lock of conftest.py), and one group where tests are distributed by group
pytestmark = [pytest.mark.gpu_exclusive(own_device=True), pytest.mark.xdist_group(name="gpu_exclusive")]

LINES = ("parts", "position", "recurrent state", "history", "attention cache", "last rows", "first new token")
BYTE_LINES = LINES[2:]
#: the classes on which a row of the gated attention block serves the attention layer of a pass of the sample's stack (the cells
#: of the block in ``test_model_sample_qwen_dense``): there the pass against smaller passes is held by the ids and by the block's
#: own lines.  A list of this module's own, on purpose not read from the row.  A host cell of ``test_model_sample_qwen_dense``
#: (``test_the_class_lists_of_the_pass_cells_are_the_classes_the_kernel_rows_of_a_pass_name``) holds it to the classes the kernel
#: rows of a pass name: a list that differs from the rows fails there, without a GPU, and the cell of the sample's stack, where
#: it runs, on a GPU of the class the two differ in
BLOCK_CLASSES = ((10, 0), (10, 3), (10, 7))

ROWS_PROGRAM = """
import faulthandler, sys, time
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, tie_out
from model_samples.blocks import DeviceFacts, plan
from model_samples.qwen_dense import QwenDense, configs
from model_samples.state import DecodeState

STACK, SEQUENCES, TOKENS, STEPS, SMALLER_ROWS, DIRECT = {stack!r}, {sequences}, {tokens}, {steps}, {smaller_rows}, {direct}


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"[rows] {{name}}: {{text}}    {{'PASS' if held else 'FAIL'}}")
    return bool(held)


def refused(what, sentence, ask, kinds=(ValueError,)):
    try:
        ask()
    except kinds as error:
        return hold("refused", sentence in str(error), f"{{what}}: {{str(error)[:150]}}")
    return hold("refused", False, f"{{what}}: it was not refused")


model = QwenDense.reduced()
text = model_samples.TextIO.synthetic(model.geometry.vocab)
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (TOKENS,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
common = dict(sequences=SEQUENCES, stack=STACK, device="cuda:0", capacity=TOKENS + STEPS + 2)
# the session of the route at the family's rows -- on the sample's stack it records its step, as a default run does --, one that
# feeds the same prompt in passes of SMALLER_ROWS rows at most and, where the pass is held to them directly, one that feeds decode steps
session = model_samples.Session(model, text, prefill="prompt-pass", capture=STACK != "reference", **common)
smaller = model_samples.Session(model, text, share=session, prefill="prompt-pass", pass_rows=SMALLER_ROWS, **common)
decode = model_samples.Session(model, text, share=session, **common) if DIRECT else None
others = [smaller] if decode is None else [smaller, decode]
try:
    say(session.plan_table(others))
    if session.check_kernels:
        say(census.table(session.plan))
except NotImplementedError as error:
    say(f"[rows] SKIP {{error}}")
    raise SystemExit(0)
say(f"[rows] {{model_samples.check_environment().header()}}")
session.load()
for other in others:
    other.load()
say(f"[rows] {{session.stages.line()}}")
rows = SEQUENCES * session.pass_chunk
passed = hold("rows of a pass", rows == configs.PASS_ROWS and session.pass_chunk == TOKENS, f"{{SEQUENCES}} x {{session.pass_chunk}} tokens per sequence are {{rows}} rows")
unobserved = ""
if STACK == "reference":
    # the working memory of the pass against the family's allowance: what PyTorch held at most, beyond what it held in front
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    session.prefill(prompts)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() - held
    fed = session.prompt_record.parts
    allowance = model.pass_bytes(SEQUENCES, fed[0][1])
    text_ = f"a pass of {{SEQUENCES * fed[0][1]}} rows took {{peak / 2**20:.0f}} MiB beyond what was held; the family's allowance is {{allowance / 2**20:.0f}} MiB"
    passed = hold("memory of a pass", fed == [(0, TOKENS)] and 0 < peak <= allowance, text_) and passed
    say(f"[rows] seconds of a pass: {{seconds:.1f}} s for one pass of {{rows}} rows launched from Python (a functional figure, no time to first token of record)")
    say(session.report().text().splitlines()[1])
else:
    # a run: the prompt as one pass, the decode steps behind it, the traced steps, the report and the session's own checks
    ids = session.prefill(prompts)
    session.read(ids)
    for _ in range(STEPS):
        ids = session.step(ids)
        session.read(ids)
    session.read_tail()
    session.trace(16)
    say(session.report().text())
    own = tie_out.run_checks(session, prompt_tokens=TOKENS)
    say(own.text())
    passed = own.ok and passed
    unobserved = own.unobserved
# the pass against smaller passes, both fed from a fresh state: both sides go on with reference chains (a kernel row of a pass is judged
# on lines of its own), so every line is gated: seven.  Where a row of the gated attention block serves the attention layer of a side -- read
# from the rows of the plans both sides resolved -- the ids of the larger passes as the run feeds them are a gate of their own: one more
sizes = tie_out.pass_size_checks(session, smaller, prompts)
say(sizes.text())
on_the_block = any(row.band in tie_out.EXACT_IDS_BANDS for side in (session, smaller) for plan in side.pass_plans.values() for _, _, _, row, _ in plan.parts())
judged = 7 + on_the_block
passed = hold("lines of the two pass sizes", sizes.ok and sizes.judged == judged, f"{{sizes.judged}} lines gated, {{judged}} by the plans of the passes") and passed
if decode is not None:
    # ... and against the decode steps of its tokens
    against = tie_out.prompt_checks(session, decode, prompts)
    say(against.text())
    passed = passed and against.ok and against.judged == 7
# what is refused beyond the rows of a pass, in front of the first block call
made = []


def call(*arguments):
    made.append(arguments)
    raise AssertionError("a refused pass calls no block")


for sequences, tokens in ((1, 8193), (2, 4097), (16, 513), (128, 65)):
    state = DecodeState(model.geometry.layer_kinds, sequences, 16, model.state_shapes(), "cuda:0")
    ids = torch.zeros(sequences * tokens, dtype=torch.int32, device="cuda:0")
    sentence = f"a prompt pass has 8,192 rows at most; {{sequences}} sequence{{'s' if sequences > 1 else ''}} x {{tokens}} tokens per sequence are {{sequences * tokens:,}}"
    passed = refused(f"a pass of {{sequences}} x {{tokens}} rows", sentence, lambda: model.prompt_pass(call, session.weights, state, ids, tokens)) and passed
    passed = hold("refused", made == [] and state.position == 0 and state.pass_hidden is None, f"a pass of {{sequences}} x {{tokens}} rows called no block and moved nothing") and passed
passed = (
    refused(
        "a session of 129 sequences",
        "at 8,192 rows a pass at most: it serves 1 to 128 sequences; got sequences=129",
        lambda: model_samples.Session(model, text, prefill="prompt-pass", sequences=129, stack=STACK, device="cuda:0", capacity=80),
    )
    and passed
)
view = model.pass_model()
passed = (
    refused(
        "the plan of a pass of 1 x 8193 rows",
        "",
        lambda: plan(configs.PROMPT_PROVIDERS, view.regimes, DeviceFacts.probe("cuda:0"), 1, 8193, STACK, model=view),
        (NotImplementedError,),
    )
    and passed
)
if STACK != "reference" and passed and unobserved:
    say(f"[rows] RAN {{STACK}} stack (kernels not observed: {{unobserved}})")
else:
    say("[rows] PASS" if passed else "[rows] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _largest_pass(stack, sequences, tokens, steps=12, smaller_rows=1024, direct=False):
    """A session that feeds its prompt as one pass of 8,192 rows and one that feeds it in passes of ``smaller_rows`` rows, on one
    load, in a fresh interpreter (``ROWS_PROGRAM``): the run's lines.  ``direct``: a third session feeds decode steps,
    and the pass is held to them as well."""
    key = f"model sample qwen_dense prompt pass of 8,192 rows, {sequences} x {tokens} tokens, stack {stack}{', against decode steps' if direct else ''}"
    unobserved = f"RAN {stack} stack (kernels not observed: "
    fields = dict(stack=stack, sequences=sequences, tokens=tokens, steps=steps, smaller_rows=smaller_rows, direct=direct)
    out = area._program(ROWS_PROGRAM, "[rows]", key, "run with a prompt pass of 8,192 rows", unobserved, **fields)
    print(out)  # the run's lines, in the test's captured output
    return out


def _compared(out, first):
    """The lines of the comparison whose first line starts with ``first`` in a run's output: that line, and the seven by name."""
    lines = out.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(first))
    return lines[start], {line[2:20].strip(): line for line in lines[start + 1 : start + 8]}


def _held_byte_for_byte(out, first, header):
    found, lines = _compared(out, first)
    assert found == header, found
    assert list(lines) == list(LINES), list(lines)
    for name in LINES:
        assert lines[name].endswith("    PASS"), lines[name]
    assert all("byte-identical    PASS" in lines[name] for name in BYTE_LINES), [lines[name] for name in BYTE_LINES]
    return lines


def _held_on_the_block(lines):
    """Of the lines of a run whose passes of both sizes run their attention layer on the gated attention block, what the
    comparison of the two sizes holds of the block: the ids of the one pass as the run makes it, at the one part end
    both sides share, are those of the smaller passes (``next token``); and the block of either side, every call
    inside the band of its row: its four cosines above 0.999 (the branch, the gated output, the key rows and the
    value rows it wrote), the pool rows, the rest of the pool and the 8-bit operand byte for byte.  One call of the
    larger pass, eight of the smaller ones.  -> those three lines by name."""
    chosen = [line for line in lines if line.startswith("  next token  ")]
    assert chosen == [
        "  next token        the ids behind the prompt and behind every part end both sides share, 1 of 1, are those of the smaller passes    PASS"
    ], chosen
    start = next(index for index, line in enumerate(lines) if line.startswith("prompt passes against smaller prompt passes ("))
    served = [  # of the comparison of the two sizes: behind its first line
        line for index, line in enumerate(lines) if index > start and area.PASS_ROW_LINE.match(line) and line.startswith("    attention.prompt ")
    ]
    assert [area._block_calls(line) for line in served] == [1, 8], served
    for line in served:
        assert line.endswith("[band: attention_block_extend]  PASS"), line
        assert "the pool rows of a call those its attention read; the rest of the pool untouched; the 8-bit operand the cast of the gated output; " in line
        cosines = [float(value) for value in re.findall(r"cosine >= (-?[0-9.]+)", line)]  # the branch, the gated output, the key rows, the value rows
        assert len(cosines) == 4 and min(cosines) > 0.999, line
    return {"next token": chosen[0], "block of the larger passes": served[0], "block of the smaller passes": served[1]}


def _refusals(out):
    lines = [line for line in out.splitlines() if line.startswith("[rows] refused: ")]
    assert len(lines) == 10 and all(line.endswith("    PASS") for line in lines), lines
    assert sum("a prompt pass has 8,192 rows at most; " in line for line in lines) == 4
    assert any("a pass of 1 x 8193 rows: a prompt pass has 8,192 rows at most; 1 sequence x 8193 tokens per sequence are 8,193" in line for line in lines)
    assert any("it serves 1 to 128 sequences; got sequences=129" in line for line in lines)


DRAFTED_LINES = (
    "parts",
    "position",
    "model state",
    "last rows",
    "first new token",
    "drafter cache, prompt",
    "windows",
    "greedy ids",
    "kept counts",
    "draft proposals",
    "drafter cache, end",
    "acceptance",
)

DRAFTED_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import tie_out
from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

TOKENS, DRAFTED, NEW, SMALLER_ROWS = {tokens}, {drafted}, {new}, {smaller_rows}


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"[rows] {{name}}: {{text}}    {{'PASS' if held else 'FAIL'}}")
    return bool(held)


def calls_of(drafter):
    # what a drafter is called for behind the passes of its session from here on: (position, rows)
    written, write = [], drafter.write

    def counted(call, weights, cache, hidden, ids, position):
        written.append((position, hidden.shape[0]))
        return write(call, weights, cache, hidden, ids, position)

    drafter.write = counted
    return written


model = QwenDense.reduced()
text = model_samples.TextIO.synthetic(model.geometry.vocab)
prompt = torch.randint(0, model.geometry.vocab, (TOKENS,), generator=torch.Generator().manual_seed(0), dtype=torch.int32)
common = dict(sequences=1, stack="reference", device="cuda:0", capacity=TOKENS + NEW + DRAFTED, prefill="prompt-pass")
# a plain session, whose tokens behind the prompt the drafted tokens of a step are scheduled from, and two with a seeded drafter each on
# its load: one feeds the prompt as ONE pass, the other in passes of SMALLER_ROWS rows at most
plain = model_samples.Session(model, text, **common)
drafts = dict(share=plain, draft_tokens=DRAFTED)
session = model_samples.Session(model, text, drafter=QwenDenseDrafter.seeded(model), **drafts, **common)
smaller = model_samples.Session(model, text, drafter=QwenDenseDrafter.seeded(model), pass_rows=SMALLER_ROWS, **drafts, **common)
try:
    say(plain.plan_table([session, smaller]))
except NotImplementedError as error:
    say(f"[rows] SKIP {{error}}")
    raise SystemExit(0)
say(f"[rows] {{model_samples.check_environment().header()}}")
plain.load()
session.load()
smaller.load()
passed = hold("rows of a pass", session.pass_chunk == TOKENS and smaller.pass_chunk == SMALLER_ROWS, f"up to {{session.pass_chunk}} and up to {{smaller.pass_chunk}} tokens per sequence")
# the tokens a plain run produces behind the prompt, the first new token first
ids = plain.prefill([prompt])
stream = plain.read(ids)
for _ in range(NEW + DRAFTED - 2):
    ids = plain.step(ids)
    stream += plain.read(ids)
written, written_smaller = calls_of(session.drafter), calls_of(smaller.drafter)
checks = tie_out.drafted_prompt_checks(session, smaller, [prompt], NEW, stream)
say(checks.text())
passed = passed and checks.ok and checks.judged == 12
one = written == [(0, TOKENS - 1)] and written_smaller == [(position, SMALLER_ROWS - 1) for position in range(0, TOKENS, SMALLER_ROWS)]
text_ = f"{{len(written)}} of {{' + '.join(str(rows) for _, rows in written)}} rows behind the larger passes, {{len(written_smaller)}} behind the smaller, of {{sorted(set(rows for _, rows in written_smaller))}} rows"
passed = hold("calls of the drafter", one, text_) and passed
say("[rows] PASS" if passed else "[rows] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _drafted_pass(tokens, drafted=3, new=12, smaller_rows=1024):
    """Two sessions with a drafter on the reference stack, on one load, in a fresh interpreter (``DRAFTED_PROGRAM``): one feeds
    its prompt of ``tokens`` tokens as one pass, the other in passes of ``smaller_rows`` rows, and each runs ``new`` new
    tokens behind it at ``drafted`` draft tokens a step.  The run's lines."""
    key = f"model sample qwen_dense draft tokens behind a prompt pass of 8,192 rows, 1 x {tokens} tokens, stack reference"
    fields = dict(tokens=tokens, drafted=drafted, new=new, smaller_rows=smaller_rows)
    out = area._program(
        DRAFTED_PROGRAM, "[rows]", key, "run with draft tokens behind a prompt pass of 8,192 rows", "RAN reference stack (kernels not observed: ", **fields
    )
    print(out)  # the run's lines, in the test's captured output
    return out


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_every_cell_of_this_module_takes_the_gpu_alone(request):
    """A host case, no GPU: every cell of this module that the session runs carries ``gpu_exclusive`` and its group, this one
    included -- a cell added without them would be planned beside another worker's cell and read free memory that is not
    its own."""
    cells = [item for item in request.session.items if getattr(item, "module", None) is request.module]
    assert request.node in cells, "the cells of this module are found among the session's"
    for item in cells:
        group = item.get_closest_marker("xdist_group")
        assert item.get_closest_marker("gpu_exclusive") is not None, f"{item.name} does not take the GPU alone"
        assert group is not None and group.kwargs == {"name": "gpu_exclusive"}, f"{item.name} is in no group, or in another"


@pytest.mark.L0
def test_one_pass_of_8192_rows_on_the_reference_stack_leaves_the_bytes_of_eight_passes_of_1024_rows():
    """One sequence of 8,192 tokens on the reference stack, on the GPU: the prompt is ONE pass of 8,192 rows, and in a second
    session on the same load eight passes of 1,024 rows.  What the one pass leaves is what the eight leave, byte for
    byte, line by line: the parts, the position, the recurrent states, the history, the attention caches, the
    final-norm rows, and the row behind the prompt with the first new token.  The working memory of the pass is
    inside the allowance the memory sentence counts for it; 8,193 rows at one sequence, a token too many at 2, 16 and
    128 sequences, 129 sequences and the plan of a larger pass are refused on the device."""
    out = _largest_pass("reference", 1, 8192)
    header = "prompt passes against smaller prompt passes (1 sequence, a prompt of 8192 tokens fed as 8,192 tokens against 8 x 1,024 tokens; 2 layers)"
    lines = _held_byte_for_byte(out, "prompt passes against smaller prompt passes (", header)
    assert "at up to 8,192 and up to 1,024 tokens per sequence a pass, from host integers" in lines["parts"]
    assert "the row of every part end both sides share, 1 of 1 (" in lines["first new token"]
    assert "the prompt of this session goes through prompt passes of up to 8,192 tokens per sequence, " in out
    assert "stack reference, 1 sequence x 8192 tokens per sequence" in out, "the table of a pass under the table of the step"
    assert any(line.startswith("first token ") and "prefill route: prompt pass, 8192 tokens as 8,192 tokens; not a time" in line for line in out.splitlines())
    assert "[rows] rows of a pass: 1 x 8192 tokens per sequence are 8192 rows    PASS" in out
    memory = [line for line in out.splitlines() if line.startswith("[rows] memory of a pass: a pass of 8192 rows took ")]
    assert len(memory) == 1 and memory[0].endswith("    PASS"), memory
    seconds = [line for line in out.splitlines() if line.startswith("[rows] seconds of a pass: ")]
    assert len(seconds) == 1, seconds
    _refusals(out)
    key = "model sample qwen_dense prompt pass of 8,192 rows, 1 x 8192 tokens, stack reference"
    frost_routing.measured(f"{key}: memory", memory[0].split(": ", 1)[1])
    frost_routing.measured(f"{key}: seconds", seconds[0].split(": ", 1)[1])


@pytest.mark.L0
def test_draft_tokens_behind_one_pass_of_8192_rows_on_the_reference_stack_are_those_behind_eight_passes_of_1024_rows():
    """One sequence of 8,192 tokens on the reference stack, on the GPU, in a session with three draft tokens a step and a
    seeded drafter: the prompt is ONE pass of 8,192 rows and ONE call of the drafter of 8,191 rows behind it; in a
    second such session on the same load, eight passes of 1,024 rows, each behind the drafter's pass over the position
    in front of it and in front of its call of 1,023 rows.  Behind the prompt both run twelve new tokens in five steps
    of speculative decoding, scheduled to keep 0, 1, 2, 3 and 0 drafted tokens.  What the one pass and its one call
    leave and do is what the eight leave and do, byte for byte and id for id, line by line: the parts, the position,
    what every layer stands on, the final-norm row of the last prompt token, the first new token, the drafter's cache
    behind the prompt with the zeros from the last prompt position on, the windows, the greedy ids, the kept counts
    and the drafter's proposals of every step, the drafter's cache at the end, and the counts the steps kept.  The
    comparison sees what depends on the rows of a pass and of the call behind it; an error both sizes share is held
    by the comparison against decode steps, which runs on the host."""
    out = _drafted_pass(8192)
    lines = out.splitlines()
    header = (
        "draft tokens behind prompt passes against draft tokens behind smaller prompt passes (1 sequence, a prompt of 8,192 tokens fed as 8,192 tokens "
        "against 8 x 1,024 tokens; 3 draft tokens a step, 12 new tokens in 5 steps scheduled to keep 0, 1, .. in turn; 2 layers)"
    )
    assert header in lines, [line for line in lines if line.startswith("draft tokens behind prompt passes ")]
    start = lines.index(header)
    said = {line[2:26].strip(): line for line in lines[start + 1 : start + 14]}
    assert list(said) == [*DRAFTED_LINES, "block calls"], list(said)
    for name in DRAFTED_LINES:
        assert said[name].endswith("    PASS"), said[name]
    assert said["block calls"].endswith("    REPORTED"), said["block calls"]
    for name in ("model state", "last rows", "first new token", "drafter cache, prompt", "drafter cache, end"):
        assert "byte-identical" in said[name], said[name]
    assert "at up to 8,192 and up to 1,024 tokens per sequence a pass, from host integers" in said["parts"]
    assert "stands at 8,192 on token 0 of its state, the smaller passes' at 8,192 on token 0" in said["position"]
    assert "every position from 8,191 on holds the zeros of a reset cache" in said["drafter cache, prompt"]
    assert "the 3 proposals of the drafter of 5 of 5 steps equal to those behind the smaller passes" in said["draft proposals"]
    assert "kept the counts they were scheduled to keep (0, 1, 2, 3, 0); every count from 0 to 3 was kept at least once" in said["acceptance"]
    assert "[rows] rows of a pass: up to 8192 and up to 1024 tokens per sequence    PASS" in out
    assert "[rows] calls of the drafter: 1 of 8191 rows behind the larger passes, 8 behind the smaller, of [1023] rows    PASS" in out
    frost_routing.measured(
        "model sample qwen_dense draft tokens behind a prompt pass of 8,192 rows, 1 x 8192 tokens, stack reference: the pass and its call against smaller passes",
        "; ".join(f"{name} {line.rsplit('    ', 1)[-1]}" for name, line in said.items()),
    )


@pytest.mark.L0
def test_decode_steps_behind_a_pass_of_8192_rows_on_the_native_stack_pass_the_checks_of_the_run():
    """The sample's stack with a prompt of one sequence of 8,192 tokens: ONE pass of 8,192 rows on reference chains, and
    twelve decode steps behind it on the kernels of the stack -- replays of the recorded step, on a cache of 8,192
    positions.  The run's own checks hold the steps: the replayed steps launched again from Python behind the prompt
    fed again by its route, every provider block of the steps against the reference stack, the tokens, the kernels of
    the traced steps; the report names the route and the one part.  The pass itself is held byte for byte against
    the same prompt in eight passes of 1,024 rows of a second session of this stack: no part is a decode step and both
    sides go on with reference chains, so all seven lines are gated.  Where a kernel row serves a block of the pass --
    the run's own table of a pass names it -- the comparison judges it in its band at every call of both sizes and
    holds the one pass as the run makes it to the smaller ones (``hand-over``): the recurrence of a linear-attention
    layer on cuDNN Frontend's operation, and on the classes of ``BLOCK_CLASSES`` the attention layer too, one call of
    ``cudnn.GatedAttentionBlockFwd`` a pass of either size -- the one pass of 8,192 rows over 128 pages of the cache
    -- with the ids of the one pass held to the smaller passes' on a gated line of their own
    (``_held_on_the_block``)."""
    area._needs_the_library()
    out = _largest_pass("native", 1, 8192)
    lines = out.splitlines()
    assert "the prompt of this session goes through prompt passes of up to 8,192 tokens per sequence, " in out
    assert "stack native, 1 sequence x 8192 tokens per sequence" in out, "the table of a pass under the table of the step"
    assert any(line.startswith("first token ") and "prefill route: prompt pass, 8192 tokens as 8,192 tokens; not a time" in line for line in lines)
    checks = [line for line in lines if line.startswith("checks (1 sequence, ")]
    assert checks == ["checks (1 sequence, 12 steps: 12 decode; behind a prompt of 8192 tokens fed as 8,192 tokens)"], checks
    recorded = [line for line in lines if line.startswith("  recorded step  ") or line.startswith("  replay  ")]
    assert len(recorded) == 1 and recorded[0].endswith("    PASS"), recorded
    if recorded[0].startswith("  recorded step  "):  # the step was recorded and replayed: the recomputation stands behind the prompt
        assert "the replayed steps at positions 8192-8203 (behind a prompt of 8192 tokens fed in prompt passes, " in recorded[0]
    assert sum(line.startswith("  tokens  ") and line.endswith("    PASS") for line in lines) == 1
    header = "prompt passes against smaller prompt passes (1 sequence, a prompt of 8192 tokens fed as 8,192 tokens against 8 x 1,024 tokens; 2 layers)"
    compared = _held_byte_for_byte(out, "prompt passes against smaller prompt passes (", header)
    # the kernel rows of a pass, where the run's table of a pass names them: judged at both sizes, and the pass as the run makes it handed over
    with_row, on_the_block = area._pass_has_the_kernel_row(lines), area._pass_has_the_block(lines)
    assert on_the_block == (
        tuple(torch.cuda.get_device_capability()) in BLOCK_CLASSES
    ), "the plan of a pass names the block on the classes of this module's list"
    on_rows, with_library = area._pass_kernel_rows(lines), area._pass_has_the_library_row(lines)  # the norm's and the recurrence's rows, the library's
    assert with_row == (area.PASS_KERNEL_BLOCK in on_rows), "one table of a pass, read twice"
    behind = area._pass_rows_behind(lines)  # ... and the MLP's and the head's blocks on the decode step's kernel rows, at both sizes
    # ... and the projections of a linear-attention layer, at both sizes: both on the graph the sample builds where the run's table of a pass
    # names it for them, the out-projection alone on the library's row where the table names that
    rows = len(on_rows) + (2 if area._pass_has_the_graph_rows(lines) else with_library) + on_the_block + len(behind)
    # the count of the plan of a pass, as the cells of the route take it (``_pass_judged_rows``): the same at both sizes, each with the
    # gate / up's entry among ``behind`` (its interim row)
    graph = area._pass_graph_blocks(lines)  # the projections that table names the graph for
    assert rows == area._pass_judged_rows(on_rows, with_library, "native", 8192, on_the_block, behind, graph), "the kernel rows of the plan of the one pass"
    assert rows == area._pass_judged_rows(
        on_rows, with_library, "native", 1024, on_the_block, behind, graph
    ), "the plans of the two sizes have the same kernel rows"
    of_sides = [line for line in lines if line.startswith("  blocks of a pass  ")]
    handed = [line for line in lines if line.startswith("  hand-over  ")]
    if rows:
        counted = f"  blocks of a pass  {rows} of {rows} kernel row{'s' if rows > 1 else ''} of the passes of up to "
        assert len(of_sides) == 2 and all(line.startswith(counted) and line.endswith("    PASS") for line in of_sides), of_sides
        assert " of up to 8,192 tokens per sequence inside their bands " in of_sides[0] and " of up to 1,024 tokens per sequence inside " in of_sides[1]
        assert len(handed) == 1 and handed[0].endswith("    PASS") and "the ids behind 1 of 1 part ends both sides share equal; " in handed[0], handed
    else:
        assert of_sides == [] and handed == [], "a pass of reference chains alone has no kernel row to judge"
    if on_the_block:  # the attention layer of both sizes on the gated attention block: its lines, and the ids of the one pass
        compared.update(_held_on_the_block(lines))
    else:
        assert not any(line.startswith(("  next token  ", "    attention.prompt ")) for line in lines), "no row of the block serves this pass"
    gated = [line for line in lines if line.startswith("[rows] lines of the two pass sizes: ")]
    assert gated == [f"[rows] lines of the two pass sizes: {7 + on_the_block} lines gated, {7 + on_the_block} by the plans of the passes    PASS"], gated
    _refusals(out)
    observed = [line for line in lines if line.startswith("  kernels  ")]
    frost_routing.measured(
        "model sample qwen_dense prompt pass of 8,192 rows, 1 x 8192 tokens, stack native: the kernel check and the pass against smaller passes",
        "; ".join([*(line.split("    ")[-1] for line in observed), *(f"{name} {line.rsplit('    ', 1)[-1]}" for name, line in compared.items())]),
    )


@pytest.mark.L1
def test_one_pass_of_8192_rows_on_the_reference_stack_leaves_the_bytes_of_8192_decode_steps():
    """The form the smaller passes are held in, once at the largest pass on the device: one sequence of 8,192 tokens as ONE
    pass against 8,192 decode steps of a session of the reference stack on the same load, every line byte for byte --
    and against the eight passes of 1,024 rows beside it."""
    out = _largest_pass("reference", 1, 8192, direct=True)
    _held_byte_for_byte(
        out, "prompt passes against decode steps (", "prompt passes against decode steps (1 sequence, a prompt of 8192 tokens fed as 8,192 tokens; 2 layers)"
    )
    header = "prompt passes against smaller prompt passes (1 sequence, a prompt of 8192 tokens fed as 8,192 tokens against 8 x 1,024 tokens; 2 layers)"
    _held_byte_for_byte(out, "prompt passes against smaller prompt passes (", header)


@pytest.mark.L1
def test_one_pass_of_four_sequences_of_2048_tokens_leaves_the_bytes_of_eight_passes_of_256():
    """Four sequences of 2,048 tokens on the reference stack: one pass of 8,192 rows against eight passes of 1,024 rows -- 256
    tokens per sequence --, every line byte for byte, the peak of the pass inside the same allowance."""
    out = _largest_pass("reference", 4, 2048)
    header = "prompt passes against smaller prompt passes (4 sequences, a prompt of 2048 tokens fed as 2,048 tokens against 8 x 256 tokens; 2 layers)"
    _held_byte_for_byte(out, "prompt passes against smaller prompt passes (", header)
    memory = [line for line in out.splitlines() if line.startswith("[rows] memory of a pass: a pass of 8192 rows took ")]
    assert len(memory) == 1 and memory[0].endswith("    PASS"), memory
