# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the kernel row of a prompt pass of the model sample (``samples/models``): the recurrence of a
linear-attention layer over a whole pass in ONE call of cuDNN Frontend's public operation
(``cudnn.linear_attention.gated_delta_net``) in its default form, at the published head pair of the family (16 key
heads, 48 value heads of 128), on the stack of cuDNN Frontend's entries (``fe-entries``).  The host tests of the row are
``test/python/misc/test_model_samples_prompt_op.py``; here the operation itself runs.

Every cell is a small program in a fresh interpreter (the helper of ``test_model_sample_qwen_dense``), on seeded
weights:

* **a pass, at one sequence and at four** -- prompts at the edges of what a pass is.  L0 holds one case per path: at one
  sequence two tokens, the smallest pass; 65 tokens, one token past a whole number of the operation's chunks; the
  longest pass, which the run reads from the sample's configuration (``PASS_ROWS`` rows: no number of this module);
  and one token, which is no pass (a decode step: the row is not called); at four sequences 65 tokens and a prompt
  in two calls, the second pass from the state the first left.  L1 holds the other lengths: 64 tokens, a whole
  number of chunks, at one sequence; two tokens, 64 tokens and the longest pass at four.  Each prompt goes through
  ``tie_out.prompt_checks`` against decode steps of the reference stack on the same load: the seven lines of the
  held pass byte for byte -- every other call of the pass computes what a pass of reference chains computes --, the
  operation at every layer and part inside the band of its row against the chain and the codes the block returns
  byte for byte the chain's of the block's own rows (``blocks of a pass``), the pass as the run makes it against
  the decode steps (``hand-over``: the ids behind every part equal; the distance of the recurrent states printed,
  never gated), and one traced pass whose every linear-attention call launched kernels of the operation's engine
  (``kernels, a pass``: named and counted, never pinned).
* **the longest pass against smaller passes, at L1** -- one sequence of as many tokens as the configuration admits in one pass (8,192) against
  the same prompt in passes of 1,024 rows of a second session of the stack (``tie_out.pass_size_checks``): both
  sides held, so the seven lines byte for byte; the operation at every layer of the one pass and of the eight inside
  the band of its row (``blocks of a pass``, a line per side); the one pass as the run makes it against the smaller
  passes (``hand-over``); and that pass traced on its own (``kernels, a pass``).
* **the hand-over** -- a pass, decode steps behind it under the run's own checks, and the same pass on a state of several
  tokens per sequence with decode steps and ONE verify step behind it: the fused decode step and the fused verify
  step read the state the operation wrote.  Their ids and logits are held to the reference route's -- decode steps
  and a verify step on reference chains, fed the same tokens -- by the rule of the run's token line; the same
  route with the pass on reference chains is printed beside it for scale.

The attention layer of these passes is on a kernel row too where a row of the gated attention block serves it -- the same
GPU class, this stack, one sequence and four: every case of these cells there.  A pass then carries both kernel rows
-- and the norm's, which this stack has on that class, and those of the MLP's and the head's entries where they serve --,
and what counts the rows of a pass counts every one
(``_kernel_rows``, read from the run's own table of a pass; ``_judged_rows``, the count the cells of the route take): the line
``blocks of a pass`` holds the block's row beside the operation's (and beside the in-projection's, in a pass of at most 32
rows: counted from the plans of the case's passes), each judged in its band at every call; the
ids of the pass as the run makes it are held to the other side's on the line ``next token``, one more gated line;
and the traced pass holds the block's kernels of a call in the order of its row with nothing between them.  One pass of
these cells is not on the block there: the hand-over's pass on the state of a session of verify steps.  The block
writes the cache of the session that planned it, through that state's page table, and a state has the table where a
block of its own session's plans reads it: on this stack no block of a session of verify steps does.  The attention
layer of that pass runs on its reference chain.  The cells of the block itself are in ``test_model_sample_qwen_dense``;
on the sample's stack, where such a state has the table, they hold a step of several tokens behind a pass on the block.

The row is the third of its block: the two above it also run the conv and the gated norm on their entries
(``test_model_sample_prompt_layer.py``) and the first of them that serves is the default of a pass, so every session
of the route here selects this row by an override of the block.  The cells run where the row serves: the run reads that from the
sample's own table -- the GPU class, the stack and the head counts the row claims -- and with the CuTe DSL the
operation's engine needs.  Elsewhere they skip by the run's own
line -- uncovered there, not passing.  What a passing cell shows goes to the routing record (``frost_routing.measured``):
per case the ratios of the band, the largest ratio of one (sequence, value head) and of one row (printed by the run,
gated nowhere), the count of parts whose ids are equal and the verdict of the kernel check.  Where the profiler gives
no records the kernel check of a pass says so, the cell holds the rest and its record reads ``NOT OBSERVED`` -- uncovered
there, as in the other GPU cells of the sample; records that could not be cut into the calls of a pass fail the cell:
that is the check's own defect, not the profiler's.

One case runs without a GPU: the two lines of a run that count the kernel rows of its passes -- ``blocks of a pass`` and
the line of the passes a run's checks feed again -- are held to the count of the run's own table of a pass, never to a
number of this module and never to "any count that is whole"."""

import re
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

BLOCK = "linear_attention.prompt"
KEY = "fe.gated_delta_net+torch_ref.gdn_chains"
#: in a program: the session of the route selects the row by an override of the block.  The row stands below the row that
#: also runs the conv and the gated norm on their entries, which a pass takes where both serve
OVERRIDE = f"overrides={{{BLOCK!r}: {KEY!r}}}"
ENTRY = "cudnn.linear_attention.gated_delta_net"
BYTE_LINES = ("recurrent state", "history", "attention cache", "last rows", "first new token")
LONGEST = "longest"  # in a case: the tokens per sequence of the longest pass at the run's sequences, by the sample's configuration
SMALLER = 1024  # the rows of the smaller passes the longest pass is held to
LAYERS = 4  # the last four layers of the published order: three linear-attention layers and one attention layer
RECURRENT = 3  # ... the linear-attention layers among them: the calls of the operation in a pass
ATTENTION = 1  # ... and the attention layers: the calls of the gated attention block in a pass, where a row of it serves the layer
OTHER = "attention.prompt"  # the block of that layer
OTHER_BAND = "attention_block_extend"  # ... and the band of its kernel row


#: in a program, behind the plan of the pass: a run whose pass is not on the row of the operation ends in the sample's own
#: SKIP, which names what the row claims -- read from the table, so the cells follow the row and name no class of their own
ROW_OR_SKIP = """
served = of_pass.rows[{block!r}]
if served.key != {key!r}:
    declared = next(row for row in model.pass_model().provider_table[{block!r}] if row.key == {key!r})
    say(
        f"{tag} SKIP the row of the operation claims {{declared.classes_text()}}, the stacks {{', '.join(declared.stacks)}} and "
        f"{{declared.widths_text()}}: the pass of this run is on {{served.key}} (uncovered here, not passing)"
    )
    raise SystemExit(0)
"""


def _row_or_skip(tag):
    return ROW_OR_SKIP.format(block=BLOCK, key=KEY, tag=tag)


#: in a program: the blocks the plans of a prompt's passes serve on a kernel row -- a row with a band of its own against the block's chain --
#: read from those plans by the route's own rule for the parts of the prompt.  The count a ``blocks of a pass`` line must show
KERNEL_ROWS = """
def kernel_rows(of, calls):
    names, position = set(), 0
    for tokens in calls:
        for _, size in loop.prompt_chunks(position, tokens, of.pass_chunk, of.pass_model.page):
            if size > 1:  # a part of one token is a decode step
                names.update(name for name, row in of.pass_plan(size).rows.items() if row.band != "same")
        position += tokens
    return sorted(names)
"""


PASS_PROGRAM = """
import faulthandler, sys, time
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, loop, tie_out
from model_samples.qwen_dense import QwenDense

SEQUENCES, CASES, LAYERS, BLOCK = {sequences}, {cases!r}, {layers}, {block!r}


def say(text):
    print(text, file=sys.stderr, flush=True)

{kernel_rows}

model = QwenDense.reduced(layers=LAYERS)
text = model_samples.TextIO.synthetic(model.geometry.vocab)
# the longest pass at this many sequences is the configuration's (PASS_ROWS and the page of the attention cache)
full = model.pass_model().chunk(SEQUENCES)
CASES = [[full if tokens == {longest!r} else tokens for tokens in calls] for calls in CASES]
say(f"[op] the longest pass: {{full}} tokens per sequence, {{full * SEQUENCES:,}} rows")
longest = max(sum(calls) for calls in CASES)
generator = torch.Generator().manual_seed(0)
drawn = [torch.randint(0, model.geometry.vocab, (longest,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
common = dict(sequences=SEQUENCES, device="cuda:0", capacity=longest + 2)
# the session of the route, on the stack of cuDNN Frontend's entries, and one that feeds decode steps on the reference stack
try:  # the override of a row is held where the session is made: a class the row does not serve ends here, in the sample's own words
    session = model_samples.Session(model, text, prefill="prompt-pass", stack="fe-entries", {override}, **common)
    plain = model_samples.Session(model, text, share=session, stack="reference", **common)
    say(session.plan_table([plain]))
    of_pass = session.pass_plan(session.pass_chunk)
    say(census.table(of_pass))
except NotImplementedError as error:
    say(f"[op] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[op] {{model_samples.check_environment().header()}}")
say(f"[op] the row of {{BLOCK}}: {{of_pass.rows[BLOCK].key}}, band {{of_pass.rows[BLOCK].band}}, form {{tuple(of_pass.rows[BLOCK].form)}}")
session.load()
plain.load()
passed, unobserved = True, ""
for calls in CASES:
    prompts, start = [], 0
    for tokens in calls:  # a prompt in several calls: one list of one prompt per sequence for each
        prompts.append([one[start : start + tokens] for one in drawn])
        start += tokens
    planned = kernel_rows(session, calls)  # from the plans of the passes, before the prompt is fed
    say(f"[op] kernel rows of the plans, case {{SEQUENCES}} x {{' + '.join(str(tokens) for tokens in calls)}} tokens: {{len(planned)}} ({{', '.join(planned)}})")
    began = time.perf_counter()
    against = tie_out.prompt_checks(session, plain, prompts, kernels=True)
    say(f"[op] case {{SEQUENCES}} x {{' + '.join(str(tokens) for tokens in calls)}} tokens: {{against.judged}} lines gated by their bytes or integers")
    say(against.text())
    # the kernel rows of the plans of this case's passes, counted from those plans: what its line of the blocks of a pass is held to
    position, sizes = 0, set()
    for tokens in calls:
        sizes.update(size for _, size in loop.prompt_chunks(position, tokens, session.pass_chunk, session.pass_model.page) if size > 1)
        position += tokens
    rows = sorted({{name for size in sizes for name, row in session.pass_plan(size).rows.items() if row.band != "same"}})
    say(f"[op] case rows: the plans of its passes have {{len(rows)}} kernel rows ({{', '.join(rows)}})")
    # ... and the blocks of its first pass -- the one the case traces -- that are operations with an engine of their own: what the kernel line counts
    first = next(iter(loop.prompt_chunks(0, calls[0], session.pass_chunk, session.pass_model.page)))[1]
    engines = sorted(name for name, block in session.pass_plan(first).items() if any(kernel.relation == "engine" for kernel in block.kernels)) if first > 1 else []
    say(f"[op] case engines: the plan of its first pass has {{len(engines)}} blocks with an engine of their own ({{', '.join(engines)}})")
    say(f"[op] case end ({{time.perf_counter() - began:.0f}} s, not a time of the pass)")
    passed = passed and against.ok
    unobserved = unobserved or against.unobserved
if passed and unobserved:
    say(f"[op] RAN fe-entries stack (kernels not observed: {{unobserved}})")
else:
    say("[op] PASS" if passed else "[op] FAIL")
raise SystemExit(0 if passed else 1)
"""


SIZES_PROGRAM = """
import faulthandler, sys, time
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, loop, tie_out
from model_samples.qwen_dense import QwenDense

SEQUENCES, SMALLER_ROWS, LAYERS, BLOCK = {sequences}, {smaller_rows}, {layers}, {block!r}


def say(text):
    print(text, file=sys.stderr, flush=True)

{kernel_rows}

model = QwenDense.reduced(layers=LAYERS)
text = model_samples.TextIO.synthetic(model.geometry.vocab)
# the longest pass at this many sequences is the configuration's (PASS_ROWS and the page of the attention cache)
full = model.pass_model().chunk(SEQUENCES)
say(f"[op] the longest pass: {{full}} tokens per sequence, {{full * SEQUENCES:,}} rows")
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (full,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
common = dict(sequences=SEQUENCES, device="cuda:0", capacity=full + 2, prefill="prompt-pass", stack="fe-entries", {override})
# two sessions of the route on the stack of cuDNN Frontend's entries, on one load: passes of the family's size, and of SMALLER_ROWS rows
try:  # the override of a row is held where the session is made
    session = model_samples.Session(model, text, **common)
    smaller = model_samples.Session(model, text, share=session, pass_rows=SMALLER_ROWS, **common)
    say(session.plan_table([smaller]))
    of_pass = session.pass_plan(session.pass_chunk)
    say(census.table(of_pass))
    # the kernel rows of the plans of both sizes, and the blocks of the one pass with an engine of their own: what the lines below are held to
    for plan, size in ((of_pass, full), (smaller.pass_plan(smaller.pass_chunk), smaller.pass_chunk)):
        say(f"[op] the plan of a pass of {{SEQUENCES}} x {{size}} tokens has {{sum(row.band != 'same' for row in plan.rows.values())}} kernel rows")
    engines = sorted(name for name, block in of_pass.items() if any(kernel.relation == "engine" for kernel in block.kernels))
    say(f"[op] the plan of a pass of {{SEQUENCES}} x {{full}} tokens has {{len(engines)}} blocks with an engine of their own ({{', '.join(engines)}})")
except NotImplementedError as error:
    say(f"[op] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[op] {{model_samples.check_environment().header()}}")
session.load()
smaller.load()
for side in (session, smaller):  # from the plans of the passes of each side, before the prompt is fed
    planned = kernel_rows(side, [full])
    say(f"[op] kernel rows of the plans, passes of up to {{side.pass_chunk:,}} tokens per sequence: {{len(planned)}} ({{', '.join(planned)}})")
began = time.perf_counter()
sizes = tie_out.pass_size_checks(session, smaller, prompts)
say(f"[op] sizes {{SEQUENCES}} x {{full}} tokens: {{sizes.judged}} lines gated by their bytes or integers")
say(sizes.text())
say(f"[op] sizes end ({{time.perf_counter() - began:.0f}} s, not a time of the pass)")
# the pass as the run makes it, once more, and that pass traced on its own: every call of the operation launched kernels of its engine
session.prefill(prompts)
status, unobserved, kernel_lines = tie_out.pass_kernel_check(session)
for line in kernel_lines:
    say(line)
passed = sizes.ok and status != census.FAIL
if passed and unobserved:
    say(f"[op] RAN fe-entries stack (kernels not observed: {{unobserved}})")
else:
    say("[op] PASS" if passed else "[op] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _passes(sequences, cases, layers=LAYERS, which=""):
    """Prompts of ``cases`` -- each a list of the tokens per sequence of its ``prefill`` calls -- through prompt passes on the
    stack ``fe-entries`` and through decode steps of the reference stack, on one load, in a fresh interpreter
    (``PASS_PROGRAM``): the run's lines.  ``which`` names the run in the routing record beside its sequences."""
    key = f"model sample qwen_dense prompt pass on the operation, {sequences} sequence{'s' if sequences > 1 else ''}{which}, stack fe-entries"
    fields = dict(sequences=sequences, cases=cases, layers=layers, block=BLOCK, longest=LONGEST, row_or_skip=_row_or_skip("[op]"), override=OVERRIDE)
    fields["kernel_rows"] = KERNEL_ROWS
    return area._program(PASS_PROGRAM, "[op]", key, "run of prompt passes on the operation", **fields)


def _resolved(out, cases):
    """``cases`` with the longest pass as the run read it from the sample's configuration (its ``[op] the longest pass`` line)."""
    found = re.search(r"^\[op\] the longest pass: (\d+) tokens per sequence, ", out, re.MULTILINE)
    assert found, "the run prints the longest pass of its configuration"
    return [[int(found.group(1)) if tokens == LONGEST else tokens for tokens in calls] for calls in cases]


def _kernel_rows(out):
    """The kernel rows of the passes of a run, read from its own table of a pass, in the table's order: the norm's row where
    the run's stack has it, the row of the operation -- a run without it ends in the sample's ``SKIP`` -- and, where the
    table names the gated attention block for the attention layer, the row of that block."""
    lines = out.splitlines()
    rows = area._pass_kernel_rows(lines)  # the norm's row, where the table names it, and the operation's
    assert BLOCK in rows, f"the run's table of a pass names the row of the operation; its kernel rows: {rows}"
    return [*rows] + ([OTHER] if area._pass_has_the_block(lines) else [])


def _rows_text(rows):
    """How the line ``blocks of a pass`` counts ``rows`` kernel rows, every one inside its band."""
    return f"{len(rows)} of {len(rows)} kernel row{'s' if len(rows) > 1 else ''} of the passes"


def _the_other_row_holds(body, rows, calls):
    """Of the lines ``body`` of a comparison whose passes have the kernel rows ``rows``: where the gated attention block is
    one of them, its line per side -- inside its band, with ``calls`` calls each, the four cosines above the band's --;
    where it is not, no line of it."""
    judged = [line for line in body if line.split()[:1] == [OTHER] and "[band: " in line]
    if OTHER not in rows:
        assert not judged, f"the attention layer of this pass is its reference chain: {judged}"
        return
    assert len(judged) == len(calls) and all(line.endswith(f"[band: {OTHER_BAND}]  PASS") for line in judged), judged
    assert [int(line.split()[1]) for line in judged] == list(calls), f"one call of the block an attention layer and pass: {judged}"
    for line in judged:
        cosines = [float(value) for value in re.findall(r"cosine >= (-?[0-9.]+)", line)]  # the branch, the gated output, the key rows, the value rows
        assert len(cosines) == 4 and min(cosines) > 0.999, line


def _the_traced_pass_holds(line, rows, recurrent=RECURRENT):
    """Of the line of a traced pass that was observed: every call of the operation launched kernels of its engine; and where
    the gated attention block is a kernel row of the pass, its exact kernels were held in the order of its row."""
    assert f"; {recurrent} of {recurrent} calls of an operation with an engine of its own launched its kernels" in line, line
    several = f"; the exact kernels of {ATTENTION} call of several held in the order of their row, with nothing between them"
    assert (several in line) == (OTHER in rows), line


def _case(out, sequences, calls):
    """The lines of one case of ``PASS_PROGRAM`` in a run's output: its header and its named lines."""
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"[op] case {sequences} x {' + '.join(str(tokens) for tokens in calls)} tokens: "))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[op] case end "))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body[1:] if line.startswith("  ") and not line.startswith("    ")}
    return lines[start], body, named


def _planned_rows(out, of, tag="[op]"):
    """The blocks the plans of a prompt's passes serve on a kernel row, as the run read them from those plans before it fed the
    prompt (its ``<tag> kernel rows of the plans, <of>: N (blocks)`` line): the count a line of the run that counts the kernel
    rows of its passes is held to."""
    found = re.search(rf"^{re.escape(tag)} kernel rows of the plans, {re.escape(of)}: (\d+) \((.*)\)$", out, re.MULTILINE)
    assert found, f"the run prints the kernel rows of the plans of its passes ({of})"
    names = found.group(2).split(", ") if found.group(2) else []
    assert int(found.group(1)) == len(names) == len(set(names)) and BLOCK in names, found.group(0)
    return names


def _judged_rows(lines, rows, stack="fe-entries"):
    """The count of kernel rows a pass of ``rows`` rows of a run is judged in, as the cells of the prompt route take it
    (``area._pass_judged_rows``): the kernel rows of the run's own table of a pass -- the row of the operation, the norm's
    where the stack has it, the gated attention block where the table names it for the attention layer, the blocks of the
    MLP and of the head it names on a kernel row -- and the rows of the two projections by what the table names for them
    and by the rows of the pass (the in-projection's entry in a pass of up to 32 rows and the graph behind it; the
    graph of the out-projection from 64 rows).  The MLP's gate / up's entry is among the blocks the table names, at
    every row count of a pass.  Read from the run's
    lines, so it follows the table; a line of the run that counts its kernel rows is held to it and to no number of
    this module."""
    on_rows = area._pass_kernel_rows(lines)
    assert BLOCK in on_rows, f"the run's table of a pass names the row of the operation; its kernel rows: {on_rows}"
    with_library, behind = area._pass_has_the_library_row(lines), area._pass_rows_behind(lines)
    return area._pass_judged_rows(on_rows, with_library, stack, rows, area._pass_has_the_block(lines), behind, area._pass_graph_blocks(lines))


def _every_row_inside(line, rows, of=""):
    """Whether a ``blocks of a pass`` line says that every kernel row of the passes (``of``: of which size) is inside its
    band: ``rows`` of ``rows``, the count of the run's own table of a pass (``_judged_rows``).  A line that counts fewer
    rows than the table has -- a kernel row of the plan that no call was judged in -- does not say it."""
    found = re.match(
        rf"  blocks of a pass  (\d+) of (\d+) kernel rows? of the passes{of} inside their bands against the fp64-accumulated reference chain, ", line
    )
    return bool(found) and int(found.group(1)) == int(found.group(2)) == rows


def _every_block_inside(blocks, rows):
    """Whether the lines ``blocks`` are the one line of the prompt's passes a run's checks fed again, and it says that every
    kernel row is inside its band: ``rows`` of ``rows`` provider blocks, the count of the run's own table of a pass."""
    inside = re.search(
        r": (\d+) of (\d+) provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS$", "\n".join(blocks)
    )
    return len(blocks) == 1 and bool(inside) and int(inside.group(1)) == int(inside.group(2)) == rows


def _a_pass_holds(out, sequences, calls, parts, layers=LAYERS, recurrent=RECURRENT):
    """What a case whose every part is a pass shows: ``parts`` is the text of its parts; -> what the record keeps of it."""
    header, body, named = _case(out, sequences, calls)
    rows = _kernel_rows(out)
    several = f"{sequences} sequence{'s' if sequences > 1 else ''}"
    assert body[0] == f"prompt passes against decode steps ({several}, a prompt of {sum(calls)} tokens fed as {parts}; {layers} layers)", body[0]
    gated = 7 + (OTHER in rows)  # the seven lines of the held pass; and, with the gated attention block, the ids of the pass as the run makes it
    assert header.endswith(f": {gated} lines gated by their bytes or integers"), "the held pass against decode steps of the reference stack: every line gated"
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES), "every other call of the pass computes what a pass of reference chains computes"
    # the operation at every layer and part, against the chain from the chain's own state -- and beside its row whatever other kernel rows a
    # pass of this stack has at these rows (that of the in-projection, where a part is a pass of at most 32 rows on compute capability 10.0,
    # 10.3 and 10.7, the MLP's and the head's entries, and that of the gated attention block, where it serves the attention layer): every
    # kernel row of the plans of the case's passes, as the run counted them from those plans, inside its band -- and no other count
    planned = re.search(r"^\[op\] case rows: the plans of its passes have (\d+) kernel rows \((.*)\)$", "\n".join(body), re.MULTILINE)
    assert planned and BLOCK in planned.group(2).split(", "), "the run prints the kernel rows of the plans of the case's passes, the operation's among them"
    planned_rows = planned.group(2).split(", ")
    assert int(planned.group(1)) == len(planned_rows) and (OTHER in planned_rows) == (OTHER in rows), planned.group(0)
    # ... as many as the run read from the plans of the case's passes before it fed the prompt, no fewer
    before = _planned_rows(out, f"case {sequences} x {' + '.join(str(tokens) for tokens in calls)} tokens")
    assert len(before) == len(planned_rows), (before, planned.group(0))
    assert named["blocks of a pass"].startswith(
        f"  blocks of a pass  {_rows_text(planned_rows)} inside their bands against the fp64-accumulated reference chain, "
    ), f"every kernel row of the plans of the case's passes, and no other: {named['blocks of a pass']}"
    assert named["blocks of a pass"].endswith("    PASS"), named["blocks of a pass"]
    judged = [line for line in body if line.split()[:1] == [BLOCK] and "[band: " in line]
    count = len(parts.split(" + ")) if " x " not in parts else int(parts.split(" x ")[0])
    _the_other_row_holds(body, rows, [ATTENTION * count])
    assert len(judged) == 1 and judged[0].endswith("[band: gdn_prompt_op]  PASS"), judged
    assert int(judged[0].split()[1]) == recurrent * count, f"one call of the operation a linear-attention layer and part: {judged[0]}"
    assert "; every other slot untouched; conv history equal; " in judged[0], judged[0]
    assert "; the codes behind the gated norm the chain's of the block's own rows, byte for byte; " in judged[0], "what the block returns is held"
    ratios = [float(value) for value in re.findall(r"rms ratio ([0-9.e+-]+)", judged[0])]
    assert len(ratios) == 2 and all(
        0.0 <= ratio < 2e-2 for ratio in ratios
    ), f"the rows and the state inside the operation's band, as the line prints them: {judged[0]}"
    # one (sequence, value head) and one row, which the ratio of a call averages over: printed by the run, gated nowhere, kept in the record
    cells = re.search(
        r"the largest ratio of one \(sequence, value head\): rows ([0-9.e+-]+) \(.*?\), state ([0-9.e+-]+) \(.*?\); of one row: ([0-9.e+-]+) \(", judged[0]
    )
    assert cells, judged[0]
    # the pass as the run makes it: the ids behind every part equal (no token of these seeded cases is a near-tie), the logits in the family's band
    handed = named["hand-over"]
    assert handed.endswith("    PASS"), handed
    equal = re.search(r"the ids behind (\d+) of (\d+) parts equal; ", handed)
    assert equal and int(equal.group(1)) == int(equal.group(2)) == count, handed
    assert "printed and not gated: no band is declared for it" in handed, "the distance of the recurrent states is printed, never gated"
    if OTHER in rows:  # the gated attention block in the pass: the ids of that feed are a gate of their own
        chosen = f"  next token        the ids behind the prompt and behind each of its {count} part{'s' if count > 1 else ''} are those of the decode steps"
        assert named["next token"] == f"{chosen}    PASS", named["next token"]
    else:
        assert "next token" not in named, named["next token"]
    # one traced pass: every call of the operation launched kernels of its engine.  Without the profiler's records the line says so and the
    # record of the cell reads NOT OBSERVED, as in the other GPU cells of the sample: uncovered there, not passing
    kernels = [line for line in body if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    if kernels[0].endswith("    PASS"):
        # the calls the line counts: one a linear-attention layer for the operation and for every other block of the traced pass with an
        # engine of its own -- a projection on the graph the sample builds --, as the run read them from the plan of that pass
        engines = re.search(
            r"^\[op\] case engines: the plan of its first pass has (\d+) blocks with an engine of their own \((.*)\)$", "\n".join(body), re.MULTILINE
        )
        assert engines and BLOCK in engines.group(2).split(
            ", "
        ), "the run prints the blocks of the traced pass with an engine of their own, the operation among them"
        _the_traced_pass_holds(kernels[0], rows, recurrent * int(engines.group(1)))
        launched = [line for line in body if line.startswith(f"    {BLOCK} (layer") and f": {ENTRY} launched " in line]
        assert launched and all(line.endswith(" of cuDNN Frontend a call (printed, not gated)") for line in launched), launched
    return (
        f"{parts}: ids behind {equal.group(1)} of {equal.group(2)} parts equal; rms ratios {ratios[0]:.2e} (rows), {ratios[1]:.2e} (state); of one "
        f"(sequence, value head) {float(cells.group(1)):.2e} (rows), {float(cells.group(2)):.2e} (state), of one row {float(cells.group(3)):.2e} (printed, "
        f"not gated); kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}"
    )


def _one_token_is_a_decode_step(out, sequences):
    """A prompt of one token: no pass, and the row is not called -- nothing of it is judged, no line of it is printed."""
    header, body, named = _case(out, sequences, [1])
    assert " a prompt of 1 tokens fed as 1 decode step; " in body[0], body[0]
    assert header.endswith(": 2 lines gated by their bytes or integers"), "a decode step of this stack runs on kernels: its byte lines are reported"
    for name in ("parts", "position"):
        assert named[name].endswith("    PASS"), named[name]
    for name in BYTE_LINES:
        assert named[name].endswith("a part of one token is a decode step on kernels)    REPORTED"), named[name]
    assert "blocks of a pass" not in named and "hand-over" not in named and not any(line.startswith("  kernels, a pass") for line in body)


def _kept(out, sequences, cases):
    """What every case of a run shows, for the routing record: a prompt in one call is one pass, a prompt in two calls of
    equal size two passes, a prompt of one token a decode step."""
    kept = []
    for calls in _resolved(out, cases):
        if calls == [1]:
            _one_token_is_a_decode_step(out, sequences)
        elif len(calls) == 1:
            kept.append(_a_pass_holds(out, sequences, calls, f"{calls[0]:,} tokens"))
        else:
            assert len(set(calls)) == 1, calls
            kept.append(_a_pass_holds(out, sequences, calls, f"{len(calls)} x {calls[0]:,} tokens"))
    return "; ".join(kept)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_line_that_counts_kernel_rows_is_held_to_the_runs_own_table_of_a_pass():
    """Without a GPU: the two lines of a run that count the kernel rows of its passes are held to the count of the run's own
    table of a pass, here the tables a plan of a pass prints for a stated device.  On the stack of cuDNN Frontend's
    entries the table of a pass of 65 rows has seven kernel rows at one sequence -- the norm's entry, the operation, the
    graph of each of the two projections, the entry of the MLP's gate / up (its interim row), the gated attention block
    and the entry of the head's quantise.  A pass of 64 rows has seven too, the gate / up on the row of its token
    tile; one of 33 to 63 rows has six, without the graph of
    the out-projection, whose first row count is 64; one of up to 32 rows has six too, the in-projection on its entry.
    On a provider stack without the norm's row, without the graph and without the block the table has one, on the
    reference stack none.  A line that says ``1 of 1`` holds under the table with one row and is refused under the
    table with seven: a kernel row of the plan that no call was judged in.  So is a line that counts a row outside its
    band, and one of another size of passes."""
    paths = list(sys.path)
    sys.path.insert(0, str(area.MODELS))
    try:
        from model_samples import blocks
        from model_samples.qwen_dense import QwenDense, configs

        view = QwenDense.reduced().pass_model()

        def table(stack):
            facts = blocks.DeviceFacts((10, 0), "stated device", 152, 2**36, 2**36)
            return blocks.plan(configs.PROMPT_PROVIDERS, view.regimes, facts, 1, 65, stack, model=view).table().splitlines()

        seven_rows, one_row, chains = table("fe-entries"), table("fe-cublas"), table("reference")
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]
    assert _judged_rows(seven_rows, 65) == 7 and _judged_rows(one_row, 65, "fe-cublas") == 1
    assert "mlp.gate_up" in area._pass_rows_behind(seven_rows), "the gate / up's entry, which the table of a pass of its stacks names at every row count"
    assert _judged_rows(seven_rows, 64) == 7, "the gate / up's row, at every row count of a pass of its stacks, beside the graph of the out-projection"
    assert _judged_rows(seven_rows, 63) == _judged_rows(seven_rows, 33) == 6, "... and without that graph below its first row count"
    assert _judged_rows(seven_rows, 32) == _judged_rows(seven_rows, 2) == 6, "the in-projection on its entry, in a pass of up to 32 rows of its stacks"
    assert _judged_rows(one_row, 2, "fe-cublas") == 1, "a stack without those rows: the operation's alone at every row count"
    with pytest.raises(AssertionError, match="names the row of the operation"):
        _judged_rows(chains, 65, "reference")

    def of_a_pass(inside, rows, of=""):
        return (
            f"  blocks of a pass  {inside} of {rows} kernel row{'s' if rows != 1 else ''} of the passes{of} inside their bands against the "
            "fp64-accumulated reference chain, every call from the chain's own state (the lines above are of those held passes)    PASS"
        )

    def fed_again(inside, rows):
        return f"  blocks            the prompt's passes: {inside} of {rows} provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"

    for lines, stack, rows, other in ((seven_rows, "fe-entries", 7, 1), (one_row, "fe-cublas", 1, 7)):
        count = _judged_rows(lines, 65, stack)
        assert _every_row_inside(of_a_pass(rows, rows), count) and _every_block_inside([fed_again(rows, rows)], count)
        # the count of another table: every row it names inside, and still not what this run's table says
        assert not _every_row_inside(of_a_pass(other, other), count) and not _every_block_inside([fed_again(other, other)], count)
    assert not _every_row_inside(of_a_pass(1, 2), 2) and not _every_block_inside([fed_again(1, 2)], 2), "a row outside its band"
    assert not _every_block_inside([], 2) and not _every_block_inside([fed_again(2, 2)] * 2, 2), "one line of the passes fed again"
    of = " of up to 1,024 tokens per sequence"
    assert _every_row_inside(of_a_pass(2, 2, of), 2, of) and not _every_row_inside(of_a_pass(2, 2), 2, of) and not _every_row_inside(of_a_pass(2, 2, of), 2)


@pytest.mark.L0
def test_a_prompt_pass_of_one_sequence_runs_its_recurrence_on_the_operation():
    """One sequence, one case per path: a prompt of 2 tokens, the smallest pass; of 65, one token past a whole number of the
    operation's chunks; of the longest pass the configuration admits -- each one pass --; and of one token, a decode
    step.  Three linear-attention layers: three calls of the operation a pass."""
    cases = [[2], [65], [LONGEST], [1]]
    out = _passes(1, cases)
    assert f"the row of {BLOCK}: {KEY}, band gdn_prompt_op, form ()" in out, "the default form: the row carries no field of the operation"
    frost_routing.measured("model sample qwen_dense prompt pass on the operation, 1 sequence: the passes", _kept(out, 1, cases))


@pytest.mark.L0
def test_a_prompt_pass_of_four_sequences_runs_its_recurrence_on_the_operation():
    """Four sequences: a prompt of 65 tokens, one pass, and a prompt in two calls of 64 tokens: two passes, the second from
    the state and the history the first left in the slots."""
    cases = [[65], [64, 64]]
    out = _passes(4, cases)
    frost_routing.measured("model sample qwen_dense prompt pass on the operation, 4 sequences: the passes", _kept(out, 4, cases))


@pytest.mark.L1
def test_the_longest_prompt_pass_on_the_operation_is_held_to_passes_of_1024_rows():
    """One sequence of as many tokens as one pass admits -- 8,192, read from the sample's configuration -- on the operation,
    against the same prompt in eight passes of 1,024 rows of a second session of the stack on the same load
    (``tie_out.pass_size_checks``).  Both sides are fed under the hook with the chain's result going on: the seven
    lines are gated byte for byte, and the operation is judged inside the band of its row at every layer of the one
    pass and of the eight -- three calls and twenty-four.  ``hand-over`` is the one pass as the run makes it against
    the smaller passes: the ids behind the prompt equal, the logits in the family's band, no cache row written behind
    the prompt.  The pass is then traced on its own: every call of the operation launched kernels of its engine.
    The cell of one sequence at L0 holds the same pass to the decode steps of its tokens; this one holds it to
    passes of another size, three linear-attention layers deep."""
    key = "model sample qwen_dense prompt pass on the operation, the longest pass against smaller passes, 1 sequence, stack fe-entries"
    fields = dict(sequences=1, smaller_rows=SMALLER, layers=LAYERS, block=BLOCK, row_or_skip=_row_or_skip("[op]"), override=OVERRIDE, kernel_rows=KERNEL_ROWS)
    out = area._program(SIZES_PROGRAM, "[op]", key, "run of the longest prompt pass on the operation against smaller passes", **fields)
    lines = out.splitlines()
    found = re.search(r"^\[op\] the longest pass: (\d+) tokens per sequence, ", out, re.MULTILINE)
    assert found, "the run prints the longest pass of its configuration"
    full = int(found.group(1))
    count = full // SMALLER
    assert full % SMALLER == 0 and count > 1, "the longest pass is several passes of the smaller session"
    rows = _kernel_rows(out)
    gated = 7 + (OTHER in rows)  # the seven lines of the held passes; and, with the gated attention block, the ids of the one pass as the run makes it
    assert f"[op] sizes 1 x {full} tokens: {gated} lines gated by their bytes or integers" in lines, "both sides held: every line gated"
    start = lines.index(
        f"prompt passes against smaller prompt passes (1 sequence, a prompt of {full} tokens fed as {full:,} tokens against {count} x {SMALLER:,} tokens; {LAYERS} layers)"
    )
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[op] sizes end "))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body if line.startswith("  ") and not line.startswith("    ")}
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES), "the held passes of both sizes are passes of reference chains"
    of_sides = [line for line in body if line.startswith("  blocks of a pass  ")]
    # the row of the operation and whatever other kernel rows the plans of each side's passes have -- the gated attention block's where it
    # serves the attention layer --: every one inside its band, as many as the plans of that side have
    planned = [_planned_rows(out, f"passes of up to {size:,} tokens per sequence") for size in (full, SMALLER)]
    assert all((OTHER in names) == (OTHER in rows) for names in planned), (planned, rows)
    assert [line.split(" inside their bands ")[0] for line in of_sides] == [
        f"  blocks of a pass  {_rows_text(planned[0])} of up to {full:,} tokens per sequence",
        f"  blocks of a pass  {_rows_text(planned[1])} of up to {SMALLER:,} tokens per sequence",
    ], of_sides
    # ... and the count on either line is the one the cells of the prompt route take for a pass of that size, from the run's own table (``_judged_rows``)
    assert len(of_sides) == 2 and all(
        _every_row_inside(line, _judged_rows(lines, size), f" of up to {size:,} tokens per sequence") for line, size in zip(of_sides, (full, SMALLER))
    ), of_sides
    # ... and the count the run printed of the kernel rows of the plan of a pass of either size -- the operation's and, beside it, the rows of
    # the two projections and of the gated attention block where the plan has them --: the same lines by that count
    of_plan = {size: re.search(rf"^\[op\] the plan of a pass of 1 x {size} tokens has (\d+) kernel rows$", out, re.MULTILINE) for size in (full, SMALLER)}
    assert all(of_plan.values()), "the run prints the count of kernel rows of the plans of both sizes"
    assert [line.split(" inside their bands ")[0] for line in of_sides] == [
        f"  blocks of a pass  {int(found.group(1))} of {int(found.group(1))} kernel row{'s' if int(found.group(1)) != 1 else ''} of the passes of up to {size:,} tokens per sequence"
        for size, found in of_plan.items()
    ], of_sides
    assert all(line.endswith("    PASS") for line in of_sides), of_sides
    judged = [line for line in body if line.split()[:1] == [BLOCK] and "[band: " in line]
    assert len(judged) == 2 and all(line.endswith("[band: gdn_prompt_op]  PASS") for line in judged), judged
    assert [int(line.split()[1]) for line in judged] == [RECURRENT, RECURRENT * count], "one call of the operation a linear-attention layer and pass"
    ratios = [[float(value) for value in re.findall(r"rms ratio ([0-9.e+-]+)", line)] for line in judged]
    assert all(len(pair) == 2 and all(0.0 <= ratio < 2e-2 for ratio in pair) for pair in ratios), f"inside the operation's band at both sizes: {judged}"
    assert all("; every other slot untouched; conv history equal; " in line for line in judged), judged
    assert all("; the codes behind the gated norm the chain's of the block's own rows, byte for byte; " in line for line in judged), judged
    _the_other_row_holds(body, rows, [ATTENTION, ATTENTION * count])
    handed = named["hand-over"]
    assert handed.endswith("; attention caches: every row behind the prompt byte-identical to the smaller passes'    PASS"), handed
    assert "against the smaller passes as they are held above: the ids behind 1 of 1 part ends both sides share equal; " in handed, handed
    if OTHER in rows:  # the gated attention block in the passes: the ids of the one pass as the run makes it are a gate of their own
        chosen = "  next token        the ids behind the prompt and behind every part end both sides share, 1 of 1, are those of the smaller passes    PASS"
        assert named["next token"] == chosen, named["next token"]
    else:
        assert "next token" not in named, named["next token"]
    kernels = [line for line in lines if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    if kernels[0].endswith("    PASS"):
        engines = re.search(rf"^\[op\] the plan of a pass of 1 x {full} tokens has (\d+) blocks with an engine of their own \((.*)\)$", out, re.MULTILINE)
        assert engines and BLOCK in engines.group(2).split(
            ", "
        ), "the run prints the blocks of the one pass with an engine of their own, the operation among them"
        _the_traced_pass_holds(kernels[0], rows, RECURRENT * int(engines.group(1)))
        assert kernels[0].endswith(f" launched its kernels (1 x {full} tokens)    PASS"), kernels[0]
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the operation, 1 sequence: the longest pass against smaller passes",
        f"{full:,} tokens against {count} x {SMALLER:,}: rms ratios {ratios[0][0]:.2e} (rows), {ratios[0][1]:.2e} (state) in the one pass, {ratios[1][0]:.2e} "
        f"(rows), {ratios[1][1]:.2e} (state) in the smaller ones; hand-over {handed.rsplit('    ', 1)[-1]}; kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}",
    )


@pytest.mark.L1
@pytest.mark.parametrize("sequences, cases", [(1, [[64]]), (4, [[2], [64], [LONGEST]])], ids=["1 sequence", "4 sequences"])
def test_the_other_lengths_of_a_prompt_pass_on_the_operation(sequences, cases):
    """The lengths L0 leaves out: 64 tokens, a whole number of the operation's chunks, at one sequence; 2 and 64 tokens
    and the longest pass at four sequences.  Each is one pass."""
    out = _passes(sequences, cases, which=", the other lengths")
    record = f"model sample qwen_dense prompt pass on the operation, {sequences} sequence{'s' if sequences > 1 else ''}: the other lengths"
    frost_routing.measured(record, _kept(out, sequences, cases))


HAND_OVER_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, loop, tie_out
from model_samples.qwen_dense import QwenDense

SEQUENCES, PASS, RUN, STEPS, TOKENS, LAYERS = {sequences}, {tokens}, {run}, {steps}, {window}, {layers}


def say(text):
    print(text, file=sys.stderr, flush=True)

{kernel_rows}


def hold(name, held, text, reported=False):
    say(f"[hand-over] {{name}}: {{text}}    {{('REPORTED' if reported else 'PASS') if held else 'FAIL'}}")
    return bool(held)


model = QwenDense.reduced(layers=LAYERS)
text = model_samples.TextIO.synthetic(model.geometry.vocab)
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (PASS,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
drafted = torch.randint(0, model.geometry.vocab, (SEQUENCES, TOKENS - 1), generator=generator, dtype=torch.int32).to("cuda:0")
common = dict(sequences=SEQUENCES, device="cuda:0", capacity=PASS + max(RUN, STEPS + TOKENS) + 2)
# the run: its prompt in a pass, decode steps behind it.  Then two sessions of verify steps on the same load: on the stack of
# the run, and on the reference stack -- the reference route, whose prompt goes through decode steps of reference chains
try:  # the override of a row is held where the session is made
    session = model_samples.Session(model, text, prefill="prompt-pass", stack="fe-entries", {override}, **common)
    verify = model_samples.Session(model, text, draft_tokens=TOKENS - 1, stack="fe-entries", share=session, **common)
    plain = model_samples.Session(model, text, draft_tokens=TOKENS - 1, stack="reference", share=session, **common)
    say(session.plan_table([verify, plain]))
    of_pass = session.pass_plan(PASS)
    say(census.table(of_pass))
    # the kernel rows of the plan of the pass, and its blocks with an engine of their own: what the lines of the run's checks are held to
    say(f"[hand-over] the plan of the pass has {{sum(row.band != 'same' for row in of_pass.rows.values())}} kernel rows")
    engines = sorted(name for name, block in of_pass.items() if any(kernel.relation == "engine" for kernel in block.kernels))
    say(f"[hand-over] the plan of the pass has {{len(engines)}} blocks with an engine of their own ({{', '.join(engines)}})")
except NotImplementedError as error:
    say(f"[hand-over] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[hand-over] {{model_samples.check_environment().header()}}")
planned = kernel_rows(session, [PASS])  # from the plans of the passes of the prompt, before it is fed
say(f"[hand-over] kernel rows of the plans, {{SEQUENCES}} x {{PASS}} tokens: {{len(planned)}} ({{', '.join(planned)}})")
session.load()
verify.load()
plain.load()

# a run: the pass, the decode steps behind it, the traced steps, the report and the run's own checks
ids = session.prefill(prompts)
session.read(ids)
for _ in range(RUN):
    ids = session.step(ids)
    session.read(ids)
session.read_tail()
session.trace(16)
say(session.report().text())
own = tie_out.run_checks(session, prompt_tokens=PASS)
say(own.text())
passed = own.ok

# the reference route: PASS + STEPS decode steps and one verify step on reference chains; every token it was fed is kept
band = model.logits_band_units
band = None if band is None else float(band)
plain.reset(fresh=True)
chosen = plain.prefill(prompts)
fed = []
for _ in range(STEPS):
    fed.append(chosen.clone())
    chosen = plain.prefill([chosen[i : i + 1] for i in range(SEQUENCES)])
window = torch.cat([chosen.view(SEQUENCES, 1), drafted], dim=1)
ref_verified = plain.verify(window, accept=TOKENS - 1).clone()
ref_steps = (plain.prompt_record.logits[PASS : PASS + STEPS].clone(), plain.prompt_record.outputs[PASS : PASS + STEPS].clone())
ref_first = (plain.prompt_record.logits[PASS - 1].clone(), plain.prompt_record.outputs[PASS - 1].clone())
ref_logits = plain.record.logits[0].clone()
ref_standing = [tuple(t.clone() for t in pair) for pair in plain.state.standing()]
kinds = model.geometry.layer_kinds
recurrent = [i for i, kind in enumerate(kinds) if kind == "linear_attention"]


def routed(plan, name):
    # the pass of ``plan`` on the state of the verify session -- token 0 of its slots --, then the reference's tokens through the
    # fused decode step and ONE fused verify step, all on what the pass left.  That state is laid out for the plans of the verify
    # session, and on this stack no block of them reads a page table: the state has none.  A block of ``plan`` that reads one -- the
    # gated attention block, where a row of it serves the attention layer -- writes the cache of the session that planned it and is
    # not handed this state: its layer runs on the reference chain here, and the line says so.  The decode steps behind a pass on
    # that block are those of the run above
    serving = dict(plan)
    for block in [block for _, block, _, _, part in plan.parts() if getattr(part, "attended_tables", False)]:
        serving[block] = chains[block]
        say(f"[hand-over] on the state of the verify session {{block}} of the pass on {{name}} runs on its reference chain: the state has no page table")
    verify.reset(fresh=True)
    state = verify.state
    ids = torch.stack(prompts).to("cuda:0").reshape(-1)
    first = tuple(t.clone() for t in model.prompt_pass(lambda block, layer, *operands: serving[block](*operands), verify.weights, state, ids, PASS))
    for ids in fed:
        verify.prefill([ids[i : i + 1] for i in range(SEQUENCES)])
    verified = verify.verify(window, accept=TOKENS - 1)
    steps = (verify.prompt_record.logits[:STEPS], verify.prompt_record.outputs[:STEPS])
    # every line by the rule of a run's token line; the route on reference chains is printed for scale and gates nothing
    ok, gated = True, name == "the operation"
    compared = [
        ("the first new token", first[1], ref_first[0], first[0], ref_first[1]),
        (f"{{STEPS}} decode steps", steps[0], ref_steps[0], steps[1], ref_steps[1]),
        (f"a verify step of {{TOKENS}} tokens", verify.record.logits[0], ref_logits, verified.reshape(-1), ref_verified.reshape(-1)),
    ]
    for what, logits, theirs, chosen_ids, their_ids in compared:
        tokens_ok, said = tie_out.token_check(logits, theirs, chosen_ids, their_ids, band)
        said = f"{{int((chosen_ids == their_ids).sum())}} of {{chosen_ids.numel()}} greedy tokens equal to the reference route's; {{said}}"
        ok = hold(f"{{what}} behind a pass on {{name}}", tokens_ok or not gated, said, reported=not gated or band is None) and ok
    standing = verify.state.standing()
    far = max(tie_out.rms_ratio(standing[i][0], ref_standing[i][0]) for i in recurrent)
    finite = all(bool(torch.isfinite(standing[i][0]).all()) for i in recurrent)
    said = f"recurrent states behind the verify step: rms ratio {{far:.2e}} to the reference route's at the worst layer, printed and not gated"
    ok = hold(f"the state behind a pass on {{name}}", finite or not gated, said + ("" if finite else "; NON-FINITE STATE"), reported=True) and ok
    return ok


chains = session.reference_pass_plan(PASS)
passed = routed(session.pass_plan(PASS), "the operation") and passed
routed(chains, "reference chains (for scale)")
if passed and own.unobserved:
    say(f"[hand-over] RAN fe-entries stack (kernels not observed: {{own.unobserved}})")
else:
    say("[hand-over] PASS" if passed else "[hand-over] FAIL")
raise SystemExit(0 if passed else 1)
"""


@pytest.mark.L0
def test_the_decode_and_the_verify_step_behind_a_pass_read_the_state_the_operation_wrote():
    """One sequence, a prompt of 65 tokens in one pass on the operation -- one token past a whole number of its chunks and
    past the first page of the attention cache.  The run: twelve decode steps behind the pass under the run's own
    checks, which judge the row in the pass they feed again and trace that pass on its own.  The hand-over: the same
    pass on a state of six tokens per sequence, three decode steps and one verify step of six tokens behind it,
    against the reference route fed the same tokens.  Where the gated attention block serves the attention layer of
    the run's pass, that layer of the hand-over's pass is on its reference chain: on this stack the state of a session
    of verify steps has no page table for the block (the run's line says so, and the line is held)."""
    sequences, tokens, run, steps, window = 1, 65, 12, 3, 6
    key = "model sample qwen_dense prompt pass on the operation: decode steps and a verify step behind it, stack fe-entries"
    fields = dict(
        sequences=sequences, tokens=tokens, run=run, steps=steps, window=window, layers=LAYERS, row_or_skip=_row_or_skip("[hand-over]"), override=OVERRIDE
    )
    fields["kernel_rows"] = KERNEL_ROWS
    out = area._program(HAND_OVER_PROGRAM, "[hand-over]", key, "run of a pass, decode steps and a verify step", **fields)
    lines = out.splitlines()
    # the run's own checks: the steps behind the pass, the row judged in the pass fed again, the pass traced on its own
    assert f"checks (1 sequence, {run} steps: {run} decode; behind a prompt of {tokens} tokens fed as {tokens} tokens)" in lines
    assert sum(line.startswith("  replay  ") and line.endswith("    PASS") for line in lines) == 1
    assert sum(line.startswith("  tokens  ") and line.endswith("    PASS") for line in lines) == 1
    # every kernel row of the plans of the prompt's passes judged in the passes fed again: the count is the plans' own
    planned = _planned_rows(out, f"{sequences} x {tokens} tokens", "[hand-over]")
    rows = _kernel_rows(out)
    blocks = [line for line in lines if line.startswith("  blocks            the prompt's passes: ")]
    assert (OTHER in planned) == (OTHER in rows), (planned, rows)
    assert len(blocks) == 1 and blocks[0].endswith(
        f"{len(planned)} of {len(planned)} provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
    ), blocks
    # ... and that count is the one the cells of the prompt route take for the pass of this run, from its own table: no number of this module
    assert _every_block_inside(blocks, _judged_rows(lines, sequences * tokens)), blocks
    # ... and the count the run printed of the kernel rows of the plan of the pass -- the operation's and, at these rows, the rows of the
    # two projections --: the same line by that count
    of_plan = re.search(r"^\[hand-over\] the plan of the pass has (\d+) kernel rows$", out, re.MULTILINE)
    assert of_plan and int(of_plan.group(1)) >= 1, "the run prints the count of kernel rows of the plan of the pass"
    assert blocks[0].endswith(
        f"{of_plan.group(1)} of {of_plan.group(1)} provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
    ), blocks
    judged = [line for line in lines if line.split()[:1] == [BLOCK] and "[band: gdn_prompt_op]" in line]
    assert len(judged) == 1 and judged[0].endswith("[band: gdn_prompt_op]  PASS") and int(judged[0].split()[1]) == RECURRENT, judged
    assert "; the codes behind the gated norm the chain's of the block's own rows, byte for byte; " in judged[0], judged[0]
    _the_other_row_holds(lines, rows, [ATTENTION])  # the gated attention block, where it serves the attention layer: judged in the pass fed again too
    assert f"    the prompt's passes: {tokens} tokens fed as {tokens} tokens in front of the traced window, their kernels not observed" in lines
    kernels = [line for line in lines if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    if kernels[0].endswith("    PASS"):
        engines = re.search(r"^\[hand-over\] the plan of the pass has (\d+) blocks with an engine of their own \((.*)\)$", out, re.MULTILINE)
        assert engines and BLOCK in engines.group(2).split(", "), "the run prints the blocks of the pass with an engine of their own, the operation among them"
        _the_traced_pass_holds(kernels[0], rows, RECURRENT * int(engines.group(1)))
    # the hand-over: the fused decode step and the fused verify step on what the operation wrote.  Its pass has the attention layer on
    # the reference chain where the block serves that layer in the run: said once, for the pass on the operation, and nowhere else
    moved = [line for line in lines if line.startswith("[hand-over] on the state of the verify session ")]
    said = f"[hand-over] on the state of the verify session {OTHER} of the pass on the operation runs on its reference chain: the state has no page table"
    assert moved == ([said] if OTHER in rows else []), moved
    handed = [line for line in lines if line.startswith("[hand-over] ") and " behind a pass on the operation: " in line]
    assert len(handed) == 4, handed
    assert handed[0].startswith("[hand-over] the first new token behind a pass on the operation: ") and handed[0].endswith("    PASS"), handed[0]
    assert handed[1].startswith(f"[hand-over] {steps} decode steps behind a pass on the operation: ") and handed[1].endswith("    PASS"), handed[1]
    assert handed[2].startswith(f"[hand-over] a verify step of {window} tokens behind a pass on the operation: ") and handed[2].endswith("    PASS"), handed[2]
    assert handed[3].endswith("printed and not gated    REPORTED"), handed[3]
    scale = [line for line in lines if line.startswith("[hand-over] ") and " behind a pass on reference chains (for scale): " in line]
    assert len(scale) == 4 and all(line.endswith("    REPORTED") for line in scale), scale
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the operation: the hand-over",
        "; ".join([*(line.split(": ", 1)[1] for line in handed), kernels[0].rsplit("    ", 1)[-1]]),
    )
