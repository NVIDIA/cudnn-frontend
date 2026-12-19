# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of two kernel rows of a prompt pass of the model sample (``samples/models``): the two projections of a
linear-attention layer, each on the decode step's own row at the rows of a pass.

* ``projection.fp8.out`` on the library's 8-bit multiply (``flashinfer.bmm_fp8``), stack ``native``, 2 to 8,192 rows;
* ``projection.fp8.in`` on ``cudnn.Fp8ProjectionDecode`` (``fe.fp8_projection_decode``), stacks ``native`` and
  ``fe-entries``, 2 to 32 rows -- a pass of more rows keeps the block on its reference chain.

The host tests of the rows are ``test/python/misc/test_model_samples_prompt_projections.py``; here the kernels run.
Every cell is a small program in a fresh interpreter (the helper of ``test_model_sample_qwen_dense``), on seeded
weights at the published layer widths, four layers (three linear-attention layers: three calls of each projection a
pass):

* **accept** -- prompts through ``tie_out.prompt_checks`` against decode steps of the reference stack on the same load:
  the seven lines of the held pass byte for byte (the chain's result goes on behind every kernel row, so the pass is
  one of reference chains) -- and, where the gated attention block serves the attention layer of the pass (the run's
  own table of a pass names it), the ids of the pass as the run makes it on an eighth gated line, ``next token``;
  every call of a kernel row inside the band of its row against its twin, element by
  element, and every row of its output at a cosine above 0.999 against the twin's row beside it (``blocks of a
  pass``, whose count is the count of kernel rows in the plan of the pass; the largest distance of an element is
  printed with the count beyond 0.02 and gates nothing); the pass as the run makes it against the decode steps
  (``hand-over``); one traced pass (``kernels, a pass``).  On ``native``: 2 tokens, where both projections are on
  their rows, and 1,024 tokens, where the out-projection is and the in-projection is on its chain.  On
  ``fe-entries``: 2 and 32 tokens of one sequence and 8 tokens of four sequences, the first and the last row count of
  the in-projection's row.  At ``L1`` the longest pass the configuration admits (8,192 rows) on ``native`` against
  passes of 1,024 rows.
* **reject** -- what the rows do not serve, on the device's own facts: a pass of 33 rows of one sequence and of 36 rows of
  four sequences selects the in-projection's chain and runs it (no call of the entry is judged); a merge rule other
  than the entry's is declined by name before the load; a model of another head count than the weight's shape follows
  from keeps both projections on their chains; the other two stacks select the chains.

The cells run where the rows serve: the run reads that from the sample's own table -- the GPU class and the stack a row
claims -- and with what its provider needs installed.  Elsewhere they skip by the run's own line: uncovered there, not
passing (the library missing on ``native`` is such a skip).  What a passing cell shows goes to the routing record
(``frost_routing.measured``)."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

IN, OUT, RECURRENCE = "projection.fp8.in", "projection.fp8.out", "linear_attention.prompt"
ENTRY_KEY, LIBRARY_KEY, CHAIN_KEY = "fe.fp8_projection_decode", "flashinfer.bmm_fp8", "torch_ref.linear"
BAND = "bf16_rounding"
BYTE_LINES = ("recurrent state", "history", "attention cache", "last rows", "first new token")
LONGEST = "longest"  # in a case: the tokens per sequence of the longest pass at the run's sequences, by the sample's configuration
SMALLER = 1024  # the rows of the smaller passes the longest pass is held to
LAYERS = 4  # the last four layers of the published order: three linear-attention layers and one attention layer
RECURRENT = 3  # ... the linear-attention layers among them: the calls of each projection in a pass
LAST_ROWS = 32  # the last row count of the in-projection's row: one token tile of the entry


#: the head of every program: the sessions of a route on ``STACK`` and of decode steps on the reference stack, on one load;
#: the plan of every pass the run feeds, resolved before the load, and the rows of the two projections in it.  ``WANTED``:
#: ``(block, key, tokens per sequence)`` a case of the run expects on a kernel row -- where the row does not claim the
#: GPU class or the stack of the run the cell ends in the sample's own SKIP, and where it claims them and does not
#: serve, in a FAIL
HEAD = """
import faulthandler, sys, time
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import blocks, census, tie_out
from model_samples.qwen_dense import QwenDense

STACK, SEQUENCES, LAYERS, WANTED = {stack!r}, {sequences}, {layers}, {wanted!r}
IN, OUT = "projection.fp8.in", "projection.fp8.out"


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"[proj] {{name}}: {{text}}    {{'PASS' if held else 'FAIL'}}")
    return bool(held)


model = QwenDense.reduced(layers=LAYERS)
text = model_samples.TextIO.synthetic(model.geometry.vocab)
passes = model.pass_model()
facts = blocks.DeviceFacts.probe("cuda:0")
# the longest pass at this many sequences is the configuration's (PASS_ROWS and the page of the attention cache)
full = passes.chunk(SEQUENCES)
say(f"[proj] the longest pass: {{full}} tokens per sequence, {{full * SEQUENCES:,}} rows")


def sessions(longest, **more):
    common = dict(sequences=SEQUENCES, device="cuda:0", capacity=longest + 2)
    session = model_samples.Session(model, text, prefill="prompt-pass", stack=STACK, **common, **more)
    return session, common


def kernel_rows(plan):
    # the count of kernel rows in the plan of a pass: every row off its reference chain
    return sum(row.band != "same" for row in plan.rows.values())


def served_or_skip(session, sizes):
    # the rows of the two projections in the plan of every pass the run feeds: resolved here, before the load
    for tokens in sizes:
        plan = session.pass_plan(tokens)
        say(f"[proj] a pass of {{SEQUENCES}} x {{tokens}} tokens: {{IN}} on {{plan.rows[IN].key}}, {{OUT}} on {{plan.rows[OUT].key}}")
        say(f"[proj] the plan of a pass of {{SEQUENCES}} x {{tokens}} tokens has {{kernel_rows(plan)}} kernel rows")
    for block, key, tokens in WANTED:
        tokens = full if tokens == {longest!r} else tokens
        declared = next(row for row in passes.provider_table[block] if row.key == key)
        served = session.pass_plan(tokens).rows[block]
        if served.key == key:
            continue
        claims = f"the row of {{key}} claims {{declared.classes_text()}}, the stacks {{', '.join(declared.stacks)}} and {{declared.serves}}"
        if declared.serves_class(facts.cc) and STACK in declared.stacks:
            say(f"[proj] FAIL {{claims}}: a pass of {{SEQUENCES}} x {{tokens}} tokens of this run serves {{block}} with {{served.key}}")
            raise SystemExit(1)
        say(f"[proj] SKIP {{claims}}: a pass of this run serves {{block}} with {{served.key}} (uncovered here, not passing)")
        raise SystemExit(0)
"""


PASS_PROGRAM = HEAD + """
CASES = {cases!r}
longest = max(sum(calls) for calls in CASES)
generator = torch.Generator().manual_seed(0)
drawn = [torch.randint(0, model.geometry.vocab, (longest,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
session, common = sessions(longest)
plain = model_samples.Session(model, text, share=session, stack="reference", **common)
try:
    say(session.plan_table([plain]))
    served_or_skip(session, sorted({{tokens for calls in CASES for tokens in calls if tokens > 1}}))
except NotImplementedError as error:
    say(f"[proj] SKIP {{error}}")
    raise SystemExit(0)
say(f"[proj] {{model_samples.check_environment().header()}}")
session.load()
plain.load()
passed, unobserved = True, ""
for calls in CASES:
    prompts, start = [], 0
    for tokens in calls:  # a prompt in several calls: one list of one prompt per sequence for each
        prompts.append([one[start : start + tokens] for one in drawn])
        start += tokens
    began = time.perf_counter()
    against = tie_out.prompt_checks(session, plain, prompts, kernels=True)
    say(f"[proj] case {{SEQUENCES}} x {{' + '.join(str(tokens) for tokens in calls)}} tokens: {{against.judged}} lines gated by their bytes or integers")
    say(against.text())
    say(f"[proj] case end ({{time.perf_counter() - began:.0f}} s, not a time of the pass)")
    passed = passed and against.ok
    unobserved = unobserved or against.unobserved
if passed and unobserved:
    say(f"[proj] RAN {{STACK}} stack (kernels not observed: {{unobserved}})")
else:
    say("[proj] PASS" if passed else "[proj] FAIL")
raise SystemExit(0 if passed else 1)
"""


SIZES_PROGRAM = HEAD + """
SMALLER_ROWS = {smaller_rows}
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (full,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
# two sessions of the route on the stack, on one load: passes of the family's size, and of SMALLER_ROWS rows
session, common = sessions(full)
smaller = model_samples.Session(model, text, share=session, prefill="prompt-pass", stack=STACK, pass_rows=SMALLER_ROWS, **common)
try:
    say(session.plan_table([smaller]))
    served_or_skip(session, [full])
    say(f"[proj] the plan of a pass of {{SEQUENCES}} x {{smaller.pass_chunk}} tokens has {{kernel_rows(smaller.pass_plan(smaller.pass_chunk))}} kernel rows")
except NotImplementedError as error:
    say(f"[proj] SKIP {{error}}")
    raise SystemExit(0)
say(f"[proj] {{model_samples.check_environment().header()}}")
session.load()
smaller.load()
began = time.perf_counter()
sizes = tie_out.pass_size_checks(session, smaller, prompts)
say(f"[proj] sizes {{SEQUENCES}} x {{full}} tokens: {{sizes.judged}} lines gated by their bytes or integers")
say(sizes.text())
say(f"[proj] sizes end ({{time.perf_counter() - began:.0f}} s, not a time of the pass)")
# the pass as the run makes it, once more, and that pass traced on its own
session.prefill(prompts)
status, unobserved, kernel_lines = tie_out.pass_kernel_check(session)
for line in kernel_lines:
    say(line)
passed = sizes.ok and status != census.FAIL
if passed and unobserved:
    say(f"[proj] RAN {{STACK}} stack (kernels not observed: {{unobserved}})")
else:
    say("[proj] PASS" if passed else "[proj] FAIL")
raise SystemExit(0 if passed else 1)
"""


REJECT_PROGRAM = HEAD + """
import dataclasses
from model_samples.qwen_dense import configs

CHAIN, ENTRY, LIBRARY, LAST = {chain!r}, {entry!r}, {library!r}, {last_rows}
generator = torch.Generator().manual_seed(0)
session, common = sessions(LAST + 4)
plain = model_samples.Session(model, text, share=session, stack="reference", **common)
try:
    say(session.plan_table([plain]))
    served_or_skip(session, [LAST // SEQUENCES, LAST // SEQUENCES + 1])
except NotImplementedError as error:
    say(f"[proj] SKIP {{error}}")
    raise SystemExit(0)
say(f"[proj] {{model_samples.check_environment().header()}}")
table = passes.provider_table


def planned(sequences, tokens, stack=STACK, of=passes, **options):
    return blocks.plan(table, of.regimes, facts, sequences, tokens, stack, model=of, source=of.table_source, options=options or None)


def keys(plan):
    return plan.rows[IN].key, plan.rows[OUT].key


# one row past the last row count of the in-projection's row: its chain, in the plan of this run and on the device's facts at several sequences
over = LAST // SEQUENCES + 1
passed = hold("one row past the row", session.pass_plan(over).rows[IN].key == CHAIN, f"a pass of {{SEQUENCES}} x {{over}} tokens serves {{IN}} with {{session.pass_plan(over).rows[IN].key}}")
edges = {{(s, t): planned(s, t).rows[IN].key for s, t in ((1, LAST), (1, LAST + 1), (4, LAST // 4), (4, LAST // 4 + 1), (16, 2), (17, 2), (1, 1024), (1, 8192))}}
wanted = {{(1, LAST): ENTRY, (1, LAST + 1): CHAIN, (4, LAST // 4): ENTRY, (4, LAST // 4 + 1): CHAIN, (16, 2): ENTRY, (17, 2): CHAIN, (1, 1024): CHAIN, (1, 8192): CHAIN}}
passed = hold("the row counts of the in-projection's row", edges == wanted, f"{{IN}} by sequences x tokens: {{edges}}") and passed
# the out-projection's row: every row count of a pass on the stack of the library, the chain on the stack of the entries
outs = {{(s, t): planned(s, t).rows[OUT].key for s, t in ((1, 2), (1, 8192), (16, 512), (128, 64))}}
library = LIBRARY if STACK == "native" else CHAIN
passed = hold("the row counts of the out-projection's row", set(outs.values()) == {{library}}, f"{{OUT}} by sequences x tokens: {{outs}}") and passed
# the other two stacks: both chains
for stack in ("fe-cublas", "reference"):
    passed = hold(f"stack {{stack}}", keys(planned(1, 2, stack)) == (CHAIN, CHAIN), f"a pass of 1 x 2 tokens: {{keys(planned(1, 2, stack))}}") and passed
# a merge rule other than the entry's: declined by name, before any load
try:
    planned(1, 2, merge_rule="own_scale", device="cuda:0")
    passed = hold("merge rule", False, "a plan with the merge rule own_scale was not declined")
except NotImplementedError as error:
    passed = hold("merge rule", "cudnn.Fp8ProjectionDecode takes one scale per weight" in str(error) and "own_scale" in str(error), str(error)[:160]) and passed
# a model of another head count than the weight's shape follows from: both projections on their chains
other = QwenDense(dataclasses.replace(model.geometry, la_value_heads=24), reductions=("another head count",)).pass_model()
passed = hold("another weight shape", keys(planned(1, 2, of=other)) == (CHAIN, CHAIN), f"24 value heads: {{keys(planned(1, 2, of=other))}}") and passed
# ... and the pass one row past the row runs: the in-projection on its chain, nothing of the entry judged
session.load()
plain.load()
prompts = [torch.randint(0, model.geometry.vocab, (over,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
against = tie_out.prompt_checks(session, plain, prompts)
say(f"[proj] case {{SEQUENCES}} x {{over}} tokens: {{against.judged}} lines gated by their bytes or integers")
say(against.text())
say("[proj] case end")
passed = passed and against.ok
say("[proj] PASS" if passed else "[proj] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _fields(stack, sequences, wanted, **more):
    return dict(stack=stack, sequences=sequences, layers=LAYERS, wanted=wanted, longest=LONGEST, **more)


def _passes(stack, sequences, cases, wanted, which=""):
    """Prompts of ``cases`` -- each a list of the tokens per sequence of its ``prefill`` calls -- through prompt passes on
    ``stack`` and through decode steps of the reference stack, on one load, in a fresh interpreter (``PASS_PROGRAM``):
    the run's lines.  ``wanted``: the kernel rows the cases expect (``HEAD``)."""
    key = f"model sample qwen_dense prompt pass, the projections on their kernel rows, {sequences} sequence{'s' if sequences > 1 else ''}{which}, stack {stack}"
    unobserved = f"RAN {stack} stack (kernels not observed: "
    return area._program(
        PASS_PROGRAM, "[proj]", key, "run of prompt passes with the projections' rows", unobserved, **_fields(stack, sequences, wanted, cases=cases)
    )


def _case(out, sequences, calls):
    """The lines of one case of a program in a run's output: its header and its named lines."""
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"[proj] case {sequences} x {' + '.join(str(tokens) for tokens in calls)} tokens: "))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[proj] case end"))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body[1:] if line.startswith("  ") and not line.startswith("    ")}
    return lines[start], body, named


def _row_holds(body, block, calls):
    """The line of a kernel row of a projection under ``blocks of a pass``: ``calls`` calls inside the band of the row,
    element by element, and every row of their outputs at a cosine above 0.999 against the twin's row beside it; the
    largest distance of an element is printed with the count beyond 0.02.  -> what the record keeps of it."""
    judged = [line for line in body if line.split()[:1] == [block] and "[band: " in line]
    assert len(judged) == 1 and judged[0].endswith(f"[band: {BAND}]  PASS"), judged
    assert int(judged[0].split()[1]) == calls, f"one call of {block} a linear-attention layer and part: {judged[0]}"
    units = re.search(r"largest distance ([0-9.]+) bf16 units; ([0-9.]+)% of elements differ by one unit", judged[0])
    assert units and 0.0 <= float(units.group(1)) <= 1.0, f"every element within one bf16 rounding of the twin's: {judged[0]}"
    bar = _bar(judged[0])
    element = re.search(r", the largest distance of an element ([0-9.e+-]+), ([0-9,]+) beyond 0\.02 \(printed, not gated\)  \[band: ", judged[0])
    assert element, f"the element distance is printed and gates nothing: {judged[0]}"
    return f"{block} {calls} calls: {float(units.group(1)):.2f} bf16 units at most, cosine of a row {bar:.9f} at the smallest, an element {float(element.group(1)):.4g} at most (printed)"


def _bar(line):
    """The smallest cosine of a row of a bf16 output of the calls of a line under ``blocks of a pass``, as the line prints it:
    gated above 0.999."""
    found = re.search(r"; of a pass: the cosine of a row of a bf16 output >= ([0-9.]+) \(gated above ([0-9.]+)\), the largest distance of an element ", line)
    assert found and float(found.group(2)) == 0.999 < float(found.group(1)) <= 1.0, f"the cosine bar of a row-wise block of a pass: {line}"
    return float(found.group(1))


def _kernel_rows(out, sequences, tokens):
    """The count of kernel rows in the plan of a pass of the run, as the run printed it from that plan."""
    found = re.search(rf"^\[proj\] the plan of a pass of {sequences} x {tokens} tokens has (\d+) kernel rows$", out, re.MULTILINE)
    assert found, f"the run prints the count of kernel rows of a pass of {sequences} x {tokens} tokens"
    return int(found.group(1))


def _a_pass_holds(out, sequences, tokens, rows):
    """What a case of one pass shows; ``rows``: the blocks among the two projections that are on their kernel row in it.
    -> what the record keeps of it."""
    header, body, named = _case(out, sequences, [tokens])
    several = f"{sequences} sequence{'s' if sequences > 1 else ''}"
    assert body[0] == f"prompt passes against decode steps ({several}, a prompt of {tokens} tokens fed as {tokens:,} tokens; {LAYERS} layers)", body[0]
    # the seven lines of the held pass; and, where the run's table of a pass names the gated attention block for the attention layer, the ids of
    # the pass as the run makes it (``next token``): one more gated line
    gated = 7 + area._pass_has_the_block(out.splitlines())
    assert header.endswith(f": {gated} lines gated by their bytes or integers"), "the held pass against decode steps of the reference stack: every line gated"
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES), "behind every kernel row the chain's result goes on: a pass of reference chains"
    count = _kernel_rows(out, sequences, tokens)  # every kernel row of the plan of this pass is judged, and inside its band: no other count passes
    assert count >= len(rows) and named["blocks of a pass"].startswith(
        f"  blocks of a pass  {count} of {count} kernel row{'s' if count != 1 else ''} of the passes inside their bands against "
    ), named["blocks of a pass"]
    assert named["blocks of a pass"].endswith("    PASS"), named["blocks of a pass"]
    judged = [line.split()[0] for line in body if "[band: " in line and line.startswith("    ")]
    assert len(judged) == count and [block for block in judged if block in (IN, OUT)] == list(rows), f"the projections on a kernel row in this pass: {judged}"
    kept = [_row_holds(body, block, RECURRENT) for block in rows]
    assert f"    band {BAND}: finite and within one bf16 rounding" in body, "the band's text, once"
    handed = named["hand-over"]
    assert handed.endswith("    PASS"), handed
    equal = re.search(r"the ids behind (\d+) of (\d+) parts equal; ", handed)
    assert equal and int(equal.group(1)) == int(equal.group(2)) == 1, handed
    kernels = [line for line in body if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    return f"{sequences} x {tokens:,} tokens: {'; '.join(kept)}; hand-over PASS; kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}"


def _served(out, sequences, tokens):
    """``(key of the in-projection, key of the out-projection)`` in the plan of a pass of the run, as the run printed them."""
    found = re.search(rf"^\[proj\] a pass of {sequences} x {tokens} tokens: {re.escape(IN)} on (\S+), {re.escape(OUT)} on (\S+)$", out, re.MULTILINE)
    assert found, f"the run prints the rows of the projections in a pass of {sequences} x {tokens} tokens"
    return found.group(1), found.group(2)


@pytest.mark.L0
def test_a_prompt_pass_on_the_sample_stack_runs_the_projections_on_their_kernel_rows():
    """Stack ``native``, one sequence.  A prompt of 2 tokens: the smallest pass, both projections on their kernel rows -- the
    in-projection on the entry, the out-projection on the library's multiply.  A prompt of 1,024 tokens: the
    out-projection on its row, the in-projection on its chain (its row ends at 32 rows)."""
    cases = [[2], [1024]]
    out = _passes("native", 1, cases, [(IN, ENTRY_KEY, 2), (OUT, LIBRARY_KEY, 2), (OUT, LIBRARY_KEY, 1024)])
    assert _served(out, 1, 2) == (ENTRY_KEY, LIBRARY_KEY) and _served(out, 1, 1024) == (CHAIN_KEY, LIBRARY_KEY)
    kept = [_a_pass_holds(out, 1, 2, (IN, OUT)), _a_pass_holds(out, 1, 1024, (OUT,))]
    frost_routing.measured("model sample qwen_dense prompt pass, the projections on their kernel rows, stack native", "; ".join(kept))


@pytest.mark.L0
@pytest.mark.parametrize("sequences, sizes", [(1, (2, LAST_ROWS)), (4, (LAST_ROWS // 4,))], ids=["1 sequence", "4 sequences"])
def test_the_in_projection_of_a_short_prompt_pass_runs_on_the_entry(sequences, sizes):
    """Stack ``fe-entries``: the first and the last row count of the in-projection's row -- 2 and 32 tokens of one sequence,
    and 8 tokens of four sequences, which are 32 rows.  The out-projection is on its chain on this stack."""
    out = _passes("fe-entries", sequences, [[tokens] for tokens in sizes], [(IN, ENTRY_KEY, tokens) for tokens in sizes])
    assert all(_served(out, sequences, tokens) == (ENTRY_KEY, CHAIN_KEY) for tokens in sizes)
    kept = [_a_pass_holds(out, sequences, tokens, (IN,)) for tokens in sizes]
    several = f"{sequences} sequence{'s' if sequences > 1 else ''}"
    frost_routing.measured(f"model sample qwen_dense prompt pass, the in-projection on the entry, {several}, stack fe-entries", "; ".join(kept))


@pytest.mark.L0
@pytest.mark.parametrize("sequences", [1, 4], ids=["1 sequence", "4 sequences"])
def test_what_the_rows_of_the_projections_do_not_serve(sequences):
    """Stack ``fe-entries``, on the device's own facts: one row past the in-projection's row -- 33 tokens of one sequence, 9
    tokens of four -- the block is on its chain and the pass runs with nothing of the entry judged; the row counts at
    which each row serves; the chains on the other two stacks; a merge rule other than the entry's declined by name; a
    model of another head count on both chains."""
    over = LAST_ROWS // sequences + 1
    key = f"model sample qwen_dense prompt pass, what the projections' rows do not serve, {sequences} sequence{'s' if sequences > 1 else ''}, stack fe-entries"
    fields = _fields(
        "fe-entries", sequences, [(IN, ENTRY_KEY, LAST_ROWS // sequences)], chain=CHAIN_KEY, entry=ENTRY_KEY, library=LIBRARY_KEY, last_rows=LAST_ROWS
    )
    out = area._program(REJECT_PROGRAM, "[proj]", key, "run of what the projections' rows do not serve", **fields)
    assert _served(out, sequences, LAST_ROWS // sequences) == (ENTRY_KEY, CHAIN_KEY) and _served(out, sequences, over) == (CHAIN_KEY, CHAIN_KEY)
    held = [line for line in out.splitlines() if line.startswith("[proj] ") and line.endswith(("    PASS", "    FAIL"))]
    names = [line[len("[proj] ") :].split(":")[0] for line in held]
    assert names == [
        "one row past the row",
        "the row counts of the in-projection's row",
        "the row counts of the out-projection's row",
        "stack fe-cublas",
        "stack reference",
        "merge rule",
        "another weight shape",
    ], names
    assert all(line.endswith("    PASS") for line in held), held
    # the pass one row past the row: held byte for byte, and no call of the in-projection judged -- it ran on its chain
    header, body, named = _case(out, sequences, [over])
    gated = 7 + area._pass_has_the_block(out.splitlines())  # ... and the ids of the pass as the run makes it, where the gated attention block serves
    assert header.endswith(f": {gated} lines gated by their bytes or integers")
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES)
    judged = [line.split()[0] for line in body if "[band: " in line and line.startswith("    ")]
    assert IN not in judged and OUT not in judged, f"no kernel row of a projection served this pass: {judged}"
    count = _kernel_rows(out, sequences, over)
    assert len(judged) == count and named["blocks of a pass"].startswith(
        f"  blocks of a pass  {count} of {count} kernel row{'s' if count != 1 else ''} of the passes inside their bands against "
    ), named["blocks of a pass"]
    frost_routing.measured(
        key, f"{len(held)} lines PASS; a pass of {sequences} x {over} tokens on the in-projection's chain: {gated} lines gated, byte-identical"
    )


@pytest.mark.L1
def test_the_longest_prompt_pass_runs_its_out_projection_on_the_library():
    """Stack ``native``, one sequence of as many tokens as one pass admits -- 8,192, read from the sample's configuration --
    against the same prompt in eight passes of 1,024 rows of a second session of the stack
    (``tie_out.pass_size_checks``).  Both sides are fed under the hook with the chain's result going on: the seven
    lines are gated byte for byte, and the out-projection is judged inside the band of its row, and every row of its
    output at the cosine bar, at every layer of the one pass and of the eight.  The in-projection is on its chain at
    both sizes."""
    key = "model sample qwen_dense prompt pass, the longest pass against smaller passes with the out-projection on the library, 1 sequence, stack native"
    unobserved = "RAN native stack (kernels not observed: "
    fields = _fields("native", 1, [(OUT, LIBRARY_KEY, LONGEST)], smaller_rows=SMALLER)
    out = area._program(SIZES_PROGRAM, "[proj]", key, "run of the longest prompt pass against smaller passes", unobserved, **fields)
    lines = out.splitlines()
    found = re.search(r"^\[proj\] the longest pass: (\d+) tokens per sequence, ", out, re.MULTILINE)
    assert found, "the run prints the longest pass of its configuration"
    full = int(found.group(1))
    count = full // SMALLER
    assert full % SMALLER == 0 and count > 1, "the longest pass is several passes of the smaller session"
    assert _served(out, 1, full) == (CHAIN_KEY, LIBRARY_KEY)
    gated = 7 + area._pass_has_the_block(lines)  # ... and the ids of the one pass as the run makes it, where the gated attention block serves
    assert f"[proj] sizes 1 x {full} tokens: {gated} lines gated by their bytes or integers" in lines, "both sides held: every line gated"
    start = lines.index(
        f"prompt passes against smaller prompt passes (1 sequence, a prompt of {full} tokens fed as {full:,} tokens against {count} x {SMALLER:,} tokens; {LAYERS} layers)"
    )
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[proj] sizes end "))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body if line.startswith("  ") and not line.startswith("    ")}
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES), "the held passes of both sizes are passes of reference chains"
    of_sides = [line for line in body if line.startswith("  blocks of a pass  ")]
    assert len(of_sides) == 2 and all(line.endswith("    PASS") for line in of_sides), of_sides
    for line, size in zip(of_sides, (full, SMALLER)):  # every kernel row of the plan of a pass of either size, and no other count
        rows = _kernel_rows(out, 1, size)
        assert line.startswith(
            f"  blocks of a pass  {rows} of {rows} kernel row{'s' if rows != 1 else ''} of the passes of up to {size:,} tokens per sequence inside "
        ), line
    judged = [line for line in body if line.split()[:1] == [OUT] and "[band: " in line]
    assert len(judged) == 2 and all(line.endswith(f"[band: {BAND}]  PASS") for line in judged), judged
    assert [int(line.split()[1]) for line in judged] == [RECURRENT, RECURRENT * count], "one call of the out-projection a linear-attention layer and pass"
    bars = [_bar(line) for line in judged]
    assert not [line for line in body if line.split()[:1] == [IN] and "[band: " in line], "the in-projection is on its chain at both sizes"
    assert named["hand-over"].endswith("    PASS"), named["hand-over"]
    kernels = [line for line in lines if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    frost_routing.measured(
        "model sample qwen_dense prompt pass, the out-projection on the library: the longest pass against smaller passes",
        f"{full:,} tokens against {count} x {SMALLER:,}: cosine of a row {bars[0]:.9f} at the smallest in the one pass, {bars[1]:.9f} in the smaller ones; "
        "hand-over PASS; "
        f"kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}",
    )
