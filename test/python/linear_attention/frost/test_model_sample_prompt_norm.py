# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the kernel row of the add + RMSNorm + quantise of a prompt pass of the model sample (``samples/models``):
the decode step's entry (``cudnn.AddNormQuantDecode``) at the rows of a pass, one launch per call in the form of the
call's site, on the stack of cuDNN Frontend's entries (``fe-entries``).  The host tests of the row are
``test/python/misc/test_model_samples_prompt_norm.py``; here the entry itself runs.

Every cell is a small program in a fresh interpreter (the helper of ``test_model_sample_qwen_dense``), on seeded
weights:

* **the six forms, at L0** -- the block of the pass's plan called at each of its six call sites with seeded rows, at 2
  rows (the smallest pass), 1,024 rows and the longest pass the configuration admits (8,192 rows), each call against
  the twin of the row from the same operands: inside the band ``add_norm_quant`` and with every row of every bf16
  output at a cosine above the bar of a row-wise block of a pass (``tie_out.BLOCK_COSINE``).  And what must not
  pass: the entry declines one row more than the longest pass; a pass of one row more has no plan; a call judged
  against the twin's bracket of ANOTHER site fails the band -- the line can fail.
* **a pass, at L0** -- one sequence: a prompt of 2 tokens and one of 1,024, each one pass, through
  ``tie_out.prompt_checks`` against decode steps of the reference stack on the same load.  The seven lines of the held
  pass byte for byte -- the hook goes on with the chain's own result behind every call of the entry --, the entry at
  every one of its calls inside the band and the cosine bar (``blocks of a pass``), the pass as the run makes it
  against the decode steps (``hand-over``), and one traced pass in which every call of the block made the one launch
  its row states (``kernels, a pass``).  Four layers: nine calls of the entry a pass, at five of its six sites.
* **four sequences and the first-layer form of an attention layer, at L1** -- four sequences of 256 tokens; and a model
  of one layer, an attention layer, whose first norm is the sixth site form (2 and 64 tokens).
* **the longest pass against smaller passes, at L1** -- one sequence of 8,192 tokens against the same prompt in passes of
  1,024 rows of a second session of the stack (``tie_out.pass_size_checks``): both sides held, the seven lines byte
  for byte, the entry inside its band and the bar at every call of the one pass and of the eight.

The cells run where the row serves: the run reads that from the sample's own table -- the GPU class and the stack the
row claims.  Elsewhere they skip by the run's own line -- uncovered there, not passing.  What a passing cell shows goes
to the routing record (``frost_routing.measured``)."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_prompt_op as op  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

BLOCK = "add_norm_quantize"
KEY = "fe.add_norm_quant_decode"
ENTRY = "cudnn.AddNormQuantDecode"
BAND = "add_norm_quant"
BYTE_LINES = op.BYTE_LINES
SMALLER = 1024  # the rows of the smaller passes the longest pass is held to
LAYERS = 4  # the last four layers of the published order: three linear-attention layers and one attention layer
SITES = ("linear_attention.first", "full_attention.first", "linear_attention", "full_attention", "mlp", "output_head")

#: in a program, behind the plan of the pass: a run whose pass is not on the row of the entry ends in the sample's own
#: SKIP, which names what the row claims -- read from the table, so the cells follow the row and name no class of their own
ROW_OR_SKIP = """
served = of_pass.rows[{block!r}]
if served.key != {key!r}:
    declared = next(row for row in model.pass_model().provider_table[{block!r}] if row.key == {key!r})
    say(
        f"{tag} SKIP the row of the entry claims {{declared.classes_text()}}, the stacks {{', '.join(declared.stacks)}} and "
        f"{{declared.widths_text()}}: the pass of this run is on {{served.key}} (uncovered here, not passing)"
    )
    raise SystemExit(0)
"""


def _row_or_skip(tag):
    return ROW_OR_SKIP.format(block=BLOCK, key=KEY, tag=tag)


FORMS_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import tie_out
from model_samples.qwen_dense import QwenDense

BLOCK, LAYERS, SITES, ROWS, LONGEST = {block!r}, {layers}, {sites!r}, {rows!r}, {longest!r}


def say(text):
    print(text, file=sys.stderr, flush=True)


model = QwenDense.reduced(layers=LAYERS)
text = model_samples.TextIO.synthetic(model.geometry.vocab)
full = model.pass_model().chunk(1)  # the longest pass of one sequence is the configuration's
say(f"[norm] the longest pass: {{full}} tokens per sequence, {{full:,}} rows")
session = model_samples.Session(model, text, sequences=1, device="cuda:0", capacity=full + 2, prefill="prompt-pass", stack="fe-entries")
try:
    say(session.plan_table([]))
    of_pass = session.pass_plan(session.pass_chunk)
except NotImplementedError as error:
    say(f"[norm] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[norm] {{model_samples.check_environment().header()}}")
row = of_pass.rows[BLOCK]
say(f"[norm] the row of {{BLOCK}}: {{row.key}}, band {{row.band}}, form {{tuple(row.form)}}, rows {{row.rows[0]}} to {{row.rows[1]:,}}")
assert tuple(site for site, _ in row.sites) == SITES, "the six call sites of the row"
session.load()
weights = session.weights
hidden = model.geometry.hidden
linear = next(layer for layer in weights.layers if layer.kind == "linear_attention")
attention = next(layer for layer in weights.layers if layer.kind == "full_attention")
# the operands of a call at each site, as the wiring hands them: the norm weight, the quantisation, whether a residual stream is there
OPERANDS = {{
    "linear_attention.first": (linear.input_norm, linear.in_quant, False),
    "full_attention.first": (attention.input_norm, attention.in_quant, False),
    "linear_attention": (linear.input_norm, linear.in_quant, True),
    "full_attention": (attention.input_norm, attention.in_quant, True),
    "mlp": (linear.post_norm, linear.mlp_quant, True),
    "output_head": (weights.final_norm, None, True),
}}


def drawn(rows, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((rows, hidden), generator=generator).to(torch.bfloat16).to("cuda:0")


def judged(block, twin, band, rows, site, judged_as=None):
    # one call of the block against its twin from the same operands -> the statistics of that call; ``judged_as``: the twin is called at another site
    weight, quant, adds = OPERANDS[site]
    branch, residual = drawn(rows, 1), (drawn(rows, 2) if adds else None)
    stats = tie_out.BlockStats(band)
    stats.calls = 1
    out = block(branch, None if residual is None else residual.clone(), weight, quant, site)
    compared = tie_out._tensors(block.compared(out))
    other = site if judged_as is None else judged_as
    ref = twin(branch, residual if OPERANDS[other][2] else None, OPERANDS[other][0], OPERANDS[other][1], other)
    ref_compared = tie_out._tensors(twin.compared(ref))
    tie_out.BlockTap._judge(stats, compared, ref_compared, (), (), 0, twin)
    tie_out._judge_rows(stats, compared, ref_compared)
    return stats


passed = True
for rows in [full if count == LONGEST else count for count in ROWS]:
    plan, reference = session.pass_plan(rows), session.reference_pass_plan(rows)
    block, band = plan[BLOCK], plan.rows[BLOCK].band
    assert plan.rows[BLOCK].key == row.key, "the row serves every row count of a pass"
    twin = block.twin(reference[BLOCK])
    for site in SITES:
        stats = judged(block, twin, band, rows, site)
        say(f"[norm] form {{site}} at {{rows:,}} rows: {{stats.line()}}  [band: {{band}}]  {{'PASS' if stats.ok else 'FAIL'}}")
        passed = passed and stats.ok and stats.row_outputs > 0

# what must not pass.  One row more than the longest pass: the entry declines the launch, and a pass of that size has no plan
block = of_pass[BLOCK]
weight, quant, _ = OPERANDS["linear_attention"]
try:
    block(drawn(full + 1, 1), drawn(full + 1, 2), weight, quant, "linear_attention")
    say(f"[norm] reject: the entry at {{full + 1:,}} rows was launched    FAIL")
    passed = False
except RuntimeError as error:
    declined = isinstance(error.__cause__, NotImplementedError)
    say(f"[norm] reject: the entry at {{full + 1:,}} rows: {{error}}    {{'PASS' if declined else 'FAIL'}}")
    passed = passed and declined
try:
    session.pass_plan(full + 1)
    say(f"[norm] reject: a pass of {{full + 1:,}} rows has a plan    FAIL")
    passed = False
except NotImplementedError as error:
    say(f"[norm] reject: a pass of {{full + 1:,}} rows has no plan: {{error}}    PASS")
# a call judged against the twin's bracket of another site: other outputs than the form of that site writes, or -- with the same
# outputs -- the bracket of a norm that starts the residual stream where the call added to it.  The band fails each
for site, other in (("full_attention", "linear_attention"), ("output_head", "linear_attention"), ("linear_attention", "linear_attention.first")):
    stats = judged(block, block.twin(session.reference_pass_plan(session.pass_chunk)[BLOCK]), row.band, 64, site, judged_as=other)
    say(f"[norm] reject: a call at {{site}} judged as {{other}}: {{'the band holds it    FAIL' if stats.ok else 'outside the band    PASS'}}")
    passed = passed and not stats.ok
say("[norm] PASS" if passed else "[norm] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _line_holds(line, calls=None):
    """What the line of the entry in a band says where every call was inside: the residual stream equal, nothing outside the
    bracket, nothing off the nearest value beyond the margin, the 8-bit codes those of the normed rows of their call,
    and every row of every bf16 output above the cosine bar.  -> the smallest cosine of a row, as the line prints it."""
    assert line.endswith(f"[band: {BAND}]  PASS"), line
    if calls is not None:
        assert int(line.split()[1]) == calls, f"one call of the entry a norm of the pass: {line}"
    assert "residual stream equal; " in line and "; 0 outside; " in line, line
    assert "; 0 8-bit codes not those of the normed rows of their call; 0 off the nearest value more than " in line, line
    found = re.search(r"of a pass: the cosine of a row of a bf16 output >= ([0-9.]+) \(gated above ([0-9.]+)\), the largest distance of an element ", line)
    assert found and float(found.group(2)) == 0.999 and float(found.group(1)) > float(found.group(2)), f"the cosine bar of a row-wise block: {line}"
    assert line.split("  [band: ")[0].endswith(" (printed, not gated)"), f"the element distance is printed and gates nothing: {line}"
    return float(found.group(1))


@pytest.mark.L0
def test_the_norm_entry_holds_its_six_forms_at_the_rows_of_a_pass():
    """The block of a pass's plan on the entry, called at each of its six call sites at 2 rows, 1,024 rows and the rows of the
    longest pass, against the twin of its row from the same operands: every call inside the band of the row and
    above the cosine bar of a row-wise block of a pass.  One row more than the longest pass is declined by the
    entry and has no plan; a call judged against the bracket of another site is outside the band."""
    key = "model sample qwen_dense prompt pass, the add + RMSNorm + quantise on the decode entry: the six forms, stack fe-entries"
    fields = dict(block=BLOCK, layers=LAYERS, sites=SITES, rows=(2, 1024, op.LONGEST), longest=op.LONGEST, row_or_skip=_row_or_skip("[norm]"))
    out = area._program(FORMS_PROGRAM, "[norm]", key, "run of the six forms of the norm entry at the rows of a pass", **fields)
    lines = out.splitlines()
    found = re.search(r"^\[norm\] the longest pass: (\d+) tokens per sequence, ", out, re.MULTILINE)
    assert found, "the run prints the longest pass of its configuration"
    full = int(found.group(1))
    assert (
        f"[norm] the row of {BLOCK}: {KEY}, band {BAND}, form (('PDL', True), ('PDL_RELEASE', True)), rows 2 to {full:,}" in lines
    ), "the step's row at the rows of a pass"
    cosines = []
    for rows in (2, 1024, full):
        for site in SITES:
            (line,) = [line for line in lines if line.startswith(f"[norm] form {site} at {rows:,} rows: ")]
            cosines.append(_line_holds(line))
    rejected = [line for line in lines if line.startswith("[norm] reject: ")]
    assert len(rejected) == 5 and all(line.endswith("    PASS") for line in rejected), rejected
    assert f"the entry at {full + 1:,} rows: cudnn.AddNormQuantDecode declined the operands of this step: " in rejected[0], rejected[0]
    assert f"a pass of {full + 1:,} rows has no plan: " in rejected[1], rejected[1]
    assert all(line.endswith(": outside the band    PASS") for line in rejected[2:]), "the band fails a call judged against another site's bracket"
    frost_routing.measured(
        "model sample qwen_dense prompt pass, the norm entry: the six forms at the rows of a pass",
        f"6 forms x (2, 1,024, {full:,}) rows inside {BAND}; the smallest cosine of a row {min(cosines):.9f}; 5 rejects held",
    )


def _passes(sequences, cases, layers=LAYERS, which=""):
    """Prompts of ``cases`` -- each a list of the tokens per sequence of its ``prefill`` calls -- through prompt passes on the
    stack ``fe-entries`` and through decode steps of the reference stack, on one load, in a fresh interpreter (the
    program of the recurrence's cells, which names no block of its own): the run's lines.  The session of the route
    selects the row of the recurrence alone by the override of that module (``op.OVERRIDE``), as its cells do: the
    norms are held beside that row here, and beside the row a pass takes by default in the cells of the route."""
    key = f"model sample qwen_dense prompt pass, the norms on the decode entry, {sequences} sequence{'s' if sequences > 1 else ''}{which}, stack fe-entries"
    # the program counts the kernel rows of the plans of its passes by the rule of that module (``op.KERNEL_ROWS``), as its cells have it
    fields = dict(sequences=sequences, cases=cases, layers=layers, block=BLOCK, longest=op.LONGEST, row_or_skip=_row_or_skip("[op]"), override=op.OVERRIDE)
    return area._program(op.PASS_PROGRAM, "[op]", key, "run of prompt passes with the norms on the decode entry", kernel_rows=op.KERNEL_ROWS, **fields)


def _judged_rows(out, rows, linear=True):
    """The count of kernel rows a pass of ``rows`` rows of a run is judged in, as the cells of the prompt route take it
    (``area._pass_judged_rows``), read from the run's own table of a pass: the norm's row, the recurrence's, the gated
    attention block where the table names it for the attention layer, the blocks of the MLP and of the head the table
    names on a kernel row (``area._pass_rows_behind``), the rows of the two projections by what the table names for them
    and by the rows of the pass (``area._pass_graph_blocks``: the in-projection's entry in a pass of up to 32 rows and
    the graph behind it; the graph of the out-projection from 64 rows).  The MLP's gate / up's entry is among the blocks
    the table names, at every row count of a pass.
    ``linear``: the model has a linear-attention layer.  One without it calls neither the recurrence nor its
    projections: the table still names their rows, and no call is judged in them."""
    lines = out.splitlines()
    on_rows = tuple(block for block in area._pass_kernel_rows(lines) if linear or block != area.PASS_KERNEL_BLOCK)
    assert BLOCK in on_rows, f"the run's table of a pass names the row of the norm's entry; its kernel rows: {on_rows}"
    behind, graph = area._pass_rows_behind(lines), area._pass_graph_blocks(lines)
    return area._pass_judged_rows(on_rows, area._pass_has_the_library_row(lines), "fe-entries", rows, area._pass_has_the_block(lines), behind, graph)


def _a_pass_holds(out, sequences, calls, layers, linear=True):
    """What a case of one pass shows: the lines of the held pass byte for byte, every kernel row of the plan of the pass inside
    its band (the count of ``_judged_rows``; ``linear`` as there), the entry at every norm of the pass, the hand-over and
    the traced pass.  -> what the record keeps of it."""
    (tokens,) = calls
    header, body, named = op._case(out, sequences, calls)
    rows = op._kernel_rows(out)  # the names of the run's own table of a pass: the gated attention block among them where it serves the attention layer
    kernel_rows = _judged_rows(out, sequences * tokens, linear)
    several = f"{sequences} sequence{'s' if sequences > 1 else ''}"
    assert body[0] == f"prompt passes against decode steps ({several}, a prompt of {tokens} tokens fed as {tokens:,} tokens; {layers} layers)", body[0]
    gated = 7 + (op.OTHER in rows)  # the seven lines of the held pass; and, with the gated attention block, the ids of the pass as the run makes it
    assert header.endswith(f": {gated} lines gated by their bytes or integers"), "the held pass against decode steps of the reference stack: every line gated"
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES), "the held pass goes on with the chain's result behind every call of the entry"
    said = f"{kernel_rows} of {kernel_rows} kernel row{'s' if kernel_rows != 1 else ''}"
    assert named["blocks of a pass"].startswith(f"  blocks of a pass  {said} of the passes inside their bands against the fp64-accumulated reference chain, ")
    assert named["blocks of a pass"].endswith("    PASS"), named["blocks of a pass"]
    judged = [line for line in body if line.split()[:1] == [BLOCK] and "[band: " in line]
    assert len(judged) == 1, judged
    cosine = _line_holds(judged[0], calls=2 * layers + 1)
    handed = named["hand-over"]
    assert handed.endswith("    PASS"), handed
    equal = re.search(r"the ids behind (\d+) of (\d+) parts equal; ", handed)
    assert equal and int(equal.group(1)) == int(equal.group(2)) == 1, handed
    op._the_other_row_holds(body, rows, [op.ATTENTION])  # the gated attention block, where it serves the one attention layer of either model: its line
    if op.OTHER in rows:  # ... and the ids of the pass as the run makes it with the block's results going on: a gate of their own
        chosen = "  next token        the ids behind the prompt and behind each of its 1 part are those of the decode steps"
        assert named["next token"] == f"{chosen}    PASS", named["next token"]
    else:
        assert "next token" not in named, named["next token"]
    # one traced pass: every call's launches are held to the row of its block -- the entry's one launch a call of the norm
    kernels = [line for line in body if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    return f"{sequences} x {tokens:,} tokens: {2 * layers + 1} calls inside {BAND}, cosine of a row >= {cosine:.9f}; kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}"


@pytest.mark.L0
def test_a_prompt_pass_of_one_sequence_runs_its_norms_on_the_decode_entry():
    """One sequence, a prompt of 2 tokens -- the smallest pass -- and one of 1,024: each one pass of four layers, nine calls of
    the entry at five of its six sites, beside the recurrence on its operation, the attention layer on the gated
    attention block, the head's quantise on its entry and the MLP's gate / up on its entry -- in the pass of 2 rows on
    the row of its token tile, in the pass of 1,024 rows on its interim row -- and, in the pass of 2 rows, beside the
    in-projection on the decode step's row, which a pass of up to 32 rows has; in the pass of 1,024 rows beside the two
    projections on the graph the sample builds.  The count of kernel rows is the plan's of each pass, read from the
    run's own table (``_judged_rows``)."""
    cases = [[2], [1024]]
    out = _passes(1, cases)
    assert f"the row of {BLOCK}: {KEY}, band {BAND}, form (('PDL', True), ('PDL_RELEASE', True))" in out, "the step's row, in the step's launch form"
    frost_routing.measured(
        "model sample qwen_dense prompt pass, the norms on the decode entry, 1 sequence: the passes",
        "; ".join(_a_pass_holds(out, 1, calls, LAYERS) for calls in cases),
    )


@pytest.mark.L1
def test_a_prompt_pass_of_four_sequences_runs_its_norms_on_the_decode_entry():
    """Four sequences of 256 tokens: one pass of 1,024 rows."""
    cases = [[256]]
    out = _passes(4, cases)
    frost_routing.measured(
        "model sample qwen_dense prompt pass, the norms on the decode entry, 4 sequences: the passes",
        "; ".join(_a_pass_holds(out, 4, calls, LAYERS) for calls in cases),
    )


@pytest.mark.L1
def test_the_first_norm_of_a_model_that_starts_with_an_attention_layer_is_the_sixth_form():
    """A model of one layer, an attention layer: its first norm starts the residual stream at the site of an attention layer
    -- the form no pass of the published order calls.  Three calls of the entry a pass; the model calls neither the
    recurrence nor its projections, so the other kernel rows judged are the gated attention block, where the run's
    table names it for that layer, the head's quantise entry and the MLP's gate / up entry, in these passes on the
    rows of its token tiles."""
    cases = [[2], [64]]
    out = _passes(1, cases, layers=1, which=", one attention layer")
    frost_routing.measured(
        "model sample qwen_dense prompt pass, the norms on the decode entry, one attention layer: the passes",
        "; ".join(_a_pass_holds(out, 1, calls, 1, linear=False) for calls in cases),
    )


@pytest.mark.L1
def test_the_longest_prompt_pass_with_its_norms_on_the_decode_entry_is_held_to_passes_of_1024_rows():
    """One sequence of as many tokens as one pass admits -- 8,192, read from the sample's configuration -- against the same
    prompt in eight passes of 1,024 rows of a second session of the stack on the same load
    (``tie_out.pass_size_checks``).  Both sides are fed under the hook with the chain's result going on: the seven lines
    are gated byte for byte, and the entry is judged inside the band of its row and the cosine bar at every norm of
    the one pass and of the eight -- nine calls and seventy-two."""
    key = "model sample qwen_dense prompt pass, the norms on the decode entry, the longest pass against smaller passes, 1 sequence, stack fe-entries"
    fields = dict(sequences=1, smaller_rows=SMALLER, layers=LAYERS, block=BLOCK, row_or_skip=_row_or_skip("[op]"), kernel_rows=op.KERNEL_ROWS)
    fields["override"] = op.OVERRIDE  # both sessions select the row of the recurrence alone, as the cells of that module do
    out = area._program(op.SIZES_PROGRAM, "[op]", key, "run of the longest prompt pass against smaller passes, the norms on the decode entry", **fields)
    lines = out.splitlines()
    found = re.search(r"^\[op\] the longest pass: (\d+) tokens per sequence, ", out, re.MULTILINE)
    assert found, "the run prints the longest pass of its configuration"
    full = int(found.group(1))
    count = full // SMALLER
    assert full % SMALLER == 0 and count > 1, "the longest pass is several passes of the smaller session"
    rows = op._kernel_rows(out)  # the names of the run's own table of a pass: the gated attention block among them where it serves the attention layer
    gated = 7 + (op.OTHER in rows)  # the seven lines of the held passes; and, with the gated attention block, the ids of the one pass as the run makes it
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
    # the count on either line: the plan's of a pass of that size, as the cells of the route take it from the run's own table (``_judged_rows``)
    assert len(of_sides) == 2 and all(
        op._every_row_inside(line, _judged_rows(out, size), f" of up to {size:,} tokens per sequence") for line, size in zip(of_sides, (full, SMALLER))
    ), of_sides
    assert all(line.endswith("    PASS") for line in of_sides), of_sides
    judged = [line for line in body if line.split()[:1] == [BLOCK] and "[band: " in line]
    assert len(judged) == 2, judged
    cosines = [_line_holds(line, calls=calls) for line, calls in zip(judged, (2 * LAYERS + 1, (2 * LAYERS + 1) * count))]
    op._the_other_row_holds(body, rows, [op.ATTENTION, op.ATTENTION * count])  # the gated attention block, where it serves: its line per side
    handed = named["hand-over"]
    assert handed.endswith("    PASS"), handed
    if op.OTHER in rows:  # the ids of the one pass as the run makes it with the block's results going on: a gate of their own
        chosen = "  next token        the ids behind the prompt and behind every part end both sides share, 1 of 1, are those of the smaller passes    PASS"
        assert named["next token"] == chosen, named["next token"]
    else:
        assert "next token" not in named, named["next token"]
    frost_routing.measured(
        "model sample qwen_dense prompt pass, the norms on the decode entry, 1 sequence: the longest pass against smaller passes",
        f"{full:,} tokens against {count} x {SMALLER:,}: inside {BAND} at {2 * LAYERS + 1} and {(2 * LAYERS + 1) * count} calls, cosine of a row >= "
        f"{cosines[0]:.9f} and {cosines[1]:.9f}; hand-over {handed.rsplit('    ', 1)[-1]}",
    )
