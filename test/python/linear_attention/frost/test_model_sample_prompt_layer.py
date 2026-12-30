# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the row of a prompt pass of the model sample (``samples/models``) that runs three parts of a
linear-attention layer on entries of cuDNN Frontend, ONE call each a layer for the whole pass: the causal conv
(``cudnn.ops.causal_conv1d``), the recurrence (``cudnn.linear_attention.gated_delta_net``) and the gated RMSNorm with
the static 8-bit quantisation (``cudnn.GatedNormQuantPrefill``), at the published head pair of the family (16 key
heads, 48 value heads of 128), on the stack of cuDNN Frontend's entries (``fe-entries``).  The beta / alpha projection
has no entry and stays the reference chain's function, called once a layer for the rows of the pass.  The row is
the second of its block; the cells name it by an override of the block, so they hold this row wherever it stands
in the table.  The row above it -- the default of a pass where it serves -- runs the same three entries and makes
the gate values in ONE call of the bf16 multiply of a graph the sample builds (``cudnn.pygraph``, numerical note
``BATCH_INVARIANT``), with the queries, keys and values read as columns of the conv's rows: its cells are the last
section here, named by an override as well.  The host tests of both rows are
``test/python/misc/test_model_samples_prompt_layer.py``; here the entries themselves run.

Every cell is a small program in a fresh interpreter (the helper of ``test_model_sample_qwen_dense``), on seeded
weights:

* **accept** -- prompts through passes on the row against decode steps of the reference stack on the same load
  (``tie_out.prompt_checks``): the seven lines of the held pass byte for byte, every part of the block inside its own
  entry's band (``blocks of a pass``, band ``gdn_prompt_entries``), the gate values of the one call a layer byte for
  byte the chain's token by token (``gate values``), the pass as the run makes it (``hand-over``) and one traced pass
  (``kernels, a pass``).  At one sequence: two tokens, the smallest pass -- fewer tokens than the
  conv has taps --, and 65 tokens.  At four sequences: a prompt in two calls of 64 tokens, the second pass from the
  state and the conv history the first left in the slots.
* **reject** -- the same checks with ONE defect planted in what the adapter hands an entry or takes from it: the conv's
  taps in reverse order, the norm weight doubled, one code changed.  Each must fail the block's line by what it did
  while the seven lines of the held pass still hold.  And one planted in the gate values: one value of a call moved
  to the bf16 value next to it must fail the line ``gate values`` by its count.  The same prompt without a defect
  passes.
* **the row above, its statements against the block's below** -- the prompts of the accept cells through passes as the
  run makes them, twice from a fresh state: once as the row calls its entries (the logits and ``cu_seqlens`` where
  they stand, the history as one slice of the session's pool) and once with those statements replaced by the ones
  of the block it extends (the copies, the cast of the slot ids, the gather and the scatter).  The codes and the
  recurrence's rows of every call, the state pool and the history pool of every layer -- every slot -- and the first
  new ids are the same bytes.

The attention layer of these passes is on a kernel row too where a row of the gated attention block serves it -- the
same GPU class, this stack, one sequence and four: both accept cells there, not the reject cell of two sequences.  The
run's own table of a pass says so, and an accept cell follows it: the block's line stands beside the row's under
``blocks of a pass``, inside its band; the ids of the pass as the run makes it are held on the line ``next token``,
one more gated line; and the traced pass holds the block's kernels of a call in the order of its row with nothing
between them.  The cells of that block are in ``test_model_sample_qwen_dense``.

The cells run where the row serves: the run reads that from the sample's own table.  Elsewhere they skip by the run's
own line -- uncovered there, not passing."""

import importlib.util
import re
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

BLOCK = "linear_attention.prompt"
KEY = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates"
GATES = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16"  # the row above it: the gate values on a kernel
BYTE_LINES = ("recurrent state", "history", "attention cache", "last rows", "first new token")
LAYERS = 4  # the last four layers of the published order: three linear-attention layers and one attention layer
RECURRENT = 3  # ... the linear-attention layers among them: the calls of each entry in a pass
ATTENTION = 1  # ... and the attention layers: the calls of the gated attention block in a pass, where a row of it serves the layer
OTHER = "attention.prompt"  # the block of that layer
OTHER_BAND = "attention_block_extend"  # ... and the band of its kernel row
GATE_VALUES = 2 * 48  # a row of a call: the beta and the alpha logit of each of the 48 value heads

HEAD = """
import faulthandler, sys, time
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, loop, tie_out
from model_samples.providers import fe
from model_samples.qwen_dense import QwenDense

SEQUENCES, CASES, LAYERS, BLOCK, KEY = {sequences}, {cases!r}, {layers}, {block!r}, {row!r}
BYTE_LINES = {byte_lines!r}


def say(text):
    print(text, file=sys.stderr, flush=True)


model = QwenDense.reduced(layers=LAYERS)
text = model_samples.TextIO.synthetic(model.geometry.vocab)
longest = max(sum(calls) for calls in CASES)
generator = torch.Generator().manual_seed(0)
drawn = [torch.randint(0, model.geometry.vocab, (longest,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
common = dict(sequences=SEQUENCES, device="cuda:0", capacity=longest + 2)
# the session of the route on the stack of cuDNN Frontend's entries, its linear-attention layers on the row by an override of the
# block, and one that feeds decode steps on the reference stack
try:
    session = model_samples.Session(model, text, prefill="prompt-pass", stack="fe-entries", overrides={{BLOCK: KEY}}, **common)
    plain = model_samples.Session(model, text, share=session, stack="reference", **common)
    say(session.plan_table([plain]))
    of_pass = session.pass_plan(session.pass_chunk)
    say(census.table(of_pass))
except NotImplementedError as error:
    say(f"[layer] SKIP {{error}}")
    raise SystemExit(0)
say(f"[layer] {{model_samples.check_environment().header()}}")
say(f"[layer] the row of {{BLOCK}}: {{of_pass.rows[BLOCK].key}}, band {{of_pass.rows[BLOCK].band}}")
session.load()
plain.load()


def prompts_of(calls):
    prompts, start = [], 0
    for tokens in calls:  # a prompt in several calls: one list of one prompt per sequence for each
        prompts.append([one[start : start + tokens] for one in drawn])
        start += tokens
    return prompts
"""

ACCEPT_PROGRAM = HEAD + """
passed, unobserved = True, ""
for calls in CASES:
    began = time.perf_counter()
    against = tie_out.prompt_checks(session, plain, prompts_of(calls), kernels=True)
    say(f"[layer] case {{SEQUENCES}} x {{' + '.join(str(tokens) for tokens in calls)}} tokens: {{against.judged}} lines gated by their bytes or integers")
    say(against.text())
    # the blocks of the case's first pass -- the one the case traces -- that are operations with an engine of their own: what its kernel line counts
    first = next(iter(loop.prompt_chunks(0, calls[0], session.pass_chunk, session.pass_model.page)))[1]
    engines = sorted(name for name, block in session.pass_plan(first).items() if any(kernel.relation == "engine" for kernel in block.kernels)) if first > 1 else []
    say(f"[layer] case engines: the plan of its first pass has {{len(engines)}} blocks with an engine of their own ({{', '.join(engines)}})")
    say(f"[layer] case end ({{time.perf_counter() - began:.0f}} s, not a time of the pass)")
    passed = passed and against.ok
    unobserved = unobserved or against.unobserved
if passed and unobserved:
    say(f"[layer] RAN fe-entries stack (kernels not observed: {{unobserved}})")
else:
    say("[layer] PASS" if passed else "[layer] FAIL")
raise SystemExit(0 if passed else 1)
"""

REJECT_PROGRAM = HEAD + """
import dataclasses

CLS = fe.GdnPromptEntriesBlock
REAL = dict(_conv_rows=CLS._conv_rows, _gated_norm=CLS._gated_norm, _gate_values=CLS._gate_values)


def reversed_taps(self, x, slot_ids, p, slots, sequences, tokens):
    return REAL["_conv_rows"](self, x, slot_ids, dataclasses.replace(p, conv_weight=p.conv_weight.flip(1).contiguous()), slots, sequences, tokens)


def doubled_weight(self, o, z, p):
    return REAL["_gated_norm"](self, o, z, dataclasses.replace(p, norm_weight=(p.norm_weight.float() * 2.0).to(torch.bfloat16)))


def other_code(self, o, z, p):
    normed, codes = REAL["_gated_norm"](self, o, z, p)
    codes[0, 0] ^= 1
    return normed, codes


def next_gate_value(self, hidden, p):
    values = REAL["_gate_values"](self, hidden, p)
    values.view(torch.int16)[0, 0] += 1  # one unit of its last bit: the bf16 value next to it
    return values


# a defect -> (the adapter's method it is planted in, the method with the defect, the line that must fail, what that line must say)
OF_BLOCK, OF_GATES = "the block", "the gate values"
DEFECTS = {{
    "the conv's taps in reverse order": ("_conv_rows", reversed_taps, OF_BLOCK, r"conv: [1-9][0-9,]* of [0-9,]+ elements outside the conv's band"),
    "the norm weight doubled": ("_gated_norm", doubled_weight, OF_BLOCK, r"gated norm: [1-9][0-9,]* of [0-9,]+ elements beyond one bf16 unit"),
    "one code changed": ("_gated_norm", other_code, OF_BLOCK, r"the codes NOT THE STATIC RULE'S OF THE ENTRY'S OWN ROWS in [0-9]+ bytes"),
    "one gate value of a call the bf16 value next to it": ("_gate_values", next_gate_value, OF_GATES, r"[0-9,]+ values compared byte for byte, [1-9][0-9,]* differ"),
}}
prompts = prompts_of(CASES[0])
missed = []
for name, (method, planted, which, said) in DEFECTS.items():
    setattr(CLS, method, planted)
    try:
        against = tie_out.prompt_checks(session, plain, prompts, kernels=False)
    finally:
        setattr(CLS, method, REAL[method])
    lines = against.lines
    named = {{line[2:20].strip(): line.rsplit("    ", 1)[-1] for line in lines[1:] if line.startswith("  ") and not line.startswith("    ")}}
    judged = next((line for line in lines if line.startswith(f"    {{BLOCK}} ")), "")
    gates = next((line for line in lines if line.startswith("  gate values  ")), "")
    held = all(named.get(each) == "PASS" for each in ("parts", "position", *BYTE_LINES))
    found = __import__("re").search(said, judged if which == OF_BLOCK else gates)
    if which == OF_BLOCK:
        caught = (not against.ok) and named.get("blocks of a pass") == "FAIL" and judged.endswith("[band: gdn_prompt_entries]  FAIL") and bool(found)
    else:  # the line of the gate values fails by its count, whatever the band of the block says of the recurrence those values fed
        caught = (not against.ok) and named.get("gate values") == "FAIL" and bool(found)
    say(f"[layer] defect '{{name}}': {{f'caught by the line of {{which}}' if caught else 'MISSED'}} ({{found.group(0) if found else 'not said'}}); the seven "
        f"lines of the held pass {{'hold' if held else 'DO NOT HOLD'}}")
    if not (caught and held):
        missed.append(name)
clean = tie_out.prompt_checks(session, plain, prompts, kernels=False)
say(f"[layer] the same prompt without a defect: {{'held' if clean.ok else 'NOT HELD'}}")
passed = not missed and clean.ok
say("[layer] PASS" if passed else f"[layer] MISSED {{', '.join(missed) or 'the clean run'}}")
raise SystemExit(0 if passed else 1)
"""


def _run(program, sequences, cases, which, row=KEY):
    key = f"model sample qwen_dense prompt pass with the conv and the gated norm on entries, {sequences} sequence{'s' if sequences > 1 else ''}, {which}"
    key += ", the gate values on the bf16 multiply" if row == GATES else ""
    fields = dict(sequences=sequences, cases=cases, layers=LAYERS, block=BLOCK, row=row, byte_lines=BYTE_LINES)  # "row": "key" is the helper's own name
    return area._program(program, "[layer]", key, "run of prompt passes with the conv and the gated norm on entries", **fields)


def _case(out, sequences, calls):
    """The lines of one case of ``ACCEPT_PROGRAM`` in a run's output: its header and its named lines."""
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"[layer] case {sequences} x {' + '.join(str(tokens) for tokens in calls)} tokens: "))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[layer] case end "))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body[1:] if line.startswith("  ") and not line.startswith("    ")}
    return lines[start], body, named


def _conv_kernels():
    """The census's pattern for the conv's kernels, which names whichever kernels the operation's route launches."""

    spec = importlib.util.spec_from_file_location("_model_samples_census", area.MODELS / "model_samples" / "census.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a dataclass resolves its module while the file runs
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return dict(module.FAMILIES)["causal_conv1d"]


def _kernel_line_counts_the_plan(body, line):
    """The kernel line of a case counts every call the plan of its traced pass names, and no other count holds: one call
    a linear-attention layer for each block of that plan that is an operation with an engine of its own -- the block
    of this row, and a projection on the graph the sample builds where a pass of that many rows has one --, as the run
    read them from the plan of that pass."""
    engines = re.search(
        r"^\[layer\] case engines: the plan of its first pass has (\d+) blocks with an engine of their own \((.*)\)$", "\n".join(body), re.MULTILINE
    )
    assert engines and BLOCK in engines.group(2).split(
        ", "
    ), "the run prints the blocks of the traced pass with an engine of their own, the block of this row among them"
    counted = RECURRENT * int(engines.group(1))
    assert f"; {counted} of {counted} calls of an operation with an engine of its own launched its kernels" in line, line


def _a_pass_holds(out, sequences, calls, row=KEY):
    """What a case whose every part is a pass shows; -> what the record keeps of it.  ``row``: the row the passes ran on --
    on the row whose gate values a kernel makes (``GATES``) the line of the gate values is that kernel's band, and a
    call has a third operation with an engine of its own, the multiply."""
    header, body, named = _case(out, sequences, calls)
    other = area._pass_has_the_block(out.splitlines())  # the run's own table of a pass: the gated attention block serves its attention layer
    gated = 7 + other  # the seven lines of the held pass; and, with the gated attention block, the ids of the pass as the run makes it
    assert header.endswith(f": {gated} lines gated by their bytes or integers"), "the held pass against decode steps of the reference stack: every line gated"
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES), "every other call of the pass computes what a pass of reference chains computes"
    assert named["blocks of a pass"].endswith("    PASS"), named["blocks of a pass"]
    judged = [line for line in body if line.split()[:1] == [BLOCK] and "[band: " in line]
    assert len(judged) == 1 and judged[0].endswith("[band: gdn_prompt_entries]  PASS"), judged
    assert int(judged[0].split()[1]) == RECURRENT * len(calls), f"one judged call a linear-attention layer and part: {judged[0]}"
    line = judged[0]
    conv = re.search(r"conv: (\d[\d,]*) of (\d[\d,]*) elements outside the conv's band, ([0-9.]+)% of them the bytes of the conv with one rounding", line)
    assert (
        conv and conv.group(1) == "0" and float(conv.group(3)) > 99.0
    ), f"the conv inside its own band, nearly every byte the conv's with one rounding: {line}"
    assert "; conv history equal; " in line and "; every other slot untouched; " in line, line
    ratios = [float(value) for value in re.findall(r"rms ratio ([0-9.e+-]+) at the worst call", line)]
    assert len(ratios) == 2 and all(0.0 <= ratio < 2e-2 for ratio in ratios), f"the rows and the state inside the operation's band: {line}"
    normed = re.search(r"gated norm: (\d[\d,]*) of (\d[\d,]*) elements beyond one bf16 unit", line)
    assert normed and normed.group(1) == "0", line
    assert "; the codes the static rule's of the entry's own rows, byte for byte; " in line, line
    if row == GATES:
        # the gate values: one call of the bf16 multiply a layer and part, every value within one bf16 unit of the chain's token by token
        gates = re.search(
            r": ([\d,]+) values compared in the band bf16_rounding \(finite and within one bf16 rounding\), ([\d,]+) outside it; ([\d,]+) are another byte "
            r"than the chain's, the largest distance (\S+) bf16 units    PASS$",
            named["gate values"],
        )
        assert gates and gates.group(2) == "0" and 0.0 <= float(gates.group(4)) <= 1.0, named["gate values"]
        made = "each call's from ONE call of cuDNN Frontend's bf16 multiply over the rows of its pass"
        assert "byte for byte" not in named["gate values"], named["gate values"]
    else:
        # the gate values: one call of the chain's function a layer and part, every value the chain's token by token
        gates = re.search(r": ([\d,]+) values compared byte for byte, ([\d,]+) differ    PASS$", named["gate values"])
        assert gates and gates.group(2) == "0", named["gate values"]
        made = "each call's from ONE call of the chain's function"
    assert int(gates.group(1).replace(",", "")) == sequences * sum(calls) * RECURRENT * GATE_VALUES, f"every row of every judged call: {named['gate values']}"
    assert f"the beta / alpha logits of {RECURRENT * len(calls)} calls, {made}" in named["gate values"]
    assert named["hand-over"].endswith("    PASS"), named["hand-over"]
    of_other = [line for line in body if line.split()[:1] == [OTHER] and "[band: " in line]
    if other:  # the gated attention block in the pass: its line beside the row's, and the ids of that feed a gate of their own
        assert len(of_other) == 1 and of_other[0].endswith(f"[band: {OTHER_BAND}]  PASS"), of_other
        assert int(of_other[0].split()[1]) == ATTENTION * len(calls), f"one judged call an attention layer and part: {of_other[0]}"
        assert named["next token"].endswith("    PASS"), named["next token"]
    else:
        assert not of_other and "next token" not in named, f"the attention layer of this pass is its reference chain: {of_other}"
    # one traced pass: at least one kernel of the conv and of the recurrence in every call of the block, exactly one launch of the norm's
    # entry.  Without the profiler's records the line says so: uncovered there, not passing
    kernels = [each for each in body if each.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    if kernels[0].endswith("    PASS"):
        _kernel_line_counts_the_plan(body, kernels[0])
        several = f"; the exact kernels of {ATTENTION} call of several held in the order of their row, with nothing between them"
        assert (several in kernels[0]) == other, f"the block's kernels of a call in the order of its row, where it serves: {kernels[0]}"
        engines = 3 if row == GATES else 2  # the conv and the recurrence; on the row of the multiply, the multiply as well
        launched = [
            each for each in body if each.startswith(f"    {BLOCK} (layer") and f": its {engines} operations with an engine of their own launched " in each
        ]
        assert launched, "the kernels of the conv and of the recurrence are named and counted"
        conv_kernels = _conv_kernels()
        named_kernels = [each.split("'")[1] for each in body if each.startswith("      ") and each.count("'") >= 2]
        assert any(conv_kernels.search(name) for name in named_kernels), "a kernel of the conv, by its name"
        multiply = any("batch_invariant_quantizedkernelBlockGemm_" in each for each in body if each.startswith("      "))
        assert multiply == (row == GATES), f"a kernel of the bf16 multiply, by its name, on the row that declares it and on no other: {launched}"
    return (
        f"{' + '.join(str(tokens) for tokens in calls)} tokens: conv 0 of {conv.group(2)} outside its band ({conv.group(3)} % the bytes of the conv with one "
        f"rounding); rms ratios {ratios[0]:.2e} (rows), {ratios[1]:.2e} (state); gated norm 0 of {normed.group(2)} beyond one unit; codes the static rule's; "
        + (
            f"gate values 0 of {gates.group(1)} outside one bf16 unit ({gates.group(3)} another byte than the chain's, the largest distance {gates.group(4)} units)"
            if row == GATES
            else f"gate values 0 of {gates.group(1)} differ"
        )
        + f"; kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}"
    )


@pytest.mark.L0
@pytest.mark.parametrize("sequences, cases", [(1, [[2], [65]]), (4, [[64, 64]])], ids=["1 sequence", "4 sequences"])
def test_a_prompt_pass_runs_the_conv_the_recurrence_and_the_gated_norm_on_their_entries(sequences, cases):
    """Accept.  One sequence: a prompt of 2 tokens, the smallest pass and fewer tokens than the conv has taps -- the history
    behind it holds a column of the history in front of it --, and of 65.  Four sequences: a prompt in two calls of
    64 tokens, two passes, the second from the state and the conv history the first left in the slots.  Three
    linear-attention layers: three calls of each entry a pass."""
    out = _run(ACCEPT_PROGRAM, sequences, cases, "accept")
    assert f"the row of {BLOCK}: {KEY}, band gdn_prompt_entries" in out
    kept = "; ".join(_a_pass_holds(out, sequences, calls) for calls in cases)
    frost_routing.measured(f"model sample qwen_dense prompt pass with the conv and the gated norm on entries, {sequences} sequence(s): the passes", kept)


@pytest.mark.L0
def test_a_defect_in_what_an_entry_is_handed_or_returns_fails_the_line_of_the_block():
    """Reject.  Two sequences, a prompt of 33 tokens, with one defect at a time planted in the adapter around the entries
    themselves: the conv handed its taps in reverse order, the norm handed twice its weight, one returned code
    changed.  Each fails ``blocks of a pass`` by what it did -- conv elements outside the conv's band, normed
    elements beyond one unit, a code that is not the static rule's -- while the seven byte and integer lines of the
    held pass still hold.  A fourth is planted in the gate values the adapter makes in one call a layer: one value
    of a call moved to the bf16 value next to it fails the line ``gate values`` by its count.  The same prompt
    without a defect passes."""
    out = _run(REJECT_PROGRAM, 2, [[33]], "reject")
    said = [line for line in out.splitlines() if line.startswith("[layer] defect '")]
    assert len(said) == 4 and all(line.endswith("the seven lines of the held pass hold") for line in said), said
    assert [": caught by the line of the block (" in line for line in said] == [True, True, True, False], said
    assert ": caught by the line of the gate values (" in said[3] and said[3].startswith("[layer] defect 'one gate value of a call"), said[3]
    assert "[layer] the same prompt without a defect: held" in out
    frost_routing.measured(
        "model sample qwen_dense prompt pass with the conv and the gated norm on entries: defects", "; ".join(line[len("[layer] ") :] for line in said)
    )


#: made-up lines of a run of ``ACCEPT_PROGRAM``, for the host case below: the row of the attention layer in the table of a pass, on the gated
#: attention block and on its reference chain; the block's line under ``blocks of a pass``; the ids of the pass as the run makes it; and what
#: the line of the traced pass says of a call of several exact kernels
ON_THE_BLOCK = f"  {OTHER}         1      cuDNN FE            cudnn.GatedAttentionBlockFwd  a made-up form  none"
ON_ITS_CHAIN = f"  {OTHER}         1      PyTorch             torch_ref.attention_prompt    a made-up form  none"
OF_OTHER = f"    {OTHER:<22} {{calls:>4}} calls  a made-up line of the block  [band: {OTHER_BAND}]  PASS"
NEXT_TOKEN = "  next token        a made-up line of the ids of the pass as the run makes it    PASS"
SEVERAL = f"; the exact kernels of {ATTENTION} call of several held in the order of their row, with nothing between them"
#: ... and the line of the gate values of the row, in the words a case is held to: the calls it counts and the values it compared, none differing
GATE_LINE = (
    f"  gate values       {BLOCK}: the beta / alpha logits of {{calls}} calls, each call's from ONE call of the chain's function, a made-up tail: "
    "{values:,} values compared byte for byte, 0 differ    PASS"
)


def _made_up_run(sequences, calls, other):
    """The lines of a run of ``ACCEPT_PROGRAM`` with one case, as the program prints them, every figure made up.  ``other``: the
    gated attention block serves the attention layer of the pass -- the table names it, eight lines are gated, the
    block's line, ``next token`` and the call of several kernels are there; without it none of them is."""
    said = (
        "conv: 0 of 1,000 elements outside the conv's band, 99.5% of them the bytes of the conv with one rounding; conv history equal; made-up rows: "
        "rms ratio 1.0e-03 at the worst call; a made-up state: rms ratio 2.0e-03 at the worst call; every other slot untouched; gated norm: 0 of 1,000 "
        "elements beyond one bf16 unit; the codes the static rule's of the entry's own rows, byte for byte; a made-up tail"
    )
    lines = [
        f"  {BLOCK}  {RECURRENT}      cuDNN FE + PyTorch  a made-up entry               a made-up form  none",
        ON_THE_BLOCK if other else ON_ITS_CHAIN,
        f"[layer] the row of {BLOCK}: {KEY}, band gdn_prompt_entries",
        f"[layer] case {sequences} x {' + '.join(str(tokens) for tokens in calls)} tokens: {7 + other} lines gated by their bytes or integers",
        "prompt passes against decode steps (a made-up line)",
        "  parts             a made-up line    PASS",
        "  position          a made-up line    PASS",
        *(f"  {each:<18}a made-up line, byte-identical    PASS" for each in BYTE_LINES),
        "  blocks of a pass  a made-up line    PASS",
        f"    {BLOCK:<22} {RECURRENT * len(calls):>4} calls  {said}  [band: gdn_prompt_entries]  PASS",
        *([OF_OTHER.format(calls=ATTENTION * len(calls))] if other else []),
        GATE_LINE.format(calls=RECURRENT * len(calls), values=sequences * sum(calls) * RECURRENT * GATE_VALUES),  # every row of every judged call
        "  hand-over         a made-up line    PASS",
        *([NEXT_TOKEN] if other else []),
        f"  kernels, a pass   of a prompt pass: a made-up count{SEVERAL if other else ''}; {RECURRENT} of {RECURRENT} calls of an operation with an engine "
        "of its own launched its kernels    PASS",
        f"    {BLOCK} (layer 0): its 2 operations with an engine of their own launched 2 kernels of cuDNN Frontend a call (printed, not gated)",
        "      1 x 'a_made_up_causal_conv1d_bulk_fwd_kernel'",
        f"[layer] case engines: the plan of its first pass has 1 blocks with an engine of their own ({BLOCK})",
        "[layer] case end (0 s, not a time of the pass)",
    ]
    return "\n".join(lines)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_gated_lines_of_an_accept_cell_follow_the_runs_own_table_of_a_pass():
    """What an accept cell asks of a case (``_a_pass_holds``), without a GPU, on made-up lines of a run, at one sequence and one
    call and at four sequences and two.  The attention layer of the pass on its reference chain: seven gated lines,
    no line of the gated attention block, no line ``next token``, no call of several kernels in the traced pass.  The
    table of a pass naming the block for that layer: eight gated lines, the block's line inside its band with a call
    per attention layer and part, ``next token``, and the block's kernels of a call in the traced pass.  A run whose
    lines are of the one while its table says the other fails, in either direction; and so does each of those lines
    alone that is absent, failed, doubled or of another count where the table names the block, or there where it
    does not -- a line that is absent fails by its name.  The line ``gate values`` of the row stands in every such
    run: one without it, with a value that differs or with another count of values fails the same way."""
    for sequences, calls in ((1, [2]), (4, [64, 64])):
        chain, block = (_made_up_run(sequences, calls, other) for other in (False, True))
        assert area._pass_has_the_block(block.splitlines()) and not area._pass_has_the_block(chain.splitlines())
        assert _a_pass_holds(chain, sequences, calls) and _a_pass_holds(block, sequences, calls)
        of_other = OF_OTHER.format(calls=ATTENTION * len(calls))
        values = sequences * sum(calls) * RECURRENT * GATE_VALUES
        gates = GATE_LINE.format(calls=RECURRENT * len(calls), values=values)
        wrong = {
            "the table names the block, the lines are of a pass on chains": chain.replace(ON_ITS_CHAIN, ON_THE_BLOCK),
            "the table names the chain, the lines are of a pass on the block": block.replace(ON_THE_BLOCK, ON_ITS_CHAIN),
            "seven gated lines beside the block": block.replace(": 8 lines gated", ": 7 lines gated"),
            "eight gated lines beside the chain": chain.replace(": 7 lines gated", ": 8 lines gated"),
            "the block's line fails": block.replace(f"[band: {OTHER_BAND}]  PASS", f"[band: {OTHER_BAND}]  FAIL"),
            "the block's line is of another band": block.replace(f"[band: {OTHER_BAND}]  PASS", "[band: gdn_prompt_op]  PASS"),
            "no line of the block": block.replace(of_other + "\n", ""),
            "two lines of the block": block.replace(of_other, of_other + "\n" + of_other),
            "another count of the block's calls": block.replace(of_other, OF_OTHER.format(calls=ATTENTION * len(calls) + 1)),
            "no line next token": block.replace(NEXT_TOKEN + "\n", ""),
            "the line next token fails": block.replace(NEXT_TOKEN, NEXT_TOKEN.replace("PASS", "FAIL")),
            "the traced pass names no call of several kernels": block.replace(SEVERAL, ""),
            "a line of the block beside the chain": chain.replace("  hand-over  ", of_other + "\n  hand-over  "),
            "a line next token beside the chain": chain.replace("  kernels, a pass   ", NEXT_TOKEN + "\n  kernels, a pass   "),
            "a call of several kernels beside the chain": chain.replace("a made-up count", "a made-up count" + SEVERAL),
            "no line gate values": block.replace(gates + "\n", ""),
            "a gate value differs": block.replace(", 0 differ    PASS", ", 1 differ    PASS"),
            "another count of gate values": block.replace(gates, GATE_LINE.format(calls=RECURRENT * len(calls), values=values + 1)),
        }
        held = []
        for what, out in wrong.items():
            assert out not in (chain, block), what  # the change was made
            try:
                _a_pass_holds(out, sequences, calls)
            except (AssertionError, KeyError):
                continue
            held.append(what)
        assert not held, f"{sequences} x {calls}: a case holds although {held}"


# ---------------------------------------------------------------------- the row above: the gate values on the bf16 multiply
BAND_PROGRAM = HEAD + """
from model_samples.providers import fe_graph

CLS = fe_graph.GdnPromptGraphGatesBlock
REAL = CLS._logits


def moved(steps):
    def logits(self, hidden, p, sequences, tokens):
        values = REAL(self, hidden, p, sequences, tokens)
        if bool(values.any()):  # not the zero rows of a plan's first use
            # the value of the largest magnitude of the call -- a bf16 step there is one unit of the band --, set to the reference multiply's value
            # of the same element (fp64 sums, one rounding: what the chain's function makes of these rows) moved ``steps`` bf16 values toward zero
            ref = (hidden.double() @ p.ba_weight.double().T).to(torch.bfloat16)
            at = int(ref.float().abs().argmax())
            values.view(-1)[at] = ref.view(-1)[at]
            values.view(torch.int16).view(-1)[at] -= steps
        return values

    return logits


def first_is(value):
    def logits(self, hidden, p, sequences, tokens):
        values = REAL(self, hidden, p, sequences, tokens)
        values[0, 0] = value
        return values

    return logits


# what is planted in the gate values the kernel made for a call -> (the adapter's method with it, whether the line still passes, what the line must say)
PLANTED = {{
    "one value one bf16 unit from the chain's": (moved(1), True, r"within one bf16 rounding., 0 outside it; "),
    "one value two bf16 units from the chain's": (moved(2), False, r"within one bf16 rounding., [1-9][0-9,]* outside it; "),
    "a value that is not a number": (first_is(float("nan")), False, r"within one bf16 rounding., [1-9][0-9,]* outside it; .*; NON-FINITE VALUES"),
    "a value that is infinite": (first_is(float("inf")), False, r"within one bf16 rounding., [1-9][0-9,]* outside it; .*; NON-FINITE VALUES"),
}}
prompts = prompts_of(CASES[0])
missed = []
for name, (planted, passes, said) in PLANTED.items():
    CLS._logits = planted
    try:
        against = tie_out.prompt_checks(session, plain, prompts, kernels=False)
    finally:
        CLS._logits = REAL
    lines = against.lines
    named = {{line[2:20].strip(): line.rsplit("    ", 1)[-1] for line in lines[1:] if line.startswith("  ") and not line.startswith("    ")}}
    gates = next((line for line in lines if line.startswith("  gate values  ")), "")
    held = all(named.get(each) == "PASS" for each in ("parts", "position", *BYTE_LINES))
    found = __import__("re").search(said, gates)
    if passes:  # inside the band: the line of the gate values passes with the value in it
        wanted, as_wanted = "inside the band, the line of the gate values passes", bool(found) and named.get("gate values") == "PASS"
    else:  # outside it: the line fails by its count, and the checks with it
        wanted, as_wanted = "caught by the line of the gate values", bool(found) and named.get("gate values") == "FAIL" and not against.ok
    say(f"[layer] planted '{{name}}': {{wanted if as_wanted else 'MISSED'}} ({{found.group(0) if found else 'not said'}}); the seven "
        f"lines of the held pass {{'hold' if held else 'DO NOT HOLD'}}")
    if not (as_wanted and held):
        missed.append(name)
clean = tie_out.prompt_checks(session, plain, prompts, kernels=False)
say(f"[layer] the same prompt without a planted value: {{'held' if clean.ok else 'NOT HELD'}}")
passed = not missed and clean.ok
say("[layer] PASS" if passed else f"[layer] MISSED {{', '.join(missed) or 'the clean run'}}")
raise SystemExit(0 if passed else 1)
"""


@pytest.mark.L0
@pytest.mark.parametrize("sequences, cases", [(1, [[2], [65]]), (4, [[64, 64]])], ids=["1 sequence", "4 sequences"])
def test_a_prompt_pass_makes_its_gate_values_on_the_bf16_multiply_and_reads_q_k_v_where_they_stand(sequences, cases):
    """Accept, on the row above: the cases of the accept cell of the row below, with the gate values of every layer from
    ONE call of the bf16 multiply of a graph the sample builds and the queries, keys and values handed to the
    recurrence as columns of the conv's rows.  Every line of the row below holds as it does there -- the seven lines
    of the held pass byte for byte, every part of the block inside its entry's band --; the line ``gate values`` holds
    the kernel's values within one bf16 unit of the chain's, token by token, with none outside; and the traced pass
    shows a kernel of the multiply in every call of the block, by its name."""
    out = _run(ACCEPT_PROGRAM, sequences, cases, "accept", GATES)
    assert f"the row of {BLOCK}: {GATES}, band gdn_prompt_entries" in out
    kept = "; ".join(_a_pass_holds(out, sequences, calls, GATES) for calls in cases)
    frost_routing.measured(
        f"model sample qwen_dense prompt pass with the conv and the gated norm on entries, the gate values on the bf16 multiply, {sequences} sequence(s): the passes",
        kept,
    )


@pytest.mark.L0
def test_the_band_of_the_kernels_gate_values_bites():
    """Reject, on the row above.  Two sequences, a prompt of 33 tokens, with one value of the gate values the kernel made
    for a call replaced: the reference multiply's value of that element moved ONE bf16 value toward zero stays inside
    the band, and the line ``gate values`` passes with it; moved TWO values it fails the line by the count outside
    the band; a NaN and an inf fail it by that count and by name.  The seven byte and integer lines of the held pass
    hold in every case, and the same prompt without a planted value passes."""
    out = _run(BAND_PROGRAM, 2, [[33]], "the band of the gate values", GATES)
    said = [line for line in out.splitlines() if line.startswith("[layer] planted '")]
    assert len(said) == 4 and all(line.endswith("the seven lines of the held pass hold") for line in said), said
    assert said[0].startswith("[layer] planted 'one value one bf16 unit from the chain's': inside the band, the line of the gate values passes ("), said[0]
    assert all(": caught by the line of the gate values (" in line for line in said[1:]), said
    assert "[layer] the same prompt without a planted value: held" in out
    frost_routing.measured(
        "model sample qwen_dense prompt pass with the conv and the gated norm on entries, the gate values on the bf16 multiply: the band",
        "; ".join(line[len("[layer] ") :] for line in said),
    )


def _printed_gate_line(calls, values):
    """The line of the gate values as the SAMPLE prints it for a row whose values a kernel made (``tie_out._gate_value_lines``),
    from made-up counts: ``values`` values of ``calls`` calls held in the kernel's band, none outside it, three of another
    byte than the chain's, the largest one unit off.  Asked of the sample, not written out here: the words a device cell
    reads are the words a run prints."""
    import sys

    sys.path.insert(0, str(area.MODELS))
    try:
        from model_samples import tie_out

        stats = tie_out.BlockStats("gdn_prompt_entries", calls=calls, gate_values=values)
        stats.gate_values_banded, stats.gate_values_banded_differ, stats.gate_values_differ, stats.gate_values_units = values, 3, 3, 1.0
        held, lines = tie_out._gate_value_lines({BLOCK: stats}, "fp64")
    finally:
        sys.path.remove(str(area.MODELS))
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]
    assert held and len(lines) == 1, lines
    return lines[0]


MULTIPLY_KERNEL = "      1 x 'a_made_up_batch_invariant_quantizedkernelBlockGemm_kernel'"


def _made_up_run_of_the_row_above(sequences, calls, other):
    """``_made_up_run`` as a run on the row above prints it: the row's key, its line of the gate values in the sample's own
    words (``_printed_gate_line``), three operations with an engine of their own in a call and a kernel of the multiply
    among the kernels of the traced pass."""
    values = sequences * sum(calls) * RECURRENT * GATE_VALUES
    out = _made_up_run(sequences, calls, other)
    for old, new in (
        (f"the row of {BLOCK}: {KEY},", f"the row of {BLOCK}: {GATES},"),
        (GATE_LINE.format(calls=RECURRENT * len(calls), values=values), _printed_gate_line(RECURRENT * len(calls), values)),
        (": its 2 operations with an engine of their own launched 2 kernels", ": its 3 operations with an engine of their own launched 3 kernels"),
        ("      1 x 'a_made_up_causal_conv1d_bulk_fwd_kernel'", "      1 x 'a_made_up_causal_conv1d_bulk_fwd_kernel'\n" + MULTIPLY_KERNEL),
    ):
        assert out.count(old) == 1, old
        out = out.replace(old, new)
    return out


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_gated_lines_of_an_accept_cell_of_the_row_above():
    """What an accept cell asks of a case on the row whose gate values a kernel makes (``_a_pass_holds`` with that row),
    without a GPU, on made-up lines -- the line of the gate values is the one the sample prints for such a row, from
    made-up counts: the line of the gate values in the kernel's band with none outside it and a
    distance of one unit at most, three operations with an engine of their own in a call, a kernel of the multiply by
    name.  The lines of one row do not hold as the other's, in either direction; a value outside the band, a distance
    of two units or one that is no number, a failed line, a call without the multiply's kernel each fail the case.
    And the programs of the cells of both rows are Python as a cell formats them: a child runs them on a GPU."""
    for sequences, calls in ((1, [2]), (4, [64, 64])):
        for other in (False, True):
            below, above = _made_up_run(sequences, calls, other), _made_up_run_of_the_row_above(sequences, calls, other)
            assert _a_pass_holds(below, sequences, calls) and _a_pass_holds(above, sequences, calls, GATES)
            wrong = {
                "the lines of the row below, held as the row above": (below, GATES),
                "the lines of the row above, held as the row below": (above, KEY),
                "a value outside the band": (above.replace(", 0 outside it; ", ", 1 outside it; "), GATES),
                "a distance of two units": (above.replace("the largest distance 1 bf16 units", "the largest distance 2 bf16 units"), GATES),
                "a distance that is not a number": (above.replace("the largest distance 1 bf16 units", "the largest distance nan bf16 units"), GATES),
                "the line of the gate values fails": (above.replace("bf16 units    PASS", "bf16 units    FAIL"), GATES),
                "another count of gate values": (above.replace(" values compared in the band", "0 values compared in the band"), GATES),
                "no kernel of the multiply in the traced pass": (above.replace("\n" + MULTIPLY_KERNEL, ""), GATES),
                "two operations with an engine of their own in a call": (above.replace(": its 3 operations", ": its 2 operations"), GATES),
            }
            held = []
            for what, (out, row) in wrong.items():
                assert out not in (below, above) or row != (GATES if out is above else KEY), what  # the change was made
                try:
                    _a_pass_holds(out, sequences, calls, row)
                except (AssertionError, KeyError):
                    continue
                held.append(what)
            assert not held, f"{sequences} x {calls}: a case holds although {held}"
    fields = dict(
        deadline=1, package_root="", cudnn_file="", models="", whole_run=True, sequences=2, cases=[[33]], layers=LAYERS, block=BLOCK, byte_lines=BYTE_LINES
    )
    for program in (ACCEPT_PROGRAM, REJECT_PROGRAM, BAND_PROGRAM, STATEMENTS_PROGRAM):
        for row in (KEY, GATES):
            compile(program.format(row=row, **fields), "<the program of a cell>", "exec")


# ---------------------------------------------------------------------- the row above: its statements against the block's below
STATEMENTS_PROGRAM = HEAD + """
from model_samples.providers import fe_graph

CLS, BELOW = fe_graph.GdnPromptGraphGatesBlock, fe.GdnPromptEntriesBlock
STATEMENTS = ("_conv_rows", "_gate_operands", "_cu_seqlens")  # the statements of a call the row has of its own
assert all(name in vars(CLS) for name in STATEMENTS), "the row no longer has these statements of its own"
OWN = {{name: vars(CLS)[name] for name in STATEMENTS}}
REAL, INDEXED, kept, indexed = CLS.__call__, BELOW._conv_rows, [], []


def keeping(self, *operands):
    out = REAL(self, *operands)
    kept.append((out.codes.clone(), self.rows.clone(), self.history_by))  # and how the block says this call took the history
    return out


def counted(self, *operands):  # the history by the cast, the gather and the scatter: the row reaches it where it cannot take a slice
    indexed.append(1)
    return INDEXED(self, *operands)


CLS.__call__, BELOW._conv_rows = keeping, counted


def a_run(calls):
    # the prompt of a case from a fresh state, as the run feeds it -> the first new ids, what every call of the block returned, the
    # pools of every linear-attention layer behind the last pass, and the calls that indexed the history
    session.reset()
    kept.clear()
    indexed.clear()
    for prompts in prompts_of(calls):
        ids = session.prefill(prompts)
    pools = [tensor.clone() for layer in session.state.layers if hasattr(layer, "conv_storage") for tensor in layer.tensors()]
    return ids.clone(), list(kept), pools, len(indexed)


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def words(ok):
    return "the same bytes" if ok else "OTHER BYTES"


passed = True
for calls in CASES:
    a_run(calls)  # the plans of the case's passes and their first use, a call of the block on scratch operands: not of the runs compared
    ids, returned, pools, by_index = a_run(calls)
    for name in STATEMENTS:
        setattr(CLS, name, getattr(BELOW, name))
    try:
        ids_below, returned_below, pools_below, by_index_below = a_run(calls)
    finally:
        for name in STATEMENTS:
            setattr(CLS, name, OWN[name])
    said, said_below = sorted({{str(mine[2]) for mine in returned}}), sorted({{str(theirs[2]) for theirs in returned_below}})
    if (said, said_below) != (["pool"], ["index"]):  # the bytes are the same either way: the block's own word is what a timed run reads
        say(f"[layer] the block says its calls took the history by {{said}} and, with the statements below, by {{said_below}}: expected pool and index")
    routes = (said, said_below) == (["pool"], ["index"]) and by_index == 0 and by_index_below == len(returned_below) == len(returned) > 0
    codes = routes and all(same(mine[0], theirs[0]) for mine, theirs in zip(returned, returned_below))
    rows = routes and all(same(mine[1], theirs[1]) for mine, theirs in zip(returned, returned_below))
    left = len(pools) == len(pools_below) > 0 and all(same(mine, theirs) for mine, theirs in zip(pools, pools_below))
    moved = any(bool(pool.count_nonzero()) for pool in pools)
    held = routes and codes and rows and left and moved and same(ids, ids_below)
    say(f"[layer] case {{SEQUENCES}} x {{' + '.join(str(tokens) for tokens in calls)}} tokens: {{len(returned)}} calls of the block took the history as a slice of "
        f"the pool ({{by_index}} by an index) and {{len(returned_below)}} by an index ({{by_index_below}}); codes {{words(codes)}}; rows of the recurrence "
        f"{{words(rows)}}; {{len(pools)}} pools of state and history {{words(left)}}{{'' if moved else ', ALL ZERO'}}; first new ids {{words(same(ids, ids_below))}}")
    passed = passed and held
say("[layer] PASS" if passed else "[layer] FAIL")
raise SystemExit(0 if passed else 1)
"""


@pytest.mark.L0
@pytest.mark.parametrize("sequences, cases", [(1, [[2], [65]]), (4, [[64, 64]])], ids=["1 sequence", "4 sequences"])
def test_the_statements_of_the_row_above_leave_the_bytes_of_the_blocks_below(sequences, cases):
    """The row above hands the recurrence the logits and ``cu_seqlens`` where they stand and has the conv read and write
    the history as one slice of the session's pool.  The same prompts through the same passes with those statements
    replaced by the ones of the block it extends -- two copies of the logits, a ``cu_seqlens`` a call, the cast of the
    slot ids, the gather and the scatter of the history -- leave the same bytes: the codes and the recurrence's rows
    of every call of the block, the state pool and the history pool of every linear-attention layer in every slot, and
    the first new ids.  Every call of the row took the slice; every call of the replaced statements indexed -- counted,
    and as the block itself says of each call (``history_by``).  At one
    sequence: a pass of two rows, where the multiply releases its dependents at its entry, and one of 65.  At four
    sequences: a prompt in two calls, the second pass on the history the first left in the pool."""
    out = _run(STATEMENTS_PROGRAM, sequences, cases, "its statements against the block's below", GATES)
    assert f"the row of {BLOCK}: {GATES}, band gdn_prompt_entries" in out
    calls_of = {tuple(calls): RECURRENT * len(calls) for calls in cases}
    for calls, count in calls_of.items():
        said = (
            f"[layer] case {sequences} x {' + '.join(str(tokens) for tokens in calls)} tokens: {count} calls of the block took the history as a slice of "
            f"the pool (0 by an index) and {count} by an index ({count}); codes the same bytes; rows of the recurrence the same bytes; "
            f"{2 * RECURRENT} pools of state and history the same bytes; first new ids the same bytes"
        )
        assert said in out, out[-6000:]
