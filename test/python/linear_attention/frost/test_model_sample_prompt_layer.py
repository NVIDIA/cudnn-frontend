# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the row of a prompt pass of the model sample (``samples/models``) that runs three parts of a
linear-attention layer on entries of cuDNN Frontend, ONE call each a layer for the whole pass: the causal conv
(``cudnn.ops.causal_conv1d``), the recurrence (``cudnn.linear_attention.gated_delta_net``) and the gated RMSNorm with
the static 8-bit quantisation (``cudnn.GatedNormQuantPrefill``), at the published head pair of the family (16 key
heads, 48 value heads of 128), on the stack of cuDNN Frontend's entries (``fe-entries``).  The beta / alpha projection
has no entry and stays the reference chain's function, called once a layer for the rows of the pass.  The row is
the first of its block, the default of a pass where it serves; the cells name it by an override of the block all
the same, so they hold this row wherever it stands in the table.  The host tests of the row are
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

The cells run where the row serves: the run reads that from the sample's own table.  Elsewhere they skip by the run's
own line -- uncovered there, not passing."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

BLOCK = "linear_attention.prompt"
KEY = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates"
BYTE_LINES = ("recurrent state", "history", "attention cache", "last rows", "first new token")
LAYERS = 4  # the last four layers of the published order: three linear-attention layers and one attention layer
RECURRENT = 3  # ... the linear-attention layers among them: the calls of each entry in a pass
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


def _run(program, sequences, cases, which):
    key = f"model sample qwen_dense prompt pass with the conv and the gated norm on entries, {sequences} sequence{'s' if sequences > 1 else ''}, {which}"
    fields = dict(sequences=sequences, cases=cases, layers=LAYERS, block=BLOCK, row=KEY, byte_lines=BYTE_LINES)  # "row": "key" is the helper's own name
    return area._program(program, "[layer]", key, "run of prompt passes with the conv and the gated norm on entries", **fields)


def _case(out, sequences, calls):
    """The lines of one case of ``ACCEPT_PROGRAM`` in a run's output: its header and its named lines."""
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"[layer] case {sequences} x {' + '.join(str(tokens) for tokens in calls)} tokens: "))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[layer] case end "))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body[1:] if line.startswith("  ") and not line.startswith("    ")}
    return lines[start], body, named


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


def _a_pass_holds(out, sequences, calls):
    """What a case whose every part is a pass shows; -> what the record keeps of it."""
    header, body, named = _case(out, sequences, calls)
    assert header.endswith(": 7 lines gated by their bytes or integers"), "the held pass against decode steps of the reference stack: every line gated"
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
    # the gate values: one call of the chain's function a layer and part, every value the chain's token by token
    gates = re.search(r": ([\d,]+) values compared byte for byte, ([\d,]+) differ    PASS$", named["gate values"])
    assert gates and gates.group(2) == "0", named["gate values"]
    assert int(gates.group(1).replace(",", "")) == sequences * sum(calls) * RECURRENT * GATE_VALUES, f"every row of every judged call: {named['gate values']}"
    assert f"the beta / alpha logits of {RECURRENT * len(calls)} calls, each call's from ONE call of the chain's function" in named["gate values"]
    assert named["hand-over"].endswith("    PASS"), named["hand-over"]
    # one traced pass: at least one kernel of the conv and of the recurrence in every call of the block, exactly one launch of the norm's
    # entry.  Without the profiler's records the line says so: uncovered there, not passing
    kernels = [each for each in body if each.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    if kernels[0].endswith("    PASS"):
        _kernel_line_counts_the_plan(body, kernels[0])
        launched = [each for each in body if each.startswith(f"    {BLOCK} (layer") and ": its 2 operations with an engine of their own launched " in each]
        assert launched, "the kernels of the conv and of the recurrence are named and counted"
        assert any("causal_conv1d_bulk" in each for each in body if each.startswith("      ")), "a kernel of the conv, by its name"
    return (
        f"{' + '.join(str(tokens) for tokens in calls)} tokens: conv 0 of {conv.group(2)} outside its band ({conv.group(3)} % the bytes of the conv with one "
        f"rounding); rms ratios {ratios[0]:.2e} (rows), {ratios[1]:.2e} (state); gated norm 0 of {normed.group(2)} beyond one unit; codes the static rule's; "
        f"gate values 0 of {gates.group(1)} differ; kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}"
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
