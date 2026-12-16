# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the kernel row of a prompt pass of the model sample (``samples/models``): the recurrence of a
linear-attention layer over a whole pass in ONE call of cuDNN Frontend's public operation
(``cudnn.linear_attention.gated_delta_net``) in its default form, at the published head pair of the family (16 key
heads, 48 value heads of 128), on the stack of cuDNN Frontend's entries (``fe-entries``).  The host tests of the row are
``test/python/misc/test_model_samples_prompt_op.py``; here the operation itself runs.

Every cell is a small program in a fresh interpreter (the helper of ``test_model_sample_qwen_dense``), on seeded
weights:

* **a pass, at one sequence and at four** -- prompts at the edges of what a pass is: two tokens per sequence, the smallest
  pass; 64 and 65 tokens, a whole number of the operation's chunks and one token past it; the longest pass, which
  the run reads from the sample's configuration (``PASS_ROWS`` rows: no number of this module); a prompt in two calls,
  the second pass from the state the first left; and one token, which is no pass (a decode step: the row is not
  called).  Each prompt goes through ``tie_out.prompt_checks`` against decode steps of
  the reference stack on the same load: the seven lines of the held pass byte for byte -- every other call of the
  pass computes what a pass of reference chains computes --, the operation at every layer and part inside the band
  of its row against the chain (``blocks of a pass``), the pass as the run makes it against the decode steps
  (``hand-over``: the ids behind every part by the rule of the run's token line; the distance of the recurrent
  states printed, never gated), and one traced pass whose every linear-attention call launched kernels of the
  operation's engine (``kernels, a pass``: named and counted, never pinned).
* **the hand-over** -- a pass, decode steps behind it under the run's own checks, and the same pass on a state of several
  tokens per sequence with decode steps and ONE verify step behind it: the fused decode step and the fused verify
  step read the state the operation wrote.  Their ids and logits are held to the reference route's -- decode steps
  and a verify step on reference chains, fed the same tokens -- by the rule of the run's token line; the same
  route with the pass on reference chains is printed beside it for scale.

The cells run where the row serves: compute capability 10.x with the CuTe DSL the operation's engine needs.  Elsewhere
they skip by name -- uncovered there, not passing.  Every cell prints its run's lines to the test's captured output
(``-rP`` shows them for a passing cell): the distances, the counts of equal ids and the kernels of a run are read
there.  Where the profiler gives no records the kernel check of a pass says so and the cell holds the rest; records
that could not be cut into the calls of a pass fail the cell -- that is the check's own defect, not the profiler's."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

pytestmark = [pytest.mark.L0]

BLOCK = "linear_attention.prompt"
KEY = "fe.gated_delta_net+torch_ref.gdn_chains"
ENTRY = "cudnn.linear_attention.gated_delta_net"
BYTE_LINES = ("recurrent state", "history", "attention cache", "last rows", "first new token")
LONGEST = "longest"  # in a case: the tokens per sequence of the longest pass at the run's sequences, by the sample's configuration
LAYERS = 4  # the last four layers of the published order: three linear-attention layers and one attention layer
RECURRENT = 3  # ... the linear-attention layers among them: the calls of the operation in a pass


def _needs_the_row():
    """Skips by name where the row of the operation does not serve: no GPU, or another class than the row claims."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the row of the operation claims compute capability 10.x: on this class the reference chain serves a pass (uncovered here, not passing)")


PASS_PROGRAM = """
import faulthandler, sys, time
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, tie_out
from model_samples.qwen_dense import QwenDense

SEQUENCES, CASES, LAYERS, BLOCK = {sequences}, {cases!r}, {layers}, {block!r}


def say(text):
    print(text, file=sys.stderr, flush=True)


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
session = model_samples.Session(model, text, prefill="prompt-pass", stack="fe-entries", **common)
plain = model_samples.Session(model, text, share=session, stack="reference", **common)
try:
    say(session.plan_table([plain]))
    of_pass = session.pass_plan(session.pass_chunk)
    say(census.table(of_pass))
except NotImplementedError as error:
    say(f"[op] SKIP {{error}}")
    raise SystemExit(0)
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
    began = time.perf_counter()
    against = tie_out.prompt_checks(session, plain, prompts, kernels=True)
    say(f"[op] case {{SEQUENCES}} x {{' + '.join(str(tokens) for tokens in calls)}} tokens: {{against.judged}} lines gated by their bytes or integers")
    say(against.text())
    say(f"[op] case end ({{time.perf_counter() - began:.0f}} s, not a time of the pass)")
    passed = passed and against.ok
    unobserved = unobserved or against.unobserved
if passed and unobserved:
    say(f"[op] RAN fe-entries stack (kernels not observed: {{unobserved}})")
else:
    say("[op] PASS" if passed else "[op] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _passes(sequences, cases, layers=LAYERS):
    """Prompts of ``cases`` -- each a list of the tokens per sequence of its ``prefill`` calls -- through prompt passes on the
    stack ``fe-entries`` and through decode steps of the reference stack, on one load, in a fresh interpreter
    (``PASS_PROGRAM``): the run's lines."""
    _needs_the_row()
    key = f"model sample qwen_dense prompt pass on the operation, {sequences} sequence{'s' if sequences > 1 else ''}, stack fe-entries"
    return area._program(
        PASS_PROGRAM, "[op]", key, "run of prompt passes on the operation", sequences=sequences, cases=cases, layers=layers, block=BLOCK, longest=LONGEST
    )


def _resolved(out, cases):
    """``cases`` with the longest pass as the run read it from the sample's configuration (its ``[op] the longest pass`` line)."""
    found = re.search(r"^\[op\] the longest pass: (\d+) tokens per sequence, ", out, re.MULTILINE)
    assert found, "the run prints the longest pass of its configuration"
    return [[int(found.group(1)) if tokens == LONGEST else tokens for tokens in calls] for calls in cases]


def _case(out, sequences, calls):
    """The lines of one case of ``PASS_PROGRAM`` in a run's output: its header and its named lines."""
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"[op] case {sequences} x {' + '.join(str(tokens) for tokens in calls)} tokens: "))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[op] case end "))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body[1:] if line.startswith("  ") and not line.startswith("    ")}
    return lines[start], body, named


def _a_pass_holds(out, sequences, calls, parts, layers=LAYERS, recurrent=RECURRENT):
    """What a case whose every part is a pass shows: ``parts`` is the text of its parts; -> what the record keeps of it."""
    header, body, named = _case(out, sequences, calls)
    several = f"{sequences} sequence{'s' if sequences > 1 else ''}"
    assert body[0] == f"prompt passes against decode steps ({several}, a prompt of {sum(calls)} tokens fed as {parts}; {layers} layers)", body[0]
    assert header.endswith(": 7 lines gated by their bytes or integers"), "the held pass against decode steps of the reference stack: every line gated"
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES), "every other call of the pass computes what a pass of reference chains computes"
    # the operation at every layer and part, against the chain from the chain's own state
    assert named["blocks of a pass"].startswith(
        "  blocks of a pass  1 of 1 kernel row of the passes inside their bands against the fp64-accumulated reference chain, "
    )
    assert named["blocks of a pass"].endswith("    PASS"), named["blocks of a pass"]
    judged = [line for line in body if line.split()[:1] == [BLOCK] and "[band: " in line]
    count = len(parts.split(" + ")) if " x " not in parts else int(parts.split(" x ")[0])
    assert len(judged) == 1 and judged[0].endswith("[band: gdn_prompt_op]  PASS"), judged
    assert int(judged[0].split()[1]) == recurrent * count, f"one call of the operation a linear-attention layer and part: {judged[0]}"
    assert "; every other slot untouched; conv history equal; " in judged[0], judged[0]
    ratios = [float(value) for value in re.findall(r"rms ratio ([0-9.e+-]+)", judged[0])]
    assert len(ratios) == 2 and all(
        0.0 <= ratio < 2e-2 for ratio in ratios
    ), f"the rows and the state inside the operation's band, as the line prints them: {judged[0]}"
    # the pass as the run makes it: the ids behind every part by the rule of the run's token line
    handed = named["hand-over"]
    assert handed.endswith("    PASS"), handed
    equal = re.search(r"the ids behind (\d+) of (\d+) parts equal; ", handed)
    assert equal and int(equal.group(2)) == count, handed
    assert "printed and not gated: no band is declared for it" in handed, "the distance of the recurrent states is printed, never gated"
    # one traced pass: every call of the operation launched kernels of its engine
    kernels = [line for line in body if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    if kernels[0].endswith("    PASS"):
        assert f"; {recurrent} of {recurrent} calls of an operation with an engine of its own launched its kernels" in kernels[0], kernels[0]
        launched = [line for line in body if line.startswith(f"    {BLOCK} (layer") and f": {ENTRY} launched " in line]
        assert launched and all(line.endswith(" of cuDNN Frontend a call (printed, not gated)") for line in launched), launched
    return f"{parts}: ids behind {equal.group(1)} of {equal.group(2)} parts equal; rms ratios {ratios[0]:.2e} (rows), {ratios[1]:.2e} (state); {kernels[0].rsplit('    ', 1)[-1]}"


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


def test_a_prompt_pass_of_one_sequence_runs_its_recurrence_on_the_operation():
    """One sequence: prompts of 2, 64 and 65 tokens and of the longest pass the configuration admits -- each one pass --
    and of one token, a decode step.  Three linear-attention layers: three calls of the operation a pass."""
    cases = [[2], [64], [65], [LONGEST], [1]]
    out = _passes(1, cases)
    cases = _resolved(out, cases)
    assert f"the row of {BLOCK}: {KEY}, band gdn_prompt_op, form ()" in out, "the default form: the row carries no field of the operation"
    print(out)  # the run's lines, for a reader of the captured output (-rP)
    kept = [_a_pass_holds(out, 1, calls, f"{calls[0]:,} tokens") for calls in cases[:-1]]
    _one_token_is_a_decode_step(out, 1)
    frost_routing.measured("model sample qwen_dense prompt pass on the operation, 1 sequence: the passes", "; ".join(kept))


def test_a_prompt_pass_of_four_sequences_runs_its_recurrence_on_the_operation():
    """Four sequences: prompts of 2, 64 and 65 tokens and of the longest pass at four sequences -- each one pass -- and a
    prompt in two calls of 64 tokens: two passes, the second from the state and the history the first left in the slots."""
    cases = [[2], [64], [65], [LONGEST], [64, 64]]
    out = _passes(4, cases)
    cases = _resolved(out, cases)
    print(out)  # the run's lines, for a reader of the captured output (-rP)
    kept = [_a_pass_holds(out, 4, calls, f"{calls[0]:,} tokens") for calls in cases[:-1]]
    kept.append(_a_pass_holds(out, 4, [64, 64], "2 x 64 tokens"))
    frost_routing.measured("model sample qwen_dense prompt pass on the operation, 4 sequences: the passes", "; ".join(kept))


HAND_OVER_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, tie_out
from model_samples.qwen_dense import QwenDense

SEQUENCES, PASS, RUN, STEPS, TOKENS, LAYERS = {sequences}, {tokens}, {run}, {steps}, {window}, {layers}


def say(text):
    print(text, file=sys.stderr, flush=True)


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
session = model_samples.Session(model, text, prefill="prompt-pass", stack="fe-entries", **common)
verify = model_samples.Session(model, text, draft_tokens=TOKENS - 1, stack="fe-entries", share=session, **common)
plain = model_samples.Session(model, text, draft_tokens=TOKENS - 1, stack="reference", share=session, **common)
try:
    say(session.plan_table([verify, plain]))
    say(census.table(session.pass_plan(PASS)))
except NotImplementedError as error:
    say(f"[hand-over] SKIP {{error}}")
    raise SystemExit(0)
say(f"[hand-over] {{model_samples.check_environment().header()}}")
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
    # fused decode step and ONE fused verify step, all on what the pass left
    verify.reset(fresh=True)
    state = verify.state
    ids = torch.stack(prompts).to("cuda:0").reshape(-1)
    first = tuple(t.clone() for t in model.prompt_pass(lambda block, layer, *operands: plan[block](*operands), verify.weights, state, ids, PASS))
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


passed = routed(session.pass_plan(PASS), "the operation") and passed
routed(session.reference_pass_plan(PASS), "reference chains (for scale)")
if passed and own.unobserved:
    say(f"[hand-over] RAN fe-entries stack (kernels not observed: {{own.unobserved}})")
else:
    say("[hand-over] PASS" if passed else "[hand-over] FAIL")
raise SystemExit(0 if passed else 1)
"""


def test_the_decode_and_the_verify_step_behind_a_pass_read_the_state_the_operation_wrote():
    """One sequence, a prompt of 65 tokens in one pass on the operation -- one token past a whole number of its chunks and
    past the first page of the attention cache.  The run: twelve decode steps behind the pass under the run's own
    checks, which judge the row in the pass they feed again and trace that pass on its own.  The hand-over: the same
    pass on a state of six tokens per sequence, three decode steps and one verify step of six tokens behind it,
    against the reference route fed the same tokens."""
    _needs_the_row()
    sequences, tokens, run, steps, window = 1, 65, 12, 3, 6
    key = "model sample qwen_dense prompt pass on the operation: decode steps and a verify step behind it, stack fe-entries"
    fields = dict(sequences=sequences, tokens=tokens, run=run, steps=steps, window=window, layers=LAYERS)
    out = area._program(HAND_OVER_PROGRAM, "[hand-over]", key, "run of a pass, decode steps and a verify step", **fields)
    print(out)  # the run's lines, for a reader of the captured output (-rP)
    lines = out.splitlines()
    # the run's own checks: the steps behind the pass, the row judged in the pass fed again, the pass traced on its own
    assert f"checks (1 sequence, {run} steps: {run} decode; behind a prompt of {tokens} tokens fed as {tokens} tokens)" in lines
    assert sum(line.startswith("  replay  ") and line.endswith("    PASS") for line in lines) == 1
    assert sum(line.startswith("  tokens  ") and line.endswith("    PASS") for line in lines) == 1
    blocks = [line for line in lines if line.startswith("  blocks            the prompt's passes: ")]
    assert len(blocks) == 1 and blocks[0].endswith(
        "1 of 1 provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
    ), blocks
    judged = [line for line in lines if line.split()[:1] == [BLOCK] and "[band: gdn_prompt_op]" in line]
    assert len(judged) == 1 and judged[0].endswith("[band: gdn_prompt_op]  PASS") and int(judged[0].split()[1]) == RECURRENT, judged
    assert f"    the prompt's passes: {tokens} tokens fed as {tokens} tokens in front of the traced window, their kernels not observed" in lines
    kernels = [line for line in lines if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    if kernels[0].endswith("    PASS"):
        assert f"; {RECURRENT} of {RECURRENT} calls of an operation with an engine of its own launched its kernels" in kernels[0], kernels[0]
    # the hand-over: the fused decode step and the fused verify step on what the operation wrote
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
