# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the graph block of a prompt pass of the model sample (``samples/models``): the two projections of a
linear-attention layer on a graph the sample builds itself with cuDNN Frontend's public graph API
(``fe.batch_invariant_matmul_fp8``, ``providers/fe_graph.py``), at the rows of a pass behind the decode step's rows.

The host tests of the block are ``test/python/misc/test_model_samples_prompt_graph_block.py``; here the engine runs.
Every cell is a small program in a fresh interpreter (the helpers of ``test_model_sample_prompt_projections``), on
seeded weights at the published layer widths, four layers (three linear-attention layers: three calls of each
projection a pass):

* **accept** -- prompts through ``tie_out.prompt_checks`` against decode steps of the reference stack on the same load, as
  the cells of the step's rows hold them: the seven lines of the held pass byte for byte, every call of the graph
  inside the band of its row against its twin and every row of its output above the cosine bar, the hand-over line,
  and one traced pass in which every call of the graph launched a kernel of its engine, named on the run's lines.
  The first row count of the out-projection's row (64 rows: 64 tokens of one sequence, and 16 tokens of four) and
  1,024 rows, on the stack of the entries; 64 rows on the stack of the library.  The longest pass (8,192 rows) is the
  ``L1`` cell of ``test_model_sample_prompt_projections``.
* **reject** -- on the device, nothing loaded: a call at another row count than its plan's, and a call of a block no plan
  checked, each declined by name although a graph of that shape exists in the process; a row whose graph no engine
  plans, declined while the run is planned with no byte allocated; a graph planned on an engine of another name
  than the row is held to; what the table selects where the row does not serve.
* **planted faults** -- the scale of the weight handed to the graph of ONE multiply at twice its value: the line of
  that multiply fails in its band, the other multiply's and the byte lines pass; the same pass without a fault
  passes.
* **the device by another name** -- a session of the helper layer on ``cuda``, no ordinal named, nothing loaded: the
  graphs of its plan are kept under the name its tensors state, and the first call of each finds its graph.
* **no wait in a call** -- nothing loaded: the first call of each graph behind its first launch, with two scales that
  launch did not have and whose elements were made in front of the call, under PyTorch's guard against synchronising
  operations (``set_sync_debug_mode("error")``); behind the guard its rows are held to the reference multiply in the
  band of the row.
* **the first pass of a plan** -- a seeded load whose scales are not 1.0, and three passes that are each the first
  of their plan: every call of the graph of one under that guard; one traced before any other pass has called the
  blocks of its plan, for a plan the load resolved and for one that is resolved behind the load -- each call of
  the graph launched the kernels of its engine and nothing else (``kernels, a pass``).

The cells run where the row serves: the run reads that from the sample's own table.  Elsewhere they skip by the run's
own line: uncovered there, not passing.  What a passing cell shows goes to the routing record
(``frost_routing.measured``)."""

import re
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_prompt_projections as rows  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

IN, OUT = rows.IN, rows.OUT
KEY, CHAIN_KEY, ENTRY_KEY, LIBRARY_KEY = rows.GRAPH_KEY, rows.CHAIN_KEY, rows.ENTRY_KEY, rows.LIBRARY_KEY
BAND = rows.BAND
ENGINE = "batch_invariant_gemm"
KERNELS = "cudnn_kernel_cutlass_kernel_cudnngemmbatch_invariant_"  # how the names of the engine's kernels begin
FIRST = 64  # the first row count of the out-projection's row: the smallest pass with both projections on the graph
#: GPU classes no kernel row of a prompt pass names -- a 10.x class among them.  The cell of what the graph declines restates the
#: device's facts at each and holds both projections to their chains there, so its line is the table's and not the device's: a
#: class the rows name in this list fails the cell on every GPU.  A list of this module's own; a host cell holds it to the rows
UNNAMED_CLASSES = ((10, 1), (12, 0))


#: what the two programs below share behind the head of the step's rows: the graph's rows of both multiplies with the
#: weight shape each names, and operands of a call -- 8-bit codes of both sides, every code a finite value, one scale each
SHARED = """
import dataclasses, os
from model_samples import providers
from model_samples.providers import fe_graph
from model_samples.qwen_dense import configs
from model_samples.weights import Dequantized, ScaledTensor

KEY, CHAIN, ROWS = {graph!r}, {chain!r}, {rows}
SITES = {{IN: "linear_attention.qkvz", OUT: "linear_attention.out"}}
table = passes.provider_table
of_graph = {{block: next(row for row in table[block] if row.key == KEY and STACK in row.stacks) for block in (IN, OUT)}}
shapes = {{block: tuple(dict(dict(row.sites)[SITES[block]])[name] for name in fe_graph.SHAPE_FIELDS) for block, row in of_graph.items()}}
device = torch.device("cuda:0")
switch = {{name: value for name, value in os.environ.items() if name.startswith("CUDNN_FRONTEND_ENABLE")}}
say(f"[proj] the engines' opt-in variable of this process: {{switch or 'unset'}}")


def operands(block, rows, seed=0):
    n, k = shapes[block]
    generator = torch.Generator().manual_seed(1000 * seed + rows + n)

    def codes(*size):  # the low seven bits below 127: no code of a value that is no number
        low = torch.randint(0, 127, size, generator=generator, dtype=torch.uint8)
        return (low | (torch.randint(0, 2, size, generator=generator, dtype=torch.uint8) << 7)).to(device)

    return ScaledTensor(codes(rows, k), 0.03125), Dequantized(None, 0.0078125, ScaledTensor(codes(n, k), 0.0078125))
"""


DECLINES_PROGRAM = rows.HEAD + SHARED + """
session, common = sessions(ROWS + 6)
try:
    say(session.plan_table())
    served_or_skip(session, [ROWS])
except NotImplementedError as error:
    say(f"[proj] SKIP {{error}}")
    raise SystemExit(0)
say(f"[proj] {{model_samples.check_environment().header()}}")
environment = dict(os.environ)
passed = True


def planned(sequences, tokens, stack=STACK, of=passes, at=facts):
    return blocks.plan(table, of.regimes, at, sequences, tokens, stack, model=of, source=of.table_source)


def declined(call, kind=ValueError):
    try:
        call()
    except kind as error:
        return f"{{type(error).__name__}}: {{error}}"
    return ""


plan = session.pass_plan(ROWS)  # resolved with the table above: its graphs are built, nothing is loaded
for block in (IN, OUT):
    made, site, (n, k) = plan[block], SITES[block], shapes[block]
    built = fe_graph._GRAPHS.get((str(device), ROWS, n, k))
    passed = hold(f"{{block}}, the graph of the plan", built is not None and built.engine == fe_graph.ENGINE, f"{{ROWS}} rows x weight {{n}} x {{k}} planned on {{getattr(built, 'engine', None)}} before the load") and passed
    qx, weight = operands(block, ROWS)
    made.make_scale_elements(block, [(qx.scale, weight.stored.scale)])  # nothing is loaded: the elements of this call's scales, in front of it
    out = made(qx, weight, site)
    torch.cuda.synchronize()
    fine = tuple(out.shape) == (ROWS, n) and out.dtype == torch.bfloat16 and bool(torch.isfinite(out.float()).all())
    passed = hold(f"{{block}}, a call at its plan's rows", fine, f"{{tuple(out.shape)}} {{out.dtype}}, every element finite; {{made.serving()}}") and passed
    # another row count than the plan's, where a graph of that row count exists in the process: the graph of another plan
    session.pass_plan(ROWS + 1)
    text = declined(lambda: made(operands(block, ROWS + 1)[0], weight, site))
    there = (str(device), ROWS + 1, n, k) in fe_graph._GRAPHS
    held = there and f"a pass of {{ROWS:,}} rows and is called with {{ROWS + 1:,}} rows" in text
    passed = hold(f"{{block}}, another row count than its plan's", held, text[:260] or "the call returned") and passed
    # a block no plan checked
    unchecked = providers.factories()[KEY](made.row, made.model, made.facts, made.options)
    text = declined(lambda: unchecked(qx, weight, site))
    passed = hold(f"{{block}}, a block no plan checked", "the plan of no pass and is called with" in text, text[:260] or "the call returned") and passed
    # a row whose graph no engine plans: in features that are no multiple of 16 -- declined while the run is planned, nothing allocated
    wrong = dataclasses.replace(made.row, sites=((site, (("OUT_FEATURES", n), ("IN_FEATURES", k + 8))),))
    unplanned = providers.factories()[KEY](wrong, made.model, made.facts, made.options)
    unplanned.check_support(1, ROWS)
    before = torch.cuda.memory_allocated(device)
    text = declined(lambda: unplanned.first_use(1, ROWS))
    held = text.startswith("ValueError: the provider table is wrong: ") and (str(device), ROWS, n, k + 8) not in fe_graph._GRAPHS
    held = held and torch.cuda.memory_allocated(device) == before
    passed = hold(f"{{block}}, a graph no engine plans", held, text[:300] or "the first use returned") and passed
    # the graph planned on an engine of another name than the row is held to
    kept, fe_graph.ENGINE = fe_graph.ENGINE, "an_engine_the_row_is_not_held_to"
    try:
        other = providers.factories()[KEY](made.row, made.model, made.facts, made.options)
        other.check_support(1, ROWS + 2)
        text = declined(lambda: other.first_use(1, ROWS + 2), fe_graph.OtherEngine)
    finally:
        fe_graph.ENGINE = kept
    held = "is planned on " + kept + " under the note" in text and (str(device), ROWS + 2, n, k) not in fe_graph._GRAPHS
    passed = hold(f"{{block}}, another engine than the row's", held, text[:260] or "the first use returned") and passed
# what the table selects where the row does not serve, on the device's own facts
first = {{IN: configs.GRAPH_IN_FIRST, OUT: configs.GRAPH_OUT_FIRST[STACK]}}
below = {{block: planned(1, first[block] - 1).rows[block].key for block in (IN, OUT)}}
passed = hold("in front of the first row count", KEY not in below.values(), f"one row in front of each row's first: {{below}}") and passed
others = {{stack: tuple(planned(1, ROWS, stack).rows[block].key for block in (IN, OUT)) for stack in ("fe-cublas", "reference")}}
passed = hold("the other stacks", set(others.values()) == {{(CHAIN, CHAIN)}}, f"a pass of 1 x {{ROWS}} tokens: {{others}}") and passed
classes = {{cc: tuple(planned(1, ROWS, at=dataclasses.replace(facts, cc=cc)).rows[block].key for block in (IN, OUT)) for cc in {unnamed}}}
passed = hold("a GPU class the rows do not name", set(classes.values()) == {{(CHAIN, CHAIN)}}, f"a pass of 1 x {{ROWS}} tokens: {{classes}}") and passed
narrow = QwenDense(dataclasses.replace(model.geometry, la_value_heads=24), reductions=("another head count",)).pass_model()
shape = tuple(planned(1, ROWS, of=narrow).rows[block].key for block in (IN, OUT))
passed = hold("another weight shape", shape == (CHAIN, CHAIN), f"24 value heads: {{shape}}") and passed
passed = hold("the environment", dict(os.environ) == environment, "the adapter set nothing of the process") and passed
say("[proj] PASS" if passed else "[proj] FAIL")
raise SystemExit(0 if passed else 1)
"""


FAULTS_PROGRAM = rows.HEAD + SHARED + """
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (ROWS // SEQUENCES,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
session, common = sessions(ROWS // SEQUENCES)
plain = model_samples.Session(model, text, share=session, stack="reference", **common)
try:
    say(session.plan_table([plain]))
    served_or_skip(session, [ROWS // SEQUENCES])
except NotImplementedError as error:
    say(f"[proj] SKIP {{error}}")
    raise SystemExit(0)
say(f"[proj] {{model_samples.check_environment().header()}}")
session.load()
plain.load()
BYTES = ("recurrent state", "history", "attention cache", "last rows", "first new token")
execute = fe_graph.MatmulFp8GraphBlock._execute


def twice_the_scale(block):
    n, k = shapes[block]

    def planted(self, built, activation, weight, activation_scale, weight_scale, out):
        if tuple(weight.shape) == (k, n):  # the graph of this multiply alone: the weight's scale element at twice its value
            weight_scale = weight_scale * 2.0
        return execute(self, built, activation, weight, activation_scale, weight_scale, out)

    return planted


def lines_of(against):
    lines = against.text().splitlines()
    named = {{line[2:20].strip(): line.rsplit("    ", 1)[-1] for line in lines[1:] if line.startswith("  ") and not line.startswith("    ")}}
    judged = {{block: [line for line in lines if line.startswith(f"    {{block}} ") and "[band: " in line] for block in (IN, OUT)}}
    return named, {{block: found[0].rsplit("  ", 1)[-1] if len(found) == 1 else f"{{len(found)}} lines" for block, found in judged.items()}}


passed = True
for fault in (None, IN, OUT):
    fe_graph.MatmulFp8GraphBlock._execute = execute if fault is None else twice_the_scale(fault)
    try:
        against = tie_out.prompt_checks(session, plain, prompts)
    finally:
        fe_graph.MatmulFp8GraphBlock._execute = execute
    named, judged = lines_of(against)
    bytes_hold = all(named.get(name) == "PASS" for name in BYTES)
    for line in against.text().splitlines():  # the lines of the run, a failed line marked as the planted one it is
        say("[lines] " + line.replace("FAIL", "RED (planted)"))
    if fault is None:
        held = against.ok and judged == {{IN: "PASS", OUT: "PASS"}} and bytes_hold
        passed = hold("no fault", held, f"the lines of the two multiplies {{judged}}; the byte lines hold: {{bytes_hold}}; the comparison holds: {{against.ok}}") and passed
        continue
    other = OUT if fault == IN else IN
    red = judged[fault].replace("FAIL", "RED")
    held = not against.ok and judged[fault] == "FAIL" and judged[other] == "PASS" and named.get("blocks of a pass") == "FAIL" and bytes_hold
    text = f"the line of {{fault}} is {{red}}, of {{other}} {{judged[other]}}; the byte lines hold: {{bytes_hold}}; the comparison holds: {{against.ok}}"
    passed = hold(f"fault in {{fault}}", held, text) and passed
say("[proj] PASS" if passed else "[proj] FAIL")
raise SystemExit(0 if passed else 1)
"""


UNNAMED_ORDINAL_PROGRAM = rows.HEAD + SHARED + """
session = model_samples.Session(model, text, prefill="prompt-pass", stack=STACK, sequences=SEQUENCES, device="cuda", capacity=ROWS + 2)
try:
    say(session.plan_table())
    served_or_skip(session, [ROWS])
except NotImplementedError as error:
    say(f"[proj] SKIP {{error}}")
    raise SystemExit(0)
say(f"[proj] {{model_samples.check_environment().header()}}")
device = session.device  # the operands below are made on the session's device, as the tensors of its passes are
passed = hold("the device of the session", device.type == "cuda" and device.index is None, f"{{device}}: no ordinal named")
plan = session.pass_plan(ROWS)  # resolved with the table above: its graphs are built, nothing is loaded
for block in (IN, OUT):
    made, site, (n, k) = plan[block], SITES[block], shapes[block]
    qx, weight = operands(block, ROWS)
    stated = str(qx.codes.device)
    kept = sorted(key[0] for key in fe_graph._GRAPHS if key[1:] == (ROWS, n, k))
    passed = hold(f"{{block}}, the graph of the plan", kept == [stated], f"kept for {{kept}}; an operand on the session's device states {{stated}}") and passed
    made.make_scale_elements(block, [(qx.scale, weight.stored.scale)])  # on the session's device, as its load makes them
    try:
        out = made(qx, weight, site)  # the first call of this graph in the process
    except ValueError as error:
        passed = hold(f"{{block}}, the first call", False, f"ValueError: {{str(error)[:260]}}") and passed
        continue
    torch.cuda.synchronize()
    fine = tuple(out.shape) == (ROWS, n) and out.dtype == torch.bfloat16 and bool(torch.isfinite(out.float()).all())
    passed = hold(f"{{block}}, the first call", fine, f"{{tuple(out.shape)}} {{out.dtype}}, every element finite; {{made.serving()}}") and passed
say("[proj] PASS" if passed else "[proj] FAIL")
raise SystemExit(0 if passed else 1)
"""


SYNC_GUARD_PROGRAM = rows.HEAD + SHARED + """
from model_samples.providers import torch_ref

session, common = sessions(ROWS + 6)
try:
    say(session.plan_table())
    served_or_skip(session, [ROWS])
except NotImplementedError as error:
    say(f"[proj] SKIP {{error}}")
    raise SystemExit(0)
say(f"[proj] {{model_samples.check_environment().header()}}")
passed = True
plan = session.pass_plan(ROWS)  # resolved with the table above: its graphs are built, nothing is loaded
for block in (IN, OUT):
    made, site, (n, k) = plan[block], SITES[block], shapes[block]
    qx, weight = operands(block, ROWS)  # one scale each, neither of them 1.0
    made.compile(1, ROWS)  # the first launch, as a load makes it: zero operands, both scales 1.0
    made.make_scale_elements(block, [(qx.scale, weight.stored.scale)])  # ... and the elements of the call's scales, as a load makes them
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")  # from here an operation of PyTorch that waits for the device raises
    try:
        out, text = made(qx, weight, site), ""  # the first call behind that launch: it binds two scales the launch did not have
    except RuntimeError as error:
        out, text = None, f"RuntimeError: {{str(error)[:260]}}"
    finally:
        torch.cuda.set_sync_debug_mode("default")
    text = text or f"scales {{qx.scale}} and {{weight.stored.scale}}: nothing waited for the device"
    passed = hold(f"{{block}}, the first call under the guard", out is not None, text) and passed
    if out is None:
        continue
    # behind the guard: the rows against the reference multiply on the same operands, in the band of the row
    torch.cuda.synchronize()
    copy = Dequantized(weight.stored.codes.view(torch.float8_e4m3fn).to(torch.bfloat16), weight.scale, weight.stored)
    twin = torch_ref.linear(qx, copy, torch.float64)
    units = tie_out.bf16_units(out, twin)
    fine = tuple(out.shape) == tuple(twin.shape) == (ROWS, n) and bool(torch.isfinite(out.float()).all()) and bool((units <= 1.0).all())
    text = f"{{tuple(out.shape)}}, every element finite and within one bf16 unit of the reference multiply (largest: {{float(units.amax()):.3f}})"
    passed = hold(f"{{block}}, against the reference", fine, text) and passed
say("[proj] PASS" if passed else "[proj] FAIL")
raise SystemExit(0 if passed else 1)
"""


FIRST_PASS_PROGRAM = rows.HEAD + SHARED + """
GUARDED, LOADED, LATER = {sizes!r}  # the tokens per sequence of three passes, each the first of its plan
generator = torch.Generator().manual_seed(0)
session, common = sessions(max(GUARDED, LOADED, LATER))
try:
    say(session.plan_table())
    served_or_skip(session, [GUARDED, LOADED])  # resolved here, in front of the load; the plan of LATER is resolved behind it
except NotImplementedError as error:
    say(f"[proj] SKIP {{error}}")
    raise SystemExit(0)
say(f"[proj] {{model_samples.check_environment().header()}}")
session.load()
recurrent = [layer for layer, kind in enumerate(model.geometry.layer_kinds) if kind == "linear_attention"]
# what the calls of the graph bind, read from the load operand by operand: the operand's static scale and the stored weight's
loaded = [session.weights.layers[layer] for layer in recurrent]
bound = [(w.in_quant.scale, w.in_proj.stored.scale, w.gdn.out_scale_value, w.out_proj.stored.scale) for w in loaded]
stated = [scale for layer in bound for scale in layer]
values = sorted({{scale for scale in stated if isinstance(scale, float)}})
held = len(stated) == 4 * len(recurrent) and len(values) > 2 and all(isinstance(scale, float) and scale != 1.0 for scale in stated)
text = f"{{len(stated)}} static scales of the calls of {{len(recurrent)}} layers, {{len(values)}} values from {{values[0]:.3g}} to {{values[-1]:.3g}}: none of them 1.0"
passed = hold("the scales of the two projections", held, text)
prompts = {{
    tokens: [torch.randint(0, model.geometry.vocab, (tokens,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
    for tokens in (GUARDED, LOADED, LATER)
}}

# the first pass of the session: every call of the graph under the guard, each with the two scales of its layer
calls = []


def under_the_guard(name, layer, block, operands):
    if name not in (IN, OUT):
        return block(*operands)
    torch.cuda.set_sync_debug_mode("error")  # from here an operation of PyTorch that waits for the device raises
    try:
        out = block(*operands)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    calls.append((name, layer))
    return out


session.pass_tap = under_the_guard
try:
    session.prefill(prompts[GUARDED])
    text = ""
except RuntimeError as error:
    text = f"RuntimeError: {{str(error)[:260]}}"
finally:
    session.pass_tap = None
    torch.cuda.set_sync_debug_mode("default")
torch.cuda.synchronize()
held = not text and calls == [(block, layer) for layer in recurrent for block in (IN, OUT)]
text = text or f"{{len(calls)}} calls of the graph in a pass of {{SEQUENCES}} x {{GUARDED}} tokens: nothing waited for the device"
passed = hold("the first pass, every call of the graph under the guard", held, text) and passed
session.reset(fresh=True)


def traced_first(name, tokens, resolved):
    # one pass traced before any other pass has called the blocks of its plan -> (whether the line holds, why nothing was observed)
    there = tokens in session.pass_plans
    ids = torch.stack(prompts[tokens]).to(session.device)
    status, why, lines = tie_out.pass_kernel_check(session, ids, [(0, tokens)])
    for line in lines:
        say(line)
    plan = session.pass_plans[tokens]
    on_graph = (plan.rows[IN].key, plan.rows[OUT].key) == (KEY, KEY)
    undeclared = sum("which the row of its block does not declare" in line for line in lines)
    said = f"a pass of {{SEQUENCES}} x {{tokens}} tokens, its plan resolved {{'in front of' if there else 'behind'}} the load"
    if status == census.NOT_OBSERVED:  # no verdict of this line: uncovered here
        say(f"[proj] {{name}}: {{said}}: {{why}}    NOT OBSERVED")
        return there == resolved and on_graph, why
    held = there == resolved and on_graph and status == census.PASS and not undeclared
    return hold(name, held, f"{{said}}: {{undeclared}} launches that a row does not declare"), ""


unobserved = ""
for name, tokens, resolved in (
    ("the plan of the load, its first pass traced", LOADED, True),
    ("a plan resolved behind the load, its first pass traced", LATER, False),
):
    held, why = traced_first(name, tokens, resolved)
    passed, unobserved = passed and held, unobserved or why
if passed and unobserved:
    say(f"[proj] RAN {{STACK}} stack (kernels not observed: {{unobserved}})")
else:
    say("[proj] PASS" if passed else "[proj] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _fields(stack, sequences, wanted, pass_rows, **more):
    return rows._fields(stack, sequences, wanted, graph=KEY, chain=CHAIN_KEY, rows=pass_rows, **more)


def _held(out, tag="[proj] "):
    """``{name: line}`` of the lines a program held (``hold``), in their order: each ends in its verdict."""
    held = [line for line in out.splitlines() if line.startswith(tag) and line.endswith(("    PASS", "    FAIL"))]
    return {line[len(tag) :].split(": ", 1)[0]: line for line in held}


def _engine_holds(out, sequences, tokens):
    """The traced pass of a case, where its kernels were observed: every call of an operation with an engine of its own
    launched a kernel of that engine, and each projection's lines name the kernels of the graph's engine with their
    count -- printed, never gated.  -> what the record keeps of it."""
    _, body, _ = rows._case(out, sequences, [tokens])
    kernels = next(line for line in body if line.startswith("  kernels, a pass   "))
    if not kernels.endswith("    PASS"):
        return "the kernels of the pass were not observed"
    served = re.search(r"; (\d+) of (\d+) calls of an operation with an engine of its own launched its kernels", kernels)
    assert served and int(served.group(1)) == int(served.group(2)) >= 2 * rows.RECURRENT, kernels
    kept = []
    for block in (IN, OUT):
        at = next((i for i, line in enumerate(body) if line.startswith(f"    {block} (layer")), None)
        assert at is not None, f"the run names what the graph of {block} launched"
        found = re.search(r"\): cudnn\.pygraph launched (\d+) kernels? of cuDNN Frontend a call \(printed, not gated\)$", body[at])
        assert found and int(found.group(1)) >= 1, body[at]
        names = [re.match(r"      (\d+) x '([^']*)'$", line) for line in body[at + 1 : at + 1 + int(found.group(1))]]
        named = next((name for name in names if name and name.group(2).startswith(KERNELS)), None)
        assert named, f"a kernel of the engine {ENGINE} by its name: {body[at + 1 : at + 1 + int(found.group(1))]}"
        kept.append(f"{block} {found.group(1)} kernel a call ({named.group(2)[len(KERNELS) : len(KERNELS) + 60]})")
    return f"{served.group(1)} of {served.group(2)} calls on their engine; " + "; ".join(kept)


@pytest.mark.L0
@pytest.mark.parametrize(
    "stack, sequences, sizes",
    [("fe-entries", 1, (FIRST, 1024)), ("fe-entries", 4, (FIRST // 4,)), ("native", 1, (FIRST,))],
    ids=["fe-entries, 1 sequence", "fe-entries, 4 sequences", "native, 1 sequence"],
)
def test_a_prompt_pass_runs_both_projections_on_the_graph(stack, sequences, sizes):
    """A pass of 64 rows -- the first row count at which both projections are on the graph: 64 tokens of one sequence and
    16 tokens of four -- and of 1,024 rows.  Every call of the graph is judged inside the band of its row and above
    the cosine bar, the held pass is byte for byte the decode steps', and in the traced pass every call of the graph
    launched a kernel of the engine the row is held to."""
    wanted = [(block, KEY, tokens) for tokens in sizes for block in (IN, OUT)]
    out = rows._passes(stack, sequences, [[tokens] for tokens in sizes], wanted, which=", both projections on the graph")
    assert all(rows._served(out, sequences, tokens) == (KEY, KEY) for tokens in sizes)
    kept = [f"{rows._a_pass_holds(out, sequences, tokens, (IN, OUT))}; {_engine_holds(out, sequences, tokens)}" for tokens in sizes]
    several = f"{sequences} sequence{'s' if sequences > 1 else ''}"
    frost_routing.measured(f"model sample qwen_dense prompt pass, both projections on the graph, {several}, stack {stack}", "; ".join(kept))


@pytest.mark.L0
def test_what_the_graph_of_a_projection_declines():
    """Stack ``fe-entries``, nothing loaded.  The plan of a pass of 64 rows builds its two graphs on the engine the row is
    held to, and a call at those rows returns.  Declined by name: a call at another row count than its plan's, where
    a graph of that row count exists in the process; a call of a block no plan checked; a row whose graph no engine
    plans, while the run is planned and with no byte allocated; a graph planned on an engine of another name.  In
    front of each row's first row count, on the other stacks, on a GPU class the rows do not name
    (``UNNAMED_CLASSES``) and for another weight shape the table selects what served there before.  The adapter sets
    nothing of the process."""
    key = "model sample qwen_dense prompt pass, what the graph of a projection declines, stack fe-entries"
    wanted = [(IN, KEY, FIRST), (OUT, KEY, FIRST)]
    fields = _fields("fe-entries", 1, wanted, FIRST, unnamed=UNNAMED_CLASSES)
    out = area._program(DECLINES_PROGRAM, "[proj]", key, "run of what the graph of a projection declines", **fields)
    held = _held(out)
    per_block = ("the graph of the plan", "a call at its plan's rows", "another row count than its plan's", "a block no plan checked")
    per_block += ("a graph no engine plans", "another engine than the row's")
    names = [f"{block}, {name}" for block in (IN, OUT) for name in per_block]
    names += ["in front of the first row count", "the other stacks", "a GPU class the rows do not name", "another weight shape", "the environment"]
    assert list(held) == names, list(held)
    assert all(line.endswith("    PASS") for line in held.values()), held
    for block in (IN, OUT):
        assert f"planned on {ENGINE} before the load" in held[f"{block}, the graph of the plan"]
        assert "is one graph per row count, built with the plan of its pass" in held[f"{block}, another row count than its plan's"]
        assert "no plan under the note BATCH_INVARIANT serves that graph" in held[f"{block}, a graph no engine plans"]
    assert re.search(r"^\[proj\] the engines' opt-in variable of this process: ", out, re.MULTILINE), "the run says whether the variable is set"
    frost_routing.measured(key, f"{len(held)} lines PASS: the graphs of a pass of {FIRST} rows on {ENGINE}; every decline by name")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_classes_the_decline_cell_restates_are_classes_no_kernel_row_of_a_pass_names():
    """Without a GPU, on stated device facts.  The cell of what the graph declines restates the facts of its device at
    the classes of ``UNNAMED_CLASSES`` and holds both projections to their chains there.  The list is not read from a
    row and the line does not depend on the device, so no cell on a GPU can tell that the list is stale: with a class
    in it that a kernel row of a pass names, the cell fails wherever it runs.  Held here: the list has a 10.x class;
    none of its classes is one the kernel rows of a pass name (``configs.PASS_KERNEL_CLASSES``); and the line as the
    cell's program evaluates it -- the plan of a pass of 64 tokens of one sequence on the stack ``fe-entries``, the
    facts of the device restated at each class of the list -- has both projections on their chains, on a stated
    device of every class the rows name, where the cell runs and that pass has both on the graph."""
    import dataclasses

    paths = list(sys.path)
    sys.path.insert(0, str(area.MODELS))
    try:
        from model_samples import blocks
        from model_samples.qwen_dense import QwenDense, configs

        passes = QwenDense.reduced(layers=rows.LAYERS).pass_model()
        named = [tuple(int(part) for part in label[2:].split(".")) for label in configs.PASS_KERNEL_CLASSES]

        def served(facts):  # what serves the two projections in the pass of the line, on these facts
            plan = blocks.plan(passes.provider_table, passes.regimes, facts, 1, FIRST, "fe-entries", model=passes)
            return tuple(plan.rows[block].key for block in (IN, OUT))

        on_its_own = {device: served(blocks.DeviceFacts(device)) for device in named}
        restated = {device: {cc: served(dataclasses.replace(blocks.DeviceFacts(device), cc=cc)) for cc in UNNAMED_CLASSES} for device in named}
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]
    assert any(major == 10 for major, _ in UNNAMED_CLASSES), "a 10.x class the rows do not name: the rows name classes, not a range"
    assert not set(UNNAMED_CLASSES) & set(named), "a class of the list is one the kernel rows of a pass name"
    assert set(on_its_own.values()) == {(KEY, KEY)}, f"the pass of the line on a class the rows name, both projections on the graph: {on_its_own}"
    for device, classes in restated.items():
        assert set(classes.values()) == {(CHAIN_KEY, CHAIN_KEY)}, f"the line on a device of compute capability {device}: {classes}"


@pytest.mark.L0
def test_a_planted_fault_of_one_multiply_fails_the_line_of_its_graph():
    """Stack ``fe-entries``, a pass of 64 rows, three times on one load: as it is -- every line passes --, and with the
    scale of the weight handed to the graph of ONE multiply at twice its value, once for each.  The line of that
    multiply fails in its band, the other multiply's line and the byte lines of the held pass still pass, and the
    comparison fails."""
    key = "model sample qwen_dense prompt pass, a planted fault of one multiply of the graph, stack fe-entries"
    wanted = [(IN, KEY, FIRST), (OUT, KEY, FIRST)]
    out = area._program(FAULTS_PROGRAM, "[proj]", key, "run of the planted faults of the graph", **_fields("fe-entries", 1, wanted, FIRST))
    held = _held(out)
    assert list(held) == ["no fault", f"fault in {IN}", f"fault in {OUT}"], list(held)
    assert all(line.endswith("    PASS") for line in held.values()), held
    for fault, other in ((IN, OUT), (OUT, IN)):
        assert f"the line of {fault} is RED, of {other} PASS; the byte lines hold: True; the comparison holds: False" in held[f"fault in {fault}"]
    planted = [line for line in out.splitlines() if line.startswith("[lines]     projection.fp8.") and line.endswith(f"[band: {BAND}]  RED (planted)")]
    assert [line.split()[1] for line in planted] == [IN, OUT], f"one failed line a fault, the multiply's own: {planted}"
    frost_routing.measured(key, "the control passes; twice the weight's scale in one multiply fails the line of that multiply alone, once for each")


@pytest.mark.L0
def test_the_first_call_of_a_session_on_cuda_with_no_ordinal_finds_the_graph_of_its_plan():
    """Stack ``fe-entries``, nothing loaded, a session of the helper layer on the device ``cuda``: no ordinal named.  The
    plan of a pass of 64 rows builds its two graphs.  Each is kept under the name an operand made on the session's
    device states -- the device with its ordinal --, and the first call of each graph, on such operands, finds it and
    returns rows of the plan's shape with every element finite."""
    key = "model sample qwen_dense prompt pass, the graphs of a session on cuda with no ordinal, stack fe-entries"
    wanted = [(IN, KEY, FIRST), (OUT, KEY, FIRST)]
    out = area._program(UNNAMED_ORDINAL_PROGRAM, "[proj]", key, "run of a session on cuda with no ordinal", **_fields("fe-entries", 1, wanted, FIRST))
    held = _held(out)
    names = ["the device of the session"] + [f"{block}, {name}" for block in (IN, OUT) for name in ("the graph of the plan", "the first call")]
    assert list(held) == names, list(held)
    assert all(line.endswith("    PASS") for line in held.values()), held
    frost_routing.measured(key, f"{len(held)} lines PASS: the graphs of a pass of {FIRST} rows are kept under the device's own name; the first call finds each")


@pytest.mark.L0
def test_the_first_call_behind_the_first_launch_waits_for_nothing():
    """Stack ``fe-entries``, nothing loaded.  The first launch of a graph (``compile``) has zero operands and both scales
    at 1.0; the first call behind it brings two scales that launch did not have.  Under PyTorch's guard against
    synchronising operations the call returns: the elements of its scales were made in front of it, so the call
    copies nothing over from the host and waits for nothing.  Behind the guard the rows of the call are held to the
    reference multiply on the same operands, every element finite and within one bf16 unit."""
    key = "model sample qwen_dense prompt pass, the first call of a graph under the guard against synchronising, stack fe-entries"
    wanted = [(IN, KEY, FIRST), (OUT, KEY, FIRST)]
    out = area._program(SYNC_GUARD_PROGRAM, "[proj]", key, "run of the first call of a graph under the guard", **_fields("fe-entries", 1, wanted, FIRST))
    held = _held(out)
    names = [f"{block}, {name}" for block in (IN, OUT) for name in ("the first call under the guard", "against the reference")]
    assert list(held) == names, list(held)
    assert all(line.endswith("    PASS") for line in held.values()), held
    frost_routing.measured(key, f"{len(held)} lines PASS: the first call of each graph with two new scales waits for nothing; its rows in the band")


@pytest.mark.L0
def test_the_first_pass_of_a_plan_waits_for_nothing_and_launches_nothing_but_the_kernels_of_the_engine():
    """Stack ``fe-entries``, a seeded load, three passes of 64 rows or more, each the first of its plan: every call of the
    graph then binds the two scales of ITS layer for the first time, and none of them is 1.0.  The first pass of the
    session runs every call of the graph under PyTorch's guard against synchronising operations: nothing is copied
    over from the host.  Two more are traced before any other pass has called the blocks of their plan -- a plan the
    load resolved, and a plan that the check's own lookup resolves behind the load -- and the line ``kernels, a
    pass`` holds for both: each call of the graph launched the kernels of its engine and nothing else, so nothing
    was filled on the device inside a call either.  The elements of the scales exist before the first call of a plan.
    Where the kernels of a traced pass cannot be observed the cell skips: uncovered there, not passing."""
    key = "model sample qwen_dense prompt pass, the first pass of a plan on the graph: no wait and no launch but the engine's, stack fe-entries"
    guarded, loaded, later = FIRST, 2 * FIRST, FIRST + FIRST // 2
    wanted = [(block, KEY, tokens) for tokens in (guarded, loaded) for block in (IN, OUT)]
    fields = _fields("fe-entries", 1, wanted, FIRST, sizes=(guarded, loaded, later))
    out = area._program(FIRST_PASS_PROGRAM, "[proj]", key, "run of the first pass of three plans on the graph", **fields)
    held = _held(out)
    names = ["the scales of the two projections", "the first pass, every call of the graph under the guard"]
    traced = ["the plan of the load, its first pass traced", "a plan resolved behind the load, its first pass traced"]
    kernels = [line for line in out.splitlines() if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 2 and "which the row of its block does not declare" not in out, kernels
    observed = all(line.endswith("    PASS") for line in kernels)
    assert list(held) == names + (traced if observed else []), list(held)
    assert all(line.endswith("    PASS") for line in held.values()), held
    assert f"{2 * rows.RECURRENT} calls of the graph in a pass of 1 x {guarded} tokens: nothing waited for the device" in held[names[1]]
    if not observed:
        assert all(line.endswith("    NOT OBSERVED") for line in kernels), kernels
        frost_routing.measured(
            key, f"no call of the graph waits for the device ({2 * rows.RECURRENT} calls of a first pass); the kernels of a pass were not observed"
        )
        pytest.skip("the kernels of the traced passes were not observed here: the line `kernels, a pass` is uncovered, not passing")
    for line, name, tokens, where in zip(kernels, traced, (loaded, later), ("in front of", "behind")):
        served = re.search(r"; (\d+) of (\d+) calls of an operation with an engine of its own launched its kernels \(1 x (\d+) tokens\)    PASS$", line)
        assert served and int(served.group(1)) == int(served.group(2)) >= 2 * rows.RECURRENT and int(served.group(3)) == tokens, line
        assert f"a pass of 1 x {tokens} tokens, its plan resolved {where} the load: 0 launches that a row does not declare" in held[name], held[name]
    frost_routing.measured(key, f"{len(held)} lines PASS: no call of the graph waits for the device; `kernels, a pass` PASS on the first pass of two plans")
