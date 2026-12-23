# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the MLP and the head of a prompt pass of the model sample (``samples/models``) on the decode step's kernel
rows, on the sample's stack (``native``): the gate / up entry (``cudnn.SwigluFp4Decode``) at 2 to 64 rows and, on its
interim row, in one launch at every row count of a pass above them; the library's 4-bit multiply for the down
projection at every row count of a pass, the head's quantise entry (``cudnn.RowQuantizeFp4Decode``) for one sequence
and the library's multiply for the head.  The host tests of the rows are
``test/python/misc/test_model_samples_prompt_mlp_head.py``; here the kernels run.

Every cell is a small program in a fresh interpreter (the helper of ``test_model_sample_qwen_dense``), on seeded weights:

* **accept, one sequence and four** -- prompts around the last row of a token tile of the gate / up entry, and of
  1,024 tokens.  Each goes through
  ``tie_out.prompt_checks`` against decode steps of the reference stack on the same load: the seven lines of the held
  pass byte for byte (the pass goes on with the chain's own result behind every kernel row), every kernel row of the
  pass inside the band of its row at every call, with the cosine of every row beside it -- of a bf16 output, or of
  the rows the codes of a 4-bit output stand for -- (``blocks of a pass``), the pass as the run makes it against
  the decode steps (``hand-over``) and one traced pass
  whose every call launched what its row declares (``kernels, a pass``).  The run names the row of each block at each
  size, and the cells hold it to the table of a pass: the entry to 64 rows on the row of its token tile and on its
  interim row above, the down multiply on the library at every size, the quantise entry at one sequence and the chain
  at four, the head on the library fed by either -- and the first use of the head at one row per sequence, never at
  the rows of the pass.
* **the interim row on the stack of the entries, at L1** -- stack ``fe-entries``, one sequence of 130 tokens: the gate /
  up on its interim row, between the norm's kernel in front of it and the chain of the down multiply behind it.
* **the longest pass, at L1** -- one sequence of as many tokens as a pass admits (8,192) against the same prompt in
  passes of 1,024 rows (``tie_out.pass_size_checks``), both sides held, and that pass traced on its own.
* **a planted fault above one token tile** -- a pass on the interim row with nothing planted, then with two rows of
  the entry's operand above the first token tile handed over in each other's place, then with the last row of that
  operand, in its last token tile, with every sign turned: the control holds, and each fault turns the line of the
  gate / up red.
* **the launch behind the entry** -- the entry signals the launch after it before its last output tiles are written.
  The down multiply is launched right behind it, at 65, 1,024 and 8,192 rows, into output buffers filled with a
  marker first: its bytes are those of the same pair with the device idle in between, so it read no row before the
  entry wrote it.
* **reject** -- one row more than a pass, 8,193, is no row's: the stack declines it, the gate / up entry asked for by its
  key declines it by its range and the entry states no launch for it; the quantise entry declines the last rows of
  several sequences, a strided view, by name, and two sequences select the chain; the library's multiply refuses a
  bf16 operand by name; 129 sequences are no pass.
* **no wait in the first call** -- stack ``fe-entries``, nothing loaded: the first call of the gate / up entry of a pass
  behind its first launch, with scales that launch did not have and whose two elements were made in front of the
  call, as a load makes them, under PyTorch's guard against synchronising operations
  (``set_sync_debug_mode("error")``); behind the guard the two elements are held to the fp32 values formed on the
  host, bit for bit, and the rows of the call to the gate / up step in fp64 in the band of the row.  At 64 rows, a
  row of the step, and at 192 rows, the interim row: the same entry binds the same two elements under the same guard.
* **on the host** -- every cell above is called as pytest calls it, with no GPU and with a GPU claimed: it reaches the
  shared helper with a program its fields fill completely, so a mistake of a cell in front of its program shows
  where no GPU is.

The cells run where the rows serve -- the run reads that from the sample's own table -- and where the library is
installed.  Elsewhere they skip by name: uncovered there, not passing.  What a passing cell shows goes to the routing
record (``frost_routing.measured``)."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import test_model_sample_qwen_dense as area  # noqa: E402

BLOCKS = ("mlp.gate_up", "mlp.down", "output_head.quantize", "output_head")
KERNEL = {
    "mlp.gate_up": "fe.swiglu_fp4_decode",
    "mlp.down": "flashinfer.mm_fp4",
    "output_head.quantize": "fe.row_quantize_fp4_decode",
    "output_head": "flashinfer.mm_fp4_head",
}
CHAIN = {
    "mlp.gate_up": "torch_ref.linear+torch_ref.silu_mul_quantize",
    "mlp.down": "torch_ref.linear",
    "output_head.quantize": "torch_ref.quantize",
    "output_head": "torch_ref.linear",
}
BAND = {"mlp.gate_up": "swiglu_fp4", "mlp.down": "bf16_rounding", "output_head.quantize": "row_quantize_fp4", "output_head": "bf16_rounding"}
BYTE_LINES = ("recurrent state", "history", "attention cache", "last rows", "first new token")
ENTRY_ROWS = 64  # the last row of the gate / up entry's rows of the step: one token tile; above it a pass is on the entry's interim row
PASS_ROWS = 8192  # the rows of a pass at most, and the last row of the interim row
ABOVE = 130  # a pass on the interim row: three token tiles of the entry, two bands of block scales
INTERIM = f"rows {ENTRY_ROWS + 1}-{PASS_ROWS:,} of 2-{PASS_ROWS:,}, one launch"  # what the interim row serves, as a run names it
SMALLER = 1024  # the rows of the smaller passes the longest pass is held to
LAYERS = 4  # the last four layers of the published order: four calls of the gate / up and of the down multiply a pass
UNOBSERVED = "RAN native stack (kernels not observed: "

#: in a program, behind the plan of the pass: a run whose down multiply is not on the library's row ends in the sample's own SKIP
ROW_OR_SKIP = """
served = of_pass.rows["mlp.down"]
if served.key != {key!r}:
    declared = next(row for row in model.pass_model().provider_table["mlp.down"] if row.key == {key!r})
    say(
        f"[mlp] SKIP the rows of the MLP and the head of a pass claim {{declared.classes_text()}} and the stack native: "
        f"the pass of this run is on {{served.key}} (uncovered here, not passing)"
    )
    raise SystemExit(0)
""".format(key=KERNEL["mlp.down"])

#: ... and on the stack ``fe-entries``, which calls no library: a run whose gate / up is not on its entry ends in the sample's own SKIP
ENTRY_OR_SKIP = """
served = of_pass.rows["mlp.gate_up"]
if served.key != {key!r}:
    declared = next(row for row in model.pass_model().provider_table["mlp.gate_up"] if row.key == {key!r})
    say(
        f"[mlp] SKIP the rows of the gate / up entry of a pass claim {{declared.classes_text()}} and the stacks native and fe-entries: "
        f"the pass of this run is on {{served.key}} (uncovered here, not passing)"
    )
    raise SystemExit(0)
""".format(key=KERNEL["mlp.gate_up"])

HEAD_OF_A_PROGRAM = """
import faulthandler, sys, time
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import blocks, census, tie_out
from model_samples.providers import flashinfer_calls
from model_samples.qwen_dense import QwenDense, configs

SEQUENCES, LAYERS, BLOCKS = {sequences}, {layers}, {blocks!r}


def say(text):
    print(text, file=sys.stderr, flush=True)


# the rows of the scratch calls the library's 4-bit multiplies make at their first use: read here, never set
scratch, first_scratch = [], flashinfer_calls.MmFp4Block._scratch


def noted(self, device, rows):
    scratch.append((type(self).__name__, rows))
    return first_scratch(self, device, rows)


flashinfer_calls.MmFp4Block._scratch = noted
model = QwenDense.reduced(layers=LAYERS)
text = model_samples.TextIO.synthetic(model.geometry.vocab)
"""

PASS_PROGRAM = HEAD_OF_A_PROGRAM + """
CASES = {cases!r}
longest = max(CASES)
generator = torch.Generator().manual_seed(0)
drawn = [torch.randint(0, model.geometry.vocab, (longest,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
common = dict(sequences=SEQUENCES, device="cuda:0", capacity=longest + 2)
# the session of the route on the stack of the cell, and one that feeds decode steps on the reference stack, on one load
session = model_samples.Session(model, text, prefill="prompt-pass", stack={stack!r}, **common)
plain = model_samples.Session(model, text, share=session, stack="reference", **common)
try:
    say(session.plan_table([plain]))
    of_pass = session.pass_plan(session.pass_chunk)
except NotImplementedError as error:
    say(f"[mlp] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[mlp] {{model_samples.check_environment().header()}}")
session.load()
plain.load()
passed, unobserved = True, ""
for tokens in CASES:
    plan = session.pass_plan(tokens)
    rows = "; ".join(f"{{block}} = {{plan.rows[block].key}} [{{plan.rows[block].serves}}] at {{plan.tokens_of(block)}}" for block in BLOCKS)
    say(f"[mlp] rows {{SEQUENCES}} x {{tokens}}: {{rows}}")
    planned = sorted(name for name, row in plan.rows.items() if row.band != "same")  # a row with a band of its own against the block's chain
    say(f"[mlp] kernel rows of the plan, {{SEQUENCES}} x {{tokens}}: {{len(planned)}} ({{', '.join(planned)}})")
    began = time.perf_counter()
    against = tie_out.prompt_checks(session, plain, [[one[:tokens] for one in drawn]], kernels=True)
    say(f"[mlp] case {{SEQUENCES}} x {{tokens}} tokens: {{against.judged}} lines gated by their bytes or integers")
    say(against.text())
    say(f"[mlp] case end ({{time.perf_counter() - began:.0f}} s, not a time of the pass)")
    passed = passed and against.ok
    unobserved = unobserved or against.unobserved
say(f"[mlp] first use, the rows of the library's scratch calls: {{sorted(set(scratch))}}")
if passed and unobserved:
    say(f"[mlp] RAN {stack} stack (kernels not observed: {{unobserved}})")
else:
    say("[mlp] PASS" if passed else "[mlp] FAIL")
raise SystemExit(0 if passed else 1)
"""

SIZES_PROGRAM = HEAD_OF_A_PROGRAM + """
full = model.pass_model().chunk(SEQUENCES)  # the longest pass at this many sequences: the configuration's
say(f"[mlp] the longest pass: {{full}} tokens per sequence, {{full * SEQUENCES:,}} rows")
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (full,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
common = dict(sequences=SEQUENCES, device="cuda:0", capacity=full + 2, prefill="prompt-pass", stack="native")
session = model_samples.Session(model, text, **common)
smaller = model_samples.Session(model, text, share=session, pass_rows={smaller_rows}, **common)
try:
    say(session.plan_table([smaller]))
    of_pass = session.pass_plan(session.pass_chunk)
except NotImplementedError as error:
    say(f"[mlp] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[mlp] {{model_samples.check_environment().header()}}")
rows = "; ".join(f"{{block}} = {{of_pass.rows[block].key}} [{{of_pass.rows[block].serves}}] at {{of_pass.tokens_of(block)}}" for block in BLOCKS)
say(f"[mlp] rows {{SEQUENCES}} x {{full}}: {{rows}}")
for side in (session, smaller):  # the full chunk of each side: one pass of the longest, eight of the smaller
    planned = sorted(name for name, row in side.pass_plan(side.pass_chunk).rows.items() if row.band != "same")
    say(f"[mlp] kernel rows of the plan, passes of up to {{side.pass_chunk:,}} tokens per sequence: {{len(planned)}} ({{', '.join(planned)}})")
session.load()
smaller.load()
began = time.perf_counter()
sizes = tie_out.pass_size_checks(session, smaller, prompts)
say(f"[mlp] sizes {{SEQUENCES}} x {{full}} tokens: {{sizes.judged}} lines gated by their bytes or integers")
say(sizes.text())
say(f"[mlp] sizes end ({{time.perf_counter() - began:.0f}} s, not a time of the pass)")
session.prefill(prompts)  # the pass as the run makes it, once more, and that pass traced on its own
status, unobserved, kernel_lines = tie_out.pass_kernel_check(session)
for line in kernel_lines:
    say(line)
say(f"[mlp] first use, the rows of the library's scratch calls: {{sorted(set(scratch))}}")
passed = sizes.ok and status != census.FAIL
if passed and unobserved:
    say(f"[mlp] RAN native stack (kernels not observed: {{unobserved}})")
else:
    say("[mlp] PASS" if passed else "[mlp] FAIL")
raise SystemExit(0 if passed else 1)
"""

REJECT_PROGRAM = HEAD_OF_A_PROGRAM + """
passes = model.pass_model()
table, facts = passes.provider_table, blocks.DeviceFacts.probe("cuda:0")
session = model_samples.Session(model, text, prefill="prompt-pass", stack="native", sequences=SEQUENCES, device="cuda:0", capacity=80)
try:
    say(session.plan_table())
    of_pass = session.pass_plan(session.pass_chunk)
except NotImplementedError as error:
    say(f"[mlp] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[mlp] {{model_samples.check_environment().header()}}")
session.load()
held = []


def declines(what, kind, call):
    try:
        call()
    except kind as error:
        say(f"[mlp] declined ({{what}}): {{type(error).__name__}}: {{str(error).splitlines()[0][:260]}}")
        held.append(True)
    else:
        say(f"[mlp] NOT declined ({{what}})")
        held.append(False)


def selected(block, sequences, tokens, key=None):
    return blocks.select_row(block, table[block], facts, sequences, passes.tokens_of(block, tokens), "native", key, passes).key


# the gate / up entry: every row count of a pass, the last row of a token tile, one row more and the last row of a pass; one row
# more than a pass is no row's -- the stack declines it, the entry asked for by its key declines it by its range, and the entry
# itself states no launch for it
picked = [selected("mlp.gate_up", 1, tokens) for tokens in ({entry_rows}, {entry_rows} + 1, {pass_rows})]
say(f"[mlp] selected at {entry_rows}, {entry_rows} + 1 and {pass_rows} rows: {{', '.join(picked)}}")
declines("gate / up of the stack at one row past a pass", NotImplementedError, lambda: selected("mlp.gate_up", 1, {pass_rows} + 1))
declines("gate / up entry at one row past a pass", NotImplementedError, lambda: selected("mlp.gate_up", 1, {pass_rows} + 1, {gate_up!r}))
say(f"[mlp] the full pass of this run, {{session.pass_chunk}} rows: mlp.gate_up = {{of_pass.rows['mlp.gate_up'].key}} [{{of_pass.rows['mlp.gate_up'].serves}}]")
entry = of_pass["mlp.gate_up"]._build("cuda:0")  # the entry in the form of the interim row, the row of the full pass
say(f"[mlp] the entry's launch at {pass_rows} rows: {{tuple(entry.launch_shape_for({pass_rows}))}}")
declines("gate / up entry asked for the launch of one row past a pass", NotImplementedError, lambda: entry.launch_shape_for({pass_rows} + 1))
# the quantise entry: one sequence; two select the chain, and the entry handed the last rows of four sequences -- a strided view -- declines
say(f"[mlp] selected for the head's quantise at 1 and 2 sequences: {{selected('output_head.quantize', 1, 64)}}, {{selected('output_head.quantize', 2, 64)}}")
declines("quantise entry asked for two sequences", NotImplementedError, lambda: selected("output_head.quantize", 2, 64, {quantise!r}))
normed = torch.zeros((4 * 8, model.geometry.hidden), dtype=torch.bfloat16, device="cuda:0")
last = normed.unflatten(0, (4, 8))[:, -1]
say(f"[mlp] the last rows of four sequences: contiguous {{last.is_contiguous()}}, strides {{tuple(last.stride())}}")
declines("quantise entry handed a strided view", RuntimeError, lambda: of_pass["output_head.quantize"](last, session.weights.head_quant))
# the library's multiply: 4-bit codes with their block scales, never a bf16 operand
declines("down multiply handed a bf16 operand", ValueError, lambda: of_pass["mlp.down"]._operand(normed))
# 129 sequences are no pass: no whole page of the attention cache is left for each
say(f"[mlp] tokens per sequence of a pass at 128 and at 129 sequences: {{passes.chunk(128)}}, {{passes.chunk(129)}}")
say(f"[mlp] first use, the rows of the library's scratch calls: {{sorted(set(scratch))}}")
say("[mlp] PASS" if all(held) else "[mlp] FAIL")
raise SystemExit(0 if all(held) else 1)
"""

#: a pass on the interim row three times on one load: with nothing planted, and with each of two faults in the operand the entry
#: reads.  Inside the section of a planted fault a check that fails is what the fault is for: its lines show ``RED (planted)`` where the
#: checks say ``FAIL``, so a ``FAIL`` of the run stays a failure of the run, and the program's own line says what each section showed
FAULT_PROGRAM = HEAD_OF_A_PROGRAM + """
TOKENS, ONE_TILE, RED, SEVEN = {tokens}, {one_tile}, {red!r}, {seven!r}
generator = torch.Generator().manual_seed(0)
drawn = [torch.randint(0, model.geometry.vocab, (TOKENS,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
common = dict(sequences=SEQUENCES, device="cuda:0", capacity=TOKENS + 2)
session = model_samples.Session(model, text, prefill="prompt-pass", stack="native", **common)
plain = model_samples.Session(model, text, share=session, stack="reference", **common)
try:
    say(session.plan_table([plain]))
    of_pass = session.pass_plan(session.pass_chunk)
except NotImplementedError as error:
    say(f"[mlp] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[mlp] {{model_samples.check_environment().header()}}")
session.load()
plain.load()
plan = session.pass_plan(TOKENS)
row = plan.rows["mlp.gate_up"]
say(f"[mlp] rows {{SEQUENCES}} x {{TOKENS}}: mlp.gate_up = {{row.key}} [{{row.serves}}] at {{plan.tokens_of('mlp.gate_up')}}")
adapter = type(plan["mlp.gate_up"])
clean = adapter._operand  # the operand as every call of the entry reads it: the packed codes and their block scales
planted = []


def exchanged(qx):  # two rows of the operand above the first token tile, handed over in each other's place
    codes, scales = clean(qx)
    if codes.shape[0] > ONE_TILE:
        codes = codes.clone()
        codes[[ONE_TILE + 2, ONE_TILE + 3]] = codes[[ONE_TILE + 3, ONE_TILE + 2]]
        planted.append(int(codes.shape[0]))
    return codes, scales


def turned(qx):  # the last row of the operand, in its last token tile: the sign of every code turned
    codes, scales = clean(qx)
    if codes.shape[0] > ONE_TILE:
        codes = codes.clone()
        codes[-1] ^= 0x88
        planted.append(int(codes.shape[0]))
    return codes, scales


def read(shown):
    lines = shown.splitlines()
    gate_up = [line for line in lines if line.split()[:1] == ["mlp.gate_up"] and "[band: " in line]
    named = {{line[2:20].strip(): line for line in lines if line.startswith("  ") and not line.startswith("    ")}}
    return len(gate_up) == 1 and gate_up[0].endswith("  PASS"), all(named.get(name, "").endswith("    PASS") for name in SEVEN)


seen = {{}}
for name, fault in (({nothing!r}, clean), ({exchanged!r}, exchanged), ({turned!r}, turned)):
    del planted[:]
    adapter._operand = staticmethod(fault)
    try:
        against = tie_out.prompt_checks(session, plain, [[one[:TOKENS] for one in drawn]])
    finally:
        adapter._operand = staticmethod(clean)
    shown = against.text()
    holds, seven = read(shown)
    say(f"[mlp] planted ({{name}}): begin")
    say(shown if fault is clean else shown.replace("FAIL", RED))
    say(f"[mlp] planted ({{name}}): end")
    seen[name] = (bool(against.ok), holds, seven, len(planted))
    say(
        f"[mlp] planted ({{name}}): the checks hold: {{bool(against.ok)}}; the line of the gate / up holds: {{holds}}; the seven lines of the held "
        f"pass hold: {{seven}}; calls with the fault: {{len(planted)}}"
    )
control = seen.pop({nothing!r})
passed = control == (True, True, True, 0) and all(not ok and not holds and seven and count > 0 for ok, holds, seven, count in seen.values())
say("[mlp] PASS" if passed else "[mlp] FAIL the control did not hold, or a planted fault was not seen")
raise SystemExit(0 if passed else 1)
"""

#: the down multiply right behind the gate / up entry, as a pass launches the two, against the same pair with the device idle in between
ORDER_PROGRAM = HEAD_OF_A_PROGRAM + """
from model_samples.weights import TiledBlockScaledTensor, quantize_nvfp4

ROWS, REPEATS = {rows!r}, {repeats}
session = model_samples.Session(model, text, prefill="prompt-pass", stack="native", sequences=SEQUENCES, device="cuda:0", capacity=max(ROWS) + 2)
try:
    say(session.plan_table())
    of_pass = session.pass_plan(session.pass_chunk)
except NotImplementedError as error:
    say(f"[mlp] SKIP {{error}}")
    raise SystemExit(0)
{row_or_skip}
say(f"[mlp] {{model_samples.check_environment().header()}}")
session.load()
layer = session.weights.layers[0]
generator = torch.Generator().manual_seed(0)
held = []
for rows in ROWS:
    plan = session.pass_plan(rows)  # resolved behind the load: the elements of its calls' scales are made here, as for a pass of this size
    gate_up, down = plan["mlp.gate_up"], plan["mlp.down"]
    served = "; ".join(f"{{block}} = {{plan.rows[block].key}} [{{plan.rows[block].serves}}]" for block in ("mlp.gate_up", "mlp.down"))
    say(f"[mlp] order {{rows}} rows: {{served}}")
    # a 4-bit operand under the static scale of the norm in front of the MLP, its block scales row by row
    scale = float(layer.mlp_quant.scale)
    qx = quantize_nvfp4((torch.randn((rows, model.geometry.hidden), generator=generator) * (64.0 * scale)).to("cuda:0"), scale)
    clean = gate_up._outputs

    def marked(count, device):  # the entry's output buffers, every byte a marker before the entry writes them: a row read too early is seen
        out, scales = clean(count, device)
        return out.fill_(0x77), scales.fill_(0x7E)

    def pair(idle):
        mid = gate_up(qx, layer.gate_up, layer.down_quant)
        if idle:
            torch.cuda.synchronize()
        return mid, down(mid, layer.down).contiguous().view(torch.int16)  # the bf16 rows by their bits

    gate_up._outputs = marked
    try:
        pair(True)  # the first use of both kernels at this row count
        torch.cuda.synchronize()
        mid, reference = pair(True)  # the pair with the device idle between its two launches
        torch.cuda.synchronize()
        codes, scales = mid.codes.clone(), mid.tiled_scales.clone()
        stable = torch.equal(pair(True)[1], reference)  # a second such pair: the same bytes
        marker = TiledBlockScaledTensor(torch.full_like(codes, 0x77), torch.full_like(scales, 0x7E), mid.scale)
        differs = not torch.equal(down(marker, layer.down).contiguous().view(torch.int16), reference)  # the multiply of the marker alone is another result
        equal = 0
        for _ in range(REPEATS):
            torch.cuda.synchronize()
            again, behind = pair(False)  # as a pass launches them: the multiply right behind the entry
            torch.cuda.synchronize()
            equal += int(torch.equal(behind, reference) and torch.equal(again.codes, codes) and torch.equal(again.tiled_scales, scales))
    finally:
        del gate_up._outputs
    say(
        f"[mlp] order {{rows}} rows: {{equal}} of {{REPEATS}} pairs launched with nothing in between are byte for byte the pair with the device idle "
        f"in between; two idle pairs equal: {{stable}}; the marker changes the result: {{differs}}"
    )
    held.append(equal == REPEATS and stable and differs)
say("[mlp] PASS" if all(held) else "[mlp] FAIL the multiply behind the entry did not hold the bytes of the idle pair")
raise SystemExit(0 if all(held) else 1)
"""

#: the first call of the gate / up entry of a pass behind its first launch, nothing loaded.  Its own head: the session is on the stack
#: ``fe-entries``, which calls no library
FIRST_CALL_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import tie_out
from model_samples.providers import Quant, torch_ref
from model_samples.qwen_dense import QwenDense
from model_samples.weights import Dequantized, TiledBlockScaledTensor, dequantize, quantize_nvfp4, tile_scales

DEVICE, ROWS, BLOCK, KEY, BAND = "cuda:0", {rows}, "mlp.gate_up", {row_key!r}, {band!r}
failed = []


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"  {{name:<44}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


def bits(element):
    return element.cpu().view(torch.int32).reshape(-1).tolist()


model = QwenDense.reduced(layers={layers})
text = model_samples.TextIO.synthetic(model.geometry.vocab)
# a session whose full pass is ROWS rows: the plan of that pass is resolved with the session's own, in front of any load
session = model_samples.Session(model, text, prefill="prompt-pass", stack="fe-entries", sequences=1, device=DEVICE, capacity=ROWS + 16, pass_rows=ROWS)
try:
    say(session.plan_table())
    plan = session.pass_plan(session.pass_chunk)
except NotImplementedError as error:
    say(f"[mlp] SKIP {{error}}")
    raise SystemExit(0)
served = plan.rows[BLOCK]
if served.key != KEY or session.pass_chunk != ROWS:
    declared = next(row for row in model.pass_model().provider_table[BLOCK] if row.key == KEY)
    say(
        f"[mlp] SKIP the gate / up entry of a pass claims {{declared.classes_text()}}: the pass of this run, 1 x {{session.pass_chunk}}, "
        f"is on {{served.key}} (uncovered here, not passing)"
    )
    raise SystemExit(0)
say(f"[mlp] {{model_samples.check_environment().header()}}")
say(f"[mlp] rows 1 x {{ROWS}}: {{BLOCK}} = {{served.key}} [{{served.serves}}]")
made, g = plan[BLOCK], model.geometry

# the operands of the call, made in front of the guard: a merged gate / up weight in the kernel's layout and ROWS rows of a
# 4-bit activation with its block scales in the 128 x 4 layout, as the norm's kernel writes it, under the scales of the
# family's recipe -- none of them 1.0, and the consumer's one whose reciprocal is rounded
unit = 448.0 * 6.0
drawn = torch.Generator(DEVICE).manual_seed(3)
merged = quantize_nvfp4(torch.randn((2 * g.mlp, g.hidden), generator=drawn, device=DEVICE) * g.hidden**-0.5, 6.5 * g.hidden**-0.5 / unit)
stored = made.stored_layout(merged)
weight = Dequantized(None, stored.scale, stored)
activation = quantize_nvfp4(torch.randn((ROWS, g.hidden), generator=drawn, device=DEVICE), 8.0 / unit)
qx = TiledBlockScaledTensor(activation.codes, tile_scales(activation.block_scales), activation.scale)
quant = Quant("nvfp4", 32.0 / unit)
del merged

made.compile(1, ROWS)  # the first launch, as a load makes it: zero operands, both scalars 1.0
made.make_scale_elements(BLOCK, [(qx.scale, stored.scale, quant.scale)])  # ... and the elements of the call's scales, as a load makes them
# the two values the kernel reads, formed on the host in fp32.  Nothing looks their elements up in front of the call: the
# call's own lookups are the first, under the guard, where an element copied over at its first lookup would wait
wanted = (torch_ref.fp32_product(qx.scale, stored.scale), torch_ref.nvfp4_global_scale(quant.scale, "cpu"))
torch.cuda.synchronize()
torch.cuda.set_sync_debug_mode("error")  # from here an operation of PyTorch that waits for the device raises
try:
    out, said = made(qx, weight, quant), ""  # the first call behind that launch: it binds two elements that launch did not have
except RuntimeError as error:
    out, said = None, f"RuntimeError: {{str(error)[:260]}}"
finally:
    torch.cuda.set_sync_debug_mode("default")
said = said or f"scales {{qx.scale:.6g}} x {{stored.scale:.6g}} and 1 / {{quant.scale:.6g}}: nothing waited for the device"
hold(f"{{BLOCK}}, the first call under the guard", out is not None, said)
if out is not None:
    torch.cuda.synchronize()
    # behind the guard: the two elements, looked up here and as they stand behind the call, against the fp32 values formed on the host
    elements = [made.scale_element(value.item(), qx.codes.device) for value in wanted]
    same = [bits(element) == bits(value) for element, value in zip(elements, wanted)]
    whole = all(element.dtype == torch.float32 and tuple(element.shape) == (1,) and element.device == qx.codes.device for element in elements)
    said = f"made before the call; the bits of the fp32 product and of the fp32 reciprocal formed on the host: {{same}}"
    hold(f"{{BLOCK}}, the two elements", whole and all(same), said)
    # ... and its rows against the gate / up step in fp64 with its error bound, in the band of the row
    twin = torch_ref.GateUpFp4Bound(None, None, None, {{}})
    expected = twin(qx, dequantize(stored), quant)
    stats = tie_out.BlockStats(served.band)
    tie_out.BlockTap._judge(stats, out.tensors(), expected.tensors(), [], [], 0, twin)
    hold(f"{{BLOCK}}, against the twin", served.band == BAND and stats.ok and stats.outside == 0 and stats.total_bytes == ROWS * g.mlp, stats.line())
say("[mlp] FAIL" if failed else "[mlp] PASS")
raise SystemExit(1 if failed else 0)
"""


def _run(program, key, what, sequences, **fields):
    area._needs_the_library()
    fields = dict(fields, sequences=sequences, layers=LAYERS, blocks=BLOCKS, row_or_skip=ROW_OR_SKIP, stack="native")
    return area._program(program, "[mlp]", f"model sample qwen_dense prompt pass on the MLP and head rows, {key}, stack native", what, UNOBSERVED, **fields)


def _run_entries(program, key, what, sequences, **fields):
    """As ``_run`` on the stack ``fe-entries``, which calls no library: nothing is asked of one, and the run skips by the row of
    the gate / up entry."""
    fields = dict(fields, sequences=sequences, layers=LAYERS, blocks=BLOCKS, row_or_skip=ENTRY_OR_SKIP, stack="fe-entries")
    return area._program(program, "[mlp]", f"model sample qwen_dense prompt pass on the MLP and head rows, {key}, stack fe-entries", what, **fields)


def _expected(sequences, tokens, stack="native"):
    """Block -> the provider key of its row in a pass of ``sequences`` x ``tokens`` on the stack, as the table of a pass has them."""
    keys = {block: KERNEL[block] for block in BLOCKS}  # the gate / up: the entry at every row count of a pass, above 64 rows on its interim row
    assert sequences * tokens <= PASS_ROWS and stack in ("native", "fe-entries")
    if stack == "fe-entries":  # no library: both of its multiplies are their chains
        keys.update({block: CHAIN[block] for block in ("mlp.down", "output_head")})
    if sequences > 1:
        keys["output_head.quantize"] = CHAIN["output_head.quantize"]  # the entry reads the last row of one sequence
    return keys


def _rows(out, sequences, tokens):
    """Block -> ``(provider key, what the row serves, the tokens per sequence it was planned at)`` as the run names them."""
    line = next(line for line in out.splitlines() if line.startswith(f"[mlp] rows {sequences} x {tokens}: "))
    found = re.findall(r"([a-z_.]+) = (\S+) \[(.*?)\] at (\d+)", line.split(": ", 1)[1])
    return {block: (key, serves, int(at)) for block, key, serves, at in found}


def _planned_rows(out, of):
    """The blocks the plan of a pass serves on a kernel row, as the run read them from that plan before it fed the prompt (its
    ``[mlp] kernel rows of the plan, <of>: N (blocks)`` line): the count a ``blocks of a pass`` line is held to."""
    found = re.search(rf"^\[mlp\] kernel rows of the plan, {re.escape(of)}: (\d+) \((.*)\)$", out, re.MULTILINE)
    assert found, f"the run prints the kernel rows of the plan of its pass ({of})"
    names = found.group(2).split(", ") if found.group(2) else []
    assert int(found.group(1)) == len(names) == len(set(names)), found.group(0)
    return names


def _the_rows_hold(out, sequences, tokens, body, calls=1, stack="native"):
    """The rows of a pass of ``sequences`` x ``tokens`` are the table's, and each kernel row among them has its line under
    ``blocks of a pass``: its calls (``calls`` passes), its band, the cosine beside it -- of the rows of a bf16 output, or
    of the rows the codes of a 4-bit output stand for --, ``PASS``."""
    rows, expected = _rows(out, sequences, tokens), _expected(sequences, tokens, stack)
    assert {block: rows[block][0] for block in BLOCKS} == expected, (sequences, tokens, rows)
    assert rows["mlp.down"][2] == tokens and rows["output_head"][2] == rows["output_head.quantize"][2] == 1, "the head: one row per sequence"
    # the gate / up: the row of the token tile that holds the rows of the pass, and above one token tile the interim row
    served = rows["mlp.gate_up"][1]
    low, high = (int(value.replace(",", "")) for value in re.match(rf"rows ([\d,]+)-([\d,]+) of 2-{PASS_ROWS:,}", served).groups())
    assert low <= sequences * tokens <= high, served
    assert (served == INTERIM) == (sequences * tokens > ENTRY_ROWS) == served.endswith(", one launch"), served
    for block in BLOCKS:
        judged = [line for line in body if line.split()[:1] == [block] and "[band: " in line]
        if expected[block] != KERNEL[block]:
            assert judged == [], f"{block} is on its chain at {sequences} x {tokens}: nothing of it is judged"
            continue
        assert len(judged) == 1 and judged[0].endswith(f"[band: {BAND[block]}]  PASS"), (block, judged)
        assert int(judged[0].split()[1]) == calls * (LAYERS if block.startswith("mlp.") else 1), judged[0]
        # the bar beside the band: of a bf16 output its rows, of 4-bit codes with their block scales the rows those stand for
        held = "a row of a bf16 output" if BAND[block] == "bf16_rounding" else "a dequantised row"
        cosine = re.search(rf"of a pass: the cosine of {held} >= ([0-9.]+) \(gated above 0.999\)", judged[0])
        assert cosine and float(cosine.group(1)) > 0.999, judged[0]
    return ", ".join(f"{block} on {'its kernel row' if expected[block] == KERNEL[block] else 'its chain'}" for block in BLOCKS)


def _a_pass_holds(out, sequences, tokens, stack="native"):
    """What one case of ``PASS_PROGRAM`` shows; -> what the routing record keeps of it."""
    lines = out.splitlines()
    gated = 7 + area._pass_has_the_block(lines)  # with the gated attention block, the ids of the pass as the run makes it are a gated line too
    start = lines.index(f"[mlp] case {sequences} x {tokens} tokens: {gated} lines gated by their bytes or integers")
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[mlp] case end "))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body[1:] if line.startswith("  ") and not line.startswith("    ")}
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    assert all("byte-identical    PASS" in named[name] for name in BYTE_LINES), "the held pass goes on with the chains' bytes behind every kernel row"
    # as many kernel rows inside their bands as the plan of the pass has: these blocks' where the table of a pass names them, and the
    # rows of the other blocks of a pass (the recurrence's)
    planned, expected = _planned_rows(out, f"{sequences} x {tokens}"), _expected(sequences, tokens, stack)
    assert {block for block in BLOCKS if block in planned} == {block for block in BLOCKS if expected[block] == KERNEL[block]}, (planned, expected)
    of_rows = re.match(r"  blocks of a pass  (\d+) of (\d+) kernel rows? of the passes inside their bands ", named["blocks of a pass"])
    assert of_rows and int(of_rows.group(1)) == int(of_rows.group(2)) == len(planned), (named["blocks of a pass"], planned)
    assert named["blocks of a pass"].endswith("    PASS"), named["blocks of a pass"]
    kept = _the_rows_hold(out, sequences, tokens, body, stack=stack)
    assert named["hand-over"].endswith("    PASS"), named["hand-over"]
    kernels = [line for line in body if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert "the records show " not in kernels[0], f"the records of the traced pass were not cut into its calls: {kernels[0]}"
    return f"{sequences} x {tokens}: {kept}; kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}"


def _scratch_rows(out):
    """Adapter -> the row counts of its scratch calls at the first uses of the run."""
    line = next(line for line in out.splitlines() if line.startswith("[mlp] first use, the rows of the library's scratch calls: "))
    rows = {}
    for adapter, count in re.findall(r"\('(\w+)', (\d+)\)", line):
        rows.setdefault(adapter, set()).add(int(count))
    return rows


@pytest.mark.L0
def test_a_prompt_pass_of_one_sequence_runs_its_mlp_and_head_on_the_decode_steps_rows():
    """One sequence: prompts of 2 tokens, the smallest pass, on the first token tile of the gate / up entry; of 64, the last
    row of its widest tile; of 65, one row past it and the first of its interim row, where the entry runs two token
    tiles in one launch and the down multiply reads its operand as at 64; and of 1,024, sixteen token tiles.  The
    quantise entry and the library serve the head at every size, on one row."""
    cases = [2, ENTRY_ROWS, ENTRY_ROWS + 1, 1024]
    out = _run(PASS_PROGRAM, "1 sequence", "run of prompt passes on the MLP and head rows", 1, cases=cases)
    kept = [_a_pass_holds(out, 1, tokens) for tokens in cases]
    assert _scratch_rows(out)["MmFp4HeadBlock"] == {1}, "the first use of the head: at one row per sequence, never at the rows of a pass"
    frost_routing.measured("model sample qwen_dense prompt pass on the MLP and head rows, 1 sequence: the passes", "; ".join(kept))


@pytest.mark.L0
def test_a_prompt_pass_of_four_sequences_runs_its_mlp_and_head_on_the_decode_steps_rows():
    """Four sequences: 16 tokens each are 64 rows, the last of the entry's widest token tile; 17 are 68, on its interim row.
    The head's quantise is its chain -- the last rows of four sequences are a strided view --, and the library's
    multiply reads the chain's codes."""
    cases = [ENTRY_ROWS // 4, ENTRY_ROWS // 4 + 1]
    out = _run(PASS_PROGRAM, "4 sequences", "run of prompt passes on the MLP and head rows", 4, cases=cases)
    kept = [_a_pass_holds(out, 4, tokens) for tokens in cases]
    assert _scratch_rows(out)["MmFp4HeadBlock"] <= {4, 1}, "the first use of the head: at the sequences of the run and at one"
    frost_routing.measured("model sample qwen_dense prompt pass on the MLP and head rows, 4 sequences: the passes", "; ".join(kept))


@pytest.mark.L1
def test_a_prompt_pass_on_the_stack_of_the_entries_runs_its_gate_up_on_the_interim_row():
    """Stack ``fe-entries``, one sequence of 130 tokens: the gate / up on the interim row of its entry -- three token tiles in
    one launch --, behind the norm's kernel, whose codes and block scales it reads as that kernel wrote them, and in
    front of the chain of the down multiply, which reads the entry's.  The stack calls no library: the down multiply
    and the head are their chains, and nothing of them is judged.  The pass goes through ``tie_out.prompt_checks`` as
    on the sample's stack, with one traced pass."""
    out = _run_entries(PASS_PROGRAM, "1 sequence above one token tile", "run of a prompt pass on the interim row of the gate / up", 1, cases=[ABOVE])
    kept = _a_pass_holds(out, 1, ABOVE, stack="fe-entries")
    assert _rows(out, 1, ABOVE)["mlp.gate_up"][1] == INTERIM
    assert "add_norm_quantize" in _planned_rows(out, f"1 x {ABOVE}"), "the norm in front of the MLP on its kernel: the entry reads that kernel's layout"
    assert _scratch_rows(out) == {}, "the stack of the entries calls no library"
    frost_routing.measured("model sample qwen_dense prompt pass on the MLP and head rows, 1 sequence, stack fe-entries: the pass", kept)


@pytest.mark.L0
def test_what_the_mlp_and_head_rows_of_a_pass_decline():
    """On the device: the gate / up entry serves the last row of a token tile, one row more and the last row of a pass; one row
    more than a pass is no row's -- the stack declines it, the entry asked for by its key declines it by the range of
    its rows, and the entry itself states no launch for it; the quantise entry declines two sequences by its row, and
    the last rows of four sequences -- a strided view -- by the entry's own sentence; the library's multiply refuses a
    bf16 operand by name; a pass has 128 sequences at most."""
    out = _run(REJECT_PROGRAM, "what the rows decline", "run of the declines of the MLP and head rows", 1, **_reject_fields())
    lines = out.splitlines()
    declined = {found.group(1): found.group(2) for found in (re.match(r"\[mlp\] declined \((.*?)\): (.*)", line) for line in lines) if found}
    assert len(declined) == 6 and not any(line.startswith("[mlp] NOT declined") for line in lines), declined
    past = f"this run has 1 sequences x {PASS_ROWS + 1} tokens"
    assert f"cudnn.SwigluFp4Decode serves rows 2-8 of 2-{PASS_ROWS:,}; {past}" in declined["gate / up entry at one row past a pass"]
    assert re.search(rf"serves .*; {past}", declined["gate / up of the stack at one row past a pass"])
    assert f"serves at most {PASS_ROWS} rows per call" in declined["gate / up entry asked for the launch of one row past a pass"]
    assert f"[mlp] the full pass of this run, {PASS_ROWS} rows: mlp.gate_up = {KERNEL['mlp.gate_up']} [{INTERIM}]" in lines
    assert any(line.startswith(f"[mlp] the entry's launch at {PASS_ROWS} rows: ((") for line in lines), "the entry states the launch of the longest pass"
    assert "cudnn.RowQuantizeFp4Decode serves rows 1-1,024, sequences 1; this run has 2 sequences" in declined["quantise entry asked for two sequences"]
    assert re.search(r"cudnn\.RowQuantizeFp4Decode declined the operands of this step: .* contiguous", declined["quantise entry handed a strided view"])
    assert "multiplies packed 4-bit codes with their block scales; this block is handed Tensor" in declined["down multiply handed a bf16 operand"]
    assert f"[mlp] selected at {ENTRY_ROWS}, {ENTRY_ROWS} + 1 and {PASS_ROWS} rows: {', '.join([KERNEL['mlp.gate_up']] * 3)}" in lines
    assert f"[mlp] selected for the head's quantise at 1 and 2 sequences: {KERNEL['output_head.quantize']}, {CHAIN['output_head.quantize']}" in lines
    assert "[mlp] the last rows of four sequences: contiguous False, strides (40960, 1)" in lines
    assert "[mlp] tokens per sequence of a pass at 128 and at 129 sequences: 64, 0" in lines
    frost_routing.measured("model sample qwen_dense prompt pass on the MLP and head rows: what the rows decline", "; ".join(sorted(declined)))


def _reject_fields():
    return dict(entry_rows=ENTRY_ROWS, pass_rows=PASS_ROWS, gate_up=KERNEL["mlp.gate_up"], quantise=KERNEL["output_head.quantize"])


NOTHING = "nothing"
EXCHANGED = "two rows of the operand above the first token tile exchanged"
TURNED = "the last row of the operand with every sign turned"
RED = "RED (planted)"  # in the section of a planted fault, in the place of the checks' own FAIL


@pytest.mark.L0
def test_a_fault_planted_above_one_token_tile_turns_the_line_of_the_gate_up_red():
    """A pass of 130 tokens of one sequence, on the interim row of the gate / up entry -- three token tiles in one launch --,
    through ``tie_out.prompt_checks`` three times on one load: with nothing planted, the control, where every line holds
    and the gate / up is inside its band at every call with its cosine; with two rows of the entry's operand above the
    first token tile handed over in each other's place; and with the last row of that operand, in its last token tile,
    with the sign of every code turned.  Each fault fails the checks and turns the line of the gate / up red -- the one
    with the exchanged rows also under the cosine bar --, while the seven lines of the held pass stay green: the pass
    goes on with the chain's bytes behind the row.  So the checks of a pass read the rows of the entry above its first
    token tile, to the last one."""
    fields = dict(tokens=ABOVE, one_tile=ENTRY_ROWS, nothing=NOTHING, exchanged=EXCHANGED, turned=TURNED, red=RED, seven=("parts", "position", *BYTE_LINES))
    out = _run(FAULT_PROGRAM, "a fault planted above one token tile", "run of the planted faults of the gate / up", 1, **fields)
    lines = out.splitlines()
    assert f"[mlp] rows 1 x {ABOVE}: mlp.gate_up = {KERNEL['mlp.gate_up']} [{INTERIM}] at {ABOVE}" in lines
    seen = {}
    for name in (NOTHING, EXCHANGED, TURNED):
        body = lines[lines.index(f"[mlp] planted ({name}): begin") + 1 : lines.index(f"[mlp] planted ({name}): end")]
        named = {line[2:20].strip(): line for line in body if line.startswith("  ") and not line.startswith("    ")}
        for line in ("parts", "position", *BYTE_LINES):
            assert named[line].endswith("    PASS"), (name, named[line])  # the held pass: the chain's bytes behind the row, with a fault in it too
        judged = [line for line in body if line.split()[:1] == ["mlp.gate_up"] and "[band: " in line]
        assert len(judged) == 1 and int(judged[0].split()[1]) == LAYERS and f"[band: {BAND['mlp.gate_up']}]  " in judged[0], (name, judged)
        cosine = re.search(r"of a pass: the cosine of a dequantised row >= (\S+) \(gated above 0.999\)", judged[0])
        assert cosine, judged[0]
        seen[name] = (judged[0].rsplit("]  ", 1)[-1], float(cosine.group(1)), named["blocks of a pass"].rsplit("    ", 1)[-1])
        summary = next(line for line in lines if line.startswith(f"[mlp] planted ({name}): the checks hold: "))
        clean = name == NOTHING
        said = f"the checks hold: {clean}; the line of the gate / up holds: {clean}; the seven lines of the held pass hold: True; calls with the fault: "
        assert said in summary and (int(summary.rsplit(": ", 1)[-1]) == 0) == clean, summary
    assert seen[NOTHING][0] == "PASS" and seen[NOTHING][1] > 0.999 and seen[NOTHING][2] == "PASS", seen
    assert all(seen[name][0] == RED and seen[name][2] == RED for name in (EXCHANGED, TURNED)), seen
    assert not seen[EXCHANGED][1] > 0.999, "two rows in each other's place: under the cosine bar as well as outside the band"
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the MLP and head rows: a fault planted above one token tile",
        "; ".join(f"{name}: the gate / up {verdict}, the cosine of a dequantised row >= {cosine}" for name, (verdict, cosine, _) in seen.items()),
    )


@pytest.mark.L0
def test_the_down_multiply_right_behind_the_gate_up_entry_reads_what_the_entry_wrote():
    """The gate / up entry signals the launch after it before its last output tiles are written, at the rows of a pass as
    in a decode step.  At 65 rows, 1,024 and 8,192 -- the first row of its interim row, sixteen token tiles and the
    longest pass -- the library's down multiply is launched right behind it, as a pass launches the two, twenty times,
    into output buffers of the entry that were filled with a marker first: every time its bytes, and the entry's, are
    those of the same pair with the device idle between the two launches.  The multiply of the marker alone is
    another result, so a row read before the entry wrote it would have shown."""
    rows, repeats = (ENTRY_ROWS + 1, 1024, PASS_ROWS), 20
    out = _run(
        ORDER_PROGRAM, "the launch behind the gate / up entry", "run of the down multiply right behind the gate / up entry", 1, rows=rows, repeats=repeats
    )
    lines = out.splitlines()
    for count in rows:
        served = f"[mlp] order {count} rows: mlp.gate_up = {KERNEL['mlp.gate_up']} [{INTERIM}]; mlp.down = {KERNEL['mlp.down']} ["
        assert any(line.startswith(served) for line in lines), served
        assert (
            f"[mlp] order {count} rows: {repeats} of {repeats} pairs launched with nothing in between are byte for byte the pair with the device idle in "
            f"between; two idle pairs equal: True; the marker changes the result: True"
        ) in lines, count
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the MLP and head rows: the launch behind the gate / up entry",
        f"{repeats} pairs each at {', '.join(f'{count:,}' for count in rows)} rows: the down multiply right behind the entry byte for byte the idle pair",
    )


@pytest.mark.L1
def test_the_longest_prompt_pass_on_the_mlp_and_head_rows_is_held_to_passes_of_1024_rows():
    """One sequence of as many tokens as one pass admits -- 8,192 -- against the same prompt in eight passes of 1,024 rows of a
    second session of the stack on the same load (``tie_out.pass_size_checks``), both sides held: the seven lines byte
    for byte, the gate / up on its interim row and the down multiply at 8,192 rows and at 1,024 inside their bands
    with the cosine beside each, the head on one row.  The pass is then traced on its own.  The first use of the head
    was made at one row."""
    out = _run(
        SIZES_PROGRAM, "the longest pass against smaller passes, 1 sequence", "run of the longest prompt pass against smaller passes", 1, smaller_rows=SMALLER
    )
    lines = out.splitlines()
    full = int(re.search(r"^\[mlp\] the longest pass: (\d+) tokens per sequence, ", out, re.MULTILINE).group(1))
    count = full // SMALLER
    gated = 7 + area._pass_has_the_block(lines)  # with the gated attention block, the ids of the one pass as the run makes it are a gated line too
    assert f"[mlp] sizes 1 x {full} tokens: {gated} lines gated by their bytes or integers" in lines, "both sides held: every line gated"
    start = lines.index(f"[mlp] sizes 1 x {full} tokens: {gated} lines gated by their bytes or integers")
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("[mlp] sizes end "))
    body = lines[start + 1 : end]
    named = {line[2:20].strip(): line for line in body if line.startswith("  ") and not line.startswith("    ")}
    for name in ("parts", "position", *BYTE_LINES):
        assert named[name].endswith("    PASS"), named[name]
    of_sides = [line for line in body if line.startswith("  blocks of a pass  ")]
    assert len(of_sides) == 2 and all(line.endswith("    PASS") for line in of_sides), of_sides
    sides = [re.match(r"  blocks of a pass  (\d+) of (\d+) kernel rows? of the passes of up to ([\d,]+) tokens per sequence ", line) for line in of_sides]
    # as many kernel rows inside their bands as the plan of each side's passes has
    planned = [len(_planned_rows(out, f"passes of up to {size:,} tokens per sequence")) for size in (full, SMALLER)]
    counted = [(int(side.group(1)), int(side.group(2)), side.group(3)) for side in sides if side]
    assert counted == [(planned[0], planned[0], f"{full:,}"), (planned[1], planned[1], f"{SMALLER:,}")], (of_sides, planned)
    assert {block: key for block, (key, _, _) in _rows(out, 1, full).items()} == _expected(1, full)
    down = [line for line in body if line.split()[:1] == ["mlp.down"] and "[band: " in line]
    assert [int(line.split()[1]) for line in down] == [LAYERS, LAYERS * count] and all(line.endswith("[band: bf16_rounding]  PASS") for line in down), down
    assert all(re.search(r"the cosine of a row of a bf16 output >= ([0-9.]+) \(gated above 0.999\)", line) for line in down), down
    # the gate / up of both sides on the entry's interim row: 128 token tiles in one launch, and 16
    assert _rows(out, 1, full)["mlp.gate_up"][1] == INTERIM
    gate_up = [line for line in body if line.split()[:1] == ["mlp.gate_up"] and "[band: " in line]
    assert [int(line.split()[1]) for line in gate_up] == [LAYERS, LAYERS * count] and all(
        line.endswith("[band: swiglu_fp4]  PASS") for line in gate_up
    ), gate_up
    cosines = [re.search(r"of a pass: the cosine of a dequantised row >= ([0-9.]+) \(gated above 0.999\)", line) for line in gate_up]
    assert all(found and float(found.group(1)) > 0.999 for found in cosines), gate_up
    assert named["hand-over"].endswith("    PASS"), named["hand-over"]
    kernels = [line for line in lines if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert (
        _scratch_rows(out)["MmFp4HeadBlock"] == {1} and max(_scratch_rows(out)["MmFp4Block"]) == full
    ), "the down multiply at the rows of the pass, the head at one"
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the MLP and head rows, 1 sequence: the longest pass against smaller passes",
        f"{full:,} tokens against {count} x {SMALLER:,}: the gate / up on its interim row inside swiglu_fp4 and the down multiply inside bf16_rounding at "
        f"both sizes; kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}",
    )


@pytest.mark.L0
def test_the_first_call_of_the_gate_up_entry_behind_its_first_launch_waits_for_nothing():
    """Stack ``fe-entries``, nothing loaded.  The first launch of the gate / up entry of a pass (``compile``) has zero operands
    and both scalars at 1.0; the first call behind it brings the scales of its operands and of its consumer, which that
    launch did not have.  Their two elements were made in front of the call, as a load makes them
    (``make_scale_elements``), and nothing looks one up before the call does: an element that its first lookup copied
    over would wait there.  Under PyTorch's guard against synchronising operations the call returns: it copies nothing
    over from the host and waits for nothing.  Behind the guard each element is found under the fp32 value formed on
    the host, and the two are held to the fp32 product and the fp32 reciprocal formed there, bit for bit, and the
    rows of the call to the gate / up step in fp64 with its error bound, in the band of the row.
    What a call launches is not read here: that a call makes no element is held on the host, by the objects the entry
    is handed and every tensor operation of the call (``test/python/misc/test_model_samples_census.py``).  Here at 64
    rows, the last row of the step's rows."""
    _the_first_call_waits_for_nothing(ENTRY_ROWS, f"rows {ENTRY_ROWS // 2 + 1}-{ENTRY_ROWS} of 2-{PASS_ROWS:,}", "")


@pytest.mark.L0
def test_the_first_call_of_the_gate_up_entry_on_its_interim_row_waits_for_nothing():
    """The same call on the interim row: a pass of 192 rows, three token tiles of the entry in one launch.  The entry of
    the interim row is the entry of the step's 64-row form, and a call on it binds the same two elements, made in
    front of the call in the same way, under the same guard: it copies nothing over from the host and waits for
    nothing, the elements are the fp32 values formed on the host bit for bit, and its 192 rows are in the band of the
    row against the gate / up step in fp64."""
    _the_first_call_waits_for_nothing(3 * ENTRY_ROWS, INTERIM, ", on the interim row")


def _the_first_call_waits_for_nothing(rows, serves, where):
    """One run of ``FIRST_CALL_PROGRAM`` at ``rows`` rows, on the row of the gate / up entry that serves ``serves``."""
    key = f"model sample qwen_dense prompt pass, the first call of the gate / up entry under the guard against synchronising{where}, stack fe-entries"
    fields = dict(rows=rows, layers=LAYERS, row_key=KERNEL["mlp.gate_up"], band=BAND["mlp.gate_up"])
    out = area._program(FIRST_CALL_PROGRAM, "[mlp]", key, "run of the first call of the gate / up entry under the guard", **fields)
    assert f"[mlp] rows 1 x {rows}: mlp.gate_up = {KERNEL['mlp.gate_up']} [{serves}]" in out.splitlines(), "the row the call was made on"
    held = {line[2:46].strip(): line for line in out.splitlines() if line.startswith("  mlp.gate_up, ") and line.endswith(("    PASS", "    FAIL"))}
    assert list(held) == [f"mlp.gate_up, {name}" for name in ("the first call under the guard", "the two elements", "against the twin")], list(held)
    assert all(line.endswith("    PASS") for line in held.values()), held
    assert "made before the call; " in held["mlp.gate_up, the two elements"] and held["mlp.gate_up, against the twin"].endswith(
        "; 0 outside their bounds    PASS"
    )
    frost_routing.measured(key, f"{len(held)} lines PASS: the first call with new scales waits for nothing; its two elements bit for bit; its rows in the band")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_every_gpu_cell_of_this_module_reaches_the_helper_with_a_whole_program_and_skips_where_no_gpu_is(monkeypatch):
    """On the host.  A GPU cell of this module is not collected where no GPU is, so a mistake of the cell's own code in
    front of its program -- a field the shared helper already takes by name, a field its program names and the cell
    does not hand over -- would show on a GPU only.  Here every cell is called as pytest calls it, twice, with the
    check for the library stepped over so that the helper is what decides.  With no GPU each ends in the helper's own
    skip, ``needs a CUDA GPU``, having entered the helper once.  With a GPU claimed and the start of the child process
    held back, each has handed the helper a program that its fields fill completely and that compiles."""
    import inspect
    import sys
    import types

    cells = {
        name: cell
        for name, cell in vars(sys.modules[__name__]).items()
        if name.startswith("test_") and inspect.isfunction(cell) and "cpu_only_test" not in [mark.name for mark in getattr(cell, "pytestmark", [])]
    }
    assert len(cells) >= 5 and not any(inspect.signature(cell).parameters for cell in cells.values()), sorted(cells)

    class Started(Exception):
        """The child process a cell would start: its program."""

    def started(command, **how):
        raise Started(command[-1])

    entered, helper = [], area._program

    def counted(*args, **fields):
        entered.append(args[1:3])
        return helper(*args, **fields)

    def ends(cell):
        """How a call of ``cell`` ends, and how often it entered the helper."""
        del entered[:]
        try:
            cell()
            end = "returned"
        except pytest.skip.Exception as skipped:
            end = f"skip: {skipped.msg}"
        except Started as child:
            try:
                compile(child.args[0], "the program of a cell", "exec")
                end = "a program that compiles"
            except SyntaxError as error:
                end = f"SyntaxError: {error}"
        except Exception as error:  # of the cell's own code, in front of its program
            end = f"{type(error).__name__}: {error}"
        return end, len(entered)

    monkeypatch.setattr(area, "_needs_the_library", lambda: None)
    monkeypatch.setattr(area, "_program", counted)
    monkeypatch.setattr(area, "subprocess", types.SimpleNamespace(run=started, TimeoutExpired=area.subprocess.TimeoutExpired))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert {name: ends(cell) for name, cell in cells.items()} == {name: ("skip: needs a CUDA GPU", 1) for name in cells}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert {name: ends(cell) for name, cell in cells.items()} == {name: ("a program that compiles", 1) for name in cells}
