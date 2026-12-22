# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU cells of the MLP and the head of a prompt pass of the model sample (``samples/models``) on the decode step's kernel
rows, on the sample's stack (``native``): the gate / up entry (``cudnn.SwigluFp4Decode``) at 2 to 64 rows, the library's
4-bit multiply for the down projection at every row count of a pass, the head's quantise entry
(``cudnn.RowQuantizeFp4Decode``) for one sequence and the library's multiply for the head.  The host tests of the rows
are ``test/python/misc/test_model_samples_prompt_mlp_head.py``; here the kernels run.

Every cell is a small program in a fresh interpreter (the helper of ``test_model_sample_qwen_dense``), on seeded weights:

* **accept, one sequence and four** -- prompts around the last row of the gate / up entry.  Each goes through
  ``tie_out.prompt_checks`` against decode steps of the reference stack on the same load: the seven lines of the held
  pass byte for byte (the pass goes on with the chain's own result behind every kernel row), every kernel row of the
  pass inside the band of its row at every call, with the cosine of every row beside it -- of a bf16 output, or of
  the rows the codes of a 4-bit output stand for -- (``blocks of a pass``), the pass as the run makes it against
  the decode steps (``hand-over``) and one traced pass
  whose every call launched what its row declares (``kernels, a pass``).  The run names the row of each block at each
  size, and the cells hold it to the table of a pass: the entry to 64 rows on the row of its token tile and the chain
  above, the down multiply on the library at every size, the quantise entry at one sequence and the chain at four,
  the head on the library fed by either -- and the first use of the head at one row per sequence, never at the rows
  of the pass.
* **the longest pass, at L1** -- one sequence of as many tokens as a pass admits (8,192) against the same prompt in
  passes of 1,024 rows (``tie_out.pass_size_checks``), both sides held, and that pass traced on its own.
* **reject** -- the gate / up entry asked for 65 rows by its key declines by its range, and the stack serves the chain
  there; the quantise entry declines the last rows of several sequences, a strided view, by name, and two sequences
  select the chain; the library's multiply refuses a bf16 operand by name; 129 sequences are no pass.
* **no wait in the first call** -- stack ``fe-entries``, nothing loaded: the first call of the gate / up entry of a pass
  behind its first launch, with scales that launch did not have and whose two elements were made in front of the
  call, as a load makes them, under PyTorch's guard against synchronising operations
  (``set_sync_debug_mode("error")``); behind the guard the two elements are held to the fp32 values formed on the
  host, bit for bit, and the rows of the call to the gate / up step in fp64 in the band of the row.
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
ENTRY_ROWS = 64  # the last row of the gate / up entry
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
# the session of the route on the sample's stack, and one that feeds decode steps on the reference stack, on one load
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
    say(f"[mlp] RAN native stack (kernels not observed: {{unobserved}})")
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


# the gate / up entry: its last row is {entry_rows}; one row more is the chain's, and the entry asked for by its key declines by its range
say(f"[mlp] selected at {entry_rows} and {entry_rows} + 1 rows: {{selected('mlp.gate_up', 1, {entry_rows})}}, {{selected('mlp.gate_up', 1, {entry_rows} + 1)}}")
declines("gate / up entry at one row past its range", NotImplementedError, lambda: selected("mlp.gate_up", 1, {entry_rows} + 1, {gate_up!r}))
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
    fields = dict(fields, sequences=sequences, layers=LAYERS, blocks=BLOCKS, row_or_skip=ROW_OR_SKIP)
    return area._program(program, "[mlp]", f"model sample qwen_dense prompt pass on the MLP and head rows, {key}, stack native", what, UNOBSERVED, **fields)


def _expected(sequences, tokens):
    """Block -> the provider key of its row in a pass of ``sequences`` x ``tokens`` on the sample's stack, as the table of a pass has them."""
    keys = {block: KERNEL[block] for block in BLOCKS}
    if sequences * tokens > ENTRY_ROWS:
        keys["mlp.gate_up"] = CHAIN["mlp.gate_up"]  # above the entry's last row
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


def _the_rows_hold(out, sequences, tokens, body, calls=1):
    """The rows of a pass of ``sequences`` x ``tokens`` are the table's, and each kernel row among them has its line under
    ``blocks of a pass``: its calls (``calls`` passes), its band, the cosine beside it -- of the rows of a bf16 output, or
    of the rows the codes of a 4-bit output stand for --, ``PASS``."""
    rows, expected = _rows(out, sequences, tokens), _expected(sequences, tokens)
    assert {block: rows[block][0] for block in BLOCKS} == expected, (sequences, tokens, rows)
    assert rows["mlp.down"][2] == tokens and rows["output_head"][2] == rows["output_head.quantize"][2] == 1, "the head: one row per sequence"
    if expected["mlp.gate_up"] == KERNEL["mlp.gate_up"]:  # the row of the token tile that holds the rows of the pass
        low, high = (int(value) for value in re.match(r"rows (\d+)-(\d+) of 2-64", rows["mlp.gate_up"][1]).groups())
        assert low <= sequences * tokens <= high, rows["mlp.gate_up"]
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


def _a_pass_holds(out, sequences, tokens):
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
    planned, expected = _planned_rows(out, f"{sequences} x {tokens}"), _expected(sequences, tokens)
    assert {block for block in BLOCKS if block in planned} == {block for block in BLOCKS if expected[block] == KERNEL[block]}, (planned, expected)
    of_rows = re.match(r"  blocks of a pass  (\d+) of (\d+) kernel rows? of the passes inside their bands ", named["blocks of a pass"])
    assert of_rows and int(of_rows.group(1)) == int(of_rows.group(2)) == len(planned), (named["blocks of a pass"], planned)
    assert named["blocks of a pass"].endswith("    PASS"), named["blocks of a pass"]
    kept = _the_rows_hold(out, sequences, tokens, body)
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
    """One sequence: prompts of 2 tokens, the smallest pass, on the first token tile of the gate / up entry; of 64, the entry's
    last row; of 65, one row past it, where the gate / up is its chain and the down multiply reads the chain's operand;
    and of 1,024.  The quantise entry and the library serve the head at every size, on one row."""
    cases = [2, ENTRY_ROWS, ENTRY_ROWS + 1, 1024]
    out = _run(PASS_PROGRAM, "1 sequence", "run of prompt passes on the MLP and head rows", 1, cases=cases)
    kept = [_a_pass_holds(out, 1, tokens) for tokens in cases]
    assert _scratch_rows(out)["MmFp4HeadBlock"] == {1}, "the first use of the head: at one row per sequence, never at the rows of a pass"
    frost_routing.measured("model sample qwen_dense prompt pass on the MLP and head rows, 1 sequence: the passes", "; ".join(kept))


@pytest.mark.L0
def test_a_prompt_pass_of_four_sequences_runs_its_mlp_and_head_on_the_decode_steps_rows():
    """Four sequences: 16 tokens each are 64 rows, the entry's last; 17 are 68, the chain's.  The head's quantise is its chain
    -- the last rows of four sequences are a strided view --, and the library's multiply reads the chain's codes."""
    cases = [ENTRY_ROWS // 4, ENTRY_ROWS // 4 + 1]
    out = _run(PASS_PROGRAM, "4 sequences", "run of prompt passes on the MLP and head rows", 4, cases=cases)
    kept = [_a_pass_holds(out, 4, tokens) for tokens in cases]
    assert _scratch_rows(out)["MmFp4HeadBlock"] <= {4, 1}, "the first use of the head: at the sequences of the run and at one"
    frost_routing.measured("model sample qwen_dense prompt pass on the MLP and head rows, 4 sequences: the passes", "; ".join(kept))


@pytest.mark.L0
def test_what_the_mlp_and_head_rows_of_a_pass_decline():
    """On the device: the gate / up entry asked by its key for one row past its range declines by that range, and the stack
    serves the chain there; the quantise entry declines two sequences by its row, and the last rows of four sequences --
    a strided view -- by the entry's own sentence; the library's multiply refuses a bf16 operand by name; a pass has
    128 sequences at most."""
    out = _run(REJECT_PROGRAM, "what the rows decline", "run of the declines of the MLP and head rows", 1, **_reject_fields())
    lines = out.splitlines()
    declined = {found.group(1): found.group(2) for found in (re.match(r"\[mlp\] declined \((.*?)\): (.*)", line) for line in lines) if found}
    assert len(declined) == 4 and not any(line.startswith("[mlp] NOT declined") for line in lines), declined
    assert "cudnn.SwigluFp4Decode serves rows 2-8 of 2-64; this run has 1 sequences x 65 tokens" in declined["gate / up entry at one row past its range"]
    assert "cudnn.RowQuantizeFp4Decode serves rows 1-1,024, sequences 1; this run has 2 sequences" in declined["quantise entry asked for two sequences"]
    assert re.search(r"cudnn\.RowQuantizeFp4Decode declined the operands of this step: .* contiguous", declined["quantise entry handed a strided view"])
    assert "multiplies packed 4-bit codes with their block scales; this block is handed Tensor" in declined["down multiply handed a bf16 operand"]
    assert f"[mlp] selected at {ENTRY_ROWS} and {ENTRY_ROWS} + 1 rows: {KERNEL['mlp.gate_up']}, {CHAIN['mlp.gate_up']}" in lines
    assert f"[mlp] selected for the head's quantise at 1 and 2 sequences: {KERNEL['output_head.quantize']}, {CHAIN['output_head.quantize']}" in lines
    assert "[mlp] the last rows of four sequences: contiguous False, strides (40960, 1)" in lines
    assert "[mlp] tokens per sequence of a pass at 128 and at 129 sequences: 64, 0" in lines
    frost_routing.measured("model sample qwen_dense prompt pass on the MLP and head rows: what the rows decline", "; ".join(sorted(declined)))


def _reject_fields():
    return dict(entry_rows=ENTRY_ROWS, gate_up=KERNEL["mlp.gate_up"], quantise=KERNEL["output_head.quantize"])


@pytest.mark.L1
def test_the_longest_prompt_pass_on_the_mlp_and_head_rows_is_held_to_passes_of_1024_rows():
    """One sequence of as many tokens as one pass admits -- 8,192 -- against the same prompt in eight passes of 1,024 rows of a
    second session of the stack on the same load (``tie_out.pass_size_checks``), both sides held: the seven lines byte
    for byte, the down multiply at 8,192 rows and at 1,024 inside its band with the cosine beside it, the head on one
    row.  The pass is then traced on its own.  The first use of the head was made at one row."""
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
    assert named["hand-over"].endswith("    PASS"), named["hand-over"]
    kernels = [line for line in lines if line.startswith("  kernels, a pass   ")]
    assert len(kernels) == 1 and kernels[0].endswith(("    PASS", "    NOT OBSERVED")), kernels
    assert (
        _scratch_rows(out)["MmFp4HeadBlock"] == {1} and max(_scratch_rows(out)["MmFp4Block"]) == full
    ), "the down multiply at the rows of the pass, the head at one"
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the MLP and head rows, 1 sequence: the longest pass against smaller passes",
        f"{full:,} tokens against {count} x {SMALLER:,}: the down multiply inside bf16_rounding at both sizes; kernels of a pass {kernels[0].rsplit('    ', 1)[-1]}",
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
    is handed and every tensor operation of the call (``test/python/misc/test_model_samples_census.py``)."""
    key = "model sample qwen_dense prompt pass, the first call of the gate / up entry under the guard against synchronising, stack fe-entries"
    fields = dict(rows=ENTRY_ROWS, layers=LAYERS, row_key=KERNEL["mlp.gate_up"], band=BAND["mlp.gate_up"])
    out = area._program(FIRST_CALL_PROGRAM, "[mlp]", key, "run of the first call of the gate / up entry under the guard", **fields)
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
