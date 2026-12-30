# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU smoke of the dense Qwen model sample (``samples/models/run.py``): the program is loaded by path and its
``main()`` is called -- the reduced seeded model, 1 and 4 sequences, the sample's own checks against its
fp64-accumulated reference (replay, every provider block teacher-forced, the greedy tokens, each sequence alone against the
same sequence in the batch).  The run must print ``[00] PASS`` and the environment line; on a GPU, a library version or a
free-memory budget the sample does not serve it prints ``[00] SKIP <requirement>`` and the cell is reported as skipped with
that sentence -- unless a check failed before it: a skip never covers a failure.

The sample's stack is ``native``, the default of a run that names none: its step is recorded once and replayed.  That
stack calls a library, so the cell of the default run runs where the library is installed and is skipped elsewhere --
uncovered, not passing.  Every other stack is one for functional validation and is run here by its name (``--stack
fe-cublas``, ``--stack fe-entries``): the in-process cell of this module is the run on ``fe-cublas``.  One cell holds what
a default run does where a package of the stack is missing, without uninstalling anything: one ``[NN] ERROR`` line that
names the package, exit code 1, nothing loaded.  Every line of the run is read from
standard error, and standard output must stay empty: it is kept for generated text, which a seeded run does not have.
Each sequence count also reports its
traced pass (GPU busy, idle and launches per step from kernel activity records, or the reason there are none) and the
bytes of a step.  The performance mode of the same seeded model (``--perf``) runs on both stacks in a fresh interpreter:
its verdict, its report in the reduced-model form and its report file are held, none of its times.  The
verdict line, the stack, the versions and the wall time are recorded through ``frost_routing.measured``, so the result -- or
the skip -- reaches the job log of a passing run.  L0 runs the two-layer model (one linear-attention + one attention layer), L1
the four-layer one (three + one), and a run of 85 sequences of the two-layer model, whose peak of allocated memory is held to the memory
sentence and to the count behind it.

The ``fe-entries`` cell runs the same default run on the stack ``fe-entries``: every cuDNN Frontend row of the stack ``native``
(the fused linear-attention step in its wait + release form; on compute capability 10.x the attention gate + quantise
entry, the add + RMSNorm + quantise entry in the form of each call site, the fused 4-bit gate / up entry and the attention
preparation entry, which writes a paged attention cache, each judged against its twin) with every other block on its
fallback row -- no package beyond cuDNN Frontend and PyTorch.
That stack always checks its kernels: the profiler's record of every launch of the traced steps is held against the plan
and against the entries' own launch facts.
Where the profiler's records cannot be had the sample ends in ``[00] RAN fe-entries stack (kernels not observed: <reason>)``:
the cell then passes on the other checks and the recorded line says that the kernels were not observed -- uncovered
there, not verified.

The ``native`` cell is the default run -- no flag -- on the stack ``native`` itself, which has four rows more: three multiplies of a
library, FlashInfer, on the stored weights, and the attention core on that library's paged decode attention.
FlashInfer is an optional package of that stack alone, so the cell runs where it is installed at a validated version with
its kernel-binary package and is skipped elsewhere -- by this module where the library is absent, by the sample's own
``[00] SKIP`` line where its version is not validated or a kernel binary is not on the machine.  A skipped cell is
uncovered, not passing.  A second cell of that stack sets the library's directory variable to an empty directory: the
run ends in ``[00] SKIP`` before anything is loaded, by one of the sample's own sentences, and neither stream holds a path.

The attention core's cells do not run the sample: a small program in a fresh interpreter takes the block of the stack ``native``
for a step shape and calls it on a paged cache whose every row is drawn, judged in the row's band the way a run judges
a call.  One cell holds five drawn cases at one sequence; one runs the control arms, each of which must fail -- a
masked row let in, the newest row dropped, the last page exchanged with a full one, the scores at the library's default
scale, a twin that reads a value row from the next slot or lets every row of a step attend to all of them -- and the
adapter's own decline of 64-bit tables; one (L1) runs a step shape for each kernel form of the library and records the
kernel's name.

That cell runs the sample in a FRESH INTERPRETER, as a user does.  The kernel check compares the profiler's kernel names
with the symbols the entries state, and the profiler names a kernel wrongly after a kernel module was unloaded in the same
process: a kernel loaded where an unloaded one had been was recorded under the unloaded kernel's name (two raw CUDA
kernels loaded and unloaded in turn: about every second launch; none where every module stayed loaded; PyTorch 2.13.0).
The kernel that runs is the right one; its record's name is not.  A sample process unloads nothing, a test session does:
the cells of this module drop the sample's modules, and with them the entries of the stack that ran before.  Run in this
process after the default cell, the kernel check failed one run in three by the name of the fused step alone.

The verify cells run the step that feeds several tokens per sequence at once (``Session(tokens=T)``, ``Session.verify``): a
plain run does not reach it, so a small program drives the helper layer in a fresh interpreter -- a decode session and a verify
session of the stack ``fe-entries`` on one load of the reduced seeded model; the decode run's token stream through verify
steps that keep every possible number of tokens once, against the decode steps (``tie_out.verify_checks``); then the
verify session's own checks with its kernel check (``tie_out.run_checks``).  The fused verify entry is judged, token by
token, against reference decode steps; its launch against the entry's own facts.  The out-projection of the linear-attention layer is
the FP8 projection entry's in such a step where a row of the stack holds the step's rows (compute capability 10.0: 2 to
16 rows; 10.3 and 10.7: 2 to 32), in the split of that row range, and is judged against the reference multiply under the
name of its call site; the attention layer's out-projection, and both beyond those rows, are the multiply over a copy.

The speculative cells run the program with draft tokens (``--draft-tokens 5``): one request through the prompt's decode
steps and then steps of speculative decoding -- the seeded drafter's passes, one verify step, one host read --, with the
drafted tokens of every step scheduled, held line by line against decode steps of the same tokens and
then by the checks of every run.  The L0 cell is its default run, loaded by path and run in this process, with both
streams held; it launches two forms no other L0 cell launches -- the fused verify step and the fused decode step on token
0 of a state of six tokens per sequence, both in the form of the default stack -- and records what their first launches
took.  The L1 cell is the same run on the stack ``fe-entries`` in a fresh interpreter: its kernel check holds whole steps,
the lookups of the drafter's passes and the verify plan's rows.  On a checked stack, on a device of the classes of their
rows, four blocks of a draft pass are entries of the package -- the attention preparation, which writes a pool of pages of
the drafter's own, the activation quantise, the final norm, the head's quantise -- and on the classes their rows name four
more, which take or form one scale per row -- the norm pair in front of the first multiply, the five multiplies, the
norm + quantise, the gate --, and every such run holds them: the drafter's table names them, the checks judge them on a
line of their own against the drafter's plan on the reference stack, the kernel check holds their launches at the rows
of each call, and the run's last line says what served the passes.  On ``native`` two more are the library's:
the attention core, its paged decode attention over that pool, and the head, its 4-bit multiply on the listed rows; a
cell of 80 new tokens moves them past the pool's first page.  The lookup, the product behind the gate / up multiply
and the token choice of a seeded list are PyTorch's own launches; every other block of a pass is a reference chain.
One more cell does not run the sample: a small program in a fresh interpreter runs the body of one draft pass through
the drafter's plans of ``fe-entries`` on drawn operands, at 1 row and at the rows of a wide pass, and judges each of
those four blocks in the band of its row.
An L1 cell runs the performance mode with draft tokens (``--draft-tokens 5 --perf``) on the sample's stack in a fresh
interpreter: the mode's report in its reduced-model form with its three checks, and its file.  It is L1 because the
mode with draft tokens has been run on compute capability 10.0, 10.3 and 10.7 alone: a default-level cell runs on
every GPU class.

The attention preparation's cell runs 80 plain steps of the stack ``fe-entries`` at two sequences, across the first page
boundary of the attention cache, and holds the pool its entry wrote against a plain cache that the entry's twin fills
from the rows the in-projection handed the entry: read by index arithmetic of its own -- value rows bitwise, key rows
inside the entry's band, every row behind the last position still zero --, the cache's accessors against the same
arithmetic, then the session's own checks over all 80 steps.  Two verify cells run steps of several tokens on that pool:
two sequences of six tokens with a step across the boundary and rejected rows on either side of it, and 16 sequences
of five tokens, 80 rows in one launch.

The paged-cache cell does not run the sample: it holds the two reference chains of an attention layer on the paged attention cache
of a state (``state.PagedKvCache``), without the entry.  A small program in a fresh interpreter runs the two reference chains of an
attention layer on a plain cache and on a paged one at the published widths, across the first page boundary, and holds
the bytes of the two against each other, the pool against index arithmetic of its own, the state's cos / sin table against
the chain's function on the device, and the kernels the chains launch on the pool to their families.  It runs where the
family serves the GPU and on compute capability 8.0, and is skipped by name on any other class; a host case holds that
condition on stated compute capabilities.

The recorded-step cells do not run the sample either: a small program in a fresh interpreter builds two sessions of the stack
``native`` on one load -- one launched from Python, one that records its decode step once and replays it
(``Session(capture=True)``) -- and holds a replayed request to the same request launched from Python: the ids, the
logits byte for byte, the end-state digest, at 1 and at 4 sequences; then that a planted difference is found at its
step, that a replay past the capacity launches nothing, and that a declined recording leaves PyTorch's current stream
where it was.  A second program holds that a replayed step feeds the ids it is handed: the tensor such a step returns,
changed in place and handed back, gives the request launched from Python on the changed ids.  They run where the
library is installed, as the ``native`` cell does.

Two cells hold a prompt that is fed in prompt passes (``Session(prefill="prompt-pass")``), in a fresh interpreter: on the
reference stack two passes of 1,024 rows against the decode steps of their tokens, every line byte for byte on the
device -- the prompt ends in a pass, so the final-norm rows and the first new token are a pass's own -- with the
measured peak of a pass against the allowance of the memory sentence; and on the sample's stack the decode steps
behind such a prompt -- replays of the recorded step -- under the run's own checks.

The cells of a run with draft tokens on that route are at the end, each in a fresh interpreter.  One holds what a prompt
pass leaves on token 0 of a state of several tokens per sequence -- a session built with 1, 3 and 5 draft tokens --
against the same pass on a state of one token per sequence, for a prompt in one pass and in four: the rows of the plans,
then the bytes (the ids, the final-norm rows, what every layer stands on), expected equal because the blocks of a pass
are handed the same operands on either state, then the pass check of every state with each kernel row of a pass inside
its band.  The others run the program (``--prompt-route prompt-pass --draft-tokens 5``): on the reference stack, where
every line of the run's checks, of its pass check and of its draft check is gated byte for byte; on the sample's stack
with the verify step recorded and with every step launched from Python, where the draft check gates its integer lines
and reports the others; a run whose drafter is not called behind a pass, which must end in ``FAIL`` on the drafter's
lines with the pass check passing; a prompt in one pass that is longer than a page of the drafter's cache; and the
performance mode on the route.

A cell that runs the program in this process shares the process with every later cell of its worker.  The sessions
of a run sit in reference cycles, so their weights and states stay allocated behind ``main()`` until the collector
next runs; and a run that raises -- out of memory beside another worker's cell, say -- stays alive in the frames of
its traceback as well, which pytest keeps for its report and behind it until the next test that runs.  Either would
stay on the GPU while later cells are planned against what is free.  Such a cell goes through ``_in_this_process``,
which clears those frames where a failure is raised, collects the cycles on both ways out and hands PyTorch's cached
blocks back to the driver; a host case holds it.

Every line of a run is read from standard error, which is not the sample's alone: a library may print there first, and
behind the run's last line.  A cell that reads the header of a run finds it by the run's tag (``_header``), and
one that reads the line in front of the verdict counts from the verdict (``_in_front_of_the_verdict``); host cases
hold both, and the cells of a run with draft tokens read every run between two lines that are not the sample's.

A program of a cell takes its turn on the GPU where the card cannot hold a program of every pytest process that shares
it (``model_sample_gpu_turn``): the fresh interpreters through ``_gpu_program``, the runs in this process through
``_in_this_process``.  The workers of a parallel run start their programs at the same moment; on a small card the one
that allocates last runs out of memory, which its cell reads as a failed run and which no retry of a test sees.  Where
one process runs, or the card holds a program of each, nothing is taken.  Host cases hold both, between two processes."""

import errno
import gc
import importlib.util
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
import traceback
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from linear_attention.frost import model_sample_gpu_turn as gpu_turn  # noqa: E402

MODELS = Path(__file__).resolve().parents[4] / "samples" / "models"
SCRIPT = MODELS / "run.py"  # the sample's program: a plain run, or -- behind DRAFT -- a run with draft tokens
DRAFT = ["--draft-tokens", "5"]  # what makes a run one with draft tokens: the flag, at the count a step drafts when a client names none


def _loaded(monkeypatch):
    """The sample's program as a module; its ``sys.path`` entry, every ``model_samples`` module and the default it sets for the
    profiler's log level leave with the test."""
    monkeypatch.setenv("KINETO_LOG_LEVEL", os.environ.get("KINETO_LOG_LEVEL", "6"))
    paths = list(sys.path)
    spec = importlib.util.spec_from_file_location("model_sample_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.path[:] = paths
    for name in [n for n in sys.modules if n in ("model_samples", "serving_options", "run_options", "run_report") or n.startswith("model_samples.")]:
        del sys.modules[name]


@pytest.fixture()
def sample(monkeypatch):
    """The sample's program, ``run.py``: its ``main()`` makes a plain run, and behind ``DRAFT`` a run with draft tokens."""
    yield from _loaded(monkeypatch)


FE_CUBLAS = "by provider: cuDNN FE 1 | fallbacks 9 (cuBLAS over copies 4, PyTorch chains 5) | PyTorch 2"
#: with the gate entry, the norm entry, the fused gate / up entry, the attention preparation entry and the entry of the head's
#: quantise (compute capability 10.x) five more blocks are cuDNN Frontend's: four reference chains and one multiply over a copy
#: fewer are fallbacks
FE_ENTRIES = "by provider: cuDNN FE 6 | fallbacks 4 (cuBLAS over copies 3, PyTorch chains 1) | PyTorch 2"
#: the classes the row of the FP8 projection entry names: the classes its form has run on, at both weight shapes and every row count.
#: A list of this module's own, on purpose not read from the row: on a class the row names and this list does not, the cells of
#: the default runs fail at their by-provider line until they have run there and the class is added here
IN_PROJECTION_CLASSES = ((10, 0), (10, 3), (10, 7))
#: on those classes the in-projection is the FP8 projection entry's as well; the out-projection stays a multiply over a copy
FE_ENTRIES_IN_PROJECTION = "by provider: cuDNN FE 7 | fallbacks 4 (cuBLAS over copies 3, PyTorch chains 1) | PyTorch 2"
#: the stack native on compute capability 10.x: the three multiplies and the attention core FlashInfer serves are no fallbacks,
#: and no lane of this repository runs them
NATIVE = "by provider: cuDNN FE 6 | FlashInfer 4 | fallbacks 1 (cuBLAS over copies 1) | PyTorch 2 | unverified in CI: 4"
#: ... and on the classes of the in-projection's row no block of the stack is on a fallback row
NATIVE_ALL_KERNELS = "by provider: cuDNN FE 7 | FlashInfer 4 | PyTorch 2 | unverified in CI: 4"


def _in_projection_class() -> bool:
    """Whether this device is of a class the row of the FP8 projection entry names (``IN_PROJECTION_CLASSES``)."""
    return tuple(torch.cuda.get_device_capability()) in IN_PROJECTION_CLASSES


#: the classes the drafter's four kernel rows of the entries that take or form one scale per row name: on them no block of a
#: draft pass is on a reference chain on ``native``, so a run with draft tokens records its drafter's passes.  A list of this
#: module's own, as the one above: on a class the rows name and this list does not, the cells of the runs with draft tokens
#: fail at what they hold of the drafter until they have run there and the class is added here
DRAFT_ROW_SCALED_CLASSES = ((10, 0), (10, 3), (10, 7))


#: the classes the kernel rows of a prompt pass name (the family's ``PASS_KERNEL_CLASSES``): on them the cell of the passes on a
#: state of several tokens per sequence holds the recurrence and the gated attention block among the kernel rows of its plans and
#: every pass check on its lines of a pass.  A list of this module's own, as the two above; a host cell holds it, and the list
#: of the cell of a pass against smaller passes, to the classes the rows name
PASS_ROW_CLASSES = ((10, 0), (10, 3), (10, 7))


def _row_scaled_class() -> bool:
    """Whether this device is of a class the drafter's four row-scaled kernel rows name (``DRAFT_ROW_SCALED_CLASSES``)."""
    return tuple(torch.cuda.get_device_capability()) in DRAFT_ROW_SCALED_CLASSES


def _drafter_passes_recorded(lines) -> bool:
    """Whether a run with draft tokens recorded its drafter's passes beside its verify step, by its own line behind the
    load -- held to the class: on a class of ``DRAFT_ROW_SCALED_CLASSES`` every block of a draft pass is on a kernel row or is PyTorch's
    own, so a run that recorded its verify step recorded the passes too; on a class where blocks of the drafter run on
    reference chains the same line ends with why it did not.  ``False`` for a run that recorded no step."""
    told = [line for line in lines if line.startswith("[02] verify step recorded: ")]
    if not told:
        return False
    recorded = "; drafter's passes recorded (" in told[0] and "; drafter's passes of a first step recorded (" in told[0]
    assert recorded == _row_scaled_class(), told[0]
    assert recorded or "; the drafter's passes are not recorded: " in told[0], told[0]
    return recorded


#: the line of a plain run that states its check between one sequence alone and the sequence among 4, up to the gates it names
AMONG_FOUR = "  batch invariance  one sequence alone vs among 4 (step t: sequence t mod 4): "
#: the blocks a default run of the two-layer model judges in that check, on every class: the total its line counts
BLOCKS_AMONG_FOUR = 13


def _among_four(out: str):
    """The line of a run that states its check between one sequence alone and the sequence among 4, read as that line and
    never as a word anywhere in the run's output: ``(the gates it names, the blocks it counts, its verdict)``.  The gates
    are the line's own (``<block> equal (gated)``, or the one sentence ``no block is gated on <class>``); the count stands
    with or without the blocks that differ behind it.  None where the run did not print exactly one such line."""
    import re

    lines = [line[len(AMONG_FOUR) :] for line in out.splitlines() if line.startswith(AMONG_FOUR)]
    form = re.fullmatch(r"(.+); \d+ of (\d+) blocks equal(?:; differs: .+)?    (PASS|FAIL|REPORTED)", lines[0]) if len(lines) == 1 else None
    return (form[1].split("; "), int(form[2]), form[3]) if form else None


def _judged_among_four(out: str, block: str) -> bool:
    """Whether the run judged ``block`` between one sequence alone and the sequence among 4, read from the run's line of
    that check as the class of this device has it.
    A named gate, on compute capability 10.0, where the block's own row gates: the line names ``block`` equal.  Nothing
    else of the line stands in for the name -- a run that stops gating the block still counts it among the blocks that
    were equal.
    A reported block, on every other class, where the block's row gates nothing: the line counts every block of the run
    (``BLOCKS_AMONG_FOUR``), ``block`` among them, equal or named behind ``differs:`` -- a printed fact, which fails
    nothing.  What holds the line there is the gate of the class: on a class of the in-projection's row the line names
    that block equal and ends in ``PASS``; on a class on which no row gates it says so and ends in ``REPORTED``."""
    line = _among_four(out)
    if line is None:
        return False
    gates, total, verdict = line
    if tuple(torch.cuda.get_device_capability()) == (10, 0):
        return f"{block} equal (gated)" in gates
    if total != BLOCKS_AMONG_FOUR:
        return False
    if _in_projection_class():
        return "projection.fp8.in equal (gated)" in gates and verdict == "PASS"
    return gates[0].startswith("no block is gated on ") and verdict == "REPORTED"


def _a_run_with(among_four: str, *others: str) -> str:
    """The lines of a run around its line among 4, as a cell is handed them: ``among_four`` is what stands behind
    ``AMONG_FOUR``, ``others`` are further lines of the run."""
    return "\n".join(["  batch invariance  not applicable at 1 sequence", *others, AMONG_FOUR + among_four, "[00] PASS"]) + "\n"


#: a line of another check of a run, which ends in ``REPORTED``: it is not the line among 4
ANOTHER_CHECK = "  tokens            a line of another check of the run    REPORTED"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_gate_that_a_run_stops_naming_is_not_judged_on_compute_capability_10_0(monkeypatch):
    """The named gates, without a GPU: the helper is called on lines in the form the sample prints, with the class of the
    device stated.  On compute capability 10.0 each of the five blocks the ``fe-entries`` cell holds is judged by the gate
    of its own row, by name.  A run that stops gating one of them still counts 13 of 13 blocks equal behind the gates it
    has left and ends in ``PASS``: that count stands in for no name, and neither does a gate quoted on another line of the
    run or the ``REPORTED`` of another check."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 0))
    gates = [
        "add_norm_quantize",
        "projection.fp8.in",
        "linear_attention.step",
        "mlp.gate_up",
        "attention.prepare",
        "attention.gate_quantize",
        "output_head.quantize",
    ]
    held = [name for name in gates if name not in ("projection.fp8.in", "linear_attention.step")]  # the five blocks of the cell

    def line(*dropped):
        return "; ".join(f"{name} equal (gated)" for name in gates if name not in dropped) + "; 13 of 13 blocks equal    PASS"

    assert all(_judged_among_four(_a_run_with(line()), block) for block in held), "a run that names every gate"
    for dropped in held:
        out = _a_run_with(line(dropped))
        assert [block for block in held if not _judged_among_four(out, block)] == [dropped], f"the gate of {dropped} alone is missing"
        quoted = f"    a note of the run that quotes '{dropped} equal (gated)'"
        assert not _judged_among_four(_a_run_with(line(dropped), ANOTHER_CHECK, quoted), dropped), "a gate is read from the line among 4 alone"
    differs = "mlp.gate_up DIFFERS (gated); projection.fp8.in equal (gated); 12 of 13 blocks equal; differs: mlp.gate_up (2 of 8 calls)    FAIL"
    assert not _judged_among_four(_a_run_with(differs), "mlp.gate_up"), "a gate that differs"
    assert not _judged_among_four("  batch invariance  not applicable at 1 sequence\n[00] PASS\n", "mlp.gate_up"), "a run without a line among 4"


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "cc, gate, verdict",
    [
        ((10, 3), "projection.fp8.in equal (gated)", "PASS"),
        ((10, 7), "projection.fp8.in equal (gated)", "PASS"),
        ((10, 1), "no block is gated on cc 10.1", "REPORTED"),
    ],
    ids=["cc10.3", "cc10.7", "no-row-gates"],
)
def test_a_block_whose_row_gates_nothing_on_a_class_may_differ_among_four_there(cc, gate, verdict, monkeypatch):
    """The reported blocks, without a GPU.  On compute capability 10.3 and 10.7 the rows of the five blocks gate nothing
    and the in-projection's row does: the line among 4 names that one gate, counts the 13 blocks of the run and ends in
    ``PASS`` -- also where a block whose row gates nothing differs, which the line names behind ``differs:`` and which
    fails nothing.  On a class on which no row gates the line says so and ends in ``REPORTED``.  What is not judged: a
    line that counts fewer blocks than the run has, one that lacks the gate of the class or its verdict, and a run whose
    only ``REPORTED`` is another check's."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: cc)
    for count in (
        "13 of 13 blocks equal",
        "12 of 13 blocks equal; differs: mlp.gate_up (2 of 8 calls)",
        "11 of 13 blocks equal; differs: mlp.gate_up (2 of 8 calls), attention.prepare (1 of 4 calls)",
    ):
        assert _judged_among_four(_a_run_with(f"{gate}; {count}    {verdict}"), "mlp.gate_up"), count
    not_judged = [f"{gate}; 12 of 12 blocks equal    {verdict}"]  # a block of the run was not judged among 4
    if verdict == "PASS":  # the gate of the class differs, or the run stopped naming it
        not_judged.append("projection.fp8.in DIFFERS (gated); 12 of 13 blocks equal; differs: projection.fp8.in (1 of 8 calls)    FAIL")
        not_judged.append(f"no block is gated on cc {cc[0]}.{cc[1]}; 13 of 13 blocks equal    REPORTED")
    else:  # a gate, on a class this module knows no gate of
        not_judged.append("projection.fp8.in equal (gated); 13 of 13 blocks equal    PASS")
    for among_four in not_judged:
        assert not _judged_among_four(_a_run_with(among_four, ANOTHER_CHECK), "mlp.gate_up"), among_four
    assert not _judged_among_four("  batch invariance  not applicable at 1 sequence\n" + ANOTHER_CHECK + "\n[00] PASS\n", "mlp.gate_up"), "no line among 4"


CHILD_SECONDS = 3600  # the fresh interpreter's deadline: imports, the compiles of both sequence counts and the run, far above what they take


def _gpu_program(program, environment=None):
    """``program`` in a fresh interpreter, the one way the cells of the sample's test modules start one: what
    ``subprocess.run`` returns, both streams read as text, or its ``subprocess.TimeoutExpired`` at ``CHILD_SECONDS``.
    ``environment``: the interpreter's variables, this process's where it is None.

    The interpreter starts inside this process's turn on the GPU (``model_sample_gpu_turn``): on a card that cannot hold
    a program of every pytest process that shares it, it starts when the program of another process has ended.  The
    turn is taken in front of the start, so the deadline counts from the start and never over a wait."""
    with gpu_turn.turn(record=frost_routing.measured):
        return subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=CHILD_SECONDS, env=environment)


def _fresh_interpreter(arguments, tag="[00]", environment=None):
    """The sample's program as a user runs it: in a fresh interpreter, which imports the ``cudnn`` package this process imported.
    Returns ``(exit code, the run's lines, what the run wrote to standard output)``: a sample writes every line of a run
    to standard error and keeps standard output for generated text.  The child arms its own stack dump before the
    parent's deadline; where the deadline passes, the failure carries what the child had printed.  ``environment``:
    variables the child has beside this process's."""
    import cudnn

    package_root = str(Path(cudnn.__file__).resolve().parent.parent)
    child = (
        "import faulthandler, runpy, sys\n"
        f"faulthandler.dump_traceback_later({CHILD_SECONDS - 60}, exit=True)\n"
        f"sys.path.insert(0, {package_root!r})\n"
        "import cudnn\n"
        f"assert cudnn.__file__ == {cudnn.__file__!r}, f'the child imported another cudnn: {{cudnn.__file__}}'\n"
        f"sys.argv = [{str(SCRIPT)!r}, *{list(arguments)!r}]\n"
        f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
    )
    try:
        env = None if environment is None else {**os.environ, **environment}
        done = _gpu_program(child, env)
    except subprocess.TimeoutExpired as late:
        shown = [part.decode(errors="replace") if isinstance(part, bytes) else (part or "") for part in (late.stdout, late.stderr)]
        pytest.fail(f"the sample did not end within {CHILD_SECONDS} s in a fresh interpreter\n--- stdout\n{shown[0][-6000:]}\n--- stderr\n{shown[1][-6000:]}")
    if f"{tag} " not in done.stderr:  # the child never reached the sample's own lines: an import or an environment failure
        pytest.fail(
            f"the sample printed no verdict in a fresh interpreter (exit code {done.returncode})\n--- stdout\n{done.stdout[-3000:]}\n--- stderr\n{done.stderr[-6000:]}"
        )
    return done.returncode, done.stderr, done.stdout


FE_CUBLAS_STACK = ["--stack", "fe-cublas"]  # the functional-validation stack the in-process cells run, by its name


def _job_key(arguments) -> str:
    """The name a run of the program is recorded under in the job log: the program and the arguments of the run."""
    return "model sample qwen_dense run " + (" ".join(arguments) or "(default)")


def _in_this_process(sample, capsys, arguments):
    """``sample.main(arguments)`` in this process -> ``(exit code, the run's lines, what the run wrote to standard output)``.

    A run leaves nothing of itself on the GPU, whether it returns or raises.  The sessions of a run sit in reference
    cycles: when ``main()`` is left, nothing frees their weights and states until the collector next runs, and the cache
    release of a test's teardown does not reach memory that is still allocated.  A run that raises is held a second
    time: its sessions are locals of the frames of its traceback, and pytest keeps that traceback -- for the report,
    and behind it as ``sys.last_traceback`` until the next test that runs.  Either way the memory would stay allocated
    in this worker while later cells are planned against what is free.  So the frames of a failure and of every failure
    it was raised from are cleared where it is raised, the cycles are collected on both ways out, and PyTorch's cached
    blocks go back to the driver; a failure is raised as it was, with its lines.

    The run holds what a program in a fresh interpreter holds, so it takes this process's turn on the GPU as one does
    (``_gpu_program``), and gives it back when its memory is back with the driver."""
    with gpu_turn.turn(record=frost_routing.measured):
        try:
            code = sample.main(arguments)
        except BaseException as failure:
            chain, seen = failure, set()
            while chain is not None and id(chain) not in seen:
                seen.add(id(chain))
                traceback.clear_frames(chain.__traceback__)
                chain = chain.__cause__ or chain.__context__
            raise
        finally:
            gc.collect()  # the sessions of the run, and what the cleared frames held
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                try:
                    torch.cuda.synchronize()  # before the cache is released (test/AGENTS.md, "Memory and parallel workers")
                    torch.cuda.empty_cache()
                except RuntimeError:
                    # a context a failure left unusable is reported by the crash guard of conftest.py: what is raised here is the run's failure
                    pass
    captured = capsys.readouterr()
    return code, captured.err, captured.out  # the run's lines; and standard output, which is for generated text


def _run(sample, capsys, arguments, stack="fe-cublas", by_provider=FE_CUBLAS, unobserved=False):
    """Run the sample's ``main()`` and hold its output; with ``sample`` None, run the program in a fresh interpreter instead.
    ``unobserved`` accepts, beside ``[00] PASS``, the verdict of a run whose kernel check could not look (``RAN <stack> stack
    (kernels not observed: ...)``, exit code 0): the line is recorded as it is, so a CI job without the profiler's records
    shows as such in its log."""
    start = time.perf_counter()
    if sample is None:
        code, out, written = _fresh_interpreter(arguments)
    else:
        code, out, written = _in_this_process(sample, capsys, arguments)
    seconds = time.perf_counter() - start
    # A seeded run has no language: whatever its verdict, standard output stays empty.  A line there -- of the sample, or of
    # a library the stack calls (a kernel build, a log switched to standard output) -- would stand in front of a text that
    # a user pipes into a file.
    assert written == "", f"a seeded run writes nothing to standard output; it holds\n{written[-3000:]}"
    tagged = [line for line in out.splitlines() if line.startswith("[00] ")]
    versions = next((line[5:] for line in tagged if line.startswith("[00] cuDNN Frontend ")), "no environment line")
    device = next((line[5:].split(" | ")[0] for line in tagged if " SMs)" in line), "no device line")
    verdict = tagged[-1] if tagged else "no output"
    frost_routing.measured(_job_key(arguments), f"{verdict}; stack {stack}; {device}; {versions}; {seconds:.0f} s")
    if verdict.startswith("[00] SKIP"):
        assert " FAIL" not in out and "[00] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    held = verdict == "[00] PASS" or (unobserved and verdict.startswith(f"[00] RAN {stack} stack (kernels not observed: "))
    assert code == 0 and held, out[-6000:]
    assert "distribution" in versions and "source hash" in versions, "the environment check ran and its line was printed"
    assert by_provider in out
    first = "recorded step" if "[00] step recorded: " in out else "replay"  # of a replayed run: the replayed steps launched again from Python
    for check in (first, "blocks", "tokens"):  # by its label: a pass with a kernel row has lines of its own (``the prompt's passes``, ``blocks of a pass``)
        ran = [line for line in out.splitlines() if line.startswith(f"  {check:<18}") and not line.startswith(f"  {check:<18}the prompt's passes: ")]
        assert len(ran) == 2, f"the {check} check ran at both sequence counts"
    in_projection_gate = stack != "fe-cublas" and _in_projection_class()  # the row of the FP8 projection entry gates its block on the classes it names
    if in_projection_gate:
        assert "projection.fp8.in equal (gated)" in out, "one sequence alone gives the in-projection the bytes it has among 4: a gate on this class"
    if not in_projection_gate or tuple(torch.cuda.get_device_capability()) == (10, 0):  # the fused step's gate, or a class no row gates
        assert "linear_attention.step equal (gated)" in out or "REPORTED" in out, "batch invariance was checked at 4 sequences"
    assert out.count("\ntraced pass ") == 2 and out.count("\nbytes per step ") == 2, "each count reports its traced pass (or why there is none) and its bytes"
    assert " FAIL" not in out
    # every session says in one line whether its step is recorded or launched from Python, and a validation stack says what it is
    launch = [line for line in out.splitlines() if line.startswith(("[00] step recorded: ", "[00] launched from Python: "))]
    assert len(launch) == 2, launch
    if stack != "native":
        told = f"[00] launched from Python: {stack} is a functional-validation stack, taken by --stack alone -- "
        assert all(line.startswith(told) and line.endswith("; the sample's stack is native") for line in launch), launch
    return out


@pytest.mark.L0
def test_the_run_on_the_fe_cublas_stack_passes_its_own_checks(sample, capsys):
    """``--stack fe-cublas``, a functional-validation stack, loaded by path and run in this process: launched from Python,
    and it says so in one line behind each load."""
    out = _run(sample, capsys, FE_CUBLAS_STACK)
    assert "2 of 64 layers (1 linear-attention + 1 attention)" in out and "21 block calls per step" in out
    assert "| stack fe-cublas\n" in out and "[00] step recorded: " not in out and "\n  recorded step " not in out, "nothing of a recorded step"


@pytest.mark.L0
# the cell with draft tokens carries the word the names of the module's other such cells carry, so one -k word selects them all
@pytest.mark.parametrize("kind", [[], DRAFT], ids=["plain", "speculative"])
def test_a_default_run_without_a_package_of_its_stack_stops_and_names_the_package(kind, monkeypatch, capsys):
    """A run that names no stack is a run of ``native``, and where a package that stack calls is not installed it stops:
    one ``[NN] ERROR`` line that names the package and the command that installs it, exit code 1, before anything is
    built or loaded -- never a ``SKIP``, and never another stack in its place.  The package's absence is stated to the
    adapter (its reader of the distribution's metadata answers "not installed"): nothing is uninstalled.  Then the
    kernel-binary package alone is missing: the same stop, by that package's name.  A functional-validation stack is
    untouched by either (the run on ``fe-entries`` plans to its load).  On a class the library's rows do not claim the
    stack needs no package: skipped by name there."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the library rows of the stack native claim compute capability 10.x: on this class the stack calls no package")
    module = next(_loaded(monkeypatch))
    tag = module.DRAFT_TAG if kind else module.TAG
    from model_samples import Session
    from model_samples.providers import flashinfer_calls

    def no_load(session):
        raise AssertionError("reached a load")

    monkeypatch.setattr(Session, "load", no_load)
    monkeypatch.setattr(flashinfer_calls, "installed", lambda: None)
    code = module.main([*kind])
    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if line.startswith(f"{tag} ")]
    stop = (
        f"{tag} ERROR the stack native cannot run: flashinfer.gemm.bmm_fp8 needs flashinfer-python 0.7.2.post1, which is not installed: "
        "pip install -c samples/models/constraints-native.txt -r samples/models/requirements-flashinfer.txt; "
        "--stack fe-entries runs the cuDNN Frontend rows of this stack without the package"
    )
    frost_routing.measured(f"{_job_key(kind)}, the library not installed", lines[-1])
    assert code == 1 and lines[-1] == stop and captured.out == "", captured.err[-4000:]
    assert sum(" ERROR " in line for line in lines) == 1 and not any(" SKIP " in line or "stage " in line for line in lines), "one message, nothing loaded"
    assert any(line.endswith("| stack native") for line in lines), "the run was the sample's own stack"
    # a functional-validation stack does not call the package: its run plans to its load
    with pytest.raises(AssertionError, match="reached a load"):
        module.main([*kind, "--stack", "fe-entries"])
    capsys.readouterr()
    # the kernel-binary package alone is missing: found where the attention core holds its binaries, before anything is loaded
    monkeypatch.undo()
    module = next(_loaded(monkeypatch))
    from model_samples import Session as Again
    from model_samples.providers import flashinfer_calls as calls

    if calls.installed() not in calls.VALIDATED:
        return  # the library itself is not installed here: the stop above is this installation's own
    monkeypatch.setattr(Again, "load", no_load)
    monkeypatch.setattr(calls, "binaries_package", lambda: (None, False))
    monkeypatch.setattr(calls, "hold_binaries", lambda folder, family, cc, manifest=None: "its manifest is not there")
    monkeypatch.delenv(calls.BINARIES_DIRECTORY, raising=False)
    code = module.main([*kind])
    captured = capsys.readouterr()
    last = [line for line in captured.err.splitlines() if line.startswith(f"{tag} ")][-1]
    frost_routing.measured(f"{_job_key(kind)}, the kernel-binary package not installed", last)
    head = f"{tag} ERROR the stack native cannot run: flashinfer.decode.trtllm_batch_decode_with_kv_cache needs the kernel-binary package flashinfer-cubin "
    assert code == 1 and last.startswith(head) and ", which is not installed: pip install --no-deps --index-url " in last, captured.err[-4000:]


@pytest.mark.L0
def test_default_run_on_the_fe_entries_stack_passes_its_own_checks_and_its_kernel_check(capsys):
    """The cuDNN Frontend rows of the stack ``native``, on real launches: the fused step in its wait + release form and, on
    compute capability 10.x, the gate + quantise entry, the add + RMSNorm + quantise entry (four of its forms on the
    two-layer model, each call served by the instance of its call site) and the fused 4-bit gate / up entry (the kernel
    stated whole, in the token tile of the row count) and the attention preparation entry (on a paged attention cache, the
    kernel stated whole) inside their bands against their twins; on compute capability 10.0, 10.3 and 10.7
    the FP8 projection entry for the in-projections (one instance per weight shape) inside the band of the reference
    multiply, and on every other class that block on its multiply over a copy; the kernel check on every launch of the
    traced steps, and under each kernel table its count of a step.
    Where an entry that multiplies on the stored format serves both sequence counts -- the fused gate / up entry on
    compute capability 10.x, the projection entry on 10.0, 10.3 and 10.7 -- the run holds those weights on their stored format alone, so
    the reference of the checks makes its own bf16 copies: the run says that the stored bytes they are made from are those
    of the load (``stored weights``) and what the copies cost (``on demand``), and PyTorch's peak stays below the memory
    sentence -- one copy at a time, where all of them together are many times that sentence.  On compute capability 12.x
    every weight has its copy and neither line is printed.
    In a fresh interpreter: the kernel check reads kernel names from the profiler, which names them wrongly in a process
    that has unloaded a kernel module (the module docstring)."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    gate = torch.cuda.get_device_capability()[0] == 10  # the gate entry and the norm entry serve compute capability 10.x
    projection = _in_projection_class()  # the classes the row of the FP8 projection entry names
    by_provider = FE_ENTRIES_IN_PROJECTION if projection else (FE_ENTRIES if gate else FE_CUBLAS)
    out = _run(None, capsys, ["--stack", "fe-entries"], "fe-entries", by_provider, unobserved=True)
    assert "2 of 64 layers (1 linear-attention + 1 attention)" in out and "stack fe-entries" in out
    assert "cudnn.GdnDecodeFused [PDL True, PDL_RELEASE True]" in out, "the fused step in the form of the stack's row"
    assert out.count("\nkernels, planned (decided before the load") == 2 and out.count("\n  kernels  ") == 2, "the kernel check ran at both sequence counts"
    counted = [line for line in out.splitlines() if line.startswith("  per step: ") and " exact row" in line]
    assert len(counted) == 2 and counted[0] == counted[1], "the count of a step under the kernel table, the same at both sequence counts"
    if projection:  # every entry row of the stack serves this class: the four blocks a library serves in native are on their fallback rows
        assert counted[0].startswith("  per step: 14 launches on 8 exact rows, checked one by one in the wiring order; the launches of 6 fallback calls ")
    assert "; the library launched " not in out, "no row of this stack is a library's"
    if gate:
        assert "cudnn.AttentionGateQuantDecode [THREADS 256, PDL_RELEASE True]" in out
        assert out.count("[band: gate_fp8]  PASS") == 2, "the gate entry was judged against its twin at both sequence counts"
        assert _judged_among_four(out, "attention.gate_quantize")
        assert "cudnn.AddNormQuantDecode [PDL True, PDL_RELEASE True] + one of 6 forms, by call site" in out, "the norm entry, a form per call site"
        assert out.count("[band: add_norm_quant]  PASS") == 2, "the norm entry was judged against its twin at both sequence counts"
        assert _judged_among_four(out, "add_norm_quantize")
        served = [line for line in out.splitlines() if line.strip().startswith("add_norm_quantize, as the call log of a traced step has it (5 calls): ")]
        assert len(served) == 2 and all(
            line.count(" x cudnn.AddNormQuantDecode #") == 4 for line in served
        ), "five calls of a step on four forms, each from its instance"
        fused = "cudnn.SwigluFp4Decode [TOKEN_TILE 8, PREWAIT_STAGES 2, L2_EVICT_FIRST True, MAX_CLUSTERS 148, PDL True]"
        assert fused in out, "the fused gate / up entry, the kernel stated whole: 1 and 4 rows run the 8-token tile"
        assert out.count("[band: swiglu_fp4]  PASS") == 2, "judged against its twin at both sequence counts"
        assert _judged_among_four(out, "mlp.gate_up")
        assert "cudnn.RowQuantizeFp4Decode [WIDTH 5120, PDL True, PDL_RELEASE True]" in out, "the entry of the head's quantise, its whole config"
        quantised = [line for line in out.splitlines() if line.split()[:1] == ["output_head.quantize"] and "calls" in line and "[band: " in line]
        assert len(quantised) == 2 and all(
            line.endswith("; 0 outside  [band: row_quantize_fp4]  PASS") for line in quantised
        ), "the head's quantise was judged against its twin at both sequence counts"
        assert _judged_among_four(out, "output_head.quantize")
        assert (
            "cudnn.AttentionPrepareDecode [POSITIONS 3d, SECTION (11, 11, 10), PAGE_SIZE 64, POSITION_DTYPE int64, SLOT_DTYPE int64, PDL False, PDL_RELEASE False]"
            in out
        ), "the attention preparation entry, the kernel stated whole"
        prepared = [line for line in out.splitlines() if line.split()[:1] == ["attention.prepare"] and "[band: " in line]
        whole = (
            "0 query and 0 key elements outside their band; gate rows equal; value rows equal; the rest of the pool untouched  [band: attention_prepare]  PASS"
        )
        assert len(prepared) == 2 and all(
            line.endswith(whole) for line in prepared
        ), "judged against its twin, and its pool row by row, at both sequence counts"
        assert _judged_among_four(out, "attention.prepare")
        stated = [line for line in out.splitlines() if line.strip().startswith(f"mlp.gate_up: {fused}, 2 launches per step") and "; the entry states " in line]
        assert len(stated) == 2 and all("block (192, 1, 1), shared memory 231,424 B" in line for line in stated), "one launch per MLP, at both sequence counts"
        # the weights the run keeps on their stored format alone: the gate / up weights, and on 10.0, 10.3 and 10.7 the in-projections too
        kept, count = ("projection.fp8.in, mlp.gate_up", 4) if projection else ("mlp.gate_up", 2)
        made = [line for line in out.splitlines() if line.startswith("  on demand ")]
        assert len(made) == 2 and all(
            f"weights this run keeps on their stored format alone ({kept})" in line for line in made
        ), "no bf16 copy of these weights is held: the reference of the checks made its own, at both sequence counts"
        assert (
            "GiB of it for the checks (the reference's bf16 copy of one weight at a time, where the run keeps none, and what they hold for the sequences "
            "beyond the first of a count)" in out
        ), "and the memory sentence says so, beside what the checks hold for the sequences beyond the first"
        held = [line for line in out.splitlines() if line.startswith("  stored weights ")]
        assert len(held) == 2 and all(
            line.startswith(f"  stored weights    {count} of {count} weights this run keeps on their stored format alone hold the bytes of their load, ")
            and line.endswith("    PASS")
            for line in held
        ), "the copies were made from the bytes of the load: no block wrote into its weight, at both sequence counts"
        # one copy at a time: the copies of a count are tens of GiB in all, and what PyTorch held at its peak is below the sentence
        need = float(out.split("this stack needs about ", 1)[1].split(" GiB", 1)[0])
        peak = float(out.split("GPU memory: PyTorch peak ", 1)[1].split(" GiB allocated", 1)[0])
        assert 0.0 < peak < need, f"PyTorch held {peak} GiB at its peak; the memory sentence states {need} GiB"
    else:
        assert "\n  on demand " not in out and "the reference's bf16 copy of one weight" not in out, "every weight has its bf16 copy: nothing is made on demand"
        assert (
            "GiB of it for the checks (what they hold for the sequences beyond the first of a count)" in out
        ), "the checks' part of the sentence is of the rows alone"
        assert "\n  stored weights " not in out, "and the reference reads the copies of the load: no stored bytes to hold"
        assert "cudnn.SwigluFp4Decode" not in out and "cudnn.AttentionPrepareDecode" not in out, "the rows claim compute capability 10.x only"
        assert "cudnn.RowQuantizeFp4Decode" not in out, "and so does the row of the head's quantise"
        assert any(line.split()[:1] == ["mlp.gate_up"] and line.endswith("fallback: bf16 copy of 4-bit weights") for line in out.splitlines())
    multiply = [line for line in out.splitlines() if line.split()[:1] == ["projection.fp8.in"] and "calls" in line and "[band: " in line]
    assert len(multiply) == 2 and all(line.endswith("[band: bf16_rounding]  PASS") for line in multiply), "the in-projection was judged at both sequence counts"
    if projection:
        form = "[SPLIT_K 1, MMA_M 128, STAGES 8, TMEM_COLS 32, PREWAIT_WEIGHTS True, HOLD_TMEM True, PDL True, PDL_RELEASE True]"
        assert f"cudnn.Fp8ProjectionDecode {form} + one of 2 forms, by call site" in out, "the FP8 projection entry, the kernel stated whole"
        assert "projection.fp8.in equal (gated)" in out or "REPORTED" in out
        served = [line for line in out.splitlines() if line.strip().startswith("projection.fp8.in, as the call log of a traced step has it (2 calls): ")]
        assert len(served) == 2 and all(line.count(" x cudnn.Fp8ProjectionDecode #") == 2 for line in served), "one instance per weight shape"
        stated = [line for line in out.splitlines() if line.strip().startswith("projection.fp8.in at ") and "; the entry states " in line]
        assert len(stated) == 4 and all("block (256, 1, 1), shared memory" in line for line in stated), "both shapes, at both sequence counts"
    else:
        assert "cudnn.Fp8ProjectionDecode" not in out, "the row names compute capability 10.0, 10.3 and 10.7 only"
        assert any(line.split()[:1] == ["projection.fp8.in"] and line.endswith("fallback: bf16 copy of 8-bit weights") for line in out.splitlines())
    observed = [line for line in out.splitlines() if line.startswith("  kernels  ")]
    frost_routing.measured("model sample qwen_dense run --stack fe-entries: the kernel check", "; ".join(line.split("    ")[-1] for line in observed))


@pytest.mark.L0
@pytest.mark.parametrize("stack", ["fe-cublas", "fe-entries", "native"])
def test_the_performance_mode_of_the_seeded_run_reports_and_writes_its_file(stack, tmp_path):
    """``--perf`` on the reduced seeded model, on the two stacks the tests of this repository run, in a fresh interpreter
    (the kernel check reads kernel names from the profiler: the module docstring): the checked request and its reference
    checks, a warm-up request, two timed requests, the traced request and the kernel check on it.  The run ends in ``[00]
    PASS`` -- or, where the profiler's records cannot be had, in ``RAN <stack> stack (kernels not observed: ...)`` --
    prints the report in its reduced-model form (no rate; ``orientation`` with ``reduced model`` among its reasons) on
    standard error, leaves standard output empty and writes the report file.  Where the kernels were observed the file
    holds GPU busy of every traced step and the per-kernel table of real launches: its rows hold every record of a
    step, an exact row the launches the plan has for it, and the rows' mean time per step sums to the mean GPU busy;
    and the step taken apart: one remainder for every timed step at a traced position, whose mean adds up with the
    means of the step, of GPU busy and of the host time, and is labelled an estimate.
    What it observed of its GPU through the driver's tool -- or that it could not -- stands on the ``GPU`` lines and
    among the reasons, whatever a host shows.
    No time of it is held against anything."""
    import json

    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if stack == "native":  # the sample's own stack: its requests are replays of the recorded step, where its library is installed
        _needs_the_library()
    report = tmp_path / "report.json"
    named = [] if stack == "native" else ["--stack", stack]  # the sample's stack is the default; a validation stack is named
    arguments = [*named, "--perf", "--perf-steps", "16", "--perf-requests", "2", "--perf-warmup", "4", "--perf-report", str(report)]
    start = time.perf_counter()
    code, out, written = _fresh_interpreter(arguments)
    tagged = [line for line in out.splitlines() if line.startswith("[00] ")]
    verdict = tagged[-1] if tagged else "no output"
    frost_routing.measured(f"model sample qwen_dense run --stack {stack} --perf", f"{verdict}; {time.perf_counter() - start:.0f} s")
    if verdict.startswith("[00] SKIP"):
        assert " FAIL" not in out and "[00] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    unobserved = verdict.startswith(f"[00] RAN {stack} stack (kernels not observed: ")
    assert code == 0 and (verdict == "[00] PASS" or unobserved) and " FAIL" not in out, out[-8000:]
    assert written == "", f"a seeded run writes nothing to standard output; it holds\n{written[-3000:]}"
    lines = out.splitlines()
    screen = lines[lines.index("cuDNN Frontend model sample: decode performance report") :]
    screen = screen[: next(index for index, line in enumerate(screen) if line.startswith("[00] "))]  # the report and its text out line
    assert max(len(line) for line in screen) <= 110, max(screen, key=len)
    assert any(line.startswith("report file           report.json") for line in screen) and any(line.startswith("text out  ") for line in screen)
    assert screen[1].startswith("record class          orientation, not a number of record: reduced model; ")
    assert "decode rate           not printed for a reduced model" in screen and not any("tokens/s" in line for line in screen)
    assert any(line.startswith("checks      blocks against the reference at positions 0-15, ") and line.endswith(": PASS") for line in screen)
    said = " ".join(line.strip() for line in screen)
    assert "timed requests give the checked request's tokens and state: PASS" in said
    assert ("kernels, traced steps: NOT OBSERVED (" if unobserved else "kernels, traced steps: PASS") in said
    replayed = stack == "native" and _in_projection_class()  # every row a kernel: the step is recorded and replayed
    path = "launch sequence captured" if replayed else "launched from Python, not captured"
    assert f"protocol    warm-up 4 steps | timed 16 steps x 2, end tokens kept out | {path}" in screen
    if replayed:
        assert "the replayed steps are the same steps launched from Python, ids and logits, all " in said and "and leave the same state: PASS" in said
        assert any(line.startswith("[00] step recorded: ") for line in tagged) and not any("launch overhead" in line for line in screen)
        assert any("one replay of " in line and line.strip().endswith("and one host read") for line in screen)
    assert any(line.startswith("[00] performance mode: at most ") for line in tagged), "what the mode will run, before the load"

    def refuse(constant):
        raise AssertionError(f"the report file holds {constant}")

    data = json.loads(report.read_text(encoding="utf-8"), parse_constant=refuse)
    assert data["schema"] == "model-sample-performance/8" and data["record"]["class"] == "orientation" and data["checks"]["last_line"] == verdict
    assert data["protocol"]["stack"] == stack and str(tmp_path) not in report.read_text(encoding="utf-8"), "no path in the file"
    requests = data["raw"]["requests"]
    assert [request["kind"] for request in requests] == ["checked", "warm-up", "timed", "timed", "traced", *(["traced replay"] if replayed else [])]
    assert requests[2]["ids_sha256"] == requests[3]["ids_sha256"] == requests[0]["ids_sha256"], "every timed request: the checked request's ids"
    assert requests[2]["end_state_sha256"] == requests[3]["end_state_sha256"] == requests[0]["end_state_sha256"], "and its end state, byte for byte"
    assert data["protocol"]["profiler_first_started"] == (None if unobserved else "behind the last timed request, in the traced request")
    # the record class: every reason, in the order of the conditions; both stacks have a block on a fallback row
    observed = ["kernels not observed"] if unobserved else []
    fixed = ["reduced model", *([] if replayed else ["fallback rows present", "launched from Python"]), *observed]
    assert data["protocol"]["launch_path"] == ("captured" if replayed else "python") and bool(data["protocol"]["launch_path_reason"]) == (not replayed)
    assert (data["traced"]["replayed"] is not None) == replayed and (data["checks"]["recorded_step"] == "PASS") == replayed
    # what the run observed of its GPU: the reasons behind the fixed ones are those of its two verdicts, which the screen prints
    watched = data["observation"]
    seen, clocks = watched["other_compute_processes"], watched["clocks"]
    others = {"none seen": [], "seen": ["shared GPU"], "not observed": ["other processes not observed"]}[seen["verdict"]]
    assert data["record"]["reasons"] == [*fixed, *others, *clocks["reasons"]] and data["record"]["performance_claim_eligible"] is False
    assert (clocks["verdict"] == "no") == (clocks["reasons"] == ["clocks not observed"]) and (seen["verdict"] == "seen") == bool(seen["seen"])
    assert any("other compute processes: " in line for line in screen) and any(f"clocks observed: {clocks['verdict']} (" in line for line in screen)
    assert "locked" not in " ".join(screen), "the report never prints the word"
    if watched["source"] == "nvidia-smi":  # the driver's tool was found: a reading before the load, before the warm-up request and behind the timed requests
        assert [made["when"] for made in watched["readings"]] == ["before the load", "before the warm-up request", "behind the last timed request"]
        assert [made["kind"] for made in watched["requests"]] == ["warm-up", "timed", "timed", "traced", *(["traced replay"] if replayed else [])]
        child = "a child process that the timing process neither reads nor polls between its start and its stop"
        assert data["protocol"]["in_a_timed_request"]["sampler"] in (child, "none (the sampler could not be started)")
    else:
        assert watched["reason"] and seen["verdict"] == "not observed" and clocks["verdict"] == "no"
        assert data["protocol"]["in_a_timed_request"]["sampler"] == f"none ({watched['reason']})"
    assert all(entry["definition"] and entry["unit"] for entry in data["statistics"].values()), "a definition and a unit beside every statistic"
    memory = data["memory"]  # the peak of the timed part is PyTorch's own, between the settle and the last timed request: inside the process's
    assert (
        0 < memory["peak_reserved_gib"] <= memory["process_peak_reserved_gib"] and memory["weights_gib"] + memory["state_gib"] <= memory["peak_allocated_gib"]
    )
    kernels = data["kernels"]
    if not unobserved:
        assert 1 <= data["traced"]["steps"] <= 16 and requests[4]["ids_sha256"] == requests[0]["ids_sha256"], "the traced request too"
        # the GPU side: GPU busy of every traced step, and the per-kernel table of the launches the kernel check attributed
        busy, rows = data["traced"]["per_step"]["gpu_busy_ms"], data["per_kernel"]["rows"]
        assert len(busy) == data["traced"]["steps"] and min(busy) > 0 and data["statistics"]["gpu_busy"]["value"] == data["traced"]["gpu_busy_ms"] > 0
        assert any(line.startswith("per kernel, per step (reduced model: traced request)") for line in screen) and rows[-1]["label"] == "host read"
        assert sum(row["launches_per_step"] for row in rows) == data["traced"]["records_of_the_sizing_step"], "the rows hold every record of a step"
        exact = [row for row in rows if row["relation"] == "exact"]
        assert exact and all(row["launches_per_step"] == row["planned_launches_per_step"] for row in exact), "as the plan has them"
        assert abs(sum(row["ms_per_step_mean"] for row in rows) - sum(busy) / len(busy)) <= 1e-9 * sum(busy), "the rows partition GPU busy"
        # the step taken apart: a remainder per timed step at a traced position; its mean and the means of the same steps add up
        step, host, overhead = (data["statistics"][key] for key in ("step", "host", "launch_overhead"))
        assert overhead["n"] == step["n"] == host["n"] == 2 * data["traced"]["steps"], "every timed step at a traced position"
        of_gpu = data["statistics"]["gpu_busy"]["mean"]
        assert abs(of_gpu - sum(busy) / len(busy)) <= 1e-9 * of_gpu, "the mean of GPU busy of the traced steps"
        if replayed:  # a replayed step has no launch path from Python to estimate: GPU busy of the replayed traced steps stands in the step line
            again, of_replays = data["traced"]["replayed"], data["statistics"]["gpu_busy_replayed"]
            assert overhead["value"] is None and overhead["reason"].startswith("not formed: a replayed step has no launch path from Python")
            assert 1 <= again["steps"] <= 16 and len(again["per_step"]["gpu_busy_ms"]) == again["steps"] and min(again["per_step"]["gpu_busy_ms"]) > 0
            assert of_replays["value"] == again["gpu_busy_ms"] > 0 and of_replays["n"] == again["steps"] and requests[5]["ids_sha256"] is not None
            assert data["protocol"]["recorded_step"]["block_launches_planned"] == kernels["exact_launches_per_step"]
            # what the recorded step holds beyond the traced step: the fill of the fused step's reader tickets, named and counted
            only, held = data["protocol"]["recorded_step"]["recording_only"], data["protocol"]["recorded_step"]["held"]
            assert only == [{"what": "the fill of the reader tickets of cudnn.GdnDecodeFused", "launches": 1}]
            assert held is None or (held["recording_only"] == 1 and held["launches"] == sum(count for key, count in held.items() if key != "launches"))
            also = "1 launch that only a recording holds: "  # where the installation does not state the recorded sequence
            if held is not None:  # with the step's own tail: the table's launches and this line are the launches of the step line
                more = 1 + held["copies"] + held["updates"]
                also = f"{more} launches that no row here has: 1 that only a recording holds ("
                assert sum(row["launches_per_step"] for row in rows if row["relation"] != "read") + more == held["launches"] == again["launches"]
            assert any(line.startswith("  a replayed step also holds " + also) for line in screen)
        else:
            assert (
                overhead["remainder_ms"] == overhead["mean"] and overhead["label"].startswith("an estimate") and overhead["value"] in (None, overhead["mean"])
            )
            assert abs(step["mean"] - (of_gpu + overhead["remainder_ms"] + host["mean"])) <= 1e-9 * step["mean"], "the terms of the step add up"
        assert 0 < data["traced"]["time_resolution_us"] <= 1 and data["per_kernel"]["us_per_launch_printed"] == (data["traced"]["time_resolution_us"] < 1)
    # the launches of a step as the plan states them: on exact rows, by provider, and the block calls on fallback rows -- an exact
    # row launches once per call, so the two add up to the 20 block calls of a step of the two-layer model that are no host path
    # (the sample's own stack on compute capability 10.0, 10.3 and 10.7 has no block on a fallback row: every call is a launch on an exact row)
    assert kernels["exact_launches_per_step"] == sum(kernels["by_provider"].values()) and bool(kernels["fallback_rows"]) == (not replayed)
    assert kernels["exact_launches_per_step"] + kernels["fallback_calls"] == 20
    if stack == "fe-cublas":
        assert kernels["by_provider"] == {"PyTorch": 1, "cuDNN Frontend": 1}
    elif stack == "native":
        if replayed:
            assert kernels["by_provider"] == {"cuDNN Frontend": 13, "FlashInfer": 6, "PyTorch": 1} and kernels["fallback_calls"] == 0
    elif _in_projection_class():
        assert kernels["by_provider"] == {"cuDNN Frontend": 13, "PyTorch": 1}
    else:  # a row of an entry claims its GPU classes: off compute capability 10.0, 10.3 and 10.7 fewer of the 13 are exact rows
        assert kernels["by_provider"]["PyTorch"] == 1 and 1 <= kernels["by_provider"]["cuDNN Frontend"] < 13 and len(kernels["by_provider"]) == 2
    at = next(index for index, line in enumerate(screen) if line.startswith("kernels     "))
    assert screen[at] == f"kernels     {kernels['exact_launches_per_step']} launches per step on exact rows: " + ", ".join(
        f"{provider} {count}" for provider, count in kernels["by_provider"].items()
    )
    assert screen[at + 1].startswith(f"            {kernels['fallback_calls'] or 'no'} block calls on fallback rows; ")
    assert (
        "scope       the decode loop of one process: no request queue, no scheduler, no network" in screen[2:5]
    ), "behind the record class, however many lines that takes"


@pytest.mark.L0
def test_default_run_on_the_native_stack_with_its_library_rows(capsys):
    """The stack ``native`` with the rows a library serves, on real launches, where FlashInfer is installed: the MLP's down
    multiply and the output head on ``flashinfer.gemm.mm_fp4`` and the out-projections on ``flashinfer.gemm.bmm_fp8``, each
    on the stored weight and each inside the band of the reference multiply at both sequence counts; the attention core
    on the library's paged decode attention, inside the band of its own row at both counts, the cache it reads left as
    it was; the two first uses of the library announced once each while the run is planned; the 4-bit multiply outside
    any tuning context (``TUNED False`` in the call log, or the kernel check fails); every weight of a multiply on its
    stored format alone.  Where the kernels of the traced steps were observed, the line of every row the library serves
    names the kernel the library launched, at both sequence counts.
    Skipped where the library is absent, and by the sample's own line where a kernel binary is."""
    _needs_the_library()
    all_kernels = _in_projection_class()  # compute capability 10.0, 10.3 and 10.7: the in-projection on its entry, and with it every row of the stack
    out = _run(None, capsys, [], "native", NATIVE_ALL_KERNELS if all_kernels else NATIVE, unobserved=True)  # no flag: the sample's stack is the default
    assert (
        "| stack native\n" in out and out.count("[00] planning: first use of FlashInfer ") == 1
    ), "the library's first use is announced once, while the run plans"
    if all_kernels:  # every row of the stack is a kernel here: the step is recorded once per sequence count and replayed
        recorded = [line for line in out.splitlines() if line.startswith("[00] step recorded: ")]
        assert len(recorded) == 2 and all(
            line.endswith("replayed once per token (--no-capture launches every block from Python)") for line in recorded
        ), recorded
        assert all(
            "1 that only a recording holds (the fill of the reader tickets of cudnn.GdnDecodeFused)" in line for line in recorded
        ), "what the fused step's entry initialises inside a recording is named with its count, never left to the token choice"
        fills = [line for line in out.splitlines() if line.strip().startswith("the recorded step: 2 replayed steps launch the ")]
        assert len(fills) == 2 and all(
            "with 1 launch that only a recording holds -- the fill of the reader tickets of cudnn.GdnDecodeFused, in front of linear_attention.step (layer 0) --"
            in line
            and line.endswith("    PASS")
            for line in fills
        ), "and under the kernel check the replayed steps hold it at its place, at both sequence counts"
        assert out.count(" | capture ") == 2, "recording the step is a stage of each load"
        held = [line for line in out.splitlines() if line.startswith("  recorded step ")]
        assert len(held) == 2 and all(
            "launched again from Python from a fresh state: ids and logits byte-identical    PASS" in line for line in held
        ), "the replayed steps were launched again from Python, at both sequence counts"
        tails = [
            line for line in out.splitlines() if "behind the request the ids buffer held the last chosen ids and the position rows stood at position " in line
        ]
        assert len(tails) == 2 and all(line.endswith("    PASS") for line in tails), "the step's own tail was held behind each request"
        assert out.count("one replay of ") == 2 and "\nnote  " not in out, "the step line names the replay; a replayed run prints no note"
    assert out.count("[00] planning: first use of the paged decode attention of FlashInfer ") == 1, "and so is the first use of its attention"
    core = [line for line in out.splitlines() if line.split()[:1] == ["attention.core"] and "calls" in line and "[band: " in line]
    assert len(core) == 2 and all(
        "; 0 outside their bound; " in line and line.endswith("the cache untouched  [band: attention_bf16_weights]  PASS") for line in core
    ), "the attention core was judged in the band of its row at both sequence counts"
    served = "attention.core: flashinfer.decode.trtllm_batch_decode_with_kv_cache [KV_LAYOUT HND], 1 launch per step"
    assert sum(line.strip().startswith(served) for line in out.splitlines()) == 2, "one launch of the library's kernel per step, at both sequence counts"
    for block in ("projection.fp8.out", "mlp.down", "output_head"):
        judged = [line for line in out.splitlines() if line.split()[:1] == [block] and "calls" in line and "[band: " in line]
        assert len(judged) == 2 and all(line.endswith("[band: bf16_rounding]  PASS") for line in judged), f"{block} was judged at both sequence counts"
    quantised = [line for line in out.splitlines() if line.split()[:1] == ["output_head.quantize"] and "calls" in line and "[band: " in line]
    assert len(quantised) == 2 and all(
        line.endswith("; 0 outside  [band: row_quantize_fp4]  PASS") for line in quantised
    ), "the head's quantise, whose codes the library's head multiply reads as they are, was judged at both sequence counts"
    down = [
        line for line in out.splitlines() if line.strip().startswith("mlp.down: flashinfer.gemm.mm_fp4 [BACKEND cute-dsl, TUNED False], 2 launches per step")
    ]
    assert len(down) == 2, "one launch per MLP at both sequence counts, outside any tuning context"
    kept, count = (
        ("projection.fp8.in, projection.fp8.out, mlp.gate_up, mlp.down, output_head", 9)
        if all_kernels
        else ("projection.fp8.out, mlp.gate_up, mlp.down, output_head", 7)
    )
    made = [line for line in out.splitlines() if line.startswith("  on demand ")]
    assert len(made) == 2 and all(
        f"weights this run keeps on their stored format alone ({kept})" in line for line in made
    ), "no bf16 copy of a multiply's weight"
    held = [line for line in out.splitlines() if line.startswith("  stored weights ")]
    assert len(held) == 2 and all(line.startswith(f"  stored weights    {count} of {count} weights") and line.endswith("    PASS") for line in held)
    if all_kernels:  # every row of the stack serves this class: no block call of a step is on a fallback row
        counted = "  per step: 20 launches on 12 exact rows, checked one by one in the wiring order; the launches of 0 fallback calls "
        assert sum(line.startswith(counted) for line in out.splitlines()) == 2, "the count of a step under the kernel table, at both sequence counts"
    observed = [line for line in out.splitlines() if line.startswith("  kernels  ")]
    if len(observed) == 2 and all(line.endswith("    PASS") for line in observed):  # the kernels of the traced steps were observed
        if all_kernels:  # ... and the replayed steps of the traced pass against them
            again = [line for line in out.splitlines() if line.strip().startswith("the recorded step: 2 replayed steps launch the ")]
            assert len(again) == 2 and all(line.endswith("position updates    PASS") for line in again), again
        launched = [line.strip().split(": ", 1)[0] for line in out.splitlines() if "; the library launched " in line]
        rows = ["projection.fp8.out at linear_attention.out", "mlp.down", "attention.core", "projection.fp8.out at full_attention.out", "output_head"]
        assert launched == rows * 2, "the line of every row the library serves names the kernel the library launched, at both sequence counts"
        named = [line for line in out.splitlines() if line.strip().startswith(served) and "; the library launched " in line]
        assert len(named) == 2 and all(line.endswith(" over the traced steps") and " fi_decode_attention by name; " in line for line in named)
    frost_routing.measured("model sample qwen_dense run --stack native: the kernel check", "; ".join(line.split("    ")[-1] for line in observed))


def _needs_the_library():
    """Skips by name where a cell of the library's rows cannot run: no GPU, another class than the rows claim, no library."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the library rows of the stack native claim compute capability 10.x")
    if importlib.util.find_spec("flashinfer") is None:  # looked up, not imported: the package is the child's to import
        pytest.skip("the stack native calls FlashInfer, which is not installed here (samples/models/requirements-flashinfer.txt): uncovered, not passing")


@pytest.mark.L0
def test_the_native_stack_with_an_empty_kernel_binary_directory_is_a_skip_that_names_no_path(tmp_path):
    """``--stack native`` with the library's directory variable naming an empty directory: the run ends in ``[00] SKIP``
    while it is planned, by the sentence of the installation it finds -- with the kernel-binary package installed, that
    the library would read the directory in the place of the package; without it, that the directory does not hold the
    kernel binaries.  Exit code 0, standard output empty, nothing loaded, the directory's path on neither stream, and
    the directory still empty: nothing was fetched into it."""
    _needs_the_library()
    empty = tmp_path / "kernel_binaries"
    empty.mkdir()
    code, out, written = _fresh_interpreter(["--stack", "native"], environment={"FLASHINFER_CUBIN_DIR": str(empty)})
    verdict = [line for line in out.splitlines() if line.startswith("[00] ")][-1]
    frost_routing.measured("model sample qwen_dense run --stack native, an empty kernel-binary directory", verdict)
    if importlib.util.find_spec("flashinfer_cubin") is None:
        sentence = (
            "the directory FLASHINFER_CUBIN_DIR names does not hold the kernel binaries the library's table names for this call's data types, head width, "
            "paging and page on this GPU's class as their manifest lists them ("
        )
    else:
        sentence = "FLASHINFER_CUBIN_DIR is set and the kernel-binary package flashinfer-cubin is installed, "
    assert code == 0 and verdict.startswith("[00] SKIP ") and sentence in verdict, out[-6000:]
    assert written == "" and "\n[00] stage " not in out and "\nchecks" not in out, "nothing was loaded and nothing checked"
    assert str(tmp_path) not in out and list(empty.iterdir()) == [], "no path on either stream, and nothing written into the directory"


RECORDED_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import perf, tie_out
from model_samples.qwen_dense import QwenDense

SEQUENCES, PROMPT, STEPS, PLANTED = {sequences}, 26, 70, 31  # positions 0 to 95: across the first page boundary of the attention cache


def say(text):
    print(text, file=sys.stderr, flush=True)


failed = []


def hold(name, held, text):
    say(f"  {{name:<10}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


model = QwenDense.reduced()
text = model_samples.TextIO.synthetic(model.geometry.vocab)
common = dict(sequences=SEQUENCES, stack="native", device="cuda:0", capacity=PROMPT + STEPS)  # the request fills the state: no position is left
eager = model_samples.Session(model, text, **common)
session = model_samples.Session(model, text, share=eager, capture=True, **common)
try:
    for note in dict.fromkeys(eager.resolve().announcements()):
        say(f"[recorded] planning: {{note}}")
    say(eager.plan_table([session]))
except NotImplementedError as error:
    say(f"[recorded] SKIP {{error}}")
    raise SystemExit(0)
say(f"[recorded] {{model_samples.check_environment().header()}}")
if session.recordable():  # a class on which a block of the stack is on a fallback row: its step is not recorded there
    say(f"[recorded] SKIP the step of the stack native is not recorded on this GPU: {{session.recordable()}}")
    raise SystemExit(0)
eager.load()
session.load()
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (PROMPT,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]


def request(of, between=None, steps=STEPS):
    # a prompt, its first new token and ``steps`` steps, each ended by its host read: (the reads, ids fed, ids chosen, logits, end state)
    of.reset(fresh=False)
    ids = of.prefill(prompts)
    reads = [of.read(ids)]
    for index in range(steps):
        if between is not None:
            between(index)
        ids = of.step(ids)
        reads.append(of.read(ids))
    torch.cuda.synchronize()
    count = of.record.count
    return reads, of.record.inputs[:count].clone(), of.record.outputs[:count].clone(), of.record.logits[:count].clone(), perf.state_digest(of.state)


def equal(a, b):
    return a[0] == b[0] and all(tie_out.bytes_equal(x, y) for x, y in zip(a[1:4], b[1:4])) and a[4] == b[4]


recorded = session.recorded
hold("recorded", session.python_reason == "" and recorded is not None and "capture" in session.stages.seconds, f"the step was recorded by the load ({{session.python_reason or 'a stage of its own'}})")
say(f"[recorded] the sequence holds, as this installation states it: {{recorded.launches}}; its own pool {{recorded.pool_bytes}} bytes")
zero = perf.state_digest(session.state)
session.reset(fresh=True)
before = perf.state_digest(session.state)
session.record_step()
torch.cuda.synchronize()
recorded = session.recorded
hold("nothing", before == zero == perf.state_digest(session.state) and recorded.replays == 0, "recording the step launched nothing: the state holds the bytes it held")
want = request(eager)
again = request(eager)
hold("python", equal(want, again), f"the request launched from Python twice: the ids of {{len(want[0])}} reads, {{want[3].shape[0]}} steps of ids and logits, the end state")
got = [request(session) for _ in range(3)]
steps = want[3].shape[0]
hold("replayed", all(equal(want, each) for each in got) and recorded.replays == 3 * steps, f"three replayed requests against it, {{steps}} steps each: the ids of every read, the ids fed and chosen, the logits byte for byte, the end-state digest")
cursor = recorded.cursor
# the buffer against the ids as the token choice left them: the tensor the state keeps and the record's last row, never a read of the buffer
last = recorded.next_ids.tolist()
hold("tail", cursor.holds() and cursor.position == session.state.position == steps and cursor.ids.tolist() == last == got[-1][2][-1].tolist() and session.state.greedy is recorded.next_ids, f"behind a request the ids buffer holds the last chosen ids and the position rows stand at position {{cursor.position}}")


def planted(index):
    if index == PLANTED - PROMPT:  # in front of the step at position PLANTED: the length the attention reads, one too small from there on
        cursor.lengths.sub_(1)


wrong = request(session, planted)
differs = [step for step in range(steps) if not tie_out.bytes_equal(wrong[3][step], want[3][step])]
hold("planted", differs[:1] == [PLANTED] and wrong[0][: PLANTED - PROMPT + 1] == want[0][: PLANTED - PROMPT + 1], f"a length one too small from position {{PLANTED}} on: the logits differ first at step {{differs[:1]}}, {{len(differs)}} steps differ")
hold("restored", equal(want, request(session)), "the next request, its cursor set from the tables at its first replay, is the request again")
# past the capacity: the step is refused and nothing is launched
ids, replays, position = recorded.next_ids, recorded.replays, session.state.position
try:
    session.step(ids)
    refused = ""
except ValueError as error:
    refused = str(error)
hold("capacity", "positions per sequence" in refused and (recorded.replays, session.state.position) == (replays, position), f"a replay past the capacity is refused and launches nothing ({{refused[:60]}})")
# a pass the installation declines: a block that waits for its stream inside the step.  The CUDA runtime refuses the wait on a
# capturing stream and invalidates the capture, and PyTorch's context then leaves the thread on that stream: the refusal
# behind which the session itself has to put the stream back (a host read is refused by PyTorch, which puts it back)
kind = type(session.plan["token_choice"])
call = kind.__call__


def waits_for_its_stream(self, logits):
    out = call(self, logits)
    torch.cuda.current_stream().synchronize()
    return out


session.reset(fresh=True)
stream = torch.cuda.current_stream()
kind.__call__ = waits_for_its_stream
try:
    reason = session.record_step()
finally:
    kind.__call__ = call
say(f"[recorded] {{reason}}")
declined = reason.startswith("the capture of the step was declined on this installation (") and session.recorded is None
hold("declined", declined and torch.cuda.current_stream() == stream, "a pass the CUDA runtime refuses is declined, no sequence is kept and PyTorch's current stream is the one it was")
hold("from python", equal(want, request(session)) and session.recorded is None, "the session then launches from Python and computes the request")
session.close()
say("[recorded] FAIL" if failed else "[recorded] PASS")
raise SystemExit(1 if failed else 0)
"""


@pytest.mark.L0
@pytest.mark.parametrize("sequences", [1, 4])
def test_a_recorded_request_equals_the_same_request_from_python(sequences):
    """One decode step of the stack ``native`` recorded as a launch sequence and replayed for a request, against the same
    request launched from Python (``Session(capture=True)`` beside a session without it, on one load): the reduced seeded
    model, a prompt of 26 tokens and 70 steps behind it, across the first page boundary of the attention cache, in a
    state of exactly those 96 positions.  A small program in a fresh interpreter holds, at 1 and at 4 sequences:

    * recording the step launches nothing: the state holds the bytes it held;
    * three replayed requests give the ids of every host read, the ids fed to and chosen by every step, the logits of
      every step byte for byte and the end-state digest of the request launched from Python;
    * behind a request the ids buffer holds the last chosen ids and the position rows stand at the last position;
    * a planted difference -- the length the attention reads, one too small from one position on -- moves the logits
      first at that step; the next request is the request again;
    * a replay past the capacity is refused and launches nothing;
    * a pass that waits for its stream inside the step is refused by the CUDA runtime, which leaves the thread on the
      capture stream: it is declined, no sequence is kept, PyTorch's current stream is the one it was, and the session
      computes the request from Python.

    The stack calls a library: skipped where that is absent, by the program's own line where the plan declines the GPU
    or a block of the stack is on a fallback row.  A skipped cell is uncovered, not passing."""
    _needs_the_library()
    key = f"model sample qwen_dense: a recorded decode step against the step launched from Python, {sequences} sequence(s), stack native"
    out = _program(RECORDED_PROGRAM, "[recorded]", key, "run of a recorded step", unobserved="RAN (never printed: ", sequences=sequences)
    lines = out.splitlines()
    for name in ("recorded", "nothing", "python", "replayed", "tail", "planted", "restored", "capacity", "declined", "from python"):
        (line,) = [line for line in lines if line.startswith(f"  {name} ")]
        assert line.endswith("    PASS"), line
    assert "the logits differ first at step [31]" in out and "three replayed requests against it, 96 steps each" in out
    stated = next(line for line in lines if line.startswith("[recorded] the sequence holds, as this installation states it: "))
    frost_routing.measured(key + ": the recorded sequence", stated[len("[recorded] ") :])


SPECULATIVE_RECORDED_PROGRAM = """
import faulthandler, hashlib, sys

faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn

assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch

sys.path.insert(0, {models!r})
import model_samples
from model_samples import loop, perf, sampling, state as states, tie_out
from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

K, PROMPT, STEPS, SHORT = {drafted}, 58, 64, 12  # a prompt of 58 tokens: the steps behind it cross the end of the first page of 64 positions
CHOICE = 2  # the launches of this model's token choice: PyTorch's argmax and the cast of its ids
TAG = "[speculative recorded]"


def say(text):
    print(text, file=sys.stderr, flush=True)


failed = []


def hold(name, held, text):
    say(f"  {{name:<12}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


model = QwenDense.reduced()
vocab = model.geometry.vocab
text, drafter = model_samples.TextIO.synthetic(vocab), QwenDenseDrafter.seeded(model)
schedule = tie_out.kept_schedule(K, STEPS)
schedule[-1] = K  # the request ends on a kept count other than 0: the next request on the state starts behind it
short = schedule[:SHORT]
NEW = 1 + sum(count + 1 for count in schedule) + K + 1
common = dict(sequences=1, stack="native", device="cuda:0", capacity=PROMPT + NEW + K + 2)
plain = model_samples.Session(model, text, **common)  # the token stream the drafted tokens of a scheduled step are cut from
eager = model_samples.Session(model, text, share=plain, draft_tokens=K, drafter=drafter, record_steps=STEPS, **common)
session = model_samples.Session(model, text, share=plain, draft_tokens=K, drafter=drafter, record_steps=STEPS, capture=True, **common)
try:
    for note in dict.fromkeys(note for each in (plain, session) for note in each.resolve().announcements()):
        say(f"{{TAG}} planning: {{note}}")
    say(plain.plan_table([eager, session]))
except NotImplementedError as error:
    say(f"{{TAG}} SKIP {{error}}")
    raise SystemExit(0)
say(f"{{TAG}} {{model_samples.check_environment().header()}}")
if session.recordable() or session.prompt_recordable():  # a class on which a block of the stack is on a fallback row
    say(f"{{TAG}} SKIP the verify step of the stack native is not recorded on this GPU: {{session.recordable() or session.prompt_recordable()}}")
    raise SystemExit(0)
plain.load()
eager.load()
session.load()
prompt = torch.randint(0, vocab, (PROMPT,), generator=torch.Generator().manual_seed(0), dtype=torch.int32)
ids = plain.prefill([prompt])
stream = plain.read(ids)
for _ in range(NEW - 1):
    ids = plain.step(ids)
    stream += plain.read(ids)


def digest(tensors):
    held = hashlib.sha256()
    for tensor in tensors:
        host = tensor.detach().cpu().contiguous()
        held.update(host.view(torch.uint8).numpy().tobytes() if host.numel() else b"")
    return held.hexdigest()


def walk(of, schedule, between=None, reset=True):
    # a prompt and one step of speculative decoding per scheduled count, each ended by its ONE host read; the lines the cell compares
    if reset:
        of.reset(fresh=False)
    passes = []

    def tap(name, index, block, operands):  # the drafter's passes are launched from Python in both arms: their bytes, pass by pass
        out = block(*operands)
        if name == "draft.final_norm":
            passes.append(out[1].clone())
        elif name == "draft.head":
            passes.append(out.clone())
        return out

    of.draft_tap = tap
    try:
        produced = list(of.read(of.prefill([prompt])))
        pairs, counts = [], []
        for index, length in enumerate(schedule):
            if between is not None:
                between(of, index)
            drafts = tie_out.forced_drafts(stream[min(len(produced), len(stream) - K - 1) :], length, K, vocab)
            pair = of.read(of.speculate(torch.tensor([drafts], dtype=torch.int32, device="cuda:0")))
            ((window, greedy),) = pair
            counts.append(sampling.accepted(window, greedy))
            of.accept(counts[-1])
            produced += greedy[: counts[-1] + 1]
            pairs.append(pair)
    finally:
        of.draft_tap = of.tap = None
    torch.cuda.synchronize()
    record, fed, at = of.record, of.prompt_record, of.state
    count, prompts = record.count, fed.count
    return dict(
        pair=pairs,
        kept=counts,
        tokens=produced,
        windows=digest([record.inputs[:count]]),
        ids=digest([record.outputs[:count]]),
        logits=[digest([record.logits[step]]) for step in range(count)],
        proposals=digest([record.proposals[:count]]),
        passes=[digest([each]) for each in passes],
        prompt=digest([fed.outputs[:prompts], fed.logits[:prompts]]),
        state=perf.state_digest(at) + digest([t for layer in at.standing() for t in layer]) + digest([at.hidden]),
        pool=digest(at.draft.tensors()),
    )


def differ(mine, theirs):
    return sorted(name for name in mine if mine[name] != theirs[name])


verify, fed = session.recorded, session.recorded_prompt
hold(
    "recorded",
    session.python_reason == "" == session.prompt_reason and verify is not None and fed is not None and (verify.kind, fed.kind) == ("verify", "prompt"),
    f"the verify step and the prompt's decode step were recorded by the load ({{session.python_reason or session.prompt_reason or 'a stage of its own'}})",
)
say(f"{{TAG}} the verify sequence holds, as this installation states it: {{verify.launches}}; its own pool {{verify.pool_bytes}} bytes")
say(f"{{TAG}} the prompt sequence holds, as this installation states it: {{fed.launches}}; its own pool {{fed.pool_bytes}} bytes")
if verify.launches is not None and fed.launches is not None:
    # the launches behind the token choice are stated by the session; what is left of PyTorch's own launches is the token
    # choice, which no row states: held here to the two launches of this model's (the argmax and the cast of its ids), so
    # that a launch more in a recorded sequence fails -- in one of the two sequences or in both
    chosen = (verify.launches["token_choice"], fed.launches["token_choice"])
    only = (verify.launches["recording_only"], fed.launches["recording_only"])
    hold(
        "census",
        chosen == (CHOICE, CHOICE) and only == (1, 1),
        f"the token choice of the verify sequence and of the prompt sequence is {{chosen}} launches, {{CHOICE}} each, behind the stated copies and "
        f"updates ({{verify.launches['copies']}} + {{verify.launches['updates']}} of the verify step), one fill of reader tickets each",
    )
zero = perf.state_digest(session.state)
session.reset(fresh=True)
before = perf.state_digest(session.state)
session.record_step()
torch.cuda.synchronize()
verify, fed = session.recorded, session.recorded_prompt
hold(
    "nothing",
    before == zero == perf.state_digest(session.state) and (verify.replays, fed.replays) == (0, 0),
    "recording the two steps launched nothing: the state holds the bytes it held",
)
want = walk(eager, schedule)
hold(
    "python",
    differ(want, walk(eager, schedule)) == [] and want["kept"] == schedule,
    f"the request launched from Python twice: {{STEPS}} steps at {{K}} draft tokens, kept counts as scheduled ({{sorted(set(schedule))}}), "
    f"positions {{PROMPT}} to {{eager.state.position}}",
)
got = walk(session, schedule)
session.read_tail()
lines = differ(got, want)
# in front of every other line, the mixed step: the drafter's passes launched from Python on what the replayed verify step left, pass by pass
hold(
    "mixed",
    "passes" not in lines and "proposals" not in lines and "pool" not in lines and session.mixed and len(got["passes"]) == len(want["passes"]) > 0,
    f"the drafter's passes behind replayed verify steps: the final-norm rows and the head's logits of {{len(got['passes'])}} calls byte for byte, "
    "the proposals, the drafter's whole pool",
)
hold("pair", "pair" not in lines and len(session.pairs_read) == STEPS, "the pair as the host read it, both rows, of every step")
hold("kept", "kept" not in lines and "tokens" not in lines, f"the kept counts and the {{len(got['tokens'])}} tokens")
hold(
    "logits",
    "logits" not in lines and "ids" not in lines and "windows" not in lines,
    f"the windows, the chosen ids and the logits of {{STEPS}} steps byte for byte",
)
hold("prompt", "prompt" not in lines and fed.replays == PROMPT, f"the prompt's {{PROMPT}} decode steps, replayed: ids and logits")
hold("state", "state" not in lines, "behind the request: every pool of the state, what it stands on, the last final-norm rows")
hold("replays", (verify.replays, fed.replays) == (STEPS, PROMPT), f"{{verify.replays}} replays of the verify step and {{fed.replays}} of the prompt's step")
parts = session.tail_parts or {{}}
hold(
    "tail",
    session.tail == (True, True, session.state.position) and len(parts) == 5 and all(parts.values()),
    f"behind the request the step's own last launches held: {{parts}}",
)
FIRST = [("verify", 0, "position rows"), ("verify", 0, "window token 0")]
hold("handed", session.handed == FIRST, f"the writer outside the recordings wrote {{session.handed}}")
# a second request on the SAME state behind a reset in place; the first ended keeping K
again = walk(session, schedule)
session.read_tail()
RESET = [("prompt", 0, "position rows"), ("verify", 0, "position rows"), ("verify", 0, "kept count"), ("verify", 0, "window token 0")]
hold(
    "reset",
    differ(again, want) == [] and session.handed == RESET and all(session.tail_parts.values()),
    f"a second request on the same state behind a reset in place: every line again; written {{session.handed}}",
)
want_short = walk(eager, short)


def taps(of, index):  # steps 5 to 8 under a tap, as a check's: launched from Python
    of.tap = (lambda name, layer, block, operands: block(*operands)) if 5 <= index <= 8 else None


kept = {{}}


def moved_back(of, index):  # a snapshot in front of step 4, restored in front of step 9
    if index == 4:
        kept[of] = of.state.snapshot()
    if index == 9:
        of.state.restore(kept[of])


behind = walk(session, short, taps)
handed = [entry for entry in session.handed if entry[1] == 9]
hold(
    "from python",
    differ(behind, walk(eager, short, taps)) == [] and ("verify", 9, "position rows") in handed and ("verify", 9, "window token 0") in handed,
    f"replays behind four steps launched from Python: every line; written in front of step 9 {{handed}}",
)
back = walk(session, short, moved_back)
handed = [entry for entry in session.handed if entry[1] == 9]
hold(
    "restored",
    differ(back, walk(eager, short, moved_back)) == [] and ("verify", 9, "position rows") in handed and ("verify", 9, "window token 0") in handed,
    f"replays behind a restored snapshot: every line; written in front of step 9 {{handed}}",
)

# the planted faults: each is planted in what the recorded pass runs, the steps are recorded again, and its own line fails
Session, Cursor = loop.Session, states.Cursor
advance, select, tail, hand_over, rule = Cursor.advance, Session._select, Session._verify_tail, Session._hand_over, loop.kept_on_device


def always(self):
    self.recorded.cursor.position, self.state.slots.held, self.recorded.chosen = -1, None, False
    hand_over(self)


skipped = []


def skips(self):
    recorded, at = self.recorded, self.state
    if not self.record.count and not skipped and not self.handed and recorded.cursor.position != at.position and at.slots.held == 0:
        return hand_over(self)  # the first step of the first request behind the recording
    if recorded.cursor.position == at.position and recorded.chosen and at.greedy is recorded.next_ids:
        return hand_over(self)
    skipped.append(self.record.count)
    recorded.cursor.position = at.position


def never(window, greedy, sequences, constants):  # the rule's four launches on a compare that never holds: the first row, always
    rows = window.view(sequences, -1)[:, 1:]
    return torch.where(rows != rows, constants[1], constants[0]).amin(dim=1).amin()


def stays(self, cursor, next_ids):  # the select's two launches on the window's own token 0: it stays what it was
    cursor.ids.view(self.sequences, self.tokens)[:, 0].copy_(cursor.ids.index_select(0, self.state.kept_base))


def plant(fault):  # in the launches the step states: a recorded sequence that drops one is refused where it is recorded
    if fault == "kept count constant":
        loop.kept_on_device = never
    elif fault == "verify cursor moved by one":
        Cursor.advance = lambda self, by=None: advance(self, by if by is None else by + 1)
    elif fault == "window token 0 not selected":
        Session._select = stays
    elif fault == "a kept count in one launch":
        loop.kept_on_device = lambda window, greedy, sequences, constants: constants[1] * 0
    elif fault == "the pair written behind the keep":
        Session._verify_tail = lambda self, cursor, next_ids: (self._keep(cursor, next_ids), self._write_pair(cursor.ids, next_ids))
    elif fault == "a hand-over that writes every time":
        Session._hand_over = always
        Cursor.advance = lambda self, by=None: advance(self, by if by is None else by + 1)
    elif fault == "the hand-over skipped":
        Session._hand_over = skips


def unplant():
    Cursor.advance, Session._select, Session._verify_tail, Session._hand_over, loop.kept_on_device = advance, select, tail, hand_over, rule


def faulty(fault, between=None, requests=1):
    plant(fault)
    try:
        session.reset(fresh=True)
        session.record_step()
        for _ in range(requests):
            lines = walk(session, short, between)
        session.read_tail()
        return lines, dict(session.tail_parts or {{}}), list(session.handed)
    finally:
        unplant()


if verify.launches is not None:  # an installation that states its sequences holds each to the launches its step states
    try:
        faulty("a kept count in one launch")
        refused = ""
    except ValueError as error:
        refused = str(error)
    hold(
        "dropped",
        "does not hold the launches of the plan" in refused and session.recorded is None,
        f"a kept count formed in one launch where the step states four is refused where it is recorded ({{refused[:118]}})",
    )
    # ... and one launch MORE, in both recorded sequences, that changes no byte: it is not refused where the steps are
    # recorded -- PyTorch's own launches are counted together -- and is the token choice's count that the line `census` holds
    decode_tail = Session._decode_tail
    Session._verify_tail = lambda self, cursor, next_ids: (tail(self, cursor, next_ids), next_ids.add_(0))
    Session._decode_tail = staticmethod(lambda cursor, next_ids: (decode_tail(cursor, next_ids), next_ids.add_(0)))
    try:
        session.reset(fresh=True)
        session.record_step()
        more = (session.recorded.launches["token_choice"], session.recorded_prompt.launches["token_choice"])
    finally:
        unplant()
        Session._decode_tail = staticmethod(decode_tail)
    hold(
        "surplus",
        more == (CHOICE + 1, CHOICE + 1),
        f"a launch more in the verify sequence and in the prompt sequence is recorded, and counts as a token choice of {{more}} launches where the "
        f"line census holds {{CHOICE}} each",
    )
lines, parts, _ = faulty("kept count constant")
wrong = differ(lines, want_short)
hold("fault: kept count constant", "logits" in wrong, f"a kept count that is constant: these lines differ {{wrong}}")
lines, parts, _ = faulty("verify cursor moved by one")
wrong = differ(lines, want_short)
hold(
    "fault: verify cursor moved by one",
    "logits" in wrong and not parts["position rows"],
    f"the verify cursor moved by one row too many: these lines differ {{wrong}}; behind the request the position rows held {{parts['position rows']}}",
)
lines, parts, _ = faulty("window token 0 not selected")
wrong = differ(lines, want_short)
hold(
    "fault: window token 0 not selected",
    "pair" in wrong and "logits" in wrong and not parts["window token 0"],
    f"a window whose token 0 is not selected: these lines differ {{wrong}}",
)
lines, parts, _ = faulty("the pair written behind the keep")
wrong = differ(lines, want_short)
rows = [pair[0][1] for pair in lines["pair"]] == [pair[0][1] for pair in want_short["pair"]] and [pair[0][0][1:] for pair in lines["pair"]] == [
    pair[0][0][1:] for pair in want_short["pair"]
]
hold(
    "fault: pair written behind the keep",
    wrong == ["pair"] and rows,
    f"the pair written behind the keep: these lines differ {{wrong}} -- the window's token 0 as the host read it, and nothing else",
)
skipped.clear()
lines, parts, _ = faulty("the hand-over skipped", requests=2)
wrong = differ(lines, want_short)
hold(
    "fault: hand-over skipped behind a reset",
    "logits" in wrong and skipped[:1] == [0],
    f"the hand-over skipped behind a reset in place: these lines differ {{wrong}} (skipped in front of step {{skipped}})",
)
skipped.clear()
lines, parts, _ = faulty("the hand-over skipped", taps)
wrong = differ(lines, walk(eager, short, taps))
hold(
    "fault: hand-over skipped behind steps from Python",
    "logits" in wrong and skipped == [9],
    f"the hand-over skipped behind steps launched from Python: these lines differ {{wrong}} (skipped in front of step {{skipped}})",
)
lines, parts, handed = faulty("a hand-over that writes every time")
wrong = differ(lines, want_short)
hold(
    "fault: hand-over that writes every time",
    wrong == [] and len(handed) == 3 * SHORT and handed != FIRST and not parts["position rows"],
    f"a hand-over that writes in front of every replay hides a cursor moved wrongly (lines that differ: {{wrong}}) and fails its count: "
    f"{{len(handed)}} writes where the session makes {{len(FIRST)}}",
)
# the steps recorded again without a fault: the request is the request
session.reset(fresh=True)
session.record_step()
hold(
    "again",
    differ(walk(session, short), want_short) == [] and session.handed == FIRST,
    "recorded again without a fault, the request is the request launched from Python",
)
# past the capacity: the step is refused in front of the drafter's passes and nothing is launched
replays, position, pool = session.recorded.replays, session.state.position, digest(session.state.draft.tensors())
session.state.position = session.capacity - K
try:
    session.speculate()
    refused = ""
except ValueError as error:
    refused = str(error)
session.state.position = position
hold(
    "capacity",
    "positions per sequence" in refused and session.recorded.replays == replays and digest(session.state.draft.tensors()) == pool,
    f"a step past the capacity is refused and launches nothing ({{refused[:60]}})",
)
session.close()
say(f"{{TAG}} FAIL" if failed else f"{{TAG}} PASS")
raise SystemExit(1 if failed else 0)
"""


@pytest.mark.parametrize("drafted", [pytest.param(5, marks=pytest.mark.L0), *(pytest.param(k, marks=pytest.mark.L1) for k in (1, 2, 3, 4))])
def test_the_recorded_verify_step_is_the_step_launched_from_python_at_every_kept_count(drafted):
    """The verify step of a session with a drafter on the stack ``native``, recorded as a launch sequence and replayed once
    per step of speculative decoding, against the same step launched from Python (``Session(capture=True)`` beside a
    session without it, on one load), at every draft-token count that is recorded: the reduced seeded model with its
    seeded drafter, a prompt of 58 tokens -- replayed too, one recorded decode step per token -- and 64 steps on forced
    drafts by the schedule of ``tie_out.kept_schedule`` (0 behind 0, all behind all, 0 behind all, all behind 0, every
    count, then seeded), the positions crossing the end of the first page of the attention cache.  The drafter's passes are
    launched from Python in both arms.  A small program in a fresh interpreter holds:

    * the mixed step, in front of every other line: the drafter's passes behind replayed verify steps give, pass by pass, the bytes of the same
      passes behind steps launched from Python (final-norm rows, the head's logits), the proposals and the whole pool;
    * the pair as the host read it, the kept counts, the tokens, the windows, the chosen ids and the logits of every
      step byte for byte; the prompt's steps; every pool of the state behind the request;
    * recording launches nothing; each recorded sequence holds the plan's launches, the stated launches behind its
      token choice and the two launches of the token choice itself; behind the request the step's own last launches are held to arithmetic from host integers;
    * the one writer outside the recordings wrote what the host's account says differs, counted: behind a fresh
      recording, a reset in place, steps launched from Python and a restored snapshot -- and each such request is the
      request launched from Python;
    * seven planted faults fail their own line: a constant kept count and a cursor moved by one fail the logits, a
      window token 0 that is not selected the pair and the logits, a pair written behind the keep the pair alone, a
      skipped hand-over the logits, a hand-over that writes every time its count -- each planted in the launches the
      step states, since a recorded sequence that drops one is refused where it is recorded (held too), and one
      that holds a launch more counts it as a larger token choice (held too: the count the census line holds);
    * a step past the capacity is refused and launches nothing.

    The stack calls a library: skipped where that is absent, by the program's own line where the plan declines the GPU
    or a block of the stack is on a fallback row.  A skipped cell is uncovered, not passing."""
    _needs_the_library()
    key = f"model sample qwen_dense: a recorded verify step against the step launched from Python, {drafted} draft token(s), stack native"
    out = _program(
        SPECULATIVE_RECORDED_PROGRAM, "[speculative recorded]", key, "run of a recorded verify step", unobserved="RAN (never printed: ", drafted=drafted
    )
    lines = out.splitlines()
    names = [
        "recorded",
        "nothing",
        "python",
        "mixed",
        "pair",
        "kept",
        "logits",
        "prompt",
        "state",
        "replays",
        "tail",
        "handed",
        "reset",
        "from python",
        "restored",
    ]
    names += [
        "fault: kept count constant",
        "fault: verify cursor moved by one",
        "fault: window token 0 not selected",
        "fault: pair written behind the keep",
        "fault: hand-over skipped behind a reset",
        "fault: hand-over skipped behind steps from Python",
        "fault: hand-over that writes every time",
        "again",
        "capacity",
    ]
    for name in names:
        (line,) = [line for line in lines if line.startswith(f"  {name} ") and line[2 + max(len(name), 12)] == " "]
        assert line.endswith("    PASS"), line
    stated = next(line for line in lines if line.startswith("[speculative recorded] the verify sequence holds, as this installation states it: "))
    frost_routing.measured(key + ": the recorded verify sequence", stated[len("[speculative recorded] ") :])
    if "as this installation states it: None" not in stated:  # an installation that states its sequences: the census lines are there
        for name in ("census", "dropped", "surplus"):
            (line,) = [line for line in lines if line.startswith(f"  {name} ")]
            assert line.endswith("    PASS"), line
    told = [" ".join(line.split()) for line in lines if line.startswith(("  mixed ", "  dropped ", "  surplus ", "  fault: "))]
    frost_routing.measured(key + ": the mixed step and the planted faults", "; ".join(told))


DRAFTER_RECORDED_PROGRAM = """
import faulthandler, hashlib, sys

faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn

assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch

sys.path.insert(0, {models!r})
import model_samples
from model_samples import loop, perf, sampling, state as states, tie_out
from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

K, PROMPT, STEPS, SHORT = {drafted}, 58, 64, 12  # a prompt of 58 tokens: the steps behind it cross the end of the first page of 64 positions
TAG = "[drafter recorded]"


def say(text):
    print(text, file=sys.stderr, flush=True)


failed = []


def hold(name, held, text):
    say(f"  {{name:<12}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


model = QwenDense.reduced()
vocab = model.geometry.vocab
text, drafter = model_samples.TextIO.synthetic(vocab), QwenDenseDrafter.seeded(model)
schedule = tie_out.kept_schedule(K, STEPS)
schedule[-1] = K  # the request ends on a kept count other than 0: the next request on the state starts behind it
short = schedule[:SHORT]
NEW = 1 + sum(count + 1 for count in schedule) + K + 1
common = dict(sequences=1, stack="native", device="cuda:0", capacity=PROMPT + NEW + K + 2)
plain = model_samples.Session(model, text, **common)  # the token stream the drafted tokens of a scheduled step are cut from
eager = model_samples.Session(model, text, share=plain, draft_tokens=K, drafter=drafter, record_steps=STEPS, **common)
session = model_samples.Session(model, text, share=plain, draft_tokens=K, drafter=drafter, record_steps=STEPS, capture=True, **common)
try:
    for note in dict.fromkeys(note for each in (plain, session) for note in each.resolve().announcements()):
        say(f"{{TAG}} planning: {{note}}")
    say(plain.plan_table([eager, session]))
except NotImplementedError as error:
    say(f"{{TAG}} SKIP {{error}}")
    raise SystemExit(0)
say(f"{{TAG}} {{model_samples.check_environment().header()}}")
unrecorded = session.recordable() or session.prompt_recordable() or session.draft_recordable()
if unrecorded:  # a class on which a block of the stack, or of the drafter's plans, is on a fallback row
    say(f"{{TAG}} SKIP the drafter's passes of the stack native are not recorded on this GPU: {{unrecorded}}")
    raise SystemExit(0)
plain.load()
eager.load()
session.load()


def stream_of(prompt):
    plain.reset(fresh=False)
    ids = plain.prefill([prompt])
    made = plain.read(ids)
    for _ in range(NEW - 1):
        ids = plain.step(ids)
        made += plain.read(ids)
    return made


prompt = torch.randint(0, vocab, (PROMPT,), generator=torch.Generator().manual_seed(0), dtype=torch.int32)
other = torch.randint(0, vocab, (PROMPT,), generator=torch.Generator().manual_seed(1), dtype=torch.int32)
streams = {{id(prompt): stream_of(prompt), id(other): stream_of(other)}}


def digest(tensors):
    held = hashlib.sha256()
    for tensor in tensors:
        host = tensor.detach().cpu().contiguous()
        held.update(host.view(torch.uint8).numpy().tobytes() if host.numel() else b"")
    return held.hexdigest()


def walk(of, schedule, between=None, reset=True, unforced=False, on=None):
    # a prompt and one step of speculative decoding per scheduled count, each ended by its ONE host read; the lines the cell compares.
    # The bytes of every pass -- its final-norm rows, then what its token choice was handed: of a pass launched from Python through a tap of
    # the drafter's blocks, of a replayed pass from the tensors the recorded pass returned, copied behind the replay
    on = prompt if on is None else on
    stream = streams[id(on)]
    if reset:
        of.reset(fresh=False)
    passes = []

    def tap(name, index, block, operands):
        out = block(*operands)
        if name == "draft.final_norm":
            passes.append(out[1].clone())
        elif name == "draft.head":
            passes.append(out.clone())
        return out

    try:
        produced = list(of.read(of.prefill([on])))
        python = of.python_calls
        pairs, counts = [], []
        for index, length in enumerate(schedule):
            if between is not None:
                between(of, index)
            of.draft_tap = tap if of is not session or of.tap is not None else None  # a tap launches the passes from Python: the session's replay
            force = None
            if not unforced:
                drafts = tie_out.forced_drafts(stream[min(len(produced), len(stream) - K - 1) :], length, K, vocab)
                force = torch.tensor([drafts], dtype=torch.int32, device="cuda:0")
            pair = of.read(of.speculate(force))
            replayed = of.draft_passes
            if replayed is not None:
                for rows, logits in zip(*replayed):
                    passes.extend((rows.clone(), logits.clone()))
            ((window, greedy),) = pair
            counts.append(sampling.accepted(window, greedy))
            of.accept(counts[-1])
            produced += greedy[: counts[-1] + 1]
            pairs.append(pair)
        of.from_python = of.python_calls - python  # the block calls of the steps that were launched from Python
    finally:
        of.draft_tap = of.tap = None
    torch.cuda.synchronize()
    record, fed, at = of.record, of.prompt_record, of.state
    count, prompts = record.count, fed.count
    return dict(
        pair=pairs,
        kept=counts,
        tokens=produced,
        windows=digest([record.inputs[:count]]),
        ids=digest([record.outputs[:count]]),
        logits=[digest([record.logits[step]]) for step in range(count)],
        proposals=digest([record.proposals[:count]]),
        passes=[digest([each]) for each in passes],
        prompt=digest([fed.outputs[:prompts], fed.logits[:prompts]]),
        state=perf.state_digest(at) + digest([t for layer in at.standing() for t in layer]) + digest([at.hidden]),
        pool=digest(at.draft.tensors()),
    )


def differ(mine, theirs):
    return sorted(name for name in mine if mine[name] != theirs[name])


def sequences_of(of):
    return of.recorded, of.recorded_prompt, of.recorded_draft, of.recorded_draft_first


verify, fed, steady, first = sequences_of(session)
reasons = (session.python_reason, session.prompt_reason, session.draft_reason)
hold(
    "recorded",
    reasons == ("", "", "") and None not in (verify, fed, steady, first) and (steady.kind, first.kind) == ("draft", "draft_first")
    and steady.verify is verify and first.verify is verify and (steady.calls, first.calls) == (18 * K, 18 * K),
    f"the verify step, the prompt's decode step and the drafter's passes -- of a step behind a verify step and of a first step, {{18 * K}} block "
    f"calls each -- were recorded by the load; the three reasons are {{reasons}}",
)
say(f"{{TAG}} the passes' sequence holds, as this installation states it: {{steady.launches}}; beside its blocks {{steady.tail}}; its own pool {{steady.pool_bytes}} bytes")
say(f"{{TAG}} the first step's sequence holds, as this installation states it: {{first.launches}}; beside its blocks {{first.tail}}; its own pool {{first.pool_bytes}} bytes")
stated = steady.launches is not None and first.launches is not None
if stated:
    # PyTorch's own launches for the blocks no kernel row serves (the multiply of the MLP, the token choice with its lookup) are stated by no
    # row and counted together: K passes of them in each of the two sequences, behind the stated launches beside the blocks -- so that a launch
    # more in one sequence fails here.  The count of one pass is printed for the record
    own = (steady.launches["own"], first.launches["own"])
    rows = steady.row.launches()  # the rows a cursor of the drafter's cache holds: an add each per move
    hold(
        "census",
        own[0] == own[1] and own[0] % K == 0 and own[0] >= K and steady.tail == (3, rows * (K + 1)) and first.tail == (2, rows * K),
        f"PyTorch's own launches for the blocks without a kernel row are {{own}} in the two sequences, {{own[0] // K}} a pass, behind "
        f"{{sum(steady.tail)}} and {{sum(first.tail)}} launches beside the blocks' ({{rows}} rows a cursor: 3K + 6 and 3K + 2 at three)",
    )
zero = perf.state_digest(session.state) + digest(session.state.draft.tensors())
session.reset(fresh=True)
before = perf.state_digest(session.state) + digest(session.state.draft.tensors())
session.record_step()
torch.cuda.synchronize()
verify, fed, steady, first = sequences_of(session)
hold(
    "nothing",
    before == zero == perf.state_digest(session.state) + digest(session.state.draft.tensors())
    and (verify.replays, fed.replays, steady.replays, first.replays) == (0, 0, 0, 0),
    "recording the four sequences launched nothing: the state and the drafter's pool hold the bytes they held",
)
want = walk(eager, schedule)
hold(
    "python",
    differ(want, walk(eager, schedule)) == [] and want["kept"] == schedule and eager.from_python > 0,
    f"the request launched from Python twice: {{STEPS}} steps at {{K}} draft tokens, kept counts as scheduled ({{sorted(set(schedule))}}), "
    f"{{eager.from_python}} block calls of its steps launched from Python",
)
got = walk(session, schedule)
session.read_tail()
lines = differ(got, want)
# in front of every other line: the drafter's passes as ONE replay a step -- pass by pass the bytes of the passes launched from Python
hold(
    "drafted",
    "passes" not in lines and "proposals" not in lines and "pool" not in lines and session.drafted and len(got["passes"]) == len(want["passes"]) == 2 * K * STEPS,
    f"the drafter's passes as one replay a step: the final-norm rows and the head's logits of {{len(got['passes']) // 2}} passes byte for byte, "
    "the proposals, the drafter's whole pool",
)
hold("no python", session.from_python == 0, f"the steps of the request launched {{session.from_python}} block calls from Python")
hold("pair", "pair" not in lines and len(session.pairs_read) == STEPS, "the pair as the host read it, both rows, of every step")
hold("kept", "kept" not in lines and "tokens" not in lines, f"the kept counts and the {{len(got['tokens'])}} tokens")
hold(
    "logits",
    "logits" not in lines and "ids" not in lines and "windows" not in lines,
    f"the windows, the chosen ids and the logits of {{STEPS}} steps byte for byte",
)
hold("prompt", "prompt" not in lines and fed.replays == PROMPT, f"the prompt's {{PROMPT}} decode steps, replayed: ids and logits")
hold("state", "state" not in lines, "behind the request: every pool of the state, what it stands on, the last final-norm rows")
counts = (verify.replays, fed.replays, steady.replays, first.replays)
hold(
    "replays",
    counts == (STEPS, PROMPT, STEPS - 1, 1),
    f"{{counts[0]}} replays of the verify step, {{counts[1]}} of the prompt's step, {{counts[2]}} of the passes of a step and {{counts[3]}} of those of a first step",
)
parts = session.tail_parts or {{}}
hold(
    "tail",
    session.tail == (True, True, session.state.position) and len(parts) == 7 and all(parts.values()),
    f"behind the request the two steps' own last launches held: {{parts}}",
)
FIRST = [("verify", 0, "position rows"), ("verify", 0, "window token 0")]
DRAFTED = [("draft", 0, "drafter rows of one token"), ("draft", 0, "first row and first id"), ("draft", 1, "drafter rows of a verify step")]
hold("handed", session.handed == FIRST + DRAFTED, f"the writer outside the recordings wrote {{session.handed}}")
# one request that verifies the drafter's own proposals: the window as the last launch of the recorded passes wrote it
free = walk(eager, short, unforced=True)
mine = walk(session, short, unforced=True)
hold(
    "unforced",
    differ(mine, free) == [] and session.drafted and session.from_python == 0,
    f"a request on the drafter's own proposals: the windows, the pairs, the logits and every other line; kept {{mine['kept']}}",
)
# a second request on the SAME state behind a reset in place, on ANOTHER prompt; the request before ended on the drafter's own counts
want_other = walk(eager, schedule, on=other)
again = walk(session, schedule, on=other)
session.read_tail()
drafted = [entry for entry in session.handed if entry[0] == "draft"]
hold(
    "reset",
    differ(again, want_other) == [] and drafted == DRAFTED and all(session.tail_parts.values()) and session.from_python == 0,
    f"a second request on the same state behind a reset in place, on another prompt: every line; written {{session.handed}}",
)
want_short = walk(eager, short)


def taps(of, index):  # steps 5 to 8 under a tap, as a check's: launched from Python
    of.tap = (lambda name, layer, block, operands: block(*operands)) if 5 <= index <= 8 else None


kept = {{}}


def moved_back(of, index):  # a snapshot in front of step 4, restored in front of step 9
    if index == 4:
        kept[of] = of.state.snapshot()
    if index == 9:
        of.state.restore(kept[of])


INPUTS = ("draft", 9, "pass-0 inputs")
behind = walk(session, short, taps)
handed = [entry for entry in session.handed if entry[1] == 9]
hold(
    "from python",
    differ(behind, walk(eager, short, taps)) == [] and INPUTS in handed and ("draft", 9, "drafter rows of a verify step") in handed,
    f"replays behind four steps launched from Python: every line; written in front of step 9 {{handed}}",
)
back = walk(session, short, moved_back)
handed = [entry for entry in session.handed if entry[1] == 9]
hold(
    "restored",
    differ(back, walk(eager, short, moved_back)) == [] and INPUTS in handed and ("draft", 9, "drafter rows of a verify step") in handed,
    f"replays behind a restored snapshot: every line; written in front of step 9 {{handed}}",
)

# the planted faults: each is planted in what the recorded passes or their hand-over run, the steps are recorded again, and its own line fails
Session, Cursor, Drafter = loop.Session, states.Cursor, type(drafter)
advance, kept_row, row_from, into_window, hand_over, body = (
    Cursor.advance,
    Session._kept_row,
    Session._row_from,
    Session._into_window,
    Session._hand_over_draft,
    Drafter.body,
)
skipped = []


def wide(cursor):
    return cursor.table is session.state.draft.table


def off_by_one(self, drafts):
    proposals = torch.stack(drafts, dim=1)
    self.recorded.cursor.ids.view(self.sequences, self.tokens)[:, 1:].copy_(proposals.roll(1, dims=1))
    return proposals


def once_more(self, drafts):
    cursor = self.state.draft.table.cursor
    if cursor.on:  # the passes of a step behind a verify step: their first pass's rows, behind the row that was set from them
        advance(cursor, torch.ones((), dtype=torch.int64, device="cuda:0"))
    return into_window(self, drafts)


def always(self, made):
    for cursor in (made.wide, made.row):
        if cursor is not None:
            cursor.position = -1
    hand_over(self, made)


def no_inputs(self, made):
    if made.wide is not None and (self.state.hidden is not made.verify.hidden):
        skipped.append(self.record.count)
        self.state.hidden, self.state.greedy = made.verify.hidden, made.verify.next_ids  # the writer then finds nothing to write
    hand_over(self, made)


def no_first(self, made):
    if made.wide is None and self.walked:  # the first step of a request behind a reset in place
        skipped.append(self.record.count)
        made.row.set(self.state.position - 1)
        return
    hand_over(self, made)


def plant(fault):
    if fault == "the drafter goes on from row 0":
        Session._kept_row = lambda self, rows: rows.index_select(0, self.state.kept_base)
    elif fault == "the drafter's rows not moved":  # the adds on a count of nothing: the launches of the move, and no move
        Cursor.advance = lambda self, by=None: advance(self, by * 0 if by is not None and wide(self) else by)
    elif fault == "the drafter's row not set":
        Session._row_from = lambda self, wide, row: None
    elif fault == "the window copy one token off":
        Session._into_window = off_by_one
    elif fault == "pass-0 inputs not handed over":
        Session._hand_over_draft = no_inputs
    elif fault == "the inputs of a first step not handed over":
        Session._hand_over_draft = no_first
    elif fault == "a hand-over that writes every time":
        Session._hand_over_draft = always
        Session._into_window = once_more
    elif fault == "a pass less":  # the last pass without its body: the sequence then holds fewer launches of the blocks than the plan
        Drafter.body = lambda self, call, weights, cache, hidden, ids, position, index=0: (
            hidden if index == K - 1 else body(self, call, weights, cache, hidden, ids, position, index)
        )


def unplant():
    Cursor.advance, Session._kept_row, Session._row_from, Session._into_window, Session._hand_over_draft = advance, kept_row, row_from, into_window, hand_over
    Drafter.body = body


def faulty(fault, between=None, requests=1, unforced=False, second=None):
    plant(fault)
    try:
        session.reset(fresh=True)
        session.record_step()
        Session.walked = False
        for request in range(requests):
            lines = walk(session, short, between, unforced=unforced, on=second if request else None)
            Session.walked = True
        session.read_tail()
        return lines, dict(session.tail_parts or {{}}), [entry for entry in session.handed if entry[0] == "draft"]
    finally:
        unplant()


if stated:  # an installation that states its sequences holds each to the launches of the drafter's plan, kernel by kernel
    try:
        faulty("a pass less")
        refused = ""
    except ValueError as error:
        refused = str(error)
    hold(
        "dropped",
        "do not hold the launches of its plan" in refused and session.recorded_draft is None and session.recorded_draft_first is None,
        f"passes that hold the block launches of one pass less than the plan are refused where they are recorded ({{refused[:118]}})",
    )
    # ... and one launch MORE, of PyTorch's own, that changes no byte: it is not refused where the passes are recorded -- those launches are
    # counted together -- and is the count that the line `census` holds
    Session._into_window = lambda self, drafts: into_window(self, [drafts[0].add_(0), *drafts[1:]])
    try:
        session.reset(fresh=True)
        session.record_step()
        more = (session.recorded_draft.launches["own"], session.recorded_draft_first.launches["own"])
    finally:
        unplant()
    hold(
        "surplus",
        more == (own[0] + 1, own[1] + 1),
        f"a launch more in each of the two sequences is recorded, and counts as {{more}} launches of PyTorch's own where the line census holds {{own}}",
    )
lines, parts, _ = faulty("the drafter goes on from row 0")
wrong = differ(lines, want_short)
hold("fault: goes on from row 0", "proposals" in wrong and "passes" in wrong, f"a drafter that goes on from row 0 of the step before: these lines differ {{wrong}}")
lines, parts, _ = faulty("the drafter's rows not moved")
wrong = differ(lines, want_short)
# every later step's first pass then stands at the rows of the first verify step, other rows than the session's: the line `passes` (it
# reads another part of the drafter's cache there) and the line `pool` (it writes there), at every draft-token count.  A proposal is a
# token id, the largest logit of a head, and the line `passes` holds those logits byte for byte: a proposal differs only where a changed
# logit moves the largest of its head, which no count makes certain -- it is told with the lines that differ and not asked
hold(
    "fault: rows not moved",
    "passes" in wrong and "pool" in wrong and not parts["drafter rows of a verify step"],
    f"the rows of the drafter's first pass not moved on by the kept count: these lines differ {{wrong}} (the passes and the pool at every "
    f"count; a proposal only where a changed logit moves the largest of its head); behind the request they held "
    f"{{parts['drafter rows of a verify step']}}",
)
lines, parts, _ = faulty("the drafter's row not set")
wrong = differ(lines, want_short)
# By host integers, where the one-token rows stand in front of the second pass of step s: `asked`, where the session sets them from the
# rows of the first pass (where that step's verify step starts), and `unset`, where they stand when nothing sets them -- behind the K
# passes of the first step, then K - 1 on with every step, the later passes' own adds.  The later passes of a step in which the two
# differ stand at other rows than the session's: the line `passes`.  A request whose LAST step is not such a step leaves the rows where
# the session leaves them (`ends`), and its pool is then the session's where every cache row those passes wrote elsewhere was written
# again behind them (`rewritten`): by the first pass of a later step, which writes the rows of the verify step in front of it, or by
# the later passes of the last step.  At one draft token no pass reads the rows behind a verify step, and nothing moves them.  A
# proposal is told and not asked, as above: the passes that stand elsewhere need not move the largest logit of a head
asked = [PROMPT + sum(count + 1 for count in short[:step]) for step in range(SHORT)]
unset = [PROMPT + step * (K - 1) for step in range(SHORT)]
elsewhere = [step for step in range(1, SHORT) if K > 1 and unset[step] != asked[step]]
ends = unset[-1] == asked[-1]
reach = max(asked[-2] + K, asked[-1] + K - 2)  # the last cache row that a pass writes behind the later passes of a step
rewritten = ends and all(asked[step] <= unset[step] and unset[step] + K - 2 <= reach for step in elsewhere)
hold(
    "fault: row not set",
    (("passes" in wrong and ("pool" in wrong) != rewritten) if K > 1 else wrong == [])
    and bool(parts["drafter rows of one token"]) == ends,
    f"the drafter's one-token rows not set from the rows of its first pass: these lines differ {{wrong}}"
    + (
        " (one draft token: no pass reads them behind a verify step)"
        if K == 1
        else f" (the rows then move by their passes' own adds alone, {{K - 1}} a step: at other rows than the session's in the steps {{elsewhere}}"
        + (", at the session's in the last" + (", behind which every cache row written elsewhere was written again" if rewritten else "") if ends else "")
        + ")"
    )
    + f"; behind the request they held {{parts['drafter rows of one token']}}",
)
lines, parts, _ = faulty("the window copy one token off")
hidden = differ(lines, want_short)
lines, parts, _ = faulty("the window copy one token off", unforced=True)
wrong = differ(lines, free)
hold(
    "fault: window copy one token off",
    hidden == [] and (K == 1 or ("windows" in wrong and "pair" in wrong)),
    f"the proposals copied into the window one token off: a request on forced drafts differs in {{hidden}}, the request on the drafter's own "
    f"proposals in {{wrong}}" + (" (one draft token: the copy has no other place)" if K == 1 else ""),
)
skipped.clear()
lines, parts, _ = faulty("pass-0 inputs not handed over", taps)
wrong = differ(lines, walk(eager, short, taps))
hold(
    "fault: pass-0 inputs not handed over",
    "proposals" in wrong and "passes" in wrong and skipped == [9],
    f"the first pass not handed the rows a step from Python left: these lines differ {{wrong}} (skipped in front of step {{skipped}})",
)
skipped.clear()
lines, parts, _ = faulty("the inputs of a first step not handed over", requests=2, second=other)
wrong = differ(lines, walk(eager, short, on=other))
hold(
    "fault: first inputs not handed over",
    "proposals" in wrong and "passes" in wrong and skipped == [0],
    f"the first step behind a reset in place, on another prompt, not handed this prompt's last row and first token: these lines differ {{wrong}}",
)
lines, parts, handed = faulty("a hand-over that writes every time")
wrong = differ(lines, want_short)
hold(
    "fault: hand-over that writes every time",
    wrong == [] and len(handed) == SHORT + 1 and handed != DRAFTED and not parts["drafter rows of a verify step"],
    f"a hand-over that sets the drafter's rows in front of every replay hides rows moved once too often (lines that differ: {{wrong}}) and "
    f"fails its count: {{len(handed)}} writes where the session makes {{len(DRAFTED)}}",
)
# the passes recorded again without a fault: the request is the request
session.reset(fresh=True)
session.record_step()
hold(
    "again",
    differ(walk(session, short), want_short) == [] and session.handed == FIRST + DRAFTED,
    "recorded again without a fault, the request is the request launched from Python",
)
# the passes read the tensors of the verify step they were recorded against: a replay beside another one is refused in front of the launch
verify, fed, steady, first = sequences_of(session)
replays = (steady.replays, first.replays)
refusals = []
for made, state, beside in ((steady, session.state, None), (first, session.state, fed), (steady, eager.state, verify)):
    try:
        made.replay(state, beside)
        refusals.append("")
    except ValueError as error:
        refusals.append(str(error))
torch.cuda.synchronize()
hold(
    "released",
    all("is another one" in refusal for refusal in refusals) and (steady.replays, first.replays) == replays,
    f"a replay of the passes beside another recorded verify step, or on another state, is refused and launches nothing ({{refusals[0][:70]}})",
)
# past the capacity: the step is refused in front of the hand-over and of both replays, and nothing is launched
position, pool = session.state.position, digest(session.state.draft.tensors())
counts = [made.replays for made in sequences_of(session)]
session.state.position = session.capacity - K
try:
    session.speculate()
    refused = ""
except ValueError as error:
    refused = str(error)
session.state.position = position
hold(
    "capacity",
    "positions per sequence" in refused and [made.replays for made in sequences_of(session)] == counts and digest(session.state.draft.tensors()) == pool,
    f"a step past the capacity is refused and launches nothing ({{refused[:60]}})",
)
session.close()
say(f"{{TAG}} FAIL" if failed else f"{{TAG}} PASS")
raise SystemExit(1 if failed else 0)
"""


@pytest.mark.parametrize("drafted", [pytest.param(5, marks=pytest.mark.L0), *(pytest.param(k, marks=pytest.mark.L1) for k in (1, 2, 3, 4))])
def test_the_recorded_drafter_passes_are_the_passes_launched_from_python_at_every_kept_count(drafted):
    """The drafter's passes of a session on the stack ``native``, recorded as launch sequences beside its verify step and
    replayed once per step of speculative decoding, against the same passes launched from Python (``Session(capture=True)``
    beside a session without it, on one load), at every draft-token count that is recorded: the reduced seeded model
    with its seeded drafter, the prompt of 58 tokens and the 64 steps on forced drafts of the cell above.  A step of
    the recording session is then two replays and one host read.  A small program in a fresh interpreter holds:

    * in front of every other line: pass by pass, the final-norm rows and the head's logits of every pass -- read from
      the tensors the recorded passes returned, copied behind each replay -- are the bytes of the passes launched
      from Python; so are the proposals and the drafter's whole pool; the steps launched no block call from Python;
    * the pair as the host read it, the kept counts, the tokens, the windows, the chosen ids and the logits of every
      step; the prompt's steps; every pool of the state; the replays of each of the four sequences;
    * one request that is not forced: the window the last launch of the recorded passes wrote is the window verified;
    * recording launches nothing; each sequence of the passes holds the launches of the drafter's plan kernel by
      kernel, and PyTorch's own launches for the blocks without a kernel row are the same count a pass in both;
      behind the request the two cursors of the drafter's cache are held to arithmetic from host integers;
    * the one writer outside the recordings wrote in front of the first two steps and nowhere else, counted: behind
      a reset in place on ANOTHER prompt, behind steps launched from Python and behind a restored snapshot -- where
      the first pass is handed the rows that step left -- each such request is the request launched from Python;
    * planted faults fail their own line: a drafter that goes on from row 0, rows that are not moved, a one-token row
      that is not set, a window copy one token off (the request that is not forced, alone), the inputs of the first
      pass not handed over behind steps from Python and behind a reset, a hand-over that writes every time (its
      count); passes that hold one pass less than the plan are refused where they are recorded, one launch more is
      counted; a replay beside another recorded verify step is refused in front of the launch;
    * a step past the capacity is refused and launches nothing.

    The stack calls a library: skipped where that is absent, by the program's own line where the plan declines the GPU
    or a block of the stack or of the drafter's plans is on a fallback row.  A skipped cell is uncovered, not passing."""
    _needs_the_library()
    key = f"model sample qwen_dense: the recorded passes of the drafter against the passes launched from Python, {drafted} draft token(s), stack native"
    out = _program(
        DRAFTER_RECORDED_PROGRAM, "[drafter recorded]", key, "run of the recorded passes of a drafter", unobserved="RAN (never printed: ", drafted=drafted
    )
    lines = out.splitlines()
    names = ["recorded", "nothing", "python", "drafted", "no python", "pair", "kept", "logits", "prompt", "state", "replays", "tail", "handed"]
    names += ["unforced", "reset", "from python", "restored"]
    names += [
        "fault: goes on from row 0",
        "fault: rows not moved",
        "fault: row not set",
        "fault: window copy one token off",
        "fault: pass-0 inputs not handed over",
        "fault: first inputs not handed over",
        "fault: hand-over that writes every time",
        "again",
        "released",
        "capacity",
    ]
    for name in names:
        (line,) = [line for line in lines if line.startswith(f"  {name} ") and line[2 + max(len(name), 12)] == " "]
        assert line.endswith("    PASS"), line
    stated = next(line for line in lines if line.startswith("[drafter recorded] the passes' sequence holds, as this installation states it: "))
    frost_routing.measured(key + ": the recorded sequence of the passes", stated[len("[drafter recorded] ") :])
    if "as this installation states it: None" not in stated:  # an installation that states its sequences: the census lines are there
        for name in ("census", "dropped", "surplus"):
            (line,) = [line for line in lines if line.startswith(f"  {name} ")]
            assert line.endswith("    PASS"), line
    told = [" ".join(line.split()) for line in lines if line.startswith(("  drafted ", "  census ", "  dropped ", "  surplus ", "  fault: "))]
    frost_routing.measured(key + ": the replayed passes and the planted faults", "; ".join(told))


HANDED_PROGRAM = """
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

SEQUENCES, PROMPT, STEPS = {sequences}, 26, 12


def say(text):
    print(text, file=sys.stderr, flush=True)


failed = []


def hold(name, held, text):
    say(f"  {{name:<10}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


model = QwenDense.reduced()
vocab = model.geometry.vocab
text = model_samples.TextIO.synthetic(vocab)
common = dict(sequences=SEQUENCES, stack="native", device="cuda:0", capacity=PROMPT + STEPS)
eager = model_samples.Session(model, text, **common)
session = model_samples.Session(model, text, share=eager, capture=True, **common)
try:
    for note in dict.fromkeys(eager.resolve().announcements()):
        say(f"[handed] planning: {{note}}")
    say(eager.plan_table([session]))
except NotImplementedError as error:
    say(f"[handed] SKIP {{error}}")
    raise SystemExit(0)
say(f"[handed] {{model_samples.check_environment().header()}}")
if session.recordable():  # a class on which a block of the stack is on a fallback row: its step is not recorded there
    say(f"[handed] SKIP the step of the stack native is not recorded on this GPU: {{session.recordable()}}")
    raise SystemExit(0)
eager.load()
session.load()
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, vocab, (PROMPT,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
unseen, returned = [], []


def another(ids):  # another tensor that holds the changed ids
    return (ids + 1) % vocab


def clone(ids):  # an equal clone of the tensor the step returned, changed
    return ids.clone().add_(1).remainder_(vocab)


def in_place(ids):  # the tensor the step returned, changed in place
    return ids.add_(1).remainder_(vocab)


def alias(ids):  # ... changed through an alias of its memory: a write its version counter does not count
    version = ids._version
    torch.from_dlpack(ids).add_(1).remainder_(vocab)
    unseen.append(ids._version == version)
    return ids


def view(ids):  # ... changed in place and handed back as a view of it
    return ids.add_(1).remainder_(vocab)[:]


def request(of, change):
    # a prompt and STEPS steps behind it, every one of them on the ids the step in front chose, CHANGED: (the reads, the ids
    # handed to every step, what the state kept of the step in front at that moment, the record's inputs, outputs and logits)
    of.reset(fresh=False)
    ids = of.prefill(prompts)
    reads, handed, kept, back = [of.read(ids)], [], [], [ids]
    for _ in range(STEPS):
        ids = change(ids)
        handed.append(ids.tolist())
        kept.append(of.state.greedy.tolist())
        ids = of.step(ids)
        back.append(ids)
        reads.append(of.read(ids))
    torch.cuda.synchronize()
    if of is session:  # what the replayed prompt and every replayed step handed back to the loop
        returned.extend(each is session.recorded.cursor.ids for each in back)
    count = of.record.count
    return reads, handed, kept, of.record.inputs[:count].clone(), of.record.outputs[:count].clone(), of.record.logits[:count].clone()


def equal(a, b):
    return a[:3] == b[:3] and all(tie_out.bytes_equal(x, y) for x, y in zip(a[3:], b[3:]))


hold("recorded", session.python_reason == "" and session.recorded is not None, f"the step was recorded by the load ({{session.python_reason or 'a stage of its own'}})")
want = request(eager, another)
changed = all(fed != read for fed, read in zip(want[1], want[0])) and want[2] == want[0][:-1]
hold("python", changed and equal(want, request(eager, another)) and not eager.replays, f"the request launched from Python twice, every step behind the prompt on ids changed behind the step in front: {{STEPS}} steps, the first on {{want[1][0]}} for {{want[0][0]}}")
buffer = session.recorded.cursor.ids
for name, change, what in (
    ("clone", clone, "an equal clone of the changed ids"),
    ("in place", in_place, "the tensor the step in front returned, changed in place"),
    ("alias", alias, "that tensor, changed through an alias of its memory that its version counter does not count"),
    ("view", view, "that tensor, changed in place and handed back as a view"),
):
    got = request(session, change)
    fed = [row.tolist() for row in got[3][PROMPT:]]
    held = equal(want, got) and fed == got[1] == want[1] and session.replays and session.recorded.cursor.ids is buffer
    hold(name, held, f"replayed steps handed {{what}}: the reads, the logits byte for byte and the record of the request launched from Python on the changed ids; the record's inputs are the ids handed over")
hold("returned", len(returned) == 4 * (STEPS + 1) and all(returned), "the prompt and every step of the replayed requests returned the session's ids buffer itself: handed back, it is read as it then is and nothing is copied")
hold("unseen", len(unseen) == STEPS and all(unseen), "no write through the alias was counted by the tensor's version counter")
hold("replays", session.recorded.replays == 4 * (PROMPT + STEPS), f"{{session.recorded.replays}} replays of one recorded sequence")
session.close()
say("[handed] FAIL" if failed else "[handed] PASS")
raise SystemExit(1 if failed else 0)
"""


@pytest.mark.L0
@pytest.mark.parametrize("sequences", [1, 4])
def test_a_replayed_step_feeds_the_ids_it_is_handed_however_they_were_changed(sequences):
    """``Session.step`` feeds the ids it is handed, on a session that replays its recorded step as on one launched from
    Python.  The tensor a replayed step returns is the buffer the next replay's lookup reads, so ids changed IN PLACE in
    it and handed back are fed.  A small program in a fresh interpreter runs, on the stack ``native`` at 1 and at 4
    sequences, a prompt of 26 tokens and 12 steps behind it, every step on the ids the step in front chose, changed; and
    holds the replayed request to the same request launched from Python -- the ids of every host read, the logits of
    every step byte for byte, the record's inputs and outputs -- where the changed ids are handed over as

    * an equal clone;
    * the returned tensor itself, changed in place;
    * that tensor, changed through an alias of its memory, a write its version counter does not count;
    * a view of that tensor.

    In each the record's inputs are the ids that were handed over, and what the state keeps of the step in front -- the
    ids as the token choice left them -- is not changed with the returned tensor.  The tensor the replayed prompt and
    every replayed step return is the session's ids buffer itself: a session that returned a copy of it would compute
    the same ids, with a copy launched from Python per token.

    Skipped as its neighbour is: where the library is absent, and by the program's own line where the plan declines the
    GPU or a block of the stack is on a fallback row.  A skipped cell is uncovered, not passing."""
    _needs_the_library()
    key = f"model sample qwen_dense: a recorded decode step on ids changed in place and handed back, {sequences} sequence(s), stack native"
    out = _program(HANDED_PROGRAM, "[handed]", key, "run of a recorded step on changed ids", unobserved="RAN (never printed: ", sequences=sequences)
    lines = out.splitlines()
    for name in ("recorded", "python", "clone", "in place", "alias", "view", "returned", "unseen", "replays"):
        (line,) = [line for line in lines if line.startswith(f"  {name} ")]
        assert line.endswith("    PASS"), line
    assert (
        "replayed steps handed the tensor the step in front returned, changed in place: " in out and f"{4 * (26 + 12)} replays of one recorded sequence" in out
    )


CORE_PROGRAM = """
import faulthandler, os, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
os.environ.setdefault("KINETO_LOG_LEVEL", "6")  # as the sample's program sets it: the profiler's own lines stay off standard error
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from types import SimpleNamespace
from model_samples import tie_out, timing
from model_samples.providers import torch_ref
from model_samples.qwen_dense import QwenDense
from model_samples.state import DecodeState, KvCache

DEVICE, PAGE, DEFAULT_LENGTH, BF16 = "cuda:0", 64, 2051, torch.bfloat16
model = QwenDense.reduced()
failed = []


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"  {{name:<52}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


def drawn(sequences, tokens, live, limit, pool_seed, query_seed, scale=1.0, pages=None):
    # the block of the stack native for a step of this shape, drawn queries, a paged cache of `live` positions per sequence
    # whose every row is drawn, and the position the step starts at
    text = model_samples.TextIO.synthetic(model.geometry.vocab)
    session = model_samples.Session(model, text, sequences=sequences, tokens=tokens, stack="native", device=DEVICE, capacity=live, max_model_len=limit)
    block = session.resolve()["attention.core"]
    block.first_use(sequences, tokens)
    shapes, device = model.state_shapes(), torch.device(DEVICE)
    cache = DecodeState(("full_attention",), sequences, live, shapes, device, tokens=tokens, page=PAGE, pages=pages, max_model_len=limit).layers[0]
    cache.pool.copy_(torch.randn(cache.pool.shape, generator=torch.Generator("cpu").manual_seed(pool_seed)).to(BF16))
    rows = sequences * tokens, model.geometry.attn_heads, model.geometry.attn_head_dim
    queries = torch.randn(rows, generator=torch.Generator("cpu").manual_seed(query_seed)) * scale
    return block, queries.to(BF16).to(DEVICE), cache, live - tokens


def judged(block, queries, cache, position, twin=None):
    # one call of the block, judged in the band of its row the way a run judges a call; `twin`: a twin with a defect in the
    # place of the correct one.  With the statistics, the names of the library's attention kernels the profiler recorded
    correct = torch_ref.AttentionBound(None, None, None, {{}})
    reference, before, outputs, records = correct(queries, cache, position), cache.pool.clone(), [], []

    def step(index):
        outputs.append(block(queries, cache, position))
        outputs[0].float().sum().item()  # the host read a traced step ends in

    timing.trace_steps(step, 1, DEVICE, records=records)
    if not outputs:  # no kernel activity records on this build: the call alone
        step(0)
    names = sorted({{record.name for record in records if record.name.startswith("fmha")}})
    stats = tie_out.BlockStats("attention_bf16_weights")
    tie_out.BlockTap._judge(stats, (outputs[0],), (reference,), [cache.pool], [before], 0, twin or correct)
    return stats, ", ".join(names) or "kernel not observed"


def cases():
    # one sequence at the maximum length a run defaults to, in a pool of 39 pages: two live rows at a step of one
    # row -- the queries of the third draw four times as large --, six live rows at a step of six
    for pool_seed, query_seed, scale, tokens in ((1002, 2002, 1.0, 1), (2002, 4002, 1.0, 1), (3002, 6002, 4.0, 1), (3012, 4012, 1.0, 6), (6012, 8012, 1.0, 6)):
        live = 2 if tokens == 1 else 6
        stats, kernel = judged(*drawn(1, tokens, live, DEFAULT_LENGTH, pool_seed, query_seed, scale, pages=39))
        hold(f"1 x {{tokens}} rows, {{live}} live, seeds {{pool_seed}} / {{query_seed}}", stats.ok and stats.worst_share <= 1.0, f"{{stats.line()}}; {{kernel}}")


def forms():
    # a step shape for each kernel form of the library: sequences x tokens per sequence at a maximum length, 100 live rows
    # per sequence (a full page and 36 rows of a second), 37 where the maximum length is 40
    for sequences, tokens, limit in ((1, 1, DEFAULT_LENGTH), (1, 6, DEFAULT_LENGTH), (7, 1, DEFAULT_LENGTH), (1, 8, DEFAULT_LENGTH), (16, 5, DEFAULT_LENGTH), (4, 6, DEFAULT_LENGTH), (1, 1, 512), (1, 6, 40)):
        stats, kernel = judged(*drawn(sequences, tokens, min(100, limit - 3), limit, 7001 + sequences, 9001 + tokens))
        hold(f"{{sequences}} x {{tokens}} rows at a maximum length of {{limit}}", stats.ok and stats.worst_share <= 1.0, f"{{stats.line()}}; {{kernel}}")


def arms():
    # every arm must FAIL.  One sequence, 100 live rows: a full page and 36 rows of a second
    live = 100
    block, queries, cache, position = drawn(1, 1, live, DEFAULT_LENGTH, 7001, 9001)
    stats, kernel = judged(block, queries, cache, position)
    hold("no defect", stats.ok, f"{{stats.line()}}; {{kernel}}")
    table, lengths, blocks = cache.table, cache.table.lengths.clone(), cache.table.blocks.clone()

    def longer(by):
        table.lengths[position] += by

    def exchanged():
        table.blocks[0, :2] = table.blocks[0, :2].flip(0)

    def unscaled():  # the library's own default for the scale of the scores
        library = sys.modules["flashinfer"].decode
        real = library.trtllm_batch_decode_with_kv_cache
        library.trtllm_batch_decode_with_kv_cache = lambda **passed: real(**{{name: value for name, value in passed.items() if name != "bmm1_scale"}})
        return lambda: setattr(library, "trtllm_batch_decode_with_kv_cache", real)

    in_the_call = (
        ("the lengths one too long: a masked row let in", lambda: longer(1)),
        ("the lengths one too short: the newest row dropped", lambda: longer(-1)),
        ("the last attended page exchanged with a full one", exchanged),
        ("the scores at the library's default scale", unscaled),
    )
    for name, put in in_the_call:
        undo = put()
        stats, _ = judged(block, queries, cache, position)
        table.lengths.copy_(lengths), table.blocks.copy_(blocks), undo and undo()
        hold(name, not stats.ok and stats.finite and stats.outside > 0, stats.line())

    def twin_on(rows, values, attended):  # the terms of a twin that reads `values`, row `r` of the step attending to `attended[r]` positions
        terms = []
        for row, count in enumerate(attended):
            twin = torch_ref.AttentionBound(None, None, None, {{}})
            twin(rows[row : row + 1], KvCache(cache.keys(count, BF16), values[:, :, :count], 1), count - 1)
            terms.append(twin.bound)
        return SimpleNamespace(bound=tuple(torch.cat([term[part] for term in terms]) for part in (0, 1)))

    values = cache.values(live + 1, BF16)
    newest, oldest = values.clone(), values.clone()
    newest[:, :, live - 1], oldest[:, :, 0] = values[:, :, live], values[:, :, 1]
    for name, wrong in (("a twin: the newest value row read from the next slot", newest), ("a twin: the value row of position 0 read from slot 1", oldest)):
        stats, _ = judged(block, queries, cache, position, twin_on(queries, wrong, [live]))
        hold(name, not stats.ok and stats.finite and stats.outside > 0, stats.line())
    block, queries, cache, position = drawn(1, 6, live, DEFAULT_LENGTH, 7001, 9001)
    stats, _ = judged(block, queries, cache, position, twin_on(queries, cache.values(live, BF16), [live] * 6))
    hold("a twin: every row of a step of six attends to all rows", not stats.ok and stats.finite and stats.outside > 0, stats.line())
    # tables of 64-bit words are the adapter's own decline, at two sequences of two pages: the library would read them as 32-bit words
    block, queries, cache, position = drawn(2, 1, live, DEFAULT_LENGTH, 7001, 9001)
    for name, wide in (("lengths", dict(lengths=cache.table.lengths.long())), ("blocks", dict(blocks=cache.table.blocks.long()))):
        kept = {{field: getattr(cache.table, field) for field in wide}}
        vars(cache.table).update(wide)
        try:
            block(queries, cache, position)
            declined = "no error"
        except ValueError as error:
            declined = str(error)
        vars(cache.table).update(kept)
        hold(f"{{name}} of 64-bit words", "the kernel reads 32-bit words" in declined, f"the adapter declines: {{declined[:160]}}")


try:
    {{"cases": cases, "forms": forms, "arms": arms}}[{selected!r}]()
except NotImplementedError as error:
    say(f"[core] SKIP {{error}}")
    raise SystemExit(0)
say(f"[core] {{model_samples.check_environment().header()}}")
say("[core] FAIL" if failed else "[core] PASS")
raise SystemExit(1 if failed else 0)
"""


@pytest.mark.parametrize(
    "selected", [pytest.param("cases", marks=pytest.mark.L0), pytest.param("arms", marks=pytest.mark.L0), pytest.param("forms", marks=pytest.mark.L1)]
)
def test_the_librarys_attention_on_drawn_operands_is_inside_its_band_and_every_control_arm_fails(selected):
    """The block of the attention core on the stack ``native``, called on drawn operands and judged in the band of its
    row (``CORE_PROGRAM``, a fresh interpreter), where the library and its kernel binaries are installed.  ``cases``:
    five drawn cases at one sequence, each inside the band.  ``arms``: the same call with one thing wrong must be
    outside it -- in the call: the lengths one too long, one too short, the entry of the last attended page exchanged
    with a full one's, the scores at the library's default scale; in the twin: a value row read from the next slot, at
    the newest position and at position 0, and every row of a step of six attending to all rows -- and tables of 64-bit
    words are declined by the adapter.  ``forms``: a step shape for each kernel form of the library, each inside the
    band, the kernel the profiler recorded printed beside it."""
    _needs_the_library()
    out = _program(
        CORE_PROGRAM,
        "[core]",
        f"model sample qwen_dense: the library's attention on drawn operands, {selected}",
        "run of the attention core",
        selected=selected,
    )
    held = [line for line in out.splitlines() if line.startswith("  ") and line.endswith(("    PASS", "    FAIL"))]
    assert len(held) == {"cases": 5, "arms": 10, "forms": 8}[selected] and all(line.endswith("    PASS") for line in held), out[-6000:]
    if selected != "arms":  # the kernel the profiler recorded under each call, at the end of its line
        kernels = sorted({line.rsplit("; ", 1)[1].split("    ")[0] for line in held})
        frost_routing.measured(f"model sample qwen_dense: the library's attention on drawn operands, {selected}: kernels", "; ".join(kernels))


QUANTISE_PROGRAM = """
import faulthandler, os, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
os.environ.setdefault("KINETO_LOG_LEVEL", "6")  # as the sample's program sets it: the profiler's own lines stay off standard error
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import tie_out, timing
from model_samples.providers import Quant, torch_ref
from model_samples.qwen_dense import QwenDense
from model_samples.weights import tile_scale_index

DEVICE, BF16, WIDTH = "cuda:0", torch.bfloat16, 5120
model = QwenDense.reduced()
failed = []


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"  {{name:<44}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


def planned(stack, rows):
    # a session of `rows` sequences on `stack` and the block of the head's quantise in its plan, its first use made
    text = model_samples.TextIO.synthetic(model.geometry.vocab)
    session = model_samples.Session(model, text, sequences=rows, stack=stack, device=DEVICE, capacity=8)
    block = session.resolve()["output_head.quantize"]
    block.first_use(rows, 1)
    return session, block


def traced(block, x, quant):
    # one call of the block under the profiler: what it returned, and the records of its entry's kernel
    outputs, records = [], []

    def step(index):
        outputs.append(block(x, quant))
        outputs[0].codes.sum().item()  # the host read a traced step ends in

    timing.trace_steps(step, 1, DEVICE, records=records)
    if not outputs:  # no kernel activity records on this build: the call alone
        step(0)
    return outputs[0], [record for record in records if record.name.startswith("cudnn_kernel_cutlass_frost_row_quantize_fp4_")]


def drawn(rows):
    # drawn rows under the seeded model's head scale and under one whose reciprocal is rounded: the block against the
    # quantisation at the kernel's rounding points, in the band of its row; and the launch against what the entry states
    _, block = planned("fe-entries", rows)
    facts = block.launch_facts(rows)
    for seed, scale in ((7, 8.0 / (448.0 * 6.0)), (11, 0.0205544)):
        x = (torch.randn((rows, WIDTH), generator=torch.Generator("cpu").manual_seed(seed + rows)) * 1.7).to(BF16).to(DEVICE)
        quant = Quant("nvfp4", scale)
        out, launches = traced(block, x, quant)
        twin = torch_ref.QuantizeBracket(None, None, None, {{}})
        expected = twin(x, quant)
        stats = tie_out.BlockStats("row_quantize_fp4")
        tie_out.BlockTap._judge(stats, out.tensors(), expected.tensors(), [], [], 0, twin)
        hold(f"{{rows}} rows, scale {{scale:.6g}}: the band", stats.ok and stats.outside == 0, stats.line())
        if launches:
            (launch,) = launches
            same = launch.name in facts.symbols and tuple(launch.shape) == tuple(facts.shape)
            hold(f"{{rows}} rows, scale {{scale:.6g}}: the launch", same, f"{{launch.name}} in grid {{launch.shape[0]}}, block {{launch.shape[1]}}, shared memory {{launch.shape[2]}} B")
        else:
            hold(f"{{rows}} rows, scale {{scale:.6g}}: the launch", True, "kernel not observed")


def exact():
    # a power-of-two scale and power-of-two block scales, rows that hold every rounding tie of the code grid at both signs:
    # the entry's codes are e2m1 of the exact quotient with ties to the even code, its block scales those powers of two
    rows, scale = 4, 2.0**-5
    even = {{0.25: 0, 0.75: 2, 1.25: 2, 1.75: 4, 2.5: 4, 3.5: 6, 5.0: 6}}  # the even code of the two around each midpoint
    x, want = torch.zeros((rows, WIDTH)), torch.zeros((rows, WIDTH), dtype=torch.uint8)
    bytes_wanted, ties = torch.zeros((rows, WIDTH // 16), dtype=torch.uint8), 0
    for r in range(rows):
        for block in range(WIDTH // 16):
            exponent = (block + r) % 9 - 6
            unit, first = 2.0**exponent, block * 16
            bytes_wanted[r, block] = (exponent + 5 + 7) * 8  # the E4M3 byte of unit x 32: a power of two, mantissa zero
            x[r, first], want[r, first] = 6.0 * unit, 7
            x[r, first + 1], want[r, first + 1] = 3.0 * unit, 5
            for j, middle in enumerate(even):
                for sign, at in ((1.0, 2 + 2 * j), (-1.0, 3 + 2 * j)):
                    x[r, first + at], want[r, first + at] = sign * middle * unit, even[middle] + (8 if sign < 0 else 0)
                    ties += 1
    _, block = planned("fe-entries", rows)
    out = block(x.to(BF16).to(DEVICE), Quant("nvfp4", scale))
    codes, scales = (tensor.cpu() for tensor in out.tensors())
    nibbles = torch.stack((codes & 0xF, codes >> 4), dim=-1).flatten(-2)
    off = int((nibbles != want).sum())
    hold("exact cells: the codes", off == 0 and ties == rows * (WIDTH // 16) * 14, f"{{ties:,}} ties judged, {{off:,}} codes not e2m1 of the exact quotient with ties to even")
    hold("exact cells: the block scales", torch.equal(scales, bytes_wanted), f"{{int((scales != bytes_wanted).sum()):,}} of {{scales.numel():,}} not their power of two")


def handover():
    # the two blocks of a session on the stack native, block by block: the head's logits with the padded rows of the scale
    # buffer as the quantise returned them, set to zero, and set to a pattern that is no finite value
    for rows in (1, 129):
        text = model_samples.TextIO.synthetic(model.geometry.vocab)
        session = model_samples.Session(model, text, sequences=rows, stack="native", device=DEVICE, capacity=8)
        session.plan_table()
        session.load()
        quantise, head, weights = session.plan["output_head.quantize"], session.plan["output_head"], session.weights
        x = (torch.randn((rows, WIDTH), generator=torch.Generator("cpu").manual_seed(100 + rows)) * 1.7).to(BF16).to(DEVICE)
        q = quantise(x, weights.head_quant)
        padded = torch.ones(q.tiled_scales.numel(), dtype=torch.bool, device=DEVICE)
        padded[tile_scale_index(rows, WIDTH // 16, DEVICE)] = False
        as_returned = head(q, weights.head).clone()
        results = []
        for pattern in (0x00, 0x7F):
            q.tiled_scales.view(-1)[padded] = pattern
            results.append(head(q, weights.head).clone())
        same = all(torch.equal(as_returned.view(torch.int16), other.view(torch.int16)) for other in results)
        finite = bool(torch.isfinite(as_returned.float()).all())
        hold(f"{{rows}} rows: the head behind the quantise", same and finite, f"{{int(padded.sum()):,}} padded scale bytes as returned, at zero and at 0x7F: {{as_returned.numel():,}} logits, the same bytes" if same else "the logits moved with the padded rows of the scale buffer")


try:
    selected = {selected!r}
    if selected.startswith("drawn"):
        drawn(int(selected.split()[1]))
        if selected == "drawn 1":
            exact()
    else:
        handover()
except NotImplementedError as error:
    say(f"[quantise] SKIP {{error}}")
    raise SystemExit(0)
say(f"[quantise] {{model_samples.check_environment().header()}}")
say("[quantise] FAIL" if failed else "[quantise] PASS")
raise SystemExit(1 if failed else 0)
"""


@pytest.mark.parametrize(
    "selected", [pytest.param("drawn 1", marks=pytest.mark.L0), pytest.param("drawn 6", marks=pytest.mark.L1), pytest.param("drawn 1024", marks=pytest.mark.L1)]
)
def test_the_head_quantise_on_drawn_operands_is_inside_its_band_and_launches_what_its_entry_states(selected):
    """The block of the output head's quantise on its entry, called on drawn operands (``QUANTISE_PROGRAM``, a fresh
    interpreter): at 1, 6 and 1,024 rows, under the seeded model's head scale and under one whose reciprocal is rounded,
    every block scale the byte of the kernel's rule and every code inside its bracket, and the one launch of a call in
    the shape and under the symbol the entry states.  In the cell of 1 row also the exact cells: under a power-of-two
    scale with power-of-two block scales, on four rows that hold every rounding tie of the code grid at both signs, the codes are
    ``e2m1`` of the exact quotient with ties to the even code -- written out in the program, not taken from the twin,
    whose low code is another byte at three of the seven midpoints."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the row of the output head's quantise claims compute capability 10.x")
    out = _program(
        QUANTISE_PROGRAM,
        "[quantise]",
        f"model sample qwen_dense: the head's quantise on drawn operands, {selected}",
        "run of the head's quantise",
        selected=selected,
    )
    held = [line for line in out.splitlines() if line.startswith("  ") and line.endswith(("    PASS", "    FAIL"))]
    assert len(held) == (6 if selected == "drawn 1" else 4) and all(line.endswith("    PASS") for line in held), out[-6000:]
    if selected == "drawn 1":
        assert "17,920 ties judged, 0 codes not e2m1 of the exact quotient with ties to even" in out, "every tie of the built rows was judged"
    # what the profiler recorded under each call, or that it recorded nothing: a launch that was not observed is uncovered, and the record says so
    launches = sorted({line.split(": the launch", 1)[1].rsplit("    ", 1)[0].strip() for line in held if ": the launch" in line})
    frost_routing.measured(f"model sample qwen_dense: the head's quantise on drawn operands, {selected}: the launch", "; ".join(launches))


@pytest.mark.L0
def test_the_heads_logits_do_not_move_with_the_padded_rows_of_the_scale_buffer():
    """The hand-over of the stack ``native``, block by block: the quantise's entry writes the block scales of the live rows
    into a buffer of whole bands of 128 rows that the adapter does not initialise, and the library's head multiply is
    handed that buffer as it is.  At 1 row and at 129 rows the head's logits are the same bytes with the padded rows as
    the adapter returned them, set to zero, and set to a pattern that is no finite value: nothing reads them."""
    _needs_the_library()
    out = _program(
        QUANTISE_PROGRAM, "[quantise]", "model sample qwen_dense: the head behind the quantise's scale buffer", "run of the hand-over", selected="handover"
    )
    held = [line for line in out.splitlines() if line.startswith("  ") and line.endswith(("    PASS", "    FAIL"))]
    assert len(held) == 2 and all(line.endswith("    PASS") for line in held), out[-6000:]


@pytest.mark.L1
def test_the_memory_sentence_holds_what_a_run_of_85_sequences_takes(sample):
    """``--stack fe-entries --sequences 85`` in a fresh interpreter, on compute capability 10.x: a run of many sequences holds,
    beyond its weights and its state, what its checks keep for every sequence, and the memory sentence counts it.  The run
    passes its checks; PyTorch's peak of allocated bytes is below the sentence; and it is within 5 % of the weights the
    plan holds, the state and what the family counts for the checks (``check_row_bytes``), formed here from the model's own
    functions for the plan of this GPU.  This cell is what holds the judge's own tensors -- two fp64 copies of a pool,
    their difference and its square -- to the count: they are alive inside one call, where no host case looks.
    The run takes about 8 GiB of device memory, so the cell is L1: at L0 the count is held by the host cases alone, and
    its largest term on a GPU is uncovered there.  Skipped by name on a class the stack's entries do not claim and
    where the sentence declines the GPU."""
    import re

    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the runs this count is held to are of the rows of compute capability 10.x: uncovered on this class, not passing")
    start = time.perf_counter()
    code, out, written = _fresh_interpreter(["--stack", "fe-entries", "--sequences", "85"])
    tagged = [line for line in out.splitlines() if line.startswith("[00] ")]
    verdict = tagged[-1] if tagged else "no output"
    frost_routing.measured("model sample qwen_dense run --stack fe-entries --sequences 85", f"{verdict}; {time.perf_counter() - start:.0f} s")
    if verdict.startswith("[00] SKIP"):
        assert " FAIL" not in out and "[00] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    unobserved = verdict.startswith("[00] RAN fe-entries stack (kernels not observed: ")
    assert code == 0 and (verdict == "[00] PASS" or unobserved) and " FAIL" not in out, out[-6000:]
    assert written == "", f"a seeded run writes nothing to standard output; it holds\n{written[-3000:]}"
    sentence = next(line.strip() for line in out.splitlines() if line.strip().startswith("this stack needs about "))
    assert "what they hold for the 84 sequences beyond the first); " in sentence, sentence
    need = float(sentence.split("this stack needs about ", 1)[1].split(" GiB", 1)[0])
    peak = float(out.split("GPU memory: PyTorch peak ", 1)[1].split(" GiB allocated", 1)[0])
    assert 0.0 < peak < need, f"PyTorch held {peak} GiB at its peak; the memory sentence states {need} GiB"
    # the arithmetic of the sentence's parts, without its allowances: the weights and the state of this GPU's plan, and the count
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import QwenDense

    request = re.search(r"decoding: (\d+) prompt tokens through the decode step, then (\d+) new tokens", out)
    capacity = int(request.group(1)) + int(request.group(2))  # the positions of the run: its prompt and its new tokens
    model = QwenDense.reduced(2)
    text = TextIO.synthetic(model.geometry.vocab)
    session = Session(model, text, sequences=85, stack="fe-entries", device=f"cuda:{torch.cuda.current_device()}", capacity=capacity)
    session.resolve()  # the tables of this GPU: nothing is built or loaded
    held = model.copy_bytes(session.uncopied_weights()) + model.stored_bytes(session.stored_weights())
    page = session.cache_page()
    state = model.state_bytes(85, capacity, **({} if page is None else {"page": page}))
    counted = (held + state + model.check_row_bytes(85, capacity)) / 2**30
    frost_routing.measured(
        "model sample qwen_dense run --stack fe-entries --sequences 85: memory",
        f"the sentence {need} GiB; PyTorch's peak {peak} GiB; counted {counted:.2f} GiB",
    )
    assert abs(peak / counted - 1.0) <= 0.05, (
        f"PyTorch held {peak} GiB at its peak; the weights held, the state and what the checks hold are {counted:.2f} GiB by the count "
        f"({held / 2**30:.2f} + {state / 2**30:.2f} + {model.check_row_bytes(85, capacity) / 2**30:.2f})"
    )


@pytest.mark.L1
def test_four_layer_run_passes_its_own_checks(sample, capsys):
    out = _run(sample, capsys, [*FE_CUBLAS_STACK, "--layers", "4"])  # in this process: the functional-validation stack, by its name
    assert "4 of 64 layers (3 linear-attention + 1 attention)" in out and "35 block calls per step" in out


VERIFY_PROGRAM = """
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


def say(text):
    print(text, file=sys.stderr, flush=True)


model = QwenDense.reduced()
text = model_samples.TextIO.synthetic(model.geometry.vocab)
common = dict(stack="fe-entries", device="cuda:0", capacity={capacity})
decode = model_samples.Session(model, text, sequences={sequences}, **common)
verify = model_samples.Session(model, text, sequences={sequences}, tokens={tokens}, share=decode, **common)
try:
    say(decode.plan_table([verify]))
    say(verify.resolve().table())
    say(census.table(verify.plan))
except NotImplementedError as error:
    say(f"[verify] SKIP {{error}}")
    raise SystemExit(0)
say(f"[verify] {{model_samples.check_environment().header()}}")
decode.load()
verify.load()
generator = torch.Generator().manual_seed(0)
ids = decode.prefill([torch.randint(0, model.geometry.vocab, (8,), generator=generator, dtype=torch.int32) for _ in range({sequences})])
for _ in range({steps}):
    ids = decode.step(ids)
against = tie_out.verify_checks(verify, decode)
say(against.text())
verify.trace(32)
own = tie_out.run_checks(verify, prompt_tokens=0)
say(own.text())
passed = against.ok and own.ok
if passed and own.unobserved:
    say(f"[verify] RAN fe-entries stack (kernels not observed: {{own.unobserved}})")
else:
    say("[verify] PASS" if passed else "[verify] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _program(program, tag, key, what, unobserved="RAN fe-entries stack (kernels not observed: ", whole_run=True, **fields):
    """A small program that drives the helper layer in a fresh interpreter (``program``, formatted with ``fields``): the
    run's lines.  ``tag`` starts its own lines (``[verify]``), ``key`` names the run in the routing record, ``what`` in a
    failure.  Skips where the plan declines the GPU; fails where a check failed or standard output is not empty.
    ``unobserved``: how the program's last line begins, behind its tag, where its kernels could not be observed.
    ``whole_run``: the program counts the verdict of the whole of its runs' own checks, and a line of them that ends
    ``FAIL`` fails here as every line does; without it those lines alone are left to the caller, who holds them by name."""
    import cudnn

    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    program = program.format(
        deadline=CHILD_SECONDS - 60,
        package_root=str(Path(cudnn.__file__).resolve().parent.parent),
        cudnn_file=cudnn.__file__,
        models=str(MODELS),
        whole_run=whole_run,
        **fields,
    )
    start = time.perf_counter()
    try:
        done = _gpu_program(program)
    except subprocess.TimeoutExpired as late:
        shown = [part.decode(errors="replace") if isinstance(part, bytes) else (part or "") for part in (late.stdout, late.stderr)]
        pytest.fail(f"the {what} did not end within {CHILD_SECONDS} s in a fresh interpreter\n--- stdout\n{shown[0][-6000:]}\n--- stderr\n{shown[1][-6000:]}")
    out = done.stderr
    tagged = [line for line in out.splitlines() if line.startswith(f"{tag} ")]
    verdict = tagged[-1] if tagged else f"no verdict (exit code {done.returncode})"
    versions = next((line[len(tag) + 1 :] for line in tagged if line.startswith(f"{tag} cuDNN Frontend ")), "no environment line")
    frost_routing.measured(key, f"{verdict}; {versions}; {time.perf_counter() - start:.0f} s")
    assert done.stdout == "", f"a run of the helper layer writes nothing to standard output; it holds\n{done.stdout[-3000:]}"
    if verdict.startswith(f"{tag} SKIP"):
        assert " FAIL" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    held = verdict == f"{tag} PASS" or verdict.startswith(f"{tag} {unobserved}")
    read = out if whole_run else "\n".join(_checks_of_runs(out.splitlines())[0])  # without the checks of the runs, where they are the caller's to hold
    assert done.returncode == 0 and held and " FAIL" not in read, out[-8000:]
    return out


def _verify(sequences, tokens, steps=23, capacity=40):
    """A decode session and a verify session of ``tokens`` tokens per sequence in a fresh interpreter (``VERIFY_PROGRAM``):
    the run's lines.  The decode run is a prompt of 8 tokens and ``steps`` steps behind it, in a state of ``capacity``
    positions."""
    key = f"model sample qwen_dense verify step, {sequences} x {tokens} tokens, stack fe-entries"
    return _program(VERIFY_PROGRAM, "[verify]", key, "verify run", sequences=sequences, tokens=tokens, steps=steps, capacity=capacity)


def _verify_asserts(out, sequences, tokens):
    several = f"{sequences} sequence{'s' if sequences > 1 else ''} x {tokens} tokens per sequence"
    assert f"stack fe-entries, {several}" in out, "the plan of a step of several tokens per sequence"
    assert (
        f"cudnn.GdnVerifyFused [PDL True, PDL_RELEASE True, TOKENS {tokens}]" in out
    ), "the fused verify entry in the form of its row, its tokens a field of it"
    assert f"verify against decode ({several}, " in out
    rows = [line for line in out.splitlines() if line.startswith("  tokens  ")]
    assert len(rows) == 2 and all(line.endswith("    PASS") for line in rows), "against the decode steps, and against the reference stack's verify steps"
    kept = next(line for line in out.splitlines() if line.startswith("  kept state  "))
    assert kept.endswith(("    PASS", "    REPORTED")), kept
    judged = [line for line in out.splitlines() if line.split()[:1] == ["linear_attention.step"] and "[band: gdn_step]" in line]
    assert len(judged) == 1 and judged[0].endswith("[band: gdn_step]  PASS") and "conv history equal; null slot untouched" in judged[0]
    assert "byte-identical on a second run from a fresh state    PASS" in out
    assert (
        "cudnn.GdnVerifyFused states replay-identical bytes and no batch invariance between one sequence and several" in out
    ), "what the entry states is printed"
    # the out-projection: the FP8 projection entry at the linear-attention layer's call where a row of the stack holds the rows of
    # this step on this class -- the kernel of that row range, stated whole -- and the multiply over a copy at the attention
    # layer's call; beyond those rows, and on a class the rows do not claim, the multiply over a copy at both call sites
    cc, rows = tuple(torch.cuda.get_device_capability()), sequences * tokens
    if cc[0] == 10:  # the attention preparation on its entry: one launch for all rows of the step, each at its own position and slot
        prepared = [line for line in out.splitlines() if line.split()[:1] == ["attention.prepare"] and "[band: " in line]
        assert len(prepared) == 1 and prepared[0].endswith("the rest of the pool untouched  [band: attention_prepare]  PASS"), prepared
        assert " 0 query and 0 key elements outside their band; gate rows equal; value rows equal; " in prepared[0]
    one, other = "projection.fp8.out at linear_attention.out", "projection.fp8.out at full_attention.out"
    if (cc == (10, 0) and rows <= 16) or (cc in ((10, 3), (10, 7)) and rows <= 32):
        split, stages = (2, 11) if cc == (10, 0) and rows <= 8 else (4, 7)
        tile = 8 if rows <= 8 else (16 if rows <= 16 else 32)
        kernel = (
            f"[SPLIT_K {split}, MMA_M 64, STAGES {stages}, TOKEN_TILE {tile}, TMEM_COLS 32, PREWAIT_WEIGHTS True, HOLD_TMEM True, PDL True, PDL_RELEASE True"
        )
        assert f"cudnn.Fp8ProjectionDecode {kernel}, OUT_FEATURES 5120, IN_FEATURES 6144]" in out, "the kernel of the step's rows, stated whole"
        for site in (one, other):
            judged = [line for line in out.splitlines() if line.strip().startswith(site + " ") and "[band: " in line]
            assert len(judged) == 1 and judged[0].endswith("[band: bf16_rounding]  PASS"), f"{site}: judged under the name of its call site"
        assert any(line.strip().startswith(other + " ") and line.endswith("fallback: bf16 copy of 8-bit weights") for line in out.splitlines())
        served = [line for line in out.splitlines() if line.strip().startswith("projection.fp8.out, as the call log of a traced step has it (1 calls): ")]
        assert len(served) == 1 and served[0].count(" x cudnn.Fp8ProjectionDecode #") == 1, "one call of a step from the entry's instance"
    else:
        assert "projection.fp8.out at " not in out, "one row at both call sites"
        assert any(line.split()[:1] == ["projection.fp8.out"] and line.endswith("fallback: bf16 copy of 8-bit weights") for line in out.splitlines())
    observed = [line for line in out.splitlines() if line.startswith("  kernels  ")]
    frost_routing.measured(
        f"model sample qwen_dense verify step, {sequences} x {tokens} tokens: the kernel check", "; ".join(line.split("    ")[-1] for line in observed)
    )


@pytest.mark.L0
def test_a_verify_step_on_the_fe_entries_stack_is_the_decode_steps_of_its_tokens_and_passes_its_kernel_check():
    """One sequence of six tokens.  The decode run's 32 tokens go through verify steps that keep 0 to 5 tokens in turn; every row is
    compared with the decode step of its token, the state of the kept tokens with the decode steps' state, the verify
    entry token by token with reference decode steps, and every launch of the traced verify steps with the plan.  Six
    rows are a row of the FP8 projection entry for the linear-attention layer's out-projection on compute capability
    10.x: on compute capability 10.0, 10.3 and 10.7 the kernel table counts 15 launches of a step on exact rows."""
    out = _verify(1, 6)
    _verify_asserts(out, 1, 6)
    assert "tokens kept behind the first: 0, 1, 2, 3, 4, 5" in out, "every number of tokens is kept once"
    assert "batch invariance  not applicable at 1 sequence" in out
    if _in_projection_class():  # every entry row of the stack serves this class
        counted = "  per step: 15 launches on 9 exact rows, checked one by one in the wiring order; the launches of 5 fallback calls and of the host path "
        assert counted + "are attributed by family\n" in out, "the count of a step under the kernel table of the verify plan"


@pytest.mark.L1
def test_a_verify_step_of_four_sequences_runs_each_sequence_alone_with_its_tokens():
    """Four sequences of six tokens, the last step shape the row of six tokens claims: one thread block per value head and
    sequence, and in the batch-invariance check one sequence alone with its six rows -- for which the verify entry takes
    another form, as its determinism row says (printed, never gated).  At 24 rows the out-projection is the multiply over
    a copy at both call sites on compute capability 10.0 (the rows of the projection entry end at 16 there) and the
    entry's row of 17 to 32 rows on 10.3 and 10.7."""
    out = _verify(4, 6)
    _verify_asserts(out, 4, 6)
    assert "batch invariance  one sequence alone vs among 4 (step t: sequence t mod 4)" in out
    assert "linear_attention.step equal (gated)" not in out, "the entry states no batch invariance: nothing is gated on it"


@pytest.mark.L1
def test_verify_steps_on_either_side_of_a_page_boundary_of_the_attention_cache_and_across_it():
    """Two sequences of six tokens over a decode run of 72 tokens: the verify steps keep 0 to 5 tokens in turn, so one of
    them starts at position 63 -- its first row the last of a sequence's first page, its other five on the second -- and
    keeps that first row alone: five rejected rows are written to the second page and written again by the step behind
    it.  The step in front of it fills positions 57 to 62 and keeps them all, and the one that starts at 52 rejects
    position 57, on the first page.  Every row is held against the decode step of its token and the kept state against
    the decode steps', as in the other verify cells; on compute capability 10.x the attention preparation's entry writes
    all twelve rows of a step in one launch, each to the slot of its position, and its pool is judged row by row."""
    schedule, start = [], 0  # the comparison's schedule, by its rule: each step starts behind the kept tokens of the one before it
    while start + 6 <= 72:
        schedule.append((start, len(schedule) % 6))
        start += schedule[-1][1] + 1
    assert schedule[16:19] == [(52, 4), (57, 5), (63, 0)] and len(schedule) == 21, "rejected rows on both pages, and a step across the boundary"
    out = _verify(2, 6, steps=64, capacity=80)
    _verify_asserts(out, 2, 6)
    assert "21 verify steps over 72 tokens of a run of 72 decode steps; tokens kept behind the first: " + ", ".join(str(kept) for _, kept in schedule) in out


@pytest.mark.L1
def test_a_verify_step_of_16_sequences_of_five_tokens_prepares_its_80_rows_in_one_launch():
    """16 sequences of five tokens, 80 rows of a step: past the rows of both projection entries, which are multiplies over
    copies there, and inside the 1,024 rows of the attention preparation's entry on compute capability 10.x -- one launch
    per step for all 80 rows, each sequence's rows on its own pages of the pool."""
    out = _verify(16, 5)
    _verify_asserts(out, 16, 5)
    if torch.cuda.get_device_capability()[0] == 10:
        stated = [
            line for line in out.splitlines() if line.strip().startswith("attention.prepare: cudnn.AttentionPrepareDecode [") and "; the entry states " in line
        ]
        assert len(stated) == 1 and "1 launch per step (1 call x 1 per call); the entry states grid (80, 28, 1), block (128, 1, 1)" in stated[0], stated


def _header(lines, tag):
    """The header of a run among the lines of its standard error: the first line that begins with the run's tag.  Standard
    error is not the sample's alone -- a library may print a warning there before the sample's first line -- so the header
    is found, never taken to be line 0."""
    tagged = [line for line in lines if line.startswith(tag)]
    assert tagged, f"no line of the run begins with {tag}: the run printed no header"
    return tagged[0]


def _in_front_of_the_verdict(lines, tag):
    """The line of a run that stands directly in front of its verdict, the last line that begins with the run's tag.  As
    for the header, the place is counted from a line of the run and never from the end of standard error: a library
    may print there behind the sample's last line (at interpreter exit)."""
    verdict = max((index for index, line in enumerate(lines) if line.startswith(tag)), default=0)
    assert verdict, f"no line of the run stands in front of a line that begins with {tag}"
    return lines[verdict - 1]


#: the line in front of the verdict of a run with draft tokens whose drafter's plan has no kernel row: every stack but the
#: two checked ones, and those on a GPU class the kernel rows of the drafter's table do not serve
DRAFTER_ON_CHAINS = (
    "[02] the drafter ran on reference blocks: none of its blocks was compared with a provider (the drafter's table names no kernel for them in this run)"
)
#: what the cells of a run with draft tokens read a run's lines between: a line in front of the run and one behind it, as a
#: library prints them on standard error at import and at interpreter exit
NOT_THE_SAMPLES = ("a line on standard error in front of the run: a library's, at import", "a line on standard error behind the run: a library's, at exit")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_header_of_a_run_is_found_behind_a_line_a_library_printed_first():
    """A run's lines are read from standard error, and standard error is not the sample's alone: a library may print a
    warning there before the sample's first line (seen in a fresh interpreter on one host: the sample ended in ``PASS``
    and the cell that took line 0 for its header failed).  The header is the first line with the run's tag."""
    header = "[02] qwen_dense speculative decode | reduced model: 2 of 64 layers (1 linear-attention + 1 attention); acceptance is scheduled, not measured"
    run = [header, "[02] planning: an entry of this stack builds its kernel now", "served by (decided before the load)", "[02] PASS"]
    warning = ["/site-packages/a_library/__init__.py:12: UserWarning: a library says something at import", "  warnings.warn(text)"]
    assert _header(run, "[02] ") == header
    assert _header(warning + run, "[02] ") == header, "two lines of a library in front of the run"
    assert _header(run[:1] + warning + run[1:], "[02] ") == header and _header(["[00] a line of the other kind of run", *run], "[02] ") == header
    assert _header(["a library's line that quotes [02] PASS in passing", *run], "[02] ") == header, "a line of the run BEGINS with the tag"
    with pytest.raises(AssertionError, match=r"no line of the run begins with \[02\] : the run printed no header"):
        _header(warning, "[02] ")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_line_in_front_of_the_verdict_is_found_where_a_library_printed_last():
    """The other end of a run's lines.  A cell that holds the line in front of the verdict counts from the verdict -- the
    last line with the run's tag -- and not from the end of standard error, where a library may print behind the
    sample's last line (seen with an interpreter made to print its import times: the sample ended in ``PASS`` and the
    cell that took the second line from the end failed).  Directly in front: no line of the run is skipped."""
    last = DRAFTER_ON_CHAINS
    run = ["[02] qwen_dense speculative decode | reduced model", "  ids  ids hash 11bfb9f9bcf5, plain 11bfb9f9bcf5    PASS", last, "[02] PASS"]
    behind = ["a line a library prints when the interpreter exits", "  and its second line"]
    assert _in_front_of_the_verdict(run, "[02] ") == last
    assert _in_front_of_the_verdict(run + behind, "[02] ") == last, "two lines of a library behind the verdict"
    assert _in_front_of_the_verdict(behind + run + behind[:1], "[02] ") == last
    assert _in_front_of_the_verdict([*run[:-1], "a line between the two", run[-1]], "[02] ") == "a line between the two", "nothing is skipped"
    for nothing_in_front in (behind, run[-1:], []):
        with pytest.raises(AssertionError, match=r"no line of the run stands in front of a line that begins with \[02\] "):
            _in_front_of_the_verdict(nothing_in_front, "[02] ")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_run_in_this_process_leaves_nothing_of_itself_behind(capsys):
    """A host case, no GPU, with the collector switched off so that nothing but the helper frees a cycle.  What a run
    holds sits in a reference cycle, as its sessions do.  A run that returns hands back its exit code and both streams,
    and what it held is gone.  A run that raises -- here from a failure raised two calls down -- is raised as it was, and
    while the test still holds that failure with its traceback, as pytest does behind a failed cell, what the run held
    is gone as well: the object a frame of the run held, and the one a frame of the failure it was raised from held."""

    class Held:  # what a run holds while it runs: a session, and through it weights and states on the GPU
        def __init__(self):
            self.plan = [self]  # a session's plan knows its session

    kept = []

    def load(session):
        drafter = Held()
        kept.append(weakref.ref(drafter))
        raise MemoryError("out of memory while the drafter is loaded")

    class Program:
        @staticmethod
        def main(arguments):
            session = Held()
            kept.append(weakref.ref(session))
            if arguments == ["--returns"]:
                print("[00] PASS", file=sys.stderr)
                print("generated text")
                return 0
            try:
                load(session)
            except MemoryError as inner:
                raise RuntimeError("the run died") from inner

    collecting = gc.isenabled()
    gc.disable()
    try:
        assert _in_this_process(Program, capsys, ["--returns"]) == (0, "[00] PASS\n", "generated text\n")
        assert len(kept) == 1 and kept[0]() is None, "nothing the run held is alive behind a run that returned"
        del kept[:]
        with pytest.raises(RuntimeError, match="the run died") as failure:
            _in_this_process(Program, capsys, [])
        assert isinstance(failure.value.__cause__, MemoryError) and failure.traceback, "the failure is raised as it was, with the one it was raised from"
        assert len(kept) == 2 and [held() for held in kept] == [None, None], "nothing the run held is alive behind its failure"
    finally:
        if collecting:
            gc.enable()


NO_FILE_LOCK = "this platform has no advisory file lock: a program takes no turn on it"
#: The lock file of the card the host cases of a turn state, as ``model_sample_gpu_turn`` names it.
TURN_LOCK = "cudnn-frontend-tests-gpu-a-made-up-card.lock"

#: A stand-in for a GPU program in the host cases of a turn: no GPU, no model.  It writes its start and its end to a file.
#: The first one ends when the second process's program has started beside it, or when the file ``waits`` is there: the
#: second process writes it when it waits for its turn.  ``waits`` empty: the first one ends behind the second one's start.
TURN_PROGRAM = """
import os, time


def note(word):
    with open({log!r}, "a") as lines:
        lines.write({name!r} + " " + word + "\\n")


note("start")
if {name!r} == "first":
    deadline = time.monotonic() + 120
    while not ("second start" in open({log!r}).read() or os.path.exists({waits!r})) and time.monotonic() < deadline:
        time.sleep(0.05)
note("end")
"""

#: The other pytest process of those cases, without pytest: it loads the helper by its path, states the card and the
#: directory of the case and runs the first program inside its turn -- to the program's end, or, where it ``dies``, until
#: the second process waits for its turn: then it is killed with the turn held and its program running.
TURN_OTHER_PROCESS = """
import importlib.util, os, signal, subprocess, sys, time

spec = importlib.util.spec_from_file_location("model_sample_gpu_turn", {helper!r})
turn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(turn)
turn.card, turn.directory = (lambda: {card!r}), (lambda: {directory!r})
with turn.turn() as held:
    assert held, "the first process holds the turn"
    if {dies!r}:
        subprocess.Popen([sys.executable, "-c", {first!r}], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 120
        while not (os.path.exists({waits!r}) or os.path.exists({log!r}) and "second start" in open({log!r}).read()) and time.monotonic() < deadline:
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGKILL)
    code = subprocess.run([sys.executable, "-c", {first!r}]).returncode
raise SystemExit(code)
"""


def _turns_among(monkeypatch, tmp_path, workers, shared, card, wait):
    """The configuration a host case of a turn states: ``workers`` of a pytest-xdist run, a GPU declared ``shared`` (None:
    the variable is not set) and no per-test deadline -- variables, which a process that this one starts has as well --
    and, in this process, the ``card`` it sees, the lock file in ``tmp_path`` and ``wait`` seconds as the longest that a
    test waits.  The count of this process's turns starts at nothing, and so does what the test has waited.  Returns
    the list the record of the job log is written to."""
    for name, value in (("PYTEST_XDIST_WORKER_COUNT", workers), ("CUDNN_TEST_SHARED_GPU", shared), ("CUDNN_TEST_TIMEOUT", None)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    record = []
    monkeypatch.setattr(gpu_turn, "card", lambda: card)
    monkeypatch.setattr(gpu_turn, "directory", lambda: str(tmp_path))
    monkeypatch.setattr(gpu_turn, "WAIT_SECONDS", wait)
    monkeypatch.setattr(gpu_turn, "_count", {name: type(value)() for name, value in gpu_turn._count.items()})
    monkeypatch.setattr(gpu_turn, "_spent", {"test": "", "seconds": 0.0})
    monkeypatch.setattr(frost_routing, "measured", lambda key, text: record.append((key, text)))  # the made-up programs stay out of the routing record
    return record


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.skipif(gpu_turn.fcntl is None, reason=NO_FILE_LOCK)
@pytest.mark.parametrize("dies", [False, True], ids=["ends", "dies"])
def test_a_gpu_program_starts_when_the_program_of_another_process_has_ended_or_that_process_has_died(dies, monkeypatch, tmp_path, capfd, request):
    """The turn between two processes, without a GPU: four workers are stated on a made-up card that holds three programs,
    and the programs are stand-ins that write their start and their end to one file.  Another process takes its turn
    through the helper and starts the first program; this process then starts the second one the way every cell does
    (``_gpu_program``).  The first program ends when the second process waits for its turn, or when the second program
    has started beside it: without a turn that start comes first, and the file holds it in front of the first one's end.
    With the turn the file holds the first program from its start to its end, then the second; the wait is said on
    standard error by the test that waits, with its bound, and is counted in the record of the job log.
    Where the other process is killed with its turn held and its program still running, the turn is not left behind:
    the second process, which waited for it, has it, and its program starts beside the first, which ends behind that
    start."""
    log, waits = tmp_path / "log", tmp_path / "waits"
    card = ("a-made-up-card", 4 * gpu_turn.PROGRAM_BYTES - 1)
    record = _turns_among(monkeypatch, tmp_path, "4", None, card, wait=120)  # a host budget for a case that fails; none is waited out
    say = gpu_turn.say

    def say_and_tell(line):
        say(line)
        if ": waits for its turn on the GPU" in line:
            waits.write_text(line)

    monkeypatch.setattr(gpu_turn, "say", say_and_tell)
    first = TURN_PROGRAM.format(log=str(log), name="first", waits="" if dies else str(waits))
    other = TURN_OTHER_PROCESS.format(helper=gpu_turn.__file__, card=card, directory=str(tmp_path), dies=dies, first=first, waits=str(waits), log=str(log))
    process = subprocess.Popen([sys.executable, "-c", other], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 120  # a host budget: two interpreters start
        while not (log.exists() and log.read_text()) and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        started = log.exists() and log.read_text() == "first start\n"
        if started:
            done = _gpu_program(TURN_PROGRAM.format(log=str(log), name="second", waits=""))
            process.wait(timeout=120)
            deadline = time.monotonic() + 120
            while "first end" not in log.read_text() and time.monotonic() < deadline:  # the first program, where it outlives its process
                time.sleep(0.05)
    finally:
        if process.poll() is None:
            process.kill()
        printed = process.communicate()[0]
    assert started, f"the other process did not start its program inside its turn\n{printed}"
    assert done.returncode == 0 and done.stdout == "" and done.stderr == "", done.stderr
    lines, said = log.read_text().splitlines(), capfd.readouterr().err
    if dies:
        beside = lines[:2] == ["first start", "second start"] and sorted(lines[2:]) == ["first end", "second end"]
        assert beside, f"the second program starts when the process that held the turn has died\n{lines}"
        assert process.returncode == -signal.SIGKILL, printed
    else:
        assert lines == ["first start", "first end", "second start", "second end"], f"the second program starts when the first has ended\n{lines}"
        assert process.returncode == 0, printed
    who = re.escape(f"{request.node.nodeid} ({gpu_turn._process()})")
    waits_and_waited = (
        rf"\[gpu-turn\] {who}: waits for its turn on the GPU, at most 120 s \(.+{re.escape(TURN_LOCK)}\)\n",
        rf"\[gpu-turn\] {who}: waited \d+ s for its turn on the GPU\n",
    )
    assert re.fullmatch("".join(waits_and_waited), said), f"the test that waits says that it waits, and how long it waited; it said\n{said}"
    counted = rf"1 asked; 1 waited, \d+ s in all, the longest \d+ s: {re.escape(request.node.nodeid)}; 0 ran without a turn"
    assert len(record) == 1 and record[0][0] == f"model sample: its GPU programs in turns, {gpu_turn._process()}", record
    assert re.fullmatch(counted, record[0][1]), record


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.skipif(gpu_turn.fcntl is None, reason=NO_FILE_LOCK)
@pytest.mark.parametrize(
    "workers, shared, programs, short, takes",
    [
        (None, None, 1, 1, False),
        ("1", None, 1, 1, False),
        ("4", None, 4, 0, False),
        ("4", None, 4, 1, True),
        ("2", None, 2, 1, True),
        (None, "1", gpu_turn.SHARED_GPU_PROCESSES, 0, False),
        (None, "1", gpu_turn.SHARED_GPU_PROCESSES, 1, True),
        ("8", "1", 8, 0, False),
        ("8", "1", 8, 1, True),
        ("4", None, None, 0, False),
    ],
    ids=[
        "one-process",
        "one-worker",
        "four-workers-on-a-card-of-four-programs",
        "four-workers-on-a-card-one-byte-short-of-four-programs",
        "two-workers-on-a-card-one-byte-short-of-two-programs",
        "shared-on-a-card-of-the-programs-counted",
        "shared-on-a-card-one-byte-short-of-them",
        "shared-eight-workers-on-a-card-of-eight-programs",
        "shared-eight-workers-on-a-card-one-byte-short-of-eight-programs",
        "four-workers-and-no-gpu-that-states-an-id",
    ],
)
def test_a_gpu_program_takes_a_turn_only_among_several_processes_on_a_card_that_cannot_hold_a_program_of_each(
    workers, shared, programs, short, takes, monkeypatch, tmp_path, capfd
):
    """The rule of a turn, without a GPU, on stated configurations: the workers of a pytest-xdist run, a GPU declared
    shared, and a made-up card whose total memory is that of ``programs`` programs, less ``short`` bytes.  One process
    takes no turn on any card; several take none on a card that holds a program of each, and one where a byte is
    missing; a GPU declared shared counts the processes of ``SHARED_GPU_PROCESSES``, or the workers where they are more.
    Both ways a cell runs a program are held: the fresh interpreter (a stand-in for it) and the run in this process.
    Where no turn is needed, none is asked for: the lock of the card is held here by another descriptor for the length
    of the case, and each program runs at once all the same, says nothing and counts nothing.  Where one is needed,
    the lock is held while the program runs -- another descriptor does not get it -- and is free behind it."""
    fcntl = gpu_turn.fcntl
    card = None if programs is None else ("a-made-up-card", programs * gpu_turn.PROGRAM_BYTES - short)
    record = _turns_among(monkeypatch, tmp_path, workers, shared, card, wait=1)  # a turn wrongly asked for ends the case in a second, said
    lock = tmp_path / TURN_LOCK

    def free():
        """Whether another descriptor gets the lock of the card at this moment."""
        descriptor = os.open(lock, os.O_RDONLY | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        finally:
            os.close(descriptor)
        return True

    during = []

    class Program:
        @staticmethod
        def main(arguments):
            during.append(free())
            return 0

    monkeypatch.setattr(subprocess, "run", lambda *_, **__: during.append(free()) or subprocess.CompletedProcess([], 0, stdout="", stderr=""))
    assert gpu_turn.needed() == takes, "the rule"
    another = os.open(lock, os.O_RDONLY | os.O_CREAT, 0o600)
    try:
        if not takes:
            fcntl.flock(another, fcntl.LOCK_EX)
        assert _gpu_program("").returncode == 0
        code, said, _ = _in_this_process(Program, capfd, [])
    finally:
        os.close(another)
    assert code == 0 and "[gpu-turn]" not in said + capfd.readouterr().err, "no program waited"
    assert during == [False, False], "both programs ran with the lock of the card held: by their turns, or by the other descriptor"
    assert free(), "no turn is left behind"
    counts = ["1 asked; 0 waited, 0 s in all; 0 ran without a turn", "2 asked; 0 waited, 0 s in all; 0 ran without a turn"]
    assert [text for _, text in record] == (counts if takes else []), record


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.skipif(gpu_turn.fcntl is None, reason=NO_FILE_LOCK)
def test_a_wait_for_a_turn_ends_at_its_bound_and_the_program_runs_without_one(monkeypatch, tmp_path, capfd, request):
    """What bounds a wait, without a GPU: four workers stated on a made-up card that holds three programs, the lock of the
    card held by another descriptor that never gives it back, and one second as the longest that a test waits.  The
    program -- a stand-in for the fresh interpreter -- waits that second and then runs without a turn; the test that
    waits says both on standard error, and the record of the job log counts a program that ran without one.  The next
    program of the same test does not wait a second time: the bound is that of the test's waits together.  It is the
    smaller of ``WAIT_SECONDS`` and ``WAIT_SHARE`` of a per-test deadline that is set.  A turn asked for inside a turn
    waits for nothing: this process holds it.  A lock file that cannot be opened, and a platform without the lock, leave
    the program to run as it did before there were turns -- the first says so."""
    fcntl = gpu_turn.fcntl
    card = ("a-made-up-card", 4 * gpu_turn.PROGRAM_BYTES - 1)
    record = _turns_among(monkeypatch, tmp_path, "4", None, card, wait=1)
    lock, who = tmp_path / TURN_LOCK, f"{request.node.nodeid} ({gpu_turn._process()})"
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: ran.append(len(ran)) or subprocess.CompletedProcess([], 0, stdout="", stderr=""))
    for deadline, bound in (("0", 1), ("2", 2 * gpu_turn.WAIT_SHARE), ("1500", 1)):
        monkeypatch.setenv("CUDNN_TEST_TIMEOUT", deadline)
        assert gpu_turn.wait_seconds() == pytest.approx(bound), deadline
    monkeypatch.delenv("CUDNN_TEST_TIMEOUT")
    assert gpu_turn.wait_seconds() == 1

    with gpu_turn.turn() as outer:
        with gpu_turn.turn() as inner:
            pass
    assert (outer, inner) == (True, False) and capfd.readouterr().err == "", "a turn inside a turn"

    another = os.open(lock, os.O_RDONLY)
    try:
        fcntl.flock(another, fcntl.LOCK_EX)
        assert _gpu_program("").returncode == 0 and ran == [0]
        first = capfd.readouterr().err
        assert _gpu_program("").returncode == 0 and ran == [0, 1]
        second = capfd.readouterr().err
    finally:
        os.close(another)
    without = "runs without a turn, none came within the {} s its test may still wait"
    assert first == f"[gpu-turn] {who}: waits for its turn on the GPU, at most 1 s ({lock})\n[gpu-turn] {who}: {without.format(1)}\n"
    assert second == f"[gpu-turn] {who}: {without.format(0)}\n", "the test has waited its second: its next program asks once and runs"
    counted = rf"3 asked; 1 waited, \d+ s in all, the longest \d+ s: {re.escape(request.node.nodeid)}; 2 ran without a turn"
    assert len(record) == 2 and re.fullmatch(counted, record[1][1]), record

    monkeypatch.setattr(gpu_turn, "directory", lambda: str(tmp_path / "no such directory"))
    assert _gpu_program("").returncode == 0 and ran == [0, 1, 2]
    said = capfd.readouterr().err
    assert said.startswith(f"[gpu-turn] {who}: runs without a turn, the lock file ") and said.count("\n") == 1, said
    assert len(record) == 3 and record[2][1].endswith("; 3 ran without a turn"), record

    monkeypatch.setattr(gpu_turn, "fcntl", None)
    assert not gpu_turn.needed()
    assert _gpu_program("").returncode == 0 and ran == [0, 1, 2, 3] and capfd.readouterr().err == "" and len(record) == 3


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.skipif(gpu_turn.fcntl is None, reason=NO_FILE_LOCK)
def test_the_lock_file_of_a_turn_is_its_owners_alone_and_a_program_whose_process_cannot_open_it_runs_without_a_turn(monkeypatch, tmp_path, capfd, request):
    """The lock file a turn makes, without a GPU: four workers stated on a made-up card that holds three programs.  The
    file is its owner's alone: it has no bit of the group and none of the world, made under a process mask that keeps
    every bit a creation asks for.  So a process of another account cannot open it.  That process is stood in for
    twice: by an ``os.open`` that refuses the lock file with the error the operating system has for a file of another
    account, and -- where this process is not the superuser, whom no mode refuses -- by a lock file without a
    permission bit, which the operating system itself refuses.  Each time the program runs all the same, without a
    turn; the test says so on standard error, with the file and the reason, and the record of the job log counts a
    program that ran without one.  The helper changes no mode: the file is opened as it is found."""
    card = ("a-made-up-card", 4 * gpu_turn.PROGRAM_BYTES - 1)
    record = _turns_among(monkeypatch, tmp_path, "4", None, card, wait=1)
    lock, who = tmp_path / TURN_LOCK, f"{request.node.nodeid} ({gpu_turn._process()})"
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: ran.append(len(ran)) or subprocess.CompletedProcess([], 0, stdout="", stderr=""))
    mask = os.umask(0)  # every bit a creation asks for is kept: the mode of the file is the one the helper asks for
    try:
        assert not lock.exists() and _gpu_program("").returncode == 0 and ran == [0] and capfd.readouterr().err == ""
    finally:
        os.umask(mask)
    mode = stat.S_IMODE(lock.stat().st_mode)
    assert mode & stat.S_IRUSR and not mode & (stat.S_IRWXG | stat.S_IRWXO), f"the lock file a turn made has the mode {mode:03o}"
    assert [text for _, text in record] == ["1 asked; 0 waited, 0 s in all; 0 ran without a turn"], record

    refused = f"[gpu-turn] {who}: runs without a turn, the lock file {lock} cannot be opened ({os.strerror(errno.EACCES)})\n"
    opened = os.open

    def of_another_account(path, *arguments, **named):
        if os.fspath(path) == str(lock):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(lock))
        return opened(path, *arguments, **named)

    monkeypatch.setattr(os, "open", of_another_account)
    try:
        assert _gpu_program("").returncode == 0 and ran == [0, 1]
    finally:
        monkeypatch.setattr(os, "open", opened)
    assert capfd.readouterr().err == refused, "the program ran, and its test says that it took no turn and why"
    assert len(record) == 2 and record[1][1] == "2 asked; 0 waited, 0 s in all; 1 ran without a turn", record
    asked = 2
    if os.geteuid() != 0:
        lock.chmod(0)
        try:
            assert _gpu_program("").returncode == 0 and ran == [0, 1, 2]
        finally:
            lock.chmod(mode)
        assert capfd.readouterr().err == refused, "the operating system's own refusal reads the same"
        asked = 3
        assert len(record) == 3 and record[2][1] == "3 asked; 0 waited, 0 s in all; 2 ran without a turn", record
    assert stat.S_IMODE(lock.stat().st_mode) == mode, "no mode was changed by a turn"
    assert _gpu_program("").returncode == 0 and len(ran) == asked + 1 and capfd.readouterr().err == "", "... and the next program of its owner takes its turn"
    assert record[-1][1] == f"{asked + 1} asked; 0 waited, 0 s in all; {asked - 1} ran without a turn", record


PAGED_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, timing
from model_samples.providers import AttentionParams, torch_ref
from model_samples.qwen_dense import QwenDense
from model_samples.state import DecodeState

PAGE, SEQUENCES, FIRST, LAST = 64, 2, 60, 68  # the traced steps: positions 60 to 68, across the first page boundary


def say(text):
    print(text, file=sys.stderr, flush=True)


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


failed = []


def hold(name, held, text):
    say(f"  {{name:<10}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


device = torch.device("cuda:0")
model = QwenDense.reduced()  # the published widths: 24 query heads, 4 key / value heads of 256, a rotary part of 64
g, shapes, kinds = model.geometry, model.state_shapes(), ("full_attention",)
heads, width, capacity, pages = g.attn_kv_heads, g.attn_head_dim, LAST + 4, 2
generator = torch.Generator().manual_seed(0)


def draw(*shape, scale=1.0):
    return (scale * torch.randn(*shape, generator=generator)).to(torch.bfloat16).to(device)


params = AttentionParams(g.attn_heads, heads, width, g.rotary_dim, g.rope_theta, draw(width, scale=0.02), draw(width, scale=0.02))
rows = [draw(SEQUENCES, g.in_projection("full_attention")[0]) for _ in range(capacity)]  # an in-projection's row of every sequence, per position


def step(cache, position, tokens=1):
    # the two reference chains of an attention layer on one cache: the preparation writes the position, the core reads up to it
    if tokens > 1:
        row = torch.stack(rows[position : position + tokens], dim=1).flatten(0, 1)  # sequence by sequence
        q, gate = torch_ref.attention_prepare_tokens(row, cache, position, tokens, params, g.norm_eps, torch.float64)
        return q, gate, torch_ref.attention_tokens(q, cache, position, tokens, torch.float64)
    q, gate = torch_ref.attention_prepare(rows[position], cache, position, params, g.norm_eps, torch.float64)
    return q, gate, torch_ref.attention(q, cache, position, torch.float64)


plain = DecodeState(kinds, SEQUENCES, capacity, shapes, device)
paged = DecodeState(kinds, SEQUENCES, capacity, shapes, device, page=PAGE)
flat, cache, table = plain.layers[0], paged.layers[0], paged.table
say(f"[paged] {{model_samples.check_environment().header()}}")
say(f"[paged] the attention preparation and the attention core of the reference chain on a paged cache: {{SEQUENCES}} sequences, pool "
    f"{{list(cache.pool.shape)}}, positions 0 to {{LAST}}, the steps at {{FIRST}} to {{LAST}} under the profiler")
equal = sum(all(same(a, b) for a, b in zip(step(cache, position), step(flat, position))) for position in range(FIRST))
theirs = [step(flat, position) for position in range(FIRST, LAST + 1)]
mine, launches = [], []


def traced(index):
    mine.append(step(cache, FIRST + index))
    mine[-1][2][0, :4].tolist()  # the host read that ends a step


trace, missing = timing.trace_steps(traced, LAST + 1 - FIRST, device, records=launches)
equal += sum(all(same(a, b) for a, b in zip(own, other)) for own, other in zip(mine, theirs))
hold("outputs", equal == LAST + 1, f"queries, gates and attention outputs of {{equal}} of {{LAST + 1}} steps are the bytes of the same step on the plain cache")
# the pool, read by arithmetic written here: position p of sequence i is row p % 64 of page i * pages + p // 64, keys then values
rows_equal = behind = 0
for sequence in range(SEQUENCES):
    for position in range(pages * PAGE):
        row = cache.pool[sequence * pages + position // PAGE, :, position % PAGE]
        if position <= LAST:
            rows_equal += int(same(row[:, :width], flat.k[sequence, :, position]) and same(row[:, width:], flat.v[sequence, :, position]))
        else:
            behind += int(bool(row.any()))
hold("pool", rows_equal == SEQUENCES * (LAST + 1) and behind == 0,
     f"{{rows_equal}} of {{SEQUENCES * (LAST + 1)}} rows of the pool hold the plain cache's key and value row of their position; {{behind}} of the "
     f"{{SEQUENCES * (pages * PAGE - LAST - 1)}} rows behind position {{LAST}} hold anything")
reads = 0
for count in (1, 63, 64, 65, LAST + 1):
    for dtype in (torch.bfloat16, torch.float64):
        k = torch.stack([cache.pool[sequence * pages + p // PAGE, :, p % PAGE, :width] for sequence in range(SEQUENCES) for p in range(count)])
        v = torch.stack([cache.pool[sequence * pages + p // PAGE, :, p % PAGE, width:] for sequence in range(SEQUENCES) for p in range(count)])
        k, v = (t.view(SEQUENCES, count, heads, width).transpose(1, 2).to(dtype) for t in (k, v))
        reads += int(torch.equal(cache.keys(count, dtype), k) and torch.equal(cache.values(count, dtype), v))
hold("accessors", reads == 10, f"keys and values of the first 1, 63, 64, 65 and {{LAST + 1}} positions, in bf16 and in fp64: {{reads}} of 10 reads are the pool's rows")
chain = torch.stack([torch.cat(torch_ref.rope_cos_sin(position, g.rotary_dim, g.rope_theta, device)) for position in range(capacity)])
hold("cos / sin", same(table.cos_sin, chain), f"the table's row of each of {{capacity}} positions is what the chain forms for that position on this device, bit for bit")
# the unit of the attention preparation's band, on this device: the exact power of two for every binade of a bf16 value (a
# power function on a CUDA device is not: a unit that is one fp64 unit low refuses an element exactly one unit away)
binades = range(-125, 128)
units = torch_ref.bf16_unit(torch.tensor([2.0**e for e in binades], dtype=torch.float64).to(device)).cpu()
hold("unit", units.tolist() == [2.0 ** (e - 7) for e in binades], f"the bf16 unit of the band of the attention preparation is the exact power of two in each of {{len(binades)}} binades")
# a step of three tokens per sequence across the boundary: positions 62 to 64, on states of that layout
several = [DecodeState(kinds, SEQUENCES, capacity, shapes, device, tokens=3, **layout) for layout in ({{}}, {{"page": PAGE}})]
for position in range(62):
    for state in several:
        step(state.decode_layers[0], position)
pair = [step(state.layers[0], 62, tokens=3) for state in several]
_, positions, slots = several[1].layers[0].at(62)
tables = positions.tolist() == [[62, 63, 64] * SEQUENCES] * 3 and slots.tolist() == [s * pages * PAGE + p for s in range(SEQUENCES) for p in (62, 63, 64)]
hold("verify", all(same(a, b) for a, b in zip(*pair)) and tables,
     "a step of 3 tokens per sequence at positions 62 to 64: the plain cache's bytes; its table rows name those positions and their slots")
ids = {{}}
for record in launches:
    ids[census.canonical(record)] = ids.get(census.canonical(record), 0) + 1
unnamed = sorted({{record.name[:80] for record in launches if not census.canonical(record)}})
if not launches:
    say(f"  kernels    not observed: {{missing}}")
else:
    counted = ", ".join(f"{{name or 'NO ID'}} {{count}}" for name, count in sorted(ids.items()))
    gathers, nameless = ids.get("embedding_gather", 0), ids.get("", 0)
    foreign = sum(count for name, count in ids.items() if name not in ("pytorch", "cublas", "copy", "embedding_gather", ""))
    hold("kernels", gathers == nameless == foreign == 0,
         f"{{len(launches)}} records of {{LAST + 1 - FIRST}} steps on the pool: {{counted}}; {{gathers}} with the id of a step's embedding lookup, "
         f"{{nameless}} unnamed{{'' if not unnamed else ' (' + '; '.join(unnamed) + ')'}}, {{foreign}} with an id outside the chains' families")
if failed:
    say("[paged] FAIL")
elif not launches:
    say(f"[paged] RAN (kernels not observed: {{missing}})")
else:
    say("[paged] PASS")
raise SystemExit(1 if failed else 0)
"""


@pytest.mark.L0
def test_the_reference_chains_on_a_paged_cache_give_the_plain_caches_bytes_and_launch_no_gather():
    """The paged attention cache of a state (``state.PagedKvCache``) under the two reference chains of an attention layer,
    on the device, at the published widths and two sequences -- the layout a run builds where the attention preparation's
    entry serves, here under the chains alone.  A small program in a fresh interpreter runs the attention preparation and the attention core at
    positions 0 to 68 on a plain cache and on a paged one, the steps at 60 to 68 of the paged one under the profiler:

    * the queries, gates and attention outputs of every step are the plain cache's bytes;
    * the pool, read by index arithmetic written in the program, holds the plain cache's key and value row of every
      position, and the accessors return those rows;
    * the cos / sin table of the state is, row for row, what the chain forms for that position on this device;
    * the bf16 unit of the attention preparation's band is the exact power of two on this device, in every binade;
    * a step of three tokens per sequence across positions 62 to 64 gives the plain cache's bytes;
    * no kernel the chains launch on the pool has the id of a step's embedding lookup, and none is unnamed: a gather
      through an index tensor would be counted as the embedding's launch by the kernel check of every stack.

    The chains are PyTorch's, so no row of the family declines a GPU here; the cell is gated all the same.  It runs on
    the classes the family serves -- compute capability 10.x and 12.x, where the other cells of this module run -- and
    on compute capability 8.0: a GPU the family serves and one of 8.0 are the two kinds it has run on, and it holds
    every kernel the chains launch.  On any other class it skips with a sentence that names the classes and the device.
    Where the profiler's records cannot be had the last line says so, and the kernels are uncovered there, not verified."""
    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None  # no GPU: the runner of the program skips
    if cc is not None and cc[0] not in (10, 12) and cc != (8, 0):
        pytest.skip(
            "the cell of the paged cache runs where the family serves the GPU (compute capability 10.x or 12.x) and on compute capability 8.0; "
            f"this device is {cc[0]}.{cc[1]}, which the family does not serve: uncovered, not passing"
        )
    out = _program(
        PAGED_PROGRAM,
        "[paged]",
        "model sample: the reference chains on a paged attention cache",
        "run on a paged cache",
        unobserved="RAN (kernels not observed: ",
    )
    lines = out.splitlines()
    assert any(line.startswith("[paged] ") and line.endswith("positions 0 to 68, the steps at 60 to 68 under the profiler") for line in lines)
    for name in ("outputs", "pool", "accessors", "cos / sin", "unit", "verify"):
        (line,) = [line for line in lines if line.startswith(f"  {name} ")]
        assert line.endswith("    PASS"), line
    assert "queries, gates and attention outputs of 69 of 69 steps" in out and "138 of 138 rows of the pool" in out and "0 of the 118 rows behind" in out
    observed = [line for line in lines if line.startswith("  kernels ")]
    none = "; 0 with the id of a step's embedding lookup, 0 unnamed, 0 with an id outside the chains' families    PASS"  # the line states its counts
    assert len(observed) == 1 and (observed[0].endswith(none) or observed[0].startswith("  kernels    not observed: ")), observed
    frost_routing.measured("model sample: the reference chains on a paged attention cache, the kernels of the traced steps", observed[0].strip())


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_cell_of_the_paged_cache_runs_where_the_family_serves_the_gpu_and_on_compute_capability_8_0(sample, monkeypatch):
    """Where the cell of the paged cache runs, without a GPU: the cell is called on stated compute capabilities, with a
    stand-in for the runner of its program.  It reaches its program on every class the family serves -- read here from
    the family's own table: the classes on which the default stack has a row for every block, which is what lets the
    other cells of this module run -- and on compute capability 8.0, and on no other class.  There it skips, and the
    sentence names the classes it runs on and the device.  Without a GPU it asks for no class: the runner skips."""
    from model_samples.qwen_dense import configs  # on the path while the fixture holds the program

    def served(cc):  # the plan of the default stack declines a class on which one of its blocks has no row
        return all(any("fe-cublas" in row.stacks and row.serves_class(cc) for row in rows) for rows in configs.PROVIDERS.values())

    class Reached(Exception):
        pass

    def runner(*_, **__):
        raise Reached

    def cell(cc):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: cc)
        try:
            test_the_reference_chains_on_a_paged_cache_give_the_plain_caches_bytes_and_launch_no_gather()
        except Reached:
            return "runs"
        except pytest.skip.Exception as skipped:
            return skipped.msg

    monkeypatch.setattr(sys.modules[__name__], "_program", runner)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    classes = [(major, minor) for major in range(7, 14) for minor in range(10)]
    family = [cc for cc in classes if served(cc)]
    assert family == [cc for cc in classes if cc[0] in (10, 12)], "the classes the family serves: compute capability 10.x and 12.x"
    assert [cc for cc in classes if cell(cc) == "runs"] == sorted([(8, 0), *family]), "where the family serves the GPU, and on compute capability 8.0"
    elsewhere = (
        "the cell of the paged cache runs where the family serves the GPU (compute capability 10.x or 12.x) and on compute capability 8.0; "
        "this device is {}.{}, which the family does not serve: uncovered, not passing"
    )
    assert all(cell(cc) == elsewhere.format(*cc) for cc in classes if cc != (8, 0) and cc not in family), "a skip names the classes and the device"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert cell(None) == "runs", "without a GPU the cell asks for no class: the runner of its program skips"


PREPARE_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import tie_out
from model_samples.providers import torch_ref
from model_samples.qwen_dense import QwenDense
from model_samples.state import DecodeState

PAGE, SEQUENCES, STEPS = 64, 2, 80  # positions 0 to 79: a whole first page of every sequence and 16 rows of its second


def say(text):
    print(text, file=sys.stderr, flush=True)


def same(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


failed = []


def hold(name, held, text):
    say(f"  {{name:<10}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


model = QwenDense.reduced()
session = model_samples.Session(model, model_samples.TextIO.synthetic(model.geometry.vocab), sequences=SEQUENCES, stack="fe-entries", device="cuda:0", capacity=STEPS + 8)
try:
    say(session.plan_table())
    block = session.resolve()["attention.prepare"]
except NotImplementedError as error:
    say(f"[prepare] SKIP {{error}}")
    raise SystemExit(0)
if session.cache_page() != PAGE:
    say(f"[prepare] SKIP no row of the stack fe-entries writes a paged attention cache on this GPU (attention.prepare is {{block.entry}}): uncovered, not passing")
    raise SystemExit(0)
say(f"[prepare] {{model_samples.check_environment().header()}}")
session.load()
fed, kind = [], type(block)
entry_call = kind.__call__


def recorded(self, *operands):  # what the in-projection handed the entry at every step: its row, the position and the layer's weights
    if self is block:
        fed.append((operands[0].clone(), operands[2], operands[3]))
    return entry_call(self, *operands)


kind.__call__ = recorded
generator = torch.Generator().manual_seed(0)
ids = session.prefill([torch.randint(0, model.geometry.vocab, (8,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)])
for _ in range(STEPS - 8):
    ids = session.step(ids)
kind.__call__ = entry_call
hold("calls", [position for _, position, _ in fed] == list(range(STEPS)), f"the entry was called once per step, at positions 0 to {{STEPS - 1}}: {{len(fed)}} calls")
# the twin, teacher-forced on those rows, fills a plain cache; it keeps the band of every key element it wrote
cache = next(layer for layer in session.state.layers if hasattr(layer, "pool"))
plain = DecodeState(("full_attention",), SEQUENCES, STEPS + 8, model.state_shapes(), torch.device("cuda:0")).layers[0]
bands = [torch_ref.attention_prepare_rounded(row, plain, position, 1, params, model.geometry.norm_eps)[2].k_band for row, position, params in fed]
# the pool, read by arithmetic written here: position p of sequence i is row p % 64 of page i * pages + p // 64, keys then values
pool, heads = cache.pool, cache.pool.shape[1]
pages, width = pool.shape[0] // SEQUENCES, pool.shape[-1] // 2
keys, values, behind = [0, 0], [0, 0], 0  # per page of a sequence
for sequence in range(SEQUENCES):
    for position in range(pages * PAGE):
        row = pool[sequence * pages + position // PAGE, :, position % PAGE]
        if position >= STEPS:
            behind += int(bool(row.any()))
            continue
        got, want = row[:, :width].double().cpu(), plain.k[sequence, :, position].double().cpu()  # compared on the host
        larger = torch.maximum(got.abs(), want.abs())
        unit = torch.ldexp(torch.ones_like(larger), torch.frexp(larger).exponent - 8)  # one bf16 unit at the larger magnitude, formed on the host
        keys[position // PAGE] += int(bool(((got - want).abs() <= unit + bands[position][sequence].cpu()).all()))
        values[position // PAGE] += int(same(row[:, width:], plain.v[sequence, :, position]))
# the unit this program holds the key rows with is its own.  It is formed on the host and asked of no device: there it is the exact
# power of two in every binade of a bf16 value, which the line below holds (the sample's own unit on this device is the other cell's)
binades = range(-125, 128)
units = torch.ldexp(torch.ones(len(binades), dtype=torch.float64), torch.tensor([e - 7 for e in binades]))
hold("unit", units.tolist() == [2.0 ** (e - 7) for e in binades], f"the bf16 unit of this comparison, formed on the host, is the exact power of two in each of {{len(binades)}} binades")
first, second = SEQUENCES * PAGE, SEQUENCES * (STEPS - PAGE)
hold("pool", keys == values == [first, second] and behind == 0,
     f"{{keys[0]}} of {{first}} key rows of the first pages and {{keys[1]}} of {{second}} of the second inside the entry's band around the twin's; "
     f"{{values[0]}} of {{first}} and {{values[1]}} of {{second}} value rows the twin's bytes; {{behind}} of the {{SEQUENCES * (pages * PAGE - STEPS)}} rows "
     f"behind position {{STEPS - 1}} hold anything")
reads = 0
for count in (1, 63, 64, 65, STEPS):
    for dtype in (torch.bfloat16, torch.float64):
        k = torch.stack([pool[sequence * pages + p // PAGE, :, p % PAGE, :width] for sequence in range(SEQUENCES) for p in range(count)])
        v = torch.stack([pool[sequence * pages + p // PAGE, :, p % PAGE, width:] for sequence in range(SEQUENCES) for p in range(count)])
        k, v = (t.view(SEQUENCES, count, heads, width).transpose(1, 2).to(dtype) for t in (k, v))
        reads += int(torch.equal(cache.keys(count, dtype), k) and torch.equal(cache.values(count, dtype), v))
hold("accessors", reads == 10, f"keys and values of the first 1, 63, 64, 65 and {{STEPS}} positions, in bf16 and in fp64: {{reads}} of 10 reads are the pool's rows")
session.trace(STEPS)
own = tie_out.run_checks(session, prompt_tokens=8)
say(own.text())
if failed or not own.ok:
    say("[prepare] FAIL")
elif own.unobserved:
    say(f"[prepare] RAN fe-entries stack (kernels not observed: {{own.unobserved}})")
else:
    say("[prepare] PASS")
raise SystemExit(1 if failed or not own.ok else 0)
"""


@pytest.mark.L0
def test_the_attention_preparations_entry_writes_the_pool_its_twin_would_across_a_page_boundary():
    """80 plain steps of the stack ``fe-entries`` at two sequences (``PREPARE_PROGRAM``, a fresh interpreter): the attention
    preparation's entry writes positions 0 to 79 of a paged attention cache, 64 on a sequence's first page and 16 on its
    second.  The program keeps the row the in-projection handed the entry at every step and runs the entry's twin on
    those rows over a plain cache; then it reads the pool by index arithmetic of its own and holds, on both pages, every
    value row to the twin's bytes and every key row inside the entry's band around the twin's -- with a bf16 unit of its
    own, formed on the host, where it is an exact power of two -- every row behind
    position 79 still zero, and the cache's accessors to the same arithmetic.  The session's own checks follow, over
    all 80 steps: the entry against its twin at every step, the kernel check on every traced step -- the steps past
    position 63 among them, where the attention core reads two pages of a sequence.  On a class whose plan has no such
    row the program says so and the cell is skipped: uncovered, not passing."""
    out = _program(
        PREPARE_PROGRAM, "[prepare]", "model sample qwen_dense: the attention preparation's entry across a page boundary", "run of the attention preparation"
    )
    lines = out.splitlines()
    for name in ("calls", "unit", "pool", "accessors"):
        (line,) = [line for line in lines if line.startswith(f"  {name} ")]
        assert line.endswith("    PASS"), line
    assert "128 of 128 key rows of the first pages and 32 of 32 of the second inside the entry's band" in out and "0 of the 96 rows behind position 79" in out
    (judged,) = [line for line in lines if line.split()[:1] == ["attention.prepare"] and "[band: " in line]
    assert judged.split()[1:3] == ["80", "calls"] and judged.endswith("the rest of the pool untouched  [band: attention_prepare]  PASS"), judged
    observed = [line for line in lines if line.startswith("  kernels  ")]
    frost_routing.measured(
        "model sample qwen_dense: the attention preparation's entry across a page boundary, the kernel check",
        "; ".join(line.split("    ")[-1] for line in observed),
    )


DRAFT_PASS_PROGRAM = """
import faulthandler, os, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
os.environ.setdefault("KINETO_LOG_LEVEL", "6")  # as the sample's program sets it: the profiler's own lines stay off standard error
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from dataclasses import replace
from model_samples import Checkpoint, blocks, tie_out
from model_samples.qwen_dense import QwenDense, QwenDenseDrafter, configs

DEVICE, BF16 = "cuda:0", torch.bfloat16
ROWS, CHAINS = {rows}, {chains!r}  # the rows of the wide pass; the blocks taken from their chains at that count
BLOCKS = {blocks!r}  # the blocks under test
failed = []


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"  {{name:<44}} {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        failed.append(name)


def planned(stack, tokens=1, overrides=None):
    # a plan of the drafter as a session resolves it, at one row per sequence or at the rows of the wide pass, whose calls the
    # plan of that count serves.  The table is the drafter's with the blocks under test as it has them and every other
    # block on its row of the reference stack: a run of the sample judges those
    table = {{
        name: rows if name in BLOCKS else [replace(next(row for row in rows if "reference" in row.stacks), stack=configs.EVERY)]
        for name, rows in drafter.provider_table.items()
    }}
    options = {{"device": DEVICE, "check_kernels": False, "reference_precision": "fp64"}}
    return blocks.plan(table, drafter.regimes, DEVICE, 1, tokens, stack, overrides or {{}}, model=drafter, options=options, source=drafter.table_source)


def drawn(rows, seed):
    # hidden rows of four magnitudes, so that the row scales of a pass differ by orders; drawn ids of the model
    generator = torch.Generator("cpu").manual_seed(seed)
    size = torch.tensor([1e-3, 0.05, 1.5, 40.0]).repeat(rows)[:rows].reshape(rows, 1)
    hidden = (torch.randn((rows, drafter.geometry.hidden), generator=generator) * size).to(BF16)
    ids = torch.randint(0, drafter.geometry.vocab, (rows,), generator=generator, dtype=torch.int32)
    return hidden.to(DEVICE), ids.to(DEVICE)


try:
    drafter = QwenDenseDrafter.seeded(QwenDense.reduced())
    weights = drafter.load(Checkpoint.synthetic(drafter, seed=7), DEVICE)
    plans, reference = {{rows: planned("fe-entries", rows, CHAINS) for rows in sorted({{1, ROWS}})}}, planned("reference")
    served = {{rows: [name for name, block in plan.items() if block.provider == "cuDNN FE"] for rows, plan in plans.items()}}
    wanted = [name for name in BLOCKS if name not in CHAINS]
    said = "; ".join(f"at {{rows}} row(s) {{', '.join(names) or 'no block'}}" for rows, names in served.items())
    hold("the plans", all(names == wanted for names in served.values()), f"on entries of cuDNN Frontend: {{said}}")
    for rows, plan in plans.items():
        for name, block in plan.items():
            if getattr(block, "compiles", False):
                block.compile(1, rows)
    for rows, plan in plans.items():
        for seed in (3, 5):
            tap = tie_out.BlockTap(plan, reference)
            cache = drafter.state(1, rows + 8, DEVICE)
            hidden, ids = drawn(rows, 100 * seed + rows)
            out = drafter.body(lambda name, index, *operands: tap(name, index, plan[name], operands), weights, cache, hidden, ids, 3)
            finite = bool(torch.isfinite(out.float()).all())
            for name, stats in tap.stats.items():
                if stats.band != "same":
                    hold(f"{{rows}} rows, draw {{seed}}: {{name}}", stats.ok and finite, f"{{stats.calls}} calls  {{stats.line()}}  [band: {{stats.band}}]")
            judged = [name for name, stats in tap.stats.items() if stats.band != "same"]
            hold(f"{{rows}} rows, draw {{seed}}: the blocks judged", judged == wanted, f"{{len(judged)}} of the {{len(wanted)}} on entries, {{tap.calls}} block calls in the body")
except NotImplementedError as error:
    say(f"[draft pass] SKIP {{error}}")
    raise SystemExit(0)
say(f"[draft pass] {{model_samples.check_environment().header()}}")
say("[draft pass] FAIL" if failed else "[draft pass] PASS")
raise SystemExit(1 if failed else 0)
"""


#: the blocks of a draft pass whose kernel rows take or form one scale per row (the classes of ``DRAFT_ROW_SCALED_CLASSES``), each with the band
#: its calls are judged in
DRAFTER_KERNEL_BLOCKS = {
    "draft.pre_fc_norm": "norm_row_fp8",
    "draft.projection": "bf16_rounding_row",
    "draft.norm_quantize": "norm_row_fp8",
    "draft.gate_quantize": "gate_row_fp8",
}


@pytest.mark.parametrize(
    "rows, chains",
    [
        pytest.param(6, {}, marks=pytest.mark.L0, id="6 rows"),
        pytest.param(32, {}, marks=pytest.mark.L1, id="32 rows"),
        pytest.param(160, {"draft.projection": "torch_ref.linear"}, marks=pytest.mark.L1, id="160 rows, the multiplies on their chain"),
        pytest.param(
            1024,
            {"draft.projection": "torch_ref.linear", "draft.gate_quantize": "torch_ref.gate_row_quantize"},
            marks=pytest.mark.L1,
            id="1024 rows, the multiplies and the gate on their chains",
        ),
    ],
)
def test_a_draft_pass_on_drawn_operands_is_inside_the_bands_of_its_kernel_rows(rows, chains):
    """The body of one draft pass through the drafter's plans of the stack ``fe-entries`` on drawn operands
    (``DRAFT_PASS_PROGRAM``, a fresh interpreter): the nine calls a row-scaled kernel serves -- the pair of norms in front of the
    first multiply, five multiplies with a scale per weight row and per row of the pass, two norms that quantise per row,
    the gate -- each judged against its reference chain in the band of its row, the way a run judges a call.  Two draws
    at one row and two at the rows of a wide pass, with hidden rows of four magnitudes: 6 rows (the first pass behind a
    verify step of the default run), 32 (the most the multiply's row serves), 160 (the most the gate's row serves;
    there the multiplies are on their chain, as a session puts them) and 1,024 (the most the rows of the norm pair and
    of the norm + quantise serve; there the gate is on its chain too).  So every kernel row is launched at the first and
    at the last row count it claims.  The planted defects that the judge of each band must find are host cases; this
    cell is the kernels."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if not _row_scaled_class():
        pytest.skip("the drafter's row-scaled kernel rows do not name the class of this GPU")
    out = _program(
        DRAFT_PASS_PROGRAM,
        "[draft pass]",
        f"model sample qwen_dense: a draft pass on drawn operands, {rows} rows",
        "run of the draft pass",
        rows=rows,
        chains=chains,
        blocks=list(DRAFTER_KERNEL_BLOCKS),
    )
    held = [line for line in out.splitlines() if line.startswith("  ") and line.endswith(("    PASS", "    FAIL"))]
    on_entries = len(DRAFTER_KERNEL_BLOCKS) - len(chains)
    assert len(held) == 1 + 4 * (on_entries + 1) and all(line.endswith("    PASS") for line in held), out[-6000:]
    for block, band in DRAFTER_KERNEL_BLOCKS.items():
        judged = [line for line in held if f": {block} " in line and f"[band: {band}]" in line]
        assert len(judged) == (0 if block in chains else 4), f"{block}: two draws at one row and two at {rows}"


def _drafter_on_kernels(stack) -> bool:
    """Whether the kernel rows of the drafter's four row-scaled blocks serve a run on ``stack`` on this GPU: the checked
    stacks, on a class those rows name (``DRAFT_ROW_SCALED_CLASSES``)."""
    return stack in ("native", "fe-entries") and _row_scaled_class()


def _speculative_run(sample, capsys, arguments, stack="fe-cublas"):
    """Run ``main()`` of the program with draft tokens (``DRAFT`` in front of ``arguments``) and hold what every such run
    prints; with ``sample`` None, run the program in a fresh interpreter instead.  Standard output must stay empty (a
    seeded run has no language); the verdict is ``[02] PASS`` or, where the kernels were to be checked and the profiler's
    records could not be had, ``[02] RAN <stack> stack (kernels not observed: ...)`` -- recorded as it is.  A ``SKIP``
    skips the cell, unless a check failed before it."""
    start = time.perf_counter()
    if sample is None:
        code, out, written = _fresh_interpreter([*DRAFT, *arguments], "[02]")
    else:
        code, out, written = _in_this_process(sample, capsys, [*DRAFT, *arguments])
    seconds = time.perf_counter() - start
    assert written == "", f"a seeded run writes nothing to standard output; it holds\n{written[-3000:]}"
    # Standard error is not the sample's alone: a library may print there in front of the run and behind it.  Every cell
    # that comes through here reads the run's lines with such a line at either end, so that nothing below can take a
    # line of the run by its place from the start or from the end of standard error.
    lines = [NOT_THE_SAMPLES[0], *out.splitlines(), NOT_THE_SAMPLES[1]]
    tagged = [line for line in lines if line.startswith("[02] ")]
    versions = next((line[5:] for line in tagged if line.startswith("[02] cuDNN Frontend ")), "no environment line")
    device = next((line[5:].split(" | ")[0] for line in tagged if " SMs)" in line), "no device line")
    verdict = tagged[-1] if tagged else "no output"
    frost_routing.measured(_job_key([*DRAFT, *arguments]), f"{verdict}; stack {stack}; {device}; {versions}; {seconds:.0f} s")
    if verdict.startswith("[02] SKIP"):
        assert " FAIL" not in out and "[02] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    assert code == 0 and (verdict == "[02] PASS" or verdict.startswith(f"[02] RAN {stack} stack (kernels not observed: ")), out[-6000:]
    assert " FAIL" not in out and "distribution" in versions and "source hash" in versions
    # before the load: the reductions, the configuration key by key, the seeded list, what a prompt and a step are
    # the drafter: on a checked stack its table decides, and on a device of the entries' classes four of its blocks are an entry's,
    # on the classes of ``DRAFT_ROW_SCALED_CLASSES`` the four that take or form one scale per row too; on native the attention core and the head are
    # the library's on top of them
    checked = stack in ("native", "fe-entries")
    header = _header(lines, "[02] ")
    said = " | the drafter runs on the rows of its own table" if checked else " | the drafter runs on reference blocks"
    assert "2 of 64 layers (1 linear-attention + 1 attention)" in header and header.endswith(said)
    assert "acceptance is scheduled, not measured: the drafted tokens of every step are replaced by the plain run's tokens for 0, 1, .., 5 positions" in header
    load = next(index for index, line in enumerate(lines) if line.startswith("[02] stage "))
    before = (
        '[02] --draft-tokens 5: read: method "mtp", num_speculative_tokens 5, use_local_argmax_reduction true.',
        "[02] draft vocabulary seeded list (seed 0): 3,880 ids of the model's 15,520, in ascending order (3,880 entries listed, none dropped)",
        "[02] prompt of 26 tokens = 26 decode steps and 25 passes of the drafter before the first token; then every step is 5 draft passes and one "
        "verify step of 6 tokens, and keeps 1 to 6 of them",
        "the prompt of this session goes through decode steps, one per prompt token, on these rows:",
        "the drafter: 18 block calls a pass; the first pass of a step behind a verify step runs at S x T rows, every other pass "
        "and every pass over the prompt at S rows; every row of this table serves both row counts of this run",
    )
    assert all(line in lines[:load] for line in before), [line for line in before if line not in lines[:load]]
    entries = {  # in the table's order; the two rows of the library are rows of native alone
        "draft.pre_fc_norm": "cudnn.NormPairQuantDecode",
        "draft.projection": "cudnn.Fp8ProjectionDecode",
        "draft.norm_quantize": "cudnn.AddNormQuantDecode",
        "draft.attention.prepare": "cudnn.AttentionPrepareDecode",
        "draft.attention.core": "flashinfer.decode.trtllm_batch_decode_with_kv_cache",
        "draft.gate_quantize": "cudnn.AttentionGateRowQuantDecode",
        "draft.activation_quantize": "cudnn.RowQuantizeFp8Decode",
        "draft.final_norm": "cudnn.AddNormQuantDecode",
        "draft.head.quantize": "cudnn.RowQuantizeFp4Decode",
        "draft.head": "flashinfer.gemm.mm_fp4",
    }
    library = ("draft.attention.core", "draft.head")
    table = {line.split()[0]: line for line in lines[:load] if line.split()[:1] and line.split()[0].startswith("draft.")}
    served = [block for block, entry in entries.items() if entry in table[block]]
    on_class = checked and "(cc 10." in device
    row_scaled = checked and any(f"(cc {major}.{minor}," in device for major, minor in DRAFT_ROW_SCALED_CLASSES)
    wanted = [block for block in entries if on_class and (row_scaled or block not in DRAFTER_KERNEL_BLOCKS)]
    wanted = [block for block in wanted if stack == "native" or block not in library]
    assert served == wanted, (stack, device, [table[block] for block in entries])
    # the three blocks without a kernel row for this list: PyTorch's own launches, named as such -- the list of the seeded drafter is
    # not of the one size the token choice's entry serves
    assert all("PyTorch" in table[block] and "fallback" not in table[block] for block in ("draft.embedding", "draft.silu_mul", "draft.token_choice"))
    assert "with its drafter, one after the other" in out and out.count("this stack needs about ") == 1, "one memory sentence, the drafter in it"
    # the report, in front of the comparison: the schedule, no rate, the bytes of a step
    against = lines.index(
        "speculative against decode (1 sequence x 6 tokens per sequence, 10 speculative steps behind a prompt of 26 tokens; "
        "tokens kept behind the first: 0, 1, 2, 3, 4, 5, 0, 1, 2, 3; 2 layers)"
    )
    report = lines.index("acceptance            scheduled, not measured (reduction): 10 steps; kept 1: 2, 2: 2, 3: 2, 4: 2, 5: 1, 6: 1")
    assert (
        report < against
        and "rate                  not printed while blocks of the drafter run on reference chains (kept tokens per step: the acceptance line)" in lines
    )
    # five passes of 18 calls and the model's 21 -- or, where the run recorded its verify step, the passes and ONE replay
    replayed = any(line.startswith("[02] verify step recorded: ") for line in lines)
    passes = "each but the first behind one pass of the drafter" + (", launched from Python," if replayed else "") + " over the position in front of it"
    assert any(line.startswith("first token ") and passes in line for line in lines)
    if replayed and _drafter_passes_recorded(lines):  # a step is two replays: the drafter's passes, then the verify step
        made, then = " | the drafter's passes as one replay of ", " launches, then the verify step as one replay of "
        ends = " launches, and one host read per step (0 block calls launched from Python)"
        assert any(line.startswith("steps (10) ") and made in line and then in line and line.endswith(ends) for line in lines)
        own = lines.index(
            "  recorded step     the 10 verify steps were replays of the recorded verify step, each behind ONE replay of the drafter's recorded passes: "
            "the pair the host read of every step is the window the step was fed and the ids it chose    PASS"
        )
        assert (
            "the window's token 0, the kept-count row, the kept rows and the position rows, and the rows of the drafter's cache where its passes "
            "left them, stood at position 57    PASS"
        ) in lines[own + 1]
        assert lines[own + 2].endswith(
            "in front of the replays the session wrote position rows (verify step 0), window token 0 (verify step 0), drafter rows of one token "
            "(draft step 0), first row and first id (draft step 0), drafter rows of a verify step (draft step 1), and nothing behind the second step    PASS"
        )
    elif replayed:
        made = " | the drafter's passes launched from Python (90 block calls), then the verify step as one replay of "
        assert any(line.startswith("steps (10) ") and made in line and line.endswith(" launches, and one host read per step") for line in lines)
        own = lines.index(
            "  recorded step     the 10 verify steps were replays of the recorded verify step, behind passes of the drafter launched from Python: "
            "the pair the host read of every step is the window the step was fed and the ids it chose    PASS"
        )
        assert "the window's token 0, the kept-count row, the kept rows and the position rows stood at position 57    PASS" in lines[own + 1]
        assert lines[own + 2].endswith(
            "in front of the replays the session wrote position rows (verify step 0), window token 0 (verify step 0), and nothing behind the first step    PASS"
        )
    if replayed:
        assert lines[own + 3].endswith(
            "by the pairs the host read, token 0 of every window is the greedy id of the row the step in front kept (of the prompt's last step, for the "
            "first window)    PASS"
        )
        # the traced steps of such a run are launched from Python and its own verify steps were replays: one GPU-busy figure, nothing against the period
        (traced,) = [line for line in lines[:against] if line.startswith("traced pass (")]
        assert "launched from Python under the profiler (the run's own verify steps were replays, which are not traced): GPU busy " in traced, traced
        assert not any(words in line for line in lines[:against] for words in ("host-exposed", "against the untraced period")), "nothing against the period"
        assert not any(line.startswith("note  ") for line in lines[:against])
    else:
        assert any(line.startswith("steps (10) ") and line.endswith(" | 111 block calls per step") for line in lines)
        assert "  recorded step " not in out
    assert any(line.startswith("bytes per step ") and " + drafter 5 x " in line for line in lines[:against])
    assert any(line.startswith("text out              32 tokens in 10 steps (seeded weights: not language): ") for line in lines[:against])
    # the comparison with decode steps of the same tokens: every line of it, and the run's own line of the ids
    for name in ("tokens", "position", "prompt", "recorded", "rejected rows", "drafter cache", "draft proposals", "acceptance", "ids"):
        # the name and the blanks of its column: `recorded` is not the line `recorded step` of a run that replayed its verify steps
        (line,) = [line for line in lines if line.startswith(f"  {name}  ") and "greedy tokens equal to the reference stack's" not in line]
        assert line.endswith("    PASS"), line
    assert "ids and logits of 36 of 36 steps the session recorded of its own run (26 of its prompt, 10 verify steps) are this replay's bytes" in out
    assert "26 prompt tokens + the kept ones = 57; the session's own run ended there    PASS" in out
    assert "10 of 10 steps kept the count they were scheduled to keep; every count from 0 to 5 was kept at least once    PASS" in out
    kept = next(line for line in lines if line.startswith("  kept state  "))
    assert kept.endswith(("    PASS", "    REPORTED")), kept
    reported = next(line for line in lines if line.startswith("  bytes  "))
    assert reported.endswith("    REPORTED") and f"(reported: on stack {stack} the two kinds of step may launch other kernels for a block)" in reported
    ids = next(line for line in lines if line.startswith("  ids  "))
    hashes = ids.split("ids hash ")[1].split("    ")[0].split(", plain ")
    assert hashes[0] == hashes[1] and f"[02] seeded weights: the output is not language; ids hash {hashes[0]}" in lines
    # the checks of the run: replay with the proposals, the blocks of both kinds of step
    assert (
        "checks (1 sequence x 6 tokens per sequence, 10 verify steps; tokens kept behind the first: 0, 1, 2, 3, 4, 5, 0, 1, 2, 3; "
        "behind a prompt of 26 decode steps)"
    ) in lines
    assert "  replay            ids, logits and the drafter's proposals byte-identical on a second run from a fresh state    PASS" in lines
    judged = [line for line in lines if line.startswith("  blocks  ")]
    assert len(judged) == (3 if served else 2) and all(line.endswith("    PASS") for line in judged), "the prompt's decode steps, the verify steps, the passes"
    steps = [line for line in lines if line.split()[:1] == ["linear_attention.step"] and "[band: gdn_step]" in line]
    assert len(steps) == 2 and all(line.endswith("[band: gdn_step]  PASS") and "conv history equal; null slot untouched" in line for line in steps)
    last = DRAFTER_ON_CHAINS
    if served:  # the blocks of the passes an entry serves: judged against the drafter's plan on the reference stack, each in its band
        count = len(served)
        inside = f"the drafter's passes: {count} of {count} provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
        assert judged[2] == f"  blocks            {inside}", judged[2]
        bands = {"draft.attention.prepare": "attention_prepare", "draft.activation_quantize": "bitwise"}
        bands.update({"draft.final_norm": "add_norm_quant", "draft.head.quantize": "row_quantize_fp4"})
        bands.update({"draft.attention.core": "attention_bf16_weights", "draft.head": "bf16_rounding"})
        bands.update({block: band for block, band in DRAFTER_KERNEL_BLOCKS.items() if block in served})
        for block, band in bands.items():
            if block not in served:  # a row of the library, on a stack that has none
                assert not [line for line in lines if line.split()[:1] == [block] and "[band: " in line], block
                continue
            (line,) = [line for line in lines if line.split()[:1] == [block] and "[band: " in line]
            assert line.endswith(f"[band: {band}]  PASS"), line
            if band == "bitwise":
                assert " bytes, 0 of them not the reference's  [band: bitwise]" in line, line
            if band == "attention_prepare":  # the pool the kernel wrote is the drafter's own: the rows of the call, and nothing else of it
                assert "gate rows equal; value rows equal; the rest of the pool untouched" in line, line
            if band == "attention_bf16_weights":  # the library's kernel over the drafter's own pool: every element inside its bound
                assert " 0 outside their bound; " in line, line
        # every row-scaled kernel of a pass is compiled and launched once at the load, at the rows of both kinds of pass
        staged = [f"compile and first launch {block} ({rows})" in out for block in DRAFTER_KERNEL_BLOCKS if block in served for rows in ("1 row", "6 rows")]
        assert all(staged), staged
        # the thirteen blocks of a pass: the ones on kernels, the chains -- none where every block with a kernel row is on it -- and three of PyTorch's
        chains = 10 - count
        on_chains = f"{chains} on reference chains (the drafter's table names no kernel for them in this run)" if chains else "none on a reference chain"
        last = (
            f"[02] the drafter ran {count} of its 13 blocks on provider kernels ({', '.join(served)}: judged against the reference on the line of "
            f"the drafter's passes), {on_chains} and 3 on PyTorch's own launches, which a recorded step can hold (draft.embedding, draft.silu_mul, "
            "draft.token_choice)"
        )
    else:
        assert "the drafter's passes: " not in out
    assert _in_front_of_the_verdict(lines, "[02] ") == last
    return out


@pytest.mark.L0
def test_the_speculative_run_on_the_fe_cublas_stack_passes_its_own_checks(sample, capsys):
    """``--draft-tokens 5 --stack fe-cublas``, a functional-validation stack, loaded by path, in this process, both
    streams held.  It is the only L0 cell that launches the fused verify step and the fused decode step on token 0 of a
    state of six tokens per sequence in the form of that stack; what their first launches took is recorded.  The
    kernels are not checked on this stack unless asked: no kernel line, and no statement about the drafter's kernels.
    The run says in one line that it is launched from Python and what its stack is."""
    out = _speculative_run(sample, capsys, FE_CUBLAS_STACK)
    lines = out.splitlines()
    told = "[02] launched from Python: fe-cublas is a functional-validation stack, taken by --stack alone -- "
    assert sum(line.startswith(told) and line.endswith("; the sample's stack is native") for line in lines) == 1
    assert "stack fe-cublas, 1 sequence x 6 tokens per sequence" in out and "cudnn.GdnVerifyFused " in out and "cudnn.GdnDecodeFused " in out
    assert "[PDL " not in out, "an entry's form is printed with the kernel table, which this stack prints on request"
    assert "\n  kernels  " not in out and "\nkernels, planned" not in out, "the kernels of this stack are checked on request"
    stages = next(line for line in lines if line.startswith("[02] the session with the drafter: stage  "))
    forms = [part.strip() for part in stages.split("stage  ", 1)[1].split(" | ") if part.strip().startswith("compile and first launch linear_attention.step ")]
    assert [form.rsplit(" ", 2)[0] for form in forms] == [
        "compile and first launch linear_attention.step (1 row)",
        "compile and first launch linear_attention.step (6 rows)",
    ], "the decode step on token 0 of the state of six tokens, then the verify step"
    # an entry builds its kernel at the plan (its first use) and launches it once at the load: both are recorded with their seconds
    plan = next(part.strip() for line in lines if line.startswith("[02] stage  ") for part in line.split(" | ") if part.strip().startswith("plan "))
    frost_routing.measured("model sample qwen_dense run --draft-tokens 5 --stack fe-cublas: the two forms this cell alone launches", "; ".join([plan, *forms]))


@pytest.mark.L0
def test_the_speculative_default_run_is_the_native_stack_with_its_verify_step_recorded(capsys):
    """A run with draft tokens that names no stack -- ``--draft-tokens 5`` alone: the stack ``native`` --, in a fresh interpreter, both
    streams held, where the library the stack calls is installed.  On the classes on which every row of the stack is a
    kernel (``IN_PROJECTION_CLASSES``: compute capability 10.0, 10.3 and 10.7) the run records its verify step and the
    decode step of its prompt and says so in ONE line behind its load, with what each sequence holds and with what it
    launches from Python all the same -- the drafter's passes, by their count of block calls -- and passes its checks:
    the record its replays left against the same steps launched from Python, and the lines of the recorded step itself.
    On any other class of compute capability 10.x a block of the stack is on a fallback row, which a recorded launch
    sequence cannot hold: the run records nothing, and its ONE line says that it is launched from Python and names
    that block.  On every class the same run with ``--no-capture`` launches every block from Python, says so, and
    gives the same tokens."""
    _needs_the_library()
    recorded = _in_projection_class()  # the split of the plain default run: where no block is on a fallback row the step is recorded
    out = _speculative_run(None, capsys, [], "native")
    lines = out.splitlines()
    assert any(line.startswith("[02] ") and line.endswith("| stack native") for line in lines), "the sample's stack, by default"
    told = [line for line in lines if line.startswith("[02] verify step recorded: ")]
    from_python = [line for line in lines if line.startswith("[02] launched from Python: ")]
    pools = [line for line in lines if line.startswith("[02] recorded steps, memory in pools of their own: ")]
    if recorded:
        assert len(told) == 1 and not from_python and len(pools) == 1, f"a class whose rows record says so in one line: {told + from_python + pools}"
        python = (
            "; launched from Python: the drafter's passes -- 5 of 18 block calls each in front of every verify step (90 block calls a step) and one of "
            "15 in front of every prompt token but the first (--no-capture launches every block of every step from Python)"
        )
        assert " -- replayed once per step; prompt step recorded: " in told[0] and " -- replayed once per prompt token; " in told[0], told[0]
        if _drafter_passes_recorded(lines):  # the drafter's passes too: two sequences, and no block call of a step is left to Python
            python = (
                "; launched from Python: one pass of the drafter of 15 block calls in front of every prompt token but the first, and no block call "
                "of a step (--no-capture launches every block of every step from Python)"
            )
            passes = (
                " -- replayed once per prompt token; drafter's passes recorded (5 passes of 18 block calls): ",
                " -- replayed once per step, in front of the verify step; drafter's passes of a first step recorded (5 passes of 18 block calls): ",
                " -- replayed once per request, in front of its first verify step; launched from Python: ",
            )
            assert told[0].endswith(python) and all(part in told[0] for part in passes), told[0]
            assert " for the drafter's passes and " in pools[0] and " MiB for those of a first step (" in pools[0], pools[0]
        else:  # the passes stay launched from Python, with their count a step, and the line ends with why
            assert python + "; the drafter's passes are not recorded: " in told[0], told[0]
            assert told[0].endswith(", which a recorded launch sequence cannot hold"), told[0]
    else:
        assert not told and not pools and len(from_python) == 1, f"a class with a block on a fallback row records nothing: {told + from_python + pools}"
        assert " is on a fallback row of this stack (" in from_python[0] and from_python[0].endswith("), which a recorded launch sequence cannot hold")
    eager = _speculative_run(None, capsys, ["--no-capture"], "native")
    assert "[02] launched from Python: --no-capture" in eager.splitlines() and "step recorded" not in eager
    hashes = [
        next(line for line in each.splitlines() if line.startswith("[02] seeded weights: the output is not language; ids hash ")) for each in (out, eager)
    ]
    assert hashes[0] == hashes[1], "the tokens of the run whose verify steps were replays are those of the run launched from Python"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_cell_of_the_native_draft_run_asks_a_recorded_step_of_the_classes_whose_rows_record(sample, monkeypatch, capsys):
    """Which classes the cell above asks a recorded verify step of, without a GPU: on stated device facts.  A run with 5
    draft tokens records where every row of its verify step (6 tokens per sequence) and of its prompt's decode step is
    one a recorded launch sequence can hold.  By the sample's own table those are compute capability 10.0, 10.3 and
    10.7 -- the classes of ``IN_PROJECTION_CLASSES``, which is what the cell reads --, and on another class of 10.x
    (10.1 stands for one) the in-projection is a multiply over a copy, which the plan names.  The cell is then called
    on that class with a stand-in for its runner that prints what the program prints there: it holds the one line
    ``launched from Python`` with the plan's reason; on a class that records, the same lines fail it."""
    from model_samples import blocks  # on the path while the fixture holds the program
    from model_samples.qwen_dense import QwenDense

    model = QwenDense.reduced()

    def reason(cc, sms):  # why a run of this class is launched from Python: the verify step's plan first, then the prompt's decode step
        facts = blocks.DeviceFacts(cc, "stated device", sms, 1 << 37, 1 << 37)
        plans = [blocks.plan(model.provider_table, model.regimes, facts, 1, tokens, "native", model=model, options={"device": "cpu"}) for tokens in (6, 1)]
        return plans[0].recordable() or plans[1].recordable()

    classes = (((10, 0), 148), ((10, 3), 152), ((10, 7), 212), ((10, 1), 148))
    assert [cc for cc, sms in classes if not reason(cc, sms)] == list(IN_PROJECTION_CLASSES), "the classes this module names are the classes that record"
    why = reason((10, 1), 148)
    assert why.startswith("projection.fp8.in is on a fallback row of this stack (") and why.endswith("), which a recorded launch sequence cannot hold")

    def runner(_, __, arguments, stack):  # what the program prints of such a run: its header, the one line behind its load, the hash of its ids
        launched = "--no-capture" if "--no-capture" in arguments else why
        return (
            f"[02] stated device | stack {stack}\n[02] launched from Python: {launched}\n[02] seeded weights: the output is not language; ids hash 0123456789ab"
        )

    monkeypatch.setattr(sys.modules[__name__], "_needs_the_library", lambda: None)
    monkeypatch.setattr(sys.modules[__name__], "_speculative_run", runner)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 1))
    test_the_speculative_default_run_is_the_native_stack_with_its_verify_step_recorded(capsys)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 7))
    with pytest.raises(AssertionError, match="a class whose rows record"):
        test_the_speculative_default_run_is_the_native_stack_with_its_verify_step_recorded(capsys)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_cells_of_the_draft_runs_ask_recorded_passes_of_the_classes_whose_rows_record(sample):
    """Which classes the cells of the runs with draft tokens ask recorded passes of the drafter of, without a GPU: on
    stated device facts.  A run records its drafter's passes beside its verify step where no block of the drafter's two
    plans -- the rows of a verify step for the first pass, one row per sequence for every other -- is on a reference
    chain.  By the drafter's own table on the stack ``native`` those are the classes its four row-scaled kernel rows
    name: ``DRAFT_ROW_SCALED_CLASSES``, which is what the cells read.  On another class of 10.x the first of those four
    blocks is on its chain, which the plan names; on the stack ``fe-entries`` no class records the passes, the attention
    core being a chain there; and every class of the list is a class on which the verify step itself is recorded."""
    from model_samples import blocks  # on the path while the fixture holds the program
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    drafter = QwenDenseDrafter.seeded(QwenDense.reduced())

    def reason(cc, stack="native"):  # why the passes of a step are launched from Python: the plan of the first pass's rows, then that of one row
        plans = [blocks.plan(drafter.provider_table, drafter.regimes, blocks.DeviceFacts(cc), 1, rows, stack, model=drafter) for rows in (6, 1)]
        return plans[0].recordable() or plans[1].recordable()

    classes = ((10, 0), (10, 1), (10, 3), (10, 7))
    recording = [cc for cc in classes if not reason(cc)]
    assert recording == list(DRAFT_ROW_SCALED_CLASSES), "the classes this module names are the classes whose passes can be recorded"
    chain = "draft.pre_fc_norm is on a fallback row of this stack (reference chain), which a recorded launch sequence cannot hold"
    assert all(reason(cc) == chain for cc in classes if cc not in DRAFT_ROW_SCALED_CLASSES)
    assert all(reason(cc, "fe-entries") for cc in classes), "the stack of the entries alone records the passes on no class"
    assert set(DRAFT_ROW_SCALED_CLASSES) <= set(IN_PROJECTION_CLASSES), "a recorded pass stands beside a recorded verify step"


@pytest.mark.L0
def test_the_speculative_run_on_the_fe_entries_stack_passes_its_kernel_check(capsys):
    """A run with draft tokens (``--draft-tokens 5``) on the stack ``fe-entries``, in a fresh interpreter, both streams
    held: the cuDNN Frontend rows of ``native`` under the verify step and under the prompt's decode steps, the drafter's
    passes in front of every verify step.  The stack needs no package beyond cuDNN Frontend and PyTorch, so this is the
    cell that launches the drafter's entry rows wherever the default level runs on a GPU class of those rows.  The traced pass holds whole steps behind the replayed prompt, and the kernel
    check holds them: the lookups and the entries of the passes and the verify plan's rows one by one -- an entry of the
    first pass at the rows of its call --, the chains of the passes by family; under it the run says that the prompt's decode steps were not observed.  The
    kernel table of the verify plan ends in its count of a step.  On a class of ``DRAFT_ROW_SCALED_CLASSES`` the nine calls of a pass
    on the kernels that take or form one scale per row are exact rows too: five launches a step at each of their sites,
    each held to what its entry states at the rows of the call -- six in the first pass of a step, one in every other."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    out = _speculative_run(None, capsys, ["--stack", "fe-entries"], "fe-entries")
    lines = out.splitlines()
    assert "stack fe-entries, 1 sequence x 6 tokens per sequence" in out and "cudnn.GdnVerifyFused [PDL True, PDL_RELEASE True, TOKENS 6]" in out
    assert "cudnn.GdnDecodeFused " in out and "cudnn.GdnDecodeFused [" not in out, "the prompt's decode entry: a row of its plan; no form is printed for it"
    assert out.count("\nkernels, planned (decided before the load") == 1, "the kernel table of the verify plan"
    traced = [line for line in lines if line.startswith("traced pass (")]
    assert not traced or traced[0].endswith(" | behind the prompt's 26 decode steps, replayed untraced")
    if _in_projection_class():  # every entry row of the stack serves this class
        counted = "  per step: 15 launches on 9 exact rows, checked one by one in the wiring order; the launches of 5 fallback calls and of the host path "
        assert counted + "are attributed by family\n" in out, "the count of a step under the kernel table of the verify plan"
    observed = [line for line in lines if line.startswith("  kernels  ")]
    assert len(observed) == 1, "the kernel check of the traced steps ran, or said why it could not look"
    # the kernel check is of the verify steps: beside its verdict the run says what it did not look at
    assert "    the prompt's decode steps: 26 replayed in front of the traced window, their kernels not observed (the check is of the verify steps)" in lines
    assert "; the library launched " not in out, "no row of this stack is a library's"
    if _drafter_on_kernels("fe-entries") and observed[0].endswith("    PASS"):  # the nine row-scaled calls of each of the five passes, on exact rows
        sites = ["draft.pre_fc_norm", *(f"draft.projection at {site}" for site in ("fc", "qkv", "o", "gate_up", "down"))]
        sites += ["draft.norm_quantize at input", "draft.norm_quantize at mlp", "draft.gate_quantize"]
        for site in sites:
            (line,) = [line for line in lines if line.startswith(f"    {site}: cudnn.")]
            assert "5 launches per step (5 calls x 1 per call); the entry states grid " in line and "; in a call of 6 rows grid " in line, line
        assert "85 on exact rows, in the wiring order" in observed[0], "five passes of a lookup and 13 kernel calls, and the verify plan's 15"
    frost_routing.measured(
        "model sample qwen_dense run --draft-tokens 5 --stack fe-entries: the kernel check", "; ".join(line.split("    ")[-1] for line in observed)
    )


PAST_THE_FIRST_PAGE = [*DRAFT, "--stack", "fe-entries", "--force-tokens", "80"]


@pytest.mark.L1
def test_a_speculative_run_of_80_new_tokens_moves_the_drafters_cache_past_its_first_page():
    """``--draft-tokens 5 --stack fe-entries --force-tokens 80``, in a fresh interpreter.  The seeded run with draft tokens of
    the default length ends at position 57, inside the first page of 64 positions of the drafter's pool: every position
    and slot row the preparation's entry reads there is a row of page 0.  This run ends at position 110: the passes of
    its later steps write the second page through the tables of the drafter's own cache, at both row counts of a pass.
    The two lines that hold the cache and the proposals to the passes written out at one row, and the entry's own line
    with the rest of the pool, then cover both pages."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the drafter's entry rows claim compute capability 10.x; on another class its cache is a plain one, which has no page")
    code, out, written = _fresh_interpreter(PAST_THE_FIRST_PAGE, "[02]")
    lines = out.splitlines()
    tagged = [line for line in lines if line.startswith("[02] ")]
    verdict = tagged[-1] if tagged else "no output"
    frost_routing.measured(_job_key(PAST_THE_FIRST_PAGE), verdict)
    if verdict.startswith("[02] SKIP"):
        assert " FAIL" not in out and "[02] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    assert code == 0 and written == "" and " FAIL" not in out, out[-6000:]
    assert verdict == "[02] PASS" or verdict.startswith("[02] RAN fe-entries stack (kernels not observed: "), out[-6000:]
    if verdict == "[02] PASS":  # the kernel check looked: the entry of the drafter's preparation states its page, 64 positions
        assert any(line.strip().startswith("draft.attention.prepare: cudnn.AttentionPrepareDecode [") and "PAGE_SIZE 64" in line for line in lines)
    assert "26 prompt tokens + the kept ones = 110; the session's own run ended there    PASS" in out, "past position 63, the last of the first page"
    for name in ("drafter cache", "draft proposals"):
        (line,) = [line for line in lines if line.startswith(f"  {name} ")]
        assert " 24 of 24 steps" in line and line.endswith("    PASS"), line
    (prepared,) = [line for line in lines if line.split()[:1] == ["draft.attention.prepare"] and "[band: " in line]
    assert prepared.split()[1:3] == ["145", "calls"], "25 passes over the prompt and five a step"
    assert prepared.endswith("gate rows equal; value rows equal; the rest of the pool untouched  [band: attention_prepare]  PASS"), prepared


PAST_THE_FIRST_PAGE_ON_NATIVE = [*DRAFT, "--force-tokens", "80"]


@pytest.mark.L1
def test_the_librarys_attention_reads_the_drafters_cache_past_its_first_page():
    """``--draft-tokens 5 --force-tokens 80`` on the stack ``native``, in a fresh interpreter, where the library is
    installed.  The attention core of a draft pass is the library's paged decode attention over the drafter's own pool,
    and the head of a pass its 4-bit multiply on the listed rows.  This run ends at position 110: the later passes read
    rows of the second page through the drafter's own page table, at both row counts of a pass.  Every call of both
    blocks is inside its band against the drafter's plan on the reference stack, and the cache and the proposals are
    the bytes of the passes written out a second time."""
    _needs_the_library()
    code, out, written = _fresh_interpreter(PAST_THE_FIRST_PAGE_ON_NATIVE, "[02]")
    lines = out.splitlines()
    tagged = [line for line in lines if line.startswith("[02] ")]
    verdict = tagged[-1] if tagged else "no output"
    frost_routing.measured(_job_key(PAST_THE_FIRST_PAGE_ON_NATIVE), verdict)
    if verdict.startswith("[02] SKIP"):
        assert " FAIL" not in out and "[02] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    assert code == 0 and written == "" and " FAIL" not in out, out[-6000:]
    assert verdict == "[02] PASS" or verdict.startswith("[02] RAN native stack (kernels not observed: "), out[-6000:]
    assert "26 prompt tokens + the kept ones = 110; the session's own run ended there    PASS" in out, "past position 63, the last of the first page"
    for name in ("drafter cache", "draft proposals"):
        (line,) = [line for line in lines if line.startswith(f"  {name} ")]
        assert " 24 of 24 steps" in line and line.endswith("    PASS"), line
    (core,) = [line for line in lines if line.split()[:1] == ["draft.attention.core"] and "[band: " in line]
    assert core.split()[1:3] == ["145", "calls"], "25 passes over the prompt and five a step"
    assert " 0 outside their bound; " in core and core.endswith("[band: attention_bf16_weights]  PASS"), core
    (head,) = [line for line in lines if line.split()[:1] == ["draft.head"] and "[band: " in line]
    assert head.split()[1:3] == ["120", "calls"] and head.endswith("[band: bf16_rounding]  PASS"), "five heads a step: a pass over the prompt has none"
    if verdict == "[02] PASS":  # the kernel check looked: the library's two calls of a pass, each launched once per pass
        for block, entry in (("draft.attention.core", "flashinfer.decode.trtllm_batch_decode_with_kv_cache"), ("draft.head", "flashinfer.gemm.mm_fp4")):
            assert any(line.strip().startswith(f"{block}: {entry} [") and "5 launches per step (5 calls x 1 per call)" in line for line in lines), block


PERF_DRAFT = [*DRAFT, "--perf", "--perf-steps", "32", "--perf-warmup", "8", "--perf-requests", "2"]


def _draft_mode_asserts(out, data, drafted=5):
    """What a run of the performance mode with draft tokens on the seeded model printed (``out``) and wrote (``data``, its
    report file): the line before the load, the mode's screen in its reduced-model form with its three checks, and a
    file of the mode's own schema whose timed and traced requests gave the checked request's tokens."""
    lines = out.splitlines()
    tagged = [line for line in lines if line.startswith("[02] ")]
    unobserved = tagged[-1].startswith("[02] RAN native stack (kernels not observed: ")
    assert any(line.startswith(f"[02] performance mode with {drafted} draft tokens: one checked request and its checks, ") for line in tagged)
    screen = lines[lines.index(f"cuDNN Frontend model sample: decode performance report with {drafted} draft tokens") :]
    screen = screen[: next(index for index, line in enumerate(screen) if line.startswith("[02] "))]
    assert max(len(line) for line in screen) <= 110, max(screen, key=len)
    # the record class is a block of the screen: its first line is the label, the class and the first reason; a later reason follows on the line
    # where it fits the 110 columns, and where it does not the line ends at the semicolon and the reason starts the next one, under the first.  Its
    # lines joined by one blank are therefore the class and the reasons joined by "; ", wherever the screen broke them: the second reason of a run
    # that records a step -- what it launched from Python all the same, by a count, or the scheduled tokens it verified -- is longer than the bare
    # "launched from Python" of a run that records none, and does not fit behind the first
    assert screen[1].startswith("record class          orientation, not a number of record: reduced model;"), screen[1]
    block = screen[1 : next(index for index, line in enumerate(screen) if line.startswith("launch path"))]
    assert all(line.startswith(" " * 22) and line.strip() for line in block[1:]), block
    record = " ".join(line.strip() for line in block)
    assert record.startswith("record class          orientation, not a number of record: reduced model; "), record
    said = " ".join(line.strip() for line in screen)
    recorded = any(line.startswith("[02] verify step recorded: ") for line in lines)
    captured = _drafter_passes_recorded(lines)  # a step of the timed requests is two replays: the mode says what it observed, by a count
    reasons, path = data["record"]["reasons"], data["protocol"]["from_python"]
    if captured:
        assert "every step of the timed requests is two replays" in said and "no block call of a step was launched from Python" in said
        assert "both parts of a step replayed, no block call from Python" in said and not any(reason.startswith("launched from Python") for reason in reasons)
        assert "scheduled tokens verified in the place of the drafter's proposals" in reasons, "a seeded run verifies scheduled tokens: orientation"
        assert path == {"block_calls": [0, 0], "late_writes": [0, 0]}
    else:
        assert "launched from Python" in said and "no figure of this report is a controlled figure" in said
        counted = [
            reason for reason in reasons if reason.startswith("launched from Python: ") and reason.endswith(" block calls of the steps of the timed requests")
        ]
        assert (len(counted) == 1 and min(path["block_calls"]) > 0) if recorded else "launched from Python" in reasons, reasons
    assert "decode rate           not printed for a reduced model: its acceptance is scheduled, not measured" in screen
    assert not any("tokens/s" in line for line in screen), "a reduced model prints no rate"
    assert "checks      the checked request, against decode steps of the same tokens and against the reference: PASS" in screen
    assert "timed requests give the checked request's tokens and kept counts: PASS" in said
    assert ("kernels, traced steps: NOT OBSERVED (" if unobserved else "kernels, traced steps: PASS") in said
    assert "plain decode          not run by this mode: --perf without draft tokens reports it, in a run of its own" in screen
    assert any(line.startswith("report file           report.json ") for line in screen) and not any(line.startswith("text out  ") for line in screen)
    assert data["schema"] == "model-sample-performance-draft/2" and data["record"]["class"] == "orientation"
    assert data["record"]["reasons"][0] == "reduced model"
    assert data["record"]["performance_claim_eligible"] is False and data["statistics"]["decode_rate"]["value"] is None
    protocol = data["protocol"]
    assert (protocol["draft_tokens"], protocol["new_tokens"], protocol["timed_requests"]) == (drafted, 33, 2)
    assert (protocol["launch_path"], protocol["acceptance"]) == ("captured" if captured else "python", "scheduled")
    made = data["requests"]
    assert [request["kind"] for request in made] == ["warm-up", "timed", "timed", "traced"]
    assert {request["ids_sha256"] for request in made[1:]} == {
        data["checks"]["new_tokens_sha256"]
    }, "the timed and the traced request: the checked request's ids"
    assert made[1]["kept"] == made[2]["kept"] == made[3]["kept"] and set(made[1]["kept"]) == set(range(drafted + 1)), "the schedule keeps every count"
    assert all(entry["definition"] and entry["unit"] for entry in data["statistics"].values()), "a definition and a unit beside every statistic"
    assert len(data["model"]["drafter_served_by"]) == 13


@pytest.mark.L1
def test_the_performance_mode_with_draft_tokens_of_the_seeded_run_reports_and_writes_its_file(tmp_path):
    """``--draft-tokens 5 --perf`` on the reduced seeded model and the sample's stack, in a fresh interpreter, where the
    library the stack calls is installed: the checked request and its checks, a warm-up request, two timed requests of
    the loop of speculative decoding, the traced request and the kernel check on it.  The run ends in ``[02] PASS`` --
    or, where the profiler's records cannot be had, in ``RAN native stack (kernels not observed: ...)`` --, prints the
    mode's report in its reduced-model form (no rate; ``orientation``, with ``reduced model`` first among its reasons
    and, where a block call of a step was launched from Python, that count) on standard error, leaves standard output
    empty and writes the report file.  On compute capability 10.0 the file names the rows that served the drafter's
    attention core and head.  No time of it is held against anything."""
    import json

    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    _needs_the_library()
    report = tmp_path / "report.json"
    arguments = [*PERF_DRAFT, "--perf-report", str(report)]
    start = time.perf_counter()
    code, out, written = _fresh_interpreter(arguments, "[02]")
    tagged = [line for line in out.splitlines() if line.startswith("[02] ")]
    verdict = tagged[-1] if tagged else "no output"
    frost_routing.measured(_job_key(arguments[:-2]), f"{verdict}; {time.perf_counter() - start:.0f} s")
    if verdict.startswith("[02] SKIP"):
        assert " FAIL" not in out and "[02] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    assert code == 0 and " FAIL" not in out, out[-8000:]
    assert verdict == "[02] PASS" or verdict.startswith("[02] RAN native stack (kernels not observed: "), out[-6000:]
    assert written == "", f"a seeded run writes nothing to standard output; it holds\n{written[-3000:]}"

    def refuse(constant):
        raise AssertionError(f"the report file holds {constant}")

    text = report.read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=refuse)
    assert str(tmp_path) not in text, "no path in the file"
    _draft_mode_asserts(out, data)
    if tuple(torch.cuda.get_device_capability()) == (10, 0):  # the class the library's rows of the drafter serve
        served = data["model"]["drafter_served_by"]
        assert (served["draft.attention.core"], served["draft.head"]) == ("flashinfer.decode_attention", "flashinfer.mm_fp4_head"), served
        assert served["draft.token_choice"] == "torch.argmax+lookup", "the seeded list is smaller than the entry's width"


# ---------------------------------------------------------------------- a prompt fed in prompt passes
PROMPT_PROGRAM = """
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

STACK, SEQUENCES, TOKENS, STEPS = {stack!r}, {sequences}, {tokens}, {steps}


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"[prompt] {{name}}: {{text}}    {{'PASS' if held else 'FAIL'}}")
    return bool(held)


model = QwenDense.reduced()
text = model_samples.TextIO.synthetic(model.geometry.vocab)
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (TOKENS,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
common = dict(sequences=SEQUENCES, stack=STACK, device="cuda:0", capacity=TOKENS + STEPS + 2)
# the session of the route, in passes of 1,024 rows at most: up to them a pass is held to the decode steps of its tokens -- on the
# sample's stack it records its step, as a default run does -- and one that feeds decode steps
session = model_samples.Session(model, text, prefill="prompt-pass", pass_rows=1024, capture=STACK != "reference", **common)
decode = model_samples.Session(model, text, share=session, **common)
# on the sample's stack a third session feeds decode steps on the reference stack: what a pass of this stack is held to, byte for byte
plain = model_samples.Session(model, text, share=session, **{{**common, "stack": "reference"}}) if STACK != "reference" else None
others = [decode] if plain is None else [decode, plain]
try:
    say(session.plan_table(others))
    if session.check_kernels:
        say(census.table(session.plan))
except NotImplementedError as error:
    say(f"[prompt] SKIP {{error}}")
    raise SystemExit(0)
say(f"[prompt] {{model_samples.check_environment().header()}}")
session.load()
for other in others:
    other.load()
say(f"[prompt] {{session.stages.line()}}")
passed = True
if STACK == "reference":
    # the working memory of the pass against the family's allowance: what PyTorch held at most, beyond what it held in front
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    session.prefill(prompts)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - held
    rows = SEQUENCES * session.prompt_record.parts[0][1]
    allowance = model.pass_bytes(SEQUENCES, session.prompt_record.parts[0][1])
    text_ = f"a pass of {{rows}} rows took {{peak / 2**20:.0f}} MiB beyond what was held; the family's allowance is {{allowance / 2**20:.0f}} MiB"
    passed = hold("memory of a pass", 0 < peak <= allowance, text_) and passed
else:
    # a run: the prompt in passes, the decode steps behind it, the traced pass, the report and the session's own checks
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
    passed = own.ok
    unobserved = own.unobserved
# the two routes side by side, both fed from a fresh state: the lines of what a pass hands over
against = tie_out.prompt_checks(session, decode, prompts)
say(against.text())
passed = passed and against.ok
if plain is not None:
    # the whole pages of the prompt go through passes alone: reference chains on this stack too, so every line is gated
    pages = TOKENS - TOKENS % session.pass_model.page
    held = tie_out.prompt_checks(session, plain, [prompt[:pages] for prompt in prompts])
    say(held.text())
    passed = passed and held.ok and held.judged == 7
if STACK != "reference" and passed and unobserved:
    say(f"[prompt] RAN {{STACK}} stack (kernels not observed: {{unobserved}})")
else:
    say("[prompt] PASS" if passed else "[prompt] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _prompt_pass(stack, sequences, tokens, steps=12):
    """A session that feeds its prompt in prompt passes and one that feeds decode steps, on one load, in a fresh interpreter
    (``PROMPT_PROGRAM``): the run's lines.  On another stack than the reference a third session feeds decode steps on
    the reference stack, and the whole pages of the prompt are compared with it as well."""
    key = f"model sample qwen_dense prompt pass, {sequences} x {tokens} tokens, stack {stack}"
    unobserved = f"RAN {stack} stack (kernels not observed: "
    return _program(PROMPT_PROGRAM, "[prompt]", key, "run with a prompt pass", unobserved, stack=stack, sequences=sequences, tokens=tokens, steps=steps)


def _prompt_lines(out, which=0):
    """The lines of a comparison of the two routes in a run's output, by name: the first, or the one of index ``which``."""
    lines = out.splitlines()
    start = [index for index, line in enumerate(lines) if line.startswith("prompt passes against decode steps (")][which]
    return lines[start], {line[2:20].strip(): line for line in lines[start + 1 : start + 8]}


@pytest.mark.L0
def test_a_prompt_pass_on_the_reference_stack_leaves_the_bytes_of_its_decode_steps_on_the_device():
    """Sixteen sequences of 128 tokens on the reference stack, on the GPU: the prompt goes through two passes of 1,024 rows --
    the largest, the second on the second page of the cache -- and through 128 decode steps in a second session on
    the same load.  The prompt ends in a pass, so what stands behind it is a pass's own.  What the passes leave is
    what the decode steps leave, byte for byte, line by line: the parts, the position, the recurrent states, the
    history, the attention caches, the final-norm rows, and the row of either part with the first new token.  The
    working memory of a pass is inside the allowance the memory sentence counts for it."""
    out = _prompt_pass("reference", 16, 128)
    first, lines = _prompt_lines(out)
    assert first == "prompt passes against decode steps (16 sequences, a prompt of 128 tokens fed as 2 x 64 tokens; 2 layers)"
    for name in ("parts", "position", "recurrent state", "history", "attention cache", "last rows", "first new token"):
        assert lines[name].endswith("    PASS"), lines[name]
    assert "byte-identical" in lines["recurrent state"] and "byte-identical" in lines["last rows"]
    assert "the row of each of its 2 parts (the ids of its last token, the ids behind it, their logits) byte-identical" in lines["first new token"]
    assert "the prompt of this session goes through prompt passes of up to 64 tokens per sequence, " in out
    assert "stack reference, 16 sequences x 64 tokens per sequence" in out, "the table of a pass under the table of the step"
    memory = [line for line in out.splitlines() if line.startswith("[prompt] memory of a pass: a pass of 1024 rows took ")]
    assert len(memory) == 1 and memory[0].endswith("    PASS"), memory
    frost_routing.measured("model sample qwen_dense prompt pass, 16 x 128 tokens, stack reference: memory", memory[0].split(": ", 1)[1])


@pytest.mark.L0
def test_decode_steps_behind_a_prompt_pass_on_the_native_stack_pass_the_checks_of_the_run():
    """The sample's stack with its prompt in prompt passes, sixteen sequences of 65 tokens: one pass of 1,024 rows on
    reference chains, one decode step -- a replay of the recorded step, at the first position of the cache's second
    page -- and twelve replayed decode steps behind it, on the kernels of the stack.  The run's own checks hold it:
    the replayed steps launched again from Python behind the prompt fed again by its route, every provider block of
    the steps against the reference stack, the tokens, the kernels of the traced steps; the report names the route
    and the parts.  Side by side with the same prompt through decode steps of the same stack the integer lines hold
    -- the parts, the position --; no band is declared for the distance between the chains of a pass and the kernels
    of the decode steps, so every byte line is reported with its largest distance, never passed, and holds finite
    values.  The pass itself is held byte for byte: the first 64 tokens of the prompt, one pass of this stack,
    against 64 decode steps of a session of the reference stack on the same load -- all seven lines gated."""
    _needs_the_library()
    out = _prompt_pass("native", 16, 65)
    lines = out.splitlines()
    assert "the prompt of this session goes through prompt passes of up to 64 tokens per sequence, " in out
    assert "stack native, 16 sequences x 64 tokens per sequence" in out, "the table of a pass under the table of the step"
    assert any(line.startswith("first token ") and "prefill route: prompt pass, 65 tokens as 64 tokens + 1 decode step; not a time" in line for line in lines)
    checks = [line for line in lines if line.startswith("checks (16 sequences, ")]
    assert checks == ["checks (16 sequences, 12 steps: 12 decode; behind a prompt of 65 tokens fed as 64 tokens + 1 decode step)"], checks
    recorded = [line for line in lines if line.startswith("  recorded step  ") or line.startswith("  replay  ")]
    assert len(recorded) == 1 and recorded[0].endswith("    PASS"), recorded
    if recorded[0].startswith("  recorded step  "):  # the step was recorded and replayed: the recomputation stands behind the prompt
        assert "the replayed steps at positions 65-76 (behind a prompt of 65 tokens fed in prompt passes, 12 steps that feed on their own token" in recorded[0]
    assert sum(line.startswith("  tokens  ") and line.endswith("    PASS") for line in lines) == 1
    assert sum(line.startswith("    the prompt's passes: fed again by the route ") and "a pass is not held to decode steps here" in line for line in lines) == 1
    assert "    the prompt's passes: 65 tokens fed as 64 tokens + 1 decode step in front of the traced window, their kernels not observed" in lines
    first, compared = _prompt_lines(out)
    assert first == "prompt passes against decode steps (16 sequences, a prompt of 65 tokens fed as 64 tokens + 1 decode step; 2 layers)"
    for name in ("parts", "position"):
        assert compared[name].endswith("    PASS"), compared[name]
    for name in ("recurrent state", "history", "attention cache", "last rows", "first new token"):
        assert compared[name].endswith("the decode steps run on kernels)    REPORTED"), compared[name]
        distance = re.search(r"\(largest distance ([^;]+); ", compared[name])
        assert distance is None or math.isfinite(float(distance.group(1))), compared[name]
    first, held = _prompt_lines(out, 1)
    assert first == "prompt passes against decode steps (16 sequences, a prompt of 64 tokens fed as 64 tokens; 2 layers)"
    for name in ("parts", "position", "recurrent state", "history", "attention cache", "last rows", "first new token"):
        assert held[name].endswith("    PASS"), held[name]
    assert all("byte-identical    PASS" in held[name] for name in ("recurrent state", "history", "attention cache", "last rows", "first new token"))
    observed = [line for line in lines if line.startswith("  kernels  ")]
    frost_routing.measured(
        "model sample qwen_dense prompt pass, 16 x 65 tokens, stack native: the kernel check and the two routes side by side",
        "; ".join(
            [
                *(line.split("    ")[-1] for line in observed),
                *(f"{name} {line.rsplit('    ', 1)[-1]}" for name, line in compared.items()),
                "the pass against decode steps of the reference stack: " + ", ".join(f"{name} {line.rsplit('    ', 1)[-1]}" for name, line in held.items()),
            ]
        ),
    )


# ---------------------------------------------------------------------- the attention layers of a prompt pass on the gated attention block
BLOCK_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import census, tie_out
from model_samples.loop import parts_text
from model_samples.qwen_dense import QwenDense

STACK, SEQUENCES, PROMPTS, STEPS, DRAFT, ALONE, LAYERS = {stack!r}, {sequences}, {prompts!r}, {steps}, {draft}, {alone}, {layers}
WHOLE_RUN = {whole_run}  # the verdict of the whole of a run's own checks counts into this program's


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"[block] {{name}}: {{text}}    {{'PASS' if held else 'FAIL'}}")
    return bool(held)


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def standing(session):
    return [t.clone() for layer in session.state.standing() for t in layer] + [session.state.hidden.clone(), session.state.greedy.clone()]


model = QwenDense.reduced(LAYERS)
text = model_samples.TextIO.synthetic(model.geometry.vocab)
common = dict(sequences=SEQUENCES, device="cuda:0", capacity=max(sum(calls) for calls in PROMPTS) + STEPS + DRAFT + 8)
# the session of the route, one that feeds decode steps on the same stack -- the route a run is held to -- and one on the reference stack
session = model_samples.Session(model, text, stack=STACK, prefill="prompt-pass", capture=True, **common)
decode = model_samples.Session(model, text, stack=STACK, share=session, **common)
plain = model_samples.Session(model, text, stack="reference", share=session, **common)
others = [decode, plain]
if DRAFT:  # two sessions whose steps are of DRAFT + 1 tokens per sequence: one behind a pass, one behind decode steps
    behind_pass = model_samples.Session(model, text, stack=STACK, draft_tokens=DRAFT, share=session, **common)
    behind_steps = model_samples.Session(model, text, stack=STACK, draft_tokens=DRAFT, share=session, **common)
    others += [behind_pass, behind_steps]
try:
    say(session.plan_table(others))
except NotImplementedError as error:
    say(f"[block] SKIP {{error}}")
    raise SystemExit(0)
say(f"[block] {{model_samples.check_environment().header()}}")
session.load()
for other in others:
    other.load()
of_pass = session.pass_plan(min(sum(PROMPTS[0]), session.pass_chunk))  # the plan of the first prompt's pass: the row of the block and its exact kernels
launched = sum(kernel.launches for kernel in of_pass["attention.prompt"].kernels if kernel.relation == "exact")
say(f"[block] the row of attention.prompt: {{of_pass.rows['attention.prompt'].key}}, band {{of_pass.rows['attention.prompt'].band}}, {{launched}} exact launches a call")
passed, unobserved = True, ""
for calls in PROMPTS:
    tokens, name = sum(calls), " + ".join(str(n) for n in calls)
    generator = torch.Generator().manual_seed(tokens)
    prompts = [torch.randint(0, model.geometry.vocab, (tokens,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
    fed = [[prompt[sum(calls[:k]) : sum(calls[: k + 1])] for prompt in prompts] for k in range(len(calls))]
    handed = fed[0] if len(fed) == 1 else fed
    # the route against decode steps of the reference stack, then of its own stack: a held pass, its kernel rows judged in their bands; the
    # pass as the run makes it handed over; and the ids of that feed.  Against the reference stack every byte line is gated
    for other in (plain, decode):
        against = tie_out.prompt_checks(session, other, handed)
        say(against.text())
        passed = passed and against.ok
    # behind the comparison, a run of the route and the run's own checks: the prompt in its calls, the decode steps behind it, and the
    # checks, which feed the run's passes again with the block's own results going on.  Their line ``cache rows`` holds every row a
    # call of the block wrote to the end of the prompt, byte for byte -- the comparison above holds those rows on its held pass, where
    # the chain's results go on.  The kernel check is this program's own, at its end: the first prompt's pass, traced on its own.
    # Where a cell does not count the whole of these checks (WHOLE_RUN), their lines are printed all the same and the cell reads them
    session.reset(fresh=True)
    for call in fed:
        ids = session.prefill(call)
    session.read(ids)
    for _ in range(STEPS):
        ids = session.step(ids)
        session.read(ids)
    session.read_tail()
    own = tie_out.run_checks(session, prompt_tokens=tokens, kernels=tie_out.DEFERRED)
    say(own.text())
    passed = passed and (own.ok or not WHOLE_RUN)
    # what a pass hands over: the same decode steps behind it as behind the decode-step route, id for id
    session.reset(fresh=True)
    decode.reset(fresh=True)
    for call in fed:
        mine, theirs = session.prefill(call), decode.prefill(call)
    first = standing(session)
    routed, stepped = [mine.clone()], [theirs.clone()]
    for _ in range(STEPS):
        mine, theirs = session.step(mine), decode.step(theirs)
        routed.append(mine.clone())
        stepped.append(theirs.clone())
    equal = sum(same(a, b) for a, b in zip(routed, stepped))
    said = f"{{equal}} of {{STEPS + 1}} id rows equal to the decode-step route's (behind the prompt and behind each of {{STEPS}} decode steps)"
    passed = hold(f"hand-over to decode steps, {{SEQUENCES}} x {{name}} tokens", equal == STEPS + 1, said) and passed
    # the same prompt a second time from a zero state: the same bytes
    session.reset(fresh=True)
    for call in fed:
        again = session.prefill(call)
    second = standing(session)
    twice = same(again, routed[0]) and len(first) == len(second) and all(same(a, b) for a, b in zip(first, second))
    passed = hold(f"a second run, {{SEQUENCES}} x {{name}} tokens", twice, "the ids, the final-norm rows and the state behind the prompt, byte for byte") and passed
    if DRAFT and calls is PROMPTS[0] and len(calls) == 1:
        # a step of DRAFT + 1 tokens per sequence behind the prompt, fed the ids the decode steps chose: behind a pass -- the
        # route's pass on the state of that session, driven here (the route feeds the prompt of a session of decode steps) --
        # and behind decode steps
        ids = torch.stack(prompts).to(session.device)
        behind_pass.reset(fresh=True)
        behind_steps.reset(fresh=True)
        session._running = session.pass_plan(tokens)
        kept, _ = model.prompt_pass(session._pass_call, behind_pass.weights, behind_pass.state, ids.reshape(-1), tokens)
        stepped_ids = behind_steps.prefill(prompts)
        window = torch.stack(stepped[: DRAFT + 1], dim=1).contiguous()
        after_pass = behind_pass.verify(window).clone()
        after_steps = behind_steps.verify(window).clone()
        behind_pass.accept(DRAFT)
        behind_steps.accept(DRAFT)
        wanted = torch.stack(stepped[1 : DRAFT + 2], dim=1)
        said = (
            f"the ids of a step of {{DRAFT + 1}} tokens per sequence behind a pass are those of the same step behind decode steps; "
            f"{{int((after_pass == wanted).sum())}} of {{wanted.numel()}} are the ids {{DRAFT + 1}} decode steps chose"
        )
        passed = hold(f"hand-over to a step of several tokens, {{SEQUENCES}} x {{name}} tokens", same(kept, stepped_ids) and same(after_pass, after_steps), said) and passed
# a prompt of one token per sequence: the block's form starts at two tokens, so the route feeds the token as a decode step
# -- the session's own record of its parts says so -- and chooses the ids the decode-step route chooses
generator = torch.Generator().manual_seed(1)
prompts = [torch.randint(0, model.geometry.vocab, (1,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
session.reset(fresh=True)
decode.reset(fresh=True)
mine, theirs = session.prefill(prompts), decode.prefill(prompts)
fed_as = [tuple(int(n) for n in part) for part in session.prompt_record.parts]
said = f"fed as {{parts_text(fed_as)}}, no pass and no call of the block; the ids behind it are those of the decode-step route"
passed = hold(f"a prompt of one token, {{SEQUENCES}} x 1 token", fed_as == [(0, 1)] and same(mine, theirs), said) and passed
if ALONE:
    # the decode steps of this run multiply the attention in-projection in the row order the load keeps for the block; a
    # session on a load of its own keeps the checkpoint's order: the same ids, logits and state, byte for byte
    alone = model_samples.Session(model, text, stack=STACK, capture=False, **common)
    alone.plan_table()
    alone.load()
    kinds = (type(session.weights.layers[-1].in_proj.stored).__name__, type(alone.weights.layers[-1].in_proj.stored).__name__)
    generator = torch.Generator().manual_seed(1)
    prompts = [torch.randint(0, model.geometry.vocab, (8,), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
    runs = []
    for one in (decode, alone):
        one.reset(fresh=True)
        ids = one.prefill(prompts)
        chosen = [ids.clone()]
        for _ in range(STEPS):
            ids = one.step(ids)
            chosen.append(ids.clone())
        runs.append((chosen, [logits.clone() for logits in one.record.logits[: one.record.count]], standing(one)))
    equal = all(len(a) == len(b) and all(same(x, y) for x, y in zip(a, b)) for a, b in zip(*runs))
    said = f"decode steps on the stored in-projection as {{kinds[0]}} and as {{kinds[1]}}: the ids, the logits and the state, byte for byte"
    passed = hold("row order of the stored in-projection", equal and kinds == ("BandOrderWeight", "ScaledTensor"), said) and passed
# the kernels of the first prompt's pass: the pass as the run makes it, traced on its own and held call by call to the rows of its plan --
# the block's kernels of a call in the order of its row, as often as the row says, with no kernel and no copy between them
generator = torch.Generator().manual_seed(sum(PROMPTS[0]))
prompts = [torch.randint(0, model.geometry.vocab, (sum(PROMPTS[0]),), generator=generator, dtype=torch.int32) for _ in range(SEQUENCES)]
session.reset(fresh=True)
session.prefill(prompts)
status, unobserved, kernel_lines = tie_out.pass_kernel_check(session)
for line in kernel_lines:
    say(line)
passed = passed and status != census.FAIL
if passed and unobserved:
    say(f"[block] RAN {{STACK}} stack (kernels not observed: {{unobserved}})")
else:
    say("[block] PASS" if passed else "[block] FAIL")
raise SystemExit(0 if passed else 1)
"""


def _block_pass(stack, sequences, prompts, steps=6, draft=0, alone=False, layers=2, whole_run=True):
    """A session whose prompt passes run their attention layers on ``cudnn.GatedAttentionBlockFwd``, in a fresh interpreter
    (``BLOCK_PROGRAM``): the run's lines.  ``prompts``: the prompts to feed, each as the token counts of its ``prefill``
    calls.  ``draft``: with a step of ``draft + 1`` tokens per sequence behind the first prompt; ``alone``: with decode
    steps on a load of their own; ``layers``: the last layers of the published order the model has (two: one attention
    layer; five: two).  ``whole_run``: the verdict of the whole of the runs' own checks counts into the program's, a
    band of the decode steps behind a prompt among them; a cell without it holds their line ``cache rows`` all the
    same (``_block_lines``), holds the block's line in the passes they feed again by name (``_block_rows_fed_again``)
    and keeps their text (``_checks_text``)."""
    key = f"model sample qwen_dense prompt pass on the gated attention block, {sequences} sequences, prompts {prompts}, stack {stack}, {layers} layers"
    unobserved = f"RAN {stack} stack (kernels not observed: "
    return _program(
        BLOCK_PROGRAM,
        "[block]",
        key,
        "run with the block in a prompt pass",
        unobserved,
        whole_run=whole_run,
        stack=stack,
        sequences=sequences,
        prompts=prompts,
        steps=steps,
        draft=draft,
        alone=alone,
        layers=layers,
    )


#: the line of a run's own checks that holds the cache rows the judged calls of its passes wrote (``tie_out.run_checks``), up to its count of rows
CACHE_ROWS = (
    "  cache rows        the prompt's passes: every row a judged call wrote into the cache of its layer is, behind the prompt, byte for byte "
    "what the call left there "
)


def _checks_of_runs(lines):
    """A program's lines apart from the checks of its runs, and those checks, run by run: each from its line ``checks (`` to the
    last line that stands under it."""
    rest, runs, at = [], [], 0
    while at < len(lines):
        if lines[at].startswith("checks ("):
            end = next((index for index in range(at + 1, len(lines)) if not lines[index].startswith("  ")), len(lines))
            runs.append(lines[at:end])
            at = end
        else:
            rest.append(lines[at])
            at += 1
    return rest, runs


def _block_cache_rows(lines, sequences, prompts, attention_layers=1):
    """What every cell of the block holds of the runs its program makes behind the comparisons, one a prompt.  The run's own
    checks feed its passes again with the block's own results going on, as the run's do, and print ONE line ``cache
    rows``: every row a judged call of the block wrote into the cache of its layer is, behind the prompt, byte for byte
    what the call left there.  The line ends ``PASS`` and counts the rows of every position of the prompt, per sequence
    and attention layer -- the prompts of these cells are fed in passes alone, none in a part of one token.  A run
    without the line, with two of them, or with one that fails or counts other rows fails the cell: a row changed
    behind its call where the block's own results go on is seen by this line and by no line of the comparison.
    -> the program's lines without the checks of its runs."""
    rest, runs = _checks_of_runs(lines)
    assert len(runs) == len(prompts), f"the checks of one run a prompt: {[run[0] for run in runs]}"
    for calls, checks in zip(prompts, runs):
        of = f"checks ({sequences} sequence{'s' if sequences > 1 else ''}, "
        assert checks[0].startswith(of) and f"; behind a prompt of {sum(calls)} tokens fed as " in checks[0] and "decode step" not in checks[0], checks[0]
        kept = [line for line in checks if line.startswith("  cache rows  ")]
        rows = f"({sequences * sum(calls) * attention_layers:,} pool rows of {attention_layers} attention layer{'s' if attention_layers != 1 else ''})"
        assert kept == [f"{CACHE_ROWS}{rows}    PASS"], kept or checks
    return rest


def _checks_text(out):
    """The record of a cell that does not count the whole of its runs' own checks (``_block_pass``): the text of those checks,
    whole, and their lines that end ``FAIL``.  Such a cell prints the text and names the lines in the routing record:
    a line that does not hold there is shown, never hidden."""
    runs = _checks_of_runs(out.splitlines())[1]
    return "\n".join(line for checks in runs for line in checks), [
        f"{checks[0]}: {line.strip()}" for checks in runs for line in checks if line.endswith("FAIL")
    ]


def _block_rows_fed_again(out, prompts, attention_layers=1):
    """What the cell of four sequences holds of its runs' own checks by name, beside their line ``cache rows`` and their
    verdict as a whole: the block in the passes those checks feed again, where the block's own results go on -- the
    comparison judges the block on its held pass, where the chain's go on.  Per run, one a prompt: ONE line ``blocks``
    of the prompt's passes, which ends ``PASS``, and under it ONE line of ``attention.prompt``, inside the band of its
    row and ending ``PASS``, of a call per attention layer and pass of the prompt -- the passes are those the run's
    first line says it fed --, its four cosines above 0.999.  A run without that line, with two of them or with one
    that fails fails the cell, whatever else of the run's checks holds or does not.  -> the block's lines, one a run."""
    runs = _checks_of_runs(out.splitlines())[1]
    assert len(runs) == len(prompts), f"the checks of one run a prompt: {[run[0] for run in runs]}"
    rows = []
    for checks in runs:
        where = f"in the passes a run's checks feed again, {checks[0]}"
        at = [index for index, line in enumerate(checks) if line.startswith("  blocks            the prompt's passes: ")]
        assert len(at) == 1 and checks[at[0]].endswith("    PASS"), f"the kernel rows {where}: {[checks[index] for index in at]}"
        end = next((index for index in range(at[0] + 1, len(checks)) if not checks[index].startswith("    ")), len(checks))
        of_block = [line for line in checks[at[0] + 1 : end] if line.startswith("    attention.prompt ")]
        found = PASS_ROW_LINE.match(of_block[0]) if len(of_block) == 1 else None
        assert found and found.group(3, 4) == ("attention_block_extend", "PASS"), f"the block's line {where}: {of_block}"
        fed = re.search(r" fed as ([0-9][0-9,x +]*) tokens\)$", checks[0])  # passes alone, equal ones side by side as one term: ``2 x 64 + 2 tokens``
        assert fed, f"a prompt fed in passes alone, {where}"
        passes = sum(int(term.split(" x ")[0]) if " x " in term else 1 for term in fed.group(1).split(" + "))
        assert int(found.group(2)) == attention_layers * passes, f"a call per attention layer and pass of the block {where}: {of_block[0]}"
        cosines = [float(value) for value in re.findall(r"cosine >= (-?[0-9.]+)", of_block[0])]  # the branch, the gated output, the key rows, the value rows
        assert len(cosines) == 4 and min(cosines) > 0.999, f"the four cosines of the block {where}: {of_block[0]}"
        rows.append(of_block[0])
    return rows


def _block_lines(out, sequences, prompts, stack, kernels=True, attention_layers=1):
    """What every cell of the block holds of a run's lines: the plan of a pass names the block, and its row has eight exact
    launches a call.  Per prompt, against decode steps of the reference stack and of the run's own stack: the pass is
    a held pass -- the chain's results go on -- whose kernel rows are judged in their bands, the block's line among
    them (the rows the run's table of a pass names, and the in-projection's in a pass of at most 32 rows: the line
    counts the rows judged under it); the pass as the run makes it is handed over; and the ids of that feed are those of the decode steps
    (``next token``).  The integer lines pass; the byte lines are gated and byte-identical against the reference
    stack, and reported, never failed, against the run's own stack, whose decode steps run on kernels.  Behind the
    comparisons of a prompt, a run of the route and its own checks: their line ``cache rows`` holds the rows the
    block's calls wrote, the block's own results going on (``_block_cache_rows``).  The hand-over to decode steps
    and the second run hold.  The kernels of the first prompt's pass, traced on its own: every call held to the row
    of its block, the block's eight of a call in the order of its row with nothing between them, once per attention
    layer -- at every sequence count.  -> the block's lines, two per prompt."""
    lines = _block_cache_rows(out.splitlines(), sequences, prompts, attention_layers)  # the checks of the runs: read there, and not among the lines below
    assert any(
        line.startswith("  attention.prompt ") and " cuDNN FE " in line and " cudnn.GatedAttentionBlockFwd " in line for line in lines
    ), "the plan of a pass"
    assert f"[block] the row of attention.prompt: {BLOCK_ROW}, band attention_block_extend, 8 exact launches a call" in lines, "the row of the block"
    with_row = _pass_has_the_kernel_row(lines)  # the recurrence of a linear-attention layer of the pass is on its kernel row too: from the run's own table
    with_library = _pass_has_the_library_row(lines)  # ... and the out-projection of that layer on the library's row: from the same table
    with_graph = _pass_has_the_graph_rows(lines)  # ... or both projections on the graph the sample builds, where the table of a full pass names it
    behind = _pass_rows_behind(lines)  # ... and the MLP's and the head's blocks on the decode step's kernel rows in a full pass: from the same table
    with_norm = PASS_NORM_BLOCK in _pass_kernel_rows(lines)  # ... and the norm on its row, in the stacks of that row: from the same table
    # the kernel rows every pass of the run has.  With the graph the in-projection is on a kernel row at every row count of a pass (its entry
    # to 32 rows, the graph behind them), and so is the out-projection on the sample's stack (the library's row in front of the graph's first)
    projections = ([PASS_IN_BLOCK] + [PASS_OUT_BLOCK] * (stack == "native")) if with_graph else [PASS_OUT_BLOCK] * with_library
    rows = sorted([PASS_NORM_BLOCK] * with_norm + [PASS_KERNEL_BLOCK] * with_row + projections + ["attention.prompt", *behind])
    firsts = [line for line in lines if line.startswith("prompt passes against decode steps (")]
    assert len(firsts) == 2 * len(prompts), firsts
    of_rows = [index for index, line in enumerate(lines) if line.startswith("  blocks of a pass  ")]
    assert len(of_rows) == 2 * len(prompts), [lines[index] for index in of_rows]
    # a comparison: the rows judged under its line are those rows -- the MLP's gate / up's among them at every row count of a pass, where the
    # MLP's rows serve -- and the in-projection's, where a pass has at most 32 rows -- or, with the graph, where the in-projection is among
    # those rows, the out-projection's from the graph's first row count on the stack of the entries
    some = PASS_OUT_BLOCK if with_graph else PASS_IN_BLOCK
    for index in of_rows:
        end = next((at for at in range(index + 1, len(lines)) if not lines[at].startswith("    ")), len(lines))
        under = sorted(found.group(1) for found in map(PASS_ROW_LINE.match, lines[index + 1 : end]) if found)
        assert under in (rows, sorted({some, *rows})), f"the kernel rows of the passes of a prompt: {under}"
        counted = f"  blocks of a pass  {len(under)} of {len(under)} kernel row{'s' if len(under) > 1 else ''} of the passes inside their bands against the "
        assert lines[index].startswith(counted) and lines[index].endswith("    PASS"), lines[index]
    judged = [found.groups() for found in map(PASS_ROW_LINE.match, lines) if found and found.group(1) in (PASS_KERNEL_BLOCK, "attention.prompt")]
    names = ([PASS_KERNEL_BLOCK] if with_row else []) + ["attention.prompt"]
    bands = ([_pass_kernel_band(lines)] if with_row else []) + ["attention_block_extend"]  # the band of the recurrence's row: of the row the table names
    wanted = [(name, band, "PASS") for name, band in zip(names, bands)] * (2 * len(prompts))  # a line per kernel row and comparison, in the order of the layers
    assert sorted((name, band, verdict) for name, _, band, verdict in judged) == sorted(wanted), judged
    served = [line for line in lines if PASS_ROW_LINE.match(line) and line.startswith("    attention.prompt ")]
    chosen = [line for line in lines if line.startswith("  next token        the ids behind the prompt and behind each of its ")]
    handed_over = [line for line in lines if line.startswith("  hand-over  ")]
    assert len(served) == len(chosen) == len(handed_over) == 2 * len(prompts), served + chosen + handed_over
    assert all(line.endswith("    PASS") for line in chosen + handed_over), chosen + handed_over
    assert all("are those of the decode steps    PASS" in line for line in chosen)
    for line in served:
        assert "the pool rows of a call those its attention read; the rest of the pool untouched; the 8-bit operand the cast of the gated output; " in line
        cosines = [float(value) for value in re.findall(r"cosine >= (-?[0-9.]+)", line)]  # the branch, the gated output, the key rows, the value rows
        assert len(cosines) == 4 and min(cosines) > 0.999, line
    integers = [line for line in lines if line.startswith(("  parts  ", "  position  "))]
    assert len(integers) == 4 * len(prompts) and all(line.endswith("    PASS") for line in integers), integers
    of_bytes = [line for line in lines if line.startswith(("  recurrent state", "  history", "  attention cache", "  last rows", "  first new token"))]
    assert len(of_bytes) == 10 * len(prompts), of_bytes
    for at in range(0, len(of_bytes), 10):  # per prompt: against the reference stack, then against the run's own stack
        assert all("byte-identical    PASS" in line for line in of_bytes[at : at + 5]), "a held pass against decode steps of reference chains: every byte gated"
        assert all(
            line.endswith("the decode steps run on kernels)    REPORTED") for line in of_bytes[at + 5 : at + 10]
        ), "no band is declared for a byte line against decode steps on kernels: reported, finite"
    handed = [line for line in lines if line.startswith("[block] hand-over to decode steps, ")]
    twice = [line for line in lines if line.startswith("[block] a second run, ")]
    assert len(handed) == len(twice) == len(prompts) and all(line.endswith("    PASS") for line in handed + twice), handed + twice
    single = [line for line in lines if line.startswith(f"[block] a prompt of one token, {sequences} x 1 token: fed as 1 decode step, ")]
    assert len(single) == 1 and single[0].endswith("    PASS"), single
    if kernels:
        traced = [line for line in lines if line.startswith("  kernels, a pass   ")]
        assert len(traced) == 1 and traced[0].endswith("    PASS"), traced
        assert "the records show " not in traced[0], f"the records of the traced pass were not cut into its calls: {traced[0]}"
        several = f"; the exact kernels of {attention_layers} call{'s' if attention_layers > 1 else ''} of several held in the order of their row, with "
        assert several + "nothing between them" in traced[0], "the block's eight of a call, once per attention layer"
        assert f"({sequences} x {sum(prompts[0])} tokens)    PASS" in traced[0], "the whole first pass was traced"
        engines = re.search(r"; (\d+) of (\d+) calls of an operation with an engine of its own launched its kernels", traced[0])
        assert bool(engines) == with_row and (not engines or engines.group(1) == engines.group(2)), traced[0]
    return served


def _block_calls(line):
    """The calls a line of the block counts (``_block_lines``): one per attention layer and pass of the prompt."""
    return int(PASS_ROW_LINE.match(line).group(2))


def _block_said(line):
    """What a line of the block says of its calls, for the routing record: the text behind the count."""
    return line.split(" calls  ", 1)[1]


#: the provider key of the gated attention block's rows in the table of a prompt pass
BLOCK_ROW = "fe.gated_attention_block_extend"


def _needs_the_block(stack):
    """Skips by name where a cell of the gated attention block has no block to hold: no GPU; a GPU class on which no row
    of the block serves the attention layer of a pass of ``stack`` -- read from the family's table, so the cells follow
    its rows --, where that layer is its reference chain; and, on the sample's own stack, no library
    (``_needs_the_library``).  A skipped cell is uncovered, not passing."""
    from model_samples.qwen_dense import configs  # on the path while the fixture holds the program

    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    cc = tuple(torch.cuda.get_device_capability())
    rows = [row for row in configs.PROMPT_PROVIDERS["attention.prompt"] if row.key == BLOCK_ROW and stack in row.stacks]
    if not any(row.serves_class(cc) for row in rows):
        claimed = " or ".join(dict.fromkeys(row.classes_text() for row in rows)) or "no GPU class"
        pytest.skip(
            f"the rows of cudnn.GatedAttentionBlockFwd in a prompt pass of the stack {stack} claim {claimed}; this device is {cc[0]}.{cc[1]}, "
            "where the layer is its reference chain: uncovered, not passing"
        )
    if stack == "native":
        _needs_the_library()


@pytest.mark.L0
def test_the_attention_block_serves_the_prompt_passes_of_one_sequence_on_the_native_stack(sample):
    """One sequence on the sample's stack, the attention layer of every pass in ONE call of ``cudnn.GatedAttentionBlockFwd``
    at the model's widths, in pages of 64 from position 0: a prompt of 65 tokens (one pass, into the first row of the
    second page) and one of 40 + 90 in two calls -- passes of 40, 24 and 66 tokens, the second and third on a cache
    that holds rows.  Every call of the block is held to the layer's reference chain by the band of its row; the ids
    behind the prompt and behind each part are those of decode steps, of the reference stack and of the run's own;
    the decode steps behind the prompt choose the ids they choose behind the decode-step route; a second run leaves
    the same bytes; the decode steps of the run multiply the in-projection in the row order the load keeps for the
    block and leave the bytes of a load in the checkpoint's order; and a traced pass launched the block's eight
    kernels for its attention layer, in order, under their names."""
    _needs_the_block("native")
    prompts = [[65], [40, 90]]
    out = _block_pass("native", 1, prompts, alone=True)
    served = _block_lines(out, 1, prompts, "native")
    assert [_block_calls(line) for line in served] == [1, 1, 3, 3], served
    order = [line for line in out.splitlines() if line.startswith("[block] row order of the stored in-projection: ")]
    assert len(order) == 1 and order[0].endswith("    PASS") and "as BandOrderWeight and as ScaledTensor" in order[0], order
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the gated attention block, 1 sequence, stack native: the block against the layer's chain",
        "; ".join(_block_said(line) for line in served[::2]),
    )


@pytest.mark.L1
def test_the_attention_block_serves_the_smallest_pass_and_a_pass_of_one_page_of_one_sequence(sample):
    """One sequence on the sample's stack, the other lengths around a page: a prompt of 64 tokens (one page, to its last row)
    and one of 2 (the smallest pass).  The lines are those of the L0 cell of one sequence."""
    _needs_the_block("native")
    prompts = [[64], [2]]
    out = _block_pass("native", 1, prompts)
    served = _block_lines(out, 1, prompts, "native")
    assert all(_block_calls(line) == 1 for line in served), served
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the gated attention block, 1 sequence, 2 and 64 tokens, stack native: the block against the layer's chain",
        "; ".join(_block_said(line) for line in served[::2]),
    )


@pytest.mark.L1
def test_the_attention_block_serves_the_prompt_passes_of_four_sequences_on_the_native_stack(sample):
    """Four sequences on the sample's stack: prompts of 65 tokens, of the longest pass of four sequences (every row a
    pass has: ``PASS_ROWS`` of the family's configuration, 2,048 tokens per sequence today), of 30 + 100 in two calls
    -- passes of 30, 34 and 66 tokens --, of 64 (one page) and of 2 (the smallest pass).  The rows of a call stand
    sequence by sequence, and every sequence has its own pages; the lines are those of the cell of one sequence, but
    for the kernels: the block's eight launches of the traced pass are held alone, in order and with no kernel
    between them.

    The cell counts the verdict of the whole of its runs' own checks, as every cell of the block does: a line of them
    that ends ``FAIL`` fails it, the band of the decode step's state (``gdn_step``) behind the prompt of 64 tokens
    among them.

    Of those checks it also holds by name the block's line in the passes they feed again, where the block's own
    results go on, inside its band in every run (``_block_rows_fed_again``)."""
    from model_samples.qwen_dense import configs  # on the path while the fixture holds the program

    _needs_the_block("native")
    prompts = [[65], [configs.PASS_ROWS // 4], [30, 100], [64], [2]]
    out = _block_pass("native", 4, prompts)
    served = _block_lines(out, 4, prompts, "native")
    again = _block_rows_fed_again(out, prompts)
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the gated attention block, 4 sequences, stack native: the block against the layer's chain",
        "; ".join(_block_said(line) for line in served[::2]),
    )
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the gated attention block, 4 sequences, stack native: the block in the passes the runs' own checks feed again",
        "; ".join(_block_said(line) for line in again),
    )


@pytest.mark.L0
def test_the_attention_block_serves_a_prompt_pass_of_sixteen_pages_of_one_sequence(sample):
    """One sequence, a prompt of 1,024 tokens: one pass, one call of the block over sixteen pages of the cache, held to the
    decode steps of its tokens.  The cosines, the pool rows, the 8-bit operand, the ids and the hand-over gate as
    everywhere.  The longest pass has eight times these rows: it is held to passes of this size at ``L0`` (the cell
    of the sample's stack in ``test_model_sample_qwen_dense_prompt_rows``) and to its own decode steps at ``L1``
    (the next cell)."""
    _needs_the_block("native")
    prompts = [[1024]]
    out = _block_pass("native", 1, prompts)
    served = _block_lines(out, 1, prompts, "native")
    assert all(_block_calls(line) == 1 for line in served), served
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the gated attention block, 1 x 1,024 tokens, stack native: the block against the layer's chain",
        _block_said(served[0]),
    )


@pytest.mark.L1
def test_the_attention_block_serves_the_longest_prompt_pass_of_one_sequence(sample):
    """One sequence, a prompt of as many tokens as a pass has rows (``PASS_ROWS`` of the family's configuration: 8,192
    today, 128 pages): the longest pass, one call of the block over all its pages, held to the decode steps of its
    tokens -- of the reference stack and of the run's own.  The cosines, the pool rows, the 8-bit operand, the ids
    and the hand-over gate as everywhere."""
    from model_samples.qwen_dense import configs  # on the path while the fixture holds the program

    _needs_the_block("native")
    prompts = [[configs.PASS_ROWS]]
    out = _block_pass("native", 1, prompts)
    served = _block_lines(out, 1, prompts, "native")
    assert all(_block_calls(line) == 1 for line in served), served
    frost_routing.measured(
        f"model sample qwen_dense prompt pass on the gated attention block, 1 x {configs.PASS_ROWS:,} tokens, stack native: the block against the layer's chain",
        _block_said(served[0]),
    )


def _hand_over(sequences):
    """What a pass with the block hands over at ``sequences`` sequences on the sample's stack: the decode steps behind a
    prompt of 65 tokens choose the ids they choose behind the decode-step route; and a step of four tokens per sequence
    behind the pass -- fed the ids those decode steps chose -- returns the ids the same step returns behind the
    decode-step route.  The route feeds the prompt of a session of decode steps, so the pass in front of the step of
    several tokens is the route's pass driven on that session's state."""
    out = _block_pass("native", sequences, [[65]], steps=6, draft=3)
    _block_lines(out, sequences, [[65]], "native")
    several = [line for line in out.splitlines() if line.startswith("[block] hand-over to a step of several tokens, ")]
    assert len(several) == 1 and several[0].endswith("    PASS"), several
    frost_routing.measured(
        f"model sample qwen_dense prompt pass on the gated attention block, {sequences} x 65 tokens, stack native: hand-over", several[0].split(": ", 1)[1]
    )


@pytest.mark.L0
def test_the_attention_block_hands_a_prompt_of_four_sequences_over_to_decode_steps_and_to_a_step_of_several_tokens(sample):
    """Four sequences on the sample's stack, a prompt of 65 tokens: the rows of a call stand sequence by sequence, every
    sequence on its own pages, and what the pass hands over holds (``_hand_over``).  The block's eight launches of the
    traced pass are held alone, in order and with no kernel between them."""
    _needs_the_block("native")
    _hand_over(4)


@pytest.mark.L1
def test_the_attention_block_hands_a_prompt_of_one_sequence_over_to_decode_steps_and_to_a_step_of_several_tokens(sample):
    """The hand-over of the L0 cell of four sequences, at one sequence (``_hand_over``)."""
    _needs_the_block("native")
    _hand_over(1)


@pytest.mark.L0
def test_the_attention_block_serves_every_attention_layer_of_a_prompt_pass_with_that_layers_weights(sample):
    """A model of five layers, two of them attention layers, one sequence on the sample's stack, a prompt of 65 tokens: the
    block is declared once and called once per attention layer of a pass, each call on that layer's stored weights,
    norm weights and scales -- written in front of a call whose scales are not those of the call before it.  Both
    calls are held to their layers' reference chains by the band of the row, the ids and the hand-over as in every
    cell, and the traced pass launched the block's eight kernels twice: once per attention layer.  What the adapter
    hands the block for a layer is held byte for byte without a GPU (``test_model_samples_prompt_block.py``)."""
    _needs_the_block("native")
    prompts = [[65]]
    out = _block_pass("native", 1, prompts, layers=5)
    served = _block_lines(out, 1, prompts, "native", attention_layers=2)
    assert all(_block_calls(line) == 2 for line in served), served
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the gated attention block, 1 x 65 tokens, two attention layers, stack native: the block against the layers' chains",
        _block_said(served[0]),
    )


@pytest.mark.L0
def test_the_attention_block_serves_a_prompt_pass_of_the_fe_entries_stack(sample):
    """The stack whose rows are cuDNN Frontend entries alone, one sequence, a prompt of 65 tokens: the block's rows serve
    this stack as they serve the sample's, and the decode steps behind the pass are that stack's."""
    _needs_the_block("fe-entries")
    prompts = [[65]]
    out = _block_pass("fe-entries", 1, prompts)
    served = _block_lines(out, 1, prompts, "fe-entries")
    frost_routing.measured(
        "model sample qwen_dense prompt pass on the gated attention block, 1 sequence, stack fe-entries: the block against the layer's chain",
        "; ".join(_block_said(line) for line in served[::2]),
    )


@pytest.mark.L1
def test_the_attention_block_serves_the_other_prompt_passes_of_the_fe_entries_stack(sample):
    """The stack ``fe-entries`` at the other shapes: one sequence with a prompt of 40 + 90 in two calls, and four sequences
    with a prompt of 65 tokens and one of 40 + 90 in two calls."""
    _needs_the_block("fe-entries")
    for sequences, prompts in ((1, [[40, 90]]), (4, [[65], [40, 90]])):
        out = _block_pass("fe-entries", sequences, prompts)
        served = _block_lines(out, sequences, prompts, "fe-entries")
        frost_routing.measured(
            f"model sample qwen_dense prompt pass on the gated attention block, {sequences} sequences, the other prompts, stack fe-entries: the block against the layer's chain",
            "; ".join(_block_said(line) for line in served[::2]),
        )


#: the cells of the gated attention block, each with the stack whose rows it runs on
BLOCK_CELLS = (
    (test_the_attention_block_serves_the_prompt_passes_of_one_sequence_on_the_native_stack, "native"),
    (test_the_attention_block_serves_the_smallest_pass_and_a_pass_of_one_page_of_one_sequence, "native"),
    (test_the_attention_block_serves_the_prompt_passes_of_four_sequences_on_the_native_stack, "native"),
    (test_the_attention_block_serves_a_prompt_pass_of_sixteen_pages_of_one_sequence, "native"),
    (test_the_attention_block_serves_the_longest_prompt_pass_of_one_sequence, "native"),
    (test_the_attention_block_hands_a_prompt_of_four_sequences_over_to_decode_steps_and_to_a_step_of_several_tokens, "native"),
    (test_the_attention_block_hands_a_prompt_of_one_sequence_over_to_decode_steps_and_to_a_step_of_several_tokens, "native"),
    (test_the_attention_block_serves_every_attention_layer_of_a_prompt_pass_with_that_layers_weights, "native"),
    (test_the_attention_block_serves_a_prompt_pass_of_the_fe_entries_stack, "fe-entries"),
    (test_the_attention_block_serves_the_other_prompt_passes_of_the_fe_entries_stack, "fe-entries"),
)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_cells_of_the_attention_block_run_where_a_row_of_the_block_serves_the_gpu(sample, monkeypatch):
    """Where the cells of the gated attention block run, without a GPU: every cell is called on stated compute capabilities,
    with a stand-in for the runner of its program and the library of the sample's stack stated as installed.  A cell
    reaches its program on the classes on which a row of the block serves the attention layer of a pass of the cell's
    stack -- read here from the family's table -- and on no other class: there the layer is its reference chain, the
    cell skips, and the sentence names the classes the rows claim and the device.  A cell of the sample's stack skips
    where its library is absent, and every cell without a GPU: none fails on a class the rows do not claim."""
    from model_samples.qwen_dense import configs  # on the path while the fixture holds the program

    def served(cc, stack):
        return any(row.key == BLOCK_ROW and stack in row.stacks and row.serves_class(cc) for row in configs.PROMPT_PROVIDERS["attention.prompt"])

    class Reached(Exception):
        pass

    def runner(*_, **__):
        raise Reached

    def called(cell, cc):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: cc)
        try:
            cell(sample)
        except Reached:
            return "runs"
        except pytest.skip.Exception as skipped:
            return skipped.msg

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(sys.modules[__name__], "_program", runner)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *more: True if name == "flashinfer" else find_spec(name, *more))
    classes = [(major, minor) for major in range(7, 14) for minor in range(10)]
    elsewhere = (
        "the rows of cudnn.GatedAttentionBlockFwd in a prompt pass of the stack {} claim compute capability 10.0 or 10.3 or 10.7; this device is {}.{}, "
        "where the layer is its reference chain: uncovered, not passing"
    )
    for cell, stack in BLOCK_CELLS:
        claimed = [cc for cc in classes if served(cc, stack)]
        assert claimed == [(10, 0), (10, 3), (10, 7)], "the classes the block's rows claim on this stack; another class comes with its sentence below"
        assert [cc for cc in classes if called(cell, cc) == "runs"] == claimed, cell.__name__
        assert all(called(cell, cc) == elsewhere.format(stack, *cc) for cc in classes if cc not in claimed), cell.__name__
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *more: None if name == "flashinfer" else find_spec(name, *more))
    for cell, stack in BLOCK_CELLS:
        absent = called(cell, (10, 0))
        assert absent == "runs" if stack == "fe-entries" else absent.startswith("the stack native calls FlashInfer, which is not installed here"), cell.__name__
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert all(called(cell, (10, 0)) == "needs a CUDA GPU" for cell, _ in BLOCK_CELLS)


def _block_host_module():
    """The host module of the block, loaded by path for its stand-in of the block on the CPU (``_routed_pair``): the attention
    layer of a pass on the layer's chain, on a row under the block's band and judged against its twin as the block is."""
    path = Path(__file__).resolve().parents[2] / "misc" / "test_model_samples_prompt_block.py"
    spec = importlib.util.spec_from_file_location("model_samples_prompt_block_host", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_cell_of_the_attention_block_fails_on_a_cache_row_changed_behind_a_pass_of_a_run(monkeypatch):
    """What the block's cells ask of the runs of their program (``_block_cache_rows``), without a GPU.  The calls the program
    makes for a prompt -- the comparison of the two routes, then a run of the route and its own checks -- on the CPU:
    two sequences of 70 tokens in passes of 40, 24 and 6, the attention layer of a pass on the stand-in of the block's
    host module.  Clean, the lines hold, and what is left of them are the comparison's.  A pass that leaves one key
    element of a row of the prompt one bf16 place off what its call wrote, wherever the block's own results go on --
    never on the held pass of the comparison --, passes every line of the comparison and fails the cell by the line
    ``cache rows`` of the run's checks, behind the first pass and behind the last.  Lines without that line fail the
    cell as well: the comparison alone, and a run whose passes are chains."""
    host = _block_host_module()
    paths = list(sys.path)
    sys.path.insert(0, str(MODELS))
    try:
        from model_samples import tie_out
        from model_samples.qwen_dense import QwenDense

        model = host._tiny_model()
        prompts = host._prompts(2, 70)
        calls = [[p[:40] for p in prompts], [p[40:] for p in prompts]]
        prompt_pass = QwenDense.prompt_pass

        def program(decode, passes, behind=None):
            """The comparison and the checks of a run, as the block's program makes them for one prompt; ``behind``: the tokens
            of the pass that leaves a row of the prompt changed where the block's own results go on."""

            def moves_a_row(self, call, weights, state, ids, tokens):
                out = prompt_pass(self, call, weights, state, ids, tokens)
                held = getattr(passes.pass_tap, "forced", None) == "reference"  # the held pass of the comparison: the chain's results go on
                if tokens == behind and state is passes.state and not held:
                    state.layers[1].tensors()[0][0, 0, 9, 1:2].view(torch.int16).bitwise_xor_(1)  # layer 1, sequence 0, position 9: a key element
                return out

            monkeypatch.setattr(QwenDense, "prompt_pass", moves_a_row)
            try:
                against = tie_out.prompt_checks(passes, decode, calls)
                passes.reset(fresh=True)
                for call in calls:
                    ids = passes.prefill(call)
                for _ in range(3):
                    ids = passes.step(ids)
                own = tie_out.run_checks(passes, prompt_tokens=70, kernels=tie_out.DEFERRED)
            finally:
                monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
            return against, own

        with host._routed_pair(model, 2, 200) as (decode, passes):
            clean = program(decode, passes)
            wrong = [program(decode, passes, behind) for behind in (40, 6)]
        chains = program(*host._pair(model, 2, 200))
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]
    of_the_cell = (2, [[40, 30]])  # two sequences, one prompt of 70 tokens in two calls
    behind_the_run = "[block] hand-over to decode steps, 2 x 40 + 30 tokens: 4 of 4 id rows equal to the decode-step route's    PASS"
    against, own = clean
    assert against.ok and own.ok, against.text() + own.text()
    assert _block_cache_rows([*against.lines, *own.lines, behind_the_run], *of_the_cell) == [*against.lines, behind_the_run]
    gone = "a row a pass wrote is no longer as its call left it, at layer 1 (140 pool rows of 1 attention layer read behind the prompt)    FAIL"
    for against, own in wrong:
        assert against.ok and not any(line.endswith("    FAIL") for line in against.lines), "the comparison alone passes every line\n" + against.text()
        assert not own.ok and [line for line in own.lines if line.endswith("    FAIL")] == ["  cache rows        the prompt's passes: " + gone], own.text()
        with pytest.raises(AssertionError, match="cache rows"):
            _block_cache_rows([*against.lines, *own.lines, behind_the_run], *of_the_cell)
    against, own = clean
    with pytest.raises(AssertionError, match="one run a prompt"):  # no run behind the comparison
        _block_cache_rows([*against.lines, behind_the_run], *of_the_cell)
    with pytest.raises(AssertionError, match="cache rows"):  # two such lines in the checks of one run
        _block_cache_rows([*against.lines, *own.lines, f"{CACHE_ROWS}(140 pool rows of 1 attention layer)    PASS", behind_the_run], *of_the_cell)
    with pytest.raises(AssertionError, match="cache rows"):  # the rows of another prompt
        _block_cache_rows([*against.lines, *own.lines, behind_the_run], 2, [[40, 30]], attention_layers=2)
    against, own = chains  # passes of chains alone: the run holds, and its checks have no such line
    assert against.ok and own.ok and not any(line.startswith("  cache rows  ") for line in own.lines), own.text()
    with pytest.raises(AssertionError, match="checks \\(2 sequences, "):
        _block_cache_rows([*against.lines, *own.lines, behind_the_run], *of_the_cell)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_cell_that_does_not_count_the_whole_of_a_run_still_holds_the_line_cache_rows_and_keeps_the_checks(monkeypatch):
    """What the runner of a program does with the checks of the program's runs (``_program``), without a GPU, on a stand-in
    for the fresh interpreter whose lines are made up: the checks of one run behind a prompt of 64 tokens of four
    sequences, in which a band line of the decode steps ends ``FAIL`` and the line ``cache rows`` passes.  A cell that
    counts the whole of the run -- the default, every cell of the block but one -- fails on those lines.  A cell that
    does not gets them, holds the line ``cache rows`` by name (``_block_cache_rows``) and keeps the text of the
    checks and their failed lines for its record (``_checks_text``).  It fails all the same on a line ``cache rows``
    that fails or is absent, on a line that ends ``FAIL`` outside the checks of a run, and on a program that says
    ``FAIL``."""
    first = "checks (4 sequences, 6 steps: 6 decode; behind a prompt of 64 tokens fed as 64 tokens)"
    blocks = "  blocks            10 of 11 provider blocks inside their bands, a made-up line    FAIL"
    step = "    linear_attention.step  6 calls  a made-up line of the decode steps  [band: gdn_step]  FAIL"
    rows = f"{CACHE_ROWS}(256 pool rows of 1 attention layer)    PASS"
    second = "[block] a second run, 4 x 64 tokens: a made-up line    PASS"
    of_the_cell = (4, [[64]])

    def lines(*checks, behind=second, verdict="[block] PASS"):
        return [
            "[block] cuDNN Frontend 0.0.0, a made-up environment line",
            "  next token        a made-up line of the comparison    PASS",
            *checks,
            behind,
            verdict,
        ]

    def runs(text, code=0, **how):
        """The runner on a child that wrote ``text`` and ended with ``code``."""
        monkeypatch.setattr(subprocess, "run", lambda *_, **__: subprocess.CompletedProcess([], code, stdout="", stderr="\n".join(text)))
        return _program("", "[block]", "a stand-in", "stand-in of the block's program", **how)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(frost_routing, "measured", lambda *_: None)  # the made-up runs stay out of the routing record
    wrong = lines(first, blocks, step, rows)
    with pytest.raises(AssertionError):  # a cell that counts the whole of the run
        runs(wrong)
    out = runs(wrong, whole_run=False)
    assert _block_cache_rows(out.splitlines(), *of_the_cell) == lines()
    assert _checks_text(out) == ("\n".join([first, blocks, step, rows]), [f"{first}: {blocks.strip()}", f"{first}: {step.strip()}"])
    clean = lines(first, blocks.replace("FAIL", "PASS").replace("10 of 11", "11 of 11"), step.replace("FAIL", "PASS"), rows)
    assert runs(clean) == runs(clean, whole_run=False) and _checks_text(runs(clean))[1] == []
    with pytest.raises(AssertionError, match="cache rows"):  # the line fails
        _block_cache_rows(runs(lines(first, blocks, step, rows.replace("PASS", "FAIL")), whole_run=False).splitlines(), *of_the_cell)
    with pytest.raises(AssertionError, match="checks \\(4 sequences, "):  # the line is absent
        _block_cache_rows(runs(lines(first, blocks, step), whole_run=False).splitlines(), *of_the_cell)
    with pytest.raises(AssertionError, match="one run a prompt"):  # no run behind the comparison
        _block_cache_rows(runs(lines(), whole_run=False).splitlines(), *of_the_cell)
    for text, code in ((lines(first, step, rows, behind=second.replace("PASS", "FAIL")), 0), (lines(first, step, rows, verdict="[block] FAIL"), 1)):
        with pytest.raises(AssertionError):  # a line of the program's own that fails; a program that says FAIL
            runs(text, code, whole_run=False)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_program_that_writes_to_standard_output_fails_its_cell_whatever_it_says(monkeypatch):
    """What the runner of a program holds of standard output (``_program``), without a GPU, on a stand-in for the fresh
    interpreter whose lines are made up.  A program of the helper layer writes every line to standard error.  One that
    wrote a line to standard output -- its own, or one a library printed in a step -- fails its cell by that line,
    whatever it says: ``PASS``, kernels not observed, or ``SKIP``.  With an empty standard output the same programs
    pass, or skip.  The one line a library is known to print there, while it builds a kernel at a first use, does not
    arrive: the adapter routes it to standard error (held without a GPU in ``misc/test_model_samples_census.py``), so
    this assert needs no exception for it and has none."""
    nothing = "a run of the helper layer writes nothing to standard output; it holds"

    def runs(text, written="", code=0):
        """The runner on a child that wrote ``text`` to standard error and ``written`` to standard output."""
        monkeypatch.setattr(subprocess, "run", lambda *_, **__: subprocess.CompletedProcess([], code, stdout=written, stderr="\n".join(text)))
        return _program("", "[quantise]", "a stand-in", "stand-in of a program")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(frost_routing, "measured", lambda *_: None)  # the made-up runs stay out of the routing record
    held = ["[quantise] cuDNN Frontend 0.0.0, a made-up environment line", "  1 rows: the head behind the quantise  a made-up line    PASS"]
    passed = [*held, "[quantise] PASS"]
    unobserved = [*held, "[quantise] RAN fe-entries stack (kernels not observed: a made-up reason)"]
    skipped = ["[quantise] SKIP a made-up requirement"]
    assert runs(passed) == "\n".join(passed) and runs(unobserved) == "\n".join(unobserved)
    with pytest.raises(pytest.skip.Exception, match="a made-up requirement"):
        runs(skipped)
    for written in ("a made-up line of a kernel build\n", "\n", " "):
        for text in (passed, unobserved, skipped):
            with pytest.raises(AssertionError, match=nothing):
                runs(text, written)
    with pytest.raises(AssertionError, match="a made-up line of a kernel build"):  # the failure shows what was written
        runs(passed, "a made-up line of a kernel build\n")


def _made_up_block_run(sequences, prompts, parts, checks=lambda index, run: run):
    """Made-up lines of a run of ``BLOCK_PROGRAM`` that hold in a cell of the block (``_block_lines``), every figure made up: the
    two kernel rows in the table of a pass and the row of the block; per prompt the two comparisons, the checks of a
    run of the route and the program's two lines behind them; then the prompt of one token, the traced pass and the
    verdict.  ``prompts``: the prompts, each as the token counts of its calls; ``parts``: the passes each is fed in;
    ``checks``: what a host case makes of the checks of a run, handed the index of its prompt and their lines."""
    of = f"{sequences} sequence{'s' if sequences > 1 else ''}"
    said = (
        "branch cosine >= 0.9999, gated output cosine >= 0.9999, key row cosine >= 0.9999, value row cosine >= 0.9999; a made-up count; the pool rows of "
        "a call those its attention read; the rest of the pool untouched; the 8-bit operand the cast of the gated output; a made-up tail"
    )
    lines = [
        f"  {PASS_KERNEL_BLOCK}  1      cuDNN FE + PyTorch  {PASS_KERNEL_ENTRY} between made-up chains  a made-up form  none",
        "  attention.prompt         1      cuDNN FE            cudnn.GatedAttentionBlockFwd  a made-up form  none",
        "[block] cuDNN Frontend 0.0.0, a made-up environment line",
        f"[block] the row of attention.prompt: {BLOCK_ROW}, band attention_block_extend, 8 exact launches a call",
    ]
    for index, (calls, fed) in enumerate(zip(prompts, parts)):
        tokens, name = sum(calls), " + ".join(str(n) for n in calls)
        as_fed = " + ".join(f"{n:,}" for n in fed) + " tokens"
        rows = [  # the kernel rows of the passes, a call per pass: the recurrence's and the block's
            f"    {PASS_KERNEL_BLOCK:<22} {len(fed):>4} calls  a made-up line of the recurrence  [band: gdn_prompt_op]  PASS",
            f"    {'attention.prompt':<22} {len(fed):>4} calls  {said}  [band: attention_block_extend]  PASS",
        ]
        for theirs in ("byte-identical    PASS", "differ by a made-up distance (the decode steps run on kernels)    REPORTED"):
            lines += [
                f"prompt passes against decode steps ({of}, a prompt of {tokens} tokens fed as {as_fed}; 2 layers)",
                "  parts             a made-up line    PASS",
                "  position          a made-up line    PASS",
                *(f"  {each:<18}a made-up line, {theirs}" for each in PASS_LINES[2:]),
                "  blocks of a pass  2 of 2 kernel rows of the passes inside their bands against the chain, a made-up line    PASS",
                *rows,
                "  hand-over         a made-up line    PASS",
                f"  next token        the ids behind the prompt and behind each of its {len(fed)} part{'s' if len(fed) > 1 else ''} are those of the decode steps    PASS",
            ]
        run = [
            f"checks ({of}, 6 steps: 6 decode; behind a prompt of {tokens} tokens fed as {as_fed})",
            "  blocks            11 of 11 provider blocks inside their bands, a made-up line    PASS",
            "    linear_attention.step     6 calls  a made-up line of the decode steps  [band: gdn_step]  PASS",
            "  blocks            the prompt's passes: 2 of 2 provider blocks inside their bands, a made-up line    PASS",
            *rows,
            f"{CACHE_ROWS}({sequences * tokens:,} pool rows of 1 attention layer)    PASS",
            "  tokens            a made-up line    PASS",
        ]
        lines += [
            *checks(index, run),
            f"[block] hand-over to decode steps, {sequences} x {name} tokens: a made-up line    PASS",
            f"[block] a second run, {sequences} x {name} tokens: a made-up line    PASS",
        ]
    several = "; the exact kernels of 1 call of several held in the order of their row, with nothing between them"
    engines = "; 1 of 1 calls of an operation with an engine of its own launched its kernels"
    lines += [
        f"[block] a prompt of one token, {sequences} x 1 token: fed as 1 decode step, a made-up line    PASS",
        f"  kernels, a pass   of a prompt pass: a made-up count{several}{engines} ({sequences} x {sum(prompts[0])} tokens)    PASS",
        "[block] PASS",
    ]
    return lines


def _in_the_checks(starts, change, at=None):
    """For ``_made_up_block_run``: the lines of a run's checks that start with ``starts`` replaced by what ``change`` makes of
    each -- a list of lines --, in the run behind prompt ``at`` alone, or in every run."""
    return lambda index, run: [each for line in run for each in (change(line) if at in (None, index) and line.startswith(starts) else [line])]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_cell_of_four_sequences_holds_the_blocks_line_of_every_run_by_name(sample, monkeypatch):
    """What the cell of four sequences holds of the runs of its program beside ``cache rows``, without a GPU: the cell itself,
    on a stated compute capability of 10.0 with the library of the sample's stack stated as installed, over a stand-in
    for the fresh interpreter whose lines are made up (``_made_up_block_run``).  The checks of a run feed its passes
    again with the block's own results going on and judge the block there, on a line of its own; the cell holds that
    line by name, run by run (``_block_rows_fed_again``).  The holder of that line fails -- by that line of the
    block -- where, in the checks of ONE run, the line fails, with the line above it or alone; is absent; stands
    twice; is of another band; counts another number of calls; or has a cosine at the bar; and where the line above
    it fails or is absent.  So does the cell, which reads every line of a run first: one that ends ``FAIL`` fails it
    there.  The cell counts the verdict of those checks as a whole: with a band line of the decode steps on ``FAIL``
    behind the prompt of 64 tokens, and the block's line of every run inside its band, the cell fails."""
    from model_samples.qwen_dense import configs  # on the path while the fixture holds the program

    cell = test_the_attention_block_serves_the_prompt_passes_of_four_sequences_on_the_native_stack
    longest = configs.PASS_ROWS // 4
    prompts, parts = [[65], [longest], [30, 100], [64], [2]], [[65], [longest], [30, 34, 66], [64], [2]]
    record = []
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 0))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *more: True if name == "flashinfer" else find_spec(name, *more))
    monkeypatch.setattr(frost_routing, "measured", lambda *said: record.append(said))  # the made-up runs stay out of the routing record

    def called(checks=lambda index, run: run):
        """The cell on a child that wrote the made-up lines, the checks of its runs as ``checks`` makes them: what it recorded."""
        text = "\n".join(_made_up_block_run(4, prompts, parts, checks))
        monkeypatch.setattr(subprocess, "run", lambda *_, **__: subprocess.CompletedProcess([], 0, stdout="", stderr=text))
        del record[:]
        cell(sample)
        return {key.rsplit(": ", 1)[-1]: value for key, value in record}

    def read(checks):
        """The holder of the block's line alone, on the same made-up lines."""
        return _block_rows_fed_again("\n".join(_made_up_block_run(4, prompts, parts, checks)), prompts)

    def fails(line):
        return [line[: -len("PASS")] + "FAIL"]

    again, row = "  blocks            the prompt's passes: ", "    attention.prompt "
    of_steps = ("  blocks            11 of 11 ", "    linear_attention.step ")  # the decode steps behind a prompt: their line and the row of their band
    by_name = "the block in the passes the runs' own checks feed again"
    assert called()[by_name].count("branch cosine >= ") == len(prompts)
    ends_fail = {
        "the block's line fails, and the line above it": _in_the_checks((again, row), fails, at=2),
        "the block's line fails": _in_the_checks(row, fails, at=2),
        "the line above the block's fails": _in_the_checks(again, fails, at=2),
        "the block's line fails beside the line of the decode steps": _in_the_checks((*of_steps, row), fails, at=3),
    }
    wrong = {
        **ends_fail,
        "no line of the block": _in_the_checks(row, lambda line: [], at=2),
        "two lines of the block": _in_the_checks(row, lambda line: [line, line], at=2),
        "the block's line is of another band": _in_the_checks(row, lambda line: [line.replace("attention_block_extend", "gdn_prompt_op")], at=2),
        "another count of the block's calls": _in_the_checks(row, lambda line: [line.replace(" 3 calls  ", " 2 calls  ")], at=2),
        "a cosine of the block at the bar": _in_the_checks(row, lambda line: [line.replace("branch cosine >= 0.9999", "branch cosine >= 0.999")], at=2),
        "no line of the passes the checks feed again": _in_the_checks(again, lambda line: [], at=2),
    }
    by_the_line = "in the passes a run's checks feed again, checks (4 sequences, "
    held = []
    for what, checks in wrong.items():
        for holder, name in ((read, "the holder of the block's line"), (called, "the cell")):
            try:
                holder(checks)
            except AssertionError as error:
                first = holder is called and what in ends_fail  # the cell reads every line of the run first, and fails there
                assert first or by_the_line in str(error), f"{what}: {name} fails by another line\n{error}"
                continue
            held.append(f"{name}: {what}")
    assert not held, f"held although, in the checks of one run, {held}"
    # the whole of a run counts: a band line of the decode steps on FAIL fails the cell, the block's line of every run inside its band
    of_the_steps = _in_the_checks(of_steps, fails, at=3)
    assert len(read(of_the_steps)) == len(prompts), "the block's line of every run holds"
    with pytest.raises(AssertionError) as counted:
        called(of_the_steps)
    assert by_the_line not in str(counted.value) and "[band: gdn_step]  FAIL" in str(counted.value), "by the line of the decode steps"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_lines_of_a_cell_of_the_attention_block_hold_the_line_cache_rows_of_every_run():
    """What every cell of the block reads of its program's lines (``_block_lines``) holds the line ``cache rows`` of every run
    the program made, without a GPU, on made-up lines of a program of one sequence with two prompts
    (``_made_up_block_run``): the reader the cells call, not the holder of that line on its own.  The lines hold as
    they are, and what is returned are the block's lines of the comparisons, two a prompt.  With the line ``cache
    rows`` of ONE run on ``FAIL``, absent, doubled or of another count of rows, and with a prompt whose run has no
    checks, the same reader fails, by that line or by the run."""
    prompts, parts = [[65], [40, 90]], [[65], [40, 24, 66]]

    def read(checks=lambda index, run: run):
        return _block_lines("\n".join(_made_up_block_run(1, prompts, parts, checks)), 1, prompts, "native")

    assert [_block_calls(line) for line in read()] == [1, 1, 3, 3]
    row = "  cache rows  "
    wrong = {
        "the line fails": (_in_the_checks(row, lambda line: [line[: -len("PASS")] + "FAIL"], at=1), "cache rows"),
        "the line is absent": (_in_the_checks(row, lambda line: [], at=1), "checks (1 sequence, "),
        "the line stands twice": (_in_the_checks(row, lambda line: [line, line], at=1), "cache rows"),
        "the line counts other rows": (_in_the_checks(row, lambda line: [line.replace("(130 pool rows", "(131 pool rows")], at=1), "cache rows"),
        "a prompt whose run has no checks": (lambda index, run: run if index == 0 else [], "one run a prompt"),
    }
    held = []
    for what, (checks, said) in wrong.items():
        try:
            read(checks)
        except AssertionError as error:
            assert said in str(error), f"{what}: the lines fail by another line\n{error}"
            continue
        held.append(what)
    assert not held, f"the lines of a cell hold although, in the checks of one run, {held}"


# ---------------------------------------------------------------------- the program on route prompt-pass
ROUTED = ["--prompt-route", "prompt-pass"]  # what makes a run feed its prompt in prompt passes; the default feeds decode steps
SEEDED_PROMPT = 26  # the tokens of the seeded prompt: one pass at every sequence count the route serves
PASS_LINES = ("parts", "position", "recurrent state", "history", "attention cache", "last rows", "first new token")
PASS_KERNEL_BLOCK = "linear_attention.prompt"  # the block the kernel rows of a pass serve: a linear-attention layer over the tokens of a pass
PASS_KERNEL_ENTRY = "cudnn.linear_attention.gated_delta_net"  # ... and the entry the run's table of a pass names in a kernel row of that block: its recurrence
PASS_OUT_BLOCK = "projection.fp8.out"  # a block of a short pass that the library serves on the sample's stack: the out-projection of a linear-attention layer
PASS_OUT_ENTRY = "flashinfer.gemm.bmm_fp8"  # ... and the call the run's table of a pass names in the row of that block
PASS_IN_BLOCK = "projection.fp8.in"  # the in-projection of a linear-attention layer: on its entry in a pass of up to 32 rows; with the out-projection, on a graph of the sample's own in a full pass
PASS_GRAPH_ENTRY = "cudnn.pygraph matmul"  # ... and how the entry the run's table of a pass names in the rows of those two blocks begins
#: the blocks of the MLP and of the head, in the order of the table of a pass: on the decode step's kernel rows on compute capability 10.0,
#: 10.3 and 10.7 -- the down multiply and the head on the library's, on the sample's stack; the gate / up on its entry at every row count of
#: a pass (above 64 rows on its interim row) and the quantise of the head's operand on its entry at one sequence, in the stacks ``native``
#: and ``fe-entries`` -- and on their chains elsewhere
PASS_BEHIND_BLOCKS = ("mlp.gate_up", "mlp.down", "output_head.quantize", "output_head")
PASS_NORM_BLOCK = "add_norm_quantize"  # a block of a pass that a decode step's entry serves at the rows of a pass, where its stack has the row
#: block -> the entry a run's table of a pass names where a kernel row serves the block, in the order of the table
PASS_KERNEL_ROWS = {PASS_NORM_BLOCK: "cudnn.AddNormQuantDecode", PASS_KERNEL_BLOCK: PASS_KERNEL_ENTRY}


def _pass_has_the_kernel_row(lines):
    """Whether a run's table of a pass names a kernel row: a row of the block ``linear_attention.prompt`` whose entry names
    the operation -- alone between the chain's functions, or with the entries of the conv and the gated norm beside
    it.  The GPU class and the stack decide it; a test reads it from the run's own lines.  The table prints the entry
    of a row, never its provider key, so the entry is what is looked for: in the column of the entry, the fourth,
    and never in the row's last column, where a fallback row may quote the entry it stands in for."""
    for line in lines:
        columns = re.split(r"\s{2,}", line.strip())
        if columns[0] == PASS_KERNEL_BLOCK and len(columns) > 3 and PASS_KERNEL_ENTRY in columns[3]:
            return True
    return False


PASS_CONV_ENTRY = "cudnn.ops.causal_conv1d"  # the conv's entry: a table names it in the kernel row that runs the conv and the gated norm on their entries


def _pass_kernel_band(lines):
    """The band of the kernel row a run's table of a pass names for the block ``linear_attention.prompt``, read as the row
    itself is (``_pass_has_the_kernel_row``: the column of the entry): ``gdn_prompt_entries`` where the row runs the
    conv and the gated norm on their entries beside the operation -- the first row of the block, which a plan takes
    in every provider stack --, ``gdn_prompt_op`` where the operation stands alone between the chain's functions (the
    second row of the block, selected by an override), and ``None`` where no kernel row serves the block."""
    for line in lines:
        columns = re.split(r"\s{2,}", line.strip())
        if columns[0] == PASS_KERNEL_BLOCK and len(columns) > 3 and PASS_KERNEL_ENTRY in columns[3]:
            return "gdn_prompt_entries" if PASS_CONV_ENTRY in columns[3] else "gdn_prompt_op"
    return None


def _pass_kernel_rows(lines):
    """The blocks a run's table of a pass serves with a kernel row, in the order of the table: read from the tables of a pass
    among the run's lines -- a table that has the row of a block only a pass has -- and never from the table of a
    step, which names the same entry for a block both have.  A row is read as ``_pass_has_the_kernel_row`` reads it: the
    entry in the column of the entry, the fourth -- alone there or beside the other entries of its row, as in the row
    that runs the conv and the gated norm on their entries --, and never in the row's last column."""
    named, table = [], []
    for line in lines:
        if line.startswith("served by ("):
            table = []
        elif line.strip().startswith("by provider:"):
            rows = [re.split(r"\s{2,}", row.strip()) for row in table]
            if any(columns[0] == PASS_KERNEL_BLOCK for columns in rows):
                for columns in rows:
                    entry = PASS_KERNEL_ROWS.get(columns[0])
                    if entry and len(columns) > 3 and entry in columns[3] and columns[0] not in named:
                        named.append(columns[0])
            table = []
        else:
            table.append(line)
    return tuple(block for block in PASS_KERNEL_ROWS if block in named)


def _pass_has_the_block(lines):
    """Whether a run's table of a pass names the gated attention block for the attention layer: the row of the block
    ``attention.prompt`` on cuDNN Frontend whose entry is the block.  The GPU class, the stack and the sequences
    decide it; a test reads it from the run's own lines, as it reads the kernel row of the recurrence."""
    for line in lines:
        columns = re.split(r"\s{2,}", line.strip())
        if columns[0] == "attention.prompt" and "cuDNN FE" in columns[1:] and any(column.startswith("cudnn.GatedAttentionBlockFwd") for column in columns[1:]):
            return True
    return False


def _pass_has_the_library_row(lines):
    """Whether a table of a pass among a run's lines names the library's 8-bit multiply in the row of the out-projection.  The
    table of a step names it too, in every run of the sample's stack, and so does the table of the kernels a run plans,
    which a run prints behind its table of a pass: a table of a pass is the one whose first line states the tokens per
    sequence of the pass, and its rows are the indented lines under that line, up to the first line that is not."""
    inside = False
    for line in lines:
        if line.startswith("served by ("):
            inside = " tokens per sequence, cc " in line
        elif not line.startswith("  "):
            inside = False  # the table ended: what a run prints behind it is no row of a pass
        elif inside:
            columns = re.split(r"\s{2,}", line.strip())
            if columns[0] == PASS_OUT_BLOCK and any(column.startswith(PASS_OUT_ENTRY) for column in columns[1:]):
                return True
    return False


def _pass_has_the_graph_rows(lines):
    """Whether a table of a pass among a run's lines names the graph the sample builds in the rows of BOTH projections of a
    linear-attention layer: the table of a full pass on the two stacks that have those rows.  Read as the library's row
    is: from a table of a pass alone."""
    return _pass_graph_blocks(lines) == (PASS_IN_BLOCK, PASS_OUT_BLOCK)


def _pass_graph_blocks(lines):
    """The projections of a linear-attention layer that a table of a pass among a run's lines names the graph the sample
    builds for, in the order of a pass: both under the table of a full pass on the two stacks that have those rows, the
    in-projection alone under the table of a pass of 33 to 63 rows, none under a shorter one.  Read as the library's row
    is: from a table of a pass alone."""
    inside, found = False, set()
    for line in lines:
        if line.startswith("served by ("):
            inside = " tokens per sequence, cc " in line
        elif not line.startswith("  "):
            inside = False  # the table ended: what a run prints behind it is no row of a pass
        elif inside:
            columns = re.split(r"\s{2,}", line.strip())
            if columns[0] in (PASS_IN_BLOCK, PASS_OUT_BLOCK) and any(column.startswith(PASS_GRAPH_ENTRY) for column in columns[1:]):
                found.add(columns[0])
    return tuple(block for block in (PASS_IN_BLOCK, PASS_OUT_BLOCK) if block in found)


def _pass_rows_behind(lines):
    """The blocks of the MLP and of the head that a table of a pass among a run's lines names on a kernel row -- the provider
    of the row is not PyTorch --, in the order of ``PASS_BEHIND_BLOCKS``.  Read as the library's row of the out-projection
    is (``_pass_has_the_library_row``): from a table of a pass alone, whose first line states the tokens per sequence of
    the pass.  A run prints the table of a full pass: the gate / up of the MLP is on its entry there too, on the interim
    row, in the stacks of that entry."""
    inside, found = False, set()
    for line in lines:
        if line.startswith("served by ("):
            inside = " tokens per sequence, cc " in line
        elif not line.startswith("  "):
            inside = False  # the table ended: what a run prints behind it is no row of a pass
        elif inside:
            columns = re.split(r"\s{2,}", line.strip())
            if columns[0] in PASS_BEHIND_BLOCKS and len(columns) > 2 and columns[2] != "PyTorch":
                found.add(columns[0])
    return tuple(block for block in PASS_BEHIND_BLOCKS if block in found)


#: under a table of a pass whose blocks are reference chains alone, and the count a table with the kernel row of the recurrence names
PASS_OF_CHAINS = "fallbacks 8 (PyTorch chains 8) | PyTorch 2"
PASS_KERNEL_PROVIDER = "cuDNN FE + PyTorch 1"


def _passes_by_provider(lines, with_row):
    """The ``by provider`` lines under a run's tables of a pass: with the kernel row of the recurrence, the lines that count
    it -- whatever other kernel rows of a pass the GPU class and the stack have beside it, which the table names and
    this reader does not count --, and without it the line of a pass of reference chains alone."""
    counted = [line.strip()[len("by provider: ") :].split(" | ") for line in lines if line.strip().startswith("by provider: ")]
    return [parts for parts in counted if (PASS_KERNEL_PROVIDER in parts if with_row else parts == PASS_OF_CHAINS.split(" | "))]


#: under the table of a pass of one sequence of up to 32 rows on the sample's stack, where every kernel row of a pass serves: the
#: entries of the norm, of the in-projection, of the MLP's gate / up and of the head's quantise and the gated attention block; the
#: layer's block; the library's rows of the out-projection, of the MLP's down multiply and of the head.  No block is left on a chain,
#: and the line has no count of fallbacks
PASS_SHORT_NATIVE = "cuDNN FE 5 | cuDNN FE + PyTorch 1 | FlashInfer 3 | PyTorch 2 | unverified in CI: 3"


def _pass_library_blocks(lines):
    """The blocks a table of a pass among a run's lines gives to the library, by the table's provider column: read as the
    library's row of the out-projection is, from a table of a pass alone."""
    inside, found = False, set()
    for line in lines:
        if line.startswith("served by ("):
            inside = " tokens per sequence, cc " in line
        elif not line.startswith("  "):
            inside = False  # the table ended: what a run prints behind it is no row of a pass
        elif inside:
            columns = re.split(r"\s{2,}", line.strip())
            if len(columns) > 2 and columns[2] == "FlashInfer":
                found.add(columns[0])
    return found


def _pass_providers(with_row, with_library=False, with_block=False, with_entry=False, with_norm=False, with_graph=False):
    """The line under the table of a full pass, by what the table names: the kernel row of the recurrence; beside it the
    library's rows -- of the MLP's down multiply and of the head, which the sample's stack has together, and of the
    out-projection where the graph does not serve it --; the gated attention block for the attention layer (one chain
    fewer, one block of cuDNN Frontend more); the entry of the quantise of the head's operand, which serves a pass of
    one sequence (one chain fewer and one block more again); and the graph the sample builds for both projections, one
    kind of block of cuDNN Frontend's, which stands in front of the recurrence in the table and so in the line.  The
    line counts block kinds, and the
    two projections are one kind: without the graph it stays among the chains with the in-projection.  ``with_norm``: the
    table names the norm's row too, which stands first in it -- the count of cuDNN Frontend's own blocks then leads the
    line, as it does with the graph -- and it is one more block on an entry of cuDNN Frontend alone, one chain fewer; the
    norm's row stands in stacks that have the recurrence's.  The entry of the MLP's gate / up stands in the stacks and
    on the class of the norm's row, at every row count of a pass (above 64 rows its interim row): with the norm's row
    the table of a full pass names it too, one more such block and one chain fewer.  A line without a chain left
    counts no fallbacks."""
    if not with_row:
        assert not with_norm, "no line is stated for the norm's row of a pass without the kernel row of the recurrence"
        return "fallbacks 8 (PyTorch chains 8) | PyTorch 2"
    library = (2 if with_graph else 3) if with_library else 0
    # the blocks of a full pass on an entry of cuDNN Frontend alone: with the norm's row, the MLP's gate / up beside it
    entries = (2 if with_norm else 0) + (1 if with_graph else 0) + (1 if with_block else 0) + (1 if with_entry else 0)
    chains = 7 - (2 if with_library else 0) - entries
    of_entries = [f"cuDNN FE {entries}"] if entries else []
    of_library = [f"FlashInfer {library}"] if library else []
    counted = [*of_entries, "cuDNN FE + PyTorch 1", *of_library] if with_norm or with_graph else ["cuDNN FE + PyTorch 1", *of_library, *of_entries]
    of_chains = [f"fallbacks {chains} (PyTorch chains {chains})"] if chains else []
    return " | ".join([*counted, *of_chains, "PyTorch 2", *([f"unverified in CI: {library}"] if library else [])])


def _pass_judged_rows(on_rows, with_library, stack, rows, with_block=False, behind=(), graph=()):
    """The count of kernel rows a pass of ``rows`` rows is judged in: those of the run's table of a full pass -- ``on_rows``, where that table names
    it for the attention layer (``with_block``) the gated attention block, and the blocks of the MLP and of the head it names on a kernel row
    (``behind``, as ``_pass_rows_behind`` reads them from the table of that pass) -- and the rows of the two projections of a linear-attention
    layer.  The MLP's gate / up is on its entry at every row count of a pass, in the stacks of that entry: the table of a full pass, which a run
    prints, names the entry (the interim row), the block is among ``behind`` and is counted there, once, whatever the rows of the pass.
    The projections, by what the table names for them (``graph``, as ``_pass_graph_blocks`` reads it,
    and ``with_library``, the library's row of the out-projection): the in-projection is on a kernel row at every row count where the table
    names the graph for it -- its entry serves a pass of up to 32 rows, the graph one of 33 or more -- and in a pass of up to 32 rows where it
    does not; the out-projection where the table names the library's row, and, where it names the graph, in a pass of 64 rows or more -- on
    the sample's stack at every row count: the library's row serves below the graph's first.  The classes of those rows are the ones of the rows
    ``on_rows`` names (compute capability 10.0, 10.3 and 10.7).  The projections are calls of a linear-attention layer and count beside the recurrence's row
    alone; the MLP is a call of every layer, so its entry counts beside any row of ``on_rows`` (a model without a linear-attention layer: the
    norm's)."""
    entries = stack in ("native", "fe-entries")  # the stacks of the entries of a short pass and of the graph
    linear = PASS_KERNEL_BLOCK in on_rows
    in_projection = entries and linear and (PASS_IN_BLOCK in graph or rows <= 32)
    out_projection = linear and (bool(with_library) or (PASS_OUT_BLOCK in graph and (rows >= 64 or stack == "native")))
    return len(on_rows) + out_projection + bool(with_block) + len(behind) + in_projection


def _routed_run(arguments, stack, key=None):
    """The program on route ``prompt-pass`` in a fresh interpreter: ``(exit code, the run's lines, its last tagged line)``.
    Skips by the run's own ``SKIP`` line; a seeded run writes nothing to standard output."""
    start = time.perf_counter()
    code, out, written = _fresh_interpreter(arguments)
    tagged = [line for line in out.splitlines() if line.startswith("[00] ")]
    verdict = tagged[-1] if tagged else "no output"
    device = next((line[5:].split(" | ")[0] for line in tagged if " SMs)" in line), "no device line")
    frost_routing.measured(key or _job_key(arguments), f"{verdict}; stack {stack}; {device}; {time.perf_counter() - start:.0f} s")
    assert written == "", f"a seeded run writes nothing to standard output; it holds\n{written[-3000:]}"
    if verdict.startswith("[00] SKIP"):
        assert " FAIL" not in out and "[00] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    return code, out.splitlines(), verdict


def _pass_limits():
    """``(rows, page)``: the rows a prompt pass takes at most and the positions of a page of the attention cache, read from the
    model's configuration.  The helper layer is on the path for the read alone and leaves with it."""
    paths = list(sys.path)
    sys.path.insert(0, str(MODELS))
    try:
        from model_samples.qwen_dense import configs

        return configs.PASS_ROWS, configs.ATTENTION_PAGE
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]


def _block_counts(stack, counts):
    """The sequence counts among ``counts`` at which a row of the gated attention block serves the attention layer of a pass
    of ``stack`` on this device, read from the family's table as a plan reads it -- the class, the stack, the
    sequences.  There the pass check of a run holds that layer on the lines of a pass on a kernel.  Empty on a class
    no row claims and on the reference stack: every block of a pass is then a reference chain.  The helper layer is
    on the path for the read alone and leaves with it."""
    paths = list(sys.path)
    sys.path.insert(0, str(MODELS))
    try:
        from model_samples.qwen_dense import configs

        cc = tuple(torch.cuda.get_device_capability())
        rows = [row for row in configs.PROMPT_PROVIDERS["attention.prompt"] if row.key == BLOCK_ROW and stack in row.stacks and row.serves_class(cc)]
        return tuple(count for count in counts if any(row.sequences[0] <= count <= (row.sequences[1] or count) for row in rows))
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]


def _attention_layers(layers):
    """The attention layers of the reduced seeded model of ``layers`` layers, read from the family's model as a run of
    ``--layers`` builds it (``QwenDense.reduced``).  The gated attention block is called once per attention layer of
    a pass, so this is the count the line of its kernel row prints.  The helper layer is on the path for the read
    alone and leaves with it."""
    paths = list(sys.path)
    sys.path.insert(0, str(MODELS))
    try:
        from model_samples.qwen_dense import QwenDense

        return QwenDense.reduced(layers).geometry.layer_kinds.count("full_attention")
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]


def _projection_rows(stack, sequences, tokens, cc=None, of=(PASS_IN_BLOCK, PASS_OUT_BLOCK)):
    """The projections of a linear-attention layer that are on a kernel row in a pass of ``sequences`` x ``tokens`` rows of
    ``stack``, in the order of a pass, read from the family's table as a plan reads it -- the class, the stack, the rows
    of the pass, the reduced model's widths.  ``cc``: a stated class; this device's without one.  The table of a full
    pass, which a run prints, names the chain of the in-projection -- its row ends at 32 rows -- so what a shorter pass
    runs is read here.  ``of``: other blocks of a pass to read instead (``PASS_BEHIND_BLOCKS``: the MLP's and the head's),
    each at the tokens per sequence it is called with in such a pass -- the head's two at one.  Empty where no row of
    a block asked for serves the pass.  The helper layer is on the path for the read alone and leaves with it."""
    paths = list(sys.path)
    sys.path.insert(0, str(MODELS))
    try:
        from model_samples import blocks
        from model_samples.qwen_dense import QwenDense, configs

        view = QwenDense.reduced().pass_model()
        facts = blocks.DeviceFacts(tuple(torch.cuda.get_device_capability()) if cc is None else cc, "the class asked for", 152, 2**36, 2**36)
        table = configs.PROMPT_PROVIDERS
        rows = {block: blocks.select_row(block, table[block], facts, sequences, view.tokens_of(block, tokens), stack, None, view) for block in of}
        return tuple(block for block, row in rows.items() if row.band != "same")
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]


#: the by-provider line under the table of a pass: every block a reference chain or a plain PyTorch call; with the recurrence of a linear-attention layer
#: on its kernel row; and with the attention layer on the gated attention block beside it -- the three lines of a table without the library's row of
#: the out-projection and without the norm's row (``_pass_providers`` has the line of every table of a pass; a host case holds these three to it)
PASS_ON_CHAINS = "by provider: fallbacks 8 (PyTorch chains 8) | PyTorch 2"
PASS_ON_THE_ROW = "by provider: cuDNN FE + PyTorch 1 | fallbacks 7 (PyTorch chains 7) | PyTorch 2"
PASS_ON_BOTH_ROWS = "by provider: cuDNN FE + PyTorch 1 | cuDNN FE 1 | fallbacks 6 (PyTorch chains 6) | PyTorch 2"
PASS_ROW_LINE = re.compile(
    r"    (\S+) +(\d+) calls  .*  \[band: (\w+)\]  (PASS|FAIL)$"
)  # the line of one kernel row under a ``blocks`` line: name, calls, band, verdict


def _pass_check_lines(lines, start, with_row, on_the_block, projections=(), behind=(), recurrence="gdn_prompt_op", attention_layers=1, with_norm=False):
    """The lines of one pass check by name, from the line ``start`` that names the comparison, held to what the plan of the
    pass says.  On every plan the seven lines, every one gated and ``PASS``, the byte lines byte-identical: a pass
    with a kernel row is a held pass -- the chain's results go on behind every judged call -- so none of its byte
    lines is reported.  Every block on a reference chain: no line of a kernel row follows.  The recurrence of a
    linear-attention layer on its operation (``with_row``), the attention layer on the gated attention block
    (``on_the_block``): ``blocks of a pass`` counts the kernel rows of the plan, each with a line of its own inside
    its band -- the block's calls with their four cosines, as many as the run's model has attention layers
    (``attention_layers``, as ``_attention_layers`` reads them) --, and ``hand-over`` holds the pass as the run makes it;
    where the block serves, ``next token`` holds the ids of that feed to those of the decode steps.  The projections
    of a linear-attention layer on a kernel row at the rows of this pass (``projections``, as ``_projection_rows`` reads
    them) are kernel rows of the plan too, each with a line of its own inside the band of the decode step's row, and so
    are the blocks of the MLP and of the head on a kernel row there (``behind``, read the same way).  ``recurrence``:
    the band of the recurrence's kernel row, as ``_pass_kernel_band`` reads it from the run's table of a pass; without
    one, the band of the operation alone.
    The norm on its row (``with_norm``, as the run's table of a pass names it) is one more, inside the band of its row.
    Returns the gated lines by name."""
    compared = {line[2:20].strip(): line for line in lines[start + 1 : start + 8]}
    assert tuple(compared) == PASS_LINES and all(line.endswith("    PASS") for line in compared.values()), lines[start : start + 8]
    assert all("byte-identical    PASS" in compared[name] for name in PASS_LINES[2:]), "every byte line is gated: none is reported"
    end = next((index for index in range(start + 8, len(lines)) if not lines[index].startswith("  ")), len(lines))
    under = lines[start + 8 : end]
    of_rows = {line[2:20].strip(): line for line in under if line.startswith(("  blocks of a pass  ", "  hand-over  ", "  next token  "))}
    of_plan = (
        (PASS_NORM_BLOCK, with_norm),
        (PASS_IN_BLOCK, PASS_IN_BLOCK in projections),
        (PASS_KERNEL_BLOCK, with_row),
        (PASS_OUT_BLOCK, PASS_OUT_BLOCK in projections),
        *((name, name in behind) for name in PASS_BEHIND_BLOCKS[:2]),
        ("attention.prompt", on_the_block),
        *((name, name in behind) for name in PASS_BEHIND_BLOCKS[2:]),
    )
    served = [name for name, there in of_plan if there]
    judged = [found.groups() for found in map(PASS_ROW_LINE.match, under) if found]
    if not served:
        assert not of_rows and not judged, "a pass of reference chains alone has no kernel row to judge"
        return compared
    assert tuple(of_rows) == ("blocks of a pass", "hand-over") + (("next token",) if on_the_block else ()), under
    assert all(line.endswith("    PASS") for line in of_rows.values()), under
    rows = f"{len(served)} of {len(served)} kernel row{'s' if len(served) > 1 else ''} of the passes inside their bands against the "
    assert of_rows["blocks of a pass"].startswith(f"  blocks of a pass  {rows}"), "every kernel row of the plan was called and judged, and no other"
    of_bands = (
        (PASS_NORM_BLOCK, "add_norm_quant"),
        (PASS_IN_BLOCK, "bf16_rounding"),
        (PASS_KERNEL_BLOCK, recurrence),
        (PASS_OUT_BLOCK, "bf16_rounding"),
        ("mlp.gate_up", "swiglu_fp4"),
        ("mlp.down", "bf16_rounding"),
        ("attention.prompt", "attention_block_extend"),
        ("output_head.quantize", "row_quantize_fp4"),
        ("output_head", "bf16_rounding"),
    )
    bands = [band for name, band in of_bands if name in served]
    assert sorted((name, band, verdict) for name, _, band, verdict in judged) == sorted((name, band, "PASS") for name, band in zip(served, bands)), judged
    if on_the_block:  # the kernel row of the attention layers: one call per attention layer of the run's model, the ids of the feed that goes on with it
        block = next(line for line in under if line.startswith("    attention.prompt "))
        assert PASS_ROW_LINE.match(block).group(2) == str(attention_layers), block
        cosines = [float(value) for value in re.findall(r"cosine >= (-?[0-9.]+)", block)]  # the branch, the gated output, the key rows, the value rows
        assert len(cosines) == 4 and min(cosines) > 0.999, block
        chosen = "  next token        the ids behind the prompt and behind each of its 1 part are those of the decode steps    PASS"
        assert of_rows["next token"] == chosen, of_rows["next token"]
    return {**compared, **of_rows}


def _routed_asserts(lines, counts, stack, layers=2):
    """What every sequence count of a seeded run on route ``prompt-pass`` prints: the route and the parts in front of the
    prompt, the table of a pass, the route on the first-token line of the report, the checks behind the prompt with
    what they do not hold, and the pass check -- the whole prompt against decode steps of the reference stack, every
    line gated and held.  Which block of a pass a kernel row serves is read twice: the recurrence of a
    linear-attention layer from the run's own table of a pass (``_pass_has_the_kernel_row``), the attention layer on
    the gated attention block from the family's table for this device, stack and count (``_block_counts``); the
    library's row of the out-projection is read from the run's table too (``_pass_has_the_library_row``), and the
    projections on a kernel row at the rows of the seeded pass from the family's table (``_projection_rows``); the band
    of the recurrence's row is read from the run's table (``_pass_kernel_band``).  The
    norm's row, in the stacks of its row, is read from the run's own table of a pass beside the recurrence's (``_pass_kernel_rows``).  The
    line under the table of a pass counts the providers of that plan -- every block a reference chain, the
    recurrence on its row, or both rows --, the table names the block at the counts a row of it serves and at no
    other, the run's checks judge the kernel rows in the passes they feed again, and the pass check holds the pass
    by the lines of ``_pass_check_lines``; the count of kernel rows on either line is the count of the plan of the pass that fed
    the prompt (``_pass_judged_rows``).  Returns the gated lines of the pass check per count."""
    tokens, held = SEEDED_PROMPT, []
    rows, page = _pass_limits()
    on_the_block = _block_counts(stack, counts)
    decoding = [line for line in lines if line.startswith("[00] decoding: ")]
    assert len(decoding) == len(counts) and all(
        line.startswith(f"[00] decoding: {tokens} prompt tokens in prompt passes ({tokens} tokens), then 32 new tokens and a traced pass; ")
        for line in decoding
    ), decoding
    first = [line for line in lines if line.startswith("first token ")]
    assert len(first) == len(counts) and all(
        f"prefill route: prompt pass, {tokens} tokens as {tokens} tokens; not a time to first token of record" in line for line in first
    ), first
    on_rows = _pass_kernel_rows(lines)  # read from the run's own table of a pass: the GPU class and the stack decide
    with_row = bool(on_rows)
    assert (PASS_KERNEL_BLOCK in on_rows) == _pass_has_the_kernel_row(lines) and not (
        with_row and stack == "reference"
    ), "the reference stack has no kernel row"
    with_library = _pass_has_the_library_row(lines)  # ... and so is the library's row of the out-projection: on the sample's stack, where the row serves
    assert not (with_library and stack != "native"), "the library's row of a pass is the sample's stack's alone"
    with_graph = _pass_has_the_graph_rows(lines)  # ... and the graph's rows of both projections: the table of a full pass, which a run prints
    assert not (with_graph and stack not in ("native", "fe-entries")), "the graph's rows of a pass are the two provider stacks' that name them"
    # the family's table has the rows of the block on a class and on stacks that have the row of the recurrence: a table that parts the two needs a
    # by-provider line of its own here, and this says so instead of passing on a line nobody derived
    assert with_row or not on_the_block, "a row of the gated attention block without the kernel row of the recurrence: no by-provider line is derived for it"
    with_norm = PASS_NORM_BLOCK in on_rows  # the norm's row: in every table of a pass of this run or in none -- its stacks and its class decide, no count
    # the line under the table of a pass counts what that table names (``_pass_providers``): the library's rows, which every table of a pass of
    # this run names or none does; the gated attention block at the counts a row of it serves; the entry of the head's quantise at one
    # sequence, in the stacks of the entries, where the recurrence has its row; the graph of both projections, which every table of a full
    # pass of this run names or none does; and the chains alone
    on_the_entry = tuple(count for count in counts if count == 1 and with_row and stack in ("native", "fe-entries"))
    on_library = bool(_pass_library_blocks(lines))  # with the graph the out-projection is not the library's: the MLP's down multiply and the head are
    of_table = {count: _pass_providers(with_row, on_library, count in on_the_block, count in on_the_entry, with_norm, with_graph) for count in counts}
    said = {count: f"by provider: {line}" for count, line in of_table.items()}
    for text in dict.fromkeys(said.values()):  # as often as the counts whose table of a pass names those rows
        assert sum(line.strip() == text for line in lines) >= sum(one == text for one in said.values()), f"under the table of a pass: {text}"
    of_alone = ((True, with_library, False, False, with_norm), (False,))  # the recurrence's row without the block and the entry; the chains alone
    row, chains = (sum(line.strip() == f"by provider: {_pass_providers(*which)}" for line in lines) for which in of_alone)
    assert with_row or not row, "the by-provider line of the kernel row is printed where the table names the row, and nowhere else"
    counted = _passes_by_provider(lines, with_row)
    assert len(counted) >= len(counts), "under the table of a pass, at every count: each block a reference chain or a plain PyTorch call, but its kernel rows"
    assert all(
        any(part.startswith("FlashInfer ") for part in parts) == bool(_pass_library_blocks(lines)) for parts in counted
    ), "the library is counted under a table of a pass that gives it a block"
    assert all(f"by provider: {' | '.join(parts)}" in said.values() for parts in counted), "the whole line under a table of a pass: its kernel rows, its chains"
    alone = [parts for parts in counted if any(part.startswith("cuDNN FE ") and not part.startswith("cuDNN FE + ") for part in parts)]
    assert (
        on_the_block or on_the_entry or with_norm or with_graph or not alone
    ), "a block of cuDNN Frontend alone is counted where the block, the entry, the norm or the graph serves"
    assert with_row or not row, "the by-provider line of the kernel row is printed where the table names the row, and nowhere else"
    named = sum(line.startswith("  attention.prompt ") and " cuDNN FE " in line and " cudnn.GatedAttentionBlockFwd " in line for line in lines)
    assert named >= len(on_the_block) and (on_the_block or not named), "the table of a pass names the block at the counts a row of it serves, and at no other"
    again = [
        line for line in lines if line.startswith("  blocks            the prompt's passes: ")
    ]  # the kernel rows in the passes the run's checks feed again
    # the count on such a line is the count of the plan of the pass that fed the prompt: the rows of the run's table, the block's at its counts, the two
    # projections' by what the table names for them and by the rows -- and the MLP's and the head's: the library's two where the table gives them to
    # the library, the entry of the head's quantise at one sequence, the gate / up's entry at every count in the stacks of the entries
    of_library = tuple(block for block in PASS_BEHIND_BLOCKS if block in _pass_library_blocks(lines))
    of_entries = ("mlp.gate_up",) if with_row and stack in ("native", "fe-entries") else ()
    in_full = {count: (*of_entries, *of_library, *(("output_head.quantize",) if count in on_the_entry else ())) for count in counts}
    graph = _pass_graph_blocks(lines)  # the projections the table of a full pass names the graph for
    in_pass = {count: _pass_judged_rows(on_rows, with_library, stack, count * tokens, count in on_the_block, in_full[count], graph) for count in counts}
    every = [f": {n} of {n} provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS" for n in in_pass.values()]
    assert len(again) == (len(counts) if with_row else 0) and all(line.endswith(end) for line, end in zip(again, every)), again  # the count of that pass's plan
    of_block = [found.groups() for found in map(PASS_ROW_LINE.match, lines) if found and found.group(1) == "attention.prompt"]
    assert len(of_block) >= 2 * len(on_the_block) and (on_the_block or not of_block), "the block's row is judged in the passes fed again and in the pass check"
    assert all(band == "attention_block_extend" and verdict == "PASS" for _, _, band, verdict in of_block), of_block
    said = [line for line in lines if line.startswith("[00] pass check: ")]
    assert said == [
        f"[00] pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token (the whole prompt of {tokens} tokens)"
    ] * len(counts), said
    for sequences in counts:
        chunk = page * (rows // (page * sequences))  # the rule of the route, from the model's limits
        of = f"{sequences} sequence{'s' if sequences > 1 else ''}"
        assert any(
            line.startswith(f"the prompt of this session goes through prompt passes of up to {chunk:,} tokens per sequence, ") for line in lines
        ), f"the line in front of the table of a pass at {of}"
        assert any(f"stack {stack}, {of} x {chunk} tokens per sequence" in line for line in lines), f"the table of a pass at {of}"
        start = lines.index(f"prompt passes against decode steps ({of}, a prompt of {tokens} tokens fed as {tokens} tokens; {layers} layers)")
        assert lines[start - 1] == f"pass check (the whole prompt of {tokens} tokens; the passes of stack {stack} against decode steps of the reference stack)"
        projections = _projection_rows(stack, sequences, tokens)  # the projections of a linear-attention layer on a kernel row at the rows of this pass
        if with_graph:  # the table of a full pass names the graph: a pass of these rows has the in-projection on its entry or on the graph
            assert PASS_IN_BLOCK in projections and (PASS_OUT_BLOCK in projections or stack != "native"), "... and on the sample's stack the out-projection too"
        else:
            assert (PASS_OUT_BLOCK in projections) == with_library, "the library's row serves every row count: the run's table of a pass names it"
        behind = _projection_rows(stack, sequences, tokens, of=PASS_BEHIND_BLOCKS)  # ... and the MLP's and the head's blocks on a kernel row there
        assert ("mlp.down" in behind) == ("output_head" in behind) == on_library, "the library's rows of the MLP and the head: the table of a pass names them"
        checked = _pass_check_lines(
            lines, start, with_row, sequences in on_the_block, projections, behind, _pass_kernel_band(lines), _attention_layers(layers), with_norm
        )
        if with_row:  # the line counts what the helper counts for this pass, as the lines of the passes fed again do
            n = in_pass[sequences]  # the kernel rows of the plan of this pass: the table's, and those a pass of these rows has beside them
            judged = f"  blocks of a pass  {n} of {n} kernel row{'s' if n != 1 else ''} of the passes inside their bands "
            line = checked["blocks of a pass"]
            assert line.startswith(judged), f"every kernel row of the plan of the pass that fed the prompt is judged: {line}"
        held.append(checked)
    if stack != "reference":  # the checks of the run's steps: behind the prompt, fed again by the route -- and they say what they do not hold
        checks = [line for line in lines if line.startswith("checks (")]
        assert len(checks) == len(counts) and all(line.endswith(f"behind a prompt of {tokens} tokens fed as {tokens} tokens)") for line in checks), checks
        assert sum(line.startswith("    the prompt's passes: fed again by the route ") for line in lines) == len(counts)
    return held


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_kernel_row_of_a_pass_is_read_from_the_table_a_plan_prints():
    """The cells of the route read from a run's own table of a pass whether the recurrence of a pass is on its kernel row, and
    ask the run's lines for what follows from it.  Without a GPU, on the tables a plan of a pass prints for stated
    devices: the row is found on compute capability 10.0, 10.3 and 10.7 on a provider stack, with the count of providers the cells
    expect under it -- beside the row of the norm's entry in the stacks that row names, and with the gated attention block
    beside it where a row of the block serves the attention layer too
    (the stacks ``native`` and ``fe-entries`` at one sequence and at four), without it on the stack ``fe-cublas`` and at
    another count --; it is not found on another class, a 10.x class the rows do not name included, or on the reference stack, where the chain serves.  The table
    prints the entry of a row and never its provider key: a reader that looks for the key finds the row nowhere, and
    the cells then ask a run with the row for the lines of a pass of reference chains.  A line that only quotes the
    entry, and the row of another block, are no row of the recurrence.  The rows of the two projections are read the
    same way, from a table of a pass alone: the graph's rows of both under the table of a full pass on the two stacks
    that name them, and the library's row of the out-projection -- the table of a step names the same call -- under
    the table of a short pass on the sample's stack, each with the line of providers the cells expect under it.  A
    full pass names the graph for the in-projection, whose entry row ends at 32 rows: which projections are on a
    kernel row at the rows of a shorter pass is read from the family's table for a class (``_projection_rows``), here
    for stated ones.  The band of the recurrence's row is read from the table itself (``_pass_kernel_band``)."""
    paths = list(sys.path)
    sys.path.insert(0, str(MODELS))
    try:
        from model_samples import blocks
        from model_samples.qwen_dense import QwenDense, configs

        view = QwenDense.reduced().pass_model()

        def table(cc, stack, sequences=1, tokens=SEEDED_PROMPT):
            facts = blocks.DeviceFacts(cc, "stated device", 152, 2**36, 2**36)
            return blocks.plan(configs.PROMPT_PROVIDERS, view.regimes, facts, sequences, tokens, stack, model=view).table().splitlines()

        # a run prints the table of a full pass -- the chunk of its sequences -- and the cells read the line under that table
        both_rows = [table((10, 0), stack, sequences, view.chunk(sequences)) for stack in configs.CHECKED_STACKS for sequences in (1, 4)]
        with_row = [table((10, 0), "fe-cublas", tokens=view.chunk(1)), table((10, 0), "native", 16, view.chunk(16))]
        seeded = table((10, 0), "native")  # the pass of the seeded prompt, 26 rows: both projections on their kernel rows beside the recurrence
        full = {stack: table((10, 0), stack, tokens=view.chunk(1)) for stack in ("native", "fe-entries", "fe-cublas")}
        one_row = table((10, 0), "fe-cublas")  # the pass of the seeded prompt on a provider stack without the norm's row: the recurrence's alone

        def judged(stack, sequences):  # the kernel rows of the plan of a pass of the seeded prompt: its rows with a band of their own
            facts = blocks.DeviceFacts((10, 0), "stated device", 152, 2**36, 2**36)
            served = blocks.plan(configs.PROMPT_PROVIDERS, view.regimes, facts, sequences, SEEDED_PROMPT, stack, model=view)
            return sum(row.band != "same" for row in served.rows.values())

        plans = {(stack, sequences): judged(stack, sequences) for stack in (*full, "reference") for sequences in (1, 4, 16)}
        # the table of a full pass a run of each of those stacks and counts prints: what the cells read the kernel rows from
        printed = {(stack, sequences): table((10, 0), stack, sequences, view.chunk(sequences)) for stack, sequences in plans}
        chains = [table((10, 1), "native"), table((12, 0), "native"), table((10, 0), "reference")]

        def under(cc, stack, sequences, of_the_layer):
            """The words of the lines under the table's first, which names the class: the columns follow the longest entry."""
            lines = [line.split() for line in table(cc, stack, sequences, view.chunk(sequences))[1:]]
            return [line for line in lines if (line[:1] == [PASS_KERNEL_BLOCK]) == of_the_layer]

        # the other two classes the kernel rows name: the lines of compute capability 10.0, but for the linear-attention layer's -- its first row names 10.0 alone
        on_class = {cc: [under(cc, stack, sequences, False) for stack, sequences in plans] for cc in ((10, 0), (10, 3), (10, 7))}
        layer_on = {cc: [under(cc, stack, sequences, True) for stack, sequences in plans] for cc in ((10, 0), (10, 3), (10, 7))}
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]
    assert _pass_has_the_kernel_row(seeded), seeded
    assert on_class[10, 3] == on_class[10, 7] == on_class[10, 0], "a class the kernel rows name has the lines of compute capability 10.0"
    assert layer_on[10, 3] == layer_on[10, 7], "the linear-attention layer: one line on the two classes its first row does not name"
    for (stack, _), ((on_10_0,), (below,)) in zip(plans, zip(layer_on[10, 0], layer_on[10, 3])):
        assert (on_10_0 == below) == (stack == "reference"), "a kernel row of the layer on each: the first on 10.0, the row below it elsewhere"
        assert all((PASS_KERNEL_ENTRY in line) == (stack != "reference") for line in (on_10_0, below)), stack
    # a stack of the norm's row names it beside the recurrence's (the two rows ``_pass_kernel_rows`` reads); a provider stack without it the recurrence's alone
    for lines, rows in ((seeded, (PASS_NORM_BLOCK, PASS_KERNEL_BLOCK)), (one_row, (PASS_KERNEL_BLOCK,))):
        assert _pass_has_the_kernel_row(lines) and _pass_kernel_rows(lines) == rows, lines
    assert len(_passes_by_provider(seeded, True)) == 1 and not _passes_by_provider(seeded, False), seeded
    # under the table of a full pass, which a run prints: both projections on the graph on the two stacks that name its rows, and the
    # library's row of the out-projection nowhere; the library's rows of the MLP's down multiply and of the head on the sample's stack,
    # and nowhere else; the gated attention block and the entry of the head's quantise in the two checked stacks, at this one sequence,
    # and not in the third; the line under the table counts what the table names
    for stack, with_library, with_block, with_entry, with_graph in (
        ("native", True, True, True, True),
        ("fe-entries", False, True, True, True),
        ("fe-cublas", False, False, False, False),
    ):
        assert _pass_has_the_kernel_row(full[stack]) and _pass_has_the_graph_rows(full[stack]) == with_graph, full[stack]
        assert not _pass_has_the_library_row(full[stack]), full[stack]
        assert _pass_library_blocks(full[stack]) == ({"mlp.down", "output_head"} if with_library else set()), full[stack]
        assert _pass_has_the_block(full[stack]) == with_block, full[stack]
        rows = (PASS_KERNEL_BLOCK,) if stack == "fe-cublas" else (PASS_NORM_BLOCK, PASS_KERNEL_BLOCK)  # ... and the norm's row in the stacks of that row
        line = _pass_providers(True, with_library, with_block, with_entry, PASS_NORM_BLOCK in rows, with_graph)
        assert _pass_kernel_rows(full[stack]) == rows and f"  by provider: {line}" in full[stack], full[stack]
    # ... and under the table of a short pass on the sample's stack the library's row of the out-projection, beside the entry of the
    # in-projection: the line of a full pass without the graph, with the entry of the MLP's gate / up counted and the in-projection's
    assert _pass_has_the_library_row(seeded) and not _pass_has_the_graph_rows(seeded), seeded
    assert _pass_library_blocks(seeded) == {PASS_OUT_BLOCK, "mlp.down", "output_head"}, seeded
    assert f"  by provider: {PASS_SHORT_NATIVE}" in seeded, seeded
    # the count the cells hold a run's lines to is the count of the plan of the pass that fed the prompt, at every sequence count of the cells: a pass of
    # the seeded prompt at one sequence has the in-projection on its entry, where the table of a full pass names the graph, and the MLP's gate / up on the
    # row of its token tile, where that table names the interim row -- the entry either way; on the sample's stack the out-projection is the library's
    # there, where that table names the graph; the gated attention block is counted at the counts whose table names it (one sequence and four, the two
    # checked stacks)
    for (stack, sequences), count in plans.items():
        of_full = printed[stack, sequences]
        behind = _pass_rows_behind(of_full)  # the MLP's and the head's blocks that table names on a kernel row
        rows = _pass_judged_rows(
            _pass_kernel_rows(of_full),
            _pass_has_the_library_row(of_full),
            stack,
            sequences * SEEDED_PROMPT,
            _pass_has_the_block(of_full),
            behind,
            _pass_graph_blocks(of_full),
        )
        assert rows == count, (stack, sequences, rows, count)
    assert [plans[stack, 1] for stack in (*full, "reference")] == [9, 6, 1, 0] and [plans[stack, 4] for stack in (*full, "reference")] == [8, 6, 1, 0]
    assert [plans[stack, 16] for stack in (*full, "reference")] == [7, 5, 1, 0], "sixteen sequences: no row of the gated attention block"
    step = ["served by (decided before the load; stack native, 1 sequence, cc 10.0)", f"  {PASS_OUT_BLOCK}  1 / 1  FlashInfer  {PASS_OUT_ENTRY}  any  none"]
    assert not _pass_has_the_library_row(step) and not _pass_has_the_library_row(chains[0]), "the row of a step, and the chain of another class"
    # ... and what a run prints behind a table of a pass is no row of it: the table of the kernels it plans names the step's call of the same block
    planned = [
        "kernels, planned (decided before the load; stack native, 1 sequence, cc 10.3, 152 SMs)",
        f"  {PASS_OUT_BLOCK}  1 / 1  FlashInfer  {PASS_OUT_ENTRY} [BACKEND auto]",
    ]
    for lines in (chains[0], seeded, *full.values()):
        behind = [*lines, *planned]
        assert _pass_has_the_library_row(behind) == _pass_has_the_library_row(lines), "the library's row is read from the table of a pass alone"
        assert _pass_library_blocks(behind) == _pass_library_blocks(lines), "the library's blocks are read from the table of a pass alone"
    behind = [*chains[0], *planned]
    assert not _pass_has_the_library_row(behind) and not _pass_library_blocks(behind), "a pass of chains with the kernel table of its step behind it"
    # the graph's rows are read the same way: lines behind the table that name the graph's entry for both blocks are no rows of the pass
    named = [planned[0], *(f"  {block}  1 / 1  cuDNN FE  {PASS_GRAPH_ENTRY}" for block in (PASS_IN_BLOCK, PASS_OUT_BLOCK))]
    assert not any(_pass_has_the_graph_rows([*lines, *named]) for lines in (chains[0], seeded)), "the graph's rows are read from the table of a pass alone"
    # they are tables of a full pass: the graph serves both projections, and the library the MLP's down multiply and the head on its stack
    for lines, sequences in zip(both_rows, (1, 4, 1, 4)):  # the kernel rows of a full pass: the line under the table counts them, and the table names the block
        assert _pass_kernel_rows(lines) == (PASS_NORM_BLOCK, PASS_KERNEL_BLOCK), lines  # ... beside the norm's row, which both checked stacks have
        of_library, with_graph = bool(_pass_library_blocks(lines)), _pass_has_the_graph_rows(lines)
        counted = _pass_providers(True, of_library, True, sequences == 1, True, with_graph)
        assert _pass_has_the_kernel_row(lines) and f"  by provider: {counted}" in lines, lines
        assert any(line.startswith("  attention.prompt ") and " cuDNN FE " in line and " cudnn.GatedAttentionBlockFwd " in line for line in lines), lines
    for lines, with_norm in zip(with_row, (False, True)):  # the kernel row of the recurrence without the block's: the attention layer is its reference chain
        assert (PASS_NORM_BLOCK in _pass_kernel_rows(lines)) == with_norm, lines  # the norm's row: not on ``fe-cublas``, beside it on the sample's stack
        of_library, with_graph = bool(_pass_library_blocks(lines)), _pass_has_the_graph_rows(lines)
        line = _pass_providers(True, of_library, with_norm=with_norm, with_graph=with_graph)
        assert _pass_has_the_kernel_row(lines) and f"  by provider: {line}" in lines, lines
        assert not any(" cudnn.GatedAttentionBlockFwd " in line for line in lines), lines
    assert [bool(_pass_library_blocks(lines)) for lines in both_rows + with_row] == [True, True, False, False, False, True], "the sample's stack alone"
    assert [_pass_has_the_graph_rows(lines) for lines in both_rows + with_row] == [True, True, True, True, False, True], "the two stacks that name the graph"
    assert not any(_pass_has_the_library_row(lines) for lines in both_rows + with_row), "under a full pass the out-projection is the graph's or its chain"
    # the three lines of a table without the library's row, as they are typed above: what the function gives for such a table
    typed = tuple(f"by provider: {_pass_providers(*which)}" for which in ((False,), (True,), (True, False, True)))
    assert (PASS_ON_CHAINS, PASS_ON_THE_ROW, PASS_ON_BOTH_ROWS) == typed, typed
    # the projections of a linear-attention layer on a kernel row at the rows of a pass: the seeded prompt's 26 rows of one sequence hold the
    # in-projection's entry row and, on the sample's stack, the library's row of the out-projection; its 104 rows of four and its 416 of
    # sixteen hold the graph's rows of both, on the two stacks that name them; another stack or class has neither
    assert _projection_rows("native", 1, SEEDED_PROMPT, (10, 0)) == (PASS_IN_BLOCK, PASS_OUT_BLOCK)
    assert _projection_rows("native", 4, SEEDED_PROMPT, (10, 0)) == _projection_rows("native", 16, SEEDED_PROMPT, (10, 0)) == (PASS_IN_BLOCK, PASS_OUT_BLOCK)
    assert _projection_rows("fe-entries", 1, SEEDED_PROMPT, (10, 0)) == (PASS_IN_BLOCK,)
    assert _projection_rows("fe-entries", 4, SEEDED_PROMPT, (10, 0)) == (PASS_IN_BLOCK, PASS_OUT_BLOCK)
    others = (("fe-cublas", (10, 0)), ("reference", (10, 0)), ("native", (10, 1)), ("native", (12, 0)))
    for cc in ((10, 3), (10, 7)):  # the other two classes the kernel rows name: the projections' rows of compute capability 10.0
        for stack, sequences in (("native", 1), ("native", 4), ("fe-entries", 1), ("fe-entries", 4)):
            assert _projection_rows(stack, sequences, SEEDED_PROMPT, cc) == _projection_rows(stack, sequences, SEEDED_PROMPT, (10, 0)), (stack, sequences, cc)
    assert not any(_projection_rows(stack, 1, SEEDED_PROMPT, cc) for stack, cc in others), others
    # the blocks of the MLP and of the head on a kernel row, read the same two ways: at the 26 rows of the seeded pass of one sequence all four on the
    # sample's stack and the two entries on the stack of the entries; at its 104 rows of four sequences the gate / up's entry -- its interim row --
    # and the library's two; a full pass, whose table a run prints, has the gate / up on that row too; another class and the other stacks have none
    assert _projection_rows("native", 1, SEEDED_PROMPT, (10, 0), PASS_BEHIND_BLOCKS) == PASS_BEHIND_BLOCKS == _pass_rows_behind(seeded)
    assert _projection_rows("native", 4, SEEDED_PROMPT, (10, 0), PASS_BEHIND_BLOCKS) == ("mlp.gate_up", "mlp.down", "output_head")
    assert _projection_rows("fe-entries", 1, SEEDED_PROMPT, (10, 0), PASS_BEHIND_BLOCKS) == ("mlp.gate_up", "output_head.quantize")
    assert _projection_rows("fe-entries", 4, SEEDED_PROMPT, (10, 0), PASS_BEHIND_BLOCKS) == ("mlp.gate_up",)
    assert not any(_projection_rows(stack, 1, SEEDED_PROMPT, cc, PASS_BEHIND_BLOCKS) for stack, cc in others), others
    in_full = [_pass_rows_behind(full[stack]) for stack in ("native", "fe-entries", "fe-cublas")]
    assert in_full == [PASS_BEHIND_BLOCKS, ("mlp.gate_up", "output_head.quantize"), ()], in_full
    of_four = [("mlp.gate_up", "mlp.down", "output_head"), ("mlp.gate_up",)]  # four sequences: no entry of the head's quantise
    assert [_pass_rows_behind(lines) for lines in both_rows] == [in_full[0], of_four[0], in_full[1], of_four[1]], "one sequence, then four"
    assert not any(_pass_rows_behind(lines) for lines in chains) and not _pass_rows_behind(step), "a table of chains, and the table of a step"
    assert not _pass_rows_behind([*chains[0], "kernels, planned (decided before the load)", "  mlp.down  1  FlashInfer  a made-up call"]), "behind a table"
    # the band of the kernel row of the recurrence, read from a run's table of a pass: the row that also runs the conv and the gated norm on
    # their entries where the table names it -- the default of a pass in every provider stack --, the recurrence's own row where the table
    # names the operation between the chain's functions (a made-up line of such a table), and none where the block is on its chain
    assert [_pass_kernel_band(lines) for lines in (seeded, *full.values(), *both_rows, *with_row)] == ["gdn_prompt_entries"] * 10
    alone = [f"  {PASS_KERNEL_BLOCK}  1  cuDNN FE + PyTorch  {PASS_KERNEL_ENTRY} between the chain's functions  any  none"]
    assert _pass_kernel_band(alone) == "gdn_prompt_op" and not any(_pass_kernel_band(lines) for lines in chains), chains
    for lines in chains:
        assert not _pass_has_the_kernel_row(lines) and any(line.startswith(f"  {PASS_KERNEL_BLOCK} ") for line in lines), lines
        assert len(_passes_by_provider(lines, False)) == 1 and not _passes_by_provider(lines, True), lines
        assert f"  {PASS_ON_CHAINS}" in lines, lines
        assert _pass_kernel_rows(lines) == (), lines
    # the table of a step names the norm's entry too: it is no table of a pass, and its row is not read
    step = [
        "served by (stack native, 4 sequences, cc 10.0)",
        f"  {PASS_NORM_BLOCK}  5  cuDNN FE  cudnn.AddNormQuantDecode  rows 1-1,024  none",
        "  by provider: cuDNN FE 1",
    ]
    assert _pass_kernel_rows(step) == () and _pass_kernel_rows([*step, *one_row]) == (PASS_KERNEL_BLOCK,)
    quoting = (
        f"  hand-over         the results of {PASS_KERNEL_ENTRY} going on    PASS",
        f"  attention.prompt  1  PyTorch  {PASS_KERNEL_ENTRY}  any  none",
        f"  {PASS_KERNEL_BLOCK}  1  PyTorch  torch_ref.gdn_prompt  any  fallback: {PASS_KERNEL_ENTRY} serves another class",
    )
    assert not any(_pass_has_the_kernel_row([line]) for line in quoting), quoting
    # the same reading of the attention layer's row: found where the table names the block, in no table of a chain and in no line that quotes it
    assert all(_pass_has_the_block(lines) for lines in both_rows) and not any(_pass_has_the_block(lines) for lines in with_row + chains)
    quoting = (
        "  blocks of a pass  the results of cudnn.GatedAttentionBlockFwd going on    PASS",
        f"  {PASS_KERNEL_BLOCK}  1  cuDNN FE  cudnn.GatedAttentionBlockFwd  any  none",
        "  attention.prompt  1  PyTorch  torch_ref.attention_prompt  any  fallback: cudnn.GatedAttentionBlockFwd serves another class",
    )
    assert not any(_pass_has_the_block([line]) for line in quoting), quoting


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_count_of_kernel_rows_of_a_pass_counts_the_gate_up_entry_once_from_the_table_of_that_pass():
    """``_pass_judged_rows`` fed from the table of the pass itself.  The cells feed it from the table of a full pass, which a
    run prints and which names the entry of the MLP's gate / up -- the interim row -- as the table of every shorter
    pass of the entry's stacks does, on the row of its rows: the block is among ``behind`` either way, and the helper
    counts it there, once, and not by the rows of the pass.  Without a GPU, on the plans of a stated
    device of compute capability 10.0, at the stacks and the sequence counts of the cells and at rows on either side
    of 32 and of 64: fed from the pass's own table the count is the plan's -- its rows with a band of their own.  The
    passes whose table names the entry are all those of the two stacks of the entry, on either side of 64 rows, and no
    other.  The
    two projections are counted by what that table names for them (``_pass_graph_blocks``): the graph for the
    in-projection from 33 rows and for the out-projection from 64, on those two stacks, and for neither below."""
    paths = list(sys.path)
    sys.path.insert(0, str(MODELS))
    try:
        from model_samples import blocks
        from model_samples.qwen_dense import QwenDense, configs

        view = QwenDense.reduced().pass_model()
        facts = blocks.DeviceFacts((10, 0), "stated device", 152, 2**36, 2**36)
        passes = {}  # (stack, sequences, tokens per sequence) -> the table of that pass, the kernel rows of its plan
        for stack in ("native", "fe-entries", "fe-cublas", "reference"):
            for sequences in (1, 4, 16):
                for tokens in (2, 4, 5, 8, 9, 16, 17, SEEDED_PROMPT, 32, 33, 64, 65):
                    served = blocks.plan(configs.PROMPT_PROVIDERS, view.regimes, facts, sequences, tokens, stack, model=view)
                    passes[stack, sequences, tokens] = (served.table().splitlines(), sum(row.band != "same" for row in served.rows.values()))
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]
    named = []  # the passes whose own table names the gate / up entry
    for (stack, sequences, tokens), (own, count) in passes.items():
        behind = _pass_rows_behind(own)
        graph = _pass_graph_blocks(own)  # the projections that table names the graph for: none below 33 rows, the in-projection alone below 64
        rows = _pass_judged_rows(_pass_kernel_rows(own), _pass_has_the_library_row(own), stack, sequences * tokens, _pass_has_the_block(own), behind, graph)
        assert rows == count, (stack, sequences, tokens, rows, count, behind)
        of_entries = stack in ("native", "fe-entries")
        assert graph == (PASS_IN_BLOCK,) * (of_entries and sequences * tokens >= 33) + (PASS_OUT_BLOCK,) * (of_entries and sequences * tokens >= 64), graph
        if "mlp.gate_up" in behind:
            named.append((stack, sequences, tokens))
    of_the_entry = [key for key in passes if key[0] in ("native", "fe-entries")]
    assert named == of_the_entry and ("native", 1, SEEDED_PROMPT) in named and ("fe-entries", 16, 4) in named, named
    assert any(sequences * tokens > 64 for _, sequences, tokens in named) and any(
        sequences * tokens <= 64 for _, sequences, tokens in named
    ), "on either side of 64 rows"


@pytest.mark.L0
def test_a_run_on_route_prompt_pass_holds_its_passes_against_decode_steps_in_its_own_verdict(capsys):
    """``--prompt-route prompt-pass`` on the sample's stack, in a fresh interpreter, at 1 and at 4 sequences: the seeded prompt
    goes through one prompt pass -- on reference chains, but for the kernel rows where this GPU has them: the recurrence
    of a linear-attention layer on its operation, the attention layer on the gated attention block -- and the decode
    steps behind it are the stack's own -- recorded and replayed where the step is recorded.  The run passes its
    checks behind the prompt and its kernel check, and its last line also stands on the pass check: the whole prompt
    against decode steps of the reference stack on the same load, the parts, the position, the recurrent states, the
    history, the attention cache, the last rows and the first new token, every byte line gated, at both counts.  The
    table of a pass is printed for both counts and says of every block what serves it.  On compute capability 10.0,
    10.3 and 10.7 it names the block for the attention layer at both counts, and the pass check holds that pass by the
    lines of its kernel rows, by the pass as the run makes it and by the ids of that feed (``_pass_check_lines``)."""
    _needs_the_library()
    all_kernels = _in_projection_class()  # compute capability 10.0, 10.3 and 10.7: the in-projection on its entry, and with it every row of the stack
    out = _run(None, capsys, ROUTED, "native", NATIVE_ALL_KERNELS if all_kernels else NATIVE, unobserved=True)
    held = _routed_asserts(out.splitlines(), (1, 4), "native")
    frost_routing.measured(
        "model sample qwen_dense run --prompt-route prompt-pass: the pass check",
        "; ".join(", ".join(f"{name} {line.rsplit('    ', 1)[-1]}" for name, line in compared.items()) for compared in held),
    )


DEFECT_PROGRAM = """
import faulthandler, runpy, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
sys.path.insert(0, {models!r})
from model_samples.qwen_dense import QwenDense

prompt_pass = QwenDense.prompt_pass


def not_handed_over(self, call, weights, state, ids, tokens):
    # the pass runs on the pool, and the recurrent states it leaves are not written back
    before = [layer.state.clone() for layer in state.layers if hasattr(layer, "conv_storage")]
    out = prompt_pass(self, call, weights, state, ids, tokens)
    for layer, kept in zip([layer for layer in state.layers if hasattr(layer, "conv_storage")], before):
        layer.state.copy_(kept)
    return out


QwenDense.prompt_pass = not_handed_over
sys.argv = [{script!r}, *{arguments!r}]
runpy.run_path({script!r}, run_name="__main__")
"""


@pytest.mark.L0
def test_a_pass_that_hands_over_no_recurrent_state_fails_the_verdict_of_a_run_on_the_native_stack():
    """A wrong pass under the program, on the device: every prompt pass leaves the recurrent states as they were in front of
    it.  The run's own checks cannot see it -- their replay and the reference stack feed the prompt by the same route,
    so both sides are wrong alike and ``recorded step`` (or ``replay``), ``blocks`` and ``tokens`` hold.  The pass
    check feeds decode steps of the reference stack: its ``recurrent state`` line fails, no other line of the run
    does, and the run's last line is ``[00] FAIL`` with exit code 1.  Where kernel rows serve blocks of that pass
    (compute capability 10.0, 10.3 and 10.7: the recurrence, and the attention layer on the gated attention block), the
    pass check holds a held pass -- the chain's results go on -- so its byte lines stay gated and the line fails all the
    same."""
    import cudnn

    _needs_the_library()
    arguments = [*ROUTED, "--sequences", "4"]
    program = DEFECT_PROGRAM.format(
        deadline=CHILD_SECONDS - 60,
        package_root=str(Path(cudnn.__file__).resolve().parent.parent),
        cudnn_file=cudnn.__file__,
        models=str(MODELS),
        script=str(SCRIPT),
        arguments=arguments,
    )
    start = time.perf_counter()
    done = _gpu_program(program)
    lines = done.stderr.splitlines()
    tagged = [line for line in lines if line.startswith("[00] ")]
    verdict = tagged[-1] if tagged else f"no verdict (exit code {done.returncode})"
    key = "model sample qwen_dense run --prompt-route prompt-pass --sequences 4, a pass that hands over no recurrent state"
    frost_routing.measured(key, f"{verdict}; {time.perf_counter() - start:.0f} s")
    if verdict.startswith("[00] SKIP"):
        assert " FAIL" not in done.stderr and "[00] ERROR" not in done.stderr, done.stderr[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    assert done.returncode == 1 and verdict == "[00] FAIL" and done.stdout == "", done.stderr[-8000:]
    failed = [line for line in lines if line.endswith("    FAIL")]
    assert len(failed) == 1 and failed[0].startswith(
        "  recurrent state   the states of 1 linear-attention layer, the null slot included, differ at layer 0"
    ), failed
    own = [line for line in lines if line.startswith(("  recorded step  ", "  replay  ", "  blocks  ", "  tokens  "))]
    again = [
        line for line in own if line.startswith("  blocks            the prompt's passes: ")
    ]  # a pass with a kernel row: its calls, in the passes fed again
    assert len(own) - len(again) == 3 and len(again) <= 1, own
    assert all(line.endswith(("    PASS", "    REPORTED")) for line in own), "the checks of the run's steps hold: they feed the same passes"
    assert sum(line.startswith("    the prompt's passes: fed again by the route ") for line in lines) == 1, "and they say what they do not hold"


@pytest.mark.L1
@pytest.mark.parametrize("stack, sequences, layers", [("native", "16", 2), ("fe-entries", "1,4", 4), ("reference", "1,4", 2)])
def test_runs_on_route_prompt_pass_at_other_counts_and_on_the_other_stacks(stack, sequences, layers):
    """The sweep of the routed run, in a fresh interpreter: several sequences on the sample's stack, and 1 and 4 sequences on
    the cuDNN Frontend rows alone and on the reference stack.  The run on the cuDNN Frontend rows has four layers,
    three of them linear-attention layers: a pass that leaves the state or the history of another layer of the same
    kind is seen there, which a model of one layer of a kind cannot show.  Every count holds its passes against
    decode steps of the reference stack, every line gated -- and, where a kernel row serves a block of the pass, by
    the lines of its kernel rows too (``_routed_asserts``): the recurrence's alone at sixteen sequences, a count no
    row of the gated attention block claims, both rows at one sequence and at four on the cuDNN Frontend rows, none
    on the reference stack and on a class no row claims.  A provider stack ends in ``PASS`` (or,
    without the profiler's records, in its ``RAN`` line), the reference stack in ``RAN reference stack``: it checks no
    provider, and its pass check is what its last line stands on."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if stack == "native":
        _needs_the_library()
    named = [] if stack == "native" else ["--stack", stack]
    named += ["--layers", str(layers)] if layers != 2 else []
    code, lines, verdict = _routed_run([*named, *ROUTED, "--sequences", sequences], stack)
    expected = ("[00] RAN reference stack (no provider checked)",) if stack == "reference" else ("[00] PASS", f"[00] RAN {stack} stack (kernels not observed: ")
    assert code == 0 and verdict.startswith(expected) and not any(line.endswith("    FAIL") for line in lines), "\n".join(lines[-60:])
    _routed_asserts(lines, tuple(int(count) for count in sequences.split(",")), stack, layers)


def _logits_band_gate():
    """``(units, layers)``: the seeded model's logits band in bf16 units and the layer count that band is validated at, read
    from the model's configuration.  The helper layer is on the path for the read alone and leaves with it."""
    paths = list(sys.path)
    sys.path.insert(0, str(MODELS))
    try:
        from model_samples.qwen_dense import configs

        return configs.LOGITS_BAND_UNITS, configs.LOGITS_BAND_VALIDATED_LAYERS
    finally:
        sys.path[:] = paths
        for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
            del sys.modules[name]


@pytest.mark.L1
def test_a_run_at_the_validated_depth_holds_the_logits_band_behind_a_prompt_pass():
    """The seeded model with as many layers as its logits band is validated at (``configs.LOGITS_BAND_VALIDATED_LAYERS``), on
    the cuDNN Frontend rows alone, in a fresh interpreter: the prompt in one prompt pass, then decode steps.  At that
    depth the band is a gate.  The run's ``tokens`` line and, where the pass has its kernel row, the ``hand-over``
    line of the pass check print a distance inside the declared band and end in ``PASS`` -- neither is reported --,
    and the run ends in ``PASS`` (or, without the profiler's records, in its ``RAN`` line) with exit code 0."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    units, depth = _logits_band_gate()
    stack = "fe-entries"
    arguments = ["--stack", stack, "--layers", str(depth), *ROUTED, "--sequences", "1"]
    code, lines, verdict = _routed_run(arguments, stack)
    assert code == 0 and verdict.startswith(("[00] PASS", f"[00] RAN {stack} stack (kernels not observed: ")), "\n".join(lines[-60:])
    assert not any(line.endswith("    FAIL") for line in lines), "\n".join(lines[-60:])
    _routed_asserts(lines, (1,), stack, depth)
    gated = {name: [line for line in lines if line.startswith(f"  {name}  ")] for name in ("tokens", "hand-over")}
    assert (len(gated["tokens"]), len(gated["hand-over"])) == (1, int(_pass_has_the_kernel_row(lines))), gated
    read = []
    for name, (line,) in ((name, found) for name, found in gated.items() if found):
        distance = float(line.split("largest logit distance ", 1)[1].split(" = ", 1)[1].split(" bf16 units", 1)[0])
        assert distance <= units and line.endswith("    PASS"), f"inside the band, which is a gate at {depth} layers: {line}"
        assert f"[band: {units:g} units = " in line and ", declared]" in line and "a gate up to" not in line, f"gated, not reported: {line}"
        read.append(f"{name} {distance:.2f} bf16 units")
    frost_routing.measured(_job_key(arguments) + ": the logits band", "; ".join(read) + f"; band {units:g} units, a gate up to {depth} layers")


@pytest.mark.L1
@pytest.mark.parametrize("stack", ["native", "fe-entries"])
def test_the_performance_mode_on_route_prompt_pass_names_the_route_on_its_first_token_line(stack, tmp_path):
    """``--perf --prompt-route prompt-pass`` on the reduced seeded model, on the sample's stack and on the cuDNN Frontend
    rows alone, in a fresh interpreter: every
    request feeds its prompt in one prompt pass; the judged positions are timed positions; the pass check runs behind
    the checks; the line of the time to first token names the route, the parts and what serves a pass, and says that
    it is no time to first token of record while a block of that pass is on a fallback row; the file holds the same,
    and the run's class is ``orientation`` -- the model is the reduced one --, with the reason of the route while such
    a block is.  What serves a pass is read from the run's table of a pass and from the family's table for this
    device, block by block: every block a reference chain, or -- where their kernel rows serve one sequence -- the
    norm, the recurrence of a linear-attention layer, its two projections, the MLP and the head at the 26 rows of this
    pass and the attention layer on kernels and the others on their chains.  The line is held word for word on both
    sides of the run's rule (``perf.passes_reason``).  Where a block of this pass is on a fallback row -- the cuDNN
    Frontend rows alone, whose multiplies of the library's stay chains, and every stack on a class without the rows --
    it names the chains and ends in the caveat, and the reason of the route is among the run's reasons.  Where every
    block is on a kernel row -- the sample's stack on compute capability 10.0, 10.3 and 10.7 -- it names no chain and
    has no caveat, and the reason is not among them.  Which side a run was on, and on which device, goes to the
    record.  No time of it is held against anything."""
    import json

    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    if stack == "native":
        _needs_the_library()
    report = tmp_path / "report.json"
    named = [] if stack == "native" else ["--stack", stack]  # the sample's stack is the default; a validation stack is named
    arguments = [*named, *ROUTED, "--perf", "--perf-steps", "16", "--perf-requests", "2", "--perf-warmup", "4", "--perf-report", str(report)]
    key = "model sample qwen_dense run --prompt-route prompt-pass --perf" + ("" if stack == "native" else f" --stack {stack}")
    code, lines, verdict = _routed_run(arguments, stack, key=key)
    assert code == 0 and verdict.startswith(("[00] PASS", f"[00] RAN {stack} stack (kernels not observed: ")), "\n".join(lines[-60:])
    tokens = SEEDED_PROMPT
    banner = next(line for line in lines if line.startswith("[00] performance mode: the checked request ("))
    assert f"({tokens} prompt tokens in prompt passes ({tokens} tokens), the first new token, 16 forced steps)" in banner
    assert banner.endswith("; then the pass check: the prompt's passes against decode steps of the reference stack")
    with_row = _pass_has_the_kernel_row(lines)  # the recurrence of this run's pass is on its kernel row: read from the run's own table of a pass
    on_the_block = bool(_block_counts(stack, (1,)))  # a row of the gated attention block serves the attention layer of this run's pass
    projections = _projection_rows(stack, 1, tokens)  # ... and the projections of a linear-attention layer on a kernel row at its 26 rows
    behind = _projection_rows(stack, 1, tokens, of=PASS_BEHIND_BLOCKS)  # ... and the MLP's and the head's blocks on a kernel row at those rows
    with_norm = PASS_NORM_BLOCK in _pass_kernel_rows(lines)  # ... and the norm on its row: read from the run's own table of a pass, as the recurrence's is
    start = lines.index(f"prompt passes against decode steps (1 sequence, a prompt of {tokens} tokens fed as {tokens} tokens; 2 layers)")
    _pass_check_lines(lines, start, with_row, on_the_block, projections, behind, _pass_kernel_band(lines), with_norm=with_norm)
    screen = lines[lines.index("cuDNN Frontend model sample: decode performance report") :]
    at = next(index for index, line in enumerate(screen) if line.startswith("time to first token   "))
    under = next(index for index in range(at + 1, len(screen) + 1) if index == len(screen) or not screen[index].startswith(" " * 22))
    said = " ".join(line.strip() for line in screen[at:under])  # the line and what is wrapped under it
    data = json.loads(report.read_text())
    prompt = data["protocol"]["prompt"]
    assert (prompt["tokens"], prompt["route"], prompt["parts"]) == (tokens, "prompt-pass", f"{tokens} tokens")
    blocks = prompt["pass_blocks"]  # the blocks of the pass that fed the prompt by what served them, read from the plan of that pass: none on a copy, ...
    # ... on a kernel the blocks with a kernel row where this GPU has them: on the sample's stack the norm, the recurrence, both projections, the MLP and
    # the head -- the in-projection and the MLP's gate / up too, on their entries at the 26 rows of this pass: the table of a full pass, printed
    # before the load, names the graph of the in-projection and the interim row of the gate / up -- and the attention layer on the gated attention
    # block: the rows this GPU has, in the order of the table of a pass (``behind``: the MLP's and the head's blocks on a kernel row at these
    # rows, read above with the projections)
    of_plan = (
        (PASS_NORM_BLOCK, with_norm),
        (PASS_IN_BLOCK, PASS_IN_BLOCK in projections),
        (PASS_KERNEL_BLOCK, with_row),
        (PASS_OUT_BLOCK, PASS_OUT_BLOCK in projections),
        *((name, name in behind) for name in PASS_BEHIND_BLOCKS[:2]),
        ("attention.prompt", on_the_block),
        *((name, name in behind) for name in PASS_BEHIND_BLOCKS[2:]),
    )
    kernels, chains = [name for name, there in of_plan if there], [name for name, there in of_plan if not there]
    # the family's table for this device names the same rows for this pass, block by block: the plan the run fed its prompt on
    assert kernels == list(_projection_rows(stack, 1, tokens, of=tuple(name for name, _ in of_plan))), (stack, kernels)
    assert blocks["copies"] == [] and blocks["kernels"] == kernels and blocks["chains"] == chains, blocks
    assert not set(blocks["kernels"]) & set(blocks["chains"]), blocks
    assert (PASS_IN_BLOCK in blocks["chains"]) != (PASS_IN_BLOCK in blocks["kernels"]), "one pass fed the prompt: the block stands in one list, as it is"
    served = "every block of a pass is a reference chain: no prefill kernel"
    if kernels:  # ... and the chains behind them, while the pass has one: a pass with a kernel row under every block names none
        on_chains = [f"a reference chain serves {', '.join(chains)}"] if chains else []
        served = "; ".join([f"of a pass a kernel serves {', '.join(kernels)}", *on_chains])
    # the caveat of the route stands while a block of the pass is on a fallback row, and nowhere else: the sample's own rule (``perf.passes_reason``)
    on_fallback = bool(chains)
    caveat = "; not a time to first token of record)" if on_fallback else ")"
    assert said.startswith("time to first token   reduced model: ") and said.endswith(
        f" ms for a {tokens}-token prompt (route prompt-pass: 1 pass, {tokens} tokens; {served}{caveat}"
    ), said
    assert ("not a time to first token of record" in said) == on_fallback, said
    assert "            the prompt's passes against decode steps of the reference stack: PASS" in screen
    added = {PASS_KERNEL_BLOCK, "attention.prompt"}  # the two blocks a pass adds: each on a kernel or on its chain, never on both
    assert added <= set(kernels) | set(blocks["chains"]) and not set(kernels) & set(blocks["chains"]), blocks
    assert (prompt["passes"], prompt["decode_steps"]) == (1, 0), "one pass fed the prompt: what a row of a chart reads"
    assert data["record"]["class"] == "orientation" and "reduced model" in data["record"]["reasons"], data["record"]
    assert ("blocks of a prompt pass on fallback rows" in data["record"]["reasons"]) == on_fallback, data["record"]
    judged = 8 if on_the_block else 7  # the seven lines of a pass, every one gated; and the ids of the feed that goes on with the block's results
    assert data["record"]["performance_claim_eligible"] is False and (data["checks"]["passes"]["verdict"], data["checks"]["passes"]["judged"]) == (
        "PASS",
        judged,
    )
    assert min(judged["position"] for judged in data["checks"]["judged_positions"]) == tokens, "no position of the prompt is a decode step of a request"
    assert data["statistics"]["time_to_first_token"]["value"] > 0 and data["protocol"]["first_timed_position"] == tokens
    # which side of the rule this run was on, and on which device: the record names it, and what the family's table says of the other stack here
    device = next((line[5:].split(" | ")[0] for line in lines if line.startswith("[00] ") and " SMs)" in line), "no device line")
    other = "fe-entries" if stack == "native" else "native"
    elsewhere = len(_projection_rows(other, 1, tokens, of=tuple(name for name, _ in of_plan))) < len(of_plan)
    sides = {
        True: "a block of the pass on a fallback row: the caveat and the reason of the route are there",
        False: "no block of the pass on a fallback row: no caveat, no reason",
    }
    frost_routing.measured(
        f"{key}: the rule of the first-token line",
        f"{sides[on_fallback]}; stack {stack}; {device}; the stack {other} on this device, by the family's table: {sides[elsewhere]} (held by its own case)",
    )


# ---------------------------------------------------------------------- draft tokens behind a prompt fed in prompt passes
#: the lines of the comparison of a run with draft tokens against decode steps of the same tokens, in the order it prints them, and
#: those of the draft check of a run on route ``prompt-pass``: its draft tokens against draft tokens behind decode steps of its own stack
SPECULATIVE_LINES = ("tokens", "kept state", "position", "prompt", "recorded", "bytes", "rejected rows", "drafter cache", "draft proposals", "acceptance")
DRAFT_CHECK_LINES = (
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
#: what a run with draft tokens on the route says the drafter does with a prompt fed in passes
DRAFTER_BEHIND_PASSES = "the drafter called once behind every pass and for one pass in front of every part but the first"


def _acceptance_held(line):
    """Whether the line ``acceptance`` of a run against decode steps of the same tokens holds: ``PASS`` -- or, where the first
    step of the run held a near-tie among its compared rows, so that no step was held to its schedule, ``REPORTED`` with
    every count kept.  Which of the two a run prints follows its logits, which a kernel rounds: a cell that reads the
    word of this line reads it here."""
    no_step = " 0 of 0 steps kept the count they were scheduled to keep (the comparison ends at step 1: "
    return line.endswith("was kept at least once    REPORTED" if no_step in line else "    PASS")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_cells_of_the_draft_runs_take_a_schedule_held_at_no_step_as_reported_and_as_nothing_else():
    """What the cells of the runs with draft tokens take of the line ``acceptance``, without a GPU, by the three words it can
    end in: ``PASS`` where steps were held to their schedule, a near-tie behind them or none; ``REPORTED`` where the
    near-tie stood in the first step and every count was kept -- neither word in the other's place; ``FAIL`` nowhere."""
    ends = " (the comparison ends at step {}: a near-tie among its compared rows)"

    def taken(held, ended="", counts="every count from 0 to 5 was kept at least once"):
        line = f"  acceptance        {held} steps kept the count they were scheduled to keep{ended}; {counts}    "
        return [_acceptance_held(line + word) for word in ("PASS", "REPORTED", "FAIL")]

    assert taken("10 of 10") == taken("4 of 4", ends.format(5)) == [True, False, False]
    assert taken("0 of 0", ends.format(1)) == [False, True, False]
    assert taken("0 of 0", ends.format(1), "never kept: 4, 5") == [False, False, False]


def _routed_draft_run(arguments, stack, key=None):
    """The program with draft tokens on route ``prompt-pass`` (``ROUTED`` and ``DRAFT`` in front of ``arguments``) in a fresh
    interpreter: ``(exit code, the run's lines, its last tagged line)``.  Skips by the run's own ``SKIP`` line; a
    seeded run writes nothing to standard output."""
    arguments = [*ROUTED, *DRAFT, *arguments]
    start = time.perf_counter()
    code, out, written = _fresh_interpreter(arguments, "[02]")
    lines = out.splitlines()
    tagged = [line for line in lines if line.startswith("[02] ")]
    verdict = tagged[-1] if tagged else "no output"
    device = next((line[5:].split(" | ")[0] for line in tagged if " SMs)" in line), "no device line")
    frost_routing.measured(key or _job_key(arguments), f"{verdict}; stack {stack}; {device}; {time.perf_counter() - start:.0f} s")
    assert written == "", f"a seeded run writes nothing to standard output; it holds\n{written[-3000:]}"
    if verdict.startswith("[02] SKIP"):
        assert " FAIL" not in out and "[02] ERROR" not in out, out[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    return code, lines, verdict


def _routed_draft_asserts(lines, stack, on_kernels):
    """What a seeded run with five draft tokens on route ``prompt-pass`` prints, whatever its stack: before the load how the
    prompt is fed and what the drafter does with it, the lines in front of the four tables the route adds, the route on
    the first-token line; then its three comparisons, each found by its first line and read by name.

    * The run against decode steps of the same tokens behind the same prompt passes: every line ``PASS`` -- ``prompt``,
      ``recorded``, ``drafter cache`` and ``draft proposals`` among them, which are gated on every stack: both sides
      ran the same passes on the same rows, and the drafter's passes are written out a second time at the launch
      shapes of the route.  ``on_kernels`` (a provider stack): ``bytes`` is reported, as on the default route, and
      ``kept state`` is gated in the layers both runs fed the same rows.
    * The pass check, the passes of the run against decode steps of the reference stack: its seven lines gated, and
      the lines of its kernel rows where the plan of the pass has them (``_pass_check_lines``), the row of a
      linear-attention layer in the band of the row the run's table of a pass names (``_pass_kernel_band``), the
      norm's row where that table names it (``_pass_kernel_rows``).
    * The draft check, the draft tokens behind the passes against draft tokens behind decode steps of the run's own
      stack: the two integer lines gated on every stack; every other line gated byte for byte on reference chains
      and REPORTED where a block of either side runs on a kernel (``on_kernels``) -- the proposals and the kept
      counts among them, for which no band is declared.

    Returns the lines of the three by name."""
    tokens = SEEDED_PROMPT
    load = next(index for index, line in enumerate(lines) if line.startswith("[02] stage "))
    (fed,) = [line for line in lines[:load] if line.startswith(f"[02] prompt of {tokens} tokens ")]
    assert fed.startswith(
        f"[02] prompt of {tokens} tokens in prompt passes (--prompt-route prompt-pass) as {tokens} tokens, {DRAFTER_BEHIND_PASSES}, before the first token; "
    ), fed
    assert fed.endswith("; then every step is 5 draft passes and one verify step of 6 tokens, and keeps 1 to 6 of them"), fed
    assert on_kernels or "; every block of a pass is a reference chain: no prefill kernel; " in fed, fed
    before = (
        "a part of one token of the prompt of this session goes through a decode step, on these rows:",
        "the drafter: 18 block calls a pass; the first pass of a step behind a verify step runs at S x T rows, every other pass and the pass in "
        "front of every part of the prompt at S rows; every row of this table serves both row counts of this run",
        "behind a prompt pass the drafter is called once, 6 block calls -- those of a pass up to its cache write --, at the rows of the part but "
        "the last of every sequence: up to 8,191 a sequence, behind a pass of a full chunk.  That call runs on these rows:",
    )
    assert all(lines[:load].count(line) == 1 for line in before), [line for line in before if lines[:load].count(line) != 1]
    assert any(
        line.startswith("served by (") and f"stack {stack}, 1 sequence x 8191 tokens per sequence" in line for line in lines[:load]
    ), "the table of the call"
    assert sum(line.startswith("the prompt of this session goes through prompt passes of up to 8,192 tokens per sequence, ") for line in lines[:load]) == 2
    (decoding,) = [line for line in lines if line.startswith("[02] decoding: ")]
    assert decoding.startswith(
        f"[02] decoding: {tokens} prompt tokens in prompt passes ({tokens} tokens), {DRAFTER_BEHIND_PASSES}, then 32 new tokens in steps of 5 draft passes "
        "and one verify step, and a traced pass; "
    ), decoding
    (first,) = [line for line in lines if line.startswith("first token ")]
    assert f"prefill route: prompt pass, {tokens} tokens as {tokens} tokens, {DRAFTER_BEHIND_PASSES}; not a time to first token of record" in first, first
    (announced,) = [line for line in lines if line.startswith("[02] checks on every step: ")]
    assert announced.startswith("[02] checks on every step: the run against decode steps of the same tokens behind the same prompt passes (tokens, "), announced

    # the run against decode steps of the same tokens, both fed by the route
    against = lines.index(
        f"speculative against decode (1 sequence x 6 tokens per sequence, 10 speculative steps behind a prompt of {tokens} tokens fed as {tokens} tokens; "
        "tokens kept behind the first: 0, 1, 2, 3, 4, 5, 0, 1, 2, 3; 2 layers)"
    )
    speculative = {line[2:20].strip(): line for line in lines[against + 1 : against + 11]}
    assert tuple(speculative) == SPECULATIVE_LINES, list(speculative)
    for name, line in speculative.items():
        if name == "bytes" and on_kernels:
            assert line.endswith("    REPORTED") and f"(reported: on stack {stack} the two kinds of step may launch other kernels for a block)" in line, line
        elif name == "kept state" and on_kernels:
            assert line.endswith(("    PASS", "    REPORTED")), line
        elif name == "acceptance":  # PASS, or REPORTED where the first step held a near-tie
            assert _acceptance_held(line), line
        else:
            assert line.endswith("    PASS"), line
    assert (
        f"1 of the parts of its prompt, 10 verify steps) are this replay's bytes; this replay fed the parts the run recorded ({tokens} tokens)"
        in speculative["recorded"]
    )
    assert f"{tokens} prompt tokens + the kept ones = 57; the session's own run ended there" in speculative["position"]
    assert " 10 of 10 steps" in speculative["drafter cache"] and " 10 of 10 steps" in speculative["draft proposals"]
    (ids,) = [line for line in lines if line.startswith("  ids  ")]
    hashes = ids.split("ids hash ")[1].split("    ")[0].split(", plain ")
    assert ids.endswith("    PASS") and hashes[0] == hashes[1] and f"[02] seeded weights: the output is not language; ids hash {hashes[0]}" in lines
    (checks,) = [line for line in lines if line.startswith("checks (1 sequence x 6 tokens per sequence, ")]
    assert checks.endswith(f"; behind a prompt of {tokens} tokens fed as {tokens} tokens)"), checks
    assert sum(line.startswith("    the prompt's passes: fed again by the route ") for line in lines) == 1, "the checks of the steps say what they do not hold"

    # the pass check and the draft check: announced in one line, then each under the line that says what it held
    assert [line for line in lines if line.startswith("[02] pass check: ")] == [
        f"[02] pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token (the whole prompt of {tokens} "
        "tokens); then the draft check: the draft tokens behind the passes against draft tokens behind decode steps of this stack, a decode step and a "
        "pass of the drafter per held prompt token"
    ]
    start = lines.index(f"prompt passes against decode steps (1 sequence, a prompt of {tokens} tokens fed as {tokens} tokens; 2 layers)")
    assert lines[start - 1] == f"pass check (the whole prompt of {tokens} tokens; the passes of stack {stack} against decode steps of the reference stack)"
    with_row = _pass_has_the_kernel_row(lines)  # read from the run's own table of a pass: the GPU class and the stack decide
    assert on_kernels or not with_row, "the reference stack has no kernel row"
    with_norm = PASS_NORM_BLOCK in _pass_kernel_rows(lines)  # the norm's row: read from that table too, in the stacks and on the class that have it
    assert on_kernels or not with_norm, "the reference stack has no kernel row"
    on_the_block = on_kernels and bool(_block_counts(stack, (1,)))  # the family's table for this device: read on a provider stack alone
    projections = _projection_rows(stack, 1, tokens) if on_kernels else ()
    behind = _projection_rows(stack, 1, tokens, of=PASS_BEHIND_BLOCKS) if on_kernels else ()
    passes = _pass_check_lines(lines, start, with_row, on_the_block, projections, behind, _pass_kernel_band(lines), with_norm=with_norm)
    at = lines.index(
        f"draft check (the whole prompt of {tokens} tokens, then 32 new tokens; draft tokens behind the passes of stack {stack} against draft tokens behind "
        "its decode steps)"
    )
    assert start < at and lines[at + 1] == (
        f"draft tokens behind prompt passes against draft tokens behind decode steps (1 sequence, a prompt of {tokens} tokens fed as {tokens} tokens; 5 draft "
        "tokens a step, 32 new tokens in 10 steps scheduled to keep 0, 1, .. in turn; 2 layers)"
    ), lines[at + 1]
    drafts = {line[2:26].strip(): line for line in lines[at + 2 : at + 15]}
    assert list(drafts) == [*DRAFT_CHECK_LINES, "block calls"], list(drafts)
    assert drafts["parts"].endswith("    PASS") and drafts["position"].endswith("    PASS") and drafts["block calls"].endswith("    REPORTED"), drafts
    for name in DRAFT_CHECK_LINES[2:]:
        # on a provider stack the decode steps of the other side run on kernels: no band is declared between them and the passes
        assert drafts[name].endswith("    REPORTED" if on_kernels else "    PASS"), drafts[name]
    if not on_kernels:
        for name in ("model state", "last rows", "first new token", "drafter cache, prompt", "drafter cache, end"):
            assert "byte-identical" in drafts[name], drafts[name]
        assert f"every position from {tokens - 1} on holds the zeros of a reset cache" in drafts["drafter cache, prompt"]
    return {"speculative": speculative, "passes": passes, "drafts": drafts}


def _reported(held):
    """The verdicts of the lines ``_routed_draft_asserts`` returns, for the routing record: name and last word, comparison by comparison."""
    return "; ".join(f"{which}: " + ", ".join(f"{name} {line.rsplit('    ', 1)[-1]}" for name, line in lines.items()) for which, lines in held.items())


STATE_PROGRAM = """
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

STACK, DEVICE, COUNTS, PROMPTS, PASS_ROWS = {stack!r}, {device!r}, {counts!r}, {prompts!r}, {pass_rows}


def say(text):
    print(text, file=sys.stderr, flush=True)


NOT_HELD = []  # the lines that did not hold, named again in front of the verdict: a failure shows the END of this output


def hold(name, held, text):
    say(f"[state] {{name}}: {{text}}    {{'PASS' if held else 'FAIL'}}")
    if not held:
        NOT_HELD.append(f"{{name}}: {{text}}")
    return bool(held)


def rows_of(plan):
    return [(label, row.key, row.band) for label, _, _, row, _ in plan.parts()]


def handed_on(session, prompt):
    # what the passes of one prompt hand on, from a fresh state: per layer what the next step starts from, the final-norm row behind the last
    # token with the ids the head chose, and of every part the ids behind it with their logits -- copies, which the next feed leaves
    session.reset(fresh=True)
    ids = session.prefill([prompt])
    state, record = session.state, session.prompt_record
    standing = [tuple(t.clone() for t in layer) for layer in state.standing()]
    kept = min(len(record.parts), int(record.inputs.shape[0]))
    rows = [(record.outputs[index].clone(), record.logits[index].clone()) for index in range(kept)]
    return dict(parts=list(record.parts), position=state.position, standing=standing, last=(state.hidden.clone(), ids.clone()), rows=rows)


def compared(mine, of_one, tokens):
    # two feeds of one prompt, as ``handed_on`` returns them: whether everything ``mine`` holds is the bytes of ``of_one``, and the sentence
    layers = sum(tie_out.bytes_equal(a, b) for a, b in zip(mine["standing"], of_one["standing"]))
    rows = sum(tie_out.bytes_equal(a, b) for a, b in zip(mine["rows"], of_one["rows"]))
    last = tie_out.bytes_equal(mine["last"], of_one["last"])
    alike = layers == len(of_one["standing"]) and rows == len(of_one["rows"]) == len(mine["rows"]) and last
    text_ = (
        f"{{layers}} of {{len(of_one['standing'])}} layers stand on the bytes the passes leave on a state of one token per sequence; the ids and "
        f"the logits behind {{rows}} of {{len(of_one['rows'])}} parts are those bytes; the last final-norm row and the ids behind it "
        f"{{'are' if last else 'ARE NOT'}}; "
        f"position {{mine['position']}} and {{of_one['position']}}"
    )
    return alike and mine["position"] == of_one["position"] == tokens, text_


model = QwenDense.reduced()
text = model_samples.TextIO.synthetic(model.geometry.vocab)
generator = torch.Generator().manual_seed(0)
prompts = [torch.randint(0, model.geometry.vocab, (tokens,), generator=generator, dtype=torch.int32) for tokens in PROMPTS]
common = dict(sequences=1, stack=STACK, device=DEVICE, capacity=max(PROMPTS) + max(COUNTS) + 2, prefill="prompt-pass", pass_rows=PASS_ROWS)
# a session of one token per sequence and, on its load, one with a seeded drafter for every count of draft tokens: a state of that
# count and one tokens per sequence, whose prompt passes run on token 0
plain = model_samples.Session(model, text, **common)
several = {{
    count: model_samples.Session(model, text, share=plain, draft_tokens=count, drafter=QwenDenseDrafter.seeded(model), **common) for count in COUNTS
}}
# the control arm: a second session of one token per sequence on the same load.  It is to ``plain`` what every session of ``several`` is
# -- another session, on a state of its own -- but for the tokens per sequence of that state and the drafter such a state comes with
control = model_samples.Session(model, text, share=plain, **common)
try:
    say(plain.plan_table([control, *several.values()]))
except NotImplementedError as error:
    say(f"[state] SKIP {{error}}")
    raise SystemExit(0)
say(f"[state] {{model_samples.check_environment().header()}}")
plain.load()
control.load()
for session in several.values():
    session.load()
passed = True
for prompt in prompts:
    tokens = int(prompt.numel())
    of_one = handed_on(plain, prompt)
    sizes = sorted(set(size for _, size in of_one["parts"] if size > 1))
    kernels = sorted(set(label for size in sizes for label, _, band in rows_of(plain.pass_plan(size)) if band != "same"))
    held = tie_out.pass_checks(plain, [prompt])
    say(held.text())
    of_sizes = " and ".join(str(size) for size in sizes)
    text_ = f"{{held.judged}} lines gated; passes of {{of_sizes}} tokens; kernel rows of their plans: {{', '.join(kernels) or 'none'}}"
    passed = hold(f"pass check, a state of 1 token per sequence, {{tokens}} prompt tokens", held.ok, text_) and passed
    # the control arm: the same prompt on the second session of one token per sequence, and a second time on the first.  No kernel row of
    # a pass is known not to repeat its bytes, so both are held on everything the lines ``bytes`` below compare
    repeats = True
    for name, session in (("a second session", control), ("a second feed of the first session", plain)):
        equal, text_ = compared(handed_on(session, prompt), of_one, tokens)
        repeats = hold(f"control, {{name}} of 1 token per sequence, {{tokens}} prompt tokens", equal, text_) and repeats
    passed = passed and repeats
    control_ = f"the control, two more feeds of a state of one token per sequence, {{'repeats' if repeats else 'DOES NOT repeat'}} these bytes"
    for count, session in several.items():
        what = f"a state of {{count + 1}} tokens per sequence, {{tokens}} prompt tokens"
        of_several = handed_on(session, prompt)
        same_rows = all(rows_of(session.pass_plan(size)) == rows_of(plain.pass_plan(size)) for size in sizes)
        text_ = f"the passes of {{of_sizes}} tokens run on the rows they run on for a state of one token per sequence"
        passed = hold(f"plans, {{what}}", same_rows and of_several["parts"] == of_one["parts"], text_) and passed
        equal, text_ = compared(of_several, of_one, tokens)
        passed = hold(f"bytes, {{what}}", equal, f"{{text_}}; {{control_}}") and passed
        held = tie_out.pass_checks(session, [prompt])
        say(held.text())
        passed = hold(f"pass check, {{what}}", held.ok, f"{{held.judged}} lines gated") and passed
for line in NOT_HELD:
    say(f"[state] did not hold: {{line}}")
say("[state] PASS" if passed else "[state] FAIL")
raise SystemExit(0 if passed else 1)
"""

STATE_COUNTS, STATE_PROMPTS = (1, 3, 5), (26, 200)  # the draft tokens of the three states; the seeded prompt's length, and three full passes of 64 and one of 8


@pytest.mark.L0
def test_a_prompt_pass_on_token_0_of_a_state_of_several_tokens_leaves_the_bytes_of_a_state_of_one():
    """The prompt passes of the sample's stack on a state of several tokens per sequence, in a fresh interpreter: a session of one
    token per sequence and, on its load, a session with a seeded drafter at 1, at 3 and at 5 draft tokens -- states of
    2, 4 and 6 tokens per sequence, whose passes run on token 0.  Each feeds the same two prompts from a fresh state:
    26 tokens in one pass, and 200 tokens in passes of 64, 64, 64 and 8.

    Every block of a pass is handed the same operands in both states -- the same shapes, strides, dtypes and values;
    what differs is the size of the pool behind the view of the recurrent state and the stride of the history view,
    which no entry is handed as one block (``test/python/misc/test_model_samples_prompt_draft_checks.py`` holds this on
    stand-ins).  So equal bytes are expected by construction -- the same kernel on the same rows with the same launch
    shape -- and that is what this cell holds on the device: the plans of the passes are the same rows; what every
    layer stands on behind the prompt, the ids and the logits behind every part and the last final-norm row are the
    bytes the passes leave on the state of one token per sequence; and the pass check of every state holds its
    passes against decode steps of the reference stack, every kernel row of a pass in its band at every call.  On
    the classes of ``PASS_ROW_CLASSES`` the plans name the recurrence of a linear-attention layer and the gated attention
    block among the kernel rows.

    The control arm feeds the state of one token per sequence twice more: each prompt on a second session of one token
    per sequence on the same load, and a second time on the first session.  Both must leave the bytes of the first
    feed -- every tensor the comparison of the states reads; no kernel row of a pass is known not to repeat its
    bytes, so none is left out.  Every line ``bytes`` says what the control found: one that fails beside a control
    that holds is an effect of the state of several tokens or of the drafter such a state comes with; beside a
    control that fails, the passes do not repeat their bytes -- from session to session, or from feed to feed --
    and the line says nothing about the state."""
    _needs_the_library()
    key = "model sample qwen_dense prompt passes on a state of several tokens per sequence, stack native"
    fields = dict(stack="native", device="cuda:0", counts=STATE_COUNTS, prompts=STATE_PROMPTS, pass_rows=64)
    out = _program(
        STATE_PROGRAM, "[state]", key, "run of prompt passes on states of several tokens per sequence", "RAN native stack (kernels not observed: ", **fields
    )
    print(out)  # the run's lines, in the test's captured output
    lines = out.splitlines()
    held = []
    for tokens, sizes in zip(STATE_PROMPTS, ("26", "8 and 64")):
        (of_one,) = [line for line in lines if line.startswith(f"[state] pass check, a state of 1 token per sequence, {tokens} prompt tokens: ")]
        assert of_one.endswith("    PASS") and f"; passes of {sizes} tokens; kernel rows of their plans: " in of_one, of_one
        kernels = of_one.split("kernel rows of their plans: ", 1)[1].rsplit("    ", 1)[0]
        if tuple(torch.cuda.get_device_capability()) in PASS_ROW_CLASSES:  # the classes the kernel rows of a pass serve: what this cell is for
            assert PASS_KERNEL_BLOCK in kernels.split(", ") and "attention.prompt" in kernels.split(", "), of_one
        for name in ("a second session", "a second feed of the first session"):  # the control arm: two more feeds of the state of one token per sequence
            (line,) = [line for line in lines if line.startswith(f"[state] control, {name} of 1 token per sequence, {tokens} prompt tokens: ")]
            assert line.endswith("    PASS"), line
            held.append(f"control, {name} of 1 token per sequence, {tokens} prompt tokens: PASS")
        for count in STATE_COUNTS:
            what = f"a state of {count + 1} tokens per sequence, {tokens} prompt tokens"
            for name in ("plans", "bytes", "pass check"):
                (line,) = [line for line in lines if line.startswith(f"[state] {name}, {what}: ")]
                assert line.endswith("    PASS"), line
                assert name != "bytes" or "; the control, two more feeds of a state of one token per sequence, repeats these bytes" in line, line
                held.append(f"{name}, {what}: PASS")
        held.append(f"kernel rows of the passes of {tokens} prompt tokens: {kernels}")
    judged = [line for line in lines if line.startswith("  blocks of a pass  ")]
    checks = len(STATE_PROMPTS) * (1 + len(STATE_COUNTS))
    assert all(line.endswith("    PASS") for line in judged) and len(judged) in (
        0,
        checks,
    ), "every pass check judges the kernel rows of its passes, or none has one"
    assert len(judged) == checks or tuple(torch.cuda.get_device_capability()) not in PASS_ROW_CLASSES, judged
    frost_routing.measured(key + ": the three states against the state of one token", "; ".join(held))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_class_lists_of_the_pass_cells_are_the_classes_the_kernel_rows_of_a_pass_name(sample):
    """On which classes the GPU cells of the prompt passes hold the kernel rows of a pass, without a GPU: on stated
    device facts.  Two cells read a class list of their module where they run: the cell of the passes on a state of
    several tokens per sequence reads ``PASS_ROW_CLASSES`` of this module, the cell of a pass against smaller passes
    reads ``BLOCK_CLASSES`` of its own.  Neither list is read from a row, and no cell on a GPU can tell that one is
    short: on a class a list leaves out, its cell passes without asking one kernel row of the plans it prints.  Held
    here: every kernel row of a pass names the same classes, the family's ``PASS_KERNEL_CLASSES`` -- but the first row
    of the linear-attention layer, which names one of them and has the row below it on the others; both lists are
    those classes and no other; and by the plan of a pass of the sample's stack those are the classes -- of 10.x and
    of 12.x -- on which the recurrence and the gated attention block, the two blocks the cells ask by name, are on a
    kernel row."""
    from model_samples import blocks  # on the path while the fixture holds the program
    from model_samples.qwen_dense import QwenDense, configs

    from linear_attention.frost import test_model_sample_qwen_dense_prompt_rows as against_smaller_passes

    table, passes = configs.PROMPT_PROVIDERS, QwenDense().pass_model()
    classes = [(major, minor) for major in (8, 9, 10, 12) for minor in range(10)]
    on_one_class = table[PASS_KERNEL_BLOCK][0]  # the first row of the linear-attention layer: the row below it serves the layer on the other classes
    kernel_rows = [row for rows in table.values() for row in rows if row.band != "same" and row is not on_one_class]
    named = tuple(cc for cc in classes if all(row.serves_class(cc) for row in kernel_rows))
    assert named == tuple(cc for cc in classes if any(row.serves_class(cc) for row in kernel_rows)), "every kernel row of a pass names the same classes"
    assert [cc for cc in classes if on_one_class.serves_class(cc)] == [(10, 0)] and (10, 0) in named, "but that one, which names one of them"
    assert [f"cc{major}.{minor}" for major, minor in named] == list(configs.PASS_KERNEL_CLASSES)
    assert PASS_ROW_CLASSES == named, "the list of the cell of the passes on a state of several tokens: the classes the rows name"
    assert against_smaller_passes.BLOCK_CLASSES == named, "the list of the cell of a pass against smaller passes: the classes the rows name"

    def on_kernel_rows(cc):  # the two blocks the cells ask by name, in a pass of one page of one sequence on the sample's stack
        rows = blocks.plan(table, passes.regimes, blocks.DeviceFacts(cc), 1, 64, "native", model=passes).rows
        return [rows[block].band != "same" for block in (PASS_KERNEL_BLOCK, "attention.prompt")]

    assert all(on_kernel_rows(cc) == [cc in PASS_ROW_CLASSES] * 2 for cc in classes if cc[0] >= 10)


@pytest.mark.L0
def test_a_run_with_draft_tokens_on_route_prompt_pass_on_the_reference_stack_leaves_the_bytes_of_decode_steps():
    """``--prompt-route prompt-pass --draft-tokens 5 --stack reference`` on the device, in a fresh interpreter: the seeded prompt in
    one prompt pass with ONE call of the drafter behind it, then steps of speculative decoding.  Every block is a
    reference chain, so every comparison of the run is exact: against decode steps of the same tokens behind the
    same passes; the pass check, the passes against decode steps; and the draft check -- what the pass and the
    drafter's call behind it leave is, byte for byte and id for id, what decode steps each behind one pass of the
    drafter leave: the model's state, the last rows, the first new token, the drafter's cache behind the prompt with
    the zeros from the last prompt position on, the windows, the greedy ids, the kept counts and the drafter's
    proposals of every step, and the drafter's cache at the end.  The run ends in ``RAN reference stack``: it
    checks no provider, and those comparisons are what its last line stands on."""
    if not torch.cuda.is_available():  # decided here, before a child is started
        pytest.skip("needs a CUDA GPU")
    code, lines, verdict = _routed_draft_run(["--stack", "reference"], "reference")
    assert code == 0 and verdict == "[02] RAN reference stack (no provider checked)", "\n".join(lines[-60:])
    assert not any(line.endswith("    FAIL") for line in lines), "\n".join(lines[-60:])
    held = _routed_draft_asserts(lines, "reference", on_kernels=False)
    frost_routing.measured("model sample qwen_dense run --prompt-route prompt-pass --draft-tokens 5 --stack reference: the three comparisons", _reported(held))


@pytest.mark.L0
@pytest.mark.parametrize("capture", [True, False], ids=["the verify step recorded where the class records it", "every step launched from Python"])
def test_a_run_with_draft_tokens_on_route_prompt_pass_holds_its_passes_and_its_drafter_call_in_its_own_verdict(capture):
    """``--prompt-route prompt-pass --draft-tokens 5`` on the sample's stack, in a fresh interpreter, where the library the stack
    calls is installed: the seeded prompt in one prompt pass -- on reference chains but for the kernel rows this GPU
    has -- with ONE call of the drafter behind it, on reference chains, then steps of speculative decoding on the
    kernels of the stack.  The run holds itself in its own last line: against decode steps of the same tokens behind
    the same passes -- the prompt, the record, the drafter's cache and the drafter's proposals gated --; by the checks
    of every run behind the prompt; by the pass check, every kernel row of the pass in its band; and by the draft
    check, whose integer lines are gated and whose other lines -- the proposals and the kept counts among them --
    are reported and never gated on this stack.  It ends in ``[02] PASS`` or, without the profiler's records, in its
    ``RAN`` line.  The same run with ``--no-capture`` launches every step from Python: a failure of the first form
    alone is then one of the recorded step, not of the route."""
    _needs_the_library()
    arguments = [] if capture else ["--no-capture"]
    code, lines, verdict = _routed_draft_run(arguments, "native")
    assert code == 0 and (verdict == "[02] PASS" or verdict.startswith("[02] RAN native stack (kernels not observed: ")), "\n".join(lines[-60:])
    assert not any(line.endswith("    FAIL") for line in lines), "\n".join(lines[-60:])
    held = _routed_draft_asserts(lines, "native", on_kernels=True)
    recorded = [line for line in lines if line.startswith("[02] verify step recorded: ")]
    assert capture or not recorded, "a run with --no-capture records no step"
    frost_routing.measured(_job_key([*ROUTED, *DRAFT, *arguments]) + ": the three comparisons", f"verify step recorded: {bool(recorded)}; {_reported(held)}")


DRAFT_DEFECT_PROGRAM = """
import faulthandler, runpy, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
sys.path.insert(0, {models!r})
from model_samples import Session


def not_called(self, normed, ids, position, tokens):
    # the session makes no call of its drafter behind a prompt pass: the prompt's positions but the last are not written to its cache
    return None


Session._write = not_called
sys.argv = [{script!r}, *{arguments!r}]
runpy.run_path({script!r}, run_name="__main__")
"""


@pytest.mark.L0
def test_a_run_whose_drafter_is_not_called_behind_a_pass_fails_its_verdict_on_the_native_stack():
    """A wrong loop under the program, on the device: the session makes no call of its drafter behind a prompt pass, so the
    drafter's cache holds none of the prompt's positions but the last.  The run's last line is ``[02] FAIL`` with exit
    code 1, and what fails is named: the drafter's cache and the drafter's proposals in the comparison with decode
    steps of the same tokens -- which writes the drafter's passes out a second time at the launch shapes of the route,
    and is gated on every stack.  The lines of the draft check that hold the same cache and the same proposals
    against decode steps are gated on reference chains alone: on this stack they are reported, and fail nothing.
    The model's side holds: the pass check passes every line."""
    import cudnn

    _needs_the_library()
    arguments = [*ROUTED, *DRAFT]
    program = DRAFT_DEFECT_PROGRAM.format(
        deadline=CHILD_SECONDS - 60,
        package_root=str(Path(cudnn.__file__).resolve().parent.parent),
        cudnn_file=cudnn.__file__,
        models=str(MODELS),
        script=str(SCRIPT),
        arguments=arguments,
    )
    start = time.perf_counter()
    done = _gpu_program(program)
    lines = done.stderr.splitlines()
    tagged = [line for line in lines if line.startswith("[02] ")]
    verdict = tagged[-1] if tagged else f"no verdict (exit code {done.returncode})"
    key = "model sample qwen_dense run --prompt-route prompt-pass --draft-tokens 5, no call of the drafter behind a pass"
    frost_routing.measured(key, f"{verdict}; {time.perf_counter() - start:.0f} s")
    if verdict.startswith("[02] SKIP"):
        assert " FAIL" not in done.stderr and "[02] ERROR" not in done.stderr, done.stderr[-6000:]  # a skip never covers a failed check
        pytest.skip(verdict)
    assert done.returncode == 1 and verdict == "[02] FAIL" and done.stdout == "", done.stderr[-8000:]
    failed = [line for line in lines if line.endswith("    FAIL")]
    names = [line[2:26].strip() if line.startswith("  drafter cache, ") else line[2:20].strip() for line in failed]
    assert names[:2] == ["drafter cache", "draft proposals"], failed  # the comparison behind the same passes: gated on every stack
    assert set(names[2:]) <= {"drafter cache, prompt", "draft proposals", "drafter cache, end"}, failed  # the draft check: gated on reference chains
    start = lines.index(f"prompt passes against decode steps (1 sequence, a prompt of {SEEDED_PROMPT} tokens fed as {SEEDED_PROMPT} tokens; 2 layers)")
    assert all(line.endswith("    PASS") for line in lines[start + 1 : start + 8]), "the model's side holds"


PAGED_DRAFT_PROGRAM = """
import faulthandler, sys
faulthandler.dump_traceback_later({deadline}, exit=True)
sys.path.insert(0, {package_root!r})
import cudnn
assert cudnn.__file__ == {cudnn_file!r}, f'the child imported another cudnn: {{cudnn.__file__}}'
import torch
sys.path.insert(0, {models!r})
import model_samples
from model_samples import sampling, tie_out
from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

STACK, DEVICE, TOKENS, DRAFTED, NEW = {stack!r}, {device!r}, {tokens}, {drafted}, {new}


def say(text):
    print(text, file=sys.stderr, flush=True)


def hold(name, held, text):
    say(f"[paged] {{name}}: {{text}}    {{'PASS' if held else 'FAIL'}}")
    return bool(held)


model = QwenDense.reduced()
text = model_samples.TextIO.synthetic(model.geometry.vocab)
vocab = model.geometry.vocab
prompt = torch.randint(0, vocab, (TOKENS,), generator=torch.Generator().manual_seed(0), dtype=torch.int32)
common = dict(sequences=1, stack=STACK, device=DEVICE, capacity=TOKENS + NEW + 2 * DRAFTED + 2, prefill="prompt-pass")
# a plain session, whose tokens behind the prompt the drafted tokens of a step are scheduled from and which the run is compared with, and on
# its load the session with a seeded drafter: both feed the prompt as ONE pass
plain = model_samples.Session(model, text, **common)
session = model_samples.Session(model, text, share=plain, draft_tokens=DRAFTED, drafter=QwenDenseDrafter.seeded(model), **common)
try:
    say(plain.plan_table([session]))
except NotImplementedError as error:
    say(f"[paged] SKIP {{error}}")
    raise SystemExit(0)
say(f"[paged] {{model_samples.check_environment().header()}}")
plain.load()
session.load()
# the tokens a plain run produces behind the prompt, the first new token first
ids = plain.prefill([prompt])
stream = plain.read(ids)
for _ in range(NEW + 2 * DRAFTED):
    ids = plain.step(ids)
    stream += plain.read(ids)
# the loop of a run with draft tokens: the prompt in one pass with the drafter's one call behind it, then steps scheduled to keep 0, 1, ..
produced, scheduled = session.read(session.prefill([prompt])), []
while len(produced) < NEW:
    scheduled.append(len(scheduled) % (DRAFTED + 1))
    force = torch.tensor([tie_out.forced_drafts(stream[len(produced) :], scheduled[-1], DRAFTED, vocab)], dtype=torch.int32, device=session.device)
    ((window, greedy),) = session.read(session.speculate(force))
    kept = sampling.accepted(window, greedy)
    session.accept(kept)
    produced += greedy[: kept + 1]
session.read_tail()
cache, end = session.state.draft, session.state.position
page = getattr(cache, "page", None)
layout = f"a pool of pages of {{page}} positions" if page else "one buffer per sequence"
text_ = (
    f"{{layout}} ({{type(cache).__name__}}); the call behind the pass wrote positions 0 to {{TOKENS - 2}}, "
    f"and the run ended at position {{end}} behind {{len(scheduled)}} steps"
)
passed = hold("the drafter's cache", not page or (TOKENS - 1 > page and end > 2 * page), text_)
fed = session.prompt_record.parts
passed = hold("the parts", fed == [(0, TOKENS)], f"the prompt of {{TOKENS}} tokens was fed as {{fed}}") and passed
session.trace(16)
against = tie_out.speculative_checks(session, plain, scheduled)
say(against.text())
own = tie_out.run_checks(session, prompt_tokens=TOKENS)
say(own.text())
passes = tie_out.pass_checks(session, [prompt])
say(passes.text())
drafts = tie_out.draft_pass_checks(session, [prompt], len(produced), stream=stream)
say(drafts.text())
passed = passed and against.ok and own.ok and passes.ok and drafts.ok
if STACK != "reference" and passed and own.unobserved:
    say(f"[paged] RAN {{STACK}} stack (kernels not observed: {{own.unobserved}})")
else:
    say("[paged] PASS" if passed else "[paged] FAIL")
raise SystemExit(0 if passed else 1)
"""


@pytest.mark.L1
def test_draft_tokens_behind_a_prompt_pass_longer_than_a_page_move_the_drafters_cache_past_its_first_page():
    """The sample's stack, in a fresh interpreter, where the library is installed: a prompt of 100 tokens in ONE prompt pass, so
    the drafter's one call behind it writes 99 positions -- across the first border of the drafter's own pool of pages
    of 64 positions, through the accessors of that cache -- and then 80 new tokens at five draft tokens a step, which
    end at position 184, on the third page.  The library's attention of every pass behind the prompt reads what that
    call wrote.  The run is held as the program holds one: against decode steps of the same tokens behind the same
    pass, the drafter's cache and the drafter's proposals of all 24 steps gated against the passes written out a
    second time at the launch shapes of the route; by the checks of every run; by the pass check; and by the draft
    check, its integer lines gated and its other lines reported on this stack."""
    _needs_the_library()
    key = "model sample qwen_dense draft tokens behind a prompt pass of 100 tokens and 80 new tokens, stack native"
    fields = dict(stack="native", device="cuda:0", tokens=100, drafted=5, new=80)
    out = _program(
        PAGED_DRAFT_PROGRAM,
        "[paged]",
        key,
        "run with draft tokens behind a prompt pass longer than a page",
        "RAN native stack (kernels not observed: ",
        **fields,
    )
    print(out)  # the run's lines, in the test's captured output
    lines = out.splitlines()
    (cache,) = [line for line in lines if line.startswith("[paged] the drafter's cache: ")]
    assert cache.endswith("    PASS") and "the call behind the pass wrote positions 0 to 98, and the run ended at position 184 behind 24 steps" in cache, cache
    assert "a pool of pages of 64 positions (PagedKvCache)" in cache, "the drafter's cache of the sample's stack on compute capability 10.x"
    assert "[paged] the parts: the prompt of 100 tokens was fed as [(0, 100)]    PASS" in lines
    against = next(index for index, line in enumerate(lines) if line.startswith("speculative against decode ("))
    assert " 24 speculative steps behind a prompt of 100 tokens fed as 100 tokens; " in lines[against], lines[against]
    speculative = {line[2:20].strip(): line for line in lines[against + 1 : against + 11]}
    assert tuple(speculative) == SPECULATIVE_LINES, list(speculative)
    assert "100 prompt tokens + the kept ones = 184; the session's own run ended there    PASS" in speculative["position"]
    for name in ("prompt", "recorded", "drafter cache", "draft proposals"):
        assert speculative[name].endswith("    PASS"), speculative[name]
    assert _acceptance_held(speculative["acceptance"]), speculative["acceptance"]
    assert " 24 of 24 steps" in speculative["drafter cache"] and " 24 of 24 steps" in speculative["draft proposals"]
    at = next(index for index, line in enumerate(lines) if line.startswith("draft check ("))
    drafts = {line[2:26].strip(): line for line in lines[at + 2 : at + 15]}
    assert list(drafts) == [*DRAFT_CHECK_LINES, "block calls"], list(drafts)
    assert drafts["parts"].endswith("    PASS") and drafts["position"].endswith("    PASS")
    assert all(drafts[name].endswith("    REPORTED") for name in DRAFT_CHECK_LINES[2:]), [drafts[name] for name in DRAFT_CHECK_LINES[2:]]
    frost_routing.measured(key + ": the comparisons", _reported({"speculative": speculative, "drafts": drafts}))


@pytest.mark.L1
def test_the_performance_mode_with_draft_tokens_on_route_prompt_pass_names_the_route_and_what_fed_the_prompt(tmp_path):
    """``--prompt-route prompt-pass --draft-tokens 5 --perf`` on the reduced seeded model, the sample's stack, in a fresh
    interpreter: every request feeds its prompt in one prompt pass with ONE call of the drafter behind it.  The line
    before the load names the route, the parts and what the drafter does; the screen says that the checked request
    was held with its pass check and its draft check; the line of the time to first token names the route, the parts,
    what serves the blocks of a pass and of the drafter's call, and says that it is no time to first token of record;
    the file holds the same -- the route, the parts, the counts of passes, of decode steps, of passes and of calls of
    the drafter in front of the first token, the blocks of the drafter's call on fallback rows -- and the run's class
    is ``orientation`` with the reason of that call.  No time of it is held against anything."""
    import json

    _needs_the_library()
    report = tmp_path / "report.json"
    arguments = [*PERF_DRAFT[len(DRAFT) :], "--perf-report", str(report)]
    key = _job_key([*ROUTED, *PERF_DRAFT])
    code, lines, verdict = _routed_draft_run(arguments, "native", key=key)
    assert code == 0 and (verdict == "[02] PASS" or verdict.startswith("[02] RAN native stack (kernels not observed: ")), "\n".join(lines[-60:])
    assert not any(line.endswith("    FAIL") for line in lines), "\n".join(lines[-60:])
    tokens = SEEDED_PROMPT
    (banner,) = [line for line in lines if line.startswith("[02] performance mode with 5 draft tokens: one checked request and its checks, ")]
    assert f"; a prompt of {tokens} tokens is fed as {tokens} tokens in front of each (route prompt-pass), {DRAFTER_BEHIND_PASSES}; " in banner, banner
    screen = lines[lines.index("cuDNN Frontend model sample: decode performance report with 5 draft tokens") :]
    screen = screen[: next(index for index, line in enumerate(screen) if line.startswith("[02] "))]
    assert max(len(line) for line in screen) <= 110, max(screen, key=len)
    told = " ".join(" ".join(screen).split())
    assert (
        "the checked request, against decode steps of the same tokens behind the same prompt passes, with its pass check and its draft check, and "
        "against the reference: PASS"
    ) in told
    at = next(index for index, line in enumerate(screen) if line.startswith("time to first token   "))
    under = next(index for index in range(at + 1, len(screen) + 1) if index == len(screen) or not screen[index].startswith(" " * 22))
    said = " ".join(line.strip() for line in screen[at:under])  # the line and what is wrapped under it
    assert f" ms for a {tokens}-token prompt (route prompt-pass: 1 pass, {tokens} tokens, the drafter called once behind every pass; " in said, said
    assert said.endswith("; a reference chain serves 4 blocks of the drafter's call; not a time to first token of record)"), said
    data = json.loads(report.read_text(encoding="utf-8"))
    prompt = data["protocol"]["prompt"]
    assert (prompt["tokens"], prompt["route"], prompt["parts"], prompt["passes"], prompt["decode_steps"]) == (tokens, "prompt-pass", f"{tokens} tokens", 1, 0)
    assert (prompt["drafter_passes"], prompt["drafter_calls"]) == (0, 1), "one part: no pass of the drafter in front of it, one call behind its pass"
    assert prompt["drafter_call_fallbacks"] == ["draft.pre_fc_norm", "draft.projection", "draft.norm_quantize", "draft.attention.prepare"]
    assert not set(prompt["pass_blocks"]["kernels"]) & set(prompt["pass_blocks"]["chains"]), prompt["pass_blocks"]
    assert data["schema"] == "model-sample-performance-draft/2" and data["record"]["class"] == "orientation"
    assert data["record"]["performance_claim_eligible"] is False
    assert "blocks of the drafter's call behind a prompt pass on fallback rows" in data["record"]["reasons"], data["record"]["reasons"]
    first = data["statistics"]["time_to_first_token"]
    assert first["value"] > 0 and "a prompt pass and one call of the drafter behind it" in first["definition"], first
    frost_routing.measured(key + ": the route in the report", f"{said.split(' ms for ', 1)[1]}; record class {data['record']['class']}")
