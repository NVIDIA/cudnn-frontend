# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``Session``: plan, load, prefill, step for a fixed set of sequences.

A session decides everything before it loads anything: ``plan_table()`` resolves the family's provider table for this GPU, the
number of sequences and the stack, and states the memory the run needs -- for this session and for the sessions that will
follow it on its weights, so that nothing can decline once the first of them has loaded.  Only a run that fits then lets its
entries build their kernels on scratch operands (their first use, where an entry asks what it needs of the installed
toolchain): the memory sentence comes before the first allocation on the GPU.  ``load()`` then reads (or draws) and
merges the weights and keeps each in the forms the blocks of these plans read: the stored form of a weight that a block
multiplies on (``Block.stored_weights``; in the layout of that block's provider where it has one of its own:
``Block.stored_layout``), the bf16 copy of a weight that a block reads as one -- so no copy of a weight
that every plan of the run multiplies on its stored format.  A block that would read a form the load did not keep fails
there, by name, before the first step.  ``load()`` then compiles what a provider compiles (a compiled form is launched
once) and runs one warm-up step, each as a timed stage.  The reference session of a run's checks reads bf16 copies; where
the load kept none it gets one per call (``on_demand``).  ``prefill`` feeds the prompts and ``step`` advances every
sequence by one token; the chosen ids stay on the GPU, and the one host read of a step is the caller's (``read``), in the
sample's own loop -- there is no ``generate()`` here.  ``trace`` replays the first steps of the recorded run under the profiler for the report's GPU-side
lines (``timing``); it leaves the run's state and record as they were.  Asked for launch records, the same pass also keeps
what the kernel check needs (``census.Traced``): the sites of a step in wiring order, the log of every block call of the
traced steps and the profiler's record of every launch.  ``trace_request`` is the other form of a traced pass, for a request that is timed and
then traced (``model_samples.perf``): it replays nothing and traces steps of the request that is running, issued by the
caller's own loop body; such a request starts from ``reset(fresh=False, recorded=False)`` -- the state zeroed in place,
nothing recorded.

A session's plan is for one number of tokens per sequence (``tokens``).  At one, its step is the decode step (``prefill``,
``step``).  At more, its step is the verify step of speculative decoding (``verify``): every sequence is fed that many
tokens at once -- the token the run kept last and the tokens drafted behind it -- the recurrent state after each of them
is kept in a slot of its own (``state.TokenSlots``), and the caller says how many of them the run keeps.  The decode step
is a row of another plan: a run that needs both has two sessions on one load (``share=``), planned together.  Two such
sessions share weights, never a state.

A session built with ``draft_tokens=k`` is the one that feeds a prompt and verifies behind it, on ONE state.  It has two
plans: its own, the verify plan of ``k + 1`` tokens per sequence (``plan``), and the decode plan its prompt goes through
(``prefill_plan``).  ``prefill`` runs decode steps on token 0 of the state of ``k + 1`` tokens per sequence
(``state.DecodeState.decode_layers``: the same memory in the layout of one token), so the first verify step reads what the
prompt left and nothing is copied.  ``verify`` then feeds, per sequence, the token the run kept last and the ``k`` tokens
its caller drafted behind it; the caller reads the greedy ids (``read``) and says how many drafted tokens it keeps
(``accept``; ``sampling.accepted`` counts them by the greedy rule).  The method that is called selects the plan of a step,
never the state and never a test at run time.  Without a drafter the drafted tokens are the caller's.

Handed a drafter (``drafter=``; one sequence), such a session runs the whole step of speculative decoding:
``speculate`` is the drafter's ``k`` passes, one verify step and the pair the caller reads -- the window that was
verified and the greedy token after each of its tokens -- in one host read.  The passes read what the step before left
on the state (``state.hidden``, ``state.greedy``, the kept count) and write the drafter's own cache (``state.draft``);
every prompt step but the first begins with one pass of the drafter over the position in front of it, at one row, so
the cache holds the prompt when the first step drafts.  The drafter has a plan of its own, at one row per sequence;
its table stands under the session's two, its load takes the model's embedding table, its memory is in the one
sentence.  ``speculate`` reads nothing on the host: the caller reads the pair and says the count (``accept``).  Launched
from Python the step compares nothing either; as a replay it forms the same count on the device and moves on by it
(below), and the count the caller says is held to the rule on the pair it read.

A session built with ``prefill="prompt-pass"`` feeds its prompt in prompt passes (the family's ``prompt_pass``): a
``prefill`` call is cut into parts (:func:`prompt_chunks`) -- whole chunks of the family's full chunk size, on a grid
of its page -- and a part of two tokens or more is ONE pass over all its tokens, a part of one token a decode step.
A pass has a plan of its own, one per chunk size the session has met (``pass_plan``: the full chunk's is resolved
with the session's and its table stands under the step's; another size is resolved at its first pass), and leaves
the state where that many decode steps leave it, so ``step`` goes on behind it unchanged.  Such a session keeps its
prompt for the checks and the traced pass, which feed it again by the same route: the ids, the parts they were fed
in and one row per part -- the ids of the part's last token, the logits and the ids behind it
(``prompt_record``); its ``record`` then holds the steps behind the prompt alone.  The route serves a plain decode
session and a session with a drafter.  With a drafter every part begins with the drafter's pass over the position in
front of it, at one row -- it reads the row the part before left, so it runs in front of the pass, which writes its
own last row into the same buffer --, a pass hands over the final-norm rows of all its rows, and ONE call of the
drafter behind it writes the drafter's cache at the positions of the part but the last (``drafter.write``); a part of
one token is the decode step of the prompt, on the prompt's decode plan.  That call has a provider table of its own
and, as a pass has, a plan per size (``write_plan``, by the rows of the call: the full chunk's is resolved with the
session's, its table stands under the drafter's and the load makes its first launches at those rows).  It says
which call it is where it is made: at one row and at the rows of a verify step it has the row count of a pass of
the drafter, so its rows do not tell which plan serves it.  The passes, that decode step and the drafter's passes
run on the rows of their tables, as on route ``decode-step``: a row of the drafter's passes is called at the two row
counts of a step and at no other.  The call itself is served on reference chains alone, which is read from its plan
when it is resolved, and a row of it that is none is refused by name: it writes the drafter's cache at the prompt's
positions, and no band is declared for that cache.  The cache is taken in either layout, since that call writes a
pool of pages through the accessors of the cache as it writes one buffer per sequence.  Draft tokens without a
drafter, a session of several tokens per sequence and more sequences than a pass of one page has rows for are
refused by name where the session is built, as is a prompt behind the first step.  (The reference of a run's checks
is the one session with draft tokens and no drafter on the route: it is fed the parts and the windows the run
recorded, ``tie_out.run_checks``.)

A session built with ``capture=True`` records its decode step once as a launch sequence and replays it for every token
(:class:`Recorded`): ``prefill`` and ``step`` then issue one replay where they issue every block's launch from Python, and
Python runs nothing between two tokens but the caller's one host read.  A session with a drafter records two: its verify
step, replayed once per step of ``speculate`` behind the drafter's passes, which stay launched from Python, and the
decode step of its prompt.  Whether a step can be recorded is the plan's data (``recordable``: every block of it says
so, and the step is the plain decode step -- one token per sequence, no draft tokens -- or the verify step of a session
with a drafter, whose kept count the step's own launches form; no copies made per call); a session whose step cannot
be launches from Python and says why (``python_reason``).  The step is recorded at the first replay of a state (``record_step`` brings that forward), on that
state: a recorded launch keeps the addresses of its operands, so the token and the position rows a step reads stand at
fixed addresses (``state.Cursor``) and the step's own last launches write the chosen ids and move the rows on.  A
replayed step returns that ids buffer, so what its caller hands back is what the next lookup reads, however it was
changed in between; any other tensor is copied into the buffer.  Four things an eager step has for free are code
here, in front of every replay: the capacity test, the ids the caller handed over, the cursor at the state's
position, and the state the sequence was recorded on.  The record of a replayed step holds the ids its caller handed
over, and the checks of a run launch the recorded steps again from Python (``tie_out.run_checks``): what a replay
computed is held to that, ids and logits, byte for byte.  Every step with a tap or a call log, the traced pass and
the checks' own passes are launched from Python.

The passes of a drafter are recorded beside the verify step where the drafter's plans say so too
(``Session.draft_recordable``): two sequences, the passes of a step behind a verify step and those of the first step
behind a prompt (:class:`RecordedDraft`).  A step is then two replays and one host read.  The passes read the tensors
of the recorded verify step and write its window, so they are recorded behind it, replayed beside it alone and
released with it; what they read at fixed addresses is handed over by the same one writer, counted
(``Session._hand_over_draft``).  A tap of the drafter's blocks launches the passes from Python, and
``Session.python_calls`` counts the block calls a session launched from Python: what a report states of a step.

The set of sequences is fixed before the first step: a sequence that reaches its end token stays in the batch, so the number of
rows, and with it the kernel path, does not change inside a run.  A session keeps no state between two prompt sets other than
what ``reset`` clears.
"""

from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from . import blocks, census
from .sampling import GREEDY, accepted, kept_on_device, kept_out, without
from .state import Cursor, DecodeState
from .timing import Report, Stages, now, trace_steps

STACKS = ("fe-cublas", "native", "fe-entries", "reference")
REFERENCE = "reference"  # the stack of the plain-PyTorch reference blocks: what the checks of a run compare it with
PREFILL_ROUTES = ("decode-step", "prompt-pass")
PROMPT_PASS = "prompt-pass"  # the route that feeds a prompt in prompt passes; the default feeds it through decode steps
#: how a stored weight is laid out for a block that multiplies on it and names no layout of its provider's own
CHECKPOINT_ORDER = "the checkpoint's row order"
#: the line between the two tables of a session built with ``draft_tokens=``: its verify steps' rows, then its prompt's
PROMPT_ROWS = "the prompt of this session goes through decode steps, one per prompt token, on these rows:"
#: the line above the drafter's table of a session with a drafter (``{calls}``: the block calls of one pass)
DRAFTER_ROWS = (
    "the drafter: {calls} block calls a pass; the first pass of a step behind a verify step runs at S x T rows, every other pass "
    "and every pass over the prompt at S rows; every row of this table serves both row counts of this run"
)
#: ... and of a session with a drafter that feeds its prompt in passes: in the place of the two lines above
PART_ROWS = "a part of one token of the prompt of this session goes through a decode step, on these rows:"
DRAFTER_PASS_ROWS = (
    "the drafter: {calls} block calls a pass; the first pass of a step behind a verify step runs at S x T rows, every other pass and the pass "
    "in front of every part of the prompt at S rows; every row of this table serves both row counts of this run"
)
#: ... and the line under the drafter's table, in front of the table of the drafter's call behind a prompt pass (``{calls}``: its
#: block calls; ``{rows}``: its rows per sequence behind a pass of a full chunk, the call whose table stands under the line -- a
#: session built for fewer positions than a full chunk makes smaller calls only, so the line names the pass and not the session)
DRAFTER_WRITE_ROWS = (
    "behind a prompt pass the drafter is called once, {calls} block calls -- those of a pass up to its cache write --, at the rows of the part "
    "but the last of every sequence: up to {rows:,} a sequence, behind a pass of a full chunk.  That call runs on these rows:"
)
#: the line in front of the table of a prompt pass
PASS_TABLE = (
    "the prompt of this session goes through prompt passes of up to {tokens:,} tokens per sequence, {calls} block calls a pass (a part of one "
    "token is a decode step); it keeps {rows} rows of the prompt's parts for its checks.  A pass runs on these rows:"
)
ONE_SEQUENCE = "a session with a drafter serves one sequence: one request, as the drafter rows are for"
#: what the memory sentence adds for PyTorch's pool to what the checks hold for every sequence beyond the first, as a share of
#: that part: the pool keeps blocks beyond the tensors that are alive, and a run whose pool is capped at the tensors' own
#: figure fails to allocate inside its checks.  The smallest of a tenth, a quarter and four tenths with which capped runs at
#: 256 and at 1,024 sequences both passed (the family README has the runs); an allowance from runs, not a bound
CHECK_POOL = 0.4


#: the steps of a traced pass that a session which replays its step runs once more as replays, behind those launched from Python
REPLAYED_TRACED = 2
#: the block that chooses a token of every row of the model from its logits, its first operand.  A session that keeps the end
#: tokens out of the token choice (``Session(end_tokens_out=True)``) hands it the logits without those ids; the token choice
#: of a drafter is another block and reads its head's logits as they are
TOKEN_CHOICE = "token_choice"
#: why a session's steps are launched from Python where recording was not asked for
NOT_ASKED = "recording the step was not asked for (Session(capture=True))"
#: the draft tokens of a step up to which the verify step of a session with a drafter is recorded: the recorded verify
#: step serves 1 to this many; a session that drafts more launches every step from Python
RECORDED_DRAFTS = 5
#: ... and where the step is neither the plain decode step nor the verify step of a session with a drafter: the kinds of
#: session whose step is not recorded
NOT_PLAIN = {
    "tokens": (
        "a verify step whose kept count is its caller's (Session.verify) is not recorded: a recorded verify step keeps the count of the "
        "greedy rule, which its own launches form"
    ),
    "draft_tokens": (
        "a session that verifies its caller's drafted tokens behind its prompt (no drafter) is not recorded: the count a step keeps is "
        "its caller's, between two steps"
    ),
    "many": (
        f"the verify step of a session with a drafter is recorded at 1 to {RECORDED_DRAFTS} draft tokens, the range the recorded verify step serves; "
        "this session drafts {count}"
    ),
    "on_demand": "the reference session of a run's checks makes a copy of a weight per call, which a recorded launch sequence cannot hold",
    "device": "a launch sequence is recorded on a CUDA device",
}
#: the launches of ``Session._keep`` in front of the cursor's adds: four of the keep rule, the count with the first token, the
#: kept-count row, the kept rows, and the two of the window's token 0 (the row's greedy id, its copy)
VERIFY_TAIL = 9
#: how a line names each kind of recorded step
RECORDED_KINDS = {"decode": "the step", "verify": "the verify step", "prompt": "the prompt's decode step"}
#: ... and the recorded passes of a drafter, by the step they are the passes of: every step behind a verify step, and the
#: first step behind a prompt, whose first pass has one row per sequence
DRAFT_KINDS = {"draft": "the drafter's passes", "draft_first": "the drafter's passes of a first step"}
#: why the passes of a drafter are launched from Python where its plans say they could be recorded: a cache without
#: position rows, and a capacity below the positions the load needs before it records them
DRAFT_PLAIN_CACHE = (
    "the drafter's cache of this session is a plain one -- no block of the drafter's plans asks for a pool of pages -- and a recorded pass "
    "reads the position rows of a pool at fixed addresses"
)
DRAFT_CAPACITY = (
    "the drafter's first pass runs at the rows of a verify step before it is recorded, in a second warm-up step, which needs {need} positions; "
    "this session was built for {capacity}"
)
#: what the one writer outside a recording writes for the recorded passes of a drafter, by name (``Session.handed``)
DRAFT_ROW, DRAFT_FIRST_INPUTS = "drafter rows of one token", "first row and first id"
DRAFT_ROWS, DRAFT_INPUTS = "drafter rows of a verify step", "pass-0 inputs"


class RouteRefused(ValueError):
    """What route ``prompt-pass`` does not serve.  Refused where a session is built and before anything is planned: a family
    without a prompt pass, draft tokens without a drafter (the reference session of a run's checks, ``on_demand=``, is
    served), a session of several tokens per sequence, a count of sequences whose page no longer fits the rows of a
    pass.  Refused where the plans of a session with a drafter are resolved, before anything is loaded: a block of the
    drafter's call behind a prompt pass that is not a reference chain (``Session.resolve``; the call behind a part of
    another size than the full chunk where its plan is resolved, in front of the first launch of its ``prefill``
    call).  A ``ValueError`` of its own type: a caller that names the route in front of the sentence catches this, and
    no other refusal of the constructor."""


def prompt_chunks(position: int, tokens: int, chunk: int, page: int) -> List[tuple]:
    """The parts a ``prefill`` call of ``tokens`` tokens per sequence is fed in on route ``prompt-pass`` from ``position`` on,
    as ``(position, tokens)`` in order.  ``chunk`` is the full chunk, a whole number of pages of ``page`` positions.
    Where ``position`` is not on a page border -- a prompt fed in several calls -- the first part runs to the next
    border, or to the end of the call where that comes first; then full chunks; then one part of what is left.  So
    every border behind the first part is one the same prompt has when it is fed in one call.  A part of one token
    is fed as a decode step, any other as one pass."""
    parts, end = [], position + tokens
    if position % page and tokens:
        first = min(page - position % page, tokens)
        parts.append((position, first))
        position += first
    while position < end:
        size = min(chunk, end - position)
        parts.append((position, size))
        position += size
    return parts


def parts_text(parts: Sequence[tuple]) -> str:
    """The parts of a prompt as a run prints them, in the order they were fed, equal parts side by side as one term:
    ``2 x 1,024 + 3 tokens``, ``64 tokens + 1 decode step``."""
    terms = []  # [tokens of a part, how many such parts in a row]
    for _, tokens in parts:
        if terms and terms[-1][0] == tokens:
            terms[-1][1] += 1
        else:
            terms.append([tokens, 1])
    passes = [f"{count} x {tokens:,}" if count > 1 else f"{tokens:,}" for tokens, count in terms if tokens > 1]
    steps = sum(count for tokens, count in terms if tokens == 1)
    text = [" + ".join(passes) + " tokens"] if passes else []
    return " + ".join(text + ([f"{steps} decode step{'s' if steps > 1 else ''}"] if steps else []))


def fed_counts(parts: Sequence[tuple]) -> Tuple[int, int]:
    """``(prompt passes, decode steps)`` that feed a prompt of these parts: a part of two tokens or more is one pass, a part
    of one token one decode step."""
    passes = sum(1 for _, tokens in parts if tokens > 1)
    return passes, len(parts) - passes


def fed_text(passes: int, steps: int) -> str:
    """How many prompt passes and how many decode steps fed a prompt (``fed_counts``): ``1 pass``, ``8 passes``, ``2 passes
    and 1 decode step``.  What a first-token line says in front of the parts, so that a row of a chart tells a prompt
    fed in one pass from the same prompt fed in eight."""
    said = [f"{passes} pass{'es' if passes != 1 else ''}"] if passes else []
    return " and ".join(said + ([f"{steps} decode step{'s' if steps != 1 else ''}"] if steps else []))


def off_reference(plan) -> List[str]:
    """The parts of ``plan`` that are not the reference chain itself, as its table labels them: a row whose band against the
    reference block is not ``same`` -- a kernel, or a library call over a copy of the weights on a fallback row of its
    stack.  A comparison that gates bytes reads this off the plan that ran."""
    return [label for label, _, _, row, _ in plan.parts() if row.band != "same"]


def served_by(plan) -> Dict[str, List[str]]:
    """The parts of ``plan`` by what serves them, as its table labels them.  ``kernels``: a row of its own, off the reference
    chain and with no ``fallback`` reason.  ``copies``: a fallback row off the reference chain, a library call over a
    copy of the weights.  ``chains``: a fallback row that is the reference chain itself.  A part in none of the three
    is a plain PyTorch call for which no kernel is planned (the lookup, the token choice).  A sentence about what
    serves a block, and whether a time is a figure of record, read this off the plan that ran.

    ``interim``: the parts among ``kernels`` whose row is an interim row (``ProviderRow.interim``), a fourth list that is
    there only where the plan has such a part -- the lists of every other plan are the three."""
    found: Dict[str, List[str]] = {"kernels": [], "copies": [], "chains": []}
    interim = []
    for label, _, _, row, _ in plan.parts():
        if row.band != "same":
            found["copies" if row.fallback else "kernels"].append(label)
            interim += [label] if row.interim and not row.fallback else []
        elif row.fallback:
            found["chains"].append(label)
    return {**found, "interim": interim} if interim else found


def served_by_passes(plans: Dict[int, "blocks.Plan"]) -> Dict[str, List[str]]:
    """``served_by`` of the passes of one prompt as one: ``plans`` maps the tokens per sequence of a pass to the plan it
    ran on.  A part every pass serves alike stands in its list as it is, in table order.  A block with a row for a
    range of row counts can be on a kernel row in a short pass and on its chain in a full chunk: a part the passes do
    not serve alike stands in each of its lists with the passes it is said of behind it (``projection.fp8.in (passes
    of 26 tokens)``), so no list says of one pass what only another ran.  The list of the interim rows is formed the
    same way and is there where a pass has a part on one."""
    served = {tokens: served_by(plan) for tokens, plan in plans.items()}
    found: Dict[str, List[str]] = {"kernels": [], "copies": [], "chains": [], "interim": []}
    for label in dict.fromkeys(label for plan in plans.values() for label, _, _, _, _ in plan.parts()):
        for kind, labels in found.items():
            sizes = [f"{tokens:,}" for tokens in plans if label in served[tokens].get(kind, ())]
            if sizes:
                labels.append(label if len(sizes) == len(plans) else f"{label} (passes of {' and '.join(sizes)} tokens)")
    return {kind: labels for kind, labels in found.items() if labels or kind != "interim"}


def pass_blocks_text(blocks: Dict[str, List[str]]) -> str:
    """What serves the blocks of a prompt pass, as a run says it beside a first-token time.  ``blocks``: the blocks of a
    pass by what serves them -- of the full chunk before the load (``Session.pass_blocks``), of the passes that fed a
    prompt behind them (``Session.fed_blocks``).  The sentence follows the plan of the pass and is no
    constant: while every block is a reference chain it says so, and that the route has no prefill kernel; from the
    first row that is not, it names block by block what a kernel serves, what a library call over a copy and what
    a reference chain -- and, behind the kernels, which of them are on an interim row."""
    kernels, copies, chains = blocks["kernels"], blocks["copies"], blocks["chains"]
    if not kernels and not copies:
        return "every block of a pass is a reference chain: no prefill kernel"
    said = [f"a kernel serves {', '.join(kernels)}" if kernels else "no kernel serves a block"]
    said += [f"of them on an interim row: {', '.join(pass_interim(blocks))}"] if pass_interim(blocks) else []
    said += [f"a library call over a copy of the weights serves {', '.join(copies)}"] if copies else []
    said += [f"a reference chain serves {', '.join(chains)}"] if chains else []
    return "of a pass " + "; ".join(said)


def pass_fallbacks(blocks: Optional[Dict[str, List[str]]]) -> List[str]:
    """The blocks of a prompt pass on a fallback row -- a library call over a copy, a reference chain -- among ``blocks``
    (``Session.pass_blocks``; ``None``: no pass).  While there is one, a time on route ``prompt-pass`` is no figure
    of record."""
    return [] if not blocks else [*blocks["copies"], *blocks["chains"]]


def pass_interim(blocks: Optional[Dict[str, List[str]]]) -> List[str]:
    """The blocks of a prompt pass on an interim row -- a kernel row that stands in until the block has a kernel written
    for the rows of a pass (``ProviderRow.interim``) -- among ``blocks`` (``None``: no pass).  They are kernel rows and
    stand in ``blocks["kernels"]`` too; while there is one, a time on route ``prompt-pass`` is no figure of record,
    as while a block is on a fallback row (``pass_fallbacks``)."""
    return [] if not blocks else list(blocks.get("interim", ()))


class LaunchGraph:
    """The launches of one pass of a step's Python, recorded on PyTorch's capture stream (``torch.cuda.graph``) and issued
    again as one launch (``replay``).  ``record(body)`` runs ``body`` once with the capture stream current: every launch
    of it lands in the sequence and none runs.  A pass the installation refuses (a host read, a copy from pageable
    host memory, a set-up inside the step) raises what PyTorch raised -- and where the refusal leaves the thread on the
    capture stream, the stream that was current is put back first: nothing computes on a side stream afterwards."""

    @staticmethod
    def serves(device) -> bool:
        """Whether a launch sequence can be recorded on ``device``: a CUDA device."""
        return torch.device(device).type == "cuda"

    def __init__(self, device):
        self.device = device
        try:  # where the build keeps the recorded sequence itself, the CUDA runtime can be asked what it holds (``nodes``)
            self.graph, self.kept = torch.cuda.CUDAGraph(keep_graph=True), True
        except TypeError:
            self.graph, self.kept = torch.cuda.CUDAGraph(), False

    def record(self, body):
        before = torch.cuda.current_stream(self.device)
        try:
            with torch.cuda.graph(self.graph):
                return body()
        except BaseException:
            torch.cuda.set_stream(before)  # the context's exit raised before it put the stream back, or never ran
            raise

    def instantiate(self) -> None:
        """Make the launchable form of the recorded sequence, now.  A build that keeps the sequence itself (``kept``) makes
        that form at the first replay otherwise, inside whatever that replay is part of; any other build has made it
        where the recording ended."""
        if self.kept:
            self.graph.instantiate()

    def replay(self) -> None:
        self.graph.replay()

    def reset(self) -> None:
        """Release the sequence and the memory it kept, now: a sequence left to the collector can be destroyed inside a
        later recording, which that invalidates."""
        self.graph.reset()

    def nodes(self) -> Optional[list]:
        """``(kind, kernel name)`` of every node of the recorded sequence as the CUDA runtime states it -- kind ``"kernel"``,
        ``"copy"``, ``"fill"`` or the runtime's own word -- or ``None`` where this installation does not state it (a
        PyTorch that keeps no sequence to ask, or no binding of the runtime's reader)."""
        if not self.kept:
            return None
        try:
            from cuda.bindings import driver, runtime

            def checked(result):
                if int(result[0]) != 0:
                    raise RuntimeError(f"the CUDA runtime declined: {result[0]!r}")
                return result[1:] if len(result) > 2 else result[1]

            raw = self.graph.raw_cuda_graph()
            _, count = checked(runtime.cudaGraphGetNodes(raw, numNodes=0))
            handles, count = checked(runtime.cudaGraphGetNodes(raw, numNodes=count))
            kinds = {
                runtime.cudaGraphNodeType.cudaGraphNodeTypeKernel: "kernel",
                runtime.cudaGraphNodeType.cudaGraphNodeTypeMemcpy: "copy",
                runtime.cudaGraphNodeType.cudaGraphNodeTypeMemset: "fill",
            }
            found = []
            for index in range(count):
                kind = checked(runtime.cudaGraphNodeGetType(handles[index]))
                name = ""
                if kinds.get(kind) == "kernel":
                    error, parameters = driver.cuGraphKernelNodeGetParams(driver.CUgraphNode(init_value=int(handles[index])))
                    if int(error) == 0 and int(parameters.func):
                        error, symbol = driver.cuFuncGetName(driver.CUfunction(init_value=int(parameters.func)))
                        if int(error) == 0:
                            name = symbol.decode() if isinstance(symbol, bytes) else str(symbol)
                found.append((kinds.get(kind, getattr(kind, "name", str(kind)).replace("cudaGraphNodeType", "").lower()), name))
            return found
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            return None


class Recorded:
    """One decode step of a session recorded as a launch sequence, with what its replays read and write at fixed
    addresses: the cursor of the state it was recorded on (the ids buffer the lookup reads, the position rows), and the
    tensors the recorded pass returned -- the chosen ids, the logits, the final-norm rows -- which every replay writes
    again where the pass allocated them.  ``calls``: the block calls of the step; ``launches``: what the sequence holds,
    as the CUDA runtime states it and held against the plan (``census.recorded_launches``), or ``None`` where the
    installation does not state it; ``seconds`` and ``pool_bytes``: what recording took, and what PyTorch reserved
    for the sequence's own pool, in which the working memory of one step stays for as long as the sequence lives;
    ``only``: what the plan's rows state that the sequence holds and the step launched from Python does not
    (``census.recording_only``), as ``(what, launches)``.

    The ids buffer is also what a replayed step hands back to its caller (``Session.step``): the sequence's own last
    copy has written the chosen ids into it, and handed back it is read as it then is.  The chosen ids as the token
    choice left them (``next_ids``) stay the sequence's own: the state and the record read those."""

    def __init__(
        self,
        graph,
        state: DecodeState,
        cursor: Cursor,
        next_ids,
        logits,
        hidden,
        calls: int,
        launches=None,
        seconds=0.0,
        pool_bytes=0,
        planned=0,
        only=(),
        kind: str = "decode",
        tail=(),
    ):
        self.graph, self.state, self.cursor = graph, state, cursor
        #: which step this is: ``"decode"``, the plain decode step; ``"verify"``, the verify step of a session with a
        #: drafter (the window is the cursor's ids buffer; the step's own last launches write the pair, form the kept
        #: count and move the kept-count row, the window's token 0 and the position rows by it); ``"prompt"``, the decode
        #: step of such a session's prompt, on token 0 of its state
        self.kind = kind
        self.tail = tuple(tail)  # (copies, updates) behind the token choice, as the session that recorded the step states them
        self.next_ids, self.logits, self.hidden = next_ids, logits, hidden
        self.calls, self.launches, self.seconds, self.pool_bytes = calls, launches, seconds, pool_bytes
        self.planned = planned  # the launches of the step's blocks on exact rows, as the plan has them
        self.only = tuple(only)  # (what, launches) of what only a recording holds, as the plan's rows state it
        self.replays = 0
        #: whether a replay was the last to write the ids buffer for this session -- the step's own copy of the ids it
        #: chose -- and nothing has been fed since: what the tail of a request is read on (``Session.read_tail``)
        self.chosen = False

    def feed(self, ids: torch.Tensor) -> None:
        """The ids the next replay's lookup reads are the ids its caller hands over: one copy into the ids buffer --
        unless the caller hands over that buffer itself, the tensor a replayed step returns.  The lookup then reads
        what the buffer holds, whatever has written it since: no copy, and nothing to compare."""
        if ids is not self.cursor.ids:
            self.cursor.ids.copy_(ids)
        self.chosen = False

    def replay(self, state: DecodeState) -> bool:
        """One replay on ``state``, which stands where the step is to run.  A sequence writes the memory of the state it was
        recorded on: another state is a ``ValueError`` and launches nothing.  The cursor is held to the state's
        position by its host integer and set from the tables where the two differ -- behind steps launched from
        Python, a reset in place, a restored snapshot.  Returns whether it was set.

        A verify step moves its rows on by the count it kept, which the host does not know behind the replay: the
        cursor's account is then no position (``-1``) until the session is told the count (``Session.accept``), and the
        window's token 0 is the kept token only from then on (``chosen``)."""
        if state is not self.state:
            raise ValueError(
                "a recorded step is replayed on the state it was recorded on: this session's state is another one, and a replay would write the first"
            )
        wrote = self.cursor.position != state.position
        if wrote:
            self.cursor.set(state.position)
        self.graph.replay()
        verify = self.kind == "verify"
        self.cursor.position = -1 if verify else state.position + 1  # the sequence's own last launches moved the rows on
        self.replays += 1
        self.chosen = not verify
        return wrote

    def text(self) -> str:
        """What the recorded step holds, for the line a run prints behind its load.  Where the installation states the
        sequence (``launches``) the count is the CUDA runtime's, with what of it was held to the plan kernel by kernel;
        where it does not, the count is worded as the plan's: ``planned`` launches of its blocks.  What the plan's rows
        state that only a recording holds (``only``) is named with its count in either form: launches of the recorded
        step that the same step launched from Python does not have."""
        tail = f"{self.cursor.launches()} position updates"
        only = sum(launches for _, launches in self.only)
        named = f"{only} that only a recording holds ({', '.join(dict.fromkeys(what for what, _ in self.only))})" if only else ""
        if self.kind != "decode":
            return self._text(named)
        if self.launches is None:
            return (
                f"step recorded: by the plan {self.planned} launches of its blocks{' and ' + named if named else ''}, then the token choice, "
                f"1 copy of the chosen ids and {tail} (this installation does not state what the recorded sequence holds); replayed once per token"
            )
        held = self.launches
        return (
            f"step recorded: {held['launches']} launches, as the CUDA runtime states the recorded sequence -- {held['held']} of the plan's block "
            f"launches held kernel by kernel, the lookup, {named + ', ' if named else ''}{held['token_choice']} of the token choice, "
            f"{held['copies']} copy of the chosen ids and {tail} -- replayed once per token"
        )

    def _text(self, named: str) -> str:
        """``text`` of a step of a session with a drafter: the verify step, or the decode step of its prompt."""
        copies, updates = self.tail
        if self.kind == "verify":
            what, per = "verify step recorded", "replayed once per step"
            behind = f"{copies} copies of the pair the host reads and {updates} launches that form the kept count and move the step on by it"
        else:
            what, per = "prompt step recorded", "replayed once per prompt token"
            behind = f"{copies} copy of the chosen ids and {updates} position updates"
        if self.launches is None:
            return (
                f"{what}: by the plan {self.planned} launches of its blocks{' and ' + named if named else ''}, then the token choice, "
                f"{behind} (this installation does not state what the recorded sequence holds); {per}"
            )
        held = self.launches
        return (
            f"{what}: {held['launches']} launches, as the CUDA runtime states the recorded sequence -- {held['held']} of the plan's block "
            f"launches held kernel by kernel, the lookup, {named + ', ' if named else ''}{held['token_choice']} of the token choice, {behind} -- {per}"
        )

    def release(self) -> None:
        self.graph.reset()


class RecordedDraft:
    """The drafter's passes of ONE step of speculative decoding recorded as a launch sequence: every pass of the step, the
    row select between the first and the second, the moves of the drafter's cursors, the stack of the proposals and
    their copy into the window of the verify step.  One replay stands where a step launched from Python makes
    ``passes`` x the block calls of a pass.

    ``kind``: ``"draft"``, the passes of a step behind a verify step -- the first at that step's rows, on the final-norm
    rows and the chosen ids the recorded verify step left at their fixed addresses (``verify.hidden``,
    ``verify.next_ids``), then the row of the kept token by ``state.kept_index``, and the later passes at one row per
    sequence --; ``"draft_first"``, the passes of the first step behind a prompt, all at one row per sequence, the first
    on the two buffers of the state (``DecodeState.first_hidden``, ``first_ids``).  ``wide`` and ``row``: the cursors
    of the drafter's cache the passes stand on (``wide`` is ``None`` for a first step).  ``verify``: the recorded
    verify step this sequence was recorded against -- it reads that step's tensors and writes its window, so it is
    replayed beside that one alone and released with it.

    ``proposals`` ``[sequences, passes]`` int32, ``rows`` (the final-norm rows of every pass) and ``logits`` (what the
    token choice of every pass was handed) are the tensors the recorded pass returned: every replay writes them again
    where the pass allocated them, and holding them keeps a later launch of the sequence from using their memory.
    ``calls``: the block calls of the passes; ``called``: the blocks they called; ``launches``: what the sequence holds
    as the CUDA runtime states it, held against the drafter's plans (``census.recorded_launches``), or ``None``;
    ``tail``: ``(selects, moves)``, the launches of the sequence beside its blocks' -- the row select, the stack and
    the window copy, and the adds and selects that move the cursors."""

    def __init__(self, graph, state, verify, kind, wide, row, out, passes, calls, called, launches=None, seconds=0.0, pool_bytes=0, planned=0, tail=()):
        self.graph, self.state, self.verify, self.kind, self.wide, self.row = graph, state, verify, kind, wide, row
        self.passes = passes
        self.proposals, self.rows, self.logits = out[0], tuple(out[1 : 1 + passes]), tuple(out[1 + passes : 1 + 2 * passes])
        self.calls, self.called, self.launches, self.seconds, self.pool_bytes = calls, frozenset(called), launches, seconds, pool_bytes
        self.planned, self.tail = planned, tuple(tail)
        self.replays = 0

    def replay(self, state: DecodeState, verify: Optional["Recorded"]) -> None:
        """One replay.  The sequence writes the drafter's cache of the state it was recorded on, reads the tensors of the
        verify step it was recorded against and writes that step's window: another state or another recorded verify
        step -- one that was released -- is a ``ValueError`` and launches nothing."""
        if state is not self.state:
            raise ValueError(
                "the recorded passes of a drafter are replayed on the state they were recorded on: this session's state is another one, "
                "and a replay would write the first"
            )
        if verify is not self.verify:
            raise ValueError(
                "the recorded passes of a drafter read the tensors of the recorded verify step they were recorded against and write its window: "
                "this session's recorded verify step is another one, and a replay would read memory that step no longer holds"
            )
        self.graph.replay()
        self.replays += 1

    def text(self) -> str:
        """What the sequence holds, for the line a run prints behind its load."""
        selects, moves = self.tail
        first = self.kind == "draft_first"
        what = "drafter's passes of a first step recorded" if first else "drafter's passes recorded"
        per = "replayed once per request, in front of its first verify step" if first else "replayed once per step, in front of the verify step"
        shape = f"{self.passes} pass{'es' if self.passes != 1 else ''} of {self.calls // self.passes} block calls"
        behind = (
            f"{selects} of the loop's own (" + ("" if first else "the row of the kept token, ") + "the proposals side by side, their copy into the window) "
            f"and {moves} position updates"
        )
        if self.launches is None:
            return (
                f"{what} ({shape}): by the plan {self.planned} launches of its blocks on kernel rows, then PyTorch's own for the other blocks, {behind} "
                f"(this installation does not state what the recorded sequence holds); {per}"
            )
        held = self.launches
        return (
            f"{what} ({shape}): {held['launches']} launches, as the CUDA runtime states the recorded sequence -- {held['held']} of the plan's block "
            f"launches held kernel by kernel, {held['lookup']} of its lookups, {held['own']} of PyTorch's own for the other blocks, {behind} -- {per}"
        )

    def release(self) -> None:
        self.graph.reset()


class StopRule:
    """When a sequence ends: at one of the end tokens or after ``max_new_tokens``.  ``force_tokens`` makes exactly that many
    new tokens (the protocol of a timed run), and no end token is among them: while a count is forced the end tokens are
    kept out of the token choice (``end_tokens_out``, which the program hands the sessions of such a run:
    ``Session(end_tokens_out=)``), so a forced token is the largest logit of the other ids and nothing is decoded past an
    end token.  Where no count is forced the choice is among every id and an end token ends the sequence."""

    def __init__(self, eos_ids: Sequence[int], max_new_tokens: int = 256, force_tokens: Optional[int] = None):
        if max_new_tokens < 1 or (force_tokens is not None and force_tokens < 1):
            raise ValueError("a stop rule needs at least one new token")
        self.eos_ids = frozenset(int(i) for i in eos_ids)
        self.max_new_tokens, self.force_tokens = max_new_tokens, force_tokens

    @property
    def limit(self) -> int:
        return self.force_tokens if self.force_tokens is not None else self.max_new_tokens

    @property
    def end_tokens_out(self) -> bool:
        """Whether a run under this rule keeps the end tokens out of its token choice: while a count is forced, and never
        else."""
        return self.force_tokens is not None

    def ends(self, token: int) -> bool:
        return self.force_tokens is None and int(token) in self.eos_ids


class Record:
    """The ids fed to, the logits of and the ids chosen by the first steps of a run, kept on the GPU for the checks: one
    row per row of a step (sequences x tokens per sequence).  ``accepted`` is the host's own list of how many tokens
    behind the first each of those steps kept (0 for a decode step).  ``proposals`` (a session with a drafter:
    ``drafted`` = (sequences, drafted tokens)) holds per step the drafter's own proposals, whatever the step verified."""

    def __init__(self, steps: int, rows: int, vocab: int, device, drafted: Optional[tuple] = None):
        self.proposals = None if drafted is None else torch.zeros((steps, *drafted), dtype=torch.int32, device=device)
        self.inputs = torch.zeros((steps, rows), dtype=torch.int32, device=device)
        self.outputs = torch.zeros((steps, rows), dtype=torch.int32, device=device)
        self.logits = torch.zeros((steps, rows, vocab), dtype=torch.bfloat16, device=device)
        self.accepted: List[int] = []
        self.count = 0
        #: of EVERY verify step of the run, recorded or not, what ``accepted`` holds of the recorded ones -- the drafted tokens
        #: it kept --, and how many steps verified drafted tokens of the caller's in the place of a drafter's
        #: (``Session.speculate(force=)``): the report's acceptance lines
        self.accepted_all: List[int] = []
        self.forced = 0
        #: the ids of a whole prompt ``[sequences, tokens]``, kept by a session that replays its prompt in front of its steps
        self.prompt: Optional[torch.Tensor] = None
        #: of a prompt that was fed in prompt passes: the parts it was fed in, ``(position, tokens)`` in order, on the host.
        #: The record then has one row per part: the ids of the part's last token, the logits and the ids behind it
        self.parts: List[tuple] = []
        #: ... and the tokens per sequence of every ``prefill`` call it came in: the parts follow from them (``prompt_chunks``)
        self.calls: List[int] = []

    def add(self, ids: torch.Tensor, logits: torch.Tensor, next_ids: torch.Tensor, accept: int = 0, proposals: Optional[torch.Tensor] = None) -> None:
        if self.count < self.inputs.shape[0]:
            if proposals is not None:
                self.proposals[self.count].copy_(proposals)
            self.inputs[self.count].copy_(ids)
            self.outputs[self.count].copy_(next_ids)
            self.logits[self.count].copy_(logits)
            self.accepted.append(accept)
        self.count += 1


class Session:
    def __init__(
        self,
        model,
        text,
        sequences: int = 1,
        sampling=GREEDY,
        stack: str = "fe-cublas",
        prefill: str = "decode-step",
        device="cuda:0",
        overrides: Optional[dict] = None,
        reference_precision: str = "fp64",
        capacity: int = 256,
        checkpoint=None,
        seed: int = 0,
        merge_rule: str = "largest_scale",
        share: Optional["Session"] = None,
        record_steps: Optional[int] = None,
        check_kernels: bool = False,
        on_demand=None,
        tokens: int = 1,
        draft_tokens: Optional[int] = None,
        drafter=None,
        max_model_len: Optional[int] = None,
        capture: bool = False,
        pass_rows: Optional[int] = None,
        end_tokens_out: Optional[bool] = None,
    ):
        """``capacity`` is the number of positions (prompt + new tokens) a sequence may reach.  ``checkpoint`` defaults to the
        model's seeded weights.  ``share`` reuses another session's loaded weights (the reference session of the tie-out).
        ``record_steps`` bounds the steps whose ids and logits are kept on the GPU for the checks (default: every step).
        ``check_kernels`` says that the run will check its kernels: what that needs of a provider is then part of the plan
        (a decline is a SKIP before the load), and the traced pass keeps its launch records.  A stack whose rows are kernels
        on the stored formats (the family's ``checked_stacks``) always checks its kernels.
        ``on_demand`` (``weights.OnDemand``) is for the reference session of a run's checks, which runs on the weights of the
        session it checks: where that load kept a weight on its stored format alone, the blocks of this session get a bf16
        copy of it made for the one call and dropped after it, and the object counts what that cost.  It is refused for
        any other session (``ValueError``): a copy made per call is a cast and two synchronisations in front of a block,
        which no step of a run that is timed, traced or checked may carry.
        ``tokens`` is the number of tokens a step of this session feeds per sequence: 1 for the decode step; more for the
        verify step (``verify``), whose rows are sequences x tokens and whose plan is resolved for that pair.
        ``draft_tokens`` builds the session that feeds its prompt through decode steps and then runs verify steps behind
        it on the same state: the number of drafted tokens a step verifies behind the token it kept last, so a step
        feeds ``draft_tokens + 1`` tokens per sequence (``tokens`` is then that number and is left out here).  The
        drafted tokens are the caller's -- or, with ``drafter`` (the checkpoint's drafter, or the seeded model's:
        ``QwenDenseDrafter``), the drafter's: the session then runs its passes (``speculate``).  A drafter needs
        ``draft_tokens`` and serves one sequence.  It drafts for this session's weights and widths: a checkpoint's
        drafter is refused where the session that loads was handed none (its weights are seeded), one of another
        model's widths by the first width that differs -- each a ``ValueError`` here, before anything is planned.
        ``max_model_len`` is the positions a sequence of the run may reach at most, its context length: a constant of
        the run, which every block of the session's plans is handed in its options, and
        the state where a block reads the page table and the lengths of a paged cache (``attended_tables``).  Left
        out it is ``capacity``; below ``capacity`` it is a ``ValueError``: no step of the session writes a position past
        it.
        ``capture`` asks for the decode step to be recorded once as a launch sequence and replayed for every token
        (``prefill``, ``step``).  It is recorded where the plan says it can be (``recordable``); a session whose step
        cannot be, or whose recording the installation declines, launches every step from Python as a session without
        the flag does, and says why (``python_reason``).  Under replay the tensor ``prefill`` and ``step`` return is
        the session's ids buffer: the next step reads the ids it is fed from it and writes the next ids into it.
        ``pass_rows``, on route ``prompt-pass`` alone: the rows of a pass at most for this session, a whole number from one
        page of the attention cache to the family's (which it is where the word is left out).  A smaller number feeds
        the prompt in smaller passes by the same rule -- for a GPU that does not hold the working memory of a full
        pass, and for a check that holds a pass of one size against passes of another (``tie_out.pass_size_checks``).
        ``end_tokens_out``: the model's token choice of this session takes no end token of ``text``, in every step and
        pass.  The logits that choice reads hold ``-inf`` in the columns of the end tokens (``sampling.without``: one
        launch of PyTorch's own in front of the choice, the session's and no block's); the logits a step returns and
        records are the head's, untouched.  A drafter's proposals are not touched: its token choice reads its head's
        logits as they are, so a proposal may be an end token, which the model's choice never equals and no step keeps.
        It is what a run that forces its count of new tokens asks for (``StopRule.end_tokens_out``): its tokens then
        hold no end token.  Left out, a session on shared weights (``share=``) takes it from the session it shares
        with -- the reference session of a run's checks chooses as that run does -- and any other session chooses
        among every id, with no launch more.

        On a session with a drafter ``capture`` records two launch sequences: the verify step, replayed once per step of
        ``speculate`` behind the drafter's passes -- which are launched from Python, block call by block call --, and the
        decode step of its prompt on token 0 of its state, replayed once per prompt token behind the drafter's pass
        over the position in front, launched from Python as well.  The recorded verify step forms the count it keeps
        with its own launches and moves on by it; the host reads the pair (``read``) and says the same count
        (``accept``).  Under replay ``speculate`` returns the pair buffer of the state, which the next step writes."""
        if sampling is not GREEDY:
            raise ValueError("this stack chooses tokens greedily; pass sampling=GREEDY")
        if on_demand is not None and (share is None or stack != REFERENCE):
            raise ValueError(
                f"on_demand is for the reference session of a run's checks (stack {REFERENCE}, on the weights of the session it checks: share=); "
                f"a session of stack {stack}{'' if share is None else ' on shared weights'} reads the forms its load kept and never dequantises a weight per call"
            )
        if prefill not in PREFILL_ROUTES:
            raise ValueError(f"prefill route must be one of {PREFILL_ROUTES}; got {prefill!r}")
        if pass_rows is not None and prefill != PROMPT_PASS:
            raise ValueError(
                f"pass_rows is the rows of a prompt pass at most: it comes with route {PROMPT_PASS}; got pass_rows={pass_rows!r} on route {prefill}"
            )
        if sequences < 1:
            raise ValueError(f"a session needs at least one sequence; got {sequences}")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise ValueError(f"a session's step feeds at least one token per sequence; got tokens={tokens!r}")
        if max_model_len is not None:
            if isinstance(max_model_len, bool) or not isinstance(max_model_len, int) or max_model_len < 1:
                raise ValueError(f"max_model_len is the positions a sequence of the run may reach at most: a whole number from 1; got {max_model_len!r}")
            if max_model_len < int(capacity):
                raise ValueError(
                    "max_model_len is the positions a sequence of the run may reach at most, and this session is built for "
                    f"capacity={int(capacity)} positions per sequence; got max_model_len={max_model_len}"
                )
        if draft_tokens is not None:
            if isinstance(draft_tokens, bool) or not isinstance(draft_tokens, int) or draft_tokens < 1:
                raise ValueError(
                    "draft_tokens is the number of drafted tokens a step verifies behind the token it kept last: a whole number from 1; "
                    f"got {draft_tokens!r}"
                )
            if tokens != 1:
                raise ValueError(
                    "a session is built with tokens= (verify steps from a zero state) or with draft_tokens= (a prompt through decode steps, "
                    "then verify steps of draft_tokens + 1 tokens per sequence), not with both"
                )
            tokens = draft_tokens + 1
        if drafter is not None and draft_tokens is None:
            raise ValueError("a drafter drafts the tokens a session's verify steps check: drafter= needs draft_tokens=, the number it drafts a step")
        if drafter is not None and sequences != 1:
            raise ValueError(f"{ONE_SEQUENCE}; got sequences={sequences}")
        if drafter is not None:  # ... and it drafts for the weights and the widths this session's steps run on: said here, before any plan
            loaded = checkpoint if share is None else share._weights_owner().checkpoint  # of the session that loads: None draws seeded weights
            if getattr(drafter, "keys", None) and (loaded is None or getattr(loaded, "synthetic_weights", False)):
                raise ValueError(
                    "the drafter was described from a checkpoint and the weights of this session are seeded: hand the session that loads "
                    "that checkpoint (checkpoint=), or build the drafter of the seeded model"
                )
            ours, theirs = vars(model.geometry), vars(drafter.geometry)
            width = next((name for name in ours if name != "layer_kinds" and theirs.get(name) != ours[name]), None)
            if width is not None:
                raise ValueError(
                    f"the drafter was described for a model of other widths than this session's: its {width} is {theirs.get(width)!r}, "
                    f"the model's {ours[width]!r}"
                )
        passes = None  # the prompt pass of the model as a plan sees it, for a session that feeds its prompt in passes
        if prefill == PROMPT_PASS:  # what the route does not serve, said here: before anything is planned
            if getattr(model, "pass_model", None) is None:
                raise RouteRefused(
                    f"route {PROMPT_PASS} feeds a prompt in prompt passes, which this family of models does not have; route decode-step feeds any prompt"
                )
            if draft_tokens is not None and drafter is None and on_demand is None:  # (the reference of a run's checks replays that run's parts)
                raise RouteRefused(
                    f"route {PROMPT_PASS} feeds the prompt of a session with draft tokens where the session has a drafter (drafter=), whose cache "
                    "one call of the drafter writes behind every pass; a session whose caller drafts feeds its prompt on route decode-step"
                )
            if tokens != 1 and draft_tokens is None:
                raise RouteRefused(
                    f"route {PROMPT_PASS} feeds the prompt of a session of decode steps; a session of {tokens} tokens per sequence feeds no prompt "
                    "(its steps are verify steps)"
                )
            passes = model.pass_model(pass_rows)
            if not passes.chunk(int(sequences)):
                most = passes.max_rows // passes.page  # sequences: each gets a page of a pass at least
                raise RouteRefused(
                    f"route {PROMPT_PASS} feeds a prompt in whole pages of {passes.page} positions, at {passes.max_rows:,} rows a pass at most: it serves "
                    f"{'1 sequence' if most == 1 else f'1 to {most} sequences'}; got sequences={sequences} (route decode-step feeds any number)"
                )
        self.model, self.text, self.sequences, self.stack, self.prefill_route = model, text, int(sequences), stack, prefill
        self.pass_model = passes
        self.pass_rows = passes.max_rows if passes is not None else 0  # of a pass of this session at most: the family's, or what it was built with
        self.pass_chunk = passes.chunk(self.sequences) if passes is not None else 0  # the tokens per sequence of a full chunk
        self.pass_plans: dict = {}  # tokens per sequence of a chunk -> the plan of a pass of that size, for every size met
        self._reference_passes: dict = {}  # ... -> the plan of such a pass on the reference stack, for the sizes a check asked for
        self.tokens = tokens  # per sequence, of a step of this session's plan
        self.draft_tokens = draft_tokens  # of a session that feeds its prompt through decode steps and verifies behind it; else None
        self.drafter = drafter  # what drafts those tokens; None: the caller does
        self.draft_plan: Optional[blocks.Plan] = None  # the drafter's plan, at one row per sequence
        # ... and at the rows of a verify step, for the body of the first pass behind one; None: the one plan serves every pass
        self.draft_first_plan: Optional[blocks.Plan] = None
        self.draft_tap = None  # tie_out's hook for the block calls of the drafter's passes, as ``tap`` is for a step's
        #: the blocks of the drafter's plan that a pass of this session called behind its load -- in its requests and in what
        #: replays them, not in the warm-up step of the load: what a run may say ran, where its plan holds what was selected
        self.draft_called: set = set()
        self._draft_rows = int(sequences)  # the rows of the draft call that is running
        #: of a session with a drafter on route ``prompt-pass``: the drafter's call behind a pass as a plan resolves it, and the
        #: plans of that call by its rows per sequence -- the tokens of a part but the last --, one for every size met
        self.write_model = drafter.write_model() if passes is not None and drafter is not None else None
        self.write_plans: dict = {}
        self._written: Optional[blocks.Plan] = None  # the plan of that call while it runs: the call names itself to ``_draft_call``
        self.draft_weights = None
        self.device = torch.device(device)
        self.overrides, self.reference_precision, self.capacity = dict(overrides or {}), reference_precision, int(capacity)
        self.max_model_len = self.capacity if max_model_len is None else max_model_len  # of the run: what a kernel that is told a maximum length is told
        self.checkpoint, self.seed, self.merge_rule, self._share = checkpoint, seed, merge_rule, share
        #: whether the model's token choice of this session takes no end token: told, or as the session whose weights it runs on
        self.end_tokens_out = bool(share.end_tokens_out if end_tokens_out is None and share is not None else end_tokens_out)
        #: of such a session, made by its load: what ``sampling.without`` reads beside the logits of the model's token choice;
        #: None: that choice reads its logits as they are
        self.kept_out: Optional[tuple] = None
        self.record_steps = self.capacity if record_steps is None else max(1, min(int(record_steps), self.capacity))
        self.check_kernels = bool(check_kernels) or stack in getattr(model, "checked_stacks", ())
        self.on_demand = on_demand  # the maker of the bf16 copies this session's blocks read and its weights do not hold
        self.traced: Optional[census.Traced] = None  # of the last traced pass that kept its launch records
        self._call_log: Optional[list] = None  # the block calls of the traced step that is running
        # the stage clock synchronises the session's device and is handed the device, never the session: a closure over the
        # session would close a reference cycle, and a session in a cycle is released when Python next collects cycles, not
        # when its last holder lets go -- the reference session of a run's checks would outlive them with its state and record
        device = self.device
        self.stages = Stages(sync=lambda: torch.cuda.synchronize(device) if device.type == "cuda" else None)
        self.plan: Optional[blocks.Plan] = None
        self.prefill_plan: Optional[blocks.Plan] = None  # the decode plan of the prompt of a session built with draft_tokens=
        self.weights = None
        self.state: Optional[DecodeState] = None
        self.record: Optional[Record] = None
        self.prompt_record: Optional[Record] = None  # the prompt's decode steps of a session built with draft_tokens=
        self.tap = None  # tie_out's hook: tap(block name, layer, block, operands) -> the block's result
        self._followers: tuple = ()  # the sessions that will run on this one's weights, as ``plan_table`` was told
        self._report = self._new_report()
        self._calls = 0
        self._prefill_start = 0.0
        self.capture = bool(capture)  # whether the step is to be recorded and replayed
        self.recorded: Optional[Recorded] = None  # the recorded step of the session's present state, once it has one
        #: of a session with a drafter: the recorded decode step of its prompt, on the same state (``recorded`` is its verify step)
        self.recorded_prompt: Optional[Recorded] = None
        #: why the steps of this session are launched from Python; "" while they are replayed, or will be at the first replay
        self.python_reason = "" if self.capture else NOT_ASKED
        #: ... and the decode steps of the prompt of a session with a drafter
        self.prompt_reason = self.python_reason
        #: of a session with a drafter: the recorded passes of a step behind a verify step and of the first step behind a
        #: prompt, on the same state and against ``recorded``, with which they are released
        self.recorded_draft: Optional[RecordedDraft] = None
        self.recorded_draft_first: Optional[RecordedDraft] = None
        #: ... and why the drafter's passes are launched from Python; "" while they are replayed, or will be
        self.draft_reason = self.python_reason
        #: the block calls this session launched from Python since its last reset: of its steps, of the drafter's passes and
        #: of its prompt passes, a replay counting none.  A caller reads it at two moments of a request and holds the difference
        self.python_calls = 0
        self._drafted: Optional[RecordedDraft] = None  # what the last step replayed for its passes; None: launched from Python
        #: what the one writer outside a recording wrote in front of the replays of the present request, in order:
        #: ``(kind of step, its index in the request, which buffer)`` (``_hand_over``); a reset empties it
        self.handed: List[tuple] = []
        #: the pairs the host read of the replayed verify steps of the present request (``read``), in order, for its checks:
        #: none of a request whose steps keep nothing for the checks (``reset(recorded=False)``)
        self.pairs_read: List[list] = []
        #: of ``read_tail`` behind a request whose verify steps were replays: what it held, by name
        self.tail_parts: Optional[dict] = None
        self._replayed_open = False  # the verify step that waits for its count was a replay
        self._pair_read: Optional[list] = None  # ... and the pair the host read of it
        #: of a request that was replayed, read behind it (``read_tail``): whether the ids buffer held the ids the last
        #: replay chose, whether the position rows stood where the request left the state, and that position
        self.tail: Optional[tuple] = None
        self.pool_bytes: List[int] = []  # of every recording of this session: what PyTorch reserved for the sequence's own pool
        self.pool_of: Dict[str, int] = {}  # ... and the largest of them by the kind of step recorded: it outlives the recording
        self._running: Optional[blocks.Plan] = None  # the plan of the step that is running, and its rows
        #: the hook of a checked prompt pass: ``pass_tap(name, layer, block, operands)`` then makes every block call of a pass
        #: and returns what the pass goes on with (``tie_out.PassTap``).  None: the block is called as it is
        self.pass_tap = None
        #: the hook of a check that writes the drafter's passes out a second time: ``rows_tap(position, tokens, rows)`` is handed,
        #: by every prompt pass of a session with a drafter, the final-norm rows the pass hands over to the drafter's call behind it
        self.rows_tap = None
        self._rows = self.sequences * self.tokens
        self._open = False  # a verify step has run and has not been told how many of its tokens are kept

    # ------------------------------------------------------------------ plan
    def resolve(self) -> blocks.Plan:
        """The plan of this session's step.  A session built with ``draft_tokens=`` resolves two: the verify plan (returned,
        ``plan``) and the decode plan of its prompt (``prefill_plan``), with the same overrides -- an override selects its
        row in both, and a key whose rows do not serve one of the two kinds of step declines there by that row's
        sentence.  The decode plan is told the tokens per sequence of the state its steps run on (``state_tokens``).  A
        session with a drafter on route ``prompt-pass`` resolves, with the pass of a full chunk, the plan of the
        drafter's call behind that pass (``write_plans``), which no override selects a row of.  Of such a session
        both plans of a full chunk are kept once the route holds (``_route_held``): a session whose route is
        refused holds no plan of a pass and none of the call, and every later lookup of one is that refusal again."""
        if self.plan is None:
            self.plan = self._resolve(self.tokens)
        if self.draft_tokens is not None and self.prefill_plan is None:
            self.prefill_plan = self._resolve(1, state_tokens=self.tokens)
        if self.drafter is not None and self.draft_plan is None:  # with the session's overrides that name a block of the drafter's table
            own = self._overrides(drafter=True)
            self.draft_plan = self._resolve(1, self.drafter, own)
            if self.tokens > 1:  # the body of the first pass behind a verify step runs at that step's rows
                self.draft_first_plan = self._resolve(self.tokens, self.drafter, own)
                self.draft_plan = self._one_row(self.draft_plan, self.draft_first_plan, own)
                self._one_table(self.draft_plan, self.draft_first_plan)
        passed = None  # the full chunk's: printed, and a decline of it comes here
        if self.pass_model is not None and self.pass_chunk not in self.pass_plans:
            passed = self._resolve(self.pass_chunk, self.pass_model, self._overrides(of_pass=True))
        written = None  # ... and the drafter's call behind it, at its rows but the last
        if self.write_model is not None and self.pass_chunk - 1 not in self.write_plans:
            written = self._resolve(self.pass_chunk - 1, self.write_model, {})
        if self.pass_model is not None and self.drafter is not None:
            self._route_held(written)  # both are kept behind the route's check of the call's plan, never in front
        if passed is not None:
            self.pass_plans[self.pass_chunk] = passed
        if written is not None:
            self.write_plans[self.pass_chunk - 1] = written
        return self.plan

    def _route_held(self, written: Optional[blocks.Plan] = None) -> None:
        """What route ``prompt-pass`` does not serve of a session with a drafter, read from the plans of the drafter's call
        behind a pass and refused by name (``RouteRefused``): a block of that call that is not the reference chain
        itself -- a row whose band against the reference is not ``same``, whatever the stack is called.  The call
        writes the drafter's cache at the positions of a part, which on route ``decode-step`` the drafter's passes
        write one position at a time, and no band is declared for a drafter's cache: the call's table holds chains
        alone, and a row of it that is none has nothing to be held in.

        The other plans the prompt runs are served on the rows of their tables, as on route ``decode-step``: the
        pass of every part, the decode step of a part of one token, the drafter's passes.  The call names its own
        plan where it is made (``_write``), so a row of the drafter's passes is called in front of a part at one row
        per sequence and in a step at the rows of a step, the two counts its table serves, and at no other.  What a
        kernel row of those plans leaves is judged where the checks of a run judge it -- a block of a pass and of a
        step in the band of its row, the drafter's passes against the drafter's reference plan -- and the
        comparison of the two routes reports its byte lines wherever a block is off its chain
        (``tie_out.drafted_prompt_checks``).  The layout of the drafter's cache is not asked: the call behind a pass
        writes a pool of pages through its accessors, at the rows of a part, as it writes one buffer per sequence.
        The call's plan of a part of another size is asked where it is resolved (``write_plan``).  ``written``: the plan
        of the call behind a full chunk where ``resolve`` has just resolved it and does not hold it yet: asked with the
        plans of the call the session holds, and kept by ``resolve`` -- as the pass's plan of the full chunk is --
        only where nothing here refused."""
        for rows, plan in (*([(self.pass_chunk - 1, written)] if written is not None else []), *self.write_plans.items()):
            self._on_chains(plan, self._write_name(rows))

    @staticmethod
    def _write_name(rows: int) -> str:
        """The drafter's call behind a prompt pass, of ``rows`` rows per sequence, as a refusal names it: by the tokens of the pass."""
        return f"the drafter's call behind a prompt pass of {rows + 1:,} tokens per sequence"

    @staticmethod
    def _on_chains(plan: blocks.Plan, whose: str) -> None:
        """``plan`` -- of ``whose``, the drafter's call behind a prompt pass of some size -- is reference chains alone: a
        ``RouteRefused`` names the first block of it that is not, with the row that serves it."""
        off = [(label, row.key) for label, _, _, row, _ in plan.parts() if row.band != "same"]
        if off:
            (label, key), more = off[0], f" (and {len(off) - 1} more)" if len(off) > 1 else ""
            raise RouteRefused(
                f"route {PROMPT_PASS} writes the drafter's cache behind a prompt pass on reference chains, and no band is declared for that cache: "
                f"{label} of {whose} is served by {key}{more}, which is none.  The route takes a kernel row of that call once a band is declared "
                "for the cache it writes; until then such a session feeds its prompt on route decode-step"
            )

    def _one_row(self, one: blocks.Plan, first: blocks.Plan, own: dict) -> blocks.Plan:
        """The drafter's plan at one row per sequence, with one row per block whatever the pass: a block whose row there does
        not serve the rows of the first pass behind a verify step (``first``, the plan at ``sequences x tokens`` rows) is
        served in EVERY pass by the row of its stack that does -- the reference chain below a kernel row.  ``own``: the
        session's overrides that name a block of the drafter (``--provider draft.projection=torch_ref.linear``: the chain
        in place of the kernel row), which both plans were resolved with; a row the rows of a pass moved is the stack's
        own choice, not a selected one."""
        moved = {name: first.rows[name].key for name in one.rows if first.rows[name] != one.rows[name]}
        if not moved:
            return one
        plan = self._resolve(1, self.drafter, {**own, **moved})
        plan.overridden = tuple(own)
        return plan

    def _overrides(self, drafter: bool = False, of_pass: bool = False) -> dict:
        """The session's overrides that name a block of its drafter's table (``drafter``), those that name a block only a
        prompt pass has (``of_pass``), or all the others: the first select rows of the drafter's plan, the second rows
        of the plans of this session's passes, the others rows of the plans of its steps, where a name no table holds
        is refused.  A block that a pass has and a step has not (a layer's whole recurrence, a layer's whole
        attention) is a block of the pass's table alone, so an override that names one selects its row in the passes
        and is no override of the steps; every other override selects no row of a pass.  A session without passes
        has no such block: there the name is unknown.  A session with a drafter refuses a name no table holds here,
        with the blocks of its tables -- the step's, the drafter's and, where it feeds its prompt in passes, those a
        pass alone has: the model's plan would answer a misspelt block of the drafter with the model's blocks alone."""
        table = self.drafter.provider_table if self.drafter is not None else {}
        own = [] if self.pass_model is None else [block for block in self.pass_model.provider_table if block not in self.model.provider_table]
        known = (table, self.model.provider_table, own)
        unknown = next((block for block in self.overrides if table and not any(block in blocks_of for blocks_of in known)), None)
        if unknown is not None:
            of_a_pass = f"; blocks of a prompt pass alone: {', '.join(own)}" if own else ""
            raise ValueError(
                f"--provider {unknown}=...: no such block; blocks: {', '.join(self.model.provider_table)}; blocks of the drafter: {', '.join(table)}"
                f"{of_a_pass}"
            )
        if drafter or of_pass:
            named = table if drafter else own
            return {block: key for block, key in self.overrides.items() if block in named}
        return {block: key for block, key in self.overrides.items() if block not in table and block not in own}

    @staticmethod
    def _one_table(one: blocks.Plan, first: blocks.Plan) -> None:
        """The drafter's two plans are the same rows: a ``ValueError`` names the first block that the table serves with one
        row at one row per sequence and with another at the rows of a verify step.  One printed table then says what
        serves every pass."""
        for (label, _, _, row, _), (_, _, _, other, _) in zip(one.parts(), first.parts()):
            if row.key != other.key:
                raise ValueError(
                    f"the drafter's table is wrong: {label} is served by {row.key} at {one.sequences * one.tokens} row(s) and by {other.key} at "
                    f"{first.sequences * first.tokens}, the rows of the first pass behind a verify step; one row serves a block at both row counts"
                )

    def draft_reference_plan(self) -> blocks.Plan:
        """The drafter's plan on the reference stack, at one row per sequence: what the checks of a run compare the blocks
        of its passes with.  (The reference session of those checks has no drafter: it is fed the recorded windows.)"""
        return self._resolve(1, self.drafter, {}, stack=REFERENCE)

    def _draft_kinds(self) -> list:
        """``(plan, tokens per sequence)`` of the drafter's plans: at one row per sequence and, where the session has it, at
        the rows of a verify step.  Empty without a drafter."""
        self.resolve()
        first = [(self.draft_first_plan, self.tokens)] if self.draft_first_plan is not None else []
        return [*first, (self.draft_plan, 1)] if self.draft_plan is not None else []

    def pass_plan(self, tokens: int) -> blocks.Plan:
        """The plan of a prompt pass of ``tokens`` tokens per sequence: one per chunk size this session has met.  The full
        chunk's is resolved with the session's own plan (``resolve``), so its table is printed and its declines come
        before the load; another size -- the last part of a prompt, the first part of a prompt fed in several calls
        -- is resolved at its first pass, where its blocks make their first use: a reference chain compiles nothing
        there, a block on an operation of cuDNN Frontend plans its call for that chunk size.  An override of the
        session that names a block only a pass has selects its row here (``_overrides``); every other override is the
        step's and selects no row of a pass.

        A plan resolved behind the load reads the forms of the weights that load kept, and the load was planned with
        the full chunk's rows.  A block with a row for a range of row counts can have a row at a part's rows that the
        full chunk has not; where that row multiplies on a stored form the load did not keep (``_unkept``: a step's
        override took the block off the row that reads it, so no plan of the load named the form), the part is served
        by the row of the full chunk's plan -- the stack's own choice, not a selected one.  The table's rows are asked
        first (``_unkept_rows``), so no adapter is built for a call the part never makes: one that is built is asked
        for its support, and would answer for the form of a weight the load does not hold.

        A plan of another size than the full chunk's is kept once it has made its first use: one whose first use
        raised is not held, and the next lookup of its size resolves it again and raises again.  The route asks
        nothing of a pass's plan (``_route_held``: it holds the drafter's call behind a pass to chains).  The full
        chunk's is kept by ``resolve`` -- of a session with a drafter, once the route holds for that call -- in
        front of its first use, which the session's table or, without one, its load makes (``_first_used``): a lookup
        of it does not wait for that first use and makes none -- on a session that was not planned yet it hands
        back the plan ``resolve`` has just kept, and builds no second one.

        A plan that is resolved behind the load is handed the static scales of its calls where it is resolved, here
        (``_make_scale_elements``): a pass makes this lookup in front of its first block call, and a traced pass in front
        of its window.  A plan resolved in front of the load is handed them by the load."""
        if tokens not in self.pass_plans:
            self.resolve()  # the full chunk's, where the session was not planned yet
        plan = self.pass_plans.get(tokens)
        if plan is None:
            own = self._overrides(of_pass=True)
            chunk = self.pass_plans[self.pass_chunk]
            moved = {name: chunk.rows[name].key for name in self._unkept_rows(tokens, own)}
            plan = self._resolve(tokens, self.pass_model, {**own, **moved})
            later = {name: chunk.rows[name].key for name in self._unkept(plan)}  # a call site a row hands on: known from the plan alone
            if later:
                moved.update(later)
                plan = self._resolve(tokens, self.pass_model, {**own, **moved})
            if moved:
                plan.overridden = tuple(own)
            plan.first_use()
            if self.weights is not None:  # resolved behind the load: its scale elements here, in front of its first call
                self._make_scale_elements(plan)
            self.pass_plans[tokens] = plan
        return plan

    def write_plan(self, rows: int) -> blocks.Plan:
        """The plan of the drafter's call behind a prompt pass, at ``rows`` rows per sequence -- the tokens of the part but
        the last: one per size this session has met, as a pass has (``pass_plan``).  The call behind a full chunk has
        its plan resolved with the session's own (``resolve``), so its table is printed, a decline of it comes before
        the load and the load makes its first launches at those rows; another size is resolved in front of the first
        launch of the ``prefill`` call that meets it, where its blocks make their first use.  No override selects a
        row of it: an override that names a block of the drafter selects its row in the drafter's passes.  A row
        that is not a reference chain is refused by name (``_route_held``): of the plans the prompt of such a session
        runs, this is the one that is held to chains.  A plan of another size than the full chunk's is kept once it
        has made its first use: one that the route refused, or whose first use raised, is not held, and the next
        lookup of its size resolves it again and raises again.  The full chunk's is kept by ``resolve`` once the route
        holds, in front of its first use, which the session's table or, without one, its load makes
        (``_first_used``): a lookup of it does not wait for that first use.
        A session that makes no such call -- one without a drafter, or on route ``decode-step`` --
        has no plan of it: a ``ValueError`` that names what the session lacks, and nothing is resolved or kept."""
        if self.write_model is None:
            raise ValueError(
                f"the drafter's call behind a prompt pass is made by a session with a drafter on route {PROMPT_PASS}: this session "
                + ("has no drafter" if self.drafter is None else f"feeds its prompt on route {self.prefill_route}")
            )
        if rows not in self.write_plans:
            self.resolve()  # the full chunk's, where the session was not planned yet
        plan = self.write_plans.get(rows)
        if plan is None:
            plan = self._resolve(rows, self.write_model, {})
            self._on_chains(plan, self._write_name(rows))
            plan.first_use()
            self.write_plans[rows] = plan
        return plan

    def _write_kinds(self) -> list:
        """``(plan, rows per sequence)`` of the plans of the drafter's call behind a prompt pass that this session has
        resolved: the full chunk's and, behind the load, those of the parts it met.  Empty on route ``decode-step``
        and without a drafter."""
        self.resolve()
        return [(plan, rows) for rows, plan in self.write_plans.items()]

    def _unkept_rows(self, tokens: int, own: dict) -> tuple:
        """The blocks whose row at a pass of ``tokens`` tokens per sequence is another row than the full chunk's and
        multiplies on the stored format of a weight that this session's load did not keep on it: ``_unkept``, asked of
        the table's rows and of what their adapters say of themselves (``stored_weights``) before a block of the part
        is built.  A block that is built is asked for its support (``Block.check_support``); an entry asked there on
        behalf of a call the part never makes can decline what the load was made with -- a merge rule that keeps one
        scale per weight row -- although the row of the full chunk's plan serves the part.  None before the load: a
        plan resolved there is one the load is planned with, and a decline of its entry is the answer.  None for a
        block an override of the session selects (``own``): that row was asked for.  A row that hands call sites on
        to the next row is asked for the sites it serves; the others are known from the plan (``_unkept``)."""
        kept = getattr(self.weights, "stored", None)
        if kept is None:
            return ()
        from . import providers

        chunk, build = self.pass_plans[self.pass_chunk], providers.factories()
        found = []
        for name, rows in self.pass_model.provider_table.items():
            if name in own:
                continue
            try:
                row = blocks.select_row(name, rows, chunk.facts, self.sequences, tokens, chunk.stack, None, self.pass_model, self.merge_rule)
            except NotImplementedError:  # no row serves the part: its plan says so, in that row's words
                continue
            if row.key == chunk.rows[name].key or not getattr(build[row.key], "stored_weights", False):
                continue
            sites = row.served if row.passed else ("",)
            if any(name not in kept and not (site and blocks.scoped(name, site) in kept) for site in sites):
                found.append(name)
        return tuple(found)

    def _unkept(self, plan: blocks.Plan) -> tuple:
        """The blocks of ``plan`` whose row multiplies on the stored format of a weight that this session's load did not
        keep on it.  None before the load -- a plan resolved there is one the load is planned with -- and none for a
        family whose loader holds one form of every weight."""
        kept = getattr(self.weights, "stored", None)
        if kept is None:
            return ()
        on_stored = ((name, site) for _, name, site, _, block in plan.parts() if getattr(block, "stored_weights", False))
        return tuple(dict.fromkeys(name for name, site in on_stored if name not in kept and not (site and blocks.scoped(name, site) in kept)))

    def pass_table(self) -> str:
        """The line in front of the table of a prompt pass and that table, at this session's full chunk, as ``plan_table`` prints
        them under the table of the step: every block of a pass with the row that serves it.  For a caller that prints
        the table of a later session of a run itself; ``""`` on route ``decode-step``."""
        if self.pass_model is None:
            return ""
        self.resolve()
        line = PASS_TABLE.format(tokens=self.pass_chunk, calls=self.pass_model.calls_per_pass(), rows=self.prompt_record_rows())
        return f"{line}\n{self.pass_plans[self.pass_chunk].table()}"

    def write_table(self) -> str:
        """The line in front of the table of the drafter's call behind a prompt pass and that table, at the rows of the call
        behind a full chunk, as ``plan_table`` prints them under the drafter's table.  For a caller that prints the
        tables of a session with a drafter itself; ``""`` for a session that makes no such call."""
        if self.write_model is None:
            return ""
        self.resolve()
        rows = self.pass_chunk - 1
        return f"{DRAFTER_WRITE_ROWS.format(calls=self.drafter.write_calls(), rows=rows)}\n{self.write_plans[rows].table()}"

    def pass_blocks(self) -> Optional[Dict[str, List[str]]]:
        """The blocks of this session's prompt pass by what serves them, as the table of the pass labels them (``served_by`` on
        the full chunk's plan): ``kernels``, ``copies`` -- a library call over a copy of the weights -- and ``chains``,
        the reference chains -- and ``interim``, the kernels among them on an interim row, where the pass has one.
        ``None`` on route ``decode-step``, which has no pass.  What a run says of a prefill
        kernel before the load is read here, from the plan (``pass_blocks_text``, ``pass_fallbacks``, ``pass_interim``).  It is the full
        chunk's list, as the printed table of a pass is the full chunk's: a part of fewer rows can run another row of
        a block, and what served the passes of a prompt is ``fed_blocks``."""
        if self.pass_model is None:
            return None
        self.resolve()
        return served_by(self.pass_plans[self.pass_chunk])

    def fed_blocks(self, parts: Sequence[tuple]) -> Optional[Dict[str, List[str]]]:
        """The blocks of the prompt passes among ``parts`` by what served them, in the lists of ``pass_blocks``.  ``parts``:
        the parts a prompt was fed in (``prompt_parts``); a part of two tokens or more is one pass, and its blocks are
        read from the plan of THAT pass (``pass_plan`` of its tokens per sequence), never from the full chunk's --
        what a run says of a prompt it fed and timed.  Where the passes of the prompt do not serve a block alike, the
        block stands in each of its lists with its passes behind it (``served_by_passes``).  Parts without a pass -- a
        prompt of one token is a decode step -- have the full chunk's three lists: no pass ran, and the lists say what
        one would run.  They have no ``interim`` list: an interim row is named for the passes that ran on it, and a
        request that ran no pass ran on none, so that row keeps no time of it from being a figure of record
        (``pass_interim``).  ``None`` on route ``decode-step``."""
        if self.pass_model is None:
            return None
        sizes = dict.fromkeys(tokens for _, tokens in parts if tokens > 1)
        if not sizes:
            return {kind: labels for kind, labels in self.pass_blocks().items() if kind != "interim"}
        return served_by_passes({tokens: self.pass_plan(tokens) for tokens in sizes})

    def prompt_parts(self, tokens: int) -> List[tuple]:
        """The parts a prompt of ``tokens`` tokens per sequence is fed in by this session, from position 0 in one ``prefill``
        call (``prompt_chunks`` at the session's full chunk): ``[]`` on route ``decode-step``."""
        if self.pass_model is None:
            return []
        return prompt_chunks(0, int(tokens), self.pass_chunk, self.pass_model.page)

    def step_kernels(self) -> List[str]:
        """The blocks of the decode step that feeds a prompt token of this session -- every prompt token on route
        ``decode-step``, a part of one token on route ``prompt-pass`` -- that are not the reference chain itself, as
        the table of the step labels them (``off_reference``): a kernel, or a library call over a copy of the weights,
        whose kernels round at other points than the chain.  Empty where the step runs reference chains alone,
        whatever the stack is called and whatever was overridden: a comparison that gates bytes asks here what
        ran, and not the name of the stack."""
        self.resolve()
        return off_reference(self.plan if self.prefill_plan is None else self.prefill_plan)

    def reference_pass_plan(self, tokens: int) -> blocks.Plan:
        """The plan of a prompt pass of ``tokens`` tokens per sequence on the reference stack, with no override: every block
        its reference chain.  What a kernel row of this session's own passes is judged against (``tie_out.PassTap``);
        built once per chunk size, and it compiles nothing."""
        if tokens not in self._reference_passes:
            self._reference_passes[tokens] = self._resolve(tokens, self.pass_model, {}, stack=REFERENCE)
        return self._reference_passes[tokens]

    def prompt_record_rows(self) -> int:
        """The rows of the record of a prompt that is fed in passes: the parts a prompt of the run's maximum length has in one
        ``prefill`` call, and one more for a prompt fed in two calls (a later call that needs more is given them in
        front of its first part)."""
        return -(-self.max_model_len // self.pass_chunk) + 1

    def _pass_bytes(self, references: int = 1) -> int:
        """What feeding its prompt in passes adds to the need of a run of this session alone, in bytes; 0 on route
        ``decode-step``.  The family's arithmetic: the record of the prompt's parts (``_pass_record_bytes``), the
        working memory of one pass on reference chains (``_pass_work_bytes``) and, with a drafter, the rows that pass
        hands over (``_pass_rows_bytes``).  The bf16 copies those chains read are counted with the weights: the plan
        of a pass is one of the session's plans (``_plans``)."""
        return self._pass_record_bytes(references) + self._pass_work_bytes() + self._pass_rows_bytes()

    def _pass_record_bytes(self, references: int = 1) -> int:
        """The record of the prompt's parts (``prompt_record_rows`` rows), in bytes; 0 on route ``decode-step``: the session's own,
        and for its checks their copy of it and that of every reference stack they replay; a session of the reference
        stack runs no checks."""
        if self.pass_model is None:
            return 0
        records = 1 if self.stack == REFERENCE else 2 + references
        return records * self.model.prompt_record_bytes(self.sequences, self.prompt_record_rows())

    def _pass_work_bytes(self) -> int:
        """The working memory of the largest pass this session can feed, on reference chains, in bytes; 0 on route
        ``decode-step``: a full chunk, or as many tokens per sequence as the session has positions where those are
        fewer.  A pass frees it when it returns, so the sessions of a run, which feed one after the other, share one."""
        if self.pass_model is None:
            return 0
        return self.model.pass_bytes(self.sequences, min(self.pass_chunk, self.capacity))

    def _pass_rows_bytes(self) -> int:
        """What the largest pass this session can feed hands over for the drafter's call behind it, in bytes: its
        final-norm rows (the family's arithmetic, ``pass_rows_bytes``); 0 on route ``decode-step`` and without a
        drafter, where a pass hands back its last row alone.  The session holds them from the last norm of the pass
        to the end of that call, so they are counted beside the working memory of the pass.  The working memory of
        the call itself is no term of the sentence: the call runs when the pass has returned its own, and each of
        its multiplies is narrower than the widest multiply of a pass, which that allowance is made of."""
        if self.pass_model is None or self.drafter is None:
            return 0
        return self.model.pass_rows_bytes(self.sequences, min(self.pass_chunk, self.capacity))

    def _resolve(self, tokens: int, model=None, overrides: Optional[dict] = None, stack: Optional[str] = None, **more) -> blocks.Plan:
        """A plan of ``model`` (default: the session's model, with the session's overrides of its steps) at ``tokens`` tokens
        per sequence, on ``stack`` (default: the session's own)."""
        model = self.model if model is None else model
        options = {
            "reference_precision": self.reference_precision,
            "device": str(self.device),
            "check_kernels": self.check_kernels,
            "merge_rule": self.merge_rule,
            "max_model_len": self.max_model_len,
            "capacity": self.capacity,  # with the maximum length, the layout of the state a block is handed: its pool and its page table
            **more,
        }
        facts = self.device if self.device.type == "cuda" else blocks.DeviceFacts((0, 0), "cpu")
        return blocks.plan(
            model.provider_table,
            model.regimes,
            facts,
            self.sequences,
            tokens,
            self.stack if stack is None else stack,
            self._overrides(drafter=False) if overrides is None else overrides,
            model=model,
            options=options,
            source=model.table_source,
        )

    def _make_scale_elements(self, plan: blocks.Plan) -> None:
        """The elements of the static scales the blocks of ``plan`` bind as tensors, made from the weights of this
        session's load (``blocks.Plan.make_scale_elements``): for a plan of the session's model, with the scales the
        family states for the calls of a block (``static_scales``).  Called where no block is being called, no pass is
        traced and no launch sequence is recorded: by the load, for every plan the session has by then and in front of
        the first launch of any of them, and by ``pass_plan`` for a plan it resolves behind the load.  A plan with
        such a block of a family that states no scales is a wrong table."""

        def scales(block: str, site: str) -> tuple:
            stated = getattr(self.model, "static_scales", None)
            if stated is None:
                raise ValueError(
                    f"the provider table is wrong: the row of {blocks.scoped(block, site)} binds static scales as elements on the device, and "
                    f"{self.model.name} states no static scales for its calls (static_scales)"
                )
            return stated(self.weights, block, site)

        plan.make_scale_elements(scales)

    def _kinds(self) -> list:
        """``(plan, tokens per sequence)`` of every kind of step this session runs, in the order it runs them: the decode
        steps of its prompt (a session built with ``draft_tokens=``), then its own step."""
        self.resolve()
        passes = [(plan, tokens) for tokens, plan in self.pass_plans.items()]  # the prompt passes of a session of that route, by chunk size
        return [*passes, *([(self.prefill_plan, 1)] if self.prefill_plan is not None else []), (self.plan, self.tokens)]

    def recordable(self) -> str:
        """Whether this session's step can be recorded once as a launch sequence and replayed: ``""``, or why not, in one
        sentence.  Decided before anything is loaded, from what the session is and from its plan's data.  Two steps
        are recorded: the plain decode step -- one token per sequence, no draft tokens --, and the verify step of a
        session with a drafter at 1 to ``RECORDED_DRAFTS`` draft tokens, whose kept count is the greedy rule's and is
        formed by the step's own launches.  A verify step whose count is its caller's is not (``tokens=``, or
        ``draft_tokens=`` without a drafter); nor is a session that makes copies per call, or one off a CUDA device.
        And only where each block of that plan states that a recorded sequence can hold its calls (``Plan.recordable``)."""
        speculative = self.drafter is not None
        kinds = (
            ("draft_tokens", self.draft_tokens is not None and not speculative),
            ("tokens", self.tokens != 1 and not speculative),
            ("many", speculative and self.draft_tokens > RECORDED_DRAFTS),
            ("on_demand", self.on_demand is not None),
            ("device", not LaunchGraph.serves(self.device)),
        )
        for kind, is_one in kinds:
            if is_one:
                return NOT_PLAIN[kind].replace("{count}", str(self.draft_tokens))
        return self.resolve().recordable()

    def prompt_recordable(self) -> str:
        """Whether the decode step of the prompt of a session with a drafter can be recorded: ``""``, or why not.  It is
        recorded with the verify step and under the same conditions (``recordable``), where every block of the prompt's
        plan says a recorded sequence can hold its calls."""
        return self.recordable() or self.prefill_plan.recordable()

    def _plans(self, own: bool = False) -> list:
        """The plans of the run this session's load serves: its own -- its step's and, where it has one, its prompt's --
        and those of the sessions that will run on its weights.  ``own``: this session's alone."""
        self.resolve()
        sessions = (self,) if own else (self, *self._followers)
        return [
            plan
            for session in sessions
            for plan in (session.resolve(), *([session.prefill_plan] if session.prefill_plan is not None else []), *session.pass_plans.values())
        ]

    def _on_stored(self, every: bool, own: bool = False) -> tuple:
        """The weights that a plan of the run -- ``every``: that every plan of the run -- multiplies on the stored format,
        named as a family's loader is asked for them: a block (all of its calls), or ``<block> at <call site>``
        (``blocks.scoped``) for the calls at one site of a block whose calls several rows serve in some plan.  A plan
        that serves the block with one row answers for every site of it.  ``own``: this session's plan alone."""
        plans = self._plans(own)
        readers = {}  # block -> per plan: call site -> whether the block's part there multiplies on the stored format ("": every call)
        for plan in plans:
            reads = {}
            for _, name, site, _, block in plan.parts():
                reads.setdefault(name, {})[site] = bool(getattr(block, "stored_weights", False))
            for name, sites in reads.items():
                readers.setdefault(name, []).append(sites)
        held = all if every else any
        named = []
        # in the order the plans name them: the first plan's blocks on a stored format, then what a later plan adds
        order = dict.fromkeys(name for plan in plans for _, name, _, _, block in plan.parts() if getattr(block, "stored_weights", False))
        for name in order:
            by_plan = readers[name]
            if every and len(by_plan) < len(plans):  # a plan without the block: no statement about every plan
                continue
            sites = tuple(dict.fromkeys(site for sites in by_plan for site in sites if site))  # the call sites some plan tells apart
            at = [site for site in sites or ("",) if held(reads[""] if "" in reads else reads.get(site, False) for reads in by_plan)]
            named += [name] if len(at) == len(sites or ("",)) else [blocks.scoped(name, site) for site in at]
        if not every:  # what a block of a whole layer multiplies on of other blocks' weights (``Block.stored_operands``): kept, beside their copies
            asked = dict.fromkeys(name for plan in plans for _, _, _, _, block in plan.parts() for name in getattr(block, "stored_operands", {}))
            named += [name for name in asked if name not in named and name.split(" at ")[0] not in named]
        return tuple(named)

    def stored_weights(self, own: bool = False) -> tuple:
        """The weights this session's load keeps on their stored format: those of every block that a provider multiplying
        on the stored format serves (``Block.stored_weights``) in this session's plan or in the plan of a session that
        will run on its weights (``plan_table(later)``) -- named by block, or, where such a provider serves the calls at
        some call sites of a block only, as ``<block> at <call site>``.  ``own``: the blocks of this session's plan
        alone -- the weights its own steps read on the stored format."""
        return self._on_stored(every=False, own=own)

    def uncopied_weights(self) -> tuple:
        """The weights this session's load keeps on their stored format ALONE, without a bf16 copy (named as
        ``stored_weights`` names them): a provider multiplying on the stored format serves their calls in this session's
        plan and in the plan of every session that will run on its weights (``plan_table(later)``), so no block of the
        run reads a copy.  The reference blocks of the checks do, and get theirs per call (``on_demand``).

        Where a session of the run feeds its prompt in passes, never a weight that a chain of a pass reads under another
        block's name (the pass model's ``chain_copies``): the chain of an attention layer multiplies on the copies of both
        of its projections, and no plan names that reader under the projections' own blocks -- so the load of such a run
        keeps those copies, whatever serves the projections' calls.  Every other weight follows the plans as above: the
        twin of a kernel row of a pass and the reference decode steps a pass is held to are blocks of the checks, and get
        their copy per call (``tie_out.pass_checks``).  A pass model that does not say which copies its chains read keeps
        the copy of every weight."""
        named = self._on_stored(every=True)
        passes = [session.pass_model for session in (self, *self._followers) if session.pass_model is not None]
        if not passes:
            return named
        if any(getattr(model, "chain_copies", None) is None for model in passes):
            return ()
        read = {block for model in passes for block in model.chain_copies}
        return tuple(name for name in named if name.split(" at ")[0] not in read)

    def stored_layouts(self) -> dict:
        """Block -> the layout its provider multiplies the stored weight on (``Block.stored_layout``), for the blocks of
        ``stored_weights()`` whose provider has one of its own: what the family's loader is handed beside the block names.
        A load keeps ONE stored form of a weight, so two plans of a run that multiply on it in two row orders are a
        ``ValueError``, a wrong table: two providers' own layouts, and as much a provider's own layout in one plan beside
        the checkpoint's row order in another (a block that says ``stored_weights`` and names no layout).  A plan whose
        block reads the bf16 copy is no reader of the stored form and asks for nothing here.

        A block of a whole layer names the layouts of the weights it is handed, by call site (``Block.stored_operands``):
        the answer holds them under those names (``<block> at <call site>``).  The block of that name in another plan
        of the run then multiplies on that layout too, which it can where its kernel names no weight row
        (``Block.any_row_order``); one that multiplies on the checkpoint's row order alone, or on a layout of its own,
        is the same wrong table."""
        layouts, owners = {}, {}
        parts = [part for plan in self._plans() for part in plan.parts()]  # of every call site, for a block whose calls several rows serve
        for _, name, _, _, block in parts:
            if not getattr(block, "stored_weights", False):
                continue
            layout = getattr(block, "stored_layout", None)
            owner = CHECKPOINT_ORDER if layout is None else type(block)  # whose row order this plan multiplies on
            if owners.setdefault(name, owner) is not owner:
                orders = ", ".join(each if isinstance(each, str) else each.__name__ for each in (owners[name], owner))
                raise ValueError(
                    f"the provider table is wrong: two plans of this run multiply on two layouts of the stored weight of {name} ({orders}); a load keeps one"
                )
            if layout is not None:
                layouts.setdefault(name, layout)
        for _, _, _, _, block in parts:  # the layouts a block of a whole layer names for its operands, by call site
            for weight, layout in getattr(block, "stored_operands", {}).items():
                if layout is None:
                    continue
                name, site = weight.split(" at ")
                fixed = [  # the blocks of that name, at that site or at every one, that cannot multiply on another block's row order
                    other
                    for _, other_name, other_site, _, other in parts
                    if other_name == name
                    and other_site in ("", site)
                    and getattr(other, "stored_weights", False)
                    and not getattr(other, "any_row_order", False)
                ]
                if name in layouts or fixed:
                    orders = ", ".join(dict.fromkeys(type(each).__name__ for each in (block, *fixed)))
                    raise ValueError(
                        f"the provider table is wrong: two plans of this run multiply on two layouts of the stored weight of {weight} ({orders}); a load keeps one"
                    )
                layouts.setdefault(weight, layout)
        return layouts

    def cache_page(self, drafter: bool = False) -> Optional[int]:
        """The positions of a page of this session's attention cache, or ``None`` for the plain cache: what the blocks of its
        plans ask for (``Block.cache_page``) -- of its step's plan and, where it has one, of its prompt's.  A session has
        ONE state, so two blocks that name two pages are a ``ValueError``, a wrong table, named with their plans -- as is a
        page that is no whole number of positions from 1; a block that names none reads either layout.  Two sessions on
        one load share weights, never a state: each is built in the layout its own plans ask for.  The drafter's plans
        are not asked for the state's layout: its cache is the drafter's own, and ``drafter`` asks the same question of
        that cache and of the drafter's plans alone -- of its passes and, on route ``prompt-pass``, of its call behind
        a pass, which writes the same cache."""
        asked = {}  # page -> the first block that asks for it, with its plan
        for plan, _ in (*self._draft_kinds(), *self._write_kinds()) if drafter else self._kinds():
            for label, _, _, _, block in plan.parts():
                page = getattr(block, "cache_page", None)
                if page is None:
                    continue
                where = f"{label} in the plan of {plan.sequences} sequence{'s' if plan.sequences > 1 else ''}{plan.tokens_text()}"
                if isinstance(page, bool) or not isinstance(page, int) or page < 1:  # what a state asks of its page, asked here: before a byte is read
                    raise ValueError(
                        f"the provider table is wrong: {where} asks for pages of {page!r} positions; the page of an attention cache is a whole number of positions from 1"
                    )
                asked.setdefault(page, where)
        if len(asked) > 1:
            (one, first), (other, second) = list(asked.items())[:2]
            whose, holds = ("the drafter's", "a drafter has one cache") if drafter else ("its", "a session has one state")
            raise ValueError(
                f"the provider table is wrong: the blocks of one session ask for two layouts of {whose} attention cache -- "
                f"{first} asks for pages of {one} positions, {second} for pages of {other}; {holds}, in one layout"
            )
        return next(iter(asked), None)

    def attended_tables(self, drafter: bool = False) -> bool:
        """Whether a block of this session's plans reads its attention cache through the state's page table and lengths
        (``Block.attended_tables``): of its step's plan and, where it has one, of its prompt's, every part of a block
        that several rows serve included.  The state is then built with both, for the run's maximum length
        (``max_model_len``).  They are tables of a pool of pages: such a block in a session whose blocks ask for no
        paged cache is a ``ValueError``, a wrong table, named with its plan.  ``drafter``: the same of the drafter's plans
        and the drafter's cache."""
        for plan, _ in (*self._draft_kinds(), *self._write_kinds()) if drafter else self._kinds():
            for label, _, _, _, block in plan.parts():
                if not getattr(block, "attended_tables", False):
                    continue
                if self.cache_page(drafter) is None:
                    where = f"{label} in the plan of {plan.sequences} sequence{'s' if plan.sequences > 1 else ''}{plan.tokens_text()}"
                    raise ValueError(
                        f"the provider table is wrong: {where} reads the page table and the lengths of a paged attention cache, "
                        "and no block of this session asks for one (cache_page)"
                    )
                return True
        return False

    def _paged(self, drafter: bool = False) -> dict:
        """The layout of this session's attention cache as keywords of its state and of a family's memory arithmetic: the
        page, where a block of its plans asks for a paged cache, and with it the run's maximum length where a block
        reads the page table and the lengths (a family whose states are plain is never asked).  Both wrong tables of
        that layout are named here (``cache_page``, ``attended_tables``).  ``drafter``: the layout of the drafter's own
        cache, as the blocks of the drafter's plans ask for it."""
        page, tables = self.cache_page(drafter), self.attended_tables(drafter)
        return {} if page is None else {"page": page, **({"max_model_len": self.max_model_len} if tables else {})}

    def draft_cache(self):
        """A zero cache of the drafter's own for this session's sequences: as many positions as the model's, in the layout
        the blocks of the drafter's plans ask for, with the tables of the two row counts a pass of this session has.
        The drafter's call behind a prompt pass has the rows of a part and takes either layout at them, through the
        accessors alone (``for_write`` of the cache)."""
        return self.drafter.state(self.sequences, self.capacity, self.device, tokens=self.tokens, **self._paged(drafter=True))

    def _kept(self) -> dict:
        """What the plans of the run ask the family's loader to keep, as its keyword arguments: nothing for a run whose every
        multiply reads a bf16 copy (a family without such a block is never asked)."""
        stored, uncopied = self.stored_weights(), self.uncopied_weights()
        return {**({"stored": stored} if stored else {}), **({"uncopied": uncopied} if uncopied else {})}

    def _per_token(self) -> dict:
        """The tokens per sequence as a keyword of a family's memory arithmetic, where a step of this session feeds several
        (a family whose steps all feed one token is never asked)."""
        return {"tokens": self.tokens} if self.tokens > 1 else {}

    def _check_forms(self) -> None:
        """Before the first step: every form of a weight a block of this session's plan reads is one the load of its weights
        kept, and a stored weight is in the row order its block multiplies on.  A session that runs on another session's
        weights was not necessarily planned with it; a ``ValueError`` then names the block and the form."""
        kept, uncopied = getattr(self.weights, "stored", None), getattr(self.weights, "uncopied", ())
        if kept is None:  # a family whose loader holds one form of every weight
            return
        laid_out = getattr(self.weights, "laid_out", ())
        other = "the weights of this session were loaded for another plan (plan every session of a run before the first load: Session.plan_table)"

        def names(among, name, site) -> bool:
            """Whether a load names the weights of these calls among those it keeps in one form: the block, or this call
            site of it.  For a block this plan serves with one row a load that names some call sites of it alone has
            the form for some of the block's weights and not for others, which is the load of another plan as well."""
            return name in among or (bool(site) and blocks.scoped(name, site) in among)

        parts = [part for plan in self._plans(own=True) for part in plan.parts()]  # of both kinds of step, where the session has two
        for label, name, site, _, block in parts:  # per call site, for a block whose calls several rows serve
            on_stored = getattr(block, "stored_weights", False)
            if on_stored and not names(kept, name, site):
                raise ValueError(f"{block.entry} multiplies on the stored format of the weight of {label}, and the load kept none: {other}")
            if on_stored and (getattr(block, "stored_layout", None) is not None) != (name in laid_out):
                wants, has = ("the checkpoint's row order", "a provider's own") if name in laid_out else ("its own row order", "the checkpoint's")
                raise ValueError(f"{block.entry} multiplies on the stored weight of {name} in {wants}, and the load kept it in {has}: {other}")
            fixed = on_stored and not getattr(block, "any_row_order", False)  # a block that multiplies on one row order, and reads it here
            if fixed and any(each == blocks.scoped(name, site) if site else each.startswith(name + " at ") for each in laid_out):
                raise ValueError(f"{block.entry} multiplies on the stored weight of {label} in one row order, and the load kept it in another block's: {other}")
            for weight, layout in getattr(block, "stored_operands", {}).items():  # what a block of a whole layer is handed of other blocks' weights
                if weight not in kept and weight.split(" at ")[0] not in kept:
                    raise ValueError(f"{block.entry} multiplies on the stored format of the weight of {weight}, and the load kept none: {other}")
                if (layout is not None) != (weight in laid_out):
                    wants, has = ("the checkpoint's row order", "a provider's own") if weight in laid_out else ("its own row order", "the checkpoint's")
                    raise ValueError(f"{block.entry} multiplies on the stored weight of {weight} in {wants}, and the load kept it in {has}: {other}")
            partly = not site and any(kept_alone.startswith(name + " at ") for kept_alone in uncopied)  # some call sites of this block
            if not on_stored and (names(uncopied, name, site) or partly) and self.on_demand is None:
                raise ValueError(f"{block.entry} reads a bf16 copy of the weight of {label}, and the load kept its stored format alone: {other}")

    def plan_table(self, later: Sequence["Session"] = (), references: int = 1) -> str:
        """The served-by table and the memory sentence; raises ``NotImplementedError`` (a SKIP) before anything is loaded.

        ``later`` are the sessions that will run after this one in the same process on its weights (``share=self``).  Their
        plans are resolved here too, and the memory sentence then covers the whole run -- this session's need plus their
        state -- against what is free now: every decline of a run comes before its first load, none after it.

        The sentence counts what a session that records its step keeps in the pool of its recorded sequence
        (``_recorded_bytes``: the family's arithmetic), and what the checks of the run hold for every sequence beyond the first (``_check_rows``:
        the family's arithmetic, nothing at one sequence and nothing on the reference stack, which runs no checks),
        names that part, and adds a share of it for PyTorch's pool (``CHECK_POOL``).  ``references``: how many reference
        stacks the checks of the run replay (2 for a run that checks a second one).

        In this order: the tables of every session are resolved, which allocates nothing; the memory sentence says whether
        the whole run fits; and only then do the entries of each plan make their first use (``Plan.first_use``: an entry
        builds its kernel on scratch operands as large as the run's, and asks there what it needs of the installed
        toolchain).  A run that does not fit is a SKIP with its estimate, and nothing was allocated for it.

        A session built with ``draft_tokens=`` prints the table of its verify steps, one line, and the table of the
        decode steps of its prompt; the memory sentence counts ONE state for it -- its prompt runs on the state of its
        verify steps -- and, for a run that has such a session, names the kinds of step where it named sequence counts.
        A session with a drafter prints the drafter's table under one more line, and the sentence counts the drafter:
        what its load holds besides the model's embedding table, its copies, its cache and its working memory
        (``_drafter_bytes``).  On route ``prompt-pass`` it prints, under the drafter's table, one line and the table
        of the drafter's call behind a pass of a full chunk, and the sentence counts the final-norm rows the largest
        pass hands over to that call (``_pass_rows_bytes``)."""
        plan = self.resolve()
        for session in later:
            session.resolve()
        self._followers = tuple(later)
        if self._share is None:
            self.stored_layouts()  # one weight in two row orders is a wrong table: named here, with the plans, before anything is built or read
        for session in (self, *later):
            session._paged()  # ... and so are two layouts of one session's attention cache, and tables of a pool that no block asks for
        sentence = ""
        if self.device.type == "cuda":
            # what the load of the first session holds follows the plans: the stored format of the weights a block multiplies
            # on, and no bf16 copy of those no block reads as one (asked of a family's model only where a plan has such a block)
            held = self._kept() if self._share is None else {}
            need = self.model.memory_bytes(self.sequences, self.capacity, **held, **self._per_token(), **self._paged()) - (
                self.model.copy_bytes() if self._share is not None else 0
            )
            # a session whose blocks ask for a paged attention cache holds a pool and its tables where a plain one holds two tensors a layer
            need += sum(session.model.state_bytes(session.sequences, session.capacity, **session._per_token(), **session._paged()) for session in later)
            need += sum(session._drafter_bytes() for session in (self, *later))
            need += sum(session._recorded_bytes() for session in (self, *later))  # what a recorded step keeps in a pool of its own
            # ... and a prompt fed in passes: the record of every session, and ONE pass -- the largest any of them can feed
            need += sum(session._pass_record_bytes(references) for session in (self, *later))
            need += max(session._pass_work_bytes() for session in (self, *later))
            # ... and what that pass hands over to a drafter's call behind it: the final-norm rows of every row, held to the end of the call
            need += max(session._pass_rows_bytes() for session in (self, *later))
            # one state per session: a session that feeds its prompt through decode steps runs them on the state of its verify
            # steps, so it is counted once.  Nothing is added for its second plan either: what a first launch of the fused step
            # reserves outside the pool is reserved once in a process, and the sentence carries it once (``Plan.memory``)
            counts = [self.sequences, *(session.sequences for session in later)]
            what = f" for {', '.join(str(n) for n in counts[:-1])} and {counts[-1]} sequences, one count after the other" if later else ""
            kinded = any(session.draft_tokens is not None for session in (self, *later))
            if kinded:  # a run with two kinds of step names them
                kinds = [session._kind() for session in (self, *later)]
                what = f" for {', '.join(kinds[:-1])} and {kinds[-1]}, one after the other" if later else f" for {kinds[0]}"
            # the part of the need that is the checks': the reference's copy of a weight the load keeps no copy of, one at a time,
            # and what they hold for every sequence beyond the first -- with a share of that for PyTorch's pool, which is not named
            checks = self.model.check_bytes(held["uncopied"]) if "uncopied" in held else 0
            rows = self._check_rows(later, references)
            need += rows + int(rows * CHECK_POOL)
            beyond = f"the {self.sequences - 1} sequence{'s' if self.sequences > 2 else ''} beyond the first"
            if later:
                beyond = "the sequences beyond the first of a " + ("session" if kinded else "count")
            sentence = "\n  " + plan.memory(need, what, checks, rows, beyond)  # before anything is built on the GPU: here a run that does not fit ends
        for session in (self, *later):
            for each in session._first_used():
                each.first_use()
        return self._tables() + sentence

    def _check_rows(self, later: Sequence["Session"], references: int) -> int:
        """What the checks of this run hold for every sequence beyond the first, in bytes: of each session what its family
        counts at its sequences less what it counts at one (``check_row_bytes``; a session of the reference stack runs
        no checks, and a family that counts nothing is not asked).  The checks of one session run at a time and drop
        what they held when they return -- the reference session they build is released there with its state and its
        record, by its last reference: its stage clock holds the device, not the session (``__init__``), and nothing
        but the checks holds it --, so the run takes the largest such part -- and of every other session its record,
        which stays allocated while another count runs."""
        parts, records = [], []
        for session in (self, *later):
            count = getattr(session.model, "check_row_bytes", None) if session.stack != REFERENCE else None
            if count is None:
                parts.append(0)
                records.append(0)
                continue
            shape = (session.capacity, session.tokens, session.record_steps)
            parts.append(count(session.sequences, *shape, references) - count(1, *shape, references))
            records.append(session.model.check_row_terms(session.sequences, *shape)["record"] - session.model.check_row_terms(1, *shape)["record"])
        most = max(range(len(parts)), key=parts.__getitem__)
        return parts[most] + sum(record for index, record in enumerate(records) if index != most)

    def _first_used(self) -> list:
        """The plans whose blocks make their first use for this session: its own and, where it has one, its drafter's --
        at the rows of a verify step where it has that plan, then at one row per sequence, then, on route
        ``prompt-pass``, at the rows of the drafter's call behind a pass of a full chunk."""
        return [*self._plans(own=True), *(plan for plan, _ in (*self._draft_kinds(), *self._write_kinds()))]

    def _drafter_bytes(self) -> int:
        """What a drafter adds to the need of a run, in bytes; 0 without one: what its load and its cache hold
        (``memory_bytes``: the codes, the bf16 copies its reference blocks multiply on, the cache) and the working memory
        of a pass on reference blocks (``working_bytes``)."""
        if self.drafter is None:
            return 0
        layouts = tuple(self._draft_layouts())
        more = {"layouts": layouts} if layouts else {}
        return self.drafter.memory_bytes(self.sequences, self.capacity, tokens=self.tokens, **self._paged(drafter=True), **more) + self.drafter.working_bytes()

    def _draft_layouts(self) -> dict:
        """The layouts the drafter's load is asked for, by weight: for every weight the drafter says a provider may multiply
        on in a layout of its entry's own (``laid_out``: the weight and the block of the pass that multiplies by it), the
        function of that block's adapter (``Block.stored_layout``) where a plan of the drafter has such a block.  Empty
        without a drafter, for a drafter that names no such weight, and where every plan reads the bf16 copy."""
        found = {}
        for weight, name in getattr(self.drafter, "laid_out", {}).items():
            for plan, _ in self._draft_kinds():
                block = plan.get(name)
                layout = getattr(block, "stored_layout", None)
                if block is not None and getattr(block, "stored_weights", False) and layout is not None:
                    found.setdefault(weight, layout)
        return found

    def _recorded_bytes(self) -> int:
        """What this session's recorded step adds to the need of a run, in bytes; 0 for a session that records none
        (``recordable``) and for a family that states no such figure (``recorded_step_bytes``).  A session with a
        drafter counts every sequence it records, as its run lists them: the verify step, the prompt's decode step
        and, where the drafter's passes are recorded, their two sequences by the drafter's own figure
        (``recorded_passes_bytes``)."""
        count = getattr(self.model, "recorded_step_bytes", None)
        if not self.capture or count is None or self.recordable():
            return 0
        if self.drafter is None:
            return count(self.sequences)
        # two recordings: the verify step, at its rows, and -- where it is recorded -- the prompt's decode step
        need = count(self.sequences * self.tokens) + (0 if self.prompt_recordable() else count(self.sequences))
        passes = getattr(self.drafter, "recorded_passes_bytes", None)
        if passes is not None and not self.draft_recordable():
            # ... and two more: the passes of a step behind a verify step, whose first pass runs at that step's rows, and those of a first step
            need += passes(self.sequences * self.tokens) + passes(self.sequences)
        return need

    def _tables(self) -> str:
        """The served-by table of this session's step; for a session built with ``draft_tokens=`` the table of its verify
        steps, one line, and the table of the decode steps of its prompt; with a drafter one line and the drafter's
        table, and under it, on route ``prompt-pass``, one line and the table of the drafter's call behind a pass of
        a full chunk; on that route one line and the table of a pass of a full chunk."""
        table = self.resolve().table()
        routed = self.pass_model is not None  # with a drafter: the prompt's decode plan serves a part of one token, the drafter a call per pass
        if self.prefill_plan is not None:
            table = f"{table}\n{PART_ROWS if routed else PROMPT_ROWS}\n{self.prefill_plan.table()}"
        if self.draft_plan is not None:
            calls = self.drafter.calls_per_pass()
            line = DRAFTER_PASS_ROWS.format(calls=calls) if routed else DRAFTER_ROWS.format(calls=calls)
            table = f"{table}\n{line}\n{self.draft_plan.table()}"
        if self.write_model is not None:  # the drafter's call behind a pass of a full chunk: its own table, under the drafter's
            table = f"{table}\n{self.write_table()}"
        if self.pass_model is not None:
            line = PASS_TABLE.format(tokens=self.pass_chunk, calls=self.pass_model.calls_per_pass(), rows=self.prompt_record_rows())
            table = f"{table}\n{line}\n{self.pass_plans[self.pass_chunk].table()}"
        return table

    def _kind(self) -> str:
        """This session in the memory sentence of a run that has two kinds of step."""
        sequences = f"{self.sequences} sequence{'s' if self.sequences > 1 else ''}"
        if self.draft_tokens is not None:
            return f"a session of {sequences} x {self.tokens} tokens behind its prompt" + (" with its drafter" if self.drafter is not None else "")
        return f"a session of {sequences} x {self.tokens} tokens" if self.tokens > 1 else f"a plain session of {sequences}"

    # ------------------------------------------------------------------ load
    def _weights_owner(self) -> "Session":
        """The session that loaded the weights this session runs on: itself, or the end of its chain of ``share=`` -- a
        session may share one that shares in turn.  What describes those weights is there: the checkpoint they were
        read or drawn from, which a session that shares never holds, and for seeded weights the seed of that checkpoint
        (``Checkpoint.seed``; a session's own ``seed=`` is only what it makes its checkpoint with when it is handed none)."""
        owner = self
        while owner._share is not None:
            owner = owner._share
        return owner

    def load(self) -> None:
        plan = self.resolve()
        # the layout of a stored weight a provider multiplies on, where it has its own: asked first, so that plans that ask for
        # two row orders of one weight end here -- before an entry builds anything, before a byte is read
        layouts = self.stored_layouts() if self._share is None else {}
        self._paged()  # two layouts of this session's attention cache, or its tables without a pool: the same kind of wrong table, named at the same place
        for each in self._first_used():
            each.first_use()  # made with the table (``plan_table``); a session that is loaded without one makes it here, before the weights
        if self.reference_precision == "ieee-fp32" and hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
        if self._share is not None:
            self.weights = self._share.weights
        else:
            if self.checkpoint is None:
                from .weights import Checkpoint

                self.checkpoint = Checkpoint.synthetic(self.model, self.seed)
            # the forms the plans of the run read, asked of a family's loader only where a block multiplies on a stored format
            forms = {**self._kept(), **({"layouts": layouts} if layouts else {})}  # ... and the layouts asked above
            self.weights = self.model.load(self.checkpoint, self.device, self.stages, self.merge_rule, **forms)
        self._check_forms()
        for each, _ in self._kinds():  # the scale elements of every plan of the model: in front of the first launch, the warm-up and a recording
            self._make_scale_elements(each)
        # with the table the model loaded: the drafter holds no second copy of it.  A session that was handed the loaded weights of its
        # drafter before this call keeps them (``tie_out.draft_pass_checks``: the other side of a check, on the run's load)
        if self.drafter is not None and self.draft_weights is None:
            checkpoint = self._weights_owner().checkpoint  # the one the weights were loaded from: a session that shares holds none
            if getattr(checkpoint, "synthetic_weights", False):  # a seeded model: the drafter's tensors are drawn by name from the seed of ITS checkpoint
                from .weights import Checkpoint

                checkpoint = Checkpoint.synthetic(self.drafter, checkpoint.seed)
            layouts = self._draft_layouts()  # the head's, where a provider multiplies on the listed rows in a layout of its own
            more = {"layouts": layouts} if layouts else {}
            self.draft_weights = self.drafter.load(checkpoint, self.device, self.stages, embedding=self.weights.embedding, **more)
        if self.end_tokens_out:  # the columns of the end tokens: made here, in front of the warm-up and of every recording
            self.kept_out = kept_out(self.text.eos_ids, self.model.geometry.vocab, self.device)
        # every kind of step this session runs, then its drafter's passes at their row counts and its drafter's call behind a prompt
        # pass at the rows of a full chunk but the last: each block's compile is a stage named with its rows
        for each, tokens in (*self._kinds(), *reversed(self._draft_kinds()), *self._write_kinds()):
            for name, block in each.items():
                if getattr(block, "compiles", False):
                    called = each.block_tokens.get(name, tokens)  # the head of a pass compiles at the rows it is called with: one per sequence
                    rows = self.sequences * called
                    with self.stages.stage(f"compile and first launch {name} ({rows} row{'s' if rows > 1 else ''})"):
                        block.compile(self.sequences, called)
        self.reset(fresh=True)
        if self.prefill_plan is not None:  # one decode step of a prompt, on token 0 of the state the verify steps run on
            with self.stages.stage("warm-up, the prompt's decode step"):
                self._run(self.prefill_plan, 1, torch.zeros(self.sequences, dtype=torch.int32, device=self.device))
            if self.drafter is None:
                self.reset(fresh=False)
        with self.stages.stage("warm-up"):
            if self.drafter is None:
                self._run(plan, self.tokens, torch.zeros(self.sequences * self.tokens, dtype=torch.int32, device=self.device))
            else:  # the step of such a session, behind that prompt step: the drafter's passes, the window, the verify step, the pair
                self._calls = 0
                self._speculative_step(None, 0)
                if self.capture and not self.draft_recordable():
                    # the passes are to be recorded: one more step, whose first pass runs at the rows of a verify step -- behind the
                    # first step that pass has run at one row, and its blocks at the wider rows were compiled and never launched
                    self._calls = 0
                    self._speculative_step(None, 0)
        self._report.calls_per_step = self._calls
        self.draft_called.clear()  # the warm-up step called every block of the drafter's passes; no request has
        self.reset(fresh=True)
        if self.capture:  # the plan's data decides; the state the first request runs on is recorded here, as a stage of its own
            self.python_reason = self.prompt_reason = self.draft_reason = self.recordable()
            if not self.python_reason:
                with self.stages.stage("capture"):
                    self.record_step()

    def reset(self, fresh: bool = True, recorded: bool = True) -> None:
        """Back to the start of a prompt set: zero state at position 0 and an empty record (both records of a session built
        with ``draft_tokens=``: its prompt's and its verify steps'); ``fresh`` allocates them anew.  What a drafter reads
        of the step before it -- the final-norm rows, the greedy ids, the kept count -- and the drafter's cache are
        part of the state and go with it: a second prompt set starts from nothing of the first.

        ``recorded=False`` is for a request that is timed (the performance mode: ``reset(fresh=False, recorded=False)``,
        the state zeroed in place): its steps keep nothing for the checks.  The record is then one of 0 steps, the form
        the traced pass runs on -- a step copies no ids and no logits into it -- until the next reset that records."""
        if fresh or self.state is None:
            self._release()  # a recorded step writes the state it was recorded on: it goes with that state
            self.state = self._fresh_state()
            self.record = self._record(self.record_steps)
            self.prompt_record = self._prompt_record(self.record_steps)
        else:
            self.state.clear()
            self.record.count = self.record.forced = 0
            self.record.accepted.clear()
            self.record.accepted_all.clear()
            if self.prompt_record is not None:
                self.prompt_record.count, self.prompt_record.prompt = 0, None
                self.prompt_record.parts.clear()
                self.prompt_record.calls.clear()
        self.tail = self.tail_parts = None
        self.handed, self.pairs_read, self._replayed_open, self._pair_read = [], [], False, None
        self._drafted = None
        if self.recorded is not None:
            self.recorded.chosen = False  # of a verify step: the window's token 0 is of the request that ended
        steps = self.record_steps if recorded else 0
        if self.record.inputs.shape[0] != steps:  # a request that keeps nothing, or the first one behind it that records again
            self.record, self.prompt_record = self._record(steps), self._prompt_record(steps)
        self._open = False
        self._calls = self.python_calls = 0
        self._report.clock.launch.clear()
        self._report.clock.ids.clear()

    def _fresh_state(self) -> DecodeState:
        """A zero state at position 0 for this session's sequences and tokens per sequence, in allocations of its own; its
        attention caches in the layout the blocks of the session's plans ask for (``cache_page``), with the page table
        and the lengths of the run's maximum length where a block reads them (``attended_tables``)."""
        shapes = self.model.state_shapes()
        state = DecodeState(self.model.geometry.layer_kinds, self.sequences, self.capacity, shapes, self.device, self.tokens, **self._paged())
        if self.drafter is not None:  # the drafter's own cache: as many positions as the model's
            state.draft = self.draft_cache()
        if self.pass_model is not None and self.weights is not None:  # what a pass leaves for the next step: made with the state, written by every pass
            table = self.weights.embedding  # [vocabulary, hidden]: the width and the dtype of a row of the model
            state.pass_hidden = torch.zeros((self.sequences, table.shape[1]), dtype=table.dtype, device=self.device)
        return state

    def _record(self, steps: int) -> Record:
        """An empty record of this session's steps; with a drafter it holds the proposals of every step too."""
        drafted = None if self.drafter is None else (self.sequences, self.draft_tokens)
        return Record(steps, self.sequences * self.tokens, self.model.geometry.vocab, self.device, drafted)

    def _prompt_record(self, steps: int) -> Optional[Record]:
        """An empty record of the prompt's decode steps, one row per sequence, for a session built with ``draft_tokens=``;
        for a session that feeds its prompt in passes, an empty record of the prompt's PARTS (``prompt_record_rows``
        rows, or none where ``steps`` is 0: a request that keeps nothing for the checks)."""
        if self.pass_model is not None:
            return Record(self.prompt_record_rows() if steps else 0, self.sequences, self.model.geometry.vocab, self.device)
        return Record(steps, self.sequences, self.model.geometry.vocab, self.device) if self.draft_tokens is not None else None

    # ------------------------------------------------------------------ the recorded step
    def _release(self) -> None:
        """Drop the recorded step, if there is one, and what it kept."""
        if self.recorded is not None:
            self.recorded.release()
            self.recorded = None
        if self.recorded_prompt is not None:
            self.recorded_prompt.release()
            self.recorded_prompt = None
        self._release_drafts()

    def _release_drafts(self) -> None:
        """Drop the recorded passes of the drafter: they read the tensors of the recorded verify step, and go with it.  So
        does what the last step replayed (``draft_passes``): it is one of them, and holds the tensors its pass returned."""
        for name in ("recorded_draft", "recorded_draft_first"):
            made = getattr(self, name)
            if made is not None:
                made.release()
                setattr(self, name, None)
        self._drafted = None

    def close(self) -> None:
        """Release the recorded step of a session that is done: the sequence and its pool go now, not when the session is
        collected (a sequence the collector destroys inside a later recording invalidates that recording).  The session
        stays usable: its next replay records the step again."""
        self._release()

    def record_step(self) -> str:
        """Record the decode step on the session's present state, where that state has no recorded step yet: one pass of
        the step's Python on PyTorch's capture stream, in which nothing runs.  The first replay of a state does this
        itself; a caller brings it forward to keep it out of a timed interval.  Returns ``python_reason``: ``""`` where
        the step is recorded, else why this session's steps are launched from Python -- recording was not asked for,
        the plan or the kind of session says it cannot be (``recordable``), or this installation declined the pass.

        A session with a drafter records its verify step here and, where the state stands in front of its first verify
        step, the decode step of its prompt (``prompt_reason``: ``""``, or why the prompt's steps are launched from
        Python).

        A declined pass is a net under the plan's data, never the mechanism: the session is left as it was -- the host
        position, the count of block calls, the state's bytes, PyTorch's current stream -- and launches from Python
        from then on, with the first sentence of what was raised as its reason.  A recorded sequence that does not
        hold the plan's launches is not a decline: it is a ``ValueError``, a wrong sequence, named kernel by kernel."""
        if self.python_reason or (self.recorded is not None and self.recorded.state is self.state):
            return self.python_reason
        self.python_reason = self.recordable()
        if self.python_reason:
            self.prompt_reason = self.draft_reason = self.python_reason
            return self.python_reason
        self._release()  # of another state: a session holds one recorded step of each kind
        state = self.state
        if self.drafter is None:
            cursor = state.step_cursor()
            made = self._record_pass("decode", self.plan, 1, cursor, self._decode_tail, (1, cursor.launches()))
        else:
            state.verify_buffers()
            cursor = state.step_cursor()
            made = self._record_pass("verify", self.plan, self.tokens, cursor, self._verify_tail, (2, VERIFY_TAIL + cursor.launches()))
        if isinstance(made, str):
            self.python_reason = self.prompt_reason = self.draft_reason = made
            return made
        self.recorded = made
        if self.drafter is not None:
            self.prompt_reason = self.prompt_recordable()
            if not self.prompt_reason and not (state.verify_steps or state.accepted):  # a prompt step stands in front of the first verify step
                cursor = state.prompt_cursor()
                made = self._record_pass("prompt", self.prefill_plan, 1, cursor, self._decode_tail, (1, cursor.launches()))
                if isinstance(made, str):
                    self.prompt_reason = made
                else:
                    self.recorded_prompt = made
            self._record_drafts()
        return ""

    # ------------------------------------------------------------------ the recorded passes of the drafter
    def draft_recordable(self) -> str:
        """Whether the drafter's passes of this session's steps can be recorded as launch sequences beside its verify step:
        ``""``, or why not, in one sentence.  Decided before anything is loaded: where the verify step is recorded
        (``recordable``), every block of both plans of the drafter says a recorded sequence can hold its calls
        (``Plan.recordable``), the drafter's cache is a pool of pages -- its position rows are what a recorded pass
        reads at fixed addresses -- and the capacity holds the second warm-up step of the load, in which the first
        pass runs at the rows of a verify step before it is recorded.  A session without a drafter has no passes."""
        if self.drafter is None:
            return "this session has no drafter"
        reason = self.recordable()
        for plan, _ in () if reason else self._draft_kinds():
            reason = reason or plan.recordable()
        if reason:
            return reason
        if self.cache_page(drafter=True) is None:
            return DRAFT_PLAIN_CACHE
        need = self.tokens + 2  # the prompt's step, then two steps that keep one token each: the second writes up to position tokens + 1
        return DRAFT_CAPACITY.format(need=need, capacity=self.capacity) if self.capacity < need else ""

    def _record_drafts(self) -> None:
        """Record the drafter's passes behind the verify step that has just been recorded, where they can be
        (``draft_recordable``): the passes of a step behind a verify step, then those of the first step behind a
        prompt.  A pass the installation declines leaves both launched from Python, with its sentence
        (``draft_reason``); the verify step and the prompt's step stay recorded."""
        self.draft_reason = self.draft_recordable()
        if self.draft_reason:
            return
        for kind, name in (("draft", "recorded_draft"), ("draft_first", "recorded_draft_first")):
            try:
                made = self._record_draft(kind)
            except ValueError:  # a sequence that does not hold the launches of the drafter's plan: neither is kept, and the run is told
                self._release_drafts()
                self.draft_reason = f"{DRAFT_KINDS[kind]}, recorded, did not hold the launches of the drafter's plan"
                raise
            if isinstance(made, str):
                self.draft_reason = made
                self._release_drafts()
                return
            setattr(self, name, made)

    def _kept_call(self, kept: list):
        """``call`` of a recorded pass of the drafter: ``_draft_call``, which also keeps what the LAST call of every pass
        is handed -- the logits its token choice reads -- by the count of the block calls of a pass, never by a name."""
        per, made = self.drafter.calls_per_pass(), [0]

        def call(name, index, *operands):
            made[0] += 1
            if made[0] % per == 0:
                kept.append(operands[0])
            return self._draft_call(name, index, *operands)

        return call

    def _draft_passes(self, wide: Cursor, row: Cursor) -> tuple:
        """The passes of a step behind a verify step, as they are recorded: what ``_draft`` launches from Python, with
        nothing selected by a host integer.  Pass 0 at the rows of the verify step, on the final-norm rows and the
        chosen ids that step's recording holds at fixed addresses, the cache rows from ``wide``; the row of the kept
        token of every sequence by ``state.kept_index``, which the verify step's own last launches wrote; ``wide``
        moved on by the kept-count row, to where the next step's pass 0 starts; ``row`` set from the token-0 rows of
        ``wide``; the later passes at one row on ``row``, each followed by its move; the proposals side by side; their
        copy into the window behind its token 0.  Returns ``(proposals, the final-norm rows of every pass, the logits
        of every pass)``, flat.

        The positions the passes are handed are the cursors' host accounts, which name what the rows hold while the
        pass is recorded; a replay runs no Python.  The account of ``row`` follows the count the kept-count row holds
        as the host has it (``TokenSlots.held``): none kept on the state a step is recorded on, where the rows are
        stand-ins -- ``wide`` at position 0, ``row`` at position 1."""
        state, verify, drafter, weights, cache = self.state, self.recorded, self.drafter, self.draft_weights, self.state.draft
        logits: list = []
        call = self._kept_call(logits)
        start = wide.position
        rows = [drafter.body(call, weights, cache, verify.hidden, verify.next_ids, start, 0)]
        last = self._kept_row(rows[0])
        drafts = [drafter.propose(call, weights, last, 0)]
        wide.advance(state.slots.kept1[0])  # by the tokens the step before kept, the first included: one count for every sequence
        self._row_from(wide, row)
        row.position = start + (state.slots.held or 0) + 1
        for index in range(1, self.draft_tokens):
            last = drafter.body(call, weights, cache, last, drafts[-1], row.position, index)
            rows.append(last)
            drafts.append(drafter.propose(call, weights, last, index))
            row.advance()
        return (self._into_window(drafts), *rows, *logits)

    def _kept_row(self, rows: torch.Tensor) -> torch.Tensor:
        """Of the final-norm rows of a first pass at the rows of a verify step, the row of the kept token of every
        sequence: one gather by ``state.kept_index``, where a pass launched from Python takes a view by a host integer."""
        return rows.index_select(0, self.state.kept_index)

    def _row_from(self, wide: Cursor, row: Cursor) -> None:
        """The one-token rows of the drafter's cache <- the rows of token 0 of every sequence of ``wide``: two gathers by
        ``state.kept_base`` and, where the table has lengths, one subtraction -- a pass of one row holds one position
        where the wide pass holds its tokens.  Three launches, each into the row it writes."""
        torch.index_select(wide.positions, 1, self.state.kept_base, out=row.positions)
        torch.index_select(wide.slots, 0, self.state.kept_base, out=row.slots)
        if row.lengths is not None:
            torch.sub(wide.lengths, self.tokens - 1, out=row.lengths)

    def _into_window(self, drafts: list) -> torch.Tensor:
        """The proposals of the passes side by side ``[sequences, passes]`` and their copy into the window of the recorded
        verify step, behind its token 0: the last two launches of the recorded passes."""
        proposals = torch.stack(drafts, dim=1)
        self.recorded.cursor.ids.view(self.sequences, self.tokens)[:, 1:].copy_(proposals)
        return proposals

    def _draft_first_passes(self, row: Cursor) -> tuple:
        """The passes of the first step behind a prompt, as they are recorded: every pass at one row per sequence, the
        first on the two buffers of the state the one writer outside a recording fills (the prompt's last final-norm
        row, the first new token), the cache rows from ``row``, which every pass moves on.  Returns as
        ``_draft_passes``."""
        state, drafter, weights = self.state, self.drafter, self.draft_weights
        logits: list = []
        call = self._kept_call(logits)
        hidden, ids, rows, drafts = state.first_hidden, state.first_ids, [], []
        for index in range(self.draft_tokens):
            hidden = drafter.body(call, weights, state.draft, hidden, ids, row.position, index)
            ids = drafter.propose(call, weights, hidden, index)
            row.advance()
            rows.append(hidden)
            drafts.append(ids)
        return (self._into_window(drafts), *rows, *logits)

    def _record_draft(self, kind: str):
        """The drafter's passes of one step recorded on the present state, against its recorded verify step -> the
        :class:`RecordedDraft`, or -- a pass the installation declined -- the sentence that says so.

        A recording pass launches and nothing runs, so the cursors stand at stand-in positions for it: position 0,
        whose rows they are set to, and for the one-row passes behind a wide one the position behind it.  The host's
        side of the pass is put back behind it: the cursors' accounts at the rows they hold, the count of block calls,
        the blocks a pass called, the tap of a check."""
        state, k, first = self.state, self.draft_tokens, kind == "draft_first"
        what = DRAFT_KINDS[kind]
        row = state.draft_row_cursor()
        wide = None if first else state.draft_cursor()
        cursors = [row] if first else [wide, row]
        for cursor in cursors:
            cursor.set(0)
        if first:
            state.draft_buffers(self.recorded.hidden.shape[1], self.recorded.hidden.dtype)
        calls, python, called, rows, tap = self._calls, self.python_calls, set(self.draft_called), self._draft_rows, self.draft_tap
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved(self.device) if cuda else 0
        graph = LaunchGraph(self.device)
        body = (lambda: self._draft_first_passes(row)) if first else (lambda: self._draft_passes(wide, row))
        started = now()
        self.draft_tap = None
        self.draft_called = set()
        for cursor in cursors:
            cursor.on = True
        try:
            out = graph.record(body)
        except (RuntimeError, NotImplementedError, ValueError) as error:
            if cuda:
                torch.cuda.synchronize(self.device)
            try:
                graph.reset()
            except RuntimeError:
                pass  # a recording that never began holds nothing to release
            words = (str(error).splitlines() or [type(error).__name__])[0].split(". ")[0].strip().rstrip(".")
            return f"the capture of {what} was declined on this installation ({words[:160] or type(error).__name__})"
        finally:  # the pass ran the passes' Python and no kernel: the host's side of it is put back, the rows hold position 0
            made, names = self._calls - calls, self.draft_called
            for cursor in cursors:
                cursor.on, cursor.position = False, 0
            self._calls, self.python_calls, self.draft_called, self._draft_rows = calls, python, called, rows
            self.draft_tap = tap
        seconds = now() - started
        pool = max(torch.cuda.memory_reserved(self.device) - reserved, 0) if cuda else 0
        # the launches beside the blocks': the stack and the window copy, and behind a wide pass the row of the kept token;
        # then the moves -- an add per row of a cursor and pass, and behind a wide pass its adds and the rows set from it
        moves = row.launches() * k if first else wide.launches() + row.launches() * k
        tail = (2 if first else 3, moves)
        sites = census.recorded_passes(self.draft_plan, self.drafter, k, None if first else self.draft_first_plan)
        launches, differs, nodes = None, [], graph.nodes()
        if nodes is not None:
            held, differs = census.recorded_launches(nodes, sites, copies=tail[0], updates=tail[1])
            launches = {"launches": held["launches"], "held": held["held"], "lookup": held["lookup"], "own": held["token_choice"]}
        if differs:
            graph.reset()
            raise ValueError(f"the recorded passes of the drafter do not hold the launches of its plan ({what}): " + "; ".join(differs))
        planned = sum(kernel.launches for site in sites for kernel in site.kernels if kernel.relation == "exact" and kernel.origin != "PyTorch")
        self.pool_bytes.append(pool)
        self.pool_of[kind] = max(self.pool_of.get(kind, 0), pool)
        # launchable here, not at its first replay: the passes of a step behind a verify step are first replayed by the SECOND
        # step of a request, which a request of one step does not have -- a warm-up of one new token behind the first
        graph.instantiate()
        return RecordedDraft(graph, state, self.recorded, kind, wide, row, out, k, made, names, launches, seconds, pool, planned, tail)

    def _draft_replays(self) -> Optional[RecordedDraft]:
        """The recorded passes the step that is about to run replays, or ``None``: its passes are launched from Python --
        they are not recorded (``draft_reason``), or a check taps the blocks of the passes (``draft_tap``).  The first
        step behind a prompt has its own sequence; every other step the sequence of a step behind a verify step --
        told apart as a step launched from Python tells them apart, by the rows the step before left."""
        if self.draft_reason or self.draft_tap is not None:
            return None
        return self.recorded_draft_first if int(self.state.hidden.shape[0]) == self.sequences else self.recorded_draft

    def _hand_over_draft(self, made: RecordedDraft) -> None:
        """In front of a replay of the drafter's passes: the one writer, outside a recording, of what they read at fixed
        addresses, as ``_hand_over`` is of the verify step's -- from the host's account, where it differs, and counted
        (``handed``).  A step behind a verify step: the rows of its first pass against the position that verify step
        started at, and that step's final-norm rows and chosen ids where the state does not stand on the tensors of
        the recorded verify step -- behind a step launched from Python, behind a restored snapshot.  The first step
        behind a prompt: the row of its passes against the last prompt position, and the two buffers its first pass
        reads, at EVERY such step -- no account of the host says that their bytes are those of this prompt."""
        state, step = self.state, ("draft", self.record.count)
        if made.kind == "draft_first":
            if made.row.position != state.position - 1:
                made.row.set(state.position - 1)
                self.handed.append((*step, DRAFT_ROW))
            state.first_hidden.copy_(state.hidden)
            state.first_ids.copy_(state.greedy)
            self.handed.append((*step, DRAFT_FIRST_INPUTS))
            return
        start = state.position - (state.accepted + 1)  # where the verify step in front started: its first row
        if made.wide.position != start:
            made.wide.set(start)
            self.handed.append((*step, DRAFT_ROWS))
        verify = made.verify
        if state.hidden is not verify.hidden or state.greedy is not verify.next_ids:
            verify.hidden.copy_(state.hidden)
            verify.next_ids.copy_(state.greedy)
            self.handed.append((*step, DRAFT_INPUTS))

    def _replay_draft(self, made: RecordedDraft) -> torch.Tensor:
        """The drafter's passes of a step as ONE replay -> the proposals, at their fixed address.  In front of it the
        hand-over of what the sequence reads; behind it the host's accounts of the two cursors, which the sequence's
        own launches moved: the wide one stands where this step's verify step starts, the row behind the last pass.
        The count of block calls and the blocks a pass called are added as the passes launched from Python add them."""
        state = self.state
        self._hand_over_draft(made)
        made.replay(state, self.recorded)
        if made.wide is not None:
            made.wide.position = state.position
            made.row.position = state.position + self.draft_tokens - 1
        else:
            made.row.position = state.position - 1 + self.draft_tokens
        self._calls += made.calls
        self.draft_called |= made.called
        return made.proposals

    @staticmethod
    def _decode_tail(cursor: Cursor, next_ids: torch.Tensor) -> None:
        """What ends a recorded decode step, behind its token choice."""
        cursor.ids.copy_(next_ids)  # the step's own copy of the ids it chose: the next replay feeds on them
        cursor.advance()  # ... and its own move to the next position: an add per row

    def _verify_tail(self, cursor: Cursor, next_ids: torch.Tensor) -> None:
        """What ends a recorded verify step, behind its token choice: the pair for the one host read, then the keep."""
        self._write_pair(cursor.ids, next_ids)  # in front of the keep, which writes the window's token 0
        self._keep(cursor, next_ids)

    def _write_pair(self, window: torch.Tensor, next_ids: torch.Tensor) -> None:
        """The pair of a recorded verify step, at its fixed address: the window as the step's lookup read it and the greedy
        id after each of its tokens -- two copies."""
        pair = self.state.pair
        pair[:, 0].copy_(window.view(self.sequences, self.tokens))
        pair[:, 1].copy_(next_ids.view(self.sequences, self.tokens))

    def _keep(self, cursor: Cursor, next_ids: torch.Tensor) -> None:
        """What a recorded verify step does where a step launched from Python waits for the host: the kept count by the
        greedy rule, from the window and the chosen ids (``sampling.kept_on_device``); the row the next step's
        linear-attention block reads the count from; the row of every sequence's kept token; the window's token 0 <-
        the greedy id of that row, the token the run kept last; and the position rows moved on by the kept tokens, the
        first included.  ``VERIFY_TAIL`` launches and the cursor's adds; no host integer is read."""
        state = self.state
        kept = kept_on_device(cursor.ids, next_ids, self.sequences, state.kept_rule)
        step = kept + 1
        state.slots.keep(step)
        torch.add(state.kept_base, kept, out=state.kept_index)
        self._select(cursor, next_ids)
        cursor.advance(step)

    def _select(self, cursor: Cursor, next_ids: torch.Tensor) -> None:
        """The window's token 0 of the next step <- the greedy id of every sequence's kept row: one gather by the kept
        rows, one copy into the window."""
        cursor.ids.view(self.sequences, self.tokens)[:, 0].copy_(next_ids.index_select(0, self.state.kept_index))

    def _record_pass(self, kind: str, plan: blocks.Plan, tokens: int, cursor: Cursor, tail, counts: tuple):
        """One step of ``plan`` at ``tokens`` tokens per sequence, recorded on the present state with ``cursor`` standing
        at its position and ``tail`` behind its token choice -> the :class:`Recorded` step, or -- a pass the
        installation declined -- the sentence that says so.  ``counts``: the ``(copies, updates)`` of ``tail``, which
        the recorded sequence is held to with the plan's launches (``census.recorded_launches``)."""
        state, what = self.state, RECORDED_KINDS[kind]
        cursor.set(state.position)
        position, hidden, greedy, verified, calls = state.position, state.hidden, state.greedy, state.verify_steps, self._calls
        python = self.python_calls
        cuda = self.device.type == "cuda"
        if cuda:  # what the sequence's own pool takes is read off PyTorch's reservation, the cache emptied on both sides
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved(self.device) if cuda else 0
        graph = LaunchGraph(self.device)
        slots = state.slots if tokens > 1 else None  # of a verify step: the kept-count row at its fixed address

        def step():
            next_ids, logits = self._run(plan, tokens, cursor.ids)
            tail(cursor, next_ids)
            return next_ids, logits, state.hidden

        started, cursor.on = now(), True
        if slots is not None:
            slots.on = True
        try:
            next_ids, logits, normed = graph.record(step)
        except (RuntimeError, NotImplementedError, ValueError) as error:
            if cuda:
                torch.cuda.synchronize(self.device)
            try:
                graph.reset()
            except RuntimeError:
                pass  # a recording that never began holds nothing to release
            words = (str(error).splitlines() or [type(error).__name__])[0].split(". ")[0].strip().rstrip(".")
            return f"the capture of {what} was declined on this installation ({words[:160] or type(error).__name__})"
        finally:  # the pass ran the step's Python and no kernel: the host's side of it is put back, the rows stand where they stood
            cursor.on = False
            if slots is not None:
                slots.on = False
            made = self._calls - calls
            state.position, state.hidden, state.greedy, state.verify_steps = position, hidden, greedy, verified
            self._calls, self.python_calls, cursor.position = calls, python, position
        seconds = now() - started
        pool = max(torch.cuda.memory_reserved(self.device) - reserved, 0) if cuda else 0
        launches, differs = None, []
        sites, nodes = census.expected(plan, self.model), graph.nodes()
        if nodes is not None:
            launches, differs = census.recorded_launches(nodes, sites, copies=counts[0], updates=counts[1])
        if differs:
            graph.reset()
            raise ValueError(f"the recorded {what.split(' ', 1)[1]} does not hold the launches of the plan: " + "; ".join(differs))
        planned = sum(kernel.launches for site in sites for kernel in site.kernels if kernel.relation == "exact")
        only = [(launch.what, launch.launches) for _, launch in census.recording_only(sites)]
        self.pool_bytes.append(pool)
        self.pool_of[kind] = max(self.pool_of.get(kind, 0), pool)
        return Recorded(graph, state, cursor, next_ids, logits, normed, made, launches, seconds, pool, planned, only, kind=kind, tail=counts)

    def _replays(self) -> bool:
        """Whether the next step is a replay: recording was asked for and stands, and nothing asks for Python
        between two blocks -- no tap of a check, no call log of a traced step.  Records the step where the present
        state has none (the first replay of a state).  A tap of the drafter's passes (``draft_tap``) does not ask
        for Python between the blocks of the verify step: those passes are launched from Python in either case."""
        if self.python_reason or self.tap is not None or self._call_log is not None:
            return False
        return not self.record_step()

    def _replay(self, ids: torch.Tensor, record: Optional[Record] = None) -> torch.Tensor:
        """One decode step as one replay of the recorded step: ``ids`` are fed, the next ids returned -- in the session's
        ids buffer, into which the sequence's own last copy has written them and which the next replay's lookup
        reads.  Handed back, that tensor is fed as it then is; any other tensor is copied into it first.  In front
        of the replay what a step launched from Python has for free: the capacity test (a replay past the capacity
        is the same ``ValueError`` and launches nothing), the ids the caller handed over, the cursor at the state's
        position, the state the sequence was recorded on.  The record holds, for a recorded step, the ids the caller
        HANDED OVER -- copied before the replay, which writes the buffer -- and the logits and the ids the replay
        left: the ids as the token choice wrote them, the tensor the state keeps too (``state.greedy``), never the
        buffer.  ``record``: the record the step is written into, where that is not the session's ``record`` -- a
        part of one token of a prompt that is fed in passes goes into the prompt record."""
        self._fits(1)
        recorded, record, state = self.recorded, self.record if record is None else record, self.state
        kept = record.count < record.inputs.shape[0]
        recorded.feed(ids)
        if kept:
            record.inputs[record.count].copy_(ids)
        recorded.replay(state)
        state.position += 1
        state.hidden, state.greedy = recorded.hidden, recorded.next_ids  # what the step leaves on the state, as from Python
        if kept:
            record.outputs[record.count].copy_(recorded.next_ids)
            record.logits[record.count].copy_(recorded.logits)
            record.accepted.append(0)
        record.count += 1
        self._calls += recorded.calls
        self._report.replayed, self._report.launches = True, None if recorded.launches is None else recorded.launches["launches"]
        return recorded.cursor.ids

    @property
    def replays(self) -> bool:
        """Whether the steps of the request this session has run were replays of its recorded step."""
        return self._report.replayed

    @property
    def mixed(self) -> bool:
        """Whether the request this session has run made its verify steps as replays of the recorded verify step, behind
        passes of the drafter launched from Python (a session with a drafter)."""
        return self._report.mixed is not None

    @property
    def drafted(self) -> bool:
        """Whether the last step of the request this session has run made its drafter's passes as ONE replay of their
        recorded sequence, in front of the replay of its verify step."""
        return self._report.mixed is not None and self._report.drafted is not None

    @property
    def draft_passes(self) -> Optional[tuple]:
        """Of the last step, where its drafter's passes were a replay: ``(rows, logits)``, the final-norm rows of every
        pass and what its token choice was handed, pass by pass, at the addresses the recorded pass allocated -- the
        next replay writes them again, so a check copies what it keeps.  ``None`` where the passes were launched from
        Python: a check reads those through ``draft_tap``."""
        return None if self._drafted is None else (self._drafted.rows, self._drafted.logits)

    # ------------------------------------------------------------------ the recorded verify step
    def _hand_over(self) -> None:
        """In front of a replay of the verify step: the ONE writer, outside a recording, of what that step reads at fixed
        addresses and a step launched from Python selects by a host integer.  Each buffer is held to the host's account
        of the run and written where the two differ -- behind the prompt, steps launched from Python, a reset in
        place, a restored snapshot --, and never where the last replay's own launches left it right: a writer that
        wrote in front of every replay would repair a wrong tail step by step.  What it wrote is kept (``handed``).

        The position rows against ``state.position``; the kept-count row and the kept rows against ``state.accepted``;
        the window's token 0 -- the greedy id of the kept row of the step before -- unless the last replay wrote it and
        the session was told its count since, with nothing run on the state in between."""
        recorded, state = self.recorded, self.state
        cursor, step = recorded.cursor, ("verify", self.record.count)
        if cursor.position != state.position:
            cursor.set(state.position)
            self.handed.append((*step, "position rows"))
        if state.hold_kept(state.accepted):
            self.handed.append((*step, "kept count"))
        if not (recorded.chosen and state.greedy is recorded.next_ids):
            last = state.greedy.view(self.sequences, -1)[:, state.accepted]  # a view by a host integer: outside every recording
            cursor.ids.view(self.sequences, self.tokens)[:, 0].copy_(last)
            self.handed.append((*step, "window token 0"))

    def _replay_verify(self, force: Optional[torch.Tensor]) -> torch.Tensor:
        """One step of speculative decoding with its verify step as ONE replay -> the pair buffer of the state, which the
        sequence's own two copies wrote in front of its keep.  Where the drafter's passes are recorded too
        (``_draft_replays``), in this order: what a step launched from Python has for free (``_hand_over``, then the
        drafter's part of it); the passes as ONE replay, whose last launch copies the proposals into the window behind
        its token 0; the forced tokens over them, where the step is handed some; the record's copies; the replay of
        the verify step.  Else the passes are launched from Python in front of the hand-over, and the drafted tokens
        are copied into the window from Python.  The record holds what the record of a step launched from Python holds: the window
        as the lookup read it -- copied before the replay, whose last launches write the window's token 0 --, the
        logits and the chosen ids the replay left, the drafter's proposals.  The state is left as that step leaves it,
        and waits for its count (``accept``)."""
        recorded, record, state = self.recorded, self.record, self.state
        window = recorded.cursor.ids.view(self.sequences, self.tokens)
        drafted = self._draft_replays()
        python = self.python_calls
        if drafted is None:  # the passes launched from Python, block call by block call, then the writer and the window
            proposals = self._draft()
            self._hand_over()
            window[:, 1:].copy_(proposals if force is None else force)
        else:  # the writer, then the passes as ONE replay, whose last launch copies the proposals into the window
            self._hand_over()
            proposals = self._replay_draft(drafted)
            if force is not None:
                window[:, 1:].copy_(force)
        kept = record.count < record.inputs.shape[0]
        if kept:
            record.proposals[record.count].copy_(proposals)
            record.inputs[record.count].copy_(recorded.cursor.ids)
        recorded.replay(state)
        state.hidden, state.greedy = recorded.hidden, recorded.next_ids  # what the step leaves on the state, as from Python
        state.verify_steps += 1
        state.slots.held = None  # the sequence wrote the kept-count row by its own count, which the host is told with ``accept``
        if kept:
            record.outputs[record.count].copy_(recorded.next_ids)
            record.logits[record.count].copy_(recorded.logits)
            record.accepted.append(None)
        record.count += 1
        self._calls += recorded.calls
        self._report.mixed = (None if recorded.launches is None else recorded.launches["launches"], self.python_calls - python)
        # the passes were a replay too: what that sequence holds, as the installation states it (0: not stated); else None
        self._report.drafted = None if drafted is None else 0 if drafted.launches is None else drafted.launches["launches"]
        self._drafted = drafted
        return state.pair

    def _feed_replayed(self, ids: torch.Tensor) -> torch.Tensor:
        """``_feed`` of a session that replays its prompt's step: the drafter's pass over the position in front, launched
        from Python, then one replay."""
        self._fill(ids)
        return self._replay_prompt(ids)

    def _prompt_replays(self) -> bool:
        """Whether the next decode step of the prompt of a session with a drafter is a replay: as ``_replays``, where
        the prompt's step is recorded on the present state."""
        if self.drafter is None or not self._replays() or self.prompt_reason:
            return False
        return self.recorded_prompt is not None and self.recorded_prompt.state is self.state

    def _replay_prompt(self, ids: torch.Tensor) -> torch.Tensor:
        """One decode step of the prompt as one replay of the recorded prompt step, as ``_replay`` is of the plain
        step: in front of it what the step launched from Python has for free -- the capacity, the state in front
        of its first verify step (``DecodeState.prompt_layers``), the ids handed over, the cursor at the state's
        position.  Returns the ids the token choice left, the tensor the state keeps too."""
        self._fits(1)
        state = self.state
        state.prompt_layers()  # behind a verify step a prompt step is a ValueError, replayed or not
        recorded, record = self.recorded_prompt, self.prompt_record
        kept = record.count < record.inputs.shape[0]
        recorded.feed(ids)
        if kept:
            record.inputs[record.count].copy_(ids)
        if recorded.replay(state):
            self.handed.append(("prompt", record.count, "position rows"))
        state.position += 1
        state.hidden, state.greedy = recorded.hidden, recorded.next_ids
        if kept:
            record.outputs[record.count].copy_(recorded.next_ids)
            record.logits[record.count].copy_(recorded.logits)
            record.accepted.append(0)
        record.count += 1
        self._calls += recorded.calls
        self._report.prompt_replayed = True
        return recorded.next_ids

    def read_tail(self) -> Optional[tuple]:
        """Behind a replayed request, the step's own tail, which no recomputation from Python sees: ``(ids, rows,
        position)`` -- whether the ids buffer holds the ids the last replay chose (its own copy of them), whether the
        position rows stand at the state's position (its own adds), and that position.  Kept on the session
        (``tail``) for the checks' line; ``None`` where the request was not replayed.  Host reads: behind a request,
        in front of anything that replays again -- and of any write of the caller's to the tensor the last step
        returned, which is that buffer."""
        recorded = self.recorded
        if self.mixed and recorded is not None and recorded.state is self.state:
            return self._read_verify_tail()
        if not self.replays or recorded is None or recorded.state is not self.state:
            return None
        cursor = recorded.cursor
        ids = bool(recorded.chosen) and cursor.ids.tolist() == recorded.next_ids.tolist()
        self.tail = (ids, cursor.position == self.state.position and cursor.holds(), self.state.position)
        return self.tail

    def _read_verify_tail(self) -> tuple:
        """``read_tail`` behind a request whose verify steps were replays: ``(ids, rows, position)`` -- whether the
        window's token 0 holds the token the run kept last and the kept-count row and the kept rows hold the last
        count; whether the position rows of the verify step stand at the state's position (and those of the prompt's
        step, where the prompt was replayed, behind the prompt); and that position.  Every figure is held to arithmetic
        written out from host integers, never to a row of a table.  The parts are kept by name (``tail_parts``).

        Where the passes of the last step were a replay too, two more parts: the rows of the drafter's first pass
        stand where that step's verify step started, and its one-token rows behind the last pass -- the moves are the
        sequence's own launches.

        The buffers of the verify step hold the end of the request only where its LAST step was a replay.  Behind a
        last step launched from Python (a tap of a check, a traced step) they hold what the last replay left, which
        the next replay is handed over from the host's account (``_hand_over``): those four parts are then not judged
        -- ``ids`` is ``None``, ``rows`` is the prompt's part alone (``None`` where there is none) and ``tail_parts``
        holds no part of the verify step."""
        state, recorded = self.state, self.recorded
        kept, cursor, slots = state.accepted, recorded.cursor, state.slots
        last = state.greedy is recorded.next_ids  # the state stands on what a replay left: the last step was one
        parts = {}
        if last:
            told = not self._open and recorded.chosen  # the last step was told its count: the host's account is the device's
            greedy = recorded.next_ids.view(self.sequences, self.tokens).tolist()
            window = cursor.ids.view(self.sequences, self.tokens).tolist()
            parts = {
                "window token 0": told and [row[0] for row in window] == [row[kept] for row in greedy],
                "kept count": told and slots.kept1.tolist() == [kept + 1] * int(slots.kept1.shape[0]),
                "kept rows": told and state.kept_index.tolist() == [sequence * self.tokens + kept for sequence in range(self.sequences)],
                "position rows": told and cursor.position == state.position and cursor.holds(),
            }
            drafted = self._drafted
            if drafted is not None and drafted.state is state:
                start = state.position - (kept + 1)  # where the last verify step started
                if drafted.wide is not None:
                    parts[DRAFT_ROWS] = told and drafted.wide.position == start and drafted.wide.holds()
                parts[DRAFT_ROW] = told and drafted.row.position == start - 1 + self.draft_tokens and drafted.row.holds()
        prompt = self.recorded_prompt
        if self._report.prompt_replayed and prompt is not None and prompt.state is state and self.prompt_record is not None:
            fed = 0 if self.prompt_record.prompt is None else int(self.prompt_record.prompt.shape[1])
            parts["prompt position rows"] = prompt.cursor.position == fed and prompt.cursor.holds()
        self.tail_parts = parts
        if last:
            ids = parts["window token 0"] and parts["kept count"] and parts["kept rows"]
            rows = parts["position rows"] and parts.get("prompt position rows", True) and parts.get(DRAFT_ROWS, True) and parts.get(DRAFT_ROW, True)
            self.tail = (ids, rows, state.position)
        else:
            self.tail = (None, parts.get("prompt position rows"), state.position)
        return self.tail

    # ------------------------------------------------------------------ run
    def _call(self, name: str, layer: int, *operands):
        self._calls += 1
        self.python_calls += 1
        block = (self.plan if self._running is None else self._running)[name]  # of the plan of the step that is running
        if self.on_demand is not None:  # a weight the load kept without a bf16 copy: this session's blocks get one for this call
            operands = self.on_demand.operands(operands)
        if self.kept_out is not None and name == TOKEN_CHOICE:  # a forced count: the choice reads the logits without the end tokens
            operands = (without(operands[0], self.kept_out), *operands[1:])
        out = self.tap(name, layer, block, operands) if self.tap is not None else block(*operands)
        if self._call_log is not None:  # a traced step: the call site, and what the adapter says served the call it has just made
            self._call_log.append(census.Call(name, layer, self._rows, *block.serving()))
        return out

    def _run(self, plan: blocks.Plan, tokens: int, ids: torch.Tensor) -> tuple:
        """One step of ``plan`` at ``tokens`` tokens per sequence on the session's state: ``(next ids, logits)``.  The caller
        names the plan -- the method that was called decides the kind of step -- and the family's step is told the tokens
        only where they are not the state's own (the decode steps of a prompt on a state of several tokens)."""
        self._fits(tokens)
        self._running, self._rows = plan, self.sequences * tokens
        if tokens == self.state.tokens:
            return self.model.step(self._call, self.weights, self.state, ids)
        return self.model.step(self._call, self.weights, self.state, ids, tokens=tokens)

    def _fits(self, tokens: int) -> None:
        """A step of ``tokens`` tokens per sequence from where the state stands: a ``ValueError`` past the session's capacity."""
        if self.state.position + tokens > self.capacity:
            raise ValueError(f"the session was built for {self.capacity} positions per sequence; build it with a larger capacity")

    def _advance(self, ids: torch.Tensor, accept: Optional[int] = 0, proposals: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One step of this session's plan on the ids of its rows: the decode step, or -- at several tokens per sequence --
        the verify step, after which the state stands ``accept`` tokens behind the first (``None``: the count is told
        later, ``accept``, and the record's entry stays open until then).  With a drafter the step is behind the
        drafter's passes: ``proposals`` are theirs, or -- left out, a replay of recorded ids -- the passes run here."""
        if self.drafter is not None and proposals is None:
            proposals = self._draft()
        next_ids, logits = self._run(self.plan, self.tokens, ids)
        self.record.add(ids, logits, next_ids, accept, proposals)
        if self.tokens > 1 and accept is not None:
            self.state.accept(accept)
        return next_ids

    def _feed(self, ids: torch.Tensor) -> torch.Tensor:
        """One decode step of the prompt of a session built with ``draft_tokens=``: a step of the decode plan on token 0 of
        the state, recorded with the prompt; with a drafter, behind the drafter's pass over the position in front."""
        self._fill(ids)
        next_ids, logits = self._run(self.prefill_plan, 1, ids)
        self.prompt_record.add(ids, logits, next_ids)
        return next_ids

    # ------------------------------------------------------------------ a prompt fed in passes
    def _pass_call(self, name: str, layer: int, *operands):
        """One block call of a prompt pass, served by the plan of the pass that is running.  Not handed to ``tap``: the tap
        of a run's checks is built on the plans of its steps.  A checked pass has a hook of its own (``pass_tap``),
        which makes the call and returns what the pass goes on with.  No call of a pass is logged: a traced pass
        feeds its prompt in front of its window."""
        self._calls += 1
        self.python_calls += 1
        block = self._running[name]
        if self.on_demand is not None:  # the reference of a run's checks: a bf16 copy for this call where the load kept none
            operands = self.on_demand.operands(operands)
        if self.kept_out is not None and name == TOKEN_CHOICE:  # a forced count: the first new token is no end token either
            operands = (without(operands[0], self.kept_out), *operands[1:])
        if self.pass_tap is not None:
            return self.pass_tap(name, layer, block, operands)
        return block(*operands)

    def _pass(self, ids: torch.Tensor, tokens: int) -> torch.Tensor:
        """One prompt pass on the session's state: ``ids`` ``[sequences x tokens]``, sequence by sequence -> the ids behind the
        last token of every sequence.  The plan is the pass's own for that chunk size; the row of the part goes into
        the prompt record: the ids of its last token, the logits and the ids behind it.  With a drafter the pass hands
        over the final-norm rows of all its rows, and the drafter's call over the part comes behind it (``_write``)."""
        self._fits(tokens)
        self._running = self.pass_plan(tokens)
        if self.drafter is None:
            next_ids, logits = self.model.prompt_pass(self._pass_call, self.weights, self.state, ids, tokens)
        else:  # ... and the final-norm rows of every row of the part, for the drafter's cache of its positions
            position = self.state.position
            next_ids, logits, normed = self.model.prompt_pass(self._pass_call, self.weights, self.state, ids, tokens, every_row=True)
            if self.rows_tap is not None:  # a check keeps the rows of the part in books of its own
                self.rows_tap(position, tokens, normed)
            self._write(normed, ids, position, tokens)
        self.prompt_record.add(ids.view(self.sequences, tokens)[:, -1], logits, next_ids)
        return next_ids

    def _write(self, normed: torch.Tensor, ids: torch.Tensor, position: int, tokens: int) -> None:
        """Behind a prompt pass of a session with a drafter: ONE call of the drafter (``drafter.write``) over the positions
        of the part but the last of every sequence -- the final-norm rows the pass left there (``normed``, the rows of
        the pass sequence by sequence) and, for each, the prompt token that follows it (``ids``, the ids of the pass)
        -- from ``position``, where the part begins.  The last position of the part has its pass when the token that
        follows it is known: in front of the next part (``_fill``), or as the first pass of the first step.

        The call runs on its own plan, of its rows per sequence (``write_plan``), and names it for ``_draft_call``
        while it runs: behind a part of two tokens it has one row per sequence and behind a part of the tokens of a
        verify step and one the rows of that step, the two row counts at which a pass of the drafter is served by
        the drafter's plans."""
        rows = normed.unflatten(0, (self.sequences, tokens))[:, :-1].reshape(-1, normed.shape[1])
        following = ids.view(self.sequences, tokens)[:, 1:].reshape(-1)
        with self._writing(tokens - 1):
            self.drafter.write(self._draft_call, self.draft_weights, self.state.draft, rows, following, position)

    @contextlib.contextmanager
    def _writing(self, rows: int):
        """While it is open, a block call of the drafter is one of its call behind a prompt pass, of ``rows`` rows per
        sequence, and is served by that call's plan (``write_plan``): ``_draft_call`` reads the name set here.  Used
        where the call is made (``_write``) and where a check makes it a second time on a cache of its own."""
        self._written = self.write_plan(rows)
        try:
            yield
        finally:
            self._written = None

    def _prompt_step(self, ids: torch.Tensor, python: bool = False) -> torch.Tensor:
        """A part of one token of a prompt that is fed in passes: a decode step of the session's own plan -- one replay
        where the session replays its step, unless ``python`` asks for the step launched from Python -- whose row goes
        into the prompt record."""
        if not python and self._replays():
            return self._replay(ids, self.prompt_record)
        next_ids, logits = self._run(self.plan, 1, ids)
        self.prompt_record.add(ids, logits, next_ids)
        return next_ids

    def _feed_parts(self, ids: torch.Tensor, parts: Sequence[tuple], python: bool = False) -> torch.Tensor:
        """Feed ``ids`` ``[sequences, tokens]`` in ``parts`` -- ``(position, tokens)`` each, in order, the first where the state
        stands and where ``ids`` begins -- and return the ids behind the last part.  A part of two tokens or more is
        one prompt pass on one copy of its ids, sequence by sequence; a part of one token is a decode step
        (``_prompt_step``; ``python``: launched from Python, for the passes of the checks and of a traced pass).
        Every part writes its row into the prompt record and its ``(position, tokens)`` into the record's parts; a record
        that keeps rows and has too few for these parts is given them here, in front of the first part.

        With a drafter every part but the first of a prompt begins with the drafter's pass over the position in front
        of it (``_fill``), which reads the final-norm row the part before left: in front of a pass, because a pass
        writes its own last row into the buffer that row stands in (``state.pass_hidden``).  A part of one token of
        a session built with ``draft_tokens=`` is the decode step of the prompt, on the prompt's decode plan
        (``_feed``; one replay where that step is recorded on the present state), and never ``_prompt_step``, whose
        plan is the verify step's there."""
        record = self.prompt_record
        rows = int(record.inputs.shape[0])
        if rows and record.count + len(parts) > rows:  # a prompt fed in more calls than the record was made for
            grown = Record(record.count + len(parts), self.sequences, self.model.geometry.vocab, self.device)
            for mine, theirs in ((grown.inputs, record.inputs), (grown.outputs, record.outputs), (grown.logits, record.logits)):
                mine[: record.count].copy_(theirs[: record.count])
            grown.count, grown.accepted, grown.prompt, grown.parts, grown.calls = record.count, record.accepted, record.prompt, record.parts, record.calls
            self.prompt_record = grown
        start, next_ids = parts[0][0], None
        for position, tokens in parts:
            chunk = ids[:, position - start : position - start + tokens]
            if tokens > 1:
                if self.drafter is not None:  # in front of the pass, which writes its own last row where this pass reads the row before
                    self._fill(chunk[:, 0].contiguous())
                next_ids = self._pass(chunk.reshape(-1), tokens)
            elif self.draft_tokens is not None:  # the decode step of the prompt: the session's own plan is its verify step's
                first = chunk[:, 0].contiguous()
                next_ids = self._feed(first) if python or not self._prompt_replays() else self._feed_replayed(first)
            else:
                next_ids = self._prompt_step(chunk[:, 0].contiguous(), python)
            self.prompt_record.parts.append((position, tokens))
        return next_ids

    def _prefill_passes(self, ids: torch.Tensor) -> torch.Tensor:
        """``prefill`` on route ``prompt-pass``: the tokens of the call in parts from where the state stands
        (``prompt_chunks``).  The session keeps the whole prompt, the parts it was fed in and one row per part
        (``prompt_record``): a prompt fed in several calls is one prompt, with the parts of its calls.  A prompt comes
        before the first step: behind one the kept prompt would no longer be what the state stands on, and that is a
        ``ValueError``, as is a call that ends past the capacity -- both in front of the first launch."""
        record, state = self.prompt_record, self.state
        fed = 0 if record.prompt is None else int(record.prompt.shape[1])
        if state.position != fed:
            raise ValueError(
                f"route {PROMPT_PASS} feeds the prompt of a session before its first step: this session stands at position {state.position} behind a "
                f"prompt of {fed} tokens"
            )
        self._fits(int(ids.shape[1]))
        parts = prompt_chunks(state.position, int(ids.shape[1]), self.pass_chunk, self.pass_model.page)
        if self.drafter is not None:  # the plans of every part: a call of the drafter with a block off its chain is refused here, and fed nothing
            for tokens in dict.fromkeys(tokens for _, tokens in parts if tokens > 1):
                self.pass_plan(tokens)
                self.write_plan(tokens - 1)  # ... of its pass and of the drafter's call behind it
        record.prompt = ids if record.prompt is None else torch.cat([record.prompt, ids], dim=1)
        record.calls.append(int(ids.shape[1]))
        self._report.prompt_tokens = int(record.prompt.shape[1])
        self._report.prefill_route, self._report.prefill_parts = "prompt pass", parts_text([*record.parts, *parts])
        return self._feed_parts(ids, parts)

    # ------------------------------------------------------------------ the drafter's passes
    def _draft_call(self, name: str, index: int, *operands):
        """One block call of a draft pass, served by the drafter's plan of the call's rows; ``index`` is the pass, where a
        step has the layer.  The rows are those of the call's first operand (a quantised operand follows a call at its
        row count): the body of the first pass behind a verify step has that step's rows and is served by the plan that
        was resolved, and made its first launches, at them.  Handed to ``draft_tap`` where the checks of a run set one --
        a tap of the drafter's own plans, never the step's ``tap``, which is built on the model's.

        A block call of the drafter's call behind a prompt pass is served by the plan that call named (``_write``),
        whatever its rows: they can be those of a pass.  It is no call of a pass, no block of the drafter's own
        plan was called by it (``draft_called``), and it is not handed to ``draft_tap``."""
        self._calls += 1
        self.python_calls += 1
        if isinstance(operands[0], torch.Tensor):
            self._draft_rows = int(operands[0].shape[0])
        if self._written is not None:
            block = self._written[name]
        else:
            self.draft_called.add(name)
            first = self.draft_first_plan is not None and self._draft_rows == self.sequences * self.tokens
            block = (self.draft_first_plan if first else self.draft_plan)[name]
        # the tap is built on the drafter's own plans: a block of the call behind a pass is a chain of another table and is not handed to it
        tapped = self.draft_tap is not None and self._written is None
        out = self.draft_tap(name, index, block, operands) if tapped else block(*operands)
        if self._call_log is not None:  # a traced step: at the rows of the call
            self._rows = self._draft_rows
            self._call_log.append(census.Call(name, index, self._rows, *block.serving()))
        return out

    def _fill(self, ids: torch.Tensor) -> None:
        """In front of a prompt step of a session with a drafter: one pass of the drafter (its body) over the position in
        front of this one -- the final-norm row the step before left, and this step's token, which is the token that
        follows it -- at one row per sequence.  The first prompt step has no position in front of it; the pass over the
        last prompt position is the first pass of the first step, which needs the first new token.  On route
        ``prompt-pass`` the same in front of every part: the row is the one the part before left, and the token the
        first of this part."""
        state = self.state
        if self.drafter is not None and state.hidden is not None:
            self.drafter.body(self._draft_call, self.draft_weights, state.draft, state.hidden, ids, state.position - 1)

    def _draft(self) -> torch.Tensor:
        """The drafter's passes of a step -> its proposals ``[sequences, draft_tokens]`` int32 on the device.  It is handed
        what the step before left: every final-norm row of that step and the greedy id after each (one row behind the
        prompt, ``tokens`` behind a verify step), the position of that step's first row, and how many drafted tokens the
        run kept of it -- one host integer, the row the passes go on from."""
        state, kept = self.state, self.state.accepted
        self._behind_prompt()
        return self.drafter.draft(
            self._draft_call, self.draft_weights, state.draft, state.hidden, state.greedy, state.position - (kept + 1), kept, self.draft_tokens
        )

    def _behind_prompt(self) -> None:
        """A step of a session with a drafter stands behind its prompt: a ``ValueError`` in front of it, where no step has
        left a final-norm row."""
        if self.state.hidden is None:
            raise ValueError("the first step of a session with a drafter drafts behind the last prompt position: feed the prompt first (Session.prefill)")

    def _speculative_step(self, force: Optional[torch.Tensor], accept: Optional[int]) -> torch.Tensor:
        """One step of speculative decoding: the drafter's passes; the window -- the greedy token the run kept last, then
        the proposals (``force``: these drafted tokens in their place) --; the verify step on it; -> the pair ``[sequences,
        2, tokens]`` of the window and the greedy id after each of its tokens.  The window and the pair are one
        concatenation each; nothing is read."""
        proposals = self._draft()
        self._drafted = None
        last = self.state.greedy.view(self.sequences, -1)[:, self.state.accepted : self.state.accepted + 1]  # a view by a host integer
        window = torch.cat([last, proposals if force is None else force], dim=1)
        next_ids = self._advance(window.reshape(-1), accept, proposals)
        return torch.stack([window, next_ids.view(self.sequences, self.tokens)], dim=1)

    def _closed(self, what: str) -> None:
        """``what`` replays steps with their kept counts: a ``ValueError`` while the last verify step waits for its count."""
        if self._open:
            raise ValueError(
                f"{what} replays every step with its kept count; the last verify step of this session has not been told its count (Session.accept)"
            )

    def _decode_only(self, what: str) -> None:
        if self.tokens > 1:
            raise ValueError(
                f"{what} feeds one token per sequence; a step of this session feeds {self.tokens} (Session.verify).  The decode step is a "
                "row of another plan: a second session on these weights (share=), planned with this one"
            )

    def prefill(self, prompts: List[torch.Tensor]) -> torch.Tensor:
        """Feed one prompt per sequence and return the first new ids ``[sequences]`` on the GPU.  Route ``decode-step``: every
        prompt token goes through the decode step, one step per token, so the prompts of one run have one length.
        Route ``prompt-pass``: the call is fed in parts, each of two tokens or more as ONE prompt pass over all its
        tokens and a part of one token as a decode step (``_prefill_passes``); the prompts have one length there too,
        and the session keeps the prompt whole, with its parts (``prompt_record``).

        On a session built with ``draft_tokens=`` these are steps of its decode plan on token 0 of its state: they come
        before its first verify step (a ``ValueError`` behind one), and the prompt is kept whole for the replays of the
        checks and of the traced pass (``prompt_record``).  On route ``prompt-pass`` such a session has a drafter: its
        passes run on token 0 of that state, and the drafter's cache of a part is written by one call behind its pass."""
        if self.draft_tokens is None:
            self._decode_only("Session.prefill")
        elif self.state.verify_steps:
            raise ValueError("the prompt of a session built with draft_tokens= is fed before its first verify step")
        if len(prompts) != self.sequences:
            raise ValueError(f"this session has {self.sequences} sequences; got {len(prompts)} prompts")
        lengths = {int(p.numel()) for p in prompts}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError(f"route {self.prefill_route} feeds the prompts in lockstep: they need one non-zero length; got {sorted(lengths)}")
        self._prefill_start = now()
        ids = torch.stack([p.to(torch.int32) for p in prompts]).to(self.device)
        self._report.text_path["to_device"] = now() - self._prefill_start
        if self.pass_model is not None:  # route prompt-pass: the call in parts, a part of two tokens or more as one pass
            return self._prefill_passes(ids)
        self._report.prompt_tokens = ids.shape[1]
        self._report.prefill_route = "decode step"
        feed = self._advance
        if self.draft_tokens is not None:
            fed = self.prompt_record.prompt  # a prompt fed in parts is one prompt: the replays feed all of it
            self.prompt_record.prompt = ids if fed is None else torch.cat([fed, ids], dim=1)
            self._report.prompt_tokens = self.prompt_record.prompt.shape[1]
            feed = self._feed_replayed if self._prompt_replays() else self._feed
        elif self._replays():  # one copy of the token into the ids buffer and one replay per prompt token
            feed = self._replay
        next_ids = None
        for t in range(ids.shape[1]):
            next_ids = feed(ids[:, t].contiguous())
        return next_ids

    def step(self, ids: torch.Tensor) -> torch.Tensor:
        """One decode step for every sequence: the ids to feed ``[sequences]`` -> the next ids ``[sequences]``, on the GPU.
        The ids handed over are fed whatever they are.  On a session that records its step this is one replay, and
        the tensor returned is the session's ids buffer: the next step reads the ids it is fed from it and writes
        the ids it chooses into it.  Handed back, it is fed as it then is, changed in place or not; any other tensor
        is copied into it.  A caller that keeps the ids of a step past the next one copies them."""
        if self.drafter is not None:
            raise ValueError(
                "behind its prompt a session with a drafter runs steps of speculative decoding (Session.speculate); a decode step behind a keep is not built"
            )
        if self.draft_tokens is not None:
            raise ValueError(
                "behind its prompt a session built with draft_tokens= runs verify steps (Session.verify); a decode step behind a keep is not built"
            )
        self._decode_only("Session.step")
        replays = self._replays()  # in front of the clock: the first replay of a state records the step
        self._report.clock.mark_launch()
        return self._replay(ids) if replays else self._advance(ids)

    def verify(self, ids: torch.Tensor, accept: Optional[int] = None) -> torch.Tensor:
        """One verify step for every sequence: ``ids`` ``[sequences, tokens]`` on the GPU -- per sequence the token the run
        kept last and the tokens drafted behind it -- -> the next ids ``[sequences, tokens]``: at ``[i, t]`` the greedy
        token after token ``t`` of sequence ``i``, given the tokens in front of it.  One launch sequence for all rows
        (sequences x tokens); the recurrent state after every token is written to a slot of its own.

        ``accept`` says how many of the tokens behind the first the run keeps, 0 .. tokens - 1, one number for the fixed
        set of sequences (so the attention caches keep one position): the state then stands at that token, and the next
        step goes on ``accept + 1`` positions later.  Which tokens are kept is the caller's rule (a speculative loop
        keeps a drafted token while it equals the greedy token in front of it); this method compares nothing.  Nothing
        is read to the host and nothing is copied for it: the one host read of a step is the caller's (``read``).

        On a session built with ``draft_tokens=`` the count may be left out: the step runs, the caller reads its greedy
        ids and says how many drafted tokens it keeps with ``accept``; the next ``verify`` before that is a ``ValueError``.
        On a session built with ``tokens=`` the count is part of the step.  A session with a drafter refuses this method
        (a ``ValueError``): its step is ``speculate``, which runs the drafter's passes in front of the verify step."""
        if self.tokens == 1:
            raise ValueError("Session.verify is the step of a session built for several tokens per sequence (tokens=); this session's step is Session.step")
        if self.drafter is not None:
            raise ValueError(
                "the step of a session with a drafter is Session.speculate (force= verifies the caller's drafted tokens): "
                "a verify step without the drafter's passes in front of it would leave the drafter's cache without its positions"
            )
        if tuple(ids.shape) != (self.sequences, self.tokens):
            raise ValueError(
                f"a verify step of this session takes ids [{self.sequences}, {self.tokens}] (sequences, tokens per sequence); got {tuple(ids.shape)}"
            )
        waits = accept is None and self.draft_tokens is not None  # the count follows the host read (``accept``)
        if not waits and (isinstance(accept, bool) or not isinstance(accept, int) or not 0 <= accept < self.tokens):
            raise ValueError(f"a verify step of {self.tokens} tokens per sequence keeps 0 to {self.tokens - 1} tokens behind the first; got accept={accept!r}")
        if self._open:
            raise ValueError("the step before this one has not been told how many of its tokens are kept (Session.accept)")
        self._report.clock.mark_launch()
        next_ids = self._advance(ids.to(torch.int32).reshape(-1), accept).view(self.sequences, self.tokens)
        self._open = waits
        if not waits:
            self.record.accepted_all.append(accept)
        return next_ids

    def speculate(self, force: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One step of speculative decoding on a session with a drafter -> ``[sequences, 2, tokens]`` int32 on the GPU:
        ``[:, 0]`` the window that was verified -- the token the run kept last, then the drafted tokens -- and ``[:, 1]``
        the greedy token after each of them.  In order: the drafter's ``draft_tokens`` passes (the first over the rows
        of the step before, the others on the drafter's own row and proposal), the window, one verify step, the pair.

        ``force`` ``[sequences, draft_tokens]`` int32 on the GPU: the drafted tokens to verify in the place of the
        drafter's.  The drafter runs all the same, and its own proposals are in the record (``record.proposals``).

        It reads nothing and compares nothing: the caller reads the pair (``read``: the ONE host read of the step),
        counts the kept drafted tokens (``sampling.accepted``) and says so (``accept``); a second step before that is a
        ``ValueError``.  So is a step in front of the prompt, and a session without a drafter: its caller builds the
        window and calls ``verify``.

        On a session that records its verify step the verify step is ONE replay behind the drafter's passes, and the
        pair returned is the state's pair buffer, which the next step writes: the caller reads it through ``read``,
        once, before the next step.  The replay has formed the kept count itself and moved on by it; ``accept`` is
        then the host's record of that count, and a ``ValueError`` for any other."""
        if self.drafter is None:
            raise ValueError(
                "Session.speculate drafts the tokens of its step: it needs a drafter (drafter=); without one the caller builds the window and calls Session.verify"
            )
        if self._open:
            raise ValueError("the step before this one has not been told how many of its tokens are kept (Session.accept)")
        if force is not None and (tuple(force.shape) != (self.sequences, self.draft_tokens) or force.dtype != torch.int32):
            raise ValueError(
                f"force is the drafted tokens of the step, int32 [{self.sequences}, {self.draft_tokens}] (sequences, draft tokens); "
                f"got {force.dtype} {tuple(force.shape)}"
            )
        self._behind_prompt()  # a refused step runs nothing and leaves nothing: no pass, no entry of the record, no mark on the report's clock
        self._fits(self.tokens)  # before the passes: a step past the capacity writes nothing, the drafter's cache included
        replays = self._replays()  # in front of the clock: the first replay of a state records the step
        self._report.clock.mark_launch()
        pair = self._replay_verify(force) if replays else self._speculative_step(force, None)
        self._open = True
        self._replayed_open, self._pair_read = replays, None
        self.record.forced += force is not None
        return pair

    def accept(self, count: int) -> None:
        """Say how many drafted tokens the verify step that has just run keeps -- the step of ``verify`` given no count, or of
        ``speculate`` --: one whole number, 0 .. tokens - 1, for the fixed set of sequences.  The state then stands at
        that token and the record of the step holds the count.  It launches nothing and copies nothing.

        One count for several sequences is exactly greedy for every sequence only if it is the smallest count of the
        set -- a larger one keeps a token some sequence did not accept -- and that is the count ``sampling.accepted``
        returns from the host read of the step.  ``ValueError`` when no step waits for a count (``verify`` was given
        one, or no step has run).

        Behind a replayed verify step the count is the device's already: the step formed it by the same rule and moved
        on by it.  ``accept`` then records it on the host, and is a ``ValueError`` where the session did not read the
        pair of that step (``read`` was not handed the tensor ``speculate`` returned) or where the count is not the
        rule's on that pair: nothing is written, and the session stays open."""
        if not self._open and self.drafter is not None:  # the step such a session was asked for is speculate
            raise ValueError("no step of this session waits for its kept count: Session.accept follows a Session.speculate (a session with a drafter)")
        if not self._open:
            raise ValueError(
                "no verify step of this session waits for its kept count: Session.accept follows a Session.verify that was given none "
                "(a session built with draft_tokens=)"
            )
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count < self.tokens:
            raise ValueError(f"a verify step of {self.tokens} tokens per sequence keeps 0 to {self.tokens - 1} tokens behind the first; got accept={count!r}")
        if self._replayed_open:  # the replay moved on by its own count: the host records it, and no other
            if self._pair_read is None:
                raise ValueError(
                    "the verify step that has just run was a replay, which kept its count itself and moved on by it: the session holds the count "
                    "it is told to the pair of that step, and was not handed it to read (Session.read of the tensor Session.speculate returned)"
                )
            rule = accepted([window for window, _ in self._pair_read], [greedy for _, greedy in self._pair_read])
            if count != rule:
                raise ValueError(
                    f"the verify step that has just run was a replay, which kept {rule} drafted token{'' if rule == 1 else 's'} by the greedy rule "
                    f"and moved on by that count; got accept={count!r}"
                )
        if self.record.count <= len(self.record.accepted):  # the step is among the recorded ones: its entry was left open
            self.record.accepted[self.record.count - 1] = count
        self.state.accept(count)
        self._open = False
        self.record.accepted_all.append(count)
        if self._replayed_open:  # the host's accounts follow what the sequence's own last launches did
            recorded = self.recorded
            recorded.cursor.position, self.state.slots.held, recorded.chosen = self.state.position, count, True
            self._replayed_open = False

    def read(self, ids: torch.Tensor) -> List[int]:
        """The one host read of a step: the chosen ids, 4 bytes per sequence -- or the pair of a step of speculative decoding
        (``speculate``), 8 bytes per token of a sequence.  The list is the caller's own: of the pair of a replayed step
        the session keeps a copy for the count ``accept`` holds and, in a request that keeps its steps for the checks,
        a second one for them (``pairs_read``), so an edit of what is returned moves neither.  A request that keeps
        nothing for the checks (``reset(recorded=False)``: a timed request) holds the one pair and no history."""
        tokens = ids.tolist()
        if self._replayed_open and self.state is not None and ids is self.state.pair:  # the pair of a replayed step: kept for ``accept``
            self._pair_read = [[list(row) for row in sequence] for sequence in tokens]
            if self.record.inputs.shape[0]:  # ... and for the checks of a request that records its steps
                self.pairs_read.append([[list(row) for row in sequence] for sequence in tokens])
        if not self._report.clock.ids and not self._report.clock.launch:
            self._report.prefill_seconds = now() - self._prefill_start
        else:
            self._report.clock.mark_ids()
        return tokens

    def trace(self, steps: int = 32, records: Optional[bool] = None) -> None:
        """The traced pass of the report: replay the first ``steps`` recorded inputs of this run from a zero state under the
        profiler, each step ending in the host read of its ids, as in the loop.  The run's own state and record are put
        back afterwards, and with them what the last step of the run replayed for its drafter's passes
        (``draft_passes``).  Where kernel activity records cannot be had the report says why.

        With ``records`` (default: the session's ``check_kernels``) the pass also keeps ``self.traced`` for the kernel check:
        the sites of a step with what the entries state about their launches, read before the first traced step; the log
        of every block call of every traced step; and the launch records of the pass, cut into steps -- or why there are
        none.

        On a session built with ``draft_tokens=`` the traced steps are its verify steps: the pass first replays the whole
        prompt from a zero state WITHOUT the profiler, up to the host read that ends a prompt, then the first ``steps``
        recorded verify steps with their kept counts under it.  The launch records are those of verify steps alone, held
        against the verify plan; the kernels of the prompt's decode steps are not observed.

        On a session that fed its prompt in passes (route ``prompt-pass``) the record holds the steps behind the prompt:
        the pass first feeds the kept prompt from a zero state by the same route, in the parts the run fed it in and
        launched from Python, WITHOUT the profiler and ended by the host read that ends a prompt; the traced steps are
        then the first ``steps`` steps behind the prompt, and the kernels of the prompt's passes are not observed.  Where
        the run replayed its steps the prompt is fed the same way on the run's own state too, so the replays of the
        pass stand at the positions of the traced steps they are held against.  A session with a drafter feeds it as
        its run did: the drafter's pass in front of every part, its one call behind every pass, a part of one token
        as the decode step of the prompt -- all in front of the window, and none of it observed.

        On a session that replayed its request the pass runs ``REPLAYED_TRACED`` steps more: the first traced steps
        again as replays of the recorded step, on the run's own state from zero (saved before, written back after).
        The report then has the GPU-busy figure and the launches of both forms (``Trace.replayed``), and the launch
        records of the replays are kept beside those of the steps launched from Python (``Traced.replayed``).

        With a drafter a traced step is the step ``speculate`` runs launched from Python, fed the recorded drafted
        tokens: the passes, the window, the verify step and the pair, ended by the host read of the pair.  The replays
        of a session that recorded its verify step are not traced, and its report prints the GPU-busy figure of the
        traced steps with nothing set against the period of its own.  The sites of such a step are, for
        every pass, the drafter's wiring with the pass's number in the place of the layer, then the model's; the window's
        concatenations are this loop's host path, listed at the last call of the last pass where that call is an exact
        kernel (``census.passes``).  The passes over the prompt run in front of the window, untraced, with the prompt."""
        if self.on_demand is not None:  # the reference of a run's checks: its calls carry the copies it makes, which no step of a run does
            raise ValueError(
                "a session that makes bf16 copies of its weights per call (on_demand) is the reference of a run's checks; its steps are not traced"
            )
        records = self.check_kernels if records is None else bool(records)
        passes = []
        if records and self.drafter is not None:  # the body of the first pass at both of its row counts, where the session has both plans
            passes = census.passes(self.draft_plan, self.drafter, self.draft_tokens, first=self.draft_first_plan)
        sites = passes + census.expected(self.plan, self.model) if records else []
        self._closed("a traced pass")
        count = min(steps, self.record.count, self.record.inputs.shape[0])
        if count < 1:
            self._report.trace_missing = "needs a recorded step on a CUDA device"
            if self.draft_tokens is not None:  # the prompt's decode steps are replayed in front of the pass, never traced
                self._report.trace_missing = "needs a recorded verify step behind the prompt on a CUDA device"
            if records:
                self.traced = census.Traced(sites, [], missing=self._report.trace_missing, rows=self.sequences * self.tokens)
            return
        inputs, accepted, calls = self.record.inputs[:count], list(self.record.accepted[:count]), self._calls
        kept = (self.state, self.record, self.prompt_record)
        # what the last step of the run replayed for its drafter's passes: a traced step, launched from Python, replays none and says so
        drafted = self._drafted
        prompt = None if self.prompt_record is None else self.prompt_record.prompt
        parts = [] if self.prompt_record is None else list(self.prompt_record.parts)  # of a prompt that was fed in passes
        # a session that replayed its request: the first of the traced steps once more as replays, in the same pass, on the
        # run's own state -- the one the sequence was recorded on -- from zero; what that state held is saved and written back
        own, live = self.state, self.recorded
        # (a session with a drafter traces its steps launched from Python alone: its replays are not traced)
        tail = min(REPLAYED_TRACED, count) if self.replays and self.drafter is None and live is not None and live.state is own else 0
        saved = own.snapshot() if tail else None
        if tail:  # in front of the profiler: the traced replays then hold a step's launches and nothing of this
            own.clear()
            live.cursor.set(0)
        self.state = self._fresh_state()
        self.record = self._record(0)
        self.prompt_record = self._prompt_record(0)
        call_log: List[list] = []
        launches: list = []

        def step(i: int) -> None:
            if i >= count:  # the tail: step ``i - count`` again, by replay, ended by its host read
                self.state, self._call_log = own, None
                self._replay(inputs[i - count]).tolist()
                return
            if records:
                self._call_log = []
                call_log.append(self._call_log)
            if self.drafter is None:
                self._advance(inputs[i], accepted[i]).tolist()
            else:  # the step as ``speculate`` runs it, on the recorded drafted tokens; the host read is the pair's
                self._speculative_step(inputs[i].view(self.sequences, self.tokens)[:, 1:], accepted[i]).tolist()

        try:  # the device is trace_steps' to decline: what is swapped here is put back whatever it does
            if prompt is not None and self.pass_model is not None:  # ... fed by the run's route, in the parts the run fed it in, ended by its host read
                if tail:  # ... and on the run's own state as well, from zero: the replays of the tail stand behind the prompt, as the traced steps do
                    fresh, self.state = self.state, own
                    self._feed_parts(prompt, parts, python=True)
                    self.state = fresh
                self._feed_parts(prompt, parts, python=True).tolist()
            elif prompt is not None:  # the prompt of the traced steps, from the zero state: in front of the profiler, in no record of it
                for t in range(prompt.shape[1]):
                    next_ids = self._feed(prompt[:, t].contiguous())
                    # ... ended as the loop ends a prompt, by the host read of its last ids: none of its kernels is in flight when the window opens
                    if t + 1 == prompt.shape[1]:
                        next_ids.tolist()
            more = {"tail": tail} if tail else {}  # a pass without replays is asked for as it always was
            if records:
                self._report.trace, self._report.trace_missing = trace_steps(step, count, self.device, records=launches, **more)
            else:
                self._report.trace, self._report.trace_missing = trace_steps(step, count, self.device, **more)
        finally:
            (self.state, self.record, self.prompt_record), self._calls, self._call_log = kept, calls, None
            self._drafted = drafted  # of the run's own state, with it: ``draft_passes`` and the drafter's parts of ``read_tail`` read it
            if saved is not None:
                own.restore(saved)
        if records:
            self.traced = census.Traced.of(sites, call_log, launches, count, self._report.trace_missing, self.sequences * self.tokens, **more)
            if tail:  # what the recorded step launches behind its blocks: the copy of the chosen ids, the position updates
                self.traced.own_tail = (1, live.cursor.launches())

    def trace_request(self, step, steps: int) -> None:
        """The traced steps of a request that is running (the performance mode's traced request): ``step(i)`` for ``i`` in
        ``range(steps)`` under the profiler, with launch records.  ``step`` is the caller's own loop body -- one
        ``Session.step`` from where the state stands and its host read (``read``) -- so a traced step is launched as the
        untraced steps of the request were.  Unlike ``trace`` nothing is replayed, swapped or put back: the state, its
        allocations and the ids are the request's own, and the prompt in front of the traced steps is the caller's, fed
        untraced and closed by its host read.  It keeps what ``trace`` keeps for the kernel check (``self.traced``: the
        sites of a step, one call log per traced step, the launch records cut into steps, or why there are none)."""
        self._decode_only("Session.trace_request")
        if self.on_demand is not None or self.draft_tokens is not None:  # the reference of a run's checks, as in ``trace``; a session behind a prompt
            raise ValueError("Session.trace_request traces decode steps of a session that runs on its own weights (no on_demand, no draft_tokens)")
        sites = census.expected(self.plan, self.model)
        call_log: List[list] = []
        launches: list = []

        def logged(i: int) -> None:
            self._call_log = []
            call_log.append(self._call_log)
            step(i)

        try:
            self._report.trace, self._report.trace_missing = trace_steps(logged, steps, self.device, records=launches)
        finally:
            self._call_log = None
        self.traced = census.Traced.of(sites, call_log, launches, steps, self._report.trace_missing, self.sequences)

    def trace_replays(self, step, steps: int) -> tuple:
        """The replayed steps of a request that is running, under the profiler: ``step(i)`` for ``i`` in ``range(steps)``, the
        caller's own loop body -- one ``Session.step``, which is one replay, and its host read.  For a caller that has
        traced the same steps launched from Python (``trace_request``): the launch records of the replays are kept
        beside those (``Traced.replayed``), so the kernel check holds the recorded step to the step launched from
        Python, launch by launch.  Returns ``(timing.Trace, "")`` of the replayed steps, or ``(None, reason)`` where
        their records cannot be had.  ``ValueError`` on a session whose present state has no recorded step, or that
        has traced no request."""
        self._decode_only("Session.trace_replays")
        if self.recorded is None or self.recorded.state is not self.state or self.python_reason:
            raise ValueError("Session.trace_replays traces replays of the recorded step: this session's present state has none")
        if self.traced is None:
            raise ValueError("Session.trace_replays follows a traced request of steps launched from Python (Session.trace_request), which it is held against")
        launches: list = []
        trace, missing = trace_steps(step, steps, self.device, records=launches)
        cut, _ = census.split_steps(launches)
        self.traced.replayed = cut if launches and len(cut) == steps else []
        self.traced.own_tail = (1, self.recorded.cursor.launches())
        return trace, missing

    def new_report(self) -> None:
        """A fresh report for the next prompt set of this session; the block calls per step stay the session's."""
        calls = self._report.calls_per_step
        self._report = self._new_report()
        self._report.calls_per_step = calls

    def _new_report(self) -> Report:
        reduced = bool(getattr(self.model, "reductions", ()))
        return Report(self.model.name, reduced=reduced, tokens=self.tokens, draft_tokens=self.draft_tokens, drafter=self.drafter is not None)

    def report(self) -> Report:
        """The report of this session's run.  The bytes of a step are the family's arithmetic for a decode step (one embedding
        row, one recurrent state and three history columns per sequence): a session of several tokens per sequence states
        none, and its report says so, as it does of the first-token line and of the rate (``timing.Report``).  A session
        with a drafter states the bytes of its step -- the verify step's arithmetic at its tokens per sequence and a draft
        pass's, ``draft_tokens`` times, each with the weights in the format the blocks of its own plan read -- and the
        counts its steps kept (``Report.accepted``; ``Report.scheduled``: some step verified drafted tokens of the
        caller's), as the record of the run has them."""
        if self.drafter is not None and self.state is not None:
            # the weights a block of the verify plan multiplies on the stored format are read there, not as a copy
            stored = tuple(label for label, _, _, _, block in self.plan.parts() if getattr(block, "stored_weights", False))
            read = {"stored": stored} if stored else {}
            self._report.bytes = self.model.bytes_per_step(self.sequences, self.state.position, tokens=self.tokens, **read)
            # ... and so are those a block of the drafter's plan multiplies on it: one row serves a block in every pass of the run
            # (asked of a drafter only where its plan has such a block)
            stored = tuple(name for name, block in self.draft_plan.items() if getattr(block, "stored_weights", False))
            read = {"stored": stored} if stored else {}
            self._report.pass_bytes = self.drafter.bytes_per_pass(self.state.position, **read)
            self._report.accepted, self._report.scheduled = list(self.record.accepted_all), bool(self.record.forced)
        if hasattr(self.model, "bytes_per_step") and self.state is not None and self.tokens == 1:
            # a block of this session's plan that multiplies on the stored format reads its weight there, not as a copy
            # (asked of a family's model only where the plan has such a block)
            stored = self.stored_weights(own=True)
            read = {"stored": stored} if stored else {}
            self._report.bytes = self.model.bytes_per_step(self.sequences, self.state.position, **read)
        return self._report
