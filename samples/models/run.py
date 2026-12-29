# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model sample's program: the dense Qwen 3.5-architecture model in one process, text in, text out.  A plain run
decodes one token a step; a run with draft tokens (``--draft-tokens N``) is speculative decoding with the checkpoint's
drafter.  The lines of a plain run carry the tag ``[00]``, those of a run with draft tokens ``[02]``.  The plain run
first; the run with draft tokens has its own part further down.

The sample's stack is ``native``: every block of a decode step is a kernel entry of cuDNN Frontend or a call of a kernel
library, FlashInfer, on the stored weights.  It is the default of every run, with or without a checkpoint, and its
decode step is recorded once as a launch sequence and replayed for every token: one launch and one host read per
token, with no Python between the blocks.  A package the stack calls that is not installed stops the run before
anything is loaded -- ``[00] ERROR``, one line that names the package and the command that installs it, exit code 1;
no other stack takes its place.

The default run needs no checkpoint: it builds the model at its published layer widths with two layers and seeded
weights, prints which provider serves every block, records the step, feeds one seeded prompt per sequence through it,
decodes 32 tokens greedily at 1 and at 4 sequences, and checks the whole path: the replayed steps launched again from
Python, ids and logits byte for byte; then, against a plain-PyTorch reference that accumulates in fp64, every provider
block teacher-forced, the greedy tokens, each sequence alone against the same sequence in the batch; and the kernels of
the traced steps against the plan.  It prints ``[00] PASS``, or ``[00] SKIP <requirement>`` with exit code 0 on a GPU, a
library version or a free-memory budget it does not serve.  Every sequence count of a run is planned before anything
is loaded, so a SKIP comes before the first load or not at all.

With ``--model DIR`` it runs a checkpoint from local disk (nothing is downloaded): the checkpoint's own tokenizer and chat
template turn ``--prompt`` or ``--messages`` into token ids, the model decodes greedily to the end token or to
``--max-tokens``, and the same checks run on the first steps of every prompt: the replayed steps are launched again
from Python from the first prompt position through the first eight steps that feed on their own token and across the
first page boundary of the attention cache, and the blocks are judged on the first 16 steps.  That needs the packages
of ``samples/models/requirements.txt``, the checkpoint on local disk (your own download) and a GPU with room for the
weights as the stack holds them: about 28 GiB free for the 27B checkpoint on compute capability 10.0, 10.3 and 10.7.

A request and its options: ``--messages`` takes the request body a chat client sends, from a file or from standard input
(``-``).  Every field of it is answered -- read, printed, accepted at the value at which it changes nothing, or refused by
name because it would change the output (``serving_options.py`` beside this program has the rules).  ``--max-tokens`` and
``--max-model-len`` are the limit of new tokens of a request, and the positions a prompt and its new
tokens share.  The generated text of sequence 0 goes to standard output as it is generated (``--no-stream``: once, after the
report; ``--text-out FILE``: into a file); every other line of a run -- the ``[00]`` lines, the tables, the report, the
checks -- goes to standard error, so the text can be piped.  A request gets one text: with a list of sequence counts it
is the text of the first count, and the report of a later count says whether its sequence 0 produced the same one.
Token choice is always greedy, and a run says so beside the checkpoint's own generation settings.  There is no socket
and no queue: one process, one fixed set of sequences.

``--benchmark-card FILE --benchmark-cell ID`` makes the run the cell of a benchmark card (``benchmark_card.py``, beside
this program): the prompts, the count of new tokens, the sampling, the draft tokens and their list are read from the
card's cell and from nowhere else, a flag that would name one of them is a usage error, and every result file of the
run names the card and the cell by a digest -- a run without the two flags writes ``"benchmark_card": null``.

    python samples/models/run.py
    python samples/models/run.py --sequences 4 --layers 4
    python samples/models/run.py --no-capture             # the same stack, every block launched from Python
    python samples/models/run.py --stack fe-entries       # a functional-validation stack: no package beyond cuDNN Frontend and PyTorch
    python samples/models/run.py --stack reference        # every block on the reference: reports RAN, never PASS

    pip install -r samples/models/requirements.txt        # only for a checkpoint; brings the hf command
    hf download nvidia/Qwen3.8-27B-NVFP4 --local-dir /data/Qwen3.8-27B-NVFP4   # your own step: the sample fetches nothing
    python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --prompt "Why is the sky blue?" --max-tokens 256
    python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --messages request.json > answer.txt
    python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --messages - < request.json 2> report.txt
    python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --benchmark-card samples/models/benchmark_card_example.json \
        --benchmark-cell plain --dump-tokens ids.json

The stack is never chosen by what is installed.  ``native`` runs every block on a kernel that works on the stored
weights: seven entries of cuDNN Frontend and four calls of FlashInfer, each in the form its row of the provider table
names.  A block no kernel serves on this GPU class or at this row count stays on its fallback row, and the tables say so
with the reason; a step with such a block is not recorded, and the run says so in one line and launches from Python.
The stack always checks its kernels: every launch of the traced steps against the plan, an entry's kernel by name,
order, count and the launch shape the entry states, a library's kernel by name, order and count, with the kernel the
library launched printed on the row's line; and the replayed steps against the traced steps launched from Python.
Four of its rows are the library's: three multiplies on the stored weights, and the attention core, its paged decode
attention over the paged attention cache.  FlashInfer is a package of this stack
(``pip install -c samples/models/constraints-native.txt -r samples/models/requirements-flashinfer.txt``), and the kernels of
its attention are precompiled binaries of its kernel-binary package (``samples/models/requirements-flashinfer-cubin.txt``
names the command).  Without either, on compute capability 10.x, the run stops with ``[00] ERROR`` and names the
package; with a version this area has not validated it is a ``SKIP`` before anything is loaded.  The library builds the
kernels of its multiplies and the launcher of its attention at its first use: the run makes that use while it plans
and says so.  A run never lets the library fetch a kernel binary: it switches the library's download off before it
reaches the library.

``--no-capture`` launches every block of every step from Python, as the checks' own passes and the traced steps always
are: the same kernels, the same tokens, a host round trip per block.

``--prompt-route prompt-pass`` feeds a prompt in prompt passes instead of one decode step per prompt token; the default,
``decode-step``, is the run as it always was.  The parts, the limits and the memory of the route are the family's
(``qwen_dense/README.md``, "The prompt pass").  Every block of a pass is a reference chain but where a row of the
family's table serves it: the recurrence of a linear-attention layer, which cuDNN Frontend's operation serves on
compute capability 10.0 in the provider stacks, the attention layer, which is one call of
``cudnn.GatedAttentionBlockFwd`` on compute capability 10.0 in the stacks ``native`` and ``fe-entries``, the two
projections of a linear-attention layer and the add + RMSNorm + quantise, which have kernel rows on compute
capability 10.0 in those two stacks, and blocks of the MLP and of the head, which run on the decode step's kernel
rows there.  The table a run prints says which; the route states no speed, and on a provider stack
the tokens of a run on it can differ from the default route's.  The checks
of a run feed both of their sides by the run's route, so a run on this one makes one check more, the pass check
(``tie_out.pass_checks``): its passes against decode steps of the reference stack, line by line and byte for byte,
on the whole prompt of the seeded run and on the first 64 prompt tokens of a checkpoint (``--pass-check-tokens N``
or ``all`` holds another count: the check costs a decode step of the reference stack per held token and sequence).
A line of it that fails is the run's ``[00] FAIL``, on the reference stack too.  ``--perf`` on the route times the
same requests: the time to first token is the route's, and the report names the route, the parts and what serves
a pass.  With draft tokens (``--draft-tokens N`` beside the flag) the drafter is called once behind every pass, on
reference chains, and makes one pass in front of every part but the first; such a run makes the pass check and
one check more, the draft check (``tie_out.draft_pass_checks``): its draft tokens behind the passes against draft
tokens behind decode steps of its own stack, gated where every block of both is a reference chain and reported
where a block runs on a kernel.

    python samples/models/run.py --prompt-route prompt-pass

The other stacks are for functional validation, and a run takes one only where ``--stack`` names it: they are what
the checks compare against and how a block is told from its neighbours, launched from Python, with no step recorded and
no speed to state.  ``--stack fe-entries`` is every cuDNN Frontend row of ``native`` with the rest on fallback rows: no
package beyond cuDNN Frontend and PyTorch.  ``--stack fe-cublas`` runs the linear-attention step on cuDNN Frontend's
fused kernel, every multiply on cuBLAS over a bf16 copy of the quantised weights and the rest in PyTorch.  ``--stack
reference`` is every block in PyTorch.  Each says so in one line of its run.  Timings printed by any run here are for
orientation only.

``--check-kernels`` adds the kernel check to a run of ``--stack fe-cublas``, which does not make it by itself; ``native``
and ``fe-entries`` always make it.  It is a check against the plan instead of the reference: the run prints which kernels every block
launches (the kernel table, before the load) and what the entries state about their launches (after it), keeps the profiler's
record of every launch of the traced steps, and holds them against each other -- every launch attributed to a block, the
kernels of an entry by name, order, count, grid, block and shared memory.  Where the profiler cannot run the run ends in
``[00] RAN <stack> stack (kernels not observed: <reason>)``, never in ``PASS``.  ``--dump-census FILE`` writes those launch
records as JSON.

``--perf`` is the performance mode: the decode performance report of this GPU from one process, on the steps a run
runs: replays of the recorded step on the stack ``native``, steps launched from Python with ``--no-capture`` and on a
functional-validation stack.  One checked request
with the reference checks on it, also at four positions of the timed steps; a warm-up request (``--perf-warmup`` forced
steps, default 32); ``--perf-requests`` timed requests (default 3), each the prompt, its first new token and
``--perf-steps`` forced decode steps (default 256; the end tokens are kept out of the token choice, so none of the
tokens is one) with nothing but the step inside; only then
the profiler, for one traced request of as many of those steps as ``--perf-trace-records`` launch records hold (default
160000), and the kernel check on it.  The report goes to standard error and, with every number, its definition, the
protocol and the environment, into a report file (``--perf-report FILE``; default ``report-<UTC time>.json`` in the
current directory); the text is written once, after the report.  Without ``--model`` the same protocol runs on the
reduced seeded model and prints no rate.  ``samples/models/README.md`` has the protocol, the statistics and the labels.
The report's ``GPU`` lines say what the run observed through the driver's ``nvidia-smi`` tool, in child processes --
the other compute processes on the GPU, its SM clock, the limit reasons -- or that it could not, with the reason.
``--perf-clock-lock MHZ`` declares a clock that an operator fixed outside this sample, which sets none: the report
holds the declaration against the clock it observed.

    python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --perf

A run with draft tokens.  ``--draft-tokens N`` drafts N tokens a step; ``--speculative-config JSON`` takes the object a
client sends for it instead, key by key (``serving_options.py``): a key is read, accepted at the value that changes
nothing, or refused by name -- none is ignored, because each selects what is launched.  These two flags, and no other,
select such a run; given together they must name one count.  ``--draft-tokens N`` stands for the object
``{"method": "mtp", "num_speculative_tokens": N, "use_local_argmax_reduction": true}``.

One request, one sequence.  The prompt goes through decode steps, each but the first behind one pass of the drafter
(on route ``prompt-pass`` through prompt passes, the drafter called once behind each); then
every step is the drafter's passes, one verify step of the drafted tokens behind the token kept last, and ONE host
read, after which the loop of this program (``_speculate``) counts the drafted tokens the model would have chosen itself
and keeps them.  Every token after the first is a greedy token of a verify step; the drafter decides how many tokens a
step keeps, never which.  What serves a block of the drafter is a row of the drafter's own table, printed with the
plans: on the stacks ``native`` and ``fe-entries`` blocks of a draft pass are kernels of cuDNN Frontend where the
device has their rows -- on compute capability 10.x the attention preparation, the per-row 8-bit quantise, the final
norm and the head's 4-bit quantise, and on the GPU classes their four rows name also the pair of norms in front of the
first multiply, the five multiplies, the two norm + quantise calls and the gate --, and so is the token choice of a draft
vocabulary of 65,536 ids; on ``native`` the attention core and the head are calls of the library that stack calls.
The embedding lookup, SiLU x up and the token choice of a list of another size are PyTorch's own launches in every
stack; every other block is a reference chain, and on the other stacks so is every block but the lookup, SiLU x up
and the token choice, which are PyTorch's own launches there too.  The run's checks judge the blocks
on kernels against the reference on a line of their own, and its last line before the verdict names them.  An
ordinary run with draft tokens prints no rate, and ``--dump-census`` is refused beside it; ``--no-capture`` is
accepted, and launches every step from Python.  ``--perf`` beside it is the performance mode at that count of draft
tokens (``model_samples/perf_draft.py``): the decode rate of the loop, in a report that states what the steps of its
timed requests launched from Python, by a count, and calls a figure a controlled one only where that count is 0 and
every other condition was observed.

The stack of the model's blocks is ``native`` unless ``--stack`` names another, as in a plain run: the verify step and
the prompt's decode steps on kernels of cuDNN Frontend and of FlashInfer.  A package that stack calls that is not
installed stops the run before anything is loaded (``[02] ERROR``, one line that names the package, exit code 1); the
other stacks are for functional validation and are taken by ``--stack`` alone.  On ``native`` such a run records its
launch sequences and replays them: its verify step, once per step, the decode step of its prompt, once per prompt
token, and -- where every block of the drafter's plans is on a row a recorded sequence can hold -- the drafter's
passes of a step, once per step, in front of the verify step.  Where the passes are not recorded they are launched
from Python in front of every replay, and a run says so in one line with their count and why.
On the other stacks, with ``--no-capture`` and at more than 5 draft tokens every step is launched from Python.

Without a checkpoint it is the reduced seeded model with its seeded drafter.  Seeded weights draft nothing a model
accepts, so the run schedules: a plain session decodes the token stream first, and the drafted tokens of every step are
replaced by that stream's tokens for 0, 1, .., N positions in turn and by another token behind them (the drafter still
runs every pass; the kept count is the comparison's, never the schedule's).  The run is held against decode steps of the
same tokens line by line -- the tokens and the greedy rule, the kept state, the position, the prompt byte for byte, the
rows behind a rejected draft, the drafter's cache and proposals, every count kept -- and then by the checks of every run
(replay, every provider block of the model and of the drafter's passes, the kernels of the traced steps).  It prints
``[02] PASS``, or ``[02] SKIP <requirement>`` with exit code 0 before the first load.

With ``--model DIR`` the session with the drafter alone produces the text, to standard output as it is generated; the
plain session is fed the prompt and the kept tokens of the first steps afterwards, for the comparison.  The drafter needs
a draft vocabulary, ``--draft-vocab FILE``: a JSON list of token ids (the family README has a recipe); the flag is read
only beside one of the two that select the run.  The report states how many tokens a step kept; that figure belongs to
the run's prompts and to its list.  On a checkpoint a verify step and a decode step of the same tokens do not choose the
same greedy token everywhere, so a run with draft tokens and a plain run print different texts: each is the greedy text
of its own kind of step, and the comparison of the two is reported.  ``--messages``, ``--max-tokens`` and
``--max-model-len`` are those of a plain run.

    python samples/models/run.py --draft-tokens 5
    python samples/models/run.py --draft-tokens 5 --stack fe-entries  # a functional-validation stack: no package beyond cuDNN Frontend and PyTorch
    python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --draft-tokens 5 \\
        --draft-vocab draft_vocab.json --messages request.json --max-tokens 256 > answer.txt
    python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 \\
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 5, "use_local_argmax_reduction": true}' \\
        --draft-vocab draft_vocab.json --messages request.json --max-tokens 256 > answer.txt
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time

_START = time.perf_counter()
# The traced pass of the report runs under the PyTorch profiler, whose tracing library writes to stderr when it starts and
# stops and once for every kernel it cannot rate on a GPU it does not know.  Unless a level is set in the environment, keep that out of
# the sample's output; when the records are missing the report says so itself.  (The tracing library reads the level when
# the first profiler pass starts, so setting it here is early enough whether or not PyTorch is already imported.)
os.environ.setdefault("KINETO_LOG_LEVEL", "6")
_HERE = os.path.dirname(os.path.abspath(__file__))  # samples/models: the home of the model_samples package and of serving_options
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import serving_options  # noqa: E402  the standard library only: cudnn and PyTorch are imported behind main(), in their order

# The program is three files by role, and this one is its entry point: run_options holds the flags, the --help text and the
# refusals between flags; run_report what a run prints and writes beside its phases.  Like this file, both import the standard
# library and modules of this folder only.  Every name of theirs is imported here, used below or not: a name of the program is
# a name of this module.
from run_options import (  # noqa: E402, F401
    DEFAULT_PROMPT,
    DRAFT_OBJECT,
    EPILOG,
    PASS_CHECKED_TOKENS,
    PERF_COUNTS,
    PROMPT_PASS,
    PROMPT_ROUTES,
    SAMPLE_STACK,
    STACKS,
    VALIDATION_STACKS,
    _arguments,
    _draft_arguments,
    _perf_arguments,
    _perf_flags,
)
from run_report import (  # noqa: E402, F401
    DRAFT_SAMPLE,
    SAMPLE,
    _draft_launch_line,
    _dump,
    _ids_hash,
    _launch_line,
    _reason,
    _say,
    _verdict,
    _writable,
)

TAG = "[00]"  # of a plain run
DRAFT_TAG = "[02]"  # of a run with draft tokens
CHECKED_STEPS = 16  # with a checkpoint the checks cover the first steps of every prompt
TRACED_STEPS = 32
SELF_FED_STEPS = 8  # ... and the recomputation of a replayed run reaches this many steps behind the prompt, and the first page boundary
# a run with draft tokens:
DRAFT_CHECKED_PROMPT_STEPS = 16  # with a checkpoint: the prompt steps under the block check; the others are replayed in front of the steps
DRAFT_CHECKED_STEPS = 8  # ... and the steps of speculative decoding under it
DRAFT_TRACED_STEPS = 16  # the steps such a run records for the comparison and the traced pass; the seeded run records every step


def _seeded_messages(sequence: int) -> list:
    """The chat of the seeded prompt of one sequence: its open assistant turn ends in the sequence's own token."""
    return [{"role": "user", "content": "count"}, {"role": "assistant", "content": str(sequence % 10)}]


def _requests(args, name: str) -> list:
    """The requests of a run with a checkpoint, in the order they run: the one place both kinds of run, and the
    performance mode of each, take their prompts from.  With ``--benchmark-card`` they are the prompts of the card's
    cell and nothing else (``run_options._card_arguments`` refused ``--prompt`` and ``--messages`` beside it); else every
    ``--prompt``, then every ``--messages`` file, or the default prompt.  ``name`` is the checkpoint directory's own
    name, which a request body's ``model`` is compared with."""
    if args.benchmark is not None:
        return args.benchmark.requests(serving_options.parse_request, name)
    requests = [serving_options.prompt_request(prompt, f"--prompt {n + 1}") for n, prompt in enumerate(args.prompt)]
    requests += [serving_options.read_request(path, name) for path in args.messages]
    return requests or [serving_options.prompt_request(DEFAULT_PROMPT, "the default prompt")]


def _card_result(args, outcome, new_ids, end_ids, sequences):
    """The ``benchmark_card`` field of what a run writes: ``None`` for a run without a card; the field of the report of
    the performance mode where the mode made one; else the identity, the prompts as run and the stop read from the new
    ids of every prompt (``new_ids``, in the cell's order), with the sequence counts of the run as run (``sequences``)."""
    if args.benchmark is None:
        return None
    if outcome is not None and outcome.data is not None:
        return outcome.data["benchmark_card"]
    return args.benchmark.result(new_ids, end_ids, sequences)


def _perf_longest(args) -> tuple:
    """``(forced steps, flag, name)`` of the longest request of a run of the performance mode.  The checked request and
    every timed request run ``--perf-steps`` forced steps behind the first new token and the traced request at most as
    many; the warm-up request runs ``--perf-warmup``, which may be the larger count.  One session serves every request of
    the run: it is built for the longest of them, and ``--max-model-len`` is held against that one."""
    if args.perf_warmup > args.perf_steps:
        return args.perf_warmup, "--perf-warmup", "the warm-up request"
    return args.perf_steps, "--perf-steps", "a timed request"


def _positions(args, prompt_tokens: int, rule) -> int:
    """The positions a sequence of one prompt set reaches, which its session is built for: the prompt and its new tokens.
    In the performance mode the new tokens of the longest request of the run (``_perf_longest``): its first new token and
    its forced steps."""
    return prompt_tokens + (_perf_longest(args)[0] + 1 if args.perf else rule.limit)


def _perf_limit(args, request, prompt_tokens: int) -> list:
    """The longest request of a run of the performance mode (``_perf_longest``) -- the prompt, the first new token and that
    request's forced steps -- held against ``--max-model-len`` in the mode's own words (``ValueError``: which request is
    the longest, and every count to take lower).  Returns the line a run prints for a request body whose own limit does
    not apply, in a list, or no line.  Of a run of a benchmark card the steps of a timed request are the cell's count
    less one, which ``--perf-steps`` does not name beside a card: the sentence names the cell, and offers a lower
    ``--perf-warmup`` where that alone fits the run and the context length otherwise."""
    steps, flag, longest = _perf_longest(args)
    room = args.max_model_len - prompt_tokens - 1
    if room < steps:
        over = [name for name, count in (("--perf-steps", args.perf_steps), ("--perf-warmup", args.perf_warmup)) if count > room]
        fewer = f"take {' and '.join(over)} {room:,} or fewer, or " if room >= 2 else ""  # a timed request has at least 2 steps
        counted = f"{flag} {steps:,}"
        if args.benchmark is not None:  # the cell names the count: no flag lowers it
            fewer = "" if "--perf-steps" in over else fewer
            counted = counted if flag == "--perf-warmup" else f"the {steps:,} steps behind it of the cell's {steps + 1:,} new tokens"
        raise ValueError(
            f"{request.shown}: {prompt_tokens:,} prompt tokens, the first new token and {counted} ({longest}, the longest request of "
            f"this run) are {prompt_tokens + 1 + steps:,} positions and --max-model-len is {args.max_model_len:,}; {fewer}raise --max-model-len"
        )
    beside = f"does not apply beside --perf, which decodes --perf-steps {args.perf_steps:,} forced steps behind the first new token"
    return [] if request.max_tokens is None else [f'{request.shown}: its "{request.limit_field}": {request.max_tokens} {beside}']


def _reach(prompt_tokens: int, page, routed: bool = False) -> int:
    """How far the recomputation from Python of a replayed checkpoint run reaches, as a count of steps from position 0:
    the steps the blocks are judged on; the prompt and the first ``SELF_FED_STEPS`` steps behind it, which feed on their
    own token; and the positions on either side of the first page boundary of the attention cache (``page``: the
    positions of a page; ``None``: a cache without pages).  A run that ends earlier is recomputed whole.

    ``routed``: a run on route ``prompt-pass``, whose record holds the steps behind the prompt alone.  The count is then
    one of those steps: the judged steps, the first ``SELF_FED_STEPS``, and the steps on either side of the first page
    boundary behind the prompt."""
    if routed:
        return max(CHECKED_STEPS, SELF_FED_STEPS, 0 if page is None else page - prompt_tokens % page + 2)
    return max(CHECKED_STEPS, prompt_tokens + SELF_FED_STEPS, 0 if page is None else page + 2)


def _record_steps(real: bool, perf: bool, prompt_tokens: int = 0, page=None, routed: bool = False):
    """The steps a session records for its checks: with a checkpoint the first steps an ordinary run checks and traces,
    and those the recomputation of a replayed run reaches (``_reach``); every step (``None``) of a seeded run and of the
    performance mode, whose checked request the checks replay whole."""
    return max(CHECKED_STEPS, TRACED_STEPS, _reach(prompt_tokens, page, routed)) if real and not perf else None


def _decode(session, text, rule, prompts, tie_out, check, checked_steps, sink=None, pass_tokens=None):
    """One prompt set: prefill, the decode loop (the one host read of a step is here), the traced pass, the report and the
    checks.  Returns ``(passed, provider blocks judged, tokens per sequence, why the kernels were not observed)``.
    Whether the kernels are checked is the session's decision (``session.check_kernels``: the flag, or a stack that
    always checks its kernels) and is read there, in one place: the traced pass then keeps its launch records and the
    checks include the kernel check; the outcome of the traced steps stays on the session (``session.traced``).  The
    last value is the reason the checks give (``Checks.unobserved``; empty where the kernels were observed or not
    checked): that of the traced steps, or -- where a kernel row serves a block of the prompt's passes -- that of
    the one pass the checks trace on its own, whose trace no session keeps.

    The text of sequence 0 of a checkpoint goes to ``sink`` (``serving_options.TextSink``; default: standard output, as
    it is generated): piece by piece inside the loop, between the host read of a step and the next launch, or once after
    the report.  The sink of a later sequence count of a run (``TextSink.later()``) takes nothing: a request gets one
    text, and the ``text out`` line then says whether this count produced the same one.  Seeded weights give no
    language, and their text is written nowhere.  Every other line goes to standard error.

    A session on route ``prompt-pass`` feeds the prompt in prompt passes, and its checks feed both of their sides by that
    route.  Such a run makes one check more, behind them and on every stack -- the reference stack, whose plain run
    checks nothing else, included: the pass check (``tie_out.pass_checks``), its passes against decode steps of the
    reference stack on the whole prompt or on its first ``pass_tokens`` tokens.  Its outcome is part of ``passed``;
    it adds no block to the count: a kernel row of a pass is counted where the checks above judge it, in the passes
    they feed again, and the pass check holds it once more on lines of its own (``blocks of a pass``, ``gate values``
    on the row a pass takes by default, ``hand-over``, and ``next token`` where the attention layer of a pass is one
    kernel call).

    Two lines say what comes next before the phases that print nothing for a while (the prompt and the decode loop; the
    checks).  They are printed outside every timed interval, and flushed, so a run through a pipe shows them too."""
    language = not getattr(text, "synthetic_text", True)
    routed = session.prefill_route == PROMPT_PASS
    fed = int(prompts[0].numel())
    sink = serving_options.TextSink() if sink is None else sink
    streamed = language and sink.streamed
    new_tokens = f"{rule.limit} new tokens" if rule.force_tokens is not None else f"up to {rule.limit} new tokens"
    where = sink.announced() if language else "the report and the text follow, the text is not streamed"
    through = "through the decode step"
    if routed:
        from model_samples.loop import parts_text  # the helper layer is loaded: the session is one of its objects

        through = f"in prompt passes ({parts_text(session.prompt_parts(fed))})"
    _say(f"{TAG} decoding: {fed} prompt tokens {through}, then {new_tokens} and a traced pass; {where}", flush=True)
    next_ids = session.prefill(prompts)
    tokens = session.read(next_ids)  # the first new token of every sequence
    produced = [[] for _ in prompts]
    streams = [text.decoder(p) for p in prompts]
    pieces = ["" for _ in prompts]
    done = [False] * len(prompts)
    text_seconds = 0.0
    while True:
        started = time.perf_counter()
        for s, token in enumerate(tokens):
            if not done[s]:
                produced[s].append(token)
                piece = streams[s].push(token)
                pieces[s] += piece
                if streamed and s == 0:
                    sink.write(piece)  # as it is generated: this write is part of the turnaround between two steps
                done[s] = rule.ends(token) or len(produced[s]) >= rule.limit
        text_seconds += time.perf_counter() - started
        if all(done):
            break
        next_ids = session.step(next_ids)  # embedding, the layers, the output head, token choice: ids stay on the GPU
        tokens = session.read(next_ids)  # the one host read of a step: 4 bytes per sequence
    rest = "" if not language else streams[0].close()  # what a sequence that stopped inside a character still owes
    if streamed:
        sink.write(rest + "\n")
    session.report().text_path["text_out"] = text_seconds / max(sum(len(ids) for ids in produced), 1)
    kernels = session.check_kernels
    session.read_tail()  # of a replayed request: the ids buffer and the position rows as the last replay left them, read before anything replays again
    # the first steps again, under the profiler: launched from Python (GPU busy, launches per step; launch records where the
    # kernels are checked) and, of a replayed run, two of them once more as replays
    session.trace(TRACED_STEPS)
    _say(session.report().text())
    if not language:
        _say(f"text out              sequence 0, {len(produced[0])} tokens (seeded weights: not language): {pieces[0][:48]!r}")
    else:
        ended = "ended at the end token" if rule.ends(produced[0][-1]) else f"stopped after {len(produced[0])} tokens"
        _say(f"text out              sequence 0, {len(produced[0])} tokens, {ended}: {sink.reported(pieces[0] + rest)}", flush=True)
        if not streamed:
            sink.write(pieces[0] + rest + "\n")
    passed, judged, unobserved = True, 0, ""
    if check:
        steps = "every step" if checked_steps is None else f"the first {checked_steps} steps"
        steps += " behind the prompt" if routed else ""
        also = "; the kernels of the traced steps against the plan" if kernels else ""
        first = "the replayed steps launched again from Python" if session.replays else "replay"
        _say(
            f"{TAG} checks on {steps} against the {session.reference_precision}-accumulated reference ({first}, every provider block, the tokens){also}",
            flush=True,
        )
        reach = _reach(fed, session.cache_page(), routed) if session.replays and checked_steps is not None else None
        checks = tie_out.run_checks(session, prompt_tokens=fed, max_steps=checked_steps, second_reference=checked_steps is not None, reach=reach)
        _say(checks.text())
        passed, judged, unobserved = checks.ok, checks.judged, checks.unobserved
    if routed:  # what the checks above cannot see: they feed both of their sides by the route.  On every stack, and counted into the verdict
        _, held = tie_out.pass_held(session, fed, pass_tokens)  # what the check holds, in the words of its own first line
        _say(f"{TAG} pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token ({held})", flush=True)
        passes = tie_out.pass_checks(session, prompts, max_tokens=pass_tokens)
        _say(passes.text())
        passed = passed and passes.ok
    return passed, judged, produced, unobserved


def _plain_run(args) -> int:
    """A plain run, from the imports to its last line: one token a step, per sequence count of the run."""
    try:
        import cudnn  # noqa: F401  before torch: the first cuDNN library loaded wins
        import torch
    except ImportError as error:
        _say(f"{TAG} SKIP needs nvidia-cudnn-frontend and PyTorch ({error}): see samples/models/README.md")
        return 0
    import model_samples
    from model_samples import census, tie_out
    from model_samples.blocks import DeviceFacts, MissingPackage, parse_overrides
    from model_samples.loop import RouteRefused
    from model_samples.qwen_dense import QwenDense
    from model_samples.qwen_dense.configs import ATTENTION_PAGE

    if not torch.cuda.is_available():
        _say(f"{TAG} SKIP needs a CUDA GPU")
        return 0
    device = torch.device("cuda", torch.cuda.current_device())
    real = args.model is not None
    checkpoint, requests, described = None, [], 0.0
    try:
        overrides = parse_overrides(args.provider)
        for flag, path in (("--dump-tokens", args.dump_tokens), ("--dump-census", args.dump_census), ("--text-out", args.text_out)):
            if path is not None:  # a file that cannot be written, or a flag without a name, is an error before the run, not after it
                _writable(flag, path)
        if args.perf:  # the report file's name is fixed now: one that exists is never written over, and that is known before the load
            perf = importlib.import_module("model_samples.perf")  # the mode's module: an ordinary run does not import it
            report = perf.default_report_name() if args.perf_report is None else args.perf_report
            _writable("--perf-report", report)
            if os.path.exists(report):
                raise ValueError(f"--perf-report {os.path.basename(os.path.normpath(report))}: the file exists, and a report file is never written over")
            for flag, path in (("--dump-tokens", args.dump_tokens), ("--dump-census", args.dump_census), ("--text-out", args.text_out)):
                if path is not None and os.path.realpath(path) == os.path.realpath(report):  # written behind the report, over it
                    raise ValueError(
                        f"--perf-report and {flag} name one file, {os.path.basename(os.path.normpath(report))}: a report file is never written over"
                    )
        if real and args.text_out is None and sys.stdout is None:  # closed before the process started (>&-): known now, said now
            raise ValueError("standard output is closed and the generated text has nowhere to go; redirect it, or name a file with --text-out")
        if real:  # the text side and the description of the checkpoint: config and shard headers, no weights
            describing = time.perf_counter()
            text = model_samples.TextIO.from_checkpoint(args.model)
            checkpoint = model_samples.Checkpoint.describe(args.model)
            model = QwenDense.describe(checkpoint)
            if text.vocab_size > model.geometry.vocab:
                raise ValueError(
                    f"--model {os.path.basename(os.path.normpath(args.model)) or '.'}: the tokenizer has {text.vocab_size:,} ids, the model's "
                    f"embedding table {model.geometry.vocab:,} rows: not the tokenizer of this checkpoint"
                )
            name = os.path.basename(os.path.normpath(args.model)) or "."
            if "-" in args.messages:  # said before a read that waits for whoever writes to standard input
                _say(f"{TAG} --messages -: reading the request from standard input", flush=True)
            requests = _requests(args, name)
            described = time.perf_counter() - describing
        else:
            model = QwenDense.reduced(layers=args.layers)
            text = model_samples.TextIO.synthetic(model.geometry.vocab)
    except NotImplementedError as error:
        _say(f"{TAG} SKIP {error}")
        return 0
    except (ValueError, OSError) as error:
        _say(f"{TAG} ERROR {_reason(error)}")
        return 1
    facts = DeviceFacts.probe(device)
    counts = ",".join(str(n) for n in args.sequences)
    what = checkpoint.summary() if real else "reduced model: " + "; ".join(model.reductions)
    _say(f"{TAG} {model.name} decode | {what}")
    _say(f"{TAG} {facts.name} ({facts.class_text}, {facts.sm_count} SMs) | sequences {counts} | stack {args.stack}")
    if real:
        _say(f"{TAG} {text.name}")
        _say(f"{TAG} {serving_options.greedy_line(text.generation_defaults)}")
        if args.benchmark is not None:  # the benchmark this run is: the card and the cell by their digests
            _say(f"{TAG} {args.benchmark.line()}")
        for request in requests:  # a request body: every field of it, answered
            if request.line():
                _say(f"{TAG} {request.line()}")

    def stop_rule(request, prompt_tokens):
        """The stop rule of one request: its limit of new tokens, held against ``--max-model-len`` before anything is
        planned (``ValueError``); a limit that was given and does not apply is said in a line."""
        if args.perf:  # the mode's fixed count, held against the context and said in the mode's own words
            for note in _perf_limit(args, request, prompt_tokens):
                _say(f"{TAG} {note}")
            return model_samples.StopRule(text.eos_ids, max_new_tokens=args.force_tokens, force_tokens=args.force_tokens)
        flag = args.max_new_tokens if args.limit_given else None
        of_cell = args.benchmark is not None  # the forced count is the cell's: an error names the cell, not a flag the card refuses
        limit, note = serving_options.new_tokens(request, prompt_tokens, args.max_model_len, flag, args.force_tokens, args.limit_flag, of_cell=of_cell)
        if note:
            _say(f"{TAG} {note}")
        return model_samples.StopRule(text.eos_ids, max_new_tokens=limit, force_tokens=args.force_tokens)

    started = time.perf_counter()
    try:  # every prompt of the run is rendered and encoded before anything is planned: the longest request sizes the state
        sets = []  # per prompt set: (prompt ids, the seconds of the text path, its stop rule)
        for request in requests:
            render = time.perf_counter()
            rendered = text.render_chat(request.messages, request.tools, **request.options)
            tokenize = time.perf_counter()
            ids = text.encode(rendered)
            seconds = {"render": tokenize - render, "tokenize": time.perf_counter() - tokenize}
            if not int(ids.numel()):  # before the plan and the load, not as an exception of the loop after both
                raise ValueError(f"{request.shown}: the checkpoint's chat template and tokenizer turn it into no token; there is nothing to decode from")
            if args.benchmark is not None:  # the ids the cell's prompt became: kept for the results, held against a digest the card pins
                args.benchmark.ran(len(sets), ids.tolist(), request.options)
            again = []  # the same two calls repeated: the first call of a process pays for caches the libraries build
            for _ in range(3):
                render = time.perf_counter()
                text.render_chat(request.messages, request.tools, **request.options)
                tokenize = time.perf_counter()
                text.encode(rendered)
                again.append((tokenize - render, time.perf_counter() - tokenize))
            seconds.update(render_repeated=min(a for a, _ in again), tokenize_repeated=min(b for _, b in again))
            sets.append((ids, seconds, stop_rule(request, int(ids.numel()))))
        seeded = []  # the seeded run: per sequence count one prompt per sequence, all of one length
        for sequences in () if real else args.sequences:
            render = time.perf_counter()
            # the open assistant turn of every prompt ends in the sequence's own token
            rendered = [text.render_chat(_seeded_messages(s), add_generation_prompt=False) for s in range(sequences)]
            tokenize = time.perf_counter()
            prompts = [text.encode(r) for r in rendered]
            seconds = {"render": (tokenize - render) / sequences, "tokenize": (time.perf_counter() - tokenize) / sequences}
            seeded.append((prompts, seconds, stop_rule(serving_options.Request([], None, {}, "the seeded prompt"), int(prompts[0].numel()))))
    except ValueError as error:  # a template that refuses its messages or renders them to nothing; a request beyond the context
        _say(f"{TAG} ERROR {error}")
        return 1
    # the sample's stack records its step once and replays it, where the plan says it can be (the session decides and says why
    # not), in an ordinary run and in the performance mode alike
    replayed = args.stack == SAMPLE_STACK and not args.no_capture
    routed = args.prompt_route == PROMPT_PASS  # the prompt in prompt passes; the default feeds it through the decode step
    # what the pass check of such a run holds (None: the whole prompt): the flag's count, else the seeded run's whole prompt and a checkpoint's first tokens
    pass_tokens = PASS_CHECKED_TOKENS if real else None
    if args.pass_check_tokens is not None:
        pass_tokens = None if args.pass_check_tokens == "all" else args.pass_check_tokens
    runs = []  # (session, prompt sets) per sequence count; the later sessions run on the first one's weights
    for index, sequences in enumerate(args.sequences):
        if real:
            prompt_sets = [([ids] * sequences, seconds, rule) for ids, seconds, rule in sets]  # every sequence of a set gets the set's prompt
        else:
            prompt_sets = [seeded[index]]
        longest = max(int(prompts[0].numel()) for prompts, _, _ in prompt_sets)
        try:
            session = model_samples.Session(
                model,
                text,
                sequences=sequences,
                stack=args.stack,
                prefill=args.prompt_route,
                device=device,
                overrides=overrides,
                reference_precision=args.reference_precision,
                capacity=max(_positions(args, int(prompts[0].numel()), rule) for prompts, _, rule in prompt_sets),
                max_model_len=args.max_model_len,
                checkpoint=checkpoint,
                share=runs[0][0] if runs else None,
                # a run that replays its step records as far as the recomputation of its checks reaches
                record_steps=_record_steps(real, args.perf, longest if replayed else 0, ATTENTION_PAGE if replayed else None, routed),
                check_kernels=args.check_kernels,
                capture=replayed,
                # a forced count: the end tokens are kept out of the token choice, so the forced tokens hold none
                end_tokens_out=all(rule.end_tokens_out for _, _, rule in prompt_sets),
            )
        except RouteRefused as error:  # what route prompt-pass does not serve, in the session's sentence: before anything is planned or loaded
            _say(f"{TAG} ERROR --prompt-route {args.prompt_route}: {error}")
            return 1
        runs.append((session, prompt_sets))
    # Every sequence count is planned before the first load, and the memory sentence covers the whole run: a GPU class, a
    # library version or a free-memory budget this sample does not serve is a SKIP here, and nothing skips after it.
    first, later = runs[0][0], [session for session, _ in runs[1:]]
    if args.stack != "reference":  # said before a phase that prints nothing, outside its timed interval
        _say(
            f"{TAG} planning: on a GPU an entry of this stack builds its kernel for each sequence count now, before anything is loaded "
            "(what it needs of the installed toolchain is asked here; a first build prints nothing while it runs)",
            flush=True,
        )
    planning = time.perf_counter()
    try:
        # what a library row of the stack does at its first use beyond an entry's build, said before it is made
        for note in dict.fromkeys(note for session, _ in runs for note in session.resolve().announcements()):
            _say(f"{TAG} planning: {note}", flush=True)
        tables = [first.plan_table(later, references=2 if real else 1)] + [session.resolve().table() for session in later]
        if routed:  # a later count: the table of a pass at its own chunk under the table of its step, as the first count prints it
            tables[1:] = [f"{table}\n{session.pass_table()}" for table, session in zip(tables[1:], later)]
    except MissingPackage as error:  # a package the stack calls is not installed: the run stops here, and no other stack takes its place
        _say(f"{TAG} ERROR the stack {args.stack} cannot run: {error}")
        return 1
    except NotImplementedError as error:
        _say(f"{TAG} SKIP {error}")
        return 0
    except ValueError as error:
        _say(f"{TAG} ERROR {error}")
        return 1
    first.stages.add("import", started - _START - described)
    if real:  # the tokenizer, the chat template, config.json, the shard headers and the request files: no weights
        first.stages.add("describe", described)
    first.stages.add("plan", time.perf_counter() - planning)
    try:  # after the plan: a GPU this sample does not serve skips, whatever is installed
        environment = model_samples.check_environment()
    except model_samples.EnvironmentMismatch as error:
        _say(f"{TAG} ERROR {error}")
        return 1
    _say(f"{TAG} {environment.header()}")
    clock = "clock not locked: timings are for orientation only"
    if args.perf_clock_lock is not None:  # a declaration of the performance mode: its report holds it against the clock it observes
        clock = f"clock lock declared: {args.perf_clock_lock} MHz, set outside this sample, which sets no clock"
    _say(f"{TAG} {clock} | reference precision {args.reference_precision}")
    if real:  # before the load: what a prompt costs before its first new token
        counts = [(request.shown, int(ids.numel())) for request, (ids, _, _) in zip(requests, sets)]
        if routed:  # the parts of every prompt -- the chunk follows the sequence count -- and what the plan of a pass says serves its blocks
            from model_samples.loop import parts_text, pass_blocks_text

            def fed_as(tokens):
                """The parts of a prompt of ``tokens`` tokens: one term where every sequence count of the run feeds the same, else one per count."""
                parts = {session.sequences: parts_text(session.prompt_parts(tokens)) for session, _ in runs}
                if len(set(parts.values())) == 1:
                    return parts[first.sequences]
                return ", ".join(f"{text} at {count} sequence{'s' if count != 1 else ''}" for count, text in parts.items())

            counts = [(shown, tokens, fed_as(tokens)) for shown, tokens in counts]
            _say(f"{TAG} {serving_options.first_token_line(counts, pass_blocks_text(first.pass_blocks()))}")
        else:
            _say(f"{TAG} {serving_options.first_token_line(counts)}")

    if args.perf:  # before the load: what the mode will run, a rule and counts
        protocol = perf.Protocol(args.perf_warmup, args.perf_steps, args.perf_requests, args.perf_trace_records)
        tokens = int(runs[0][1][0][0][0].numel())
        # on route prompt-pass: the parts the prompt of every request is fed in
        _say(f"{TAG} {protocol.line(tokens, replayed and not first.recordable(), first.prompt_parts(tokens))}")
        if args.benchmark is not None and len(requests) > 1:  # a cell of several prompts: what the mode times beside the first one
            _say(
                f"{TAG} performance mode on a benchmark card: every prompt of the cell is a timed request once a round, {len(requests)} prompts x "
                f"{protocol.requests} round{'s' if protocol.requests != 1 else ''} (--perf-requests); the checked request, the warm-up request "
                "and the traced request are the first prompt's, and the counts of the line above are that prompt's"
            )
        observer = perf.observe.Observer(device, args.perf_clock_lock)  # the GPU and the host before the load: the driver is asked, nothing is set
        observer.read("before the load")

    passed, judged, digest, dumped = True, 0, hashlib.sha256(), []
    outcome = None  # of the performance mode
    unobserved, censuses = "", []  # of the kernel check: why the kernels were not observed; the launch records per prompt set
    sink = serving_options.TextSink(args.text_out, streamed=not args.no_stream and not args.perf)  # where the text of sequence 0 goes
    for number, ((session, prompt_sets), table) in enumerate(zip(runs, tables)):
        text_to = sink.later() if number else sink  # a request gets one text: a later sequence count writes none
        _say()
        _say(table)
        if session.check_kernels:  # the kernel table, first part: from the plan alone, before the load
            _say(census.table(session.plan))
        session.load()
        _say(f"{TAG} {session.stages.line()}")
        _say(f"{TAG} {_launch_line(session, args)}")
        if session.check_kernels:  # second part: what the entries, now built, state about their launches
            _say(census.stated(session.plan))
        # the performance mode makes its requests itself: it is handed the first prompt, and of a benchmark card the others to time
        for index, (prompts, seconds, rule) in enumerate(prompt_sets[:1] if args.perf else prompt_sets):
            if index:  # a session keeps nothing between two prompt sets
                _say()
                session.reset(fresh=True)
                session.record_step()  # of a session that replays: the fresh state's step, recorded in front of the request's clock
            if real:
                each = f"the same prompt for each of the {session.sequences} sequence(s)"
                _say(f"prompt {index + 1} of {len(prompt_sets)}        {int(prompts[0].numel())} tokens, {each}")
            session.new_report()
            session.report().text_path.update(seconds)
            if args.perf:  # the performance mode: its requests, its checks and its report in the place of the plain loop

                def text_path(request, sequences=session.sequences):
                    """The text path of a request: render and tokenize, one prompt per sequence."""

                    def tokenize():
                        if not real:
                            return [text.encode(text.render_chat(_seeded_messages(s), add_generation_prompt=False)) for s in range(sequences)]
                        return [text.encode(text.render_chat(request.messages, request.tools, **request.options))] * sequences

                    return tokenize

                card = args.benchmark  # of a run of a benchmark card: the cell's other prompts are timed too, and the report names the cell
                outcome = perf.run(
                    session,
                    text,
                    text_path(requests[0] if real else None),
                    protocol,
                    _say,
                    name=name if real else f"{model.name}, reduced model",
                    facts=facts,
                    environment=environment,
                    sink=text_to,
                    report=report,
                    verdict=lambda held, blocks, missing: _verdict(args.stack, held, blocks, missing),
                    tag=TAG,
                    real=real,
                    source=requests[0].shown if real else "the seeded prompt",
                    text_path=seconds,
                    observer=observer,
                    pass_tokens=pass_tokens,
                    further=[text_path(request) for request in requests[1:]] if card is not None else (),
                    # every request renders and tokenizes for itself: the mode holds what each made against the ids the card recorded above
                    prompt_ids=None if card is None else [ids.tolist() for ids, _, _ in sets],
                    card=None if card is None else (lambda rounds, missing: card.timed_result(rounds, text.eos_ids, missing, [session.sequences])),
                )
                ok, blocks_judged, produced = outcome.passed, outcome.judged, outcome.produced
            else:
                ok, blocks_judged, produced, missing = _decode(
                    session,
                    text,
                    rule,
                    prompts,
                    tie_out,
                    check=args.stack != "reference",
                    checked_steps=CHECKED_STEPS if real else None,
                    sink=text_to,
                    pass_tokens=pass_tokens,
                )
                unobserved = unobserved or missing  # of the checks: the traced steps, or the one pass they trace on its own
            passed, judged = passed and ok, judged + blocks_judged
            if session.check_kernels and session.traced is not None:  # None: a run of the performance mode that ended at its first checks
                unobserved = unobserved or session.traced.unobserved
                censuses.append({"sequences": session.sequences, "prompt": index, **session.traced.dump()})
            for ids in produced:
                digest.update(b"".join(int(i).to_bytes(4, "little") for i in ids))
            # one prompt and one list of produced ids per sequence: in the seeded run every sequence has a prompt of its own
            dumped.append({"sequences": session.sequences, "prompt": index, "prompt_ids": [[int(i) for i in p] for p in prompts], "ids": produced})
    for session, _ in runs:
        session.close()  # a recorded step and its pool are released now, not when the session is collected
    if checkpoint is not None:
        checkpoint.close()
    sink.close()
    gib = 2.0**30
    grown = (facts.free_bytes - torch.cuda.mem_get_info(device)[0]) / gib
    _say()
    peak, reserved = torch.cuda.max_memory_allocated(device) / gib, torch.cuda.max_memory_reserved(device) / gib
    if outcome is not None:  # the performance mode resets PyTorch's peaks behind its checks: the process's peak is the larger of the two
        peak, reserved = max(peak, outcome.peaks[0] / gib), max(reserved, outcome.peaks[1] / gib)
    _say(
        f"{TAG} GPU memory: PyTorch peak {peak:.2f} GiB allocated, {reserved:.2f} GiB reserved; in use on the device grew by {grown:.2f} GiB "
        "since the plan (PyTorch's pool, CUDA libraries and kernel reservations of this process; other processes' changes included)"
    )
    mib = 2.0**20
    kept = [(session, max(session.pool_bytes)) for session, _ in runs if session.pool_bytes]
    if kept:  # of the sessions that recorded their step: what a recording took, beside what the plan counted for it
        took = " | ".join(f"{session.sequences} sequence{'s' if session.sequences > 1 else ''} {pool / mib:,.0f} MiB" for session, pool in kept)
        counted = ", ".join(f"{session._recorded_bytes() / mib:,.0f} MiB" for session, _ in kept)
        _say(
            f"{TAG} recorded step, memory in a pool of its own: {took} (PyTorch's reservation behind a recording less in front of it; "
            f"the plan counted {counted})"
        )
    allowance = getattr(model, "first_launch_reserve", {}).get(f"cc{facts.cc[0]}.x", 0)
    for name, block in first.plan.items():
        launches = block.first_launch()  # measured by the block: rows -> device bytes outside PyTorch's pool
        if launches:
            forms = " | ".join(f"{rows} row{'s' if rows > 1 else ''} {taken / mib:,.0f} MiB" for rows, taken in launches.items())
            allowed = f"the plan allowed {allowance / mib:,.0f} MiB on this class" if allowance else "the plan allows none on this class"
            measured = f"measured in this process, other processes' changes included; {allowed}"
            _say(f"{TAG} first launch of {name}, device memory outside PyTorch's pool: {forms} ({measured})")
    unwritten = []  # what a flag asked for and is not there
    if sink.error:  # the reader of standard output went away, or the file of --text-out stopped taking text
        unwritten.append(f"the generated text could not be written to {sink.name}: {sink.error}")
    if outcome is not None and outcome.unwritten:  # the report file of the performance mode
        unwritten.append(outcome.unwritten)
    # of a run of a benchmark card: what names the benchmark in a result, the prompts as run and the stop read from their new ids
    block = _card_result(args, outcome, [run["ids"][0] for run in dumped[: len(sets)]], getattr(text, "eos_ids", ()), args.sequences)
    if block is not None and (outcome is None or outcome.data is None):  # the report of the performance mode has said it
        _say("\n".join(f"{TAG} benchmark card: {line}" for line in block["lines"]))
    if args.dump_tokens is not None:
        error = _dump(args.dump_tokens, args.stack, dumped, benchmark_card=block)
        if error:
            unwritten.append(error)
        else:
            _say(f"{TAG} token ids of {len(dumped)} prompt set(s) written to {os.path.basename(args.dump_tokens)}")
    if args.dump_census is not None:
        if not any(run["steps"] for run in censuses):  # no launch record was kept: there is nothing to write
            why = f"kernels not observed: {unobserved}" if unobserved else "the kernels line of the checks says why"
            error = f"--dump-census {os.path.basename(os.path.normpath(args.dump_census))}: no launch records to write ({why})"
        else:
            gpu = {"name": facts.name, "compute_capability": list(facts.cc), "sm_count": facts.sm_count}
            traced_steps = TRACED_STEPS if outcome is None else outcome.data["traced"]["steps"]
            error = _dump(args.dump_census, args.stack, censuses, "--dump-census", schema=3, gpu=gpu, traced_steps=traced_steps)
        if error:
            unwritten.append(error)
        else:
            _say(f"{TAG} launch records of {len(censuses)} traced pass(es) written to {os.path.basename(args.dump_census)}")
    if real:
        _say(f"{TAG} checkpoint weights, greedy decoding; ids hash {digest.hexdigest()[:12]}")
    else:
        _say(f"{TAG} seeded weights: the output is not language; ids hash {digest.hexdigest()[:12]}")
    verdict = _verdict(args.stack, passed, judged, unobserved)
    if unwritten:  # the run is done and its verdict stands, but what was asked for is not there
        _say(f"{TAG} ERROR {'; '.join(unwritten)} (the run itself: {verdict})")
        return 1
    _say(f"{TAG} {verdict}")
    return 0 if passed else 1


def _speculate(session, text, rule, prompt, sampling, forced=None, sink=None, traced=True, later=None):
    """One prompt through the loop of speculative decoding, the traced pass and the report.  Returns ``(the new tokens, the
    count every step kept, the count every step was scheduled to keep -- None on the drafter's own proposals)``.
    ``traced=False`` is the checked request of the performance mode: no profiler pass comes before that mode's last timed
    request, so the traced pass and the report are the mode's own, behind its timed requests.  ``later``, of that request:
    a list that takes the text of a checkpoint in the place of the sink -- the mode writes it once, behind its report.

    The loop: ``prefill`` (decode steps, the drafter's passes over the prompt; on route ``prompt-pass`` prompt passes, the
    drafter's call behind each) and the read of the first new token; then per
    step ``speculate`` -- the drafter's passes and one verify step, nothing read --, the ONE host read of the pair,
    ``sampling.accepted`` on the host, ``accept``.  The tokens of a step are the greedy tokens of its kept rows; those
    behind an end token or the limit are not emitted.  ``forced`` ``[new tokens so far - 1, scheduled count]`` -> the
    drafted tokens of a scheduled step, on the device before the loop: the step verifies them in the place of the
    drafter's (``force=``), and the count it keeps is still the comparison's.

    The text of a checkpoint goes to ``sink`` piece by piece between the host read of a step and the next launch, or
    once after the report; seeded weights give no language and their text is written nowhere.  The report is printed
    here, before any check: its bytes of a step follow where the session stands."""
    language = not getattr(text, "synthetic_text", True)
    sink = serving_options.TextSink() if sink is None else sink
    streamed = language and sink.streamed
    drafted = session.draft_tokens
    new_tokens = f"{rule.limit} new tokens" if rule.force_tokens is not None else f"up to {rule.limit} new tokens"
    where = sink.announced() if language else "the report and the text follow, the text is not streamed"
    if not traced:  # the checked request of the performance mode: its report is the mode's, behind the timed requests
        where = "the checks follow, then the performance mode; the text is not streamed"
    through = "through the decode step, each but the first behind one pass of the drafter"
    if session.prefill_route == PROMPT_PASS:
        from model_samples.loop import parts_text  # the helper layer is loaded: the session is one of its objects

        fed_as = parts_text(session.prompt_parts(int(prompt.numel())))
        through = f"in prompt passes ({fed_as}), the drafter called once behind every pass and for one pass in front of every part but the first"
    _say(
        f"{DRAFT_TAG} decoding: {int(prompt.numel())} prompt tokens {through}, then "
        f"{new_tokens} in steps of {drafted} draft passes and one verify step{', and a traced pass' if traced else ''}; {where}",
        flush=True,
    )
    tokens = session.read(session.prefill([prompt]))  # the first new token: the greedy token of the prompt's last row
    produced, stream, pieces, scheduled, done, text_seconds = [], text.decoder(prompt), "", [], False, 0.0
    while True:
        started = time.perf_counter()
        for token in tokens:
            if not done:
                produced.append(token)
                piece = stream.push(token)
                pieces += piece
                if streamed:
                    sink.write(piece)  # as it is generated: this write is part of the turnaround between two steps
                done = rule.ends(token) or len(produced) >= rule.limit
        text_seconds += time.perf_counter() - started
        if done:
            break
        force = None
        if forced is not None:  # a scheduled step: a row of a table built before the loop -- a view by two host integers
            scheduled.append(len(scheduled) % (drafted + 1))
            force = forced[len(produced) - 1, scheduled[-1]].view(1, drafted)
        ((window, greedy),) = session.read(session.speculate(force))  # the drafter's passes, one verify step; the ONE host read of the step
        kept = sampling.accepted(window, greedy)  # the drafted tokens the model would have chosen itself: host arithmetic
        session.accept(kept)  # the state stands at the last kept token; nothing is launched or copied
        tokens = greedy[: kept + 1]
    session.read_tail()  # of a request whose verify steps were replays: what their own last launches left, read before anything replays again
    rest = "" if not language else stream.close()  # what a text that stopped inside a character still owes
    if streamed:
        sink.write(rest + "\n")
    kept_counts = list(session.record.accepted_all)
    session.report().text_path["text_out"] = text_seconds / max(len(produced), 1)
    if traced:
        session.trace(DRAFT_TRACED_STEPS)  # the first steps again, under the profiler, behind the prompt replayed untraced
        _say(session.report().text())
    if not language:
        _say(f"text out              {len(produced)} tokens in {len(kept_counts)} steps (seeded weights: not language): {pieces[:48]!r}")
    else:
        ended = "ended at the end token" if rule.ends(produced[-1]) else f"stopped after {len(produced)} tokens"
        where = sink.reported(pieces + rest) if later is None else f"goes to {sink.name} after the performance report"
        _say(f"text out              {len(produced)} tokens in {len(kept_counts)} steps, {ended}: {where}", flush=True)
        if later is not None:  # the checked request of the performance mode: nothing is written before its checks and its report
            later.append(pieces + rest)
        elif not streamed:
            sink.write(pieces + rest + "\n")
    return produced, kept_counts, (scheduled if forced is not None else None)


def _check(session, plain, tie_out, produced, scheduled, stream, prompt_tokens, real, deferred=False):
    """The checks of one prompt: the run against decode steps of the same tokens (``tie_out.speculative_checks``), the ids
    of both arms where a plain run made a stream, and the checks of every run (``tie_out.run_checks``).  Returns ``(held,
    provider blocks judged, the blocks of the drafter's plan a call of which was judged against its reference chain)``.
    ``deferred``: the kernel check is the caller's, behind a traced request it makes later (the performance mode).
    On route ``prompt-pass`` both of these checks feed the prompt by the route, in the parts the run fed it in: what holds
    a pass and the drafter's call behind it against decode steps is the caller's, behind this (``_route_checks``)."""
    routed = session.prefill_route == PROMPT_PASS
    steps = f"the first {DRAFT_TRACED_STEPS} steps" if real else "every step"
    own = f"the first {DRAFT_CHECKED_PROMPT_STEPS} prompt steps and the first {DRAFT_CHECKED_STEPS} steps" if real else "every step"
    if routed:  # the prompt is fed again in its parts: no prompt token is a step of these checks
        own = f"the first {DRAFT_CHECKED_STEPS} steps behind the prompt" if real else "every step behind the prompt"
    same = "decode steps of the same tokens behind the same prompt passes" if routed else "decode steps of the same tokens"
    also = "; the kernels of the traced steps against the plan" if session.check_kernels and not deferred else ""
    # the drafter's blocks on a provider are judged too, under a line of their own: said where its plan has one
    drafters = " and of the drafter's passes" if any(row.band != "same" for row in session.draft_plan.rows.values()) else ""
    _say(
        f"{DRAFT_TAG} checks on {steps}: the run against {same} (tokens, kept state, position, prompt, recorded, bytes, "
        f"rejected rows, the drafter's cache and proposals); then on {own} against the {session.reference_precision}-accumulated reference "
        f"(replay with the drafter's proposals, every provider block of the model{drafters}, the tokens){also}",
        flush=True,
    )
    replayed = tie_out.recorded_speculative(session) if session.mixed else None  # read here: the comparison below resets the session
    if session.record.count:
        against = tie_out.speculative_checks(session, plain, scheduled)
        _say(against.text())
        held = against.ok
        if replayed is not None:  # what no recomputation from Python sees of a replayed verify step
            _say("\n".join(replayed[1]))
            held = held and replayed[0]
    else:  # the first new token ended the request: a line that compares nothing is not printed as a pass
        _say("speculative against decode: no step ran behind the prompt (its first new token ended the request): nothing to compare    REPORTED")
        held = True
    same = True
    if stream is not None:  # a token this loop emitted reaches no line of the comparison: the ids of both arms are held here
        new = len(produced)
        same = produced == stream[:new]
        differs = "" if same else f"; the first that differs is new token {next(i for i, (a, b) in enumerate(zip(produced, stream)) if a != b) + 1}"
        _say(
            f"  ids               the {new} new tokens of the speculative run against the plain run's of this process: ids hash {_ids_hash(produced)}, "
            f"plain {_ids_hash(stream[:new])}{differs}    {'PASS' if same else 'FAIL'}"
        )
    checks = tie_out.run_checks(
        session,
        prompt_tokens=prompt_tokens,
        max_steps=DRAFT_CHECKED_STEPS if real else None,
        second_reference=real,
        max_prompt_steps=DRAFT_CHECKED_PROMPT_STEPS if real else None,
        **({"kernels": tie_out.DEFERRED} if deferred else {}),
    )
    _say(checks.text())
    return held and same and checks.ok, checks.judged, checks.drafter_judged


def _route_checks(session, tie_out, prompt, new, stream, pass_tokens) -> bool:
    """What the checks of a run with draft tokens on route ``prompt-pass`` cannot see -- they feed both of their sides by the
    route --, held in the run's own verdict on every stack: the pass check (``tie_out.pass_checks``: the prompt's passes
    against decode steps of the reference stack) and the draft check (``tie_out.draft_pass_checks``: the draft tokens
    behind the passes against draft tokens behind decode steps of the run's own stack, ``new`` new tokens of each).
    ``pass_tokens``: the prompt tokens both hold, the first ones (``None``: the whole prompt); ``stream``: the new tokens
    of the plain run of a seeded run, which schedule the drafted tokens of the draft check.  Both leave the session
    reset; returns whether every gated line of both held."""
    fed = int(prompt.numel())
    _, held = tie_out.pass_held(session, fed, pass_tokens)  # what the pass check holds, in the words of its own first line
    _say(
        f"{DRAFT_TAG} pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token ({held}); "
        "then the draft check: the draft tokens behind the passes against draft tokens behind decode steps of this stack, a decode step and a "
        "pass of the drafter per held prompt token",
        flush=True,
    )
    passes = tie_out.pass_checks(session, [prompt], max_tokens=pass_tokens)
    _say(passes.text())
    drafts = tie_out.draft_pass_checks(session, [prompt], new, max_tokens=pass_tokens, stream=stream)
    _say(drafts.text())
    return passes.ok and drafts.ok


#: how the first line of a run with draft tokens ends: on a stack the family checks, where the plan decides the drafter's rows
#: from its table, and on every other stack, where each of them is a reference chain but the three that are PyTorch's own launches
DRAFTER_BY_TABLE = "the drafter runs on the rows of its own table"
DRAFTER_ON_CHAINS = "the drafter runs on reference blocks"
#: why a block of the drafter is on its chain: the rows of the drafter's table that serve this run -- its stack, its GPU class,
#: its widths, its row counts -- name no kernel for the block.  It says nothing about which kernels exist
NO_KERNEL_ROW = "the drafter's table names no kernel for them in this run"


def _drafter_line(session, judged=(), called=()) -> str:
    """The line a run with draft tokens ends its report with, every block of a draft pass counted once: the blocks a
    provider's kernel served, the blocks on reference chains, and the blocks that are launches of PyTorch's own with
    nothing formed on the host, which a recorded step can hold (the embedding lookup, SiLU x up, the token choice over a
    list no entry serves); or, where the plan put every block on its chain, that nothing of the drafter was compared.

    ``called``: the blocks of the drafter's plan that a pass of the run called (``Session.draft_called``).  "Ran" is said
    of those alone -- it is read from the calls, never from the plan.  A request that ends at its first new token runs
    the head of no pass, and behind a prompt of one token no pass at all: the blocks no pass called are named as that,
    and where none was called the line says what the plan selected and that none of it ran.

    ``judged``: the blocks of the drafter's plan a call of which the run's checks held against the reference, on their
    line of the drafter's passes (``Checks.drafter_judged``; of a run of several prompts, by the checks of any of them,
    as ``called`` is over its prompts).  "Judged" is said of those alone -- it is read from the checks, never from the
    plan -- and a block on a kernel of which they judged no call is named as that.

    A block is on its chain for one of two reasons, and each is said of the blocks it is true of: the rows of the
    drafter's table that serve this run name no kernel for it (``NO_KERNEL_ROW``), or the table has a kernel row for it
    and the run selected the chain with ``--provider``.  Where no block the line counts is on a chain it says so in
    the place of the count."""
    plan, table = session.draft_plan, session.drafter.provider_table
    parts = plan.parts()
    ran = [part for part in parts if part[1] in called]
    idle = [label for label, name, _, _, _ in parts if name not in called]
    of = ran or parts  # what the line counts: the blocks a pass called, or -- where no pass ran -- the blocks of the plan
    on = [(label, name) for label, name, _, row, block in of if not row.fallback and block.provider != "PyTorch"]
    served = [label for label, _ in on]
    chains = [label for label, _, _, row, _ in of if row.fallback]
    chosen = [label for label, name, _, row, _ in of if row.fallback and name in plan.overridden and any(not other.fallback for other in table[name])]
    unrowed = NO_KERNEL_ROW if not chosen else NO_KERNEL_ROW.replace("for them", "for the others")
    own = [label for label, _, _, row, _ in of if not row.fallback and label not in served]
    if not ran:  # the request ended before any pass: what the plan selected, and no word that says it ran
        why = f"{', '.join(chosen)} selected there with --provider" if chosen else ""
        why += ("; " if why else "") + unrowed if len(chosen) < len(chains) else ""
        kernels = f"provider kernels for {len(served)} of its {len(parts)} blocks ({', '.join(served)})" if served else "no provider kernel"
        on_chains = f"reference chains for {len(chains)} ({why})" if chains else "a reference chain for none"
        return (
            f"the drafter made no pass in this run and none of its blocks was called: its plan selected {kernels}, "
            f"{on_chains} and PyTorch's own launches for {len(own)} ({', '.join(own)})"
        )
    # a run that ended before a whole pass -- the passes over a prompt have no head -- called some blocks of the plan and not the others
    uncalled = f"; no pass of this run called the other {len(idle)} block{'s' if len(idle) > 1 else ''} of its plan ({', '.join(idle)})" if idle else ""
    if not served:
        why = f"this run selected the reference block of {', '.join(chosen)} with --provider" if chosen else ""
        why += ("; " if why else "") + unrowed if len(chosen) < len(chains) else ""
        return f"the drafter ran on reference blocks: none of its blocks was compared with a provider ({why}){uncalled}"
    why = f"{', '.join(chosen)} selected there with --provider" if chosen else ""
    why += ("; " if why else "") + unrowed if len(chosen) < len(chains) else ""
    compared, missed = [label for label, name in on if name in judged], [label for label, name in on if name not in judged]
    held = "judged against the reference on the line of the drafter's passes"
    if not compared:
        held = "no call of them was judged against the reference by the checks above"
    elif missed:
        held = f"{', '.join(compared)} {held}, no call of {', '.join(missed)} judged there"
    on_chains = f"{len(chains)} on reference chains ({why})" if chains else "none on a reference chain"
    return (
        f"the drafter ran {len(served)} of its {len(parts)} blocks on provider kernels ({', '.join(served)}: {held}), "
        f"{on_chains} and {len(own)} on PyTorch's own launches, which a recorded step can hold ({', '.join(own)}){uncalled}"
    )


def _draft_run(args) -> int:
    """A run with draft tokens, from the imports to its last line: one request, the prompt through decode steps behind
    the drafter's passes -- or, on route ``prompt-pass``, in prompt passes with the drafter's call behind each --, then
    steps of draft passes and one verify step, held against a plain session of the same tokens on the same route."""
    try:
        import cudnn  # noqa: F401  before torch: the first cuDNN library loaded wins
        import torch
    except ImportError as error:
        _say(f"{DRAFT_TAG} SKIP needs nvidia-cudnn-frontend and PyTorch ({error}): see samples/models/README.md")
        return 0
    from model_samples import Checkpoint, EnvironmentMismatch, Session, StopRule, TextIO, census, check_environment, loop, sampling, tie_out
    from model_samples.blocks import DeviceFacts, MissingPackage, parse_overrides
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    if not torch.cuda.is_available():
        _say(f"{DRAFT_TAG} SKIP needs a CUDA GPU")
        return 0
    device = torch.device("cuda", torch.cuda.current_device())
    real = args.model is not None
    checkpoint, described = None, 0.0
    try:  # what a user can get wrong: one ERROR line, before the plan
        if args.sequences != 1:
            raise ValueError(f"--sequences {args.sequences}: {loop.ONE_SEQUENCE}")
        overrides = parse_overrides(args.provider)
        for flag, path in (("--dump-tokens", args.dump_tokens), ("--text-out", args.text_out)):
            if path is not None:
                _writable(flag, path)
        perf_draft = report = None
        if args.perf:  # the report file's name is fixed now: one that exists is never written over, and that is known before the load
            perf_draft = importlib.import_module("model_samples.perf_draft")  # the mode's module: an ordinary run does not import it
            report = perf_draft.default_report_name() if args.perf_report is None else args.perf_report
            _writable("--perf-report", report)
            if os.path.exists(report):
                raise ValueError(f"--perf-report {os.path.basename(os.path.normpath(report))}: the file exists, and a report file is never written over")
            for flag, path in (("--dump-tokens", args.dump_tokens), ("--text-out", args.text_out)):
                if path is not None and os.path.realpath(path) == os.path.realpath(report):  # written behind the report, over it
                    raise ValueError(
                        f"--perf-report and {flag} name one file, {os.path.basename(os.path.normpath(report))}: a report file is never written over"
                    )
        if real and args.text_out is None and sys.stdout is None:  # closed before the process started (>&-): known now, said now
            raise ValueError("standard output is closed and the generated text has nowhere to go; redirect it, or name a file with --text-out")
        if args.speculative_config is not None:  # a client's object: the one that is read, key by key
            drafted, config_line = serving_options.parse_speculative_config(args.speculative_config, "--speculative-config")
            if args.draft_tokens is not None and args.draft_tokens != drafted:
                raise ValueError(
                    f"--draft-tokens {args.draft_tokens} and --speculative-config name two counts of drafted tokens, {args.draft_tokens} and "
                    f"{drafted}; a run has one"
                )
        else:  # --draft-tokens N alone: the default object with N drafted tokens, answered by the same rules
            config = {**json.loads(serving_options.SPECULATIVE_DEFAULT), "num_speculative_tokens": args.draft_tokens}
            drafted, config_line = serving_options.parse_speculative_config(json.dumps(config), f"--draft-tokens {args.draft_tokens}")
        every = 2 + drafted * (drafted + 1) // 2  # the new tokens a schedule needs to keep every count once
        if not real and not args.forced and not args.perf:  # the performance mode's count is the one that was typed: it is never raised
            args.force_tokens = max(args.force_tokens, every)
        if not real and args.force_tokens < every:
            typed = f"--perf-steps {args.perf_steps}" if args.perf else f"--force-tokens {args.force_tokens}"
            least = f": --perf-steps {every - 1} or more, the count behind a request's first new token" if args.perf else ""
            raise ValueError(
                f"{typed}: the seeded run schedules its steps to keep 0 to {drafted} drafted tokens in turn and needs "
                f"{every} new tokens to keep every count once{least}"
            )
        if real:  # the text side and the description of the checkpoint and of its drafter: config and shard headers, no weights
            describing = time.perf_counter()
            text = TextIO.from_checkpoint(args.model)
            checkpoint = Checkpoint.describe(args.model)
            model = QwenDense.describe(checkpoint)
            name = os.path.basename(os.path.normpath(args.model)) or "."
            if text.vocab_size > model.geometry.vocab:
                raise ValueError(
                    f"--model {name}: the tokenizer has {text.vocab_size:,} ids, the model's embedding table {model.geometry.vocab:,} rows: "
                    "not the tokenizer of this checkpoint"
                )
            drafter = QwenDenseDrafter.describe(checkpoint, model, draft_vocab=args.draft_vocab)
            if "-" in args.messages:  # said before a read that waits for whoever writes to standard input
                _say(f"{DRAFT_TAG} --messages -: reading the request from standard input", flush=True)
            requests = _requests(args, name)
            described = time.perf_counter() - describing
        else:
            model = QwenDense.reduced(layers=args.layers)
            text = TextIO.synthetic(model.geometry.vocab)
            drafter = QwenDenseDrafter.seeded(model)
            requests = [serving_options.Request([], None, {}, "the seeded prompt")]
    except NotImplementedError as error:
        _say(f"{DRAFT_TAG} SKIP {error}")
        return 0
    except (ValueError, OSError) as error:
        _say(f"{DRAFT_TAG} ERROR {_reason(error)}")
        return 1
    facts = DeviceFacts.probe(device)
    turns = f"0, 1, .., {drafted}" if drafted > 2 else ", ".join(str(count) for count in range(drafted + 1))
    scheduled = f"acceptance is scheduled, not measured: the drafted tokens of every step are replaced by the plain run's tokens for {turns} "
    scheduled += "positions in turn and by another token behind them"
    what = checkpoint.summary() if real else "reduced model: " + "; ".join((*model.reductions, scheduled))
    # said before the plan: on a stack the family checks, a kernel of the package serves the drafter's blocks that have one, on
    # the GPU classes of its rows -- the drafter's table, printed with the plans, says which; on every other stack none does
    _say(f"{DRAFT_TAG} {model.name} speculative decode | {what} | {DRAFTER_BY_TABLE if args.stack in model.checked_stacks else DRAFTER_ON_CHAINS}")
    plural = "s" if drafted > 1 else ""
    _say(f"{DRAFT_TAG} {facts.name} ({facts.class_text}, {facts.sm_count} SMs) | 1 sequence, {drafted} drafted token{plural} a step | stack {args.stack}")
    if real:
        _say(f"{DRAFT_TAG} {text.name}")
        _say(f"{DRAFT_TAG} {serving_options.greedy_line(text.generation_defaults)}")
        if args.benchmark is not None:  # the benchmark this run is: the card and the cell by their digests
            _say(f"{DRAFT_TAG} {args.benchmark.line()}")
        for request in requests:  # a request body: every field of it, answered
            if request.line():
                _say(f"{DRAFT_TAG} {request.line()}")
    _say(f"{DRAFT_TAG} {config_line}")
    _say(f"{DRAFT_TAG} {drafter.vocabulary.text()}")

    started = time.perf_counter()
    try:  # every prompt is rendered and encoded before anything is planned: the longest request sizes the state
        sets = []  # per prompt: (prompt ids, the seconds of the text path, its stop rule)
        for request in requests:
            # the seeded prompt is the one a plain run feeds its sequence 0: an open assistant turn that ends in the sequence's own token
            messages = request.messages if real else _seeded_messages(0)
            options = request.options if real else {"add_generation_prompt": False}
            render = time.perf_counter()
            rendered = text.render_chat(messages, request.tools, **options)
            tokenize = time.perf_counter()
            ids = text.encode(rendered)
            seconds = {"render": tokenize - render, "tokenize": time.perf_counter() - tokenize}
            if not int(ids.numel()):
                raise ValueError(f"{request.shown}: the checkpoint's chat template and tokenizer turn it into no token; there is nothing to decode from")
            if args.benchmark is not None:  # the ids the cell's prompt became: kept for the results, held against a digest the card pins
                args.benchmark.ran(len(sets), ids.tolist(), request.options)
            flag = args.max_new_tokens if args.limit_given else None
            # a verify step writes a row for every drafted token: the last step of a request writes drafted - 1 rows behind its last new
            # token, and the limit of new tokens is held against the context length together with them
            of_cell = args.benchmark is not None  # the forced count is the cell's: an error names the cell, not a flag the card refuses
            limit, note = serving_options.new_tokens(
                request, int(ids.numel()), args.max_model_len, flag, args.force_tokens, args.limit_flag, reserve=drafted - 1, of_cell=of_cell
            )
            if note:
                _say(f"{DRAFT_TAG} {note}")
            sets.append((ids, seconds, StopRule(text.eos_ids, max_new_tokens=limit, force_tokens=args.force_tokens)))
    except ValueError as error:  # a template that refuses its messages or renders them to nothing; a request beyond the context
        _say(f"{DRAFT_TAG} ERROR {error}")
        return 1
    routed = args.prompt_route == PROMPT_PASS  # the prompt in prompt passes, the drafter called once behind each; the default feeds decode steps
    # what the pass check and the draft check of such a run hold (None: the whole prompt): the flag's count, else the seeded run's whole
    # prompt and a checkpoint's first tokens
    pass_tokens = PASS_CHECKED_TOKENS if real else None
    if args.pass_check_tokens is not None:
        pass_tokens = None if args.pass_check_tokens == "all" else args.pass_check_tokens
    # a step at position p needs p + drafted + 1 positions: the last step of a run can start at its last new token but one
    common = dict(
        sequences=1,
        stack=args.stack,
        prefill=args.prompt_route,
        device=device,
        overrides=overrides,
        reference_precision=args.reference_precision,
        capacity=max(int(ids.numel()) + rule.limit for ids, _, rule in sets) + drafted - 1,
        max_model_len=args.max_model_len,
        check_kernels=args.check_kernels,
        # a forced count: the end tokens are kept out of the model's token choice on both sessions; the drafter's proposals are not touched
        end_tokens_out=all(rule.end_tokens_out for _, _, rule in sets),
    )
    # the plain session loads: it is handed the checkpoint.  It makes the token stream of a seeded run and is what every run is compared with
    # ... on the model's rows alone: a --provider that names a block of the drafter selects a row of the drafter's plan, which the
    # session with the drafter resolves; a name neither table holds is that session's to refuse, with the blocks of both tables
    # ... and, on route prompt-pass, the rows of the blocks a pass alone has: the plain session feeds the same passes
    of_pass = model.pass_model().provider_table if routed else {}
    of_model = {block: key for block, key in overrides.items() if block in model.provider_table or block in of_pass}
    try:
        plain = Session(model, text, checkpoint=checkpoint, record_steps=1 if real else None, **{**common, "overrides": of_model})
    except loop.RouteRefused as error:  # what route prompt-pass does not serve, in the session's sentence: before anything is planned or loaded
        _say(f"{DRAFT_TAG} ERROR --prompt-route {args.prompt_route}: {error}")
        return 1
    recorded = max(DRAFT_CHECKED_PROMPT_STEPS, DRAFT_TRACED_STEPS) if real else None
    # the sample's stack records the verify step and the prompt's decode step of the session with the drafter, and its drafter's passes where
    # the drafter's plans can be recorded; else those passes are launched from Python, and the line behind the load says why.  The performance
    # mode with draft tokens runs on the same session: its report states what its timed requests launched from Python, by a count
    capture = args.stack == SAMPLE_STACK and not args.no_capture
    try:
        session = Session(model, text, share=plain, draft_tokens=drafted, drafter=drafter, record_steps=recorded, capture=capture, **common)
    except loop.RouteRefused as error:
        _say(f"{DRAFT_TAG} ERROR --prompt-route {args.prompt_route}: {error}")
        return 1
    if args.stack != "reference":  # said before a phase that prints nothing, outside its timed interval
        _say(
            f"{DRAFT_TAG} planning: on a GPU an entry of this stack builds its kernel for each kind of step now, before anything is loaded "
            "(what it needs of the installed toolchain is asked here; a first build prints nothing while it runs)",
            flush=True,
        )
    planning = time.perf_counter()
    try:  # every plan of the run before the first load, and ONE memory sentence, the drafter in it: nothing skips after this
        # what a library row of the stack does at its first use beyond an entry's build, said before it is made (as a plain run says it)
        for note in dict.fromkeys(note for each in (plain, session) for note in each.resolve().announcements()):
            _say(f"{DRAFT_TAG} planning: {note}", flush=True)
        tables = [plain.plan_table([session]), session.plan.table(), loop.PART_ROWS if routed else loop.PROMPT_ROWS, session.prefill_plan.table()]
        tables += [(loop.DRAFTER_PASS_ROWS if routed else loop.DRAFTER_ROWS).format(calls=drafter.calls_per_pass()), session.draft_plan.table()]
        if routed:  # under the drafter's table its call behind a pass of a full chunk, then the pass itself: as the session prints its tables
            tables += [session.write_table(), session.pass_table()]
    except loop.RouteRefused as error:  # a block of the drafter's call behind a pass that is no reference chain: read from the plans, before the load
        _say(f"{DRAFT_TAG} ERROR --prompt-route {args.prompt_route}: {error}")
        return 1
    except MissingPackage as error:  # a package the stack calls is not installed: the run stops here, and no other stack takes its place
        _say(f"{DRAFT_TAG} ERROR the stack {args.stack} cannot run: {error}")
        return 1
    except NotImplementedError as error:
        _say(f"{DRAFT_TAG} SKIP {error}")
        return 0
    except ValueError as error:
        _say(f"{DRAFT_TAG} ERROR {error}")
        return 1
    plain.stages.add("import", started - _START - described)
    if real:
        plain.stages.add("describe", described)
    plain.stages.add("plan", time.perf_counter() - planning)
    try:  # after the plan: a GPU this sample does not serve skips, whatever is installed
        environment = check_environment()
    except EnvironmentMismatch as error:
        _say(f"{DRAFT_TAG} ERROR {error}")
        return 1
    _say(f"{DRAFT_TAG} {environment.header()}")
    clock = "clock not locked: timings are for orientation only"
    if args.perf_clock_lock is not None:  # a declaration of the performance mode: its report holds it against the clock it observes
        clock = f"clock lock declared: {args.perf_clock_lock} MHz, set outside this sample, which sets no clock"
    _say(f"{DRAFT_TAG} {clock} | reference precision {args.reference_precision}")
    counts = [(request.shown, int(ids.numel())) for request, (ids, _, _) in zip(requests, sets)]
    if routed:  # the parts of every prompt, and what the plan of a pass says serves its blocks
        counts = [(shown, tokens, loop.parts_text(session.prompt_parts(tokens))) for shown, tokens in counts]
    _say(f"{DRAFT_TAG} {serving_options.speculative_line(counts, drafted, loop.pass_blocks_text(session.pass_blocks()) if routed else '')}")
    protocol = observer = None
    if args.perf:  # before the load: what the mode will run, a rule and counts; the GPU and the host before the load -- nothing is set
        protocol = perf_draft.Protocol(args.perf_warmup, args.perf_steps, args.perf_requests)
        # what the session decided before its load: no step recorded (None), its verify step alone (False), its drafter's passes too (True)
        steps = None if not capture or session.recordable() else not session.draft_recordable()
        tokens = int(sets[0][0].numel())
        _say(f"{DRAFT_TAG} {perf_draft.line(protocol, drafted, tokens, steps, session.prompt_parts(tokens))}")  # on route prompt-pass: the parts
        observer = perf_draft.Observer(device, args.perf_clock_lock)
        observer.read("before the load")
    _say()
    _say("\n".join(tables))
    if session.check_kernels:  # the kernel table of the verify plan, first part: from the plan alone, before the load
        _say(census.table(session.plan))
    plain.load()
    session.load()  # the drafter is loaded here, with the model's embedding table
    _say(f"{DRAFT_TAG} {plain.stages.line()}")
    _say(f"{DRAFT_TAG} the session with the drafter: {session.stages.line()}")
    _say(f"{DRAFT_TAG} {_draft_launch_line(session, args.stack, args.no_capture, mode=args.perf)}")
    if session.check_kernels:  # second part: what the entries, now built, state about their launches
        _say(census.stated(session.plan))

    passed, judged, digest, dumped, unobserved = True, 0, hashlib.sha256(), [], ""
    # the drafter's blocks a call of which the checks of a prompt judged against their reference chains: what the last line says was
    # judged.  Over the prompts of the run, as the blocks its passes called are (``Session.draft_called``): a block that a pass of one
    # prompt ran and that prompt's checks did not judge fails the run there, by a line of those checks
    compared = ()
    sink = serving_options.TextSink(args.text_out, streamed=not args.no_stream and not args.perf)  # the mode writes the text once, behind its report
    vocab = model.geometry.vocab
    outcome = None  # of the performance mode
    card = args.benchmark  # of a run of a benchmark card: the mode times the cell's other prompts too, and every result names the cell
    # the performance mode makes its requests itself: it is handed the first prompt, and of a benchmark card the others to time
    for index, (prompt, seconds, rule) in enumerate(sets[:1] if args.perf else sets):
        if index:  # a session keeps nothing between two prompts
            _say()
            session.reset(fresh=True)
            session.record_step()  # of a session that replays: the fresh state's steps, recorded in front of the request
        if real:
            _say(f"prompt {index + 1} of {len(sets)}        {int(prompt.numel())} tokens")
        stream, forced = None, None
        if not real:  # the plain run first: the token stream the scheduled drafts are cut from, and what the ids are held against
            ids = plain.prefill([prompt])
            stream = plain.read(ids)
            for _ in range(rule.limit + drafted - 2):
                ids = plain.step(ids)
                stream += plain.read(ids)
            table = [[tie_out.forced_drafts(stream[done:], length, drafted, vocab) for length in range(drafted + 1)] for done in range(1, rule.limit)]
            forced = torch.tensor(table, dtype=torch.int32, device=session.device)  # every scheduled window of the run: one copy, before the first step
        session.new_report()
        session.report().text_path.update(seconds)
        owed = [] if args.perf else None  # the text of the mode's checked request: written behind the mode's report
        produced, kept, scheduled = _speculate(session, text, rule, prompt, sampling, forced, sink, traced=not args.perf, later=owed)
        ok, blocks_judged, of_drafter = _check(session, plain, tie_out, produced, scheduled, stream, int(prompt.numel()), real, deferred=args.perf)
        if routed:  # what the checks above cannot see: they feed both of their sides by the route.  On every stack, and counted into the verdict
            ok = _route_checks(session, tie_out, prompt, len(produced), stream, pass_tokens) and ok
        if args.perf:  # the mode behind its checked request: the warm-up and the timed requests, the traced request, the kernel check, the report
            outcome = perf_draft.run(
                session,
                prompt,
                (produced, kept),
                protocol,
                sampling.accepted,
                _say,
                name=name if real else f"{model.name}, reduced model",
                facts=facts,
                environment=environment,
                report=report,
                held=ok,
                judged=blocks_judged,
                forced=forced,
                traced_steps=DRAFT_TRACED_STEPS,
                tag=DRAFT_TAG,
                real=real,
                source=requests[0].shown,
                observer=observer,
                sink=sink,
                text=owed[0] if owed else None,
                further=[ids for ids, _, _ in sets[1:]] if card is not None else (),
                card=None if card is None else (lambda rounds, missing: card.timed_result(rounds, text.eos_ids, missing)),
            )
            ok = outcome.passed
        passed, judged = passed and ok, judged + blocks_judged
        compared = tuple(dict.fromkeys((*compared, *of_drafter)))
        if session.check_kernels:
            unobserved = unobserved or (outcome.unobserved if args.perf else session.traced.unobserved)
        digest.update(b"".join(int(i).to_bytes(4, "little") for i in produced))
        dumped.append({"sequences": 1, "prompt": index, "prompt_ids": [[int(i) for i in prompt]], "ids": [produced], "kept": kept})
    if checkpoint is not None:
        checkpoint.close()
    sink.close()
    gib, mib = 2.0**30, 2.0**20
    grown = (facts.free_bytes - torch.cuda.mem_get_info(device)[0]) / gib
    _say()
    peak, reserved = torch.cuda.max_memory_allocated(device) / gib, torch.cuda.max_memory_reserved(device) / gib
    _say(
        f"{DRAFT_TAG} GPU memory: PyTorch peak {peak:.2f} GiB allocated, {reserved:.2f} GiB reserved; in use on the device grew by {grown:.2f} GiB "
        "since the plan (PyTorch's pool, CUDA libraries and kernel reservations of this process; other processes' changes included)"
    )
    if session.pool_bytes:  # what the recordings took, by the kind of step, beside what the plan counted for them: each sequence a pool of its own
        pools = session.pool_of  # the largest of each kind: a recording is released with its state, its figure stays
        both = "prompt" in pools  # the prompt's decode step was recorded too
        took = f"{pools.get('verify', 0) / mib:,.0f} MiB for the verify step"
        if both:
            took += f" and {pools['prompt'] / mib:,.0f} MiB for the prompt's decode step"
        if "draft" in pools:  # ... and the drafter's passes: two sequences, which hold the rows and the logits of every pass
            took += f", {pools['draft'] / mib:,.0f} MiB for the drafter's passes and {pools.get('draft_first', 0) / mib:,.0f} MiB for those of a first step"
        _say(
            f"{DRAFT_TAG} recorded {'steps, memory in pools of their own' if both else 'step, memory in a pool of its own'}: {took} "
            f"(PyTorch's reservation behind a recording less in front of it; the plan counted {session._recorded_bytes() / mib:,.0f} MiB)"
        )
    allowance = getattr(model, "first_launch_reserve", {}).get(f"cc{facts.cc[0]}.x", 0)
    of_prompt = "the decode step of a part of one token" if routed else "the prompt's decode step"
    for kind, plan in (("the plain decode step", plain.plan), ("the verify step", session.plan), (of_prompt, session.prefill_plan)):
        for name, block in plan.items():
            launches = block.first_launch()  # measured by the block: rows -> device bytes outside PyTorch's pool
            if launches:
                forms = " | ".join(f"{rows} row{'s' if rows > 1 else ''} {taken / mib:,.0f} MiB" for rows, taken in launches.items())
                allowed = f"the plan allowed {allowance / mib:,.0f} MiB on this class" if allowance else "the plan allows none on this class"
                _say(f"{DRAFT_TAG} first launch of {name} ({kind}), device memory outside PyTorch's pool: {forms} (measured in this process; {allowed})")
    unwritten = []  # what a flag asked for and is not there
    if outcome is not None and outcome.unwritten:  # the report file of the performance mode
        unwritten.append(outcome.unwritten)
    if sink.error:  # the reader of standard output went away, or the file of --text-out stopped taking text
        unwritten.append(f"the generated text could not be written to {sink.name}: {sink.error}")
    # of a run of a benchmark card: what names the benchmark in a result, the prompts as run and the stop read from their new ids
    block = _card_result(args, outcome, [run["ids"][0] for run in dumped], getattr(text, "eos_ids", ()), [1])  # such a run is one sequence
    if block is not None and (outcome is None or outcome.data is None):  # the report of the performance mode has said it
        _say("\n".join(f"{DRAFT_TAG} benchmark card: {line}" for line in block["lines"]))
    if args.dump_tokens is not None:
        error = _dump(args.dump_tokens, args.stack, dumped, sample=DRAFT_SAMPLE, draft_tokens=drafted, benchmark_card=block)
        if error:
            unwritten.append(error)
        else:
            _say(f"{DRAFT_TAG} token ids and kept counts of {len(dumped)} prompt(s) written to {os.path.basename(args.dump_tokens)}")
    weights = "checkpoint weights, greedy decoding" if real else "seeded weights: the output is not language"
    _say(f"{DRAFT_TAG} {weights}; ids hash {digest.hexdigest()[:12]}")
    _say(f"{DRAFT_TAG} {_drafter_line(session, compared, tuple(session.draft_called))}")
    verdict = _verdict(args.stack, passed, judged, unobserved)
    if unwritten:  # the run is done and its verdict stands, but what was asked for is not there
        _say(f"{DRAFT_TAG} ERROR {'; '.join(unwritten)} (the run itself: {verdict})")
        return 1
    _say(f"{DRAFT_TAG} {verdict}")
    return 0 if passed else 1


def main(argv=None) -> int:
    """The one entry point: the flags say which kind of run this is, and that run is made."""
    args = _arguments(sys.argv[1:] if argv is None else argv)
    return _draft_run(args) if args.drafting else _plain_run(args)


if __name__ == "__main__":
    sys.exit(main())
