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
weights as the stack holds them: about 28 GiB free for the 27B checkpoint on compute capability 10.0.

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
``--perf-steps`` forced decode steps (default 256, the end token ignored) with nothing but the step inside; only then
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

One request, one sequence.  The prompt goes through decode steps, each but the first behind one pass of the drafter; then
every step is the drafter's passes, one verify step of the drafted tokens behind the token kept last, and ONE host
read, after which the loop of this program (``_speculate``) counts the drafted tokens the model would have chosen itself
and keeps them.  Every token after the first is a greedy token of a verify step; the drafter decides how many tokens a
step keeps, never which.  Every block of the drafter is a reference chain in every stack (its embedding lookup is
PyTorch's gather): such a run states no speed and prints no rate, and the performance mode, ``--no-capture`` and
``--dump-census`` are refused beside it.

The stack of the model's blocks is ``native`` unless ``--stack`` names another, as in a plain run: the verify step and
the prompt's decode steps on kernels of cuDNN Frontend and of FlashInfer.  A package that stack calls that is not
installed stops the run before anything is loaded (``[02] ERROR``, one line that names the package, exit code 1); the
other stacks are for functional validation and are taken by ``--stack`` alone.  A step of speculative decoding is not
recorded as a launch sequence: the drafter's passes run on reference blocks, which a recorded sequence cannot hold, so
every step of such a run is launched from Python, and a run says so in one line.

Without a checkpoint it is the reduced seeded model with its seeded drafter.  Seeded weights draft nothing a model
accepts, so the run schedules: a plain session decodes the token stream first, and the drafted tokens of every step are
replaced by that stream's tokens for 0, 1, .., N positions in turn and by another token behind them (the drafter still
runs every pass; the kept count is the comparison's, never the schedule's).  The run is held against decode steps of the
same tokens line by line -- the tokens and the greedy rule, the kept state, the position, the prompt byte for byte, the
rows behind a rejected draft, the drafter's cache and proposals, every count kept -- and then by the checks of every run
(replay, every provider block of the model, the kernels of the traced steps).  It prints ``[02] PASS``, or ``[02] SKIP
<requirement>`` with exit code 0 before the first load.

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

import argparse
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

TAG = "[00]"  # of a plain run
DRAFT_TAG = "[02]"  # of a run with draft tokens
#: the ``"sample"`` value of a file a run writes (``--dump-tokens``, ``--dump-census``): of a plain run, of a run with draft tokens
SAMPLE = "qwen_dense/00_decode"
DRAFT_SAMPLE = "qwen_dense/02_speculative_decode"
#: the sample's stack, the default of every run; and the stacks an explicit ``--stack`` names, for functional validation
SAMPLE_STACK = "native"
VALIDATION_STACKS = ("fe-entries", "fe-cublas", "reference")
STACKS = (SAMPLE_STACK, *VALIDATION_STACKS)
DEFAULT_PROMPT = "Why is the sky blue?"
CHECKED_STEPS = 16  # with a checkpoint the checks cover the first steps of every prompt
TRACED_STEPS = 32
SELF_FED_STEPS = 8  # ... and the recomputation of a replayed run reaches this many steps behind the prompt, and the first page boundary
# a run with draft tokens:
DRAFT_CHECKED_PROMPT_STEPS = 16  # with a checkpoint: the prompt steps under the block check; the others are replayed in front of the steps
DRAFT_CHECKED_STEPS = 8  # ... and the steps of speculative decoding under it
DRAFT_TRACED_STEPS = 16  # the steps such a run records for the comparison and the traced pass; the seeded run records every step


def _say(*lines, flush: bool = False) -> None:
    """A line of the run.  Every tagged line, table, report and check goes to standard error: standard output carries
    the generated text and nothing else, so that it can be piped.  Where standard error was closed before the process
    started (``2>&-``) the interpreter has no stream in its place and the lines go nowhere -- never to standard output,
    which is where ``print`` would send them."""
    if sys.stderr is not None:
        print(*lines, file=sys.stderr, flush=flush)


def _reason(error) -> str:
    """The text of an error for an ``ERROR`` line: a file is named by its own name, never by a path."""
    if isinstance(error, OSError) and error.filename:
        return f"{os.path.basename(os.path.normpath(str(error.filename)))}: {error.strerror or type(error).__name__}"
    return str(error)


def _seeded_messages(sequence: int) -> list:
    """The chat of the seeded prompt of one sequence: its open assistant turn ends in the sequence's own token."""
    return [{"role": "user", "content": "count"}, {"role": "assistant", "content": str(sequence % 10)}]


def _dump(path: str, stack: str, runs: list, flag: str = "--dump-tokens", sample: str = SAMPLE, **facts) -> str:
    """Write the prompt ids and the produced ids of a run as JSON -- or, for ``--dump-census``, the launch records of its
    traced steps; a run with draft tokens passes its own ``sample`` value and, among the ``facts``, the count it drafts,
    and its runs hold the kept count of every step.  Returns "" or, where the file cannot be written after all (the
    check before the run passed: a full disk, a folder that went away), the reason with the file's own name."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"sample": sample, "stack": stack, "greedy": True, **facts, "runs": runs}, f)
    except OSError as error:
        return f"{flag} {os.path.basename(os.path.normpath(path))}: {error.strerror or type(error).__name__}"
    return ""


def _writable(flag: str, path: str) -> None:
    """A file a flag asks for that cannot be written is an error before the run, not after it: a ``ValueError`` that names the
    file by its own name.  So is a flag that was given no name at all (``--text-out "$OUT"`` with the variable unset)."""
    if not path.strip():
        raise ValueError(f"{flag}: needs a file name; it was given an empty one")
    target = os.path.abspath(path)
    there = os.path.exists(target)
    if os.path.isdir(target) or not os.access(target if there else os.path.dirname(target), os.W_OK):
        raise ValueError(f"{flag} {os.path.basename(os.path.normpath(path))}: cannot be written there")


def _ids_hash(ids) -> str:
    """The ids hash a run prints, for one list of ids: the first 12 hex digits of a SHA-256 over them, four bytes each."""
    return hashlib.sha256(b"".join(int(i).to_bytes(4, "little") for i in ids)).hexdigest()[:12]


#: the object ``--draft-tokens N`` stands for, as the help text writes it: the default object of a client with N in the place of its count
DRAFT_OBJECT = json.dumps({**json.loads(serving_options.SPECULATIVE_DEFAULT), "num_speculative_tokens": "N"}).replace('"N"', "N")

EPILOG = """\
The stack of every run is native unless --stack names another: a plain run records its step once and replays it for
every token.  On compute capability 10.x its library rows need FlashInfer and its kernel-binary package (pip install -c
samples/models/constraints-native.txt -r samples/models/requirements-flashinfer.txt; the README: "The rows a library
serves"); a run without them stops with an ERROR that names the package.  The default run needs no checkpoint; it
needs a GPU of compute capability 10.x or 12.x.
With --model: pip install -r samples/models/requirements.txt first.  The checkpoint is your own download (nothing is
fetched); the 27B checkpoint needs 22 GB of disk and, on the stack native, about 28 GiB of free GPU memory on compute
capability 10.0 and about 32 GiB on the other 10.x classes: a weight its kernels multiply is kept on its stored format,
without a bf16 copy.  The functional-validation stacks, by --stack alone: fe-entries, about 37 GiB on compute capability
10.0, about 41 GiB on the other 10.x classes, about 57 GiB elsewhere; fe-cublas, which holds a bf16 copy of every
weight, about 57 GiB.
With draft tokens (--draft-tokens N, or --speculative-config JSON for a client's object): one request, and every step is
launched from Python.  With --model it needs a draft vocabulary (--draft-vocab FILE):
    python samples/models/run.py --model DIR --draft-tokens 5 --draft-vocab FILE --prompt TEXT
With the 27B checkpoint, a list of 65,536 ids and the default context length a run asks for about 61 GiB of free GPU
memory on the stack fe-cublas (about 64 GiB on compute capability 12.x), on the stack fe-entries for about 44 GiB on
compute capability 10.0, about 48 GiB on the other 10.x classes and about 64 GiB elsewhere, and on the stack native,
whose library rows need FlashInfer and its kernel-binary package, for about 33 GiB on compute capability 10.0 and about
37 GiB on the other 10.x classes: the model as a plain run holds it, a state of six tokens per sequence, and the drafter
with the bf16 copies its reference blocks multiply on.  Only compute capability 10.0 has run with draft tokens: the
figures of the other classes are the plan's, and no run was made there.
The generated text goes to standard output; every other line of a run goes to standard error.
The checkpoint, the memory, the checks, a request body field by field, what a run with draft tokens proves per stack,
the speculative configuration key by key and every flag: samples/models/qwen_dense/README.md
"""


def _arguments(argv):
    """The flags of a run and every refusal between them: a usage error, before anything is imported.  Whether the run
    drafts tokens is decided here, once, by ``--draft-tokens`` and ``--speculative-config`` and by no other flag
    (``args.drafting``); a flag one of the two kinds of run does not serve is refused in a sentence that names the kind,
    and each kind keeps the order of its refusals."""
    parser = argparse.ArgumentParser(
        description="The dense Qwen model in one process: the reduced seeded model (self-checking), or a checkpoint from local disk.\n"
        "Plain decoding, or -- with --draft-tokens N -- speculative decoding with the checkpoint's drafter on reference blocks: one request, one sequence.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", metavar="DIR", help="a checkpoint directory on local disk; never a hub name, nothing is downloaded")
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        metavar="TEXT",
        help=f'with --model: one user message; repeat for several prompts, run one after the other (default "{DEFAULT_PROMPT}")',
    )
    parser.add_argument(
        "--messages",
        action="append",
        default=[],
        metavar="FILE",
        help="with --model: a chat request as JSON, from a file or from standard input (-): a list of messages, or the request body a "
        "chat client sends (messages, tools, chat_template_kwargs and max_tokens are read; a field that would change the output is "
        "an error that names it); repeatable",
    )
    parser.add_argument(
        "--max-tokens",
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=None,
        metavar="N",
        help="with --model: stop after N new tokens unless the end token comes first (default 256); the limit of a request that names "
        "none of its own. --max-new-tokens is the same flag",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=serving_options.MAX_MODEL_LEN,
        metavar="N",
        help="the positions a prompt and its new tokens share (default %(default)s); a request that asks for more is an error before anything is loaded",
    )
    parser.add_argument("--temperature", type=float, default=None, metavar="0", help="accepted at 0 only: token choice is greedy")
    parser.add_argument("--text-out", metavar="FILE", help="with --model: write the generated text of sequence 0 to FILE instead of standard output")
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="with --model: write the text once, after the report of its prompt, instead of piece by piece as it is generated",
    )
    parser.add_argument(
        "--force-tokens",
        type=int,
        default=None,
        metavar="N",
        help="decode exactly N tokens, ignoring the end token (default without --model: 32; with it: off); with draft tokens the default "
        "without --model is 32, or as many as the scheduled steps need to keep every count of drafted tokens once",
    )
    parser.add_argument(
        "--sequences",
        default=None,
        metavar="N[,N...]",
        help="sequences per run, fixed before the first step; a list repeats the run per count, and the text of a request is written "
        "once, with the first count (default 1,4; with --model 1).  With draft tokens accepted at 1 only: such a run serves one request",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        metavar="N",
        help="layers of the reduced model (default 2: one linear-attention + one attention layer); not with --model",
    )
    parser.add_argument(
        "--stack",
        default=SAMPLE_STACK,
        choices=STACKS,
        help="native (default): the sample's stack, every block on a kernel that works on the stored weights (entries of cuDNN Frontend and "
        "four calls of FlashInfer), its step recorded once and replayed, the kernel check always on; a block no kernel serves on this GPU or "
        "at this row count is on its fallback row, and a package the stack calls that is not installed stops the run.  The other stacks are "
        "for functional validation, launched from Python: fe-entries, the cuDNN Frontend rows of native with everything else on fallback "
        "rows; fe-cublas, cuDNN Frontend's fused step + cuBLAS over bf16 copies + PyTorch; reference, every block in PyTorch, on any CUDA "
        "GPU, nothing checked.  Never chosen by what is installed.  With draft tokens it is the stack of the MODEL's blocks, in the verify "
        "step and in the prompt's decode steps.  The drafter's blocks are reference chains in every stack, and every step of a run with "
        "draft tokens is launched from Python",
    )
    parser.add_argument(
        "--no-capture",
        action="store_true",
        help="launch every block of every step from Python instead of recording the step once and replaying it: the same kernels and the "
        "same tokens; not with draft tokens",
    )
    parser.add_argument(
        "--provider",
        action="append",
        default=[],
        metavar="BLOCK=KEY",
        help="select one declared provider row of a block (an unknown block or key prints the declared ones); with draft tokens a row of a "
        "block of the model, in both kinds of its steps: a block of the drafter has one row",
    )
    parser.add_argument("--reference-precision", default="fp64", choices=("fp64", "ieee-fp32"), help="accumulation of the reference blocks (default fp64)")
    parser.add_argument(
        "--dump-tokens", metavar="FILE", help="write the prompt ids and the produced ids as JSON; with draft tokens also the kept count of every step"
    )
    parser.add_argument(
        "--check-kernels",
        action="store_true",
        help="also check the kernels: print the kernel table, keep the profiler's record of every launch of the traced steps and hold "
        "them against the plan (every launch attributed to a block; an entry's kernel by name, order, count and launch shape). "
        "Where the profiler cannot run the run reports RAN (kernels not observed), never PASS; not with --stack reference; always on "
        "in the stacks native and fe-entries",
    )
    parser.add_argument(
        "--dump-census",
        metavar="FILE",
        help="write the launch records of the traced steps as JSON (kernel, grid, block, shared memory, start and end per launch), for a "
        "reader outside of the run; implies --check-kernels; not with draft tokens",
    )
    _perf_flags(parser)
    # the three flags of a run with draft tokens under a heading of their own, behind the flags both kinds of run share
    draft_flags = parser.add_argument_group("a run with draft tokens", "--draft-tokens or --speculative-config makes the run one; no other flag does")
    draft_flags.add_argument(
        "--draft-tokens",
        type=int,
        default=None,
        metavar="N",
        help="draft N tokens a step, a whole number from 1 (5 in the commands of the README), and keep those the model would have chosen "
        "itself: speculative decoding for one request, every step launched from Python.  With --model the checkpoint's drafter, which needs "
        "--draft-vocab; without it the reduced seeded model with a seeded drafter, self-checking.  Beside --speculative-config the client's "
        "object is the one that is read, and the two must name one count",
    )
    draft_flags.add_argument(
        "--speculative-config",
        default=None,
        metavar="JSON",
        help="the speculative configuration of a client, as the text of a JSON object: a run with draft tokens; every key is answered: read, "
        f"accepted at the value that changes nothing, or an error that names it (--draft-tokens N stands for {DRAFT_OBJECT})",
    )
    draft_flags.add_argument(
        "--draft-vocab",
        metavar="FILE",
        help="read only beside one of the two flags above; with --model, required: a JSON list of the token ids the drafter proposes from (the "
        "family README has a recipe that makes one from the files --dump-tokens writes); the seeded run draws its list from the seed",
    )
    args = parser.parse_args(argv)
    args.drafting = args.draft_tokens is not None or args.speculative_config is not None  # these two flags select the run with draft tokens
    # the limit of new tokens has two spellings; a sentence about it names the one that was typed
    args.limit_flag = "--max-new-tokens" if any(word.split("=")[0] == "--max-new-tokens" for word in argv) else "--max-tokens"
    args.limit_given = args.max_new_tokens is not None
    if args.drafting:
        _draft_arguments(parser, args)
    else:
        if args.draft_vocab is not None:
            parser.error("--draft-vocab needs --draft-tokens N or --speculative-config JSON: a plain run has no drafter")
        args.check_kernels = args.check_kernels or args.dump_census is not None
        _perf_arguments(parser, args)
        if args.check_kernels and args.stack == "reference":
            parser.error("--check-kernels and --dump-census are for a provider stack; --stack reference checks nothing")
    if args.model is None and (args.prompt or args.messages):
        parser.error("--prompt and --messages need --model: the seeded model has no language")
    if args.model is None and (args.text_out is not None or args.no_stream):
        parser.error("--text-out and --no-stream need --model: the seeded model's output is not language and is written nowhere")
    if args.model is not None and args.layers is not None:
        parser.error("--layers is for the reduced model; a checkpoint has the depth it has")
    makes = "produces" if args.drafting else "decodes"  # the word of each kind of run for what its seeded run does with the count
    if args.limit_given and args.model is None:  # the seeded run decodes a fixed count: the flag would be ignored
        parser.error(f"{args.limit_flag} is for --model; the seeded run {makes} --force-tokens N (default 32)")
    if args.limit_given and args.force_tokens is not None:
        parser.error(f"--force-tokens N {makes} exactly N tokens; {args.limit_flag} does not apply beside it")
    if args.temperature is not None and args.temperature != 0:
        parser.error(f"--temperature {args.temperature:g}: token choice is greedy, the token of the largest logit at every step; only 0 is accepted")
    if args.messages.count("-") > 1:
        parser.error(f"--messages - reads one request from standard input; it was given {args.messages.count('-')} times")
    if args.drafting:
        args.forced = args.force_tokens is not None  # whether the count was typed: the seeded default follows the schedule
        try:  # one request: the number that was typed, or 1; a list or a word stays as typed, and the run refuses it by the session's sentence
            args.sequences = 1 if args.sequences is None else int(args.sequences)
        except ValueError:
            pass
    else:
        try:
            args.sequences = [int(n) for n in str(args.sequences or ("1" if args.model else "1,4")).split(",")]
        except ValueError:
            parser.error("--sequences takes N or N,N,...")
    if args.force_tokens is None and args.model is None:
        args.force_tokens = 32
    args.max_new_tokens = 256 if args.max_new_tokens is None else args.max_new_tokens
    if (
        (not args.drafting and min(args.sequences) < 1)
        or args.max_new_tokens < 1
        or args.max_model_len < 1
        or (args.force_tokens is not None and args.force_tokens < 1)
        or (args.layers is not None and args.layers < 1)
    ):
        counted = "--layers, --max-tokens, --max-model-len and --force-tokens take positive integers"
        parser.error(counted if args.drafting else f"--sequences, {counted}")  # the sequences of a run with draft tokens are refused by the run
    args.layers = 2 if args.layers is None else args.layers
    return args


def _draft_arguments(parser, args) -> None:
    """The flags of a plain run that a run with draft tokens does not serve, and its own against the rest: every refusal
    is a usage error that names the kind of run, before anything is read or loaded.  Nothing of such a run is recorded,
    so the flags about a recorded step and its launch records have nothing to act on there."""
    if args.draft_tokens is not None and args.draft_tokens < 1:
        parser.error("--draft-tokens takes a whole number from 1: the number of tokens a step drafts")
    timed = (["--perf"] if args.perf else []) + [flag for flag in PERF_COUNTS if getattr(args, flag[2:].replace("-", "_")) is not None]
    timed += [flag for flag in ("--perf-report", "--perf-clock-lock") if getattr(args, flag[2:].replace("-", "_")) is not None]
    if timed:
        parser.error(
            f"{', '.join(timed)}: not with draft tokens; the performance mode times the recorded step of a plain run, and a step with draft "
            "tokens is not recorded"
        )
    if args.no_capture:
        parser.error("--no-capture: not with draft tokens; every step of such a run is launched from Python, and the run says so")
    if args.dump_census is not None:
        parser.error("--dump-census: not with draft tokens; a plain run writes the launch records of a decode step")
    if any(pair.startswith("draft.") for pair in args.provider):
        parser.error("--provider selects a row of a block of the model; a block of the drafter has one row, a reference chain, in every stack")
    if args.check_kernels and args.stack == "reference":
        parser.error("--check-kernels is for a provider stack; --stack reference checks no kernel")
    if args.model is None and args.draft_vocab is not None:
        parser.error("--draft-vocab needs --model: the seeded run draws its draft vocabulary from the seed")


#: the counts of the performance mode: flag -> (default, what it counts)
PERF_COUNTS = {
    "--perf-warmup": (32, "forced decode steps of the warm-up request"),
    "--perf-steps": (256, "timed decode steps of a request, behind its first new token; at the default 257 new tokens and 256 intervals"),
    "--perf-requests": (3, "timed requests"),
    "--perf-trace-records": (160_000, "the most launch records the traced request may hold; where the timed steps do not fit, it traces the first that do"),
}


def _perf_flags(parser) -> None:
    """The flags of the performance mode.  A count that is left out is ``None`` here, so that one given without ``--perf``
    can be told from a default."""
    parser.add_argument(
        "--perf",
        action="store_true",
        help="the performance mode: one checked request, a warm-up request, timed requests with nothing but the step inside, then one traced "
        "request and the kernel check on it; prints the decode performance report and writes a report file. Implies one sequence count, the "
        "kernel check, forced steps with the end token ignored, and the text written once, after the report; not with --stack reference; "
        "not with draft tokens",
    )
    for flag, (default, what) in PERF_COUNTS.items():
        parser.add_argument(flag, type=int, default=None, metavar="N", help=f"with --perf: {what} (default {default})")
    parser.add_argument(
        "--perf-report",
        metavar="FILE",
        help="with --perf: the report file (default report-<UTC time>.json in the current directory); a file that exists, or that another flag of "
        "the run writes, is an error before the load",
    )
    parser.add_argument(
        "--perf-clock-lock",
        type=int,
        default=None,
        metavar="MHZ",
        help="with --perf: the SM clock in MHz that an operator fixed outside this sample: a declaration, written into the report and held "
        "against the clock the run observes. The sample never sets a clock",
    )


def _perf_arguments(parser, args) -> None:
    """The flags of the performance mode against each other and against the flags of an ordinary run: every refusal is a
    usage error, before anything is read or loaded.  With ``--perf`` the run decodes the mode's own fixed count (the first
    new token and ``--perf-steps`` forced steps), at one sequence count, and checks its kernels."""
    counts = {flag: getattr(args, flag[2:].replace("-", "_")) for flag in PERF_COUNTS}
    given = [flag for flag, value in counts.items() if value is not None] + (["--perf-report"] if args.perf_report is not None else [])
    given += ["--perf-clock-lock"] if args.perf_clock_lock is not None else []
    if not args.perf:
        if given:
            parser.error(f"{', '.join(given)}: a flag of the performance mode; it needs --perf")
        return
    if args.stack == "reference":
        parser.error("--perf times a provider stack and holds it against the reference; --stack reference has no provider to time")
    if args.limit_given or args.force_tokens is not None:
        parser.error(
            "--perf decodes a fixed count: the first new token and --perf-steps forced steps behind it, the end token ignored; "
            f"{args.limit_flag if args.limit_given else '--force-tokens'} does not apply beside it"
        )
    if args.sequences is not None and "," in str(args.sequences):
        parser.error("--perf times one sequence count; --sequences was given a list")
    if len(args.prompt) + len(args.messages) > 1:
        parser.error(f"--perf times one prompt; {len(args.prompt) + len(args.messages)} were given (--prompt, --messages)")
    for flag, (default, _) in PERF_COUNTS.items():
        setattr(args, flag[2:].replace("-", "_"), default if counts[flag] is None else counts[flag])
    if args.perf_warmup < 1 or args.perf_steps < 2 or args.perf_requests < 1 or args.perf_trace_records < 1:
        parser.error("--perf-warmup, --perf-requests and --perf-trace-records take positive integers, --perf-steps an integer from 2")
    if args.perf_clock_lock is not None and args.perf_clock_lock < 1:
        parser.error("--perf-clock-lock takes the declared SM clock in MHz, a positive integer")
    args.sequences = "1" if args.sequences is None else args.sequences  # one count: the seeded default of an ordinary run is a list
    args.force_tokens = args.perf_steps + 1  # a request: the first new token and that many forced steps
    args.check_kernels = True  # the kernels of the traced steps are one of the three statements of the report's checks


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
    not apply, in a list, or no line."""
    steps, flag, longest = _perf_longest(args)
    room = args.max_model_len - prompt_tokens - 1
    if room < steps:
        over = [name for name, count in (("--perf-steps", args.perf_steps), ("--perf-warmup", args.perf_warmup)) if count > room]
        fewer = f"take {' and '.join(over)} {room:,} or fewer, or " if room >= 2 else ""  # a timed request has at least 2 steps
        raise ValueError(
            f"{request.shown}: {prompt_tokens:,} prompt tokens, the first new token and {flag} {steps:,} ({longest}, the longest request of "
            f"this run) are {prompt_tokens + 1 + steps:,} positions and --max-model-len is {args.max_model_len:,}; {fewer}raise --max-model-len"
        )
    beside = f"does not apply beside --perf, which decodes --perf-steps {args.perf_steps:,} forced steps behind the first new token"
    return [] if request.max_tokens is None else [f'{request.shown}: its "{request.limit_field}": {request.max_tokens} {beside}']


def _reach(prompt_tokens: int, page) -> int:
    """How far the recomputation from Python of a replayed checkpoint run reaches, as a count of steps from position 0:
    the steps the blocks are judged on; the prompt and the first ``SELF_FED_STEPS`` steps behind it, which feed on their
    own token; and the positions on either side of the first page boundary of the attention cache (``page``: the
    positions of a page; ``None``: a cache without pages).  A run that ends earlier is recomputed whole."""
    return max(CHECKED_STEPS, prompt_tokens + SELF_FED_STEPS, 0 if page is None else page + 2)


def _record_steps(real: bool, perf: bool, prompt_tokens: int = 0, page=None):
    """The steps a session records for its checks: with a checkpoint the first steps an ordinary run checks and traces,
    and those the recomputation of a replayed run reaches (``_reach``); every step (``None``) of a seeded run and of the
    performance mode, whose checked request the checks replay whole."""
    return max(CHECKED_STEPS, TRACED_STEPS, _reach(prompt_tokens, page)) if real and not perf else None


def _launch_line(session, args) -> str:
    """The one line every session of a run prints behind its load: that its step is recorded, with what the recorded
    sequence holds -- or that its steps are launched from Python, and why: a functional-validation stack, the flag,
    or what the session says (a block of the plan on a fallback row; a recording the installation declined)."""
    if session.recorded is not None:
        return f"{session.recorded.text()} (--no-capture launches every block from Python)"
    if args.stack in VALIDATION_STACKS:
        why = "the plain-PyTorch reference blocks" if args.stack == "reference" else session.recordable()
        return (
            f"launched from Python: {args.stack} is a functional-validation stack, taken by --stack alone -- what the checks compare against, "
            f"no step recorded ({why}), no speed stated; the sample's stack is {SAMPLE_STACK}"
        )
    if args.no_capture:
        return "launched from Python: --no-capture"
    return f"launched from Python: {session.python_reason}"


def _draft_launch_line(session, stack: str) -> str:
    """The one line a run with draft tokens prints behind its load: its steps are launched from Python, and why -- the
    stack is one for functional validation, or the session's own reason (a step of speculative decoding is not recorded)."""
    if stack in VALIDATION_STACKS:
        return (
            f"launched from Python: {stack} is a functional-validation stack, taken by --stack alone -- what the checks compare against, "
            f"no step recorded, no speed stated; the sample's stack is {SAMPLE_STACK}"
        )
    return f"launched from Python: {session.recordable()}"


def _verdict(stack: str, passed: bool, judged: int, unobserved: str = "") -> str:
    """The last line of a run, of either kind.  ``PASS`` says that provider blocks were judged against the reference and
    held, and every gated line with them.  A run on the reference stack, or one whose ``--provider`` flags put every
    judged block on its reference row, compared the reference with itself: it reports ``RAN``.  So does a run that was
    asked to check its kernels and could not observe them (``unobserved``: why): its other checks held, the one it was
    asked for did not run.  A failed check is ``FAIL`` whatever else is true, on the reference stack too: a plain run
    checks nothing there, and a run with draft tokens compares itself with decode steps on every stack."""
    if not passed:
        return "FAIL"
    if stack == "reference":
        return "RAN reference stack (no provider checked)"
    if unobserved:
        return f"RAN {stack} stack (kernels not observed: {unobserved})"
    return "PASS" if judged else "RAN (no provider block was judged)"


def _decode(session, text, rule, prompts, tie_out, check, checked_steps, sink=None):
    """One prompt set: prefill, the decode loop (the one host read of a step is here), the traced pass, the report and the
    checks.  Returns ``(passed, provider blocks judged, tokens per sequence)``.  Whether the kernels are checked is the
    session's decision (``session.check_kernels``: the flag, or a stack that always checks its kernels) and is read
    there, in one place: the traced pass then keeps its launch records and the checks include the kernel check; its
    outcome stays on the session (``session.traced``).

    The text of sequence 0 of a checkpoint goes to ``sink`` (``serving_options.TextSink``; default: standard output, as
    it is generated): piece by piece inside the loop, between the host read of a step and the next launch, or once after
    the report.  The sink of a later sequence count of a run (``TextSink.later()``) takes nothing: a request gets one
    text, and the ``text out`` line then says whether this count produced the same one.  Seeded weights give no
    language, and their text is written nowhere.  Every other line goes to standard error.

    Two lines say what comes next before the phases that print nothing for a while (the prompt and the decode loop; the
    checks).  They are printed outside every timed interval, and flushed, so a run through a pipe shows them too."""
    language = not getattr(text, "synthetic_text", True)
    sink = serving_options.TextSink() if sink is None else sink
    streamed = language and sink.streamed
    new_tokens = f"{rule.limit} new tokens" if rule.force_tokens is not None else f"up to {rule.limit} new tokens"
    where = sink.announced() if language else "the report and the text follow, the text is not streamed"
    _say(f"{TAG} decoding: {int(prompts[0].numel())} prompt tokens through the decode step, then {new_tokens} and a traced pass; {where}", flush=True)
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
    if not check:
        return True, 0, produced
    steps = "every step" if checked_steps is None else f"the first {checked_steps} steps"
    also = "; the kernels of the traced steps against the plan" if kernels else ""
    first = "the replayed steps launched again from Python" if session.replays else "replay"
    _say(
        f"{TAG} checks on {steps} against the {session.reference_precision}-accumulated reference ({first}, every provider block, the tokens){also}",
        flush=True,
    )
    fed = int(prompts[0].numel())
    reach = _reach(fed, session.cache_page()) if session.replays and checked_steps is not None else None
    checks = tie_out.run_checks(session, prompt_tokens=fed, max_steps=checked_steps, second_reference=checked_steps is not None, reach=reach)
    _say(checks.text())
    return checks.ok, checks.judged, produced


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
            requests = [serving_options.prompt_request(prompt, f"--prompt {n + 1}") for n, prompt in enumerate(args.prompt)]
            requests += [serving_options.read_request(path, name) for path in args.messages]
            requests = requests or [serving_options.prompt_request(DEFAULT_PROMPT, "the default prompt")]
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
        limit, note = serving_options.new_tokens(request, prompt_tokens, args.max_model_len, flag, args.force_tokens, args.limit_flag)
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
    runs = []  # (session, prompt sets) per sequence count; the later sessions run on the first one's weights
    for index, sequences in enumerate(args.sequences):
        if real:
            prompt_sets = [([ids] * sequences, seconds, rule) for ids, seconds, rule in sets]  # every sequence of a set gets the set's prompt
        else:
            prompt_sets = [seeded[index]]
        longest = max(int(prompts[0].numel()) for prompts, _, _ in prompt_sets)
        session = model_samples.Session(
            model,
            text,
            sequences=sequences,
            stack=args.stack,
            device=device,
            overrides=overrides,
            reference_precision=args.reference_precision,
            capacity=max(_positions(args, int(prompts[0].numel()), rule) for prompts, _, rule in prompt_sets),
            max_model_len=args.max_model_len,
            checkpoint=checkpoint,
            share=runs[0][0] if runs else None,
            # a run that replays its step records as far as the recomputation of its checks reaches
            record_steps=_record_steps(real, args.perf, longest if replayed else 0, ATTENTION_PAGE if replayed else None),
            check_kernels=args.check_kernels,
            capture=replayed,
        )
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
        _say(f"{TAG} {serving_options.first_token_line([(request.shown, int(ids.numel())) for request, (ids, _, _) in zip(requests, sets)])}")

    if args.perf:  # before the load: what the mode will run, a rule and counts
        protocol = perf.Protocol(args.perf_warmup, args.perf_steps, args.perf_requests, args.perf_trace_records)
        _say(f"{TAG} {protocol.line(int(runs[0][1][0][0][0].numel()), replayed and not runs[0][0].recordable())}")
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
        for index, (prompts, seconds, rule) in enumerate(prompt_sets):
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

                def tokenize(sequences=session.sequences):
                    """The text path of a request: render and tokenize, one prompt per sequence."""
                    if not real:
                        return [text.encode(text.render_chat(_seeded_messages(s), add_generation_prompt=False)) for s in range(sequences)]
                    return [text.encode(text.render_chat(requests[0].messages, requests[0].tools, **requests[0].options))] * sequences

                outcome = perf.run(
                    session,
                    text,
                    tokenize,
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
                )
                ok, blocks_judged, produced = outcome.passed, outcome.judged, outcome.produced
            else:
                ok, blocks_judged, produced = _decode(
                    session,
                    text,
                    rule,
                    prompts,
                    tie_out,
                    check=args.stack != "reference",
                    checked_steps=CHECKED_STEPS if real else None,
                    sink=text_to,
                )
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
    if args.dump_tokens is not None:
        error = _dump(args.dump_tokens, args.stack, dumped)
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


def _speculate(session, text, rule, prompt, sampling, forced=None, sink=None):
    """One prompt through the loop of speculative decoding, the traced pass and the report.  Returns ``(the new tokens, the
    count every step kept, the count every step was scheduled to keep -- None on the drafter's own proposals)``.

    The loop: ``prefill`` (decode steps, the drafter's passes over the prompt) and the read of the first new token; then per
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
    _say(
        f"{DRAFT_TAG} decoding: {int(prompt.numel())} prompt tokens through the decode step, each but the first behind one pass of the drafter, then "
        f"{new_tokens} in steps of {drafted} draft passes and one verify step, and a traced pass; {where}",
        flush=True,
    )
    tokens = session.read(session.prefill([prompt]))  # the first new token: the greedy token of the prompt's last decode step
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
    rest = "" if not language else stream.close()  # what a text that stopped inside a character still owes
    if streamed:
        sink.write(rest + "\n")
    kept_counts = list(session.record.accepted_all)
    session.report().text_path["text_out"] = text_seconds / max(len(produced), 1)
    session.trace(DRAFT_TRACED_STEPS)  # the first steps again, under the profiler, behind the prompt replayed untraced
    _say(session.report().text())
    if not language:
        _say(f"text out              {len(produced)} tokens in {len(kept_counts)} steps (seeded weights: not language): {pieces[:48]!r}")
    else:
        ended = "ended at the end token" if rule.ends(produced[-1]) else f"stopped after {len(produced)} tokens"
        _say(f"text out              {len(produced)} tokens in {len(kept_counts)} steps, {ended}: {sink.reported(pieces + rest)}", flush=True)
        if not streamed:
            sink.write(pieces + rest + "\n")
    return produced, kept_counts, (scheduled if forced is not None else None)


def _check(session, plain, tie_out, produced, scheduled, stream, prompt_tokens, real):
    """The checks of one prompt: the run against decode steps of the same tokens (``tie_out.speculative_checks``), the ids
    of both arms where a plain run made a stream, and the checks of every run (``tie_out.run_checks``).  Returns ``(held,
    provider blocks judged)``."""
    steps = f"the first {DRAFT_TRACED_STEPS} steps" if real else "every step"
    own = f"the first {DRAFT_CHECKED_PROMPT_STEPS} prompt steps and the first {DRAFT_CHECKED_STEPS} steps" if real else "every step"
    also = "; the kernels of the traced steps against the plan" if session.check_kernels else ""
    _say(
        f"{DRAFT_TAG} checks on {steps}: the run against decode steps of the same tokens (tokens, kept state, position, prompt, recorded, bytes, "
        f"rejected rows, the drafter's cache and proposals); then on {own} against the {session.reference_precision}-accumulated reference "
        f"(replay with the drafter's proposals, every provider block of the model, the tokens){also}",
        flush=True,
    )
    if session.record.count:
        against = tie_out.speculative_checks(session, plain, scheduled)
        _say(against.text())
        held = against.ok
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
    )
    _say(checks.text())
    return held and same and checks.ok, checks.judged


def _draft_run(args) -> int:
    """A run with draft tokens, from the imports to its last line: one request, the prompt through decode steps behind
    the drafter's passes, then steps of draft passes and one verify step, held against a plain session of the same tokens."""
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
        if not real and not args.forced:
            args.force_tokens = max(args.force_tokens, every)
        if not real and args.force_tokens < every:
            raise ValueError(
                f"--force-tokens {args.force_tokens}: the seeded run schedules its steps to keep 0 to {drafted} drafted tokens in turn and needs "
                f"{every} new tokens to keep every count once"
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
            requests = [serving_options.prompt_request(prompt, f"--prompt {n + 1}") for n, prompt in enumerate(args.prompt)]
            requests += [serving_options.read_request(path, name) for path in args.messages]
            requests = requests or [serving_options.prompt_request(DEFAULT_PROMPT, "the default prompt")]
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
    _say(f"{DRAFT_TAG} {model.name} speculative decode | {what} | the drafter runs on reference blocks")
    plural = "s" if drafted > 1 else ""
    _say(f"{DRAFT_TAG} {facts.name} ({facts.class_text}, {facts.sm_count} SMs) | 1 sequence, {drafted} drafted token{plural} a step | stack {args.stack}")
    if real:
        _say(f"{DRAFT_TAG} {text.name}")
        _say(f"{DRAFT_TAG} {serving_options.greedy_line(text.generation_defaults)}")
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
            flag = args.max_new_tokens if args.limit_given else None
            # a verify step writes a row for every drafted token: the last step of a request writes drafted - 1 rows behind its last new
            # token, and the limit of new tokens is held against the context length together with them
            limit, note = serving_options.new_tokens(
                request, int(ids.numel()), args.max_model_len, flag, args.force_tokens, args.limit_flag, reserve=drafted - 1
            )
            if note:
                _say(f"{DRAFT_TAG} {note}")
            sets.append((ids, seconds, StopRule(text.eos_ids, max_new_tokens=limit, force_tokens=args.force_tokens)))
    except ValueError as error:  # a template that refuses its messages or renders them to nothing; a request beyond the context
        _say(f"{DRAFT_TAG} ERROR {error}")
        return 1
    # a step at position p needs p + drafted + 1 positions: the last step of a run can start at its last new token but one
    common = dict(
        sequences=1,
        stack=args.stack,
        device=device,
        overrides=overrides,
        reference_precision=args.reference_precision,
        capacity=max(int(ids.numel()) + rule.limit for ids, _, rule in sets) + drafted - 1,
        max_model_len=args.max_model_len,
        check_kernels=args.check_kernels,
    )
    # the plain session loads: it is handed the checkpoint.  It makes the token stream of a seeded run and is what every run is compared with
    plain = Session(model, text, checkpoint=checkpoint, record_steps=1 if real else None, **common)
    recorded = max(DRAFT_CHECKED_PROMPT_STEPS, DRAFT_TRACED_STEPS) if real else None
    session = Session(model, text, share=plain, draft_tokens=drafted, drafter=drafter, record_steps=recorded, **common)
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
        tables = [plain.plan_table([session]), session.plan.table(), loop.PROMPT_ROWS, session.prefill_plan.table()]
        tables += [loop.DRAFTER_ROWS.format(calls=drafter.calls_per_pass()), session.draft_plan.table()]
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
    _say(f"{DRAFT_TAG} clock not locked: timings are for orientation only | reference precision {args.reference_precision}")
    _say(f"{DRAFT_TAG} {serving_options.speculative_line([(request.shown, int(ids.numel())) for request, (ids, _, _) in zip(requests, sets)], drafted)}")
    _say()
    _say("\n".join(tables))
    if session.check_kernels:  # the kernel table of the verify plan, first part: from the plan alone, before the load
        _say(census.table(session.plan))
    plain.load()
    session.load()  # the drafter is loaded here, with the model's embedding table
    _say(f"{DRAFT_TAG} {plain.stages.line()}")
    _say(f"{DRAFT_TAG} the session with the drafter: {session.stages.line()}")
    _say(f"{DRAFT_TAG} {_draft_launch_line(session, args.stack)}")
    if session.check_kernels:  # second part: what the entries, now built, state about their launches
        _say(census.stated(session.plan))

    passed, judged, digest, dumped, unobserved = True, 0, hashlib.sha256(), [], ""
    sink = serving_options.TextSink(args.text_out, streamed=not args.no_stream)
    vocab = model.geometry.vocab
    for index, (prompt, seconds, rule) in enumerate(sets):
        if index:  # a session keeps nothing between two prompts
            _say()
            session.reset(fresh=True)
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
        produced, kept, scheduled = _speculate(session, text, rule, prompt, sampling, forced, sink)
        ok, blocks_judged = _check(session, plain, tie_out, produced, scheduled, stream, int(prompt.numel()), real)
        passed, judged = passed and ok, judged + blocks_judged
        if session.check_kernels:
            unobserved = unobserved or session.traced.unobserved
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
    allowance = getattr(model, "first_launch_reserve", {}).get(f"cc{facts.cc[0]}.x", 0)
    for kind, plan in (("the plain decode step", plain.plan), ("the verify step", session.plan), ("the prompt's decode step", session.prefill_plan)):
        for name, block in plan.items():
            launches = block.first_launch()  # measured by the block: rows -> device bytes outside PyTorch's pool
            if launches:
                forms = " | ".join(f"{rows} row{'s' if rows > 1 else ''} {taken / mib:,.0f} MiB" for rows, taken in launches.items())
                allowed = f"the plan allowed {allowance / mib:,.0f} MiB on this class" if allowance else "the plan allows none on this class"
                _say(f"{DRAFT_TAG} first launch of {name} ({kind}), device memory outside PyTorch's pool: {forms} (measured in this process; {allowed})")
    unwritten = []  # what a flag asked for and is not there
    if sink.error:  # the reader of standard output went away, or the file of --text-out stopped taking text
        unwritten.append(f"the generated text could not be written to {sink.name}: {sink.error}")
    if args.dump_tokens is not None:
        error = _dump(args.dump_tokens, args.stack, dumped, sample=DRAFT_SAMPLE, draft_tokens=drafted)
        if error:
            unwritten.append(error)
        else:
            _say(f"{DRAFT_TAG} token ids and kept counts of {len(dumped)} prompt(s) written to {os.path.basename(args.dump_tokens)}")
    weights = "checkpoint weights, greedy decoding" if real else "seeded weights: the output is not language"
    _say(f"{DRAFT_TAG} {weights}; ids hash {digest.hexdigest()[:12]}")
    _say(f"{DRAFT_TAG} the drafter ran on reference blocks: none of its blocks was compared with a provider (no provider serves them yet)")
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
