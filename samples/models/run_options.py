# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The flags of the model sample's program, ``run.py``: the parser, the ``--help`` text and every refusal between flags.

``run.py`` reads its flags through ``_arguments`` and imports every name of this module, so each is a name of the
program as well.  A refusal here is a usage error, made before anything is imported: this module imports the standard
library, ``serving_options`` and ``benchmark_card``, and never cudnn, PyTorch or the helper layer.
"""

from __future__ import annotations

import argparse
import json

import benchmark_card  # beside this module, as serving_options is: the standard library only
import serving_options

#: the sample's stack, the default of every run; and the stacks an explicit ``--stack`` names, for functional validation
SAMPLE_STACK = "native"
VALIDATION_STACKS = ("fe-entries", "fe-cublas", "reference")
STACKS = (SAMPLE_STACK, *VALIDATION_STACKS)
DEFAULT_PROMPT = "Why is the sky blue?"
#: how a prompt reaches its first new token: the routes ``--prompt-route`` names, the default first (the helper layer's
#: ``loop.PREFILL_ROUTES``); and the route that feeds a prompt in prompt passes
PROMPT_ROUTES = ("decode-step", "prompt-pass")
PROMPT_PASS = "prompt-pass"
#: with a checkpoint the pass check of a run on route prompt-pass holds this many prompt tokens, the first ones, fed as a prompt of their
#: own -- a page of the attention cache -- unless ``--pass-check-tokens`` names another count: the comparison costs a decode step of the
#: reference stack per held token and sequence.  The seeded run holds its whole prompt
PASS_CHECKED_TOKENS = 64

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
capability 10.0, 10.3 and 10.7: a weight its kernels multiply is kept on its stored format, without a bf16 copy.  The
functional-validation stacks, by --stack alone: fe-entries, about 37 GiB on compute capability 10.0, 10.3 and 10.7 and
about 60 GiB on compute capability 12.x; fe-cublas, which holds a bf16 copy of every weight, about 57 GiB (about 60 GiB
on compute capability 12.x).
A prompt goes through the decode step, one step per prompt token, unless --prompt-route prompt-pass feeds it in prompt
passes.  A run on that route keeps a bf16 copy of every weight a reference chain of a pass multiplies on beside what
its stack holds: with the 27B checkpoint about 15 GiB more on the stack native on compute capability 10.0 and 10.7
and about 51 GiB on 10.3; on the stack fe-entries about 13 GiB and about 34 GiB; none on the stack fe-cublas, which
holds a copy of every weight.  With draft tokens the route calls the
drafter once behind every pass, on reference chains.
With draft tokens (--draft-tokens N, or --speculative-config JSON for a client's object): one request; its verify step is
recorded and replayed, and so are the drafter's passes where their blocks can be recorded.  With --model it needs a draft vocabulary
(--draft-vocab FILE):
    python samples/models/run.py --model DIR --draft-tokens 5 --draft-vocab FILE --prompt TEXT
With the 27B checkpoint, a list of 65,536 ids and the default context length a run asks for about 61 GiB of free GPU
memory on the stack fe-cublas (about 64 GiB on compute capability 12.x), on the stack fe-entries for about 44 GiB on
compute capability 10.0, 10.3 and 10.7 and about 64 GiB on compute capability 12.x, and on the stack native, whose
library rows need FlashInfer and its kernel-binary package, for about 33 GiB on compute capability 10.0, 10.3 and 10.7:
the model as a
plain run holds it, a state of six tokens per sequence, and the drafter with the bf16 copies its reference blocks
multiply on.  Compute capability 10.0 has run with draft tokens, and compute capability 10.3 and 10.7 with the
checkpoint on the stack native alone: the figures of their other stacks and of compute capability 12.x are the plan's,
and no run was made for them.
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
        "Plain decoding, or -- with --draft-tokens N -- speculative decoding with the checkpoint's drafter: one request, one sequence.",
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
        "--benchmark-card",
        metavar="FILE",
        help='with --model and --benchmark-cell: a benchmark card, a JSON file of prompts and cells (samples/models/README.md, "The benchmark '
        "card\"). The run is the cell's benchmark: its prompts, its count of new tokens, greedy sampling, its draft tokens and their list are "
        "read from the card and from nowhere else, a flag that would name one of them is a usage error, and every result of the run names "
        "the card and the cell by a digest",
    )
    parser.add_argument("--benchmark-cell", metavar="ID", help="with --benchmark-card: the cell of the card that this run is")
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
        help="decode exactly N tokens, none of them an end token: while a count is forced the end tokens are kept out of the token choice "
        "(default without --model: 32; with it: off); with draft tokens the default without --model is 32, or as many as the scheduled steps "
        "need to keep every count of drafted tokens once",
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
        "step and in the prompt's decode steps, and it selects the rows of the drafter's own table: on native and fe-entries a block of a "
        "draft pass that has a kernel of cuDNN Frontend runs on it where the GPU has its row and the row serves the row counts of the run, "
        "on native its attention core and its head are calls of FlashInfer as well, a block the table names no kernel for is a reference "
        "chain or PyTorch's own launches, and the printed table says which.  On native a run with draft tokens records "
        "its verify step and the decode step of its prompt and replays them, and the drafter's passes too where their blocks can be recorded; "
        "passes that are launched from Python are named by the run with their count",
    )
    parser.add_argument(
        "--no-capture",
        action="store_true",
        help="launch every block of every step from Python instead of recording the step once and replaying it: the same kernels and the "
        "same tokens; with draft tokens the verify step and the prompt's decode step too",
    )
    parser.add_argument(
        "--prompt-route",
        default=PROMPT_ROUTES[0],
        choices=PROMPT_ROUTES,
        help="how a prompt reaches its first new token.  decode-step (default): one decode step per prompt token.  prompt-pass: prompt passes over "
        "chunks of every sequence, each block of a pass a reference chain but where a kernel row of the printed table of a pass serves it, on "
        "compute capability 10.0 and 10.7 (which blocks: by the stack, the sequence count and the rows of the pass): the route states no speed, its "
        "tokens can differ from the "
        "default route's on a provider stack, and the run holds its passes against decode steps of the reference stack in its last line "
        '(--pass-check-tokens); see "The prompt pass" in samples/models/qwen_dense/README.md.  With draft tokens the drafter is called once '
        "behind every pass, on reference chains, and the run also holds its draft tokens against those behind decode steps of its own stack: "
        "gated on reference chains, reported where a block runs on a kernel",
    )
    parser.add_argument(
        "--pass-check-tokens",
        default=None,
        metavar="N|all",
        help="with --prompt-route prompt-pass: the prompt tokens the pass check holds, the first N (from 2) or all of them (default: the "
        f"whole prompt of the seeded run, the first {PASS_CHECKED_TOKENS} prompt tokens with --model); the check costs a decode step of the "
        "reference stack per held token and sequence; with draft tokens the draft check holds the same tokens, at a decode step of the "
        "run's own stack and a pass of the drafter per held token",
    )
    parser.add_argument(
        "--provider",
        action="append",
        default=[],
        metavar="BLOCK=KEY",
        help="select one declared provider row of a block (an unknown block or key prints the declared ones); with draft tokens a row of a "
        "block of the model, in both kinds of its steps, or of a block of the drafter (draft.<block>), in its passes",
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
        "itself: speculative decoding for one request.  On the stack native the verify step and the prompt's decode step are recorded and "
        "replayed, and so are the drafter's passes where their blocks can be recorded.  With --model the checkpoint's drafter, which needs "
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
    _card_arguments(parser, args, argv)  # a run of a benchmark card: the cell's values stand where the flags that would name them stand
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
    if args.pass_check_tokens is not None:
        if args.prompt_route != PROMPT_PASS:
            parser.error("--pass-check-tokens bounds the pass check, which a run on route prompt-pass makes; it needs --prompt-route prompt-pass")
        if args.pass_check_tokens != "all":
            if not args.pass_check_tokens.isdecimal() or int(args.pass_check_tokens) < 2:
                parser.error(f"--pass-check-tokens {args.pass_check_tokens}: all, or a whole number from 2 (a pass has two tokens or more)")
            args.pass_check_tokens = int(args.pass_check_tokens)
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


def _card_arguments(parser, args, argv) -> None:
    """The two flags of a run of a benchmark card, ``--benchmark-card FILE --benchmark-cell ID``, and every refusal of
    theirs: a usage error, before anything is imported.  The cell is read here, once, for both kinds of run and for the
    performance mode (``args.benchmark``: ``benchmark_card.Resolved``; ``None`` for a run without a card), and what it
    names stands where the flag that would name it stands -- the forced count of new tokens (in the performance mode the
    steps of a request, one fewer), the draft tokens and their list -- so the run behind it is the run of those flags.
    A flag of that list typed beside the card is refused by name (``benchmark_card.OWNED``): the card's cell names the
    value, and nothing else does.  The prompts are the cell's (``run.py``: ``_requests``)."""
    args.benchmark = None
    if args.benchmark_card is None and args.benchmark_cell is None:
        return
    if args.benchmark_card is None or args.benchmark_cell is None:
        parser.error("--benchmark-card FILE and --benchmark-cell ID go together: a card holds cells, and a run is one of them")
    limit = "--max-new-tokens" if any(word.split("=")[0] == "--max-new-tokens" for word in argv) else "--max-tokens"
    typed = {
        "--prompt": bool(args.prompt),
        "--messages": bool(args.messages),
        limit: args.max_new_tokens is not None,
        "--force-tokens": args.force_tokens is not None,
        "--perf-steps": args.perf_steps is not None,
        "--temperature": args.temperature is not None,
        "--draft-tokens": args.draft_tokens is not None,
        "--speculative-config": args.speculative_config is not None,
        "--draft-vocab": args.draft_vocab is not None,
    }
    for flag, given in typed.items():
        if given:
            parser.error(benchmark_card.owned_refusal(flag))
    if args.model is None:
        parser.error("--benchmark-card needs --model: the prompts of a card are language, and the seeded model has none")
    try:
        args.benchmark = benchmark_card.resolve(args.benchmark_card, args.benchmark_cell)
    except benchmark_card.CardError as error:
        parser.error(str(error))
    cell = args.benchmark.cell
    if args.perf:  # a timed request: the first new token and the mode's steps behind it
        if cell.new_tokens < 3:
            parser.error(f"--benchmark-cell {cell.id}: {cell.new_tokens} new tokens; --perf times a request of 3 new tokens or more")
        args.perf_steps = cell.new_tokens - 1
    else:
        args.force_tokens = cell.new_tokens
    if cell.draft_tokens:
        args.draft_tokens, args.draft_vocab = cell.draft_tokens, args.benchmark.draft_list


def _draft_arguments(parser, args) -> None:
    """The flags of a plain run that a run with draft tokens does not serve, and its own against the rest: every refusal
    is a usage error that names the kind of run, before anything is read or loaded.  Such a run records its verify step
    and its prompt's decode step (``--no-capture`` launches them from Python); the written launch records are a plain
    run's.  ``--prompt-route`` is served: what the route does not serve of such a run is the session's to refuse
    (``loop.RouteRefused``), and the run prints it under the flag.  With ``--perf`` the run is the performance mode
    at its count of draft tokens: it produces the mode's own
    fixed count (the first new token and ``--perf-steps`` new tokens behind it), checks its kernels and launches every
    step from Python."""
    if args.draft_tokens is not None and args.draft_tokens < 1:
        parser.error("--draft-tokens takes a whole number from 1: the number of tokens a step drafts")
    counts = {flag: getattr(args, flag[2:].replace("-", "_")) for flag in PERF_COUNTS}
    given = [flag for flag, value in counts.items() if value is not None]
    given += [flag for flag in ("--perf-report", "--perf-clock-lock") if getattr(args, flag[2:].replace("-", "_")) is not None]
    if given and not args.perf:
        parser.error(f"{', '.join(given)}: a flag of the performance mode; it needs --perf")
    if args.perf:
        if counts["--perf-trace-records"] is not None:
            parser.error("--perf-trace-records: not with draft tokens; the traced request of such a run is held to its first recorded steps")
        if args.stack == "reference":
            parser.error("--perf times a provider stack and holds it against the reference; --stack reference has no provider to time")
        if args.limit_given or args.force_tokens is not None:
            parser.error(
                "--perf produces a fixed count: the first new token and --perf-steps new tokens behind it, none of them an end token; "
                f"{args.limit_flag if args.limit_given else '--force-tokens'} does not apply beside it"
            )
        if len(args.prompt) + len(args.messages) > 1:
            parser.error(f"--perf times one prompt; {len(args.prompt) + len(args.messages)} were given (--prompt, --messages)")
        for flag, (default, _) in PERF_COUNTS.items():
            setattr(args, flag[2:].replace("-", "_"), default if counts[flag] is None else counts[flag])
        if args.perf_warmup < 1 or args.perf_steps < 2 or args.perf_requests < 1:
            steps = "" if args.benchmark is not None else ", --perf-steps an integer from 2"  # beside a card the cell names the steps
            parser.error(f"--perf-warmup and --perf-requests take positive integers{steps}")
        if args.perf_clock_lock is not None and args.perf_clock_lock < 1:
            parser.error("--perf-clock-lock takes the declared SM clock in MHz, a positive integer")
        args.force_tokens = args.perf_steps + 1  # a request: the first new token and that many new tokens behind it
        args.check_kernels = True  # the kernels of the traced steps are one of the statements of the report's checks
    if args.dump_census is not None:
        parser.error("--dump-census: not with draft tokens; a plain run writes the launch records of a decode step")
    if args.check_kernels and args.stack == "reference":
        parser.error("--check-kernels is for a provider stack; --stack reference checks no kernel")
    if args.model is None and args.draft_vocab is not None:
        parser.error("--draft-vocab needs --model: the seeded run draws its draft vocabulary from the seed")


#: the counts of the performance mode: flag -> (default, what it counts)
PERF_COUNTS = {
    "--perf-warmup": (32, "forced decode steps of the warm-up request"),
    "--perf-steps": (256, "timed decode steps of a request, behind its first new token; at the default 257 new tokens and 256 intervals"),
    "--perf-requests": (3, "timed requests"),
    "--perf-trace-records": (
        160_000,
        "the most launch records the traced request may hold; where the timed steps do not fit, it traces the first that do; not with draft tokens",
    ),
}


def _perf_flags(parser) -> None:
    """The flags of the performance mode.  A count that is left out is ``None`` here, so that one given without ``--perf``
    can be told from a default."""
    parser.add_argument(
        "--perf",
        action="store_true",
        help="the performance mode: one checked request, a warm-up request, timed requests with nothing but the step inside, then one traced "
        "request and the kernel check on it; prints the decode performance report and writes a report file. Implies one sequence count, the "
        "kernel check, forced steps that make no end token (the end tokens are kept out of the token choice), and the text written once, after the "
        "report; not with --stack reference. "
        "With --draft-tokens N: the decode rate at N draft tokens; the report says what the steps of its timed requests launched from Python, "
        "by a count; --perf-steps then counts the new tokens of a request behind its first",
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
            "--perf decodes a fixed count: the first new token and --perf-steps forced steps behind it, none of them an end token; "
            f"{args.limit_flag if args.limit_given else '--force-tokens'} does not apply beside it"
        )
    if args.sequences is not None and "," in str(args.sequences):
        parser.error("--perf times one sequence count; --sequences was given a list")
    if len(args.prompt) + len(args.messages) > 1:
        parser.error(f"--perf times one prompt; {len(args.prompt) + len(args.messages)} were given (--prompt, --messages)")
    for flag, (default, _) in PERF_COUNTS.items():
        setattr(args, flag[2:].replace("-", "_"), default if counts[flag] is None else counts[flag])
    if args.perf_warmup < 1 or args.perf_steps < 2 or args.perf_requests < 1 or args.perf_trace_records < 1:
        steps = "" if args.benchmark is not None else ", --perf-steps an integer from 2"  # beside a card the cell names the steps
        parser.error(f"--perf-warmup, --perf-requests and --perf-trace-records take positive integers{steps}")
    if args.perf_clock_lock is not None and args.perf_clock_lock < 1:
        parser.error("--perf-clock-lock takes the declared SM clock in MHz, a positive integer")
    args.sequences = "1" if args.sequences is None else args.sequences  # one count: the seeded default of an ordinary run is a list
    args.force_tokens = args.perf_steps + 1  # a request: the first new token and that many forced steps
    args.check_kernels = True  # the kernels of the traced steps are one of the three statements of the report's checks
