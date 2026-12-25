# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a run of the model sample's program, ``run.py``, prints and writes beside its phases: the one function every line
of a run goes through to standard error, the text of an ``ERROR`` line, the line behind a load that says how the steps
are launched, the last line of a run, the ids hash, and the files a run writes on request (``--dump-tokens``,
``--dump-census``) with the check that a file a flag names can be written.

``run.py`` imports every name of this module, so each is a name of the program as well.  A line that belongs to one
phase of a run is still made in that phase, and no function here calls ``_say``: a test replaces it on the program's
module, which reaches the callers in ``run.py`` and would not reach one here.  This module imports the standard
library and ``run_options`` (the names of the stacks), and never cudnn, PyTorch or the helper layer.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

from run_options import PROMPT_PASS, SAMPLE_STACK, VALIDATION_STACKS

#: the ``"sample"`` value of a file a run writes (``--dump-tokens``, ``--dump-census``): of a plain run, of a run with draft tokens
SAMPLE = "qwen_dense/00_decode"
DRAFT_SAMPLE = "qwen_dense/02_speculative_decode"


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


def _draft_launch_line(session, stack: str, no_capture: bool = False, mode: bool = False) -> str:
    """The one line a run with draft tokens prints behind its load.  Where the session recorded its verify step: what
    that sequence holds, what the recorded step of its prompt holds -- or why the prompt's steps are launched from
    Python --, what the two recorded sequences of the drafter's passes hold, and what is launched from Python all the
    same, with its count of block calls: one pass of the drafter in front of every prompt token but the first -- on
    route ``prompt-pass`` in front of every part of the prompt but the first, and the drafter's call behind every
    prompt pass, which like the pass itself is never recorded.  Where
    the drafter's passes are not recorded they are named there too, with their count a step, and the line ends with
    why.  Else that the steps are launched from Python, and why: the stack is one for functional validation, the
    flag, or the session's own reason (``mode``: the performance mode, which says so in its report too)."""
    if session.recorded is not None:
        drafter, passes = session.drafter, session.draft_tokens
        routed = getattr(session, "prefill_route", "") == PROMPT_PASS
        steps = "the decode step of a part of one token of the prompt is" if routed else "the prompt's decode steps are"
        prompt = session.recorded_prompt.text() if session.recorded_prompt is not None else f"{steps} launched from Python: {session.prompt_reason}"
        front = "in front of every prompt token but the first"
        if routed:  # the passes of the prompt and the drafter's call behind each are launched from Python, whatever is recorded
            front = (
                f"in front of every part of the prompt but the first, the prompt's passes and the drafter's call of {drafter.write_calls()} block "
                "calls behind each of them"
            )
        calls = drafter.calls_per_pass()
        if session.recorded_draft is not None and session.recorded_draft_first is not None:
            return (
                f"{session.recorded.text()}; {prompt}; {session.recorded_draft.text()}; {session.recorded_draft_first.text()}; launched from Python: "
                f"one pass of the drafter of {drafter.body_calls()} block calls {front}, and no block call of a step "
                "(--no-capture launches every block of every step from Python)"
            )
        return (
            f"{session.recorded.text()}; {prompt}; launched from Python: the drafter's passes -- {passes} of {calls} block calls each in front "
            f"of every verify step ({passes * calls} block calls a step) and one of {drafter.body_calls()} {front} "
            f"(--no-capture launches every block of every step from Python); the drafter's passes are not recorded: {session.draft_reason}"
        )
    if stack in VALIDATION_STACKS:
        return (
            f"launched from Python: {stack} is a functional-validation stack, taken by --stack alone -- what the checks compare against, "
            f"no step recorded, no speed stated; the sample's stack is {SAMPLE_STACK}"
        )
    if no_capture:
        return "launched from Python: --no-capture"
    why = session.python_reason or session.recordable()
    return f"launched from Python: {why}" + ("; the performance mode's report says so, and calls no figure of it a controlled one" if mode else "")


def _verdict(stack: str, passed: bool, judged: int, unobserved: str = "") -> str:
    """The last line of a run, of either kind.  ``PASS`` says that provider blocks were judged against the reference and
    held, and every gated line with them.  A run on the reference stack, or one whose ``--provider`` flags put every
    judged block on its reference row, compared the reference with itself: it reports ``RAN``.  So does a run that was
    asked to check its kernels and could not observe them (``unobserved``: why): its other checks held, the one it was
    asked for did not run.  A failed check is ``FAIL`` whatever else is true, on the reference stack too: a plain run
    checks nothing there but the passes of a prompt fed on route ``prompt-pass``, which it holds against decode steps
    on every stack, and a run with draft tokens compares itself with decode steps on every stack."""
    if not passed:
        return "FAIL"
    if stack == "reference":
        return "RAN reference stack (no provider checked)"
    if unobserved:
        return f"RAN {stack} stack (kernels not observed: {unobserved})"
    return "PASS" if judged else "RAN (no provider block was judged)"
