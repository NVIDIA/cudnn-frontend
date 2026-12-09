# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-local checks for programmatic dependent launch (PDL) hazards: a hang watchdog, a PTX lint and a PTX dump of what a
child process compiles.  Not a test module; imported by name (``test/python`` is on the path of every suite).

The two lint rules, per ``.entry`` / ``.func`` body of a PTX text:

* S1: no global access (``ld.global`` / ``st.global`` / ``atom.global`` / ``red.global`` / ``cp.async.bulk`` / ``cp.reduce.async.bulk``)
  and no ``clusterlaunchcontrol`` in front of the body's first ``griddepcontrol.wait``.  Only a body that holds a wait is checked
  (a kernel launched without PDL needs none).
* S3: no spin behind a ``griddepcontrol.launch_dependents``: a backward branch whose loop (label to branch) holds an acquire, relaxed
  or volatile global load.  A grid that released its dependents and then waits on another grid's progress can lose the SMs that
  progress needs to the dependents.

Both read PROGRAM ORDER.  A warp-specialized kernel interleaves its roles in the text, so a wait in one role's branch counts as
"first" for a role placed after it; the lint catches a role that touches memory ahead of every wait, not every role that skips its
own.  The device tests (early writer, big dependent) are the check per role."""

import os
import re
import subprocess
import sys
import time

_BODY = re.compile(r"^\s*(?:\.visible\s+|\.weak\s+)?\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)", re.M)
_GLOBAL = re.compile(r"^\s*(?:@!?%\w+\s+)?(?:ld|st|atom|red)(?:\.\w+)*\.global\b|^\s*(?:@!?%\w+\s+)?cp\.(?:reduce\.)?async\.bulk\b|clusterlaunchcontrol")
_SPIN_LOAD = re.compile(r"^\s*(?:@!?%\w+\s+)?ld(?:\.\w+)*\.(?:acquire|relaxed|volatile)(?:\.\w+)*\.global\b|^\s*(?:@!?%\w+\s+)?ld\.volatile\.global\b")
_LABEL = re.compile(r"^\s*(\$?[\w$]+):\s*$")
_BRANCH = re.compile(r"\bbra(?:\.uni)?\s+(\$?[\w$]+)\s*;")


def _bodies(ptx):
    """``[(name, [instruction lines])]`` per function body, comments stripped."""
    starts = [(m.start(), m.group(1)) for m in _BODY.finditer(ptx)]
    out = []
    for i, (pos, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(ptx)
        lines = [ln.split("//", 1)[0].rstrip() for ln in ptx[pos:end].splitlines()]
        out.append((name, [ln for ln in lines if ln.strip()]))
    return out


def s1_violations(ptx):
    """``[(function, line)]``: the first global access or CLC query in front of the first wait, per function that waits."""
    found = []
    for name, lines in _bodies(ptx):
        wait = next((i for i, ln in enumerate(lines) if "griddepcontrol.wait" in ln), None)
        if wait is None:
            continue
        early = next((ln.strip() for ln in lines[:wait] if _GLOBAL.search(ln)), None)
        if early is not None:
            found.append((name, early))
    return found


def s3_violations(ptx):
    """``[(function, loop label)]``: a loop behind a ``launch_dependents`` that spins on a global load."""
    found = []
    for name, lines in _bodies(ptx):
        release = next((i for i, ln in enumerate(lines) if "griddepcontrol.launch_dependents" in ln), None)
        if release is None:
            continue
        labels = {}
        for i, ln in enumerate(lines):
            m = _LABEL.match(ln)
            if m:
                labels[m.group(1)] = i
                continue
            b = _BRANCH.search(ln)
            if b and b.group(1) in labels and labels[b.group(1)] < i and i > release:
                body = lines[labels[b.group(1)] : i]
                if any(_SPIN_LOAD.search(x) for x in body):
                    found.append((name, b.group(1)))
    return found


def wait_or_exit(event, seconds, what):
    """Poll ``event`` until it completes; past ``seconds`` end the process: a deadlocked context cannot be torn down."""
    deadline = time.monotonic() + seconds
    while not event.query():
        if time.monotonic() > deadline:
            print(f"PDL hazard: {what} did not complete in {seconds} s (deadlock)", file=sys.stderr, flush=True)
            os._exit(1)
        time.sleep(0.01)


def dump_ptx(tmp_path, script, *argv, paths=()):
    """Run ``script`` (Python source) in a fresh process that keeps the PTX of everything the DSL compiles (the DSL reads its
    dump settings once, at the first import; the compiled cache is off so nothing is served from disk); returns
    ``{file name: PTX text}``.  ``paths``: directories the child needs on ``sys.path``."""
    probe = tmp_path / "pdl_ptx_probe.py"  # a file: the DSL preprocessor re-reads kernel source through inspect
    probe.write_text(script)
    dump = tmp_path / "dump"
    dump.mkdir()
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(
        os.environ,
        CUTE_DSL_DUMP_DIR=str(dump),
        CUTE_DSL_KEEP="ptx",
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        PYTHONPATH=os.pathsep.join([here, *map(str, paths), os.environ.get("PYTHONPATH", "")]),
    )
    proc = subprocess.run([sys.executable, str(probe), *map(str, argv)], capture_output=True, text=True, timeout=1200, env=env, cwd=str(tmp_path))
    assert proc.returncode == 0, f"PTX probe failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    return {p.name: p.read_text() for p in sorted(dump.rglob("*.ptx"))}
