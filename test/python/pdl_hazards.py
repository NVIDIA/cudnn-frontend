# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-local checks for programmatic dependent launch (PDL) hazards: a hang watchdog, a PTX lint and a PTX dump of what a
child process compiles.  Not a test module; imported by name (``test/python`` is on the path of every suite).

The two lint rules, per ``.entry`` / ``.func`` body of a PTX text:

* S1: no global access (``ld.global`` / ``st.global`` / ``atom.global`` / ``red.global`` / ``cp.async.bulk`` / ``cp.reduce.async.bulk``
  / a ``prefetch`` into L1 or L2) and no ``clusterlaunchcontrol`` in front of the body's first ``griddepcontrol.wait``.  One
  exemption: a TMA L2 prefetch (``cp.async.bulk.prefetch.tensor...L2``) whose tensor map is a kernel parameter the caller declares
  read-only across the PDL edge (``read_only_maps``): a weight that is a graph input, which no grid ahead on the stream writes.
  The map must trace to that parameter in the PTX. A prefetch of any other tensor stays a finding: a predecessor could produce it.
* S2: every kernel LAUNCHED with PDL holds a ``griddepcontrol.wait``.  Which kernels are PDL launches is not in the PTX: the probe
  child records it at the DSL's launch op (:func:`dump_ptx`), and :func:`pdl_lint` checks every recorded PDL launch, so a kernel
  that never waits is a failure, not a body the lint skips.
* S3: no spin behind a ``griddepcontrol.launch_dependents``: a backward branch whose loop (label to branch) holds an acquire, relaxed
  or volatile global load.  A grid that released its dependents and then waits on another grid's progress can lose the SMs that
  progress needs to the dependents.

Both read PROGRAM ORDER.  A warp-specialized kernel interleaves its roles in the text, so a wait in one role's branch counts as
"first" for a role placed after it; the lint catches a role that touches memory ahead of every wait, not every role that skips its
own.  The device tests (early writer, big dependent) are the check per role."""

import json
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, NamedTuple

_BODY = re.compile(r"^\s*(?:\.visible\s+|\.weak\s+)?\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)", re.M)
_GLOBAL = re.compile(
    r"^\s*(?:@!?%\w+\s+)?(?:ld|st|atom|red)(?:\.\w+)*\.global\b|^\s*(?:@!?%\w+\s+)?cp\.(?:reduce\.)?async\.bulk\b"
    r"|^\s*(?:@!?%\w+\s+)?prefetchu?(?:\.global)?\.L[12]\b|clusterlaunchcontrol"
)
_TMA_L2_PREFETCH = re.compile(r"^\s*(?:@!?%\w+\s+)?cp\.async\.bulk\.prefetch\.tensor\.\w+\.L2\.global\S*\s*\[\s*([%\w$]+)")
_MAP_PARAM = re.compile(r"^\s*\.param\s+\.align\s+64\s+\.b8\s+([\w$]+)\[128\]")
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


def s1_violations(ptx, read_only_maps=None):
    """``[(function, line)]``: the first global access or CLC query in front of the first wait, per function that waits (which
    functions must wait is :func:`pdl_lint`'s job).  ``read_only_maps``: see :func:`pdl_lint`."""
    return [(name, early) for name, lines in _bodies(ptx) if (early := _early_access(lines, _exempt_maps(name, read_only_maps))) is not None]


def _exempt_maps(name, read_only_maps):
    """The tensor-map ordinals ``read_only_maps`` declares for the body ``name`` (matched by substring)."""
    return frozenset(i for key, ordinals in (read_only_maps or {}).items() if key in name for i in ordinals)


def _map_ordinal(lines, before, reg):
    """The ordinal, among the body's 128-byte tensor-map parameters, of the map ``reg`` addresses at line ``before``; ``None``
    unless ``reg`` is the parameter itself or a ``cvta.param`` of a register last set to it."""
    maps = [m.group(1) for ln in lines if (m := _MAP_PARAM.match(ln))]
    for _ in range(2):  # the map register, then the register its cvta.param reads
        if reg in maps:
            return maps.index(reg)
        src = None
        for ln in reversed(lines[:before]):
            m = re.match(rf"^\s*(cvta\.param\.u64|mov\.[bu]64)\s+{re.escape(reg)}\s*,\s*([%\w$]+)\s*;", ln)
            if m:
                src = m.group(2)
                break
        if src is None:
            return None
        reg = src
    return maps.index(reg) if reg in maps else None


def _early_access(lines, exempt_maps=frozenset()):
    """The first global access or CLC query in front of the first wait of one body; ``None`` without either.  A TMA L2 prefetch
    of a map in ``exempt_maps`` (ordinals among the body's tensor-map parameters) is not an access."""
    wait = next((i for i, ln in enumerate(lines) if "griddepcontrol.wait" in ln), None)
    if wait is None:
        return None
    for i, ln in enumerate(lines[:wait]):
        if not _GLOBAL.search(ln):
            continue
        m = _TMA_L2_PREFETCH.match(ln)
        if m and _map_ordinal(lines, i, m.group(1)) in exempt_maps:
            continue
        return ln.strip()
    return None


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


# Prepended to every probe: records each kernel the DSL launches and whether the launch carries the PDL attribute (a launch whose
# use_pdl is not the literal False counts as PDL).  A DSL that moved its launch op fails the import here, never a silent pass.
_LAUNCH_HOOK = """
import atexit as _atexit, json as _json, os as _os
from cutlass.cutlass_dsl.cutlass import CutlassBaseDSL as _DSL

_launch_op = _DSL.cuda_launch_func
_launched = {}


def _recording_launch_op(stream, kernel, *args, use_pdl=False, **kwargs):
    name = str(kernel).rsplit("@", 1)[-1].strip('"')
    _launched[name] = _launched.get(name, False) or use_pdl is not False
    return _launch_op(stream, kernel, *args, use_pdl=use_pdl, **kwargs)


_DSL.cuda_launch_func = staticmethod(_recording_launch_op)
_atexit.register(lambda: open(_os.environ["PDL_LAUNCH_RECORD"], "w").write(_json.dumps(_launched)))
"""


class PtxDump(NamedTuple):
    ptx: Dict[str, str]  # file name -> PTX text
    launches: Dict[str, bool]  # kernel symbol -> launched with PDL


def dump_ptx(tmp_path, script, *argv, paths=()) -> PtxDump:
    """Run ``script`` (Python source) in a fresh process that keeps the PTX of everything the DSL compiles (the DSL reads its
    dump settings once, at the first import; the compiled cache is off so every kernel is traced and launched through the hook)
    and records which kernels it launches with PDL.  ``paths``: directories the child needs on ``sys.path``."""
    probe = tmp_path / "pdl_ptx_probe.py"  # a file: the DSL preprocessor re-reads kernel source through inspect
    probe.write_text(_LAUNCH_HOOK + script)
    dump = tmp_path / "dump"
    dump.mkdir()
    record = tmp_path / "launches.json"
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(
        os.environ,
        CUTE_DSL_DUMP_DIR=str(dump),
        CUTE_DSL_KEEP="ptx",
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        PDL_LAUNCH_RECORD=str(record),
        PYTHONPATH=os.pathsep.join([here, *map(str, paths), os.environ.get("PYTHONPATH", "")]),
    )
    proc = subprocess.run([sys.executable, str(probe), *map(str, argv)], capture_output=True, text=True, timeout=1200, env=env, cwd=str(tmp_path))
    assert proc.returncode == 0, f"PTX probe failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    return PtxDump({p.name: p.read_text() for p in sorted(dump.rglob("*.ptx"))}, json.loads(record.read_text()))


def pdl_lint(dump: PtxDump, read_only_maps=None) -> List[str]:
    """Every rule over a probe's dump; ``[]`` when clean.  S2 and S1 cover every recorded PDL launch, S3 every compiled body.
    A dump with no PDL launch, or a PDL launch whose body is not in the PTX, is a finding: the lint would otherwise check nothing.
    ``read_only_maps``: ``{kernel-name substring: tensor-map ordinals}`` (0-based, in parameter order) whose tensors no grid ahead
    on the stream writes, so S1 lets a TMA L2 prefetch of them run ahead of the wait."""
    bodies = {}
    for text in dump.ptx.values():
        for name, lines in _bodies(text):
            bodies.setdefault(name, lines)
    pdl = sorted(name for name, flag in dump.launches.items() if flag)
    if not pdl:
        return [f"no PDL launch recorded (launches: {sorted(dump.launches)})"]
    found = []
    for name in pdl:
        body = bodies.get(name)
        if body is None:
            found.append(f"{name}: launched with PDL, no PTX body of that name (bodies: {sorted(bodies)})")
        elif not any("griddepcontrol.wait" in ln for ln in body):
            found.append(f"{name}: launched with PDL, never executes griddepcontrol.wait (S2)")
        elif (early := _early_access(body, _exempt_maps(name, read_only_maps))) is not None:
            found.append(f"{name}: {early} in front of the first wait (S1)")
    for text in dump.ptx.values():
        found += [f"{fn}: spins at {label} after launch_dependents (S3)" for fn, label in s3_violations(text)]
    return found
