# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel-rule pins of the truncated draw (``cudnn.sampling.batch_invariant.draw_support_kernel``).

* Rule 6: every compiled entry is a ``cudnn_kernel_cutlass_*`` symbol.
* Rule 11, in the control-flow graph of the PTX of every member below (a statement's successors: the next statement unless
  an unconditional branch, and a branch's target). An access's buffer is told apart by the offset of its address (its
  computation evaluated with every unknown at zero, ``mapa`` read as a copy of its local address), against the allocation
  order the kernel object reproduces; an address that is not computed from the shared-memory window fails the test. A load
  is consumed by a store, ``red``, atomic or barrier whose operands are computed from it. Releases are the CTA barriers and
  ``barrier.cluster.arrive``; a sink store pairs with the release it reaches through statements that touch no memory. The
  search for a write with no release behind a load keeps the branch conditions the compiler carries as predicates across a
  join, so it walks no path that takes both sides of one condition.

  - Every path from a load of a buffer the launch rewrites to the rewrite passes a release, and a consumer of the load
    comes before the first release on it (the histograms, the mass slots and masses, the lists, the count box, the tail
    slot, the reducer's buffer).
  - Every path from a cross-CTA integer load to the owner's rewrite of that buffer (the same program, run by the peer) or
    to the exit passes a cluster arrive -- a CTA barrier does not order another CTA's read -- and the load is consumed
    before the first cluster arrive on every path. A gather's copy of a peer's word lands in this CTA's own slots past its
    own count, which no peer reads: it is not the owner's rewrite.
  - The row kernel's exchange loads reach no rewrite of their buffer (``cbuf``: nor the exit) except through a release
    that folds them: a CTA barrier whose barrier ID is computed from them, or a CTA barrier behind a sink store of their
    fold (``xbuf``); a cluster arrive behind a sink store of their fold (``cbuf``). Every register barrier ID is such a fold.
  - The release-zero is the last parameter and is used only by ``and``.

  A warm stress of four members (a cluster with both selections and both tails, the logits shortcut with the list tail
  twice, a single CTA with three passes, the count early finish on a cluster) bounds the rate at run time.
* PDL: the ``griddepcontrol.wait`` precedes every global access on every path, and the trigger is the kernel's last word:
  every path to the exit passes it, and no global write or cluster barrier follows it.
* A gather index of 2^31 or more reads its source row, and the count early finish on a cluster gives the default
  placement's bits (L1).
"""

from __future__ import annotations

from collections import deque
import operator
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap

import pytest
import torch

import cudnn

# (name, dtype, N, config, logits, filters, order, logprob, kept logprob, score, early finish, count list):
#   cluster_kpm    the count selection's list mode with its cluster gather, a two-pass mass selection and its reducer, the
#                  kept compaction with its gather, both tails (bf16 probabilities, all three filters, joint)
#   cluster_logits the top_k_first shortcut: the masked sum and the list tail inside runtime branches, the list tail
#                  twice, the early finish with its cluster gather (f32 logits, both log-probabilities)
#   odd_passes     three passes: the count selection closes with a cluster barrier (f16 probabilities, joint)
#   cta_k          a single CTA: the count tail, the list filter, the list tail (bf16 probabilities, top-k)
#   score          the score form (f32 logits, all three filters, joint)
#   placements     the forced placements: the plain count passes and the count selection's early finish on a cluster
PTX_MEMBERS = (
    ("cluster_kpm", "bf16", 32000, "T256_R1_V8_C4", False, "kpm", "joint", False, False, False, "mass", None),
    ("cluster_logits", "f32", 32000, "T256_R1_V4_C8", True, "kp", "top_k_first", True, True, False, "mass", None),
    ("odd_passes", "f16", 32000, "T256_R1_V8_C4", False, "kp", "joint", False, False, False, "mass", None),
    ("cta_k", "bf16", 1000, "T128_R1_V8", False, "k", "top_k_first", False, False, False, "mass", None),
    ("score", "f32", 4000, "T256_R1_V4", True, "kpm", "joint", True, True, True, "mass", None),
    ("placements", "f32", 32000, "T256_R1_V4_C8", True, "kp", "joint", False, False, False, "all", False),
)

_REGISTER = re.compile(r"%[a-z]+\d+")
_LABEL = re.compile(r"^(\$?[A-Za-z_][\w$]*):\s*$")
_BRANCH = re.compile(r"\bbra(\.uni)?\s+(\$?[\w$]+)")
_NO_RESULT = ("st.", "bra", "bar.", "barrier", "cp.async", "fence", "ret", "prefetch", "griddepcontrol", "trap", "exit", "mbarrier", "red.")
_CONSUMER = ("st.", "red.", "atom.", "barrier.sync", "bar.sync")
# a statement that touches memory, synchronises or leaves the straight line: a sink store pairs only across statements
# that do none of these
_MEMORY = ("ld.", "st.", "red.", "atom.", "cp.", "bar", "fence", "mbarrier", "griddepcontrol", "bra", "ret", "exit", "trap", "prefetch")
_SHARED_BASE = "__dynamic_shmem"  # the symbol of the kernel's dynamic shared memory
_NOT_GLOBAL = (".shared", ".param", ".const", ".local")
_ARITH = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "shl": operator.lshift,
    "shr": operator.rshift,
    "and": operator.and_,
    "or": operator.or_,
    "xor": operator.xor,
    "min": min,
    "max": max,
}


def _dsl_floor_skip():
    from cudnn.frost.buffers import cutedsl_requirement_error

    err = cutedsl_requirement_error("batch-invariant sampling (support.row.v1)", floor=(4, 8, 0))
    if err is not None:
        pytest.skip(err)


def _filters(flt, order):
    from cudnn.sampling.batch_invariant.support_spec import Filters

    return Filters(top_k=1 if "k" in flt else None, top_p=1.0 if "p" in flt else None, min_p=0.0 if "m" in flt else None, order=order)


def _kernel_object(member):
    """The kernel object of a member: its allocation order gives the buffers' offsets."""
    from cudnn.quantize.batch_invariant.fp_interface.cute import get_cutlass_dtype
    from cudnn.sampling.batch_invariant import draw_support_kernel as K
    from cudnn.sampling.batch_invariant import schedule as S

    _, dt, N, cfg, logits, flt, order, lp, lpk, score, ef, cl = member
    return K.DrawSupportKernel(
        get_cutlass_dtype(dt), S.padded_blocks(N), S.parse_config(cfg), logits, _filters(flt, order), False, False, lp, ef, lpk or score, score, cl, False
    )


def _layout(k):
    """``[(buffer, start, end)]`` of the dynamic shared memory in the kernel's allocation order (16-byte aligned; the double
    buffers split into their halves). With top-p the count selection's list and positions live in ``mslot``."""
    from cudnn.sampling.batch_invariant import support_kernel as SK

    lanes, out, off = 32, [], 0

    def alloc(name, nbytes):
        nonlocal off
        off = (off + 15) // 16 * 16
        out.append((name, off, off + nbytes))
        off += nbytes

    def alloc2(name, half):
        nonlocal off
        alloc(name + "0", half)
        out.append((name + "1", off, off + half))
        off += half

    alloc("tile", k.cfg.blocks_per_cta(k.N) * 256 * k.elem_bytes)
    if k.W > 1:
        alloc("xbuf", k.n_entries * k.W * lanes * 4)
        alloc("ibuf", 2 * k.W * lanes * 4)
        alloc("rbuf", k.W * lanes * 4)
    if k.C > 1:
        alloc("cbuf", k.n_entries_cta * lanes * 4)
        alloc("icbuf", 2 * lanes * 4)
        alloc("rcbuf", lanes * 4)
    lists = k.use_k or k.use_p
    if lists:
        alloc2("hist", (SK.BINS + 1) * 4)
        if k.C > 1:
            alloc2("gcnt", SK.BINS * 4)
        alloc("cand", (SK.CAP + 1) * 4)
        alloc("cbox", 8)
    if k.use_p:
        alloc("mslot", (SK.BINS * SK.RM + lanes) * k.n_chunks * 4)
        alloc2("mred", SK.BINS * 8)
        if k.C > 1:
            alloc2("gmass", SK.BINS * 8)
    elif k.use_k:
        alloc("lst", (SK.CAP_L + 1) * 4)
        alloc("lpos", (SK.CAP_L + 1) * 4)
    if not lists:
        alloc("cand", (SK.CAP + 1) * 4)
        alloc("cbox", 8)
    alloc("cpos", (SK.CAP + 1) * 4)
    alloc("tout", 16)
    alloc("sink", k.num_threads * 4)
    return out


class _Graph:
    """The statements of one PTX entry, their successors and a definition-use walk (flow-insensitive: every definition of a
    register counts; a load ends the walk, not through its address)."""

    def __init__(self, entry: str):
        self.ins, self.succ, labels, pending = [], [], {}, []
        for number, raw in enumerate(entry.splitlines(), start=1):
            text = raw.strip()
            label = _LABEL.match(text)
            if label:
                pending.append(label.group(1))
                continue
            if not text or text.startswith(("//", ".", "{", "}")):
                continue
            text = text.rstrip(";").strip()
            predicate = ""
            if text.startswith("@"):
                head, _, text = text.partition(" ")
                predicate, text = head.lstrip("@!"), text.strip()
            opcode, _, operands = text.expandtabs(1).partition(" ")
            operands = operands.strip()
            results, rest = [], operands
            if not opcode.startswith(_NO_RESULT):
                if operands.startswith("{"):
                    group, _, rest = operands.partition("}")
                    results = _REGISTER.findall(group)
                else:
                    first, _, rest = operands.partition(",")
                    results = _REGISTER.findall(first)
            sources = _REGISTER.findall(rest) + ([predicate] if predicate.startswith("%") else [])
            for name in pending:
                labels[name] = len(self.ins)
            pending = []
            self.ins.append((number, opcode, results, sources, raw.strip(), bool(predicate)))
        for i, (_, op, _, _, text, predicated) in enumerate(self.ins):
            nxt = []
            branch = _BRANCH.search(text)
            if branch and branch.group(2) in labels:
                nxt.append(labels[branch.group(2)])
            if not ((op.startswith("bra") and not predicated) or op.startswith(("ret", "exit"))) and i + 1 < len(self.ins):
                nxt.append(i + 1)
            self.succ.append(nxt)
        self.preds = [[] for _ in self.ins]
        for i, nxt in enumerate(self.succ):
            for j in nxt:
                self.preds[j].append(i)
        params = [int(n) for n in re.findall(r"_param_(\d+)\b", entry)]
        self.rz_param = f"_param_{max(params)}"
        self.defs = {}
        for i, ins in enumerate(self.ins):
            for r in ins[2]:
                self.defs.setdefault(r, []).append(i)
        self.rz_regs = {r for (_, op, results, _, text, _) in self.ins if op.startswith("ld.param") and self.rz_param + "]" in text for r in results}
        self._reach, self._off, self._based = {}, {}, {}
        # the branch conditions the compiler carries across a join (``mov.pred`` / ``not.pred``, a runtime ``if``'s Boolean
        # yields included) to test them again: a search keeps their values, so it does not walk a path that takes one branch
        # of the condition and then the other
        self.guard = []
        for _, _, _, _, text, predicated in self.ins:
            g = re.match(r"@(!?)(%p\d+)", text) if predicated else None
            self.guard.append((g.group(2), g.group(1) == "!") if g else None)
        self.tracked = set()
        for _, op, results, sources, _, _ in self.ins:
            if op.startswith(("mov.pred", "not.pred")):
                self.tracked.update(results + sources)
        # a predicate whose one definition is an unpredicated ``mov.pred`` of a literal has that value everywhere
        self.const = {}
        for r in self.tracked:
            if len(self.defs.get(r, ())) == 1 and self._literal(self.defs[r][0]) is not None:
                self.const[r] = self._literal(self.defs[r][0])

    def _literal(self, i):
        """The value an unpredicated ``mov.pred`` of a literal at ``i`` sets (else ``None``)."""
        _, op, _, sources, text, predicated = self.ins[i]
        lit = re.search(r",\s*(-?\d+)\s*;?$", text)
        return lit.group(1) != "0" if op.startswith("mov.pred") and not sources and not predicated and lit else None

    def step(self, i, facts):
        """The successors of statement ``i`` with the predicate facts after it (``frozenset`` of ``(predicate, value)``): a
        known branch condition takes its edge only; a tracked one records the edge's value; a predicate's definition
        replaces what was known of it (a copy of a known value or a literal sets it; a predicated definition forgets it).
        A statement that touches no tracked predicate keeps the facts."""
        _, op, results, sources, _, predicated = self.ins[i]
        defined = [r for r in results if r in self.tracked]
        g = self.guard[i]
        branch = g is not None and g[0] in self.tracked and op.startswith("bra") and len(self.succ[i]) == 2
        if not defined and not branch:
            return [(s, facts) for s in self.succ[i]]
        known = dict(facts)
        copy = op.startswith(("mov.pred", "not.pred")) and sources and not predicated
        for r in defined:
            value = known.get(sources[0], self.const.get(sources[0])) if copy else self._literal(i)
            known.pop(r, None)
            if value is not None:
                known[r] = value != op.startswith("not.pred")
        if not branch:
            after = frozenset(known.items())
            return [(s, after) for s in self.succ[i]]
        reg, negated = g
        now = known.get(reg, self.const.get(reg))
        out = []
        for target, value in ((self.succ[i][0], not negated), (self.succ[i][1], negated)):  # the predicate's value on that edge
            if now is None or now == value:
                out.append((target, frozenset({**known, reg: value}.items())))
        return out

    def closure(self, registers):
        seen, todo, visited = set(), list(registers), set()
        while todo:
            r = todo.pop()
            if r in visited:
                continue
            visited.add(r)
            for i in self.defs.get(r, ()):
                if i not in seen:
                    seen.add(i)
                    if not self.ins[i][1].startswith("ld."):
                        todo.extend(self.ins[i][3])
        return seen

    def loads_reaching(self, i):
        """The loads whose results the statement at ``i`` reads (through non-load statements)."""
        if i not in self._reach:
            self._reach[i] = {j for j in self.closure(self.ins[i][3]) if self.ins[j][1].startswith("ld.")}
        return self._reach[i]

    def masked(self, i):
        """Whether the value of the statement at ``i`` goes through an ``and`` with the release-zero parameter."""
        for j in self.closure(self.ins[i][3]):
            if self.ins[j][1].startswith("and.") and any(r in self.rz_regs for s in self.ins[j][3] for k in self.closure([s]) for r in self.ins[k][2]):
                return True
        return False

    def offset(self, r, active=()):
        """The value of register ``r`` with every unknown (a load's or an atomic's result, a special register, a symbol, a
        predicate) at 0 and every register at its first definition: an address's offset from the shared-memory base at
        index 0 (a reversed index at its far end, inside the same buffer). ``mapa`` is a copy of its local address: a peer's
        word sits at the offset of this CTA's."""
        if r in self._off:
            return self._off[r]
        if not r.startswith("%r") or r in active or r not in self.defs:
            return 0
        _, op, _, _, text, _ = self.ins[self.defs[r][0]]
        body = text.rstrip(";").split(None, 1)
        if len(body) < 2 or "{" in body[1]:
            return 0
        vals = []
        for o in (x.strip() for x in body[1].split(",")[1:]):
            vals.append(self.offset(o, (*active, r)) if o.startswith("%") else int(o) if re.fullmatch(r"-?\d+", o) else 0)
        kind, v = op.split(".")[0], 0
        try:
            if kind in ("mov", "cvt", "cvta", "selp", "mapa") and vals:
                v = vals[0]
            elif kind == "mad" and len(vals) == 3:
                v = vals[0] * vals[1] + vals[2]
            elif kind in _ARITH and len(vals) == 2:
                v = _ARITH[kind](vals[0], vals[1])
        except (ValueError, OverflowError):  # a negative or huge shift of an unknown
            v = 0
        self._off[r] = v
        return v

    def based(self, r, active=()):
        """Whether register ``r`` is computed from the shared-memory base symbol (through ``mapa`` as well): an address with
        another base evaluates to an offset that names no buffer."""
        if r in self._based:
            return self._based[r]
        if not r.startswith("%r") or r in active or r not in self.defs:
            return False
        _, op, _, _, text, _ = self.ins[self.defs[r][0]]
        body = text.rstrip(";").split(None, 1)
        v = False
        if not op.startswith("ld.") and len(body) == 2 and "{" not in body[1]:
            for o in (x.strip() for x in body[1].split(",")[1:]):
                v = v or o.startswith(_SHARED_BASE) or (o.startswith("%") and self.based(o, (*active, r)))
        self._based[r] = v
        return v

    def buffer(self, text, layout):
        """The buffer an access addresses: the one holding its immediate plus the :meth:`offset` of its base register
        (``"?"`` when the base is not computed from the shared-memory window or the offset is outside it)."""
        m = re.search(r"\[(%r\d+)(\+(-?\d+))?\]", text)
        if not m:
            return None
        if not self.based(m.group(1)):
            return "?"
        off = self.offset(m.group(1)) + int(m.group(3) or 0)
        return next((name for name, s, e in layout if s <= off < e), "?")

    def release_after(self, i, release):
        """The release ``release(opcode)`` that statement ``i`` reaches along a straight line of statements touching no memory
        (each the only successor of the one before and reached from nowhere else), or ``None``."""
        j = i
        while len(self.succ[j]) == 1 and self.preds[self.succ[j][0]] == [j]:
            j = self.succ[j][0]
            op = self.ins[j][1]
            if release(op):
                return j
            if op.startswith(_MEMORY):
                return None
        return None

    def search(self, start, stop, hit, facts=False):
        """The first statement ``hit(i)`` reachable from ``start`` without passing a statement ``stop(i)``; with ``facts``
        only along paths that keep the branch conditions they took (:meth:`step`)."""
        nxt = self.step if facts else (lambda i, f: [(s, f) for s in self.succ[i]])
        seen, todo = set(), deque(nxt(start, frozenset()))
        while todo:
            i, known = todo.popleft()
            if (i, known) in seen:
                continue
            seen.add((i, known))
            if hit(i):
                return i
            if not stop(i):
                todo.extend(nxt(i, known))
        return None

    def unreleased_or_unconsumed(self, start, writes, release, consumers):
        """A write reached from load ``start`` with no release on the path (``"no release"``: whatever consumed the load,
        another thread's write is not ordered behind this thread's read; feasible paths only), or after a release that no
        consumer of the load preceded (``"unconsumed"``)."""
        hit = self.search(start, lambda i: release(self.ins[i][1]), lambda i: i in writes, facts=True)
        if hit is not None:
            return "no release", hit
        seen, todo = set(), deque((s, False) for s in self.succ[start])
        while todo:
            i, released = todo.popleft()
            if (i, released) in seen:
                continue
            seen.add((i, released))
            if i in consumers and not released:
                continue
            if i in writes and released:
                return "unconsumed", i
            todo.extend((s, released or release(self.ins[i][1])) for s in self.succ[i])
        return None


def _release(op):
    return op.startswith(("bar.sync", "barrier.sync", "barrier.cluster.arrive"))


def _cta_barrier(op):
    return op.startswith(("bar.sync", "barrier.sync"))


def _cluster_arrive(op):
    return op.startswith("barrier.cluster.arrive")


def _global_access(op):
    """A global-memory access: ``ld`` / ``st`` / ``atom`` / ``red`` outside the shared, parameter, constant and local spaces
    (the generic space included), or a ``cp.async`` from global memory."""
    if op.startswith("cp.async"):
        return ".global" in op
    return op.startswith(("ld.", "st.", "atom.", "red.")) and not any(s in op for s in _NOT_GLOBAL)


def _shared_writes(g, layout):
    """``{buffer: {statement}}`` of every shared-memory write (``st.shared`` of any spelling, ``red`` / ``atom``), told apart
    by its address -- the sink's stores among them, under ``sink``; an address outside the window fails the test."""
    writes = {}
    for i, ins in enumerate(g.ins):
        if ins[1].startswith(("st.shared", "red.shared", "atom.shared")):
            buf = g.buffer(ins[4], layout)
            assert buf not in (None, "?"), ins[4]
            writes.setdefault(buf, set()).add(i)
    return writes


def _sink_releases(g, writes, release):
    """``{sink store: release}``: each store of a release-zero fold to the thread's sink word with the release ``release``
    it reaches through statements that touch no memory (:meth:`_Graph.release_after`)."""
    pairs = {}
    for s in writes.get("sink", ()):
        r = g.release_after(s, release) if g.masked(s) else None
        if r is not None:
            pairs[s] = r
    return pairs


def _gather_copy(g, i):
    """Whether the store at ``i`` writes a word it loaded from a peer CTA (a gather's copy into this CTA's own slots)."""
    _, op, _, sources, _, _ = g.ins[i]
    return op.startswith("st.") and bool(sources) and any(g.ins[j][1].startswith("ld.shared::cluster") for j in g.defs.get(sources[-1], ()))


def _assert_pdl_placement(name, g):
    """PDL: a ``griddepcontrol.wait`` on every path from the entry to a global access, and the trigger last -- on every path
    from the entry to an exit, with no global write and no cluster barrier reachable from it."""

    def wait(i):
        return g.ins[i][1].startswith("griddepcontrol.wait")

    def trigger(i):
        return g.ins[i][1].startswith("griddepcontrol.launch_dependents")

    def leaves(i):
        return g.ins[i][1].startswith(("ret", "exit"))

    def access(i):
        return _global_access(g.ins[i][1])

    def after(i):
        op = g.ins[i][1]
        return (_global_access(op) and op.startswith(("st.", "atom.", "red."))) or op.startswith("barrier.cluster")

    triggers = [i for i in range(len(g.ins)) if trigger(i)]
    assert triggers and any(wait(i) for i in range(len(g.ins))), name
    early = None if wait(0) else 0 if access(0) else g.search(0, wait, access)
    assert early is None, (name, "global access before the wait", g.ins[early][0], g.ins[early][4])
    untriggered = None if trigger(0) else 0 if leaves(0) else g.search(0, trigger, leaves)
    assert untriggered is None, (name, "exit without the trigger", g.ins[untriggered][0])
    for t in triggers:
        late = g.search(t, lambda i: False, after)
        assert late is None, (name, "after the trigger", g.ins[late][0], g.ins[late][4])


@pytest.fixture(scope="module")
def member_ptx(tmp_path_factory):
    """``{name: (PTX entry, layout)}`` of ``PTX_MEMBERS``, compiled for sm_100a in a fresh process (``CUTE_DSL_KEEP=ptx``, no
    DSL cache) through the shipping compile path of :mod:`cudnn.sampling.batch_invariant.draw_support_kernel` into an empty
    compiled cache."""
    _dsl_floor_skip()
    out = tmp_path_factory.mktemp("draw_support_ptx")
    (out / "dump").mkdir()  # the DSL writes its dumps only into an existing directory
    probe = textwrap.dedent("""
        import glob, os, shutil, sys
        from pathlib import Path
        out = Path(sys.argv[1])
        from cudnn.sampling.batch_invariant import draw_support_kernel as K, schedule as S, support_spec as SP
        K.compile_options = lambda device: "--enable-tvm-ffi --gpu-arch=sm_100a"  # the owner lane's target, any host
        for spec in sys.argv[2:]:
            name, dt, N, cfg, logits, flt, order, lp, lpk, score, ef, cl = spec.split(":")
            filters = SP.Filters(top_k=1 if "k" in flt else None, top_p=1.0 if "p" in flt else None,
                                 min_p=0.0 if "m" in flt else None, order=order)
            for old in glob.glob(str(out / "dump" / "**" / "*.ptx"), recursive=True):
                os.remove(old)  # the dump's file name stops after the first arguments: members of one dtype share it
            _, compile_fn = K._spec(dt, S.padded_blocks(int(N)), S.parse_config(cfg), logits == "1", filters, False, False,
                                    lp == "1", False, ef, lpk == "1" or score == "1", score == "1",
                                    None if cl == "-" else cl == "1", False)
            compile_fn(0)
            new = glob.glob(str(out / "dump" / "**" / "*.ptx"), recursive=True)
            assert len(new) == 1, (name, new)
            shutil.copy(new[0], out / f"{name}.ptx")
        """)
    pkg_parent = str(Path(cudnn.__file__).resolve().parents[1])
    env = dict(
        os.environ,
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_NO_CACHE="1",
        CUTE_DSL_DUMP_DIR=str(out / "dump"),
        CUTE_DSL_ARCH="sm_100a",
        CUDNN_FRONTEND_COMPILED_CACHE=str(out / "cache"),
        PYTHONPATH=pkg_parent + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )

    def flag(v):
        return "-" if v is None else str(int(v)) if isinstance(v, bool) else str(v)

    specs = [":".join(flag(v) for v in m) for m in PTX_MEMBERS]
    run = subprocess.run([sys.executable, "-c", probe, str(out), *specs], env=env, capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, f"stdout={run.stdout[-3000:]}\nstderr={run.stderr[-3000:]}"
    entries = {}
    for member in PTX_MEMBERS:
        text = (out / f"{member[0]}.ptx").read_text(encoding="utf-8")
        found = text.split(".visible .entry ")[1:]
        assert len(found) == 1, (member[0], len(found))
        entries[member[0]] = (found[0], _layout(_kernel_object(member)))
    return entries


@pytest.mark.L0
@pytest.mark.host_only(100)
def test_kernel_entries_carry_the_cudnn_prefix(member_ptx):
    """Rule 6: ``set_name_prefix("cudnn")`` right after the kernel, the "cutlass" kept in the symbol."""
    for name, (entry, _) in member_ptx.items():
        assert entry.startswith("cudnn_kernel_cutlass_kernel_"), (name, entry[:120])


@pytest.mark.L0
@pytest.mark.host_only(100)
def test_the_release_zero_has_no_other_use(member_ptx):
    """The release-zero parameter is read only by the masks (an ``and``): a compare or a branch on it would let the
    compiler fold the dependence away (Rule 11)."""
    for name, (entry, _) in member_ptx.items():
        g = _Graph(entry)
        assert g.rz_regs, name
        frontier, masks, other = set(g.rz_regs), [], []
        for _, op, results, sources, text, _ in g.ins:  # forward, through register copies
            if not frontier.intersection(sources):
                continue
            if op.startswith(("mov.", "cvt.")):
                frontier.update(results)
            elif op.startswith("and."):
                masks.append(text)
            else:
                other.append(text)
        assert masks and not other, (name, other)


@pytest.mark.L0
@pytest.mark.host_only(100)
def test_cross_cta_words_are_consumed_before_the_next_cluster_arrive(member_ptx):
    """Rule 11, the cluster's own rounds (histograms, masses, list and count gathers, the reducers): every integer
    ``ld.shared::cluster`` is consumed before the first ``barrier.cluster.arrive`` on every path from it."""
    for name, (entry, _) in member_ptx.items():
        g = _Graph(entry)
        consumers = {}
        for c, ins in enumerate(g.ins):
            if ins[1].startswith(_CONSUMER):
                for j in g.loads_reaching(c):
                    consumers.setdefault(j, set()).add(c)
        loads = [i for i, ins in enumerate(g.ins) if ins[1].startswith("ld.shared::cluster") and not ins[1].endswith(".f32")]
        assert bool(loads) == ("_C" in dict((m[0], m[3]) for m in PTX_MEMBERS)[name]), name
        for li in loads:
            mine = consumers.get(li, set())
            bad = g.search(li, lambda i, mine=mine: i in mine, lambda i, g=g: g.ins[i][1].startswith("barrier.cluster.arrive"))
            assert bad is None, (name, g.ins[li][4], g.ins[bad][0], g.ins[bad][4])


@pytest.mark.L0
@pytest.mark.host_only(100)
def test_exchange_words_are_released_before_their_rewrite(member_ptx):
    """Rule 11, the row kernel's exchanges, also where a tree runs inside a runtime branch (the masked sum, the dense tail):
    every path from an ``xbuf`` load to a rewrite of ``xbuf`` passes a CTA barrier whose barrier ID is computed from the load
    or that follows a sink store of a release-zero fold computed from it; every path from a ``cbuf`` load
    (``ld.shared::cluster.f32``) to a rewrite of ``cbuf`` or to the exit passes a cluster arrive behind such a sink store.
    Every register barrier ID is a release-zero fold of loaded words."""
    seen_x = seen_c = 0
    for name, (entry, layout) in member_ptx.items():
        g = _Graph(entry)
        writes = _shared_writes(g, layout)
        exits = {i for i, ins in enumerate(g.ins) if ins[1].startswith(("ret", "exit"))}
        pair_arrives = _sink_releases(g, writes, _cluster_arrive)
        pair_barriers = _sink_releases(g, writes, _cta_barrier)
        reg_barriers = [i for i, ins in enumerate(g.ins) if ins[1].startswith("barrier.sync") and ins[3]]
        for b in reg_barriers:
            assert g.masked(b) and g.loads_reaching(b), (name, g.ins[b][0], g.ins[b][4])
        cbuf_out = writes.get("cbuf", set()) | exits
        xbuf_out = writes.get("xbuf", set())
        for li, ins in enumerate(g.ins):
            if ins[1].startswith("ld.shared::cluster.f32"):
                seen_c += 1
                covering = {a for s, a in pair_arrives.items() if li in g.loads_reaching(s)}
                bad = g.search(li, lambda i, cov=covering: i in cov, lambda i, out=cbuf_out: i in out)
                assert bad is None, (name, ins[4], g.ins[bad][0], g.ins[bad][4])
            elif ins[1].startswith("ld.shared") and "::cluster" not in ins[1] and g.buffer(ins[4], layout) == "xbuf":
                seen_x += 1
                covering = {b for b in reg_barriers if li in g.loads_reaching(b)}
                covering |= {b for s, b in pair_barriers.items() if li in g.loads_reaching(s)}
                bad = g.search(li, lambda i, cov=covering: i in cov, lambda i, out=xbuf_out: i in out)
                assert bad is None, (name, ins[4], g.ins[bad][0], g.ins[bad][4])
    assert seen_x and seen_c


@pytest.mark.L0
@pytest.mark.host_only(100)
def test_reused_buffer_words_are_released_and_consumed_before_their_rewrite(member_ptx):
    """Rule 11, the support machinery's buffers: every path from a load of a buffer the launch rewrites (the histograms and
    their cluster sums, the mass slots and masses, the lists and their positions, the count box, the tail slot, the
    reducer's buffer) to the rewrite passes a release, and a consumer of the load (a store, a ``red``, an atomic or a barrier
    computed from it) comes before the first release on it. The first half is a race detector of its own: a write that
    another warp's read can reach without any barrier. Its cross-CTA half: every path from an integer
    ``ld.shared::cluster`` to the peer's rewrite of that buffer (the same program: a write of it here, a gather's copy
    excepted) or to the exit passes a ``barrier.cluster.arrive``."""
    kinds, remote = set(), set()
    for name, (entry, layout) in member_ptx.items():
        g = _Graph(entry)
        consumers = {}
        for c, ins in enumerate(g.ins):
            if ins[1].startswith(_CONSUMER):
                for j in g.loads_reaching(c):
                    consumers.setdefault(j, set()).add(c)
        writes = _shared_writes(g, layout)
        owner = {buf: {i for i in ws if not _gather_copy(g, i)} for buf, ws in writes.items()}
        exits = {i for i, ins in enumerate(g.ins) if ins[1].startswith(("ret", "exit"))}
        checked = 0
        for li, ins in enumerate(g.ins):
            if not ins[1].startswith("ld.shared"):
                continue
            buf = g.buffer(ins[4], layout)
            assert buf not in (None, "?"), (name, ins[4])
            if "::cluster" in ins[1]:
                if ins[1].endswith(".f32"):
                    continue  # the exchanges' cbuf: test_exchange_words_are_released_before_their_rewrite
                remote.add(buf.rstrip("01"))
                out = owner.get(buf, set()) | exits
                bad = g.search(li, lambda i, g=g: _cluster_arrive(g.ins[i][1]), lambda i, out=out: i in out, facts=True)
                assert bad is None, (name, "cross-CTA", buf, ins[4], g.ins[bad][0], g.ins[bad][4])
                continue
            if buf in ("tile", "sink", "xbuf"):
                continue
            checked += 1
            kinds.add(buf.rstrip("01"))
            bad = g.unreleased_or_unconsumed(li, writes.get(buf, set()), _release, consumers.get(li, set()))
            assert bad is None, (name, buf, bad[0], ins[4], g.ins[bad[1]][0], g.ins[bad[1]][4])
        assert checked, name
    assert {"hist", "gcnt", "mslot", "mred", "gmass", "lst", "lpos", "cand", "cpos", "cbox", "tout", "rbuf"} <= kinds, kinds
    assert {"hist", "mslot", "mred", "cbox", "cand", "cpos", "rcbuf", "icbuf"} <= remote, remote


@pytest.mark.L0
@pytest.mark.host_only(100)
def test_pdl_wait_comes_first_and_the_trigger_last(member_ptx):
    """PDL: the ``griddepcontrol.wait`` precedes every global access on every path, every path to the exit passes the
    ``launch_dependents`` trigger, and no global write or cluster barrier follows it."""
    for name, (entry, _) in member_ptx.items():
        _assert_pdl_placement(name, _Graph(entry))


# ---------------------------------------------------------------------------------------------------------------- warm stress
_STRESS = (
    # (name, dtype, N, config, logits, filters, order, logprob + kept logprob, early finish, count list); about three thread
    # blocks per SM. efall_C8 is the count selection's early finish on a cluster (its gather reads the peers' boxes and lists)
    ("kpm_C4", torch.bfloat16, 32000, "T256_R1_V8_C4", False, "kpm", "joint", False, "mass", None),
    ("logits_kp_C8", torch.float32, 32000, "T256_R1_V4_C8", True, "kp", "top_k_first", True, "mass", None),
    ("f16_kp_cta", torch.float16, 4000, "T256_R1_V8", False, "kp", "joint", False, "mass", None),
    ("efall_C8", torch.float32, 32000, "T256_R1_V4_C8", True, "kp", "joint", False, "all", False),
)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("warm_stress")
@pytest.mark.parametrize("name,dtype,N,cfg,logits,flt,order,logprob,ef,cl", _STRESS, ids=[s[0] for s in _STRESS])
def test_warm_stress_shared_buffer_reuse(sampling_device, name, dtype, N, cfg, logits, flt, order, logprob, ef, cl):
    """Rule 11 rate bound: warm and shared-memory-poisoned launches of members that rewrite their histograms, lists, count
    box, tail slot and exchange buffers within a launch, every output byte compared with the cold launches."""
    import warm_stress
    from cudnn.sampling.batch_invariant import api, draw_support_kernel as K, schedule

    config = schedule.parse_config(cfg)
    sms = torch.cuda.get_device_properties(sampling_device).multi_processor_count
    M = max(1, (3 * sms) // config.cluster)
    gen = torch.Generator().manual_seed(17)
    x = (torch.randn(M, N, generator=gen) * 3.0) if logits else (torch.rand(M, N, generator=gen) ** 4)
    x = x.to(dtype).to(sampling_device)
    seeds = torch.randint(-(2**62), 2**62, (M,), generator=gen, dtype=torch.int64).to(sampling_device)
    offs = torch.randint(0, 2**40, (M,), generator=gen, dtype=torch.int64).to(sampling_device)
    k = torch.randint(1, 200, (M,), generator=gen, dtype=torch.int32).to(sampling_device) if "k" in flt else None
    p = (torch.rand(M, generator=gen) * 0.5 + 0.5).to(sampling_device) if "p" in flt else None
    m = (torch.rand(M, generator=gen) * 0.1).to(sampling_device) if "m" in flt else None
    _, c = api._temperature(None, M, (M,), sampling_device)
    kernel = K.get_compiled_kernel(
        api._DTYPE_STR[dtype],
        N,
        config,
        logits,
        _filters(flt, order),
        False,
        False,
        logprob,
        False,
        ef,
        logprob,
        False,
        cl,
        return_mass=True,
        device=sampling_device,
    )
    outputs = {
        "tokens": torch.empty(M, dtype=torch.int32, device=sampling_device),
        "mass": torch.empty(M, dtype=torch.float32, device=sampling_device),
    }
    if logprob:
        outputs["logp"] = torch.empty(M, dtype=torch.float32, device=sampling_device)
        outputs["kept_logp"] = torch.empty(M, dtype=torch.float32, device=sampling_device)

    def launch():
        kernel(
            x,
            seeds,
            offs,
            None,
            None,
            k,
            p,
            m,
            None,
            outputs["tokens"],
            None,
            outputs.get("logp"),
            outputs.get("kept_logp"),
            outputs["mass"],
            float(c),
            0,
            M,
            M,
            N,
            0,
        )

    launch()  # compile before the stress (and its watchdog-free launch blocks) start
    torch.cuda.synchronize(sampling_device)
    warm_stress.build_launchers(sampling_device)
    validation = warm_stress.stress_validation(sampling_device)
    case = warm_stress.StressCase(
        name=f"draw support {name} N={N} {cfg} {flt} {order} ef={ef!r} cl={cl}",
        launch=launch,
        outputs=outputs,
        thread_blocks=M * config.cluster,
        refills_per_launch=2,  # the histogram buffers: two passes on, and again in the next selection
    )
    warm_stress.assert_warm_stress(case, validation=validation)


# ---------------------------------------------------------------------------------------------------------------- placements
def _bits(t):
    return t.contiguous().view(torch.int32) if t.dtype == torch.float32 else t


@pytest.mark.L1
def test_count_early_finish_on_a_cluster_is_a_placement(sampling_device):
    """The count selection's early finish on a cluster (``early_finish="all"`` with ``count_list=False``: its gather reads
    the peers' count boxes and lists, so ``_end_count`` closes it with the cluster barrier) gives the default placement's
    bits on every output, the token, the kept mass and both log-probabilities: f32 logits at C8 with top-k and top-p (both
    orders) and with top-k alone, f16 probabilities (three passes) at C4 with top-k alone. Rows: random logits (the early
    finish runs) and two levels with 100 at the top (the remaining passes run)."""
    from cudnn.sampling.batch_invariant import draw_support_api, schedule

    gen = torch.Generator().manual_seed(23)
    M, N = 6, 32000
    for dtype, cfg, logits, kw in (
        (torch.float32, "T256_R1_V4_C8", True, dict(top_k=50, top_p=0.9, order="joint")),
        (torch.float32, "T256_R1_V4_C8", True, dict(top_k=50, top_p=0.9, order="top_k_first")),
        (torch.float32, "T256_R1_V4_C8", True, dict(top_k=50)),
        (torch.float16, "T256_R1_V8_C4", False, dict(top_k=40)),
    ):
        rows = torch.randn(M, N, generator=gen) * 3.0
        two = torch.zeros(2, N)
        two.scatter_(1, torch.rand(2, N, generator=gen).argsort(dim=-1)[:, :100], 6.0)
        rows[-2:] = two
        x = (rows if logits else torch.softmax(rows, dim=-1)).to(dtype).to(sampling_device)
        seeds = torch.randint(-(2**62), 2**62, (M,), generator=gen, dtype=torch.int64).to(sampling_device)
        offs = torch.randint(0, 2**40, (M,), generator=gen, dtype=torch.int64).to(sampling_device)
        extra = dict(return_logprob=True, return_kept_logprob=True) if logits else {}
        common = dict(from_logits=logits, config=schedule.parse_config(cfg), return_mass=True, **extra, **kw)
        ref = draw_support_api.draw_support(x, seeds, offs, **common)
        got = draw_support_api.draw_support(x, seeds, offs, early_finish="all", count_list=False, **common)
        assert ref.keys() == got.keys()
        for key in ref.keys():
            assert torch.equal(_bits(got[key]), _bits(ref[key])), (cfg, kw, key)


# ---------------------------------------------------------------------------------------------------------------- wide indices
@pytest.mark.L1
def test_gather_index_beyond_int32_reads_its_row(sampling_device):
    """A gather index of 2^31 or more into a source of more than 2^31 rows reads that row (the kernel keeps the gathered row
    64-bit): the one-element rows of weight 1 draw token 0, the rows of weight 0 draw nothing. Skips when the GPU cannot
    hold the 4.3 GB source."""
    try:
        x = torch.ones(2**31 + 8, 1, dtype=torch.bfloat16, device=sampling_device)
    except torch.OutOfMemoryError:
        pytest.skip("the source of 2^31 + 8 rows does not fit this GPU")
        return
    x[2**31 + 4 :] = 0
    idx = torch.tensor([3, 2**31 + 4, 2**31 + 2, 2**31 - 1], dtype=torch.int64, device=sampling_device)
    seeds = torch.tensor([11, 12, 13, 14], dtype=torch.int64, device=sampling_device)
    offsets = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=sampling_device)
    r = cudnn.ops.sampling.top_k_from_probs_forward(x, 1, batch_invariant=True, indices=idx, seed=seeds, offset=offsets, return_valid=True)
    samples, valid = r["samples"].tolist(), r["valid"].tolist()
    assert samples == [0, -1, 0, 0] and valid == [True, False, True, True], (samples, valid)
