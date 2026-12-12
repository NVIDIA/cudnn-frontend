# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The compute task stream of a megakernel, described once for all four (BF16 / MXFP8 x forward / backward).

Pure Python: the host, the tests and the compile-time half of the device decode (``_task_stream``) read it.

A stream is

- ``prefix``: sections that run once, before any minibatch (the shared expert's tasks);
- then the minibatches ("generations") in the stream's ``order``, each running the ``generation`` sections:
  a section can be present only in replayed generations (``replayed_only``: generation >= saved), can have
  ``count`` x the Wgrad segments scheduled in the generation (``per_segment``), and can carry two kinds whose
  tasks alternate (``paired``: task p is kind + (p & 1), local p >> 1 -- Gate and Up tile t next to each other);
- with no routed row (no minibatch) a stream with per-segment sections still has one generation holding only those
  sections, every expert one (empty) segment: the backward writes the zero dW of every expert itself;
- ``down_ahead``: (Down kind, Gate/Up kind) of the backward's one-macrobatch order, where Down(g + 1) runs
  ahead of Gate/Up(g) -- Down(0), then per g [Down(g + 1), Gate/Up(g)], the last block Gate/Up only -- when
  the stream has one macrobatch, no replay and no other routed section with tasks.

Section counts are runtime values, named by ``Section.count`` and looked up in the stream's counts.  A
stream's task index maps to (kind, generation, macrobatch, minibatch, local, segment base): ``generation`` is
the global minibatch (macrobatch x minibatches per macrobatch + minibatch), ``local`` the index inside the
section, ``segment base`` the generation's first Wgrad segment (per-segment sections; local = segment lane x
count + tile).  ``reference_tasks`` enumerates a stream; the device decode (``_task_stream.stream_decode``)
must produce the same list task by task, with a cursor that only moves forward.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Generation orders.  ASCENDING: minibatch 0, 1, ... (the backward).  LAST_MACRO_FIRST: the last macrobatch's
#: minibatches, then every earlier macrobatch's, macrobatches descending, minibatches ascending inside each (the
#: MXFP8 forward).  LAST_MACRO_FIRST_MINI_DESC: the same macrobatch order with the minibatches of a macrobatch
#: descending when there is more than one macrobatch (the BF16 forward, whose communication stream pairs the
#: pushes of (m, j) with the pulls of (m - 1, j); one macrobatch keeps the ascending order).
ASCENDING = "ascending"
LAST_MACRO_FIRST = "last_macro_first"
LAST_MACRO_FIRST_MINI_DESC = "last_macro_first_mini_desc"
ORDERS = (ASCENDING, LAST_MACRO_FIRST, LAST_MACRO_FIRST_MINI_DESC)


@dataclass(frozen=True)
class Section:
    kind: int
    count: str
    replayed_only: bool = False
    per_segment: bool = False
    paired: bool = False
    #: The expert-cursor slot of a section that looks experts up (``_task_stream`` cursor bank; -1: none).  Every
    #: section has its own slot, so the targets a slot sees only grow along a warp's tasks.
    cursor: int = -1


@dataclass(frozen=True)
class StreamSpec:
    prefix: tuple
    generation: tuple
    order: str = ASCENDING
    down_ahead: tuple = ()
    suffix: tuple = ()

    def __post_init__(self):
        assert self.order in ORDERS, self.order
        assert all(not (s.replayed_only or s.per_segment) for s in self.prefix + self.suffix)
        slots = [s.cursor for s in self.prefix + self.generation + self.suffix if s.cursor >= 0]
        assert len(set(slots)) == len(slots) and sorted(slots) == list(range(len(slots))), slots
        if self.down_ahead:
            kinds = [s.kind for s in self.generation]
            down, gate_up = self.down_ahead
            # Only routed sections between them; down_ahead_active requires their counts to be 0.
            between = self.generation[kinds.index(down) + 1 : kinds.index(gate_up)]
            assert kinds.index(down) < kinds.index(gate_up), "Down-ahead needs Down before Gate/Up"
            assert not any(s.replayed_only or s.per_segment for s in between)

    @property
    def cursor_slots(self) -> int:
        """Slots of the stream's expert-cursor bank."""
        return sum(s.cursor >= 0 for s in self.prefix + self.generation + self.suffix)

    @property
    def count_names(self) -> tuple:
        """The runtime counts the stream reads, in a fixed order (the device takes them as a tuple)."""
        names = []
        for section in self.prefix + self.generation + self.suffix:
            if section.count not in names:
                names.append(section.count)
        return tuple(names)


@dataclass(frozen=True)
class StreamShape:
    """The runtime shape of one launch's stream: section counts by name, the minibatches (generations), the
    minibatches per macrobatch, the saved minibatches (generations below it are not replayed), the experts
    (one macrobatch: every expert is one Wgrad segment) and, for per-segment sections, ``completed_segments``:
    the decoder metadata's prefix of Wgrad segments completed before each generation (length minibatches + 1)."""

    counts: dict
    minibatches: int
    minibatches_per_macrobatch: int
    saved: int
    experts: int = 0
    completed_segments: tuple = ()

    @property
    def num_macrobatches(self) -> int:
        return -(-self.minibatches // self.minibatches_per_macrobatch) if self.minibatches else 0

    @property
    def last_first(self) -> int:
        """The last macrobatch's first minibatch."""
        return max(self.minibatches - 1, 0) // self.minibatches_per_macrobatch * self.minibatches_per_macrobatch

    @property
    def last_minis(self) -> int:
        return self.minibatches - self.last_first


def segment_prefix(shape: StreamShape, generation: int) -> int:
    """Wgrad segments scheduled before generation ``generation``: every segment in the generation where it completes
    (the decoder metadata's prefix); one macrobatch without replay reads no metadata -- every expert is one segment,
    all after the last minibatch (with no routed row in generation 0)."""
    if shape.last_first == 0 and shape.saved >= shape.minibatches:
        return shape.experts if generation >= max(shape.minibatches, 1) else 0
    return shape.completed_segments[min(generation, shape.minibatches)]


def generation_at(spec: StreamSpec, shape: StreamShape, position: int) -> tuple:
    """(macrobatch, minibatch) of the ``position``-th generation in the stream's order."""
    mpm = shape.minibatches_per_macrobatch
    if spec.order == ASCENDING:
        return position // mpm, position % mpm
    macros, last_minis = shape.num_macrobatches, shape.last_minis
    if position < last_minis:
        mini = position
        if spec.order == LAST_MACRO_FIRST_MINI_DESC and macros > 1:
            mini = last_minis - 1 - position
        return macros - 1, mini
    index = position - last_minis
    macro = macros - 2 - index // mpm
    mini = index % mpm
    if spec.order == LAST_MACRO_FIRST_MINI_DESC:
        mini = mpm - 1 - mini
    return macro, mini


def _section_count(section: Section, shape: StreamShape, generation: int, segments: int) -> int:
    if section.replayed_only and generation < shape.saved:
        return 0
    if not section.per_segment and generation >= shape.minibatches:
        return 0  # the Wgrad-only generation of a stream without routed rows
    count = shape.counts[section.count]
    return count * segments if section.per_segment else count


def down_ahead_active(spec: StreamSpec, shape: StreamShape) -> bool:
    if not spec.down_ahead or shape.last_first != 0 or shape.saved < shape.minibatches:
        return False
    down, gate_up = spec.down_ahead
    return all(shape.counts[s.count] == 0 for s in spec.generation if s.kind not in (down, gate_up) and not s.per_segment and not s.replayed_only)


def reference_tasks(spec: StreamSpec, shape: StreamShape) -> list:
    """Every task of the stream in order: (kind, generation, macrobatch, minibatch, local, segment base)."""
    tasks = []
    for section in spec.prefix:
        for local in range(shape.counts[section.count]):
            tasks.append(_task(section, local, 0, 0, 0, 0))
    mpm = shape.minibatches_per_macrobatch
    ahead = down_ahead_active(spec, shape)
    has_segments = any(s.per_segment for s in spec.generation)
    for position in range(max(shape.minibatches, 1) if has_segments else shape.minibatches):
        macro, mini = generation_at(spec, shape, position)
        generation = macro * mpm + mini
        first = segments = 0
        if any(s.per_segment for s in spec.generation):
            first = segment_prefix(shape, generation)
            segments = segment_prefix(shape, generation + 1) - first
        block = []
        for section in spec.generation:
            for local in range(_section_count(section, shape, generation, segments)):
                block.append(_task(section, local, generation, macro, mini, first if section.per_segment else 0))
        tasks.extend(block)
    if ahead:
        tasks = _apply_down_ahead(spec, shape, tasks)
    for section in spec.suffix:
        for local in range(shape.counts[section.count]):
            tasks.append(_task(section, local, 0, 0, 0, 0))
    return tasks


def _task(section: Section, local: int, generation: int, macro: int, mini: int, segment_base: int) -> tuple:
    kind = section.kind
    if section.paired:
        kind, local = kind + (local & 1), local >> 1
    return kind, generation, macro, mini, local, segment_base


def _apply_down_ahead(spec: StreamSpec, shape: StreamShape, tasks: list) -> list:
    """Reorder the routed Down / Gate-Up tasks as Down(0), then per g [Down(g + 1), Gate/Up(g)]."""
    down, gate_up = spec.down_ahead
    routed = [t for t in tasks if t[0] in (down, gate_up)]
    other = [t for t in tasks if t[0] not in (down, gate_up)]
    by_generation = {}
    for t in routed:
        by_generation.setdefault((t[0], t[1]), []).append(t)
    order = list(by_generation.get((down, 0), []))
    for g in range(shape.minibatches):
        order += by_generation.get((down, g + 1), [])
        order += by_generation.get((gate_up, g), [])
    # The routed tasks keep their positions in the stream (the reordering is within the routed blocks).
    out, it = [], iter(order)
    for t in tasks:
        out.append(next(it) if t[0] in (down, gate_up) else t)
    assert len(other) + len(order) == len(tasks)
    return out


def total_tasks(spec: StreamSpec, shape: StreamShape) -> int:
    return len(reference_tasks(spec, shape))
