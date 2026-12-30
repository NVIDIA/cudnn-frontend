# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Who serves each block of a model: provider rows as data, the plan that resolves them before anything is loaded, and the
served-by table a sample prints before it runs.

A model family declares, per block, an ordered list of :class:`ProviderRow`.  :func:`plan` picks, for every block, the FIRST row
whose GPU classes, sequence range, tokens-per-sequence range and stack contain the run -- and, for a row that names the layer
widths its entry serves (``widths``), whose widths are the model's -- builds its :class:`Block` and asks it whether it serves
the run.  Nothing is chosen at run time and nothing falls back on failure:

* ``NotImplementedError`` from a selection or from ``Block.check_support`` means "not served here": the sample prints
  ``[NN] SKIP <sentence>`` and exits 0;
* :class:`MissingPackage`, a ``NotImplementedError`` of its own kind, means that a package the stack calls is not
  installed: nothing takes the place of the stack, so a sample stops there with ``[NN] ERROR`` and exit code 1;
* ``ValueError`` means the caller violated a contract (an unknown stack, a provider key that is not a declared row).

The stack is explicit (``"fe-cublas"``, ``"native"``, ``"fe-entries"``, ``"reference"``): a row outside the requested stack is
never selected, whatever is installed.  ``--provider BLOCK=KEY`` selects one declared row of a block for an A/B; the plan
keeps which blocks were selected that way (``Plan.overridden``).

A row also says in which FORM its entry is called (``form``: the fields of the entry's form the row fixes, which the adapter
passes on and the kernel check compares with the entry's own answer), and a block declares the kernels it launches as census
entries (``Block.kernels``, :mod:`model_samples.census`).  An entry that a step calls in several forms has them in its row
too (``sites``: per call site of the family's wiring the further fields of the form there; ``ProviderRow.site_form``): which
form serves which call is data of the table, never a choice of the adapter.  A row may also serve some call sites of its
block only: it names every other site without fields, which hands the calls there on to the next row of the stack that
serves the run.  The plan then holds, under the block's name, one part per call site (:class:`BySite`): the row and the
block that serve the calls there.  ``Plan.at`` gives the part of a call and ``Plan.parts`` every part of a plan; a block
that one row serves is one part.

This module imports nothing beyond the standard library: a plan on stated device facts (:class:`DeviceFacts`) needs no GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple, Union

from .census import Kernel

GIB = 1024**3


class MissingPackage(NotImplementedError):
    """A package that a block of the plan calls is not installed (``package``: its distribution's name).  Its sentence names
    the package and the command that installs it.  It is a ``NotImplementedError``, so whoever plans without running
    reads it as any decline of the installation; a sample that was asked to run the stack stops on it -- before
    anything is loaded, with the sentence and a non-zero exit code -- because no other stack takes that stack's place."""

    def __init__(self, sentence: str, package: str):
        super().__init__(sentence)
        self.package = package


@dataclass(frozen=True)
class ProviderRow:
    """One row of a provider table (data in ``<family>/configs.py``)."""

    classes: Tuple[str, ...]  # ("cc10.0", "cc10.3") | ("cc10.x", "cc12.x") | ("any",)
    sequences: Tuple[int, Optional[int]]  # the selection key is (GPU class, sequences, tokens per sequence):
    tokens: Tuple[int, Optional[int]]  # some entries have a two-dimensional limit
    key: str  # "fe.gdn_decode_fused" | "cublas.bf16_dequantized" | ...: one of the closed list in providers.KEYS
    stack: Union[str, Tuple[str, ...]]  # "fe-cublas" | "native" | "fe-entries" | "reference" | "selectable" (only through --provider), or several
    serves: str  # what the entry admits, in rows
    measured: Tuple[str, ...] = ()  # where a published record of the entry exists (GPU class, rows); the table prints "none" otherwise
    fallback: str = ""  # non-empty for a reference chain or a dequantised copy: the reason printed in the table
    band: str = "same"  # the tie-out band against the reference block (tie_out.BANDS); never widened in place
    batch_invariant: Tuple[str, ...] = ()  # GPU classes on which "a sequence alone = the sequence in a batch" is a gate
    ci: bool = True  # False for a row that no test of this repository runs: the table prints "unverified in CI"
    form: Tuple[Tuple[str, object], ...] = ()  # what the adapter passes to the entry: (field of the entry's form, value) pairs
    rows: Tuple[int, Optional[int]] = (1, None)  # a third selection range: rows = sequences x tokens per sequence
    # an entry that is called in several forms: (call site of the model's wiring, the further fields of the entry's form there).
    # ``None`` in place of the fields: the row serves no call at that site and hands it on to the next row that serves the run
    sites: Tuple[Tuple[str, Optional[Tuple[Tuple[str, object], ...]]], ...] = ()
    # the layer widths the row's entry serves, where it serves some only: (field of the model's geometry, value) pairs -- a
    # whole number, or the tuple of whole numbers such a field holds (the sections of a rotary width) -- or, for a width
    # that is the model's own and no layer's, the model's attribute of that name (``width_of``).  A model that differs in
    # one of them is not this row's, and the next row of the block is asked
    widths: Tuple[Tuple[str, Union[int, Tuple[int, ...]]], ...] = ()
    # the call sites whose weight the row's entry multiplies on with ONE scale, where the load merges that weight from
    # several stored tensors: under a merge rule that keeps a scale per weight row the weight is not this entry's operand,
    # the load is not this row's, and the next row of the block is asked (``serves_merge``)
    one_scale: Tuple[str, ...] = ()
    # True for an INTERIM row: a kernel row that stands in at row counts its entry states no measurement for, until a
    # kernel written for those rows takes its place in the table.  A plan, the checks and the kernel check take it as
    # the kernel row it is; a time of a run that has a block on it is no figure of record (``loop.pass_interim``)
    interim: bool = False

    @property
    def stacks(self) -> Tuple[str, ...]:
        return (self.stack,) if isinstance(self.stack, str) else tuple(self.stack)

    def serves_class(self, cc: Tuple[int, int]) -> bool:
        return any(c == "any" or c == f"cc{cc[0]}.{cc[1]}" or c == f"cc{cc[0]}.x" for c in self.classes)

    def site_form(self, site: str = "") -> Tuple[Tuple[str, object], ...]:
        """The form the row's entry is called in at ``site`` (a call site as the family's wiring names it, ``model.sites()``):
        the row's ``form`` and, for a row that names its sites, the fields of that site behind it.  ``ValueError`` for a site
        such a row does not name -- the wiring calls the block where the table says nothing -- and for a site it hands on
        to the next row (``passed``): the form of a call there is that row's."""
        if not self.sites:
            return tuple(self.form)
        named = dict(self.sites)
        if site not in named:
            raise ValueError(f"provider row {self.key}: no form for the call site {site!r}; the row names {', '.join(name for name, _ in self.sites)}")
        if named[site] is None:
            raise ValueError(f"provider row {self.key}: it hands the call site {site!r} on to the next row of its block and has no form there")
        return (*self.form, *named[site])

    @property
    def served(self) -> Tuple[str, ...]:
        """The call sites the row names and serves, in its order."""
        return tuple(site for site, fields in self.sites if fields is not None)

    @property
    def passed(self) -> Tuple[str, ...]:
        """The call sites the row names and hands on: the calls there are served by the next row of the stack that serves
        the run (``plan`` resolves it; the plan's block is then a :class:`BySite`)."""
        return tuple(site for site, fields in self.sites if fields is None)

    def serves_run(self, sequences: int, tokens: int) -> bool:
        return _inside(self.sequences, sequences) and _inside(self.tokens, tokens) and _inside(self.rows, sequences * tokens)

    def serves_model(self, model) -> bool:
        """Whether the row serves ``model``: a row that names widths (``widths``) serves a model that has every one of them
        (:func:`width_of`) -- so not a plan without a model -- and a row that names none serves any."""
        return all(width_of(model, name) == value for name, value in self.widths)

    def serves_merge(self, model, merge_rule: str = "largest_scale") -> bool:
        """Whether the row serves a load made with ``merge_rule``: a row that names call sites whose merged weight its entry
        multiplies on with one scale (``one_scale``) does not where the rule keeps one scale per row of such a weight.
        Which weights a rule does that to is the family's to say, per call site (``scale_per_row``); a model that does
        not say is asked for the default rule, which merges every weight at one scale."""
        if not self.one_scale or merge_rule == "largest_scale":
            return True
        per_row = getattr(model, "scale_per_row", None)
        return callable(per_row) and not any(per_row(site, merge_rule) for site in self.one_scale)

    def merge_text(self, merge_rule: str) -> str:
        """Why the row does not serve a load made with ``merge_rule``: the sentence of a decline and of a plan's table."""
        return f"{entry_name(self.key)} takes one scale per weight; the merge rule {merge_rule!r} keeps one per weight row"

    def widths_text(self, model=None) -> str:
        """The widths the row names, ``hidden 5120``; with ``model``, what that model has in the ones that differ."""
        if model is None:
            return ", ".join(f"{name} {value}" for name, value in self.widths)
        has = {name: width_of(model, name) for name, _ in self.widths}
        return ", ".join(f"{name} {'none' if has[name] is None else has[name]}" for name, value in self.widths if has[name] != value)

    def classes_text(self) -> str:
        if "any" in self.classes:
            return "any compute capability"
        return "compute capability " + " or ".join(c[2:] for c in self.classes)


def width_of(model, name: str):
    """The width ``name`` of ``model`` as a row's ``widths`` names it: the field of the model's geometry, or -- for a width
    that is the model's own and no layer's, like the ids a drafter's head is cut to -- the model's attribute of that name;
    ``None`` where the model has neither (and for a plan without a model)."""
    value = getattr(getattr(model, "geometry", None), name, None)
    return getattr(model, name, None) if value is None else value


def _inside(bounds: Tuple[int, Optional[int]], value: int) -> bool:
    return bounds[0] <= value and (bounds[1] is None or value <= bounds[1])


@dataclass(frozen=True)
class DeviceFacts:
    """What a plan needs to know about the GPU.  ``DeviceFacts.probe`` reads a real device; a host-only plan states them."""

    cc: Tuple[int, int]
    name: str = "stated device"
    sm_count: int = 0
    total_bytes: int = 0
    free_bytes: int = 0

    @classmethod
    def probe(cls, device) -> "DeviceFacts":
        import torch

        if not torch.cuda.is_available():
            raise NotImplementedError("needs a CUDA GPU")
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        return cls(tuple(torch.cuda.get_device_capability(index)), props.name, int(props.multi_processor_count), int(total), int(free))

    @property
    def class_text(self) -> str:
        return f"cc {self.cc[0]}.{self.cc[1]}"


class Block(Protocol):
    """One block of a model as a provider serves it.  ``__call__`` takes the block's operands (per block kind: see the family's
    ``model.py``) and launches on the current stream: no host read, no synchronisation."""

    row: ProviderRow
    entry: str  # what is called, as printed in the table
    provider: str  # "cuDNN FE" | "cuBLAS" | "PyTorch" | ...
    kernels: Tuple[Kernel, ...]  # the block's census entries: the kernels a call launches, or the families of a fallback row
    per_row: Tuple[int, ...]  # the operands that have one leading row per sequence
    state_args: Tuple[int, ...]  # the operands the call updates in place
    captures: bool  # whether a recorded launch sequence can hold a call of the block (``Plan.recordable``)

    def check_support(self, sequences: int, tokens: int) -> None:
        """Raise the provider's typed decline when it does not serve this run; return otherwise.  Allocates nothing on the
        GPU: the memory sentence of the plan comes after it."""

    def first_use(self, sequences: int, tokens: int) -> None:
        """What the block builds on the GPU before the load so that a decline still comes with the plan (an adapter to an
        entry builds the entry's kernel on scratch operands of the run's row count).  Made after the memory sentence held
        (``Plan.first_use``), so a run that does not fit allocates nothing.  Raises as ``check_support`` does."""

    def compile(self, sequences: int, tokens: int) -> None:
        """Build everything the run needs before its first step."""

    def reserve_bytes(self) -> int:
        """Device bytes the provider takes outside PyTorch's pool, for the memory sentence of the plan."""

    def first_launch(self) -> dict:
        """What the first launch of each compiled form took, measured at load."""

    def serving(self) -> Tuple[str, tuple]:
        """``(entry instance, form)`` of what served the block's last call: the line a traced step writes into its call log
        after the call.  The form is read from the object that was called -- the fields of the row's form as that entry
        instance states them -- and never copied from the row; a block without an entry has no instance and passed nothing."""

    def launch_facts(self, rows: int, site: str = ""):
        """What the block's entry states about its launch at ``rows`` (``census.Facts``: the symbols of its compiled kernels, its
        form, its launch shape), or ``None`` for a block without such an entry.  ``site`` names the call site for a row whose
        entry is called in several forms (``ProviderRow.sites``): each form is an entry instance of its own.  ``ValueError`` /
        ``NotImplementedError`` when the entry declines to state them for a row count the row claims."""

    def recording_only(self, rows: int, site: str = "") -> tuple:
        """The launches a recording of a step at ``rows`` holds for this block beside its kernels, which the same step launched
        from Python does not have (``census.RecordingOnly``): what the block's entry initialises per recording.  The
        recorded step is held to exactly these (``census.recorded_launches``, ``census.recorded_step``)."""

    def __call__(self, *operands):
        """Launch the block on the current stream."""


def scoped(block: str, site: str = "") -> str:
    """How the calls of a block at one call site are named where they are told apart from its other calls -- a line of a
    table, a sentence of a check, a weight a load is asked to keep: ``<block> at <call site>``; the block's own name for
    all of its calls."""
    return f"{block} at {site}" if site else block


def call_site(operands: Sequence) -> str:
    """The call site of a block call: a family's step hands it over as the call's last operand, a name of its wiring
    (``model.sites()``); ``""`` for a call of a block that is called in one form everywhere."""
    return operands[-1] if operands and isinstance(operands[-1], str) else ""


class BySite:
    """What a plan holds for a block whose calls several provider rows serve, by call site: ``parts`` is ``(call site, row,
    block)`` for every site the block's first row names, in that row's order -- the sites it serves with its own block,
    and each site it hands on with the next row that serves the run and that row's block.

    A call goes to the block of its site (the family's step hands the site over as the last operand), and what a plan asks
    of a block as a whole -- whether it serves the run, its first use, what it compiles and reserves -- is asked of every
    part.  What differs between the parts is never read from this object: the row, the entry, the kernels of a call and
    the form of the weight it reads are those of the call's part (``of``; ``Plan.at``, ``Plan.parts``)."""

    stored_weights = False  # asked of the parts: each reads its weight in its own form
    stored_layout = None
    cache_page = None  # asked of the parts too: the session collects the page of the attention cache over every part of its plans
    attended_tables = False  # ... and whether a part reads the page table and the lengths of that cache
    captures = False  # asked of the parts too: whether a recorded launch sequence can hold a call is each part's answer
    batch_note = ""

    def __init__(self, name: str, parts: Sequence[tuple]):
        self.name, self.parts = name, tuple(parts)
        if not self.parts:
            raise ValueError(f"block {name}: no call site to serve")
        distinct = list({id(block): block for _, _, block in self.parts}.values())
        first = distinct[0]
        if any((tuple(block.per_row), tuple(block.state_args)) != (tuple(first.per_row), tuple(first.state_args)) for block in distinct):
            raise ValueError(f"the provider table is wrong: the rows that serve the call sites of {name} do not take the same operands")
        self._blocks = distinct
        self._last = None  # the part that served the last call
        self.row = self.parts[0][1]
        self.entry = " | ".join(dict.fromkeys(block.entry for block in distinct))
        self.provider = " | ".join(dict.fromkeys(block.provider for block in distinct))
        self.kernels = tuple(dict.fromkeys(kernel for block in distinct for kernel in block.kernels))
        self.per_row, self.state_args = tuple(first.per_row), tuple(first.state_args)
        self.compiles = any(getattr(block, "compiles", False) for block in distinct)

    def of(self, site: str) -> tuple:
        """``(row, block)`` of the calls at ``site``.  ``ValueError`` for a site no part names: the wiring calls the block
        where the table says nothing."""
        for name, row, block in self.parts:
            if name == site:
                return row, block
        raise ValueError(f"block {self.name}: no provider row for the call site {site!r}; its rows name {', '.join(name for name, _, _ in self.parts)}")

    def check_support(self, sequences: int, tokens: int) -> None:
        for block in self._blocks:
            block.check_support(sequences, tokens)

    def first_use(self, sequences: int, tokens: int) -> None:
        for block in self._blocks:
            block.first_use(sequences, tokens)

    def compile(self, sequences: int, tokens: int) -> None:
        for block in self._blocks:
            if getattr(block, "compiles", False):
                block.compile(sequences, tokens)

    def reserve_bytes(self) -> int:
        return sum(block.reserve_bytes() for block in self._blocks)

    def first_launch(self) -> dict:
        return {rows: taken for block in self._blocks for rows, taken in block.first_launch().items()}

    def serving(self) -> tuple:
        """What served the last call: the answer of the part that call went to (nothing before the first call)."""
        return ("", ()) if self._last is None else self._last.serving()

    def launch_facts(self, rows: int, site: str = ""):
        return self.of(site)[1].launch_facts(rows, site)

    def compared(self, out):
        return out if self._last is None else self._last.compared(out)

    def __call__(self, *operands):
        self._last = self.of(call_site(operands))[1]
        return self._last(*operands)


@dataclass(frozen=True)
class Regime:
    """One row of a family's regime table: for these GPU classes and sequence counts, what bounds a step."""

    classes: Tuple[str, ...]
    sequences: Tuple[int, Optional[int]]
    name: str  # "launch-bound" | "byte-bound"
    note: str

    def serves(self, cc: Tuple[int, int], sequences: int) -> bool:
        return ProviderRow(self.classes, self.sequences, (1, None), "", "", "").serves_class(cc) and _inside(self.sequences, sequences)


class Plan(dict):
    """Block name -> :class:`Block`, with what was decided: the selected rows, the device facts and the run."""

    def __init__(self, blocks, rows, calls, facts, sequences, tokens, stack, regime, source, overridden=(), declined=None, block_tokens=None):
        super().__init__(blocks)
        self.rows: Dict[str, ProviderRow] = rows
        self.calls: Mapping[str, str] = calls
        self.facts: DeviceFacts = facts
        self.sequences, self.tokens, self.stack = sequences, tokens, stack
        #: the blocks the model calls with another count of tokens per sequence than the plan's, with that count (the head
        #: of a prompt pass: one row per sequence); empty for a plan whose every block is called at the plan's own
        self.block_tokens: Dict[str, int] = dict(block_tokens or {})
        self.regime: Optional[Regime] = regime
        self.source = source
        self.overridden: Tuple[str, ...] = tuple(overridden)  # the blocks whose row ``--provider`` selected: not the stack's own choice
        #: block -> why the row the stack has for this run does not serve the load, where the next row serves the block
        #: for that reason (``ProviderRow.merge_text``): the table prints it in the row that serves
        self.declined: Dict[str, str] = dict(declined or {})
        self.first_used = False  # whether the blocks have made their first use on the GPU (``first_use``)

    def first_use(self) -> None:
        """The first use every block makes of its entry on the GPU (``Block.first_use``), once per plan.  It is the one step
        of a plan that allocates on the GPU, so it is a step of its own: ``plan`` resolves the table and builds nothing, the
        memory sentence (``memory``) says whether the run fits, and only a run that fits comes here -- before anything is
        loaded.  Raises as ``plan`` does: ``NotImplementedError`` (a SKIP) where the installation does not serve an entry,
        ``ValueError`` where an entry declines what its adapter built."""
        if not self.first_used:
            for name, block in self.items():
                block.first_use(self.sequences, self.tokens_of(name))
            self.first_used = True

    def make_scale_elements(self, scales: Callable[[str, str], Sequence[tuple]]) -> None:
        """Before the first call of a block of this plan: every part whose block binds a static scale as an element on the
        device (``scale_elements``) is handed the scales of its calls and makes their elements
        (``make_scale_elements``).  ``scales(block, call site)``: for every call of that block at that site, the static
        scales of the call -- the Python numbers the load fixed (a family's ``static_scales`` on the weights of the
        session).  Whoever holds the plan and the weights calls this where no block is being called: a session at its
        load, for every plan it has by then, and for a plan it resolves behind the load where it resolves it.  A
        plan without such a block asks for nothing, and a second hand-over of a scale makes nothing."""
        for _, name, site, row, block in self.parts():
            if getattr(block, "scale_elements", False):
                sites = (site,) if site else (row.served if row.sites else ("",))
                block.make_scale_elements(name, [call for each in sites for call in scales(name, each)])

    def tokens_of(self, name: str) -> int:
        """The tokens per sequence block ``name`` is called with: the plan's, unless the model said otherwise when the plan
        was resolved (``block_tokens``).  Its row was selected, its entry asked and its first use made at that count."""
        return self.block_tokens.get(name, self.tokens)

    def at(self, name: str, site: str = "") -> Tuple[ProviderRow, "Block"]:
        """``(row, block)`` of what serves the call of block ``name`` at the call site ``site``: the block's row and block,
        or -- for a block whose calls several rows serve by call site (:class:`BySite`) -- the row and the block of that
        site.  ``ValueError`` for a site such a block has no part for."""
        block = self[name]
        of = getattr(block, "of", None)
        return (self.rows[name], block) if of is None else of(site)

    def parts(self) -> list:
        """Everything that serves this plan, in table order, as ``(label, block name, call site, row, block)``: one part per
        block (label = the block's name, call site ``""``), and one per call site for a block whose calls several rows
        serve (label ``<block> at <call site>``, :func:`scoped`)."""
        found = []
        for name, block in self.items():
            split = getattr(block, "parts", None)
            if split is None:
                found.append((name, name, "", self.rows[name], block))
            else:
                found += [(scoped(name, site), name, site, row, part) for site, row, part in split]
        return found

    def provider_parts(self) -> list:
        """The labels of the parts of this plan a provider's kernel serves, in table order: every part that is neither on a
        fallback row -- a reference chain, a multiply over a copy -- nor a call of PyTorch's own, like the lookup."""
        return [label for label, _, _, row, block in self.parts() if not row.fallback and block.provider != "PyTorch"]

    def recordable(self) -> str:
        """Whether a step of this plan can be recorded once as a launch sequence and replayed for every token: ``""`` where
        every part of it says it can (``Block.captures``), else why not, in one sentence that names the first part, in
        table order, that cannot -- with the reason of its row where the row is a fallback.  Decided from the adapters'
        data alone: before anything is built, loaded or launched."""
        for label, _, _, row, block in self.parts():
            if not getattr(block, "captures", False):
                if row.fallback:
                    return f"{label} is on a fallback row of this stack ({row.fallback}), which a recorded launch sequence cannot hold"
                return f"{label} is served by {block.entry}, which a recorded launch sequence cannot hold"
        return ""

    def announcements(self) -> list:
        """What the first use of this plan will do beyond building an entry's kernel, one sentence per kind
        (``Block.first_use_note``; a library that builds kernels of its own with the installed compiler), in table order.  A
        sample prints them before it makes that first use (``first_use``): a first build prints nothing while it runs."""
        return list(dict.fromkeys(note for _, _, _, _, block in self.parts() if (note := getattr(block, "first_use_note", ""))))

    def __eq__(self, other):
        """Two plans are equal when they hold the same blocks and the same decisions.  Against a plain mapping the comparison is
        the mapping's own (the blocks alone)."""
        if not isinstance(other, Plan):
            return NotImplemented
        mine = (self.rows, self.calls, self.facts, self.sequences, self.tokens, self.stack, self.regime, self.source, self.overridden, self.declined)
        theirs = (other.rows, other.calls, other.facts, other.sequences, other.tokens, other.stack, other.regime, other.source, other.overridden)
        theirs += (other.declined,)
        return dict.__eq__(self, other) and mine == theirs

    __hash__ = None  # a mapping with decisions attached: unhashable, like the dict it extends

    def by_provider(self) -> str:
        """The "by provider" line: block kinds per provider; a row with a ``fallback`` reason counts as a fallback."""
        kinds: Dict[str, set] = {}
        for _, name, _, row, block in self.parts():
            group = block.provider if not row.fallback else ("cuBLAS over copies" if "cuBLAS" in block.provider else "PyTorch chains")
            kinds.setdefault(group, set()).add(name.rsplit(".in", 1)[0].rsplit(".out", 1)[0] if name.startswith("projection.") else name)
        count = {group: len(members) for group, members in kinds.items()}
        fallbacks = {g: n for g, n in count.items() if g in ("cuBLAS over copies", "PyTorch chains")}
        parts = [f"{g} {n}" for g, n in count.items() if g not in fallbacks and g != "PyTorch"]
        if fallbacks:
            parts.append(
                f"fallbacks {sum(fallbacks.values())} ("
                + ", ".join(f"{g} {fallbacks[g]}" for g in ("cuBLAS over copies", "PyTorch chains") if g in fallbacks)
                + ")"
            )
        if "PyTorch" in count:
            parts.append(f"PyTorch {count['PyTorch']}")
        unverified = sum(not row.ci for _, _, _, row, _ in self.parts())
        if unverified:
            parts.append(f"unverified in CI: {unverified}")
        return "by provider: " + " | ".join(parts)

    def table(self) -> str:
        """The served-by table: decided before the load, printed before every run."""
        head = ("block", "calls", "provider", "entry", "serves", "published record")  # of the entry: not a measurement of this run or GPU
        lines = [head]
        for label, name, _, row, block in self.parts():
            if row.fallback:
                measured = f"fallback: {row.fallback}"
            else:
                measured = "; ".join(row.measured) if row.measured else "none"
            if name in self.declined:  # the row above this one was passed over: why, in the row that serves instead
                measured += f" ({self.declined[name]})"
            if not row.ci:
                measured += "; unverified in CI"
            lines.append((label, self.calls.get(label, ""), block.provider, block.entry, row.serves, measured))
        widths = [max(len(line[i]) for line in lines) for i in range(len(head))]
        run = f"stack {self.stack}, {self.sequences} sequence{'s' if self.sequences > 1 else ''}{self.tokens_text()}, {self.facts.class_text}"
        text = [f"served by (decided before the load from {self.source}; {run})"]
        text += ["  " + "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in lines]
        text.append("  " + self.by_provider())
        if self.regime is not None:
            text.append(f"  declared regime: {self.regime.name} ({self.regime.note})")
        return "\n".join(text)

    def tokens_text(self) -> str:
        """`` x 6 tokens per sequence`` for a plan of a step that feeds several; nothing for a plan of the decode step."""
        return f" x {self.tokens} tokens per sequence" if self.tokens > 1 else ""

    def reserve_bytes(self) -> int:
        return sum(block.reserve_bytes() for block in self.values())

    def memory(self, need_bytes: int, what: str = "", checks_bytes: int = 0, rows_bytes: int = 0, beyond: str = "") -> str:
        """The memory sentence, in GiB (2^30 bytes); ``what`` names what the need covers when that is more than this plan's
        run.  Two parts of ``need_bytes`` are the checks' own, and the sentence states their sum, in GiB to two places,
        and names each that is not zero bytes: ``checks_bytes``, the bf16 copy their reference makes, one at a time, of
        a weight the run keeps on its stored format alone (a copy of one weight is a fraction of a GiB), and
        ``rows_bytes``, what they hold for the sequences ``beyond`` names (``the 84 sequences beyond the first``).
        Raises ``NotImplementedError`` (a SKIP that names what to do) when the GPU has too little free, and says so
        when the need exceeds what the GPU has in total: freeing memory cannot help there."""
        need = need_bytes + self.reserve_bytes()
        free, total = self.facts.free_bytes, self.facts.total_bytes
        parts = ["the reference's bf16 copy of one weight at a time, where the run keeps none"] if checks_bytes else []
        parts += [f"what they hold for {beyond}"] if rows_bytes else []
        if parts:
            what += f", {(checks_bytes + rows_bytes) / GIB:.2f} GiB of it for the checks ({', and '.join(parts)})"
        if total and need > total:
            raise NotImplementedError(
                f"stack {self.stack} needs about {need / GIB:.1f} GiB on this GPU{what}; this GPU has {total / GIB:.1f} GiB in total: "
                "the run does not fit on it (CUDA_VISIBLE_DEVICES selects another GPU)"
            )
        if need > free:
            raise NotImplementedError(
                f"stack {self.stack} needs about {need / GIB:.1f} GiB on this GPU{what}; {free / GIB:.1f} GiB are free: "
                "free memory on this GPU, or select another one with CUDA_VISIBLE_DEVICES"
            )
        return f"this stack needs about {need / GIB:.1f} GiB on this GPU{what}; {free / GIB:.1f} GiB are free"


def parse_overrides(pairs: Sequence[str]) -> Dict[str, str]:
    """``["BLOCK=KEY", ...]`` of ``--provider`` as a dict; a malformed pair is a ``ValueError``."""
    out = {}
    for pair in pairs:
        block, sep, key = pair.partition("=")
        if not sep or not block or not key:
            raise ValueError(f"--provider takes BLOCK=KEY; got {pair!r}")
        out[block] = key
    return out


def select_row(
    block: str,
    rows: Sequence[ProviderRow],
    facts: DeviceFacts,
    sequences: int,
    tokens: int,
    stack: str,
    key: Optional[str] = None,
    model=None,
    merge_rule: str = "largest_scale",
) -> ProviderRow:
    """The row that serves ``block`` in this run: the first match of the stack's rows, or of the rows with ``key``.  A row
    that names layer widths matches the ``model`` that has them, and a row that names weights it multiplies on with one
    scale matches a load whose ``merge_rule`` gives them one (``ProviderRow.serves_merge``).

    A key is by stack only between rows that name the same call.  Where the first match of a key is a row of another
    stack and the run's own stack has a row that is that row in every field but its stacks and its printed reason,
    the stack's row is taken: the call is the same, and the reason printed is the one of the stack that runs.  A row
    of the run's stack that differs in anything else -- the form of the entry, a range -- is another call and is not
    taken: the first declared row of the key still wins there."""
    if key is not None:
        candidates = [r for r in rows if r.key == key]
        if not candidates:
            raise ValueError(f"--provider {block}={key}: not a declared row of this block; declared: {', '.join(sorted({r.key for r in rows}))}")
    else:
        candidates = [r for r in rows if stack in r.stacks]
        if not candidates:
            raise NotImplementedError(f"block {block} has no provider row in stack {stack}")
    for row in candidates:
        if row.serves_class(facts.cc) and row.serves_model(model) and row.serves_merge(model, merge_rule) and row.serves_run(sequences, tokens):
            if key is not None and stack not in row.stacks:  # the same call on a row of the run's own stack: that row
                return next((own for own in candidates if stack in own.stacks and replace(own, stack=row.stack, fallback=row.fallback) == row), row)
            return row
    first = candidates[0]
    if tokens > 1:  # a step of several tokens per sequence: a decline is named by the block's rows for such a step, where it has some
        first = next((r for r in candidates if r.tokens[0] > 1), first)
    of_class = [r for r in candidates if r.serves_class(facts.cc)]
    if not of_class:
        raise NotImplementedError(f"{entry_name(first.key)} serves {first.classes_text()}; this device is {facts.cc[0]}.{facts.cc[1]}")
    if not any(r.serves_model(model) for r in of_class):
        narrow = of_class[0]
        has = f"this model has {narrow.widths_text(model)}" if model is not None else "this plan names no model"
        raise NotImplementedError(f"{entry_name(narrow.key)} serves {narrow.widths_text()}; {has}")
    of_class = [r for r in of_class if r.serves_model(model)]
    if not any(r.serves_merge(model, merge_rule) for r in of_class):
        raise NotImplementedError(
            f'{of_class[0].merge_text(merge_rule)}: load with the merge rule "largest_scale", or select another declared row of the block with --provider'
        )
    if tokens > 1:  # ... by the row of the run's tokens count, else by the last of them
        several = [r for r in of_class if r.serves_merge(model, merge_rule) and r.tokens[0] > 1]
        first = next((r for r in several if _inside(r.tokens, tokens)), several[-1] if several else first)
    raise NotImplementedError(f"{entry_name(first.key)} serves {first.serves}; this run has {sequences} sequences x {tokens} tokens per sequence")


def entry_name(key: str) -> str:
    from .providers import ENTRY_NAMES

    return ENTRY_NAMES.get(key, key)


def plan(
    provider_table: Mapping[str, Sequence[ProviderRow]],
    regimes: Sequence[Regime],
    device: Union[DeviceFacts, str, object],
    sequences: int,
    tokens: int = 1,
    stack: str = "fe-cublas",
    overrides: Optional[Mapping[str, str]] = None,
    model=None,
    options: Optional[Mapping[str, object]] = None,
    source: str = "the family's configs.py",
    factories: Optional[Mapping[str, Callable]] = None,
) -> Plan:
    """Resolve the provider table for (GPU class, sequences, tokens per sequence, stack) and the model's layer widths, and
    build the blocks.

    ``device`` is a :class:`DeviceFacts` or a device to probe.  ``overrides`` maps a block to the key of one of its declared rows.
    ``model`` and ``options`` are handed to the block factories (geometry, norm epsilon, the reference precision); the
    merge rule of the load (``options["merge_rule"]``) also selects: a row that multiplies on a merged weight with one
    scale is passed over under a rule that keeps one per weight row, and the table names it in the row that serves
    the block instead (``Plan.declined``).  Raises ``NotImplementedError`` (a SKIP) when a selected row declines and
    ``ValueError`` for a contract violation.

    A model whose blocks are not all called with the plan's tokens per sequence says so (``model.tokens_of(block,
    tokens)``: the head of a prompt pass runs on one row per sequence): the row of such a block is selected, and its
    entry asked, at the count the block is called with, and the plan keeps it (``Plan.tokens_of``).  A model that does
    not say is planned at ``tokens`` for every block."""
    from .providers import KEYS, factories as registry

    facts = device if isinstance(device, DeviceFacts) else DeviceFacts.probe(device)
    known_stacks = {s for rows in provider_table.values() for r in rows for s in r.stacks} - {"selectable"}
    if stack not in known_stacks:
        raise ValueError(f"unknown stack {stack!r}; this family declares: {', '.join(sorted(known_stacks))}")
    overrides = dict(overrides or {})
    for block in overrides:
        if block not in provider_table:
            raise ValueError(f"--provider {block}=...: no such block; blocks: {', '.join(provider_table)}")
    build = dict(registry() if factories is None else factories)
    merge_rule = dict(options or {}).get("merge_rule", "largest_scale")
    blocks, selected, declined = {}, {}, {}
    called_with = getattr(model, "tokens_of", None)  # a model whose blocks are not all called at the plan's tokens per sequence
    block_tokens = {block: called_with(block, tokens) for block in provider_table} if callable(called_with) else {}
    block_tokens = {block: count for block, count in block_tokens.items() if count != tokens}
    plan_tokens = tokens
    for block, rows in provider_table.items():
        for r in rows:
            if r.key not in KEYS:
                raise ValueError(f"block {block}: provider key {r.key!r} is not in the closed list of provider keys")
        tokens = block_tokens.get(block, plan_tokens)  # of this block's calls: what its row is selected and its entry asked at
        row = select_row(block, rows, facts, sequences, tokens, stack, overrides.get(block), model, merge_rule)
        if block not in overrides and merge_rule != "largest_scale":  # the row of the default rule, where it is another: passed over
            first = select_row(block, rows, facts, sequences, tokens, stack, None, model)
            if first is not row:
                declined[block] = first.merge_text(merge_rule)
        built = build[row.key](row, model, facts, dict(options or {}))
        built.check_support(sequences, tokens)
        if row.passed:  # the row serves some call sites of the block: each other site is the next row's that serves the run
            parts, waiting, last = {site: (row, built) for site in row.served}, list(row.passed), row
            while waiting:
                behind = list(rows)[next(index for index, r in enumerate(rows) if r is last) + 1 :]
                if not any(stack in r.stacks for r in behind):  # a site handed on to nothing: no decline of a GPU or a run, a wrong table
                    raise ValueError(
                        f"provider row {last.key}: it hands the call site {waiting[0]!r} of {block} on, and no row of stack {stack} stands behind it"
                    )
                last = select_row(block, behind, facts, sequences, tokens, stack, None, model, merge_rule)
                part = build[last.key](last, model, facts, dict(options or {}))
                part.check_support(sequences, tokens)
                unnamed = [site for site in waiting if last.sites and site not in dict(last.sites)]
                if unnamed:
                    raise ValueError(f"provider row {last.key}: no form for the call site {unnamed[0]!r}, which the row of {row.key} above it hands on")
                parts.update({site: (last, part) for site in waiting if site not in last.passed})
                waiting = [site for site in waiting if site in last.passed]
            built = BySite(block, [(site, parts[site][0], parts[site][1]) for site, _ in row.sites])
        blocks[block], selected[block] = built, row
    regime = next((r for r in regimes if r.serves(facts.cc, sequences)), None)
    calls = dict(model.calls_text()) if model is not None else {}
    named = getattr(model, "sites", None)
    if callable(named):  # the calls of a step at each call site: what a table prints for a part of a block several rows serve
        at = {}
        for (block, _), site in zip(model.wiring(), named()):
            at[(block, site)] = at.get((block, site), 0) + 1
        for block, built in blocks.items():
            calls.update({scoped(block, site): str(at.get((block, site), 0)) for site, _, _ in getattr(built, "parts", ())})
    return Plan(blocks, selected, calls, facts, sequences, plan_tokens, stack, regime, source, tuple(overrides), declined, block_tokens)
