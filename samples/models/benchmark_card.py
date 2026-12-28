# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A benchmark card of the model sample: one file that defines a benchmark, for the sample's program (``run.py
--benchmark-card FILE --benchmark-cell ID``) and for any other reader of the same file.

A run that is typed by hand is a benchmark of whatever was typed, and nothing in its result says what that was.  A
**card** states it once: a JSON file of named prompts and named **cells**.  A cell is one benchmark -- its prompts in
order, the count of new tokens of a request, the sampling, the draft tokens of a step and the list they are proposed
from, and the statistic its figure is formed by.  A run with the two flags takes these from the cell and from nowhere
else, and every result it writes names the card and the cell by a digest, so two results can be shown to be one
benchmark.

**The file** (``FORMAT``; every field is required unless it says optional, and a field the format does not have is an
error that names it -- nothing in a card is ignored)::

    {"format": "model-sample-benchmark-card/1",
     "name": "<a word for the card>",
     "prompts": {"<prompt id>": {"messages": [{"role": "user", "content": "..."}],
                                 "chat_template_kwargs": {},        optional: the options of the chat template
                                 "ids_sha256": "<64 hex digits>"}}, optional: the digest of the prompt's token ids
     "cells": {"<cell id>": {"prompts": ["<prompt id>", ...],       in the order they run
                             "new_tokens": 257,                     new tokens of every request, forced
                             "sampling": "greedy",
                             "draft_tokens": 0,                     0: plain decode; N: N draft tokens a step
                             "draft_list": null,                    with draft tokens: {"file": "...", "sha256": "..."}
                             "statistic": "sum_of_spans"}}}         or "median_of_medians"

An id is 1 to 60 of the characters ``A-Z a-z 0-9 _ . -``.  ``messages`` is what a chat template is given, and
``chat_template_kwargs`` its options: a reader hands both to its own stack unchanged.  ``draft_list`` names a JSON
list of token ids in a file beside the card (a plain file name) with the SHA-256 of that file's bytes.

What two JSON readers take differently is refused as well, by name: a name written twice in one object (one reader
keeps the first, another the last), ``NaN``, ``Infinity`` and a number written with a fraction or an exponent that is
beyond a 64-bit float (no JSON value; a whole number is read at any size), and text of a prompt that has no UTF-8
bytes (an escape of half a surrogate pair), over which no digest can be formed.

``new_tokens`` is **forced**: every request makes exactly that count of new tokens, and an end token does not end it.
What a reader does with the end tokens while it forces a count is not named by a cell, and it changes the tokens a
request makes: a result therefore states per prompt whether an end id is among its new ids, and where
(``end_id_read``), and ``table`` carries that into every row.

**Digests** (lower-case hex SHA-256).  The *card digest* is over the bytes of the file.  The *cell digest* is over the
canonical JSON of the cell's definition (``Cell.definition``: the format's name, the cell's fields, every prompt
written out in the place of its id, the draft list by its digest) -- ``canonical``: keys sorted, no white space, text
as UTF-8.  So a change of one field of a cell, or of a prompt it names, changes that cell's digest, and a change of
another cell changes the card digest alone.  The *ids digest* of a prompt is over its token ids, four bytes each,
little-endian, in order (``ids_sha256``): it belongs to the tokenizer and the chat template of one checkpoint, so a
card pins it only for the checkpoint it was written for, and a run whose prompt becomes other ids is then refused.

**The statistics** (``DEFINITIONS``), both formed from the same spans.  The *span* of a request is the time from its
first new token to its last, and it has one interval fewer than new tokens.  A *round* is every prompt of the cell
once.  ``sum_of_spans``: per prompt the median of its span over the rounds; the sum of those over the prompts divided
by the sum of their intervals.  ``median_of_medians``: per round the median over its requests of span / intervals;
the median of those over the rounds.  Each is a time per new token; a rate is 1000 over it, never a mean of rates.
A cell that names ``median_of_medians`` is given both.

**Two readers.**  ``protocol`` is what a reader derives from a cell, and ``protocol_lines`` its print (``LINES``: the
wording of every line, which the README of the area holds too): a second reader of the file -- a client written for
another program -- prints the same lines from the same file, and the two prints are compared before two results are.
``table`` reads results back: a result whose ``benchmark_card`` is ``null`` was made without a card and is labelled
``DIAGNOSTIC``; results of two cards in one table are refused; a row says the rounds its figure is formed over,
whether an end id is among the new ids, and -- where the run states no rate -- the run's reason in the place of a
figure.

This module imports the standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

FORMAT = "model-sample-benchmark-card/1"
SUM_OF_SPANS, MEDIAN_OF_MEDIANS = "sum_of_spans", "median_of_medians"
#: statistic -> its one definition, which a result carries beside the number
DEFINITIONS = {
    SUM_OF_SPANS: (
        "The span of a request is the time from the ids of its first new token on the host to the ids of its last. Per prompt: the median of its span "
        "over the rounds. Of the cell: the sum of those over the prompts / the sum of the prompts' intervals (new tokens - 1 each). Never a mean of rates."
    ),
    MEDIAN_OF_MEDIANS: (
        "Per request: its span / (new tokens - 1). Per round (every prompt of the cell once): the median over its requests. Of the cell: the median "
        "over the rounds."
    ),
}
CARD_FIELDS = ("format", "name", "prompts", "cells")
PROMPT_FIELDS, PROMPT_OPTIONAL = ("messages",), ("chat_template_kwargs", "ids_sha256")
CELL_FIELDS = ("prompts", "new_tokens", "sampling", "draft_tokens", "draft_list", "statistic")
DRAFT_LIST_FIELDS = ("file", "sha256")
SAMPLING = "greedy"
#: the labels of a result in a table: made with a card, or without one
BENCHMARK, DIAGNOSTIC = "BENCHMARK", "DIAGNOSTIC"
#: the flags of ``run.py`` whose value a card's cell names: each beside ``--benchmark-card`` is a usage error
OWNED = {
    "--prompt": "the prompts",
    "--messages": "the prompts",
    "--max-tokens": "the count of new tokens",
    "--max-new-tokens": "the count of new tokens",
    "--force-tokens": "the count of new tokens",
    "--perf-steps": "the count of new tokens",
    "--temperature": "the sampling",
    "--draft-tokens": "the draft tokens",
    "--speculative-config": "the draft tokens",
    "--draft-vocab": "the draft list",
}
#: the lines every reader of a card prints for a cell (``protocol_lines``), by what each says: the wording a second reader matches.
#: One ``prompt`` line per prompt of the cell, in the cell's order; one of the two ``draft`` lines; one ``statistic`` line per
#: statistic of a result -- the one the cell names, then ``sum_of_spans`` beside ``median_of_medians``
LINES = {
    "card": "benchmark card {name} ({format}) sha256 {card digest}",
    "cell": "cell {cell id} sha256 {cell digest}",
    "prompts": "prompts: {count of prompts}, in this order, one request at a time",
    "prompt": "  {prompt id}: {count of messages} message(s), sha256 {prompt digest}, chat_template_kwargs {template options}, ids_sha256 {pinned ids digest}",
    "new_tokens": "new tokens of a request: {new_tokens}, forced ({new_tokens - 1} intervals behind the first)",
    "sampling": "sampling: {sampling}",
    "draft": "draft tokens: {draft_tokens} a step, proposed from the list of sha256 {draft list digest}",
    "no_draft": "draft tokens: none (plain decode)",
    "statistic": "statistic: {statistic}: {definition}",
}
NOT_PINNED = "not pinned"  # in the place of a pinned ids digest, on the line of a prompt the card pins none for
NESTED = "the file nests its values deeper than this reader follows"  # of a card and of a result file alike
NOT_STATED = "the stop is not stated"  # on the line of a result none of whose prompts carries a stop
_ID = re.compile(r"[A-Za-z0-9_.-]{1,60}")
_HEX = re.compile(r"[0-9a-f]{64}")


class CardError(ValueError):
    """What a card or a result gets wrong: one sentence that names the file by its own name, never by a path, and the field."""


def owned_refusal(flag: str) -> str:
    """The usage error of a flag whose value the card's cell names, typed beside ``--benchmark-card``."""
    return f"{flag} does not apply beside --benchmark-card: the card's cell names {OWNED[flag]} of the run, and nothing else does"


def canonical(value) -> bytes:
    """The bytes a digest of a JSON value is formed over: keys sorted, no white space, text as UTF-8."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_sha256(ids) -> str:
    """The digest of token ids: SHA-256 over four bytes per id, little-endian, in order."""
    return sha256(b"".join(int(token).to_bytes(4, "little") for token in ids))


@dataclass(frozen=True)
class Prompt:
    """One prompt of a card: what a chat template is given, its options, and the digest of its ids where the card pins one."""

    id: str
    messages: tuple
    options: dict
    ids_sha256: Optional[str] = None

    def definition(self) -> dict:
        return {"id": self.id, "messages": list(self.messages), "chat_template_kwargs": self.options, "ids_sha256": self.ids_sha256}


@dataclass(frozen=True)
class Cell:
    """One cell of a card: a benchmark."""

    id: str
    prompts: Tuple[Prompt, ...]
    new_tokens: int
    sampling: str
    draft_tokens: int
    draft_list: Optional[dict]  # {"file": the list's file beside the card, "sha256": of its bytes}; None: no draft tokens
    statistic: str

    def definition(self) -> dict:
        """What the cell digest is formed over: the cell's fields with every prompt written out and the draft list by its digest."""
        return {
            "format": FORMAT,
            "prompts": [prompt.definition() for prompt in self.prompts],
            "new_tokens": self.new_tokens,
            "sampling": self.sampling,
            "draft_tokens": self.draft_tokens,
            "draft_list_sha256": None if self.draft_list is None else self.draft_list["sha256"],
            "statistic": self.statistic,
        }

    def digest(self) -> str:
        return sha256(canonical(self.definition()))

    def statistics(self) -> Tuple[str, ...]:
        """The statistics a result of the cell holds: the one it names first, and the sum of spans beside the median form."""
        return (SUM_OF_SPANS,) if self.statistic == SUM_OF_SPANS else (MEDIAN_OF_MEDIANS, SUM_OF_SPANS)


@dataclass(frozen=True)
class Card:
    """A card as read: its file's own name and folder, the digest of the file's bytes, its name and its cells by id."""

    file: str
    folder: str
    digest: str
    name: str
    cells: dict

    def cell(self, cell_id: str) -> Cell:
        if cell_id not in self.cells:
            raise CardError(f"--benchmark-cell {_shown(cell_id)}: --benchmark-card {self.file} holds no such cell; its cells: {', '.join(self.cells)}")
        return self.cells[cell_id]

    def draft_list_path(self, cell: Cell) -> Optional[str]:
        """The file of the cell's draft list, beside the card, after its bytes were held against the card's digest of them
        (``CardError``: a file that is not there, or one of other bytes); ``None`` for a cell without draft tokens."""
        if cell.draft_list is None:
            return None
        name, where = cell.draft_list["file"], f'--benchmark-card {self.file}: cell {cell.id}: "draft_list"'
        path = os.path.join(self.folder, name)
        try:
            with open(path, "rb") as file:
                found = sha256(file.read())
        except OSError as error:
            raise CardError(f"{where}: {name}: {error.strerror or type(error).__name__} (the list is a file beside the card)") from None
        except ValueError:  # a NUL in the name, or text that has no bytes: open() refuses it before it asks the file system
            raise CardError(f"{where}: {_shown(name)} is not a name a file can have (the list is a file beside the card)") from None
        if found != cell.draft_list["sha256"]:
            raise CardError(f'{where}: {name} has sha256 {found} and the card states {cell.draft_list["sha256"]}: not the list of this card')
        return path


def _shown(value, width: int = 60) -> str:
    """A value of a card in an error: as JSON writes it, cut where it is long."""
    text = json.dumps(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def _fields(where: str, value, required: Sequence[str], optional: Sequence[str] = ()) -> dict:
    """``value`` as an object of exactly the fields of ``required`` and any of ``optional``: a ``CardError`` that names
    the first field that is missing, or the first one the format does not have."""
    if not isinstance(value, dict):
        raise CardError(f"{where} is not a JSON object")
    for name in required:
        if name not in value:
            raise CardError(f'{where} has no field "{name}" (its fields: {", ".join((*required, *optional))})')
    for name in value:
        if name not in required and name not in optional:
            raise CardError(
                f"{where} has a field {_shown(name)} that a card of format {FORMAT} does not have (its fields: {', '.join((*required, *optional))})"
            )
    return value


def _whole(where: str, name: str, value, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise CardError(f'{where}: "{name}": {_shown(value)} is not a whole number from {least}')
    return value


def _named(where: str, name: str, value) -> dict:
    """The object ``value`` of the field ``name``, which holds entries by id: not empty, every id a word of the format."""
    if not isinstance(value, dict) or not value:
        raise CardError(f'{where}: "{name}" is not a JSON object of at least one entry by its id')
    for key in value:
        if not _ID.fullmatch(key):
            raise CardError(f'{where}: "{name}": the id {_shown(key)} is not 1 to 60 of the characters A-Z a-z 0-9 _ . -')
    return value


def _prompt(where: str, prompt_id: str, value) -> Prompt:
    where = f"{where}: prompt {prompt_id}"
    held = _fields(where, value, PROMPT_FIELDS, PROMPT_OPTIONAL)
    messages = held["messages"]
    if not isinstance(messages, list) or not messages or not all(isinstance(message, dict) and isinstance(message.get("role"), str) for message in messages):
        raise CardError(f'{where}: "messages" is not a list of at least one message, each a JSON object with a "role"')
    options = held.get("chat_template_kwargs", {})
    if not isinstance(options, dict):
        raise CardError(f'{where}: "chat_template_kwargs" is not a JSON object')
    pinned = held.get("ids_sha256")
    if pinned is not None and not (isinstance(pinned, str) and _HEX.fullmatch(pinned)):
        raise CardError(f'{where}: "ids_sha256": {_shown(pinned)} is not 64 lower-case hex digits')
    for name, value in (("messages", messages), ("chat_template_kwargs", options)):
        try:  # the digests are formed over the UTF-8 bytes of this text: held here, where the card is read, not where a run forms them
            canonical(value)
        except UnicodeEncodeError as error:
            lone = _shown(error.object[error.start : error.start + 1])
            raise CardError(f'{where}: "{name}" holds {lone}, half of a surrogate pair: text that has no UTF-8 bytes, so no digest') from None
    return Prompt(prompt_id, tuple(messages), options, pinned)


def _cell(where: str, cell_id: str, value, prompts: dict) -> Cell:
    where = f"{where}: cell {cell_id}"
    held = _fields(where, value, CELL_FIELDS)
    names = held["prompts"]
    if not isinstance(names, list) or not names:
        raise CardError(f'{where}: "prompts" is not a list of at least one prompt id')
    for name in names:
        if not isinstance(name, str) or name not in prompts:
            raise CardError(f'{where}: "prompts": {_shown(name)} is not a prompt of the card (its prompts: {", ".join(prompts)})')
    if len(set(names)) != len(names):
        raise CardError(f'{where}: "prompts" names a prompt twice: a round is every prompt of the cell once')
    new_tokens = _whole(where, "new_tokens", held["new_tokens"], 2)  # a span has one interval at least
    if held["sampling"] != SAMPLING:
        raise CardError(f'{where}: "sampling": {_shown(held["sampling"])}; this format has one value, "{SAMPLING}"')
    drafted, listed = _whole(where, "draft_tokens", held["draft_tokens"], 0), held["draft_list"]
    if drafted == 0 and listed is not None:
        raise CardError(f'{where}: "draft_list" is for a cell with draft tokens; with "draft_tokens": 0 it is null')
    if drafted:
        if listed is None:
            raise CardError(f'{where}: "draft_list" is null and "draft_tokens" is {drafted}: the tokens a step drafts are proposed from a list')
        listed = _fields(f'{where}: "draft_list"', listed, DRAFT_LIST_FIELDS)
        name, digest = listed["file"], listed["sha256"]
        if not isinstance(name, str) or not name or name in (".", "..") or os.path.basename(name) != name or "\\" in name:
            raise CardError(f'{where}: "draft_list": "file": {_shown(name)} is not a plain file name: the list is a file beside the card')
        if not (isinstance(digest, str) and _HEX.fullmatch(digest)):
            raise CardError(f'{where}: "draft_list": "sha256": {_shown(digest)} is not 64 lower-case hex digits')
        listed = {"file": name, "sha256": digest}
    if not isinstance(held["statistic"], str) or held["statistic"] not in DEFINITIONS:
        raise CardError(f'{where}: "statistic": {_shown(held["statistic"])} is not a statistic of this format ({", ".join(DEFINITIONS)})')
    return Cell(cell_id, tuple(prompts[name] for name in names), new_tokens, held["sampling"], drafted, listed, held["statistic"])


def _loaded(where: str, text: str):
    """The JSON value of a card's text.  What two JSON readers take differently is a ``CardError`` that names it, not a
    value: a name written twice in one object (one reader keeps the first, another the last -- two benchmarks under one
    card digest), ``NaN`` and ``Infinity`` (no JSON value), and a number written with a fraction or an exponent that is
    beyond a 64-bit float (read as infinity).  A whole number is read at any size."""

    def named_once(pairs):
        held = {}
        for name, value in pairs:
            if name in held:
                raise CardError(
                    f"{where}: the name {_shown(name)} is written twice in one JSON object: nothing in a card is ignored, and one reader keeps the "
                    "first of the two where another keeps the last"
                )
            held[name] = value
        return held

    def no_constant(word):
        raise CardError(f"{where}: {word} is not a JSON value: a number of a card is finite")

    def finite(written):
        value = float(written)
        if value in (float("inf"), float("-inf")):
            raise CardError(f"{where}: the number {_shown(written)} is beyond a 64-bit float: a number of a card is finite")
        return value

    return json.loads(text, object_pairs_hook=named_once, parse_constant=no_constant, parse_float=finite)


def parse(data: bytes, file: str, folder: str = "") -> Card:
    """The card of the bytes of a file named ``file``: every field of it held against the format (``CardError``)."""
    where = f"--benchmark-card {file}"
    try:
        body = _loaded(where, data.decode("utf-8"))
    except CardError:  # a name written twice, a number that is no JSON value: said by name
        raise
    except RecursionError:  # values nested deeper than the interpreter follows
        raise CardError(f"{where}: {NESTED}") from None
    except ValueError as error:  # bytes that are not text, text that is not JSON
        raise CardError(f"{where}: the file does not hold JSON ({error})") from None
    held = _fields(where, body, CARD_FIELDS)
    if held["format"] != FORMAT:
        raise CardError(f'{where}: "format": {_shown(held["format"])} is not read by this version, which reads {FORMAT}')
    if not isinstance(held["name"], str) or not _ID.fullmatch(held["name"]):
        raise CardError(f'{where}: "name": {_shown(held["name"])} is not 1 to 60 of the characters A-Z a-z 0-9 _ . -')
    prompts = {prompt_id: _prompt(where, prompt_id, value) for prompt_id, value in _named(where, "prompts", held["prompts"]).items()}
    cells = {cell_id: _cell(where, cell_id, value, prompts) for cell_id, value in _named(where, "cells", held["cells"]).items()}
    return Card(file, folder, sha256(data), held["name"], cells)


def read(path: str) -> Card:
    """The card of a file (``CardError``: a file that cannot be read, or one that is not a card)."""
    file = os.path.basename(os.path.normpath(path))
    try:
        with open(path, "rb") as stream:
            data = stream.read()
    except OSError as error:
        raise CardError(f"--benchmark-card {file}: {error.strerror or type(error).__name__}") from None
    return parse(data, file, os.path.dirname(os.path.abspath(path)))


def protocol(card: Card, cell: Cell) -> dict:
    """What a reader derives from a cell: the benchmark, field by field, with the digests that name it."""
    return {
        "format": FORMAT,
        "card": card.name,
        "card_sha256": card.digest,
        "cell": cell.id,
        "cell_sha256": cell.digest(),
        "prompts": [
            {
                "id": prompt.id,
                "messages": len(prompt.messages),
                "sha256": sha256(canonical(prompt.definition())),
                "chat_template_kwargs": prompt.options,
                "ids_sha256": prompt.ids_sha256,
            }
            for prompt in cell.prompts
        ],
        "new_tokens": cell.new_tokens,
        "intervals": cell.new_tokens - 1,
        "sampling": cell.sampling,
        "draft_tokens": cell.draft_tokens,
        "draft_list_sha256": None if cell.draft_list is None else cell.draft_list["sha256"],
        "statistic": cell.statistic,
        "statistics": list(cell.statistics()),
        "concurrency": 1,
    }


def protocol_lines(card: Card, cell: Cell) -> List[str]:
    """The print of ``protocol``: the lines every reader of the file prints for a cell (``LINES``), to be compared before two
    results are."""
    derived = protocol(card, cell)

    def line(kind: str, **values) -> str:
        return re.sub(r"\{([^{}]+)\}", lambda field: str(values[field.group(1)]), LINES[kind])

    lines = [line("card", **{"name": derived["card"], "format": FORMAT, "card digest": derived["card_sha256"]})]
    lines += [line("cell", **{"cell id": derived["cell"], "cell digest": derived["cell_sha256"]})]
    lines += [line("prompts", **{"count of prompts": len(derived["prompts"])})]
    for prompt in derived["prompts"]:
        said = {"prompt id": prompt["id"], "count of messages": prompt["messages"], "prompt digest": prompt["sha256"]}
        said["template options"] = canonical(prompt["chat_template_kwargs"]).decode("utf-8")
        lines += [line("prompt", **said, **{"pinned ids digest": prompt["ids_sha256"] or NOT_PINNED})]
    lines += [line("new_tokens", **{"new_tokens": derived["new_tokens"], "new_tokens - 1": derived["intervals"]})]
    lines += [line("sampling", sampling=derived["sampling"])]
    drafted = {"draft_tokens": derived["draft_tokens"], "draft list digest": derived["draft_list_sha256"]}
    lines += [line("draft", **drafted) if derived["draft_tokens"] else line("no_draft")]
    lines += [line("statistic", statistic=name, definition=DEFINITIONS[name]) for name in derived["statistics"]]
    return lines


def end_id_read(ids: Sequence[int], end_ids) -> dict:
    """The stop of a request, read from its new ids and from nothing else: how many there are, whether an end id is
    among them, and where the first one stands (counted from 1)."""
    ends = frozenset(int(token) for token in end_ids)
    first = next((index + 1 for index, token in enumerate(ids) if int(token) in ends), None)
    return {"new_ids": len(ids), "new_ids_sha256": ids_sha256(ids), "end_id_among_new_ids": first is not None, "first_end_id_position": first}


def cell_statistics(spans_ms: Sequence[Sequence[float]], intervals: Sequence[int], names: Sequence[str]) -> dict:
    """The statistics ``names`` of a cell, each a time per new token in ms with its definition, from one set of spans:
    ``spans_ms[round][prompt]`` in ms and, per prompt, the intervals of a request (new tokens - 1)."""
    made = {}
    for name in names:
        if name == SUM_OF_SPANS:
            medians = [statistics.median(spans[index] for spans in spans_ms) for index in range(len(intervals))]
            value, parts = sum(medians) / sum(intervals), {"per_prompt_median_span_ms": medians}
        else:
            medians = [statistics.median(span / count for span, count in zip(spans, intervals)) for spans in spans_ms]
            value, parts = statistics.median(medians), {"per_round_median_ms": medians}
        made[name] = {"definition": DEFINITIONS[name], "unit": "ms", "time_per_output_token_ms": value, **parts}
    return made


class Resolved:
    """The cell a run takes its benchmark from, and what the run writes of it into its results.

    ``requests`` are the cell's prompts as the requests of the run; ``ran`` is told the ids every prompt became, and
    holds them against the digest the card pins; ``result`` and ``timed_result`` make the ``benchmark_card`` field of a
    result -- the identity, the prompts as run, the stop read from the new ids and, of the performance mode, the spans
    and the cell's statistics."""

    def __init__(self, card: Card, cell: Cell):
        self.card, self.cell = card, cell
        self.draft_list = card.draft_list_path(cell)  # held against its digest here, before anything is loaded
        self.prompts_run: List[dict] = []

    def requests(self, parse_request: Callable, checkpoint: str = "") -> list:
        """The requests of the run, one per prompt of the cell, in the cell's order: ``parse_request(body, shown,
        checkpoint)`` reads each as the request body it is (``serving_options.parse_request``)."""
        made = []
        for prompt in self.cell.prompts:
            body = {"messages": list(prompt.messages), "chat_template_kwargs": dict(prompt.options)}
            made.append(parse_request(body, f"--benchmark-cell {self.cell.id}, prompt {prompt.id}", checkpoint))
        return made

    def ran(self, index: int, ids: Sequence[int], options: dict) -> None:
        """Prompt ``index`` of the cell became ``ids`` with the template options ``options``: kept for the results, and held
        against the digest the card pins for it (``ValueError``: the run's prompt is not the card's)."""
        prompt, found = self.cell.prompts[index], ids_sha256(ids)
        if prompt.ids_sha256 is not None and found != prompt.ids_sha256:
            raise ValueError(
                f"--benchmark-cell {self.cell.id}, prompt {prompt.id}: the card pins ids_sha256 {prompt.ids_sha256} and this checkpoint's chat template "
                f"and tokenizer make {len(ids)} ids of sha256 {found}: not the prompt of the card"
            )
        self.prompts_run[index:] = [{"id": prompt.id, "tokens": len(ids), "ids_sha256": found, "chat_template_kwargs": dict(options)}]

    def identity(self) -> dict:
        """What names the benchmark in a result: the card and the cell by their digests, and the protocol as derived."""
        derived = protocol(self.card, self.cell)
        keys = ("new_tokens", "intervals", "sampling", "draft_tokens", "draft_list_sha256", "statistic", "concurrency")
        return {
            "format": FORMAT,
            "file": self.card.file,
            "card": self.card.name,
            "card_sha256": self.card.digest,
            "cell": self.cell.id,
            "cell_sha256": derived["cell_sha256"],
            "protocol": {key: derived[key] for key in keys},
        }

    def line(self) -> str:
        """The line of a run that names its benchmark, before anything is loaded."""
        cell, drafted = self.cell, self.cell.draft_tokens
        what = f"{drafted} draft token{'s' if drafted != 1 else ''} a step" if drafted else "plain decode"
        return (
            f"benchmark card {self.card.file}, cell {cell.id}: {len(cell.prompts)} prompt{'s' if len(cell.prompts) != 1 else ''}, {cell.new_tokens} new "
            f"tokens each (forced), {cell.sampling}, {what}, statistic {cell.statistic}; card sha256 {self.card.digest[:12]}, cell sha256 {cell.digest()[:12]}"
        )

    def result(self, new_ids: Sequence[Optional[Sequence[int]]], end_ids, sequences: Sequence[int] = (1,)) -> dict:
        """The ``benchmark_card`` field of a result without timings: the identity, every prompt as run and the stop read
        from its new ids (``new_ids``: per prompt, in the cell's order; ``None`` or a missing entry: none were made).
        ``sequences``: the sequence counts of the run, as run -- a cell is one request at a time, and a run of more
        sequences is a fixed batch of each prompt, which the result says."""
        prompts = []
        for index, prompt in enumerate(self.prompts_run):
            ids = new_ids[index] if index < len(new_ids) else None
            prompts.append({**prompt, "stop": None if ids is None else end_id_read(ids, end_ids)})
        block = {**self.identity(), "sequences": [int(count) for count in sequences], "prompts": prompts}
        return {**block, "lines": result_lines(block)}

    def timed_result(self, rounds: Sequence[Sequence[dict]], end_ids, rate_missing: str = "", sequences: Sequence[int] = (1,)) -> dict:
        """The ``benchmark_card`` field of a result of the performance mode.  ``rounds[round][prompt]`` is one timed request:
        ``span_ms`` from its first new token to its last, ``steps`` its steps behind the first new token, ``new_ids`` its
        new ids.  Per prompt: the stop read from the ids, whether its rounds made one list of ids, and per round the
        span, the steps, tokens a step, ms a step and ms a token; of the cell: its statistics from those spans.
        ``rate_missing``: why the run states no rate (``""``: it states one); ``sequences``: as in ``result``.
        ``every_request_made_the_cells_new_tokens`` is held on every request of every round: the stop of a prompt is
        read from its first round, and a later round of another count would not show there."""
        prompts, intervals, counted = [], [], True
        for index, prompt in enumerate(self.prompts_run):
            made = [one[index] for one in rounds]
            count = len(made[0]["new_ids"]) - 1
            intervals.append(count)
            spans, steps = [one["span_ms"] for one in made], [one["steps"] for one in made]
            timing = {
                "intervals": count,
                "span_ms": spans,
                "steps": steps,
                "tokens_per_step": statistics.median(count / step for step in steps),
                "ms_per_step": statistics.median(span / step for span, step in zip(spans, steps)),
                "ms_per_token": statistics.median(span / count for span in spans),
            }
            agree = all(one["new_ids"] == made[0]["new_ids"] for one in made)
            counted = counted and all(len(one["new_ids"]) == self.cell.new_tokens for one in made)  # every round, not the first alone
            prompts.append({**prompt, "stop": end_id_read(made[0]["new_ids"], end_ids), "rounds_agree": agree, **timing})
        stats = cell_statistics([[one["span_ms"] for one in made] for made in rounds], intervals, self.cell.statistics())
        value = stats[self.cell.statistic]["time_per_output_token_ms"]
        block = {
            **self.identity(),
            "sequences": [int(count) for count in sequences],
            "rounds": len(rounds),
            "prompts": prompts,
            "every_request_made_the_cells_new_tokens": counted,
            "statistics": stats,
            "statistic": self.cell.statistic,
            "time_per_output_token_ms": value,
            "tokens_per_second": None if rate_missing else 1000 / value,
            "reason": rate_missing or None,
        }
        return {**block, "lines": result_lines(block)}


def resolve(card_path: str, cell_id: str) -> Resolved:
    """The cell ``cell_id`` of the card in ``card_path``, resolved for a run (``CardError``)."""
    card = read(card_path)
    return Resolved(card, card.cell(cell_id))


def result_lines(block: dict) -> List[str]:
    """What a run says of its benchmark, from the ``benchmark_card`` field of its result (which keeps them as ``lines``):
    the card and the cell, of the performance mode the cell's figures, and the stop read from the new ids."""
    lines = [f"{block['file']}, cell {block['cell']}: card sha256 {block['card_sha256'][:12]}, cell sha256 {block['cell_sha256'][:12]}"]
    if "statistics" in block:  # the cell's statistic first, on the line that says what was timed; the other one from the same spans below it
        count, rounds = len(block["prompts"]), block["rounds"]
        timed = f"{count} prompt{'s' if count != 1 else ''} x {rounds} round{'s' if rounds != 1 else ''} of {block['protocol']['new_tokens']} new tokens"
        for name, entry in block["statistics"].items():
            rate = "" if block["tokens_per_second"] is None else f" ({1000 / entry['time_per_output_token_ms']:.1f} tokens/s)"
            lines += [f"{timed if name == block['statistic'] else 'the same spans'}: {name} {entry['time_per_output_token_ms']:.3f} ms per token{rate}"]
    ended = [
        f"{prompt['id']} at new token {prompt['stop']['first_end_id_position']}"
        for prompt in block["prompts"]
        if (prompt.get("stop") or {}).get("end_id_among_new_ids")
    ]
    lines += [f"an end id among the new ids: {', '.join(ended) if ended else 'in no prompt'}"]
    batch = batch_text(block.get("sequences"))
    return lines + ([f"{batch}: the cell is one request at a time, and a figure of this run is per sequence of a batch"] if batch else [])


def batch_text(sequences) -> str:
    """What a result says of a run of more sequences than the cell's one request at a time (``""``: one sequence)."""
    counts = [count for count in (sequences or [1])]
    if counts == [1]:
        return ""
    return f"a fixed batch of {', '.join(str(count) for count in counts)} sequences of every prompt, started together"


def _figure(value) -> bool:
    """Whether ``value`` is a figure of a result as its print forms it: a number a 64-bit float holds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:  # a whole number beyond a 64-bit float
        return False


def read_result(path: str) -> Tuple[str, Optional[dict]]:
    """``(the file's own name, its benchmark_card field)`` of a result file a run wrote.  ``CardError`` for a file that
    cannot be read, that holds no JSON object, or that has no such field: a result of a version without the word.  What
    ``table`` and its print compute with is held here too, so a field in which one of these is not what a run writes
    is refused in a sentence and does not end in a traceback: ``prompts``, where the field has it, is a list of
    objects that each name their prompt by an ``id`` and whose ``stop`` is an object or null; a field that states a
    time per token states the ``rounds`` it is formed over; ``time_per_output_token_ms`` and ``tokens_per_second`` are
    each null or a number a 64-bit float holds; ``sequences`` is null or a list of whole numbers from 1.  What is only
    printed -- the ``statistic``, the ``reason`` -- is not held: it is printed as the file has it."""
    file = os.path.basename(os.path.normpath(path))
    try:
        with open(path, "rb") as stream:
            data = json.loads(stream.read().decode("utf-8"))
    except OSError as error:
        raise CardError(f"{file}: {error.strerror or type(error).__name__}") from None
    except RecursionError:
        raise CardError(f"{file}: {NESTED}") from None
    except ValueError as error:
        raise CardError(f"{file}: the file does not hold JSON ({error})") from None
    if not isinstance(data, dict) or "benchmark_card" not in data:
        raise CardError(f'{file}: no field "benchmark_card": not a result this reader can label (a run without a card writes the field as null)')
    block = data["benchmark_card"]
    if block is not None:
        if not isinstance(block, dict):
            raise CardError(f'{file}: "benchmark_card" is neither null nor a JSON object')
        for name in ("format", "card_sha256", "cell", "cell_sha256"):
            if not isinstance(block.get(name), str):
                raise CardError(f'{file}: "benchmark_card" has no field "{name}": it does not name its benchmark')
        if block["format"] != FORMAT:
            raise CardError(f'{file}: "benchmark_card": "format": {_shown(block["format"])} is not read by this version, which reads {FORMAT}')
        prompts = block.get("prompts", [])
        if not isinstance(prompts, list) or not all(isinstance(prompt, dict) and isinstance(prompt.get("id"), str) for prompt in prompts):
            raise CardError(f'{file}: "benchmark_card": "prompts" is not a list of JSON objects that each name their prompt by an "id"')
        if not all(prompt.get("stop") is None or isinstance(prompt["stop"], dict) for prompt in prompts):
            raise CardError(f'{file}: "benchmark_card": "prompts": a "stop" is neither null nor a JSON object')
        rounds = block.get("rounds")
        if (rounds is not None or block.get("time_per_output_token_ms") is not None) and (type(rounds) is not int or rounds < 1):
            raise CardError(f'{file}: "benchmark_card": "rounds": {_shown(rounds)} is not a whole number from 1: a time per token is formed over rounds')
        for name in ("time_per_output_token_ms", "tokens_per_second"):
            if block.get(name) is not None and not _figure(block[name]):
                raise CardError(f'{file}: "benchmark_card": "{name}": {_shown(block[name])} is neither null nor a number a 64-bit float holds')
        sequences = block.get("sequences")
        if sequences is not None and not (isinstance(sequences, list) and sequences and all(type(count) is int and count >= 1 for count in sequences)):
            raise CardError(f'{file}: "benchmark_card": "sequences": {_shown(sequences)} is not a list of whole numbers from 1')
    return file, block


def table(paths: Sequence[str]) -> List[dict]:
    """One row per result file, for a table of results: its label -- ``BENCHMARK`` with the card, the cell and the cell's
    figure, or ``DIAGNOSTIC`` for a run made without a card -- and a ``CardError`` where the files hold results of more
    than one card, or one cell id under two digests: such results are not one benchmark and share no table.

    A row carries what a reader needs before it reads the figure as the cell's: ``rounds`` (the figure is formed over
    them, and they are the run's, not the cell's); ``reason`` (why the run states no rate: a check of it did not hold),
    ``rounds_agree`` and ``every_request_made_the_cells_new_tokens`` of a timed result; and the stop read from the new
    ids -- ``end_id_among_new_ids``, the prompts whose new ids hold an end id, ``no_new_ids``, those that made none, and
    ``stop_stated``, whether any prompt of the result carries a stop at all."""
    rows = []
    for path in paths:
        file, block = read_result(path)
        if block is None:
            rows.append({"file": file, "label": DIAGNOSTIC, "card_sha256": None, "cell": None, "cell_sha256": None, "sequences": None})
            continue
        row = {"file": file, "label": BENCHMARK, "card_sha256": block["card_sha256"], "cell": block["cell"], "cell_sha256": block["cell_sha256"]}
        row["sequences"] = block.get("sequences") or [1]
        prompts = block.get("prompts") or []
        row["end_id_among_new_ids"] = [prompt["id"] for prompt in prompts if (prompt.get("stop") or {}).get("end_id_among_new_ids")]
        row["no_new_ids"] = [prompt["id"] for prompt in prompts if prompt.get("stop") is None]
        row["stop_stated"] = any(prompt.get("stop") is not None for prompt in prompts)  # False: nothing to read an end id from
        row["rounds_agree"] = all(prompt.get("rounds_agree") for prompt in prompts) if "rounds" in block else None
        carried = ("statistic", "time_per_output_token_ms", "tokens_per_second", "rounds", "reason", "every_request_made_the_cells_new_tokens")
        rows.append({**row, **{key: block.get(key) for key in carried}})
    cards = {}
    for row in rows:
        if row["label"] == BENCHMARK:
            cards.setdefault(row["card_sha256"], []).append(row["file"])
    if len(cards) > 1:
        named = "; ".join(f"card sha256 {digest[:12]}: {', '.join(files)}" for digest, files in cards.items())
        raise CardError(f"results of {len(cards)} benchmark cards in one table ({named}): results of two cards are not one benchmark")
    cells = {}
    for row in rows:
        if row["label"] == BENCHMARK and cells.setdefault(row["cell"], row["cell_sha256"]) != row["cell_sha256"]:
            raise CardError(f"cell {row['cell']} under two digests in one table ({row['file']}): not one benchmark")
    return rows


def table_lines(rows: Sequence[dict]) -> List[str]:
    """The print of ``table``: one line per result, a result without a card labelled ``DIAGNOSTIC`` in the place of a cell.
    A timed result says its figure with the rounds it is formed over -- or, where the run states no rate, the run's
    reason in the place of the figure: a run whose check did not hold has no figure of the cell -- and every result
    of a card says whether an end id is among its new ids, or that it states no stop (``NOT_STATED``): a result that
    carries no stop is never said to hold no end id."""
    lines = []
    for row in rows:
        if row["label"] == DIAGNOSTIC:
            lines.append(f"{row['file']}: {DIAGNOSTIC} (made without a benchmark card: a run of what was typed, no cell of a benchmark)")
            continue
        figure = ""
        if row.get("time_per_output_token_ms") is not None:
            rounds = row.get("rounds")
            over = f"{rounds} round{'s' if rounds != 1 else ''}"
            if row.get("tokens_per_second") is None:
                figure = f": no figure of {row['statistic']} over {over}: {row.get('reason') or 'the result states no rate and no reason'}"
            else:
                figure = f": {row['statistic']} {row['time_per_output_token_ms']:.3f} ms per token, {row['tokens_per_second']:.1f} tokens/s over {over}"
                if row.get("rounds_agree") is False or row.get("every_request_made_the_cells_new_tokens") is False:
                    figure += " (NOT one list of the cell's new tokens per prompt: rounds_agree, every_request_made_the_cells_new_tokens)"
        ended, none = row.get("end_id_among_new_ids") or [], row.get("no_new_ids") or []
        stop = f"an end id among the new ids of {', '.join(ended)}" if ended else "no end id among the new ids"
        stop = stop if row.get("stop_stated", True) else NOT_STATED  # a row made by hand without the key: as before
        stop += f" (no new ids of {', '.join(none)})" if none else ""
        batch = batch_text(row.get("sequences"))
        named = f"card sha256 {row['card_sha256'][:12]}, cell sha256 {row['cell_sha256'][:12]}{', ' + batch if batch else ''}"
        lines.append(f"{row['file']}: {BENCHMARK} cell {row['cell']} ({named}){figure}; {stop}")
    return lines
