# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the benchmark card of the model sample (``samples/models/benchmark_card.py``; ``--benchmark-card
FILE --benchmark-cell ID`` of ``samples/models/run.py``).

* the file: the example card of the tree is a card; a field of a card, of a prompt or of a cell that is missing, or one
  the format does not have, is refused with the field named, and so is a cell the card does not hold; what two JSON
  readers take differently -- a name written twice, a number that is no JSON value, text without UTF-8 bytes -- is
  refused by name as well;
* the flags: the two go together and need a checkpoint; every flag whose value the cell names is a usage error beside
  the card, in a sentence that names the card as the owner; what the cell names stands where those flags stand, for a
  plain run, a run with draft tokens and the performance mode of each;
* one definition, two readers: a second reader of the file, written here from the format's description and from no
  name of the module -- the wording of its lines is read from the README -- prints for every cell the protocol the
  module's reader prints;
* the digests: of the card over the file's bytes, of a cell over its canonical definition; a field of a cell moves that
  cell's digest and no other, a prompt moves the cells that name it; the ids digest of a prompt and the digest a card
  pins for it;
* the statistics: both forms from one set of spans, on constructed spans; per prompt tokens a step and ms a step; the
  stop read from the new ids;
* the reader of a result: a result without a card is labelled ``DIAGNOSTIC``, results of two cards share no table; a
  run that states no rate gets its reason in the place of a figure, and every row says the stop read from the new ids
  or that none is stated; a file no run writes is refused in a sentence.

No GPU, no checkpoint, no PyTorch: the module and the flags import the standard library only.  The runs of a card --
the prompts as ids, the report of the performance mode -- are tested beside the harness of each
(``test_model_samples_text.py``, ``test_model_samples_perf.py``, ``test_model_samples_perf_draft.py``)."""

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
EXAMPLE = MODELS / "benchmark_card_example.json"
FORMAT = "model-sample-benchmark-card/1"
#: the two statistics of the format, each with its one sentence: what a second reader carries of the format's description
STATISTICS = {
    "sum_of_spans": (
        "The span of a request is the time from the ids of its first new token on the host to the ids of its last. Per prompt: the median of its span "
        "over the rounds. Of the cell: the sum of those over the prompts / the sum of the prompts' intervals (new tokens - 1 each). Never a mean of rates."
    ),
    "median_of_medians": (
        "Per request: its span / (new tokens - 1). Per round (every prompt of the cell once): the median over its requests. Of the cell: the median "
        "over the rounds."
    ),
}
DRAFT_LIST = json.dumps(list(range(0, 64, 2))).encode()  # a made-up draft list: the file a card names beside itself


@pytest.fixture(scope="module", autouse=True)
def program_modules():
    """``samples/models`` on ``sys.path`` for this module only: the path and the program's modules leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in ("benchmark_card", "run_options", "serving_options"):
        sys.modules.pop(name, None)


def _card() -> dict:
    """A made-up card: three prompts -- one with template options, one with text outside ASCII and a pinned ids digest --
    and three cells, one of each statistic and one with draft tokens."""
    cell = {"new_tokens": 257, "sampling": "greedy", "draft_tokens": 0, "draft_list": None, "statistic": "sum_of_spans"}
    return {
        "format": FORMAT,
        "name": "made-up",
        "prompts": {
            "sky": {"messages": [{"role": "user", "content": "Why is the sky blue?"}]},
            "product": {
                "messages": [{"role": "system", "content": "Answer in one short sentence."}, {"role": "user", "content": "What is 17 times 23?"}],
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "accents": {"messages": [{"role": "user", "content": "Pourquoi le ciel est-il bleu \u00e0 midi ?"}], "ids_sha256": "ab" * 32},
        },
        "cells": {
            "plain": {"prompts": ["sky", "product"], **cell},
            "rounds": {"prompts": ["product", "accents", "sky"], **cell, "new_tokens": 256, "statistic": "median_of_medians"},
            "draft": {
                "prompts": ["sky"],
                **cell,
                "draft_tokens": 5,
                "draft_list": {"file": "draft_list.json", "sha256": hashlib.sha256(DRAFT_LIST).hexdigest()},
            },
        },
    }


def _written(directory: Path, card=None, name: str = "card.json") -> Path:
    """The card as a file in ``directory``, with the draft list it names beside it."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "draft_list.json").write_bytes(DRAFT_LIST)
    (directory / name).write_text(json.dumps(_card() if card is None else card, ensure_ascii=False, indent=1), encoding="utf-8")
    return directory / name


def _refused(tmp_path, card) -> str:
    """The sentence a card is refused with while it is read."""
    import benchmark_card

    with pytest.raises(benchmark_card.CardError) as said:
        benchmark_card.read(str(_written(tmp_path, card)))
    assert str(tmp_path) not in str(said.value) and "\n" not in str(said.value), "one sentence, the file by its own name"
    return str(said.value)


def _usage_error(capsys, arguments) -> str:
    """``arguments`` are refused while the flags are read: exit code 2, nothing on standard output; the sentence."""
    import run_options

    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        run_options._arguments([str(argument) for argument in arguments])
    out, err = capsys.readouterr()
    assert stop.value.code == 2 and out == "" and ": error: " in err.splitlines()[-1], err[-400:]
    return err.splitlines()[-1].split(": error: ", 1)[1]


# ------------------------------------------------------------------------------------------------------------------ the file
def test_the_example_card_of_the_tree_is_a_card_of_prompts_the_tree_holds():
    """The one card the tree holds: it is read, every cell of it resolves, and its prompts are texts the sample's own
    documents already use -- the default prompt of the program and the request of the family README."""
    import benchmark_card
    import run_options

    card = benchmark_card.read(str(EXAMPLE))
    assert (card.file, card.name, list(card.cells)) == ("benchmark_card_example.json", "example", ["plain", "plain-rounds"])
    assert card.digest == hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()
    family = (MODELS / "qwen_dense" / "README.md").read_text(encoding="utf-8")
    for cell in card.cells.values():
        resolved = benchmark_card.Resolved(card, cell)
        assert resolved.draft_list is None and cell.draft_tokens == 0 and cell.sampling == "greedy"
        for prompt in cell.prompts:
            for message in prompt.messages:
                assert message["content"] == run_options.DEFAULT_PROMPT or message["content"] in family, message["content"]
    assert [(cell.new_tokens, cell.statistic, cell.statistics()) for cell in card.cells.values()] == [
        (257, "sum_of_spans", ("sum_of_spans",)),
        (256, "median_of_medians", ("median_of_medians", "sum_of_spans")),
    ]
    assert benchmark_card.DEFINITIONS == STATISTICS, "the sentences of the two statistics are the format's: a reader in another program carries them"


@pytest.mark.parametrize("field", ["prompts", "new_tokens", "sampling", "draft_tokens", "draft_list", "statistic"])
def test_a_cell_without_one_of_its_fields_is_refused_with_the_field_named(tmp_path, field):
    card = _card()
    del card["cells"]["plain"][field]
    assert _refused(tmp_path, card).startswith(f'--benchmark-card card.json: cell plain has no field "{field}" (its fields: prompts, new_tokens, ')


def test_a_field_the_format_does_not_have_is_refused_by_name_wherever_it_stands(tmp_path):
    """Nothing in a card is ignored: a field of the card, of a prompt, of a cell or of a draft list that the format does
    not have is refused with its name -- a field a reader skipped would be a benchmark two readers do not share."""
    for where, at in (
        ("", []),
        ("cell plain", ["cells", "plain"]),
        ("prompt sky", ["prompts", "sky"]),
        ('cell draft: "draft_list"', ["cells", "draft", "draft_list"]),
    ):
        card = _card()
        holder = card
        for key in at:
            holder = holder[key]
        holder["max_tokens"] = 8
        said = _refused(tmp_path, card)
        assert said.startswith(
            f"--benchmark-card card.json{': ' + where if where else ''} has a field \"max_tokens\" that a card of format {FORMAT} does not have"
        ), said
    for field in ("format", "name", "prompts", "cells"):
        card = _card()
        del card[field]
        assert _refused(tmp_path, card).startswith(f'--benchmark-card card.json has no field "{field}"')
    card = _card()
    del card["prompts"]["sky"]["messages"]
    assert _refused(tmp_path, card).startswith('--benchmark-card card.json: prompt sky has no field "messages"')


def test_a_value_a_cell_cannot_have_is_refused_with_the_field_and_the_value(tmp_path):
    cases = [
        (("cells", "plain", "new_tokens"), 1, 'cell plain: "new_tokens": 1 is not a whole number from 2'),
        (("cells", "plain", "new_tokens"), True, 'cell plain: "new_tokens": true is not a whole number from 2'),
        (("cells", "plain", "sampling"), "top_p", 'cell plain: "sampling": "top_p"; this format has one value, "greedy"'),
        (("cells", "plain", "draft_tokens"), -1, 'cell plain: "draft_tokens": -1 is not a whole number from 0'),
        (("cells", "plain", "draft_tokens"), 3, 'cell plain: "draft_list" is null and "draft_tokens" is 3: the tokens a step drafts are proposed from a list'),
        (("cells", "draft", "draft_tokens"), 0, 'cell draft: "draft_list" is for a cell with draft tokens; with "draft_tokens": 0 it is null'),
        (("cells", "draft", "draft_list", "file"), "../list.json", 'cell draft: "draft_list": "file": "../list.json" is not a plain file name'),
        (("cells", "draft", "draft_list", "sha256"), "ABC", 'cell draft: "draft_list": "sha256": "ABC" is not 64 lower-case hex digits'),
        (("cells", "plain", "statistic"), "mean", 'cell plain: "statistic": "mean" is not a statistic of this format (sum_of_spans, median_of_medians)'),
        (("cells", "plain", "prompts"), ["sky", "moon"], 'cell plain: "prompts": "moon" is not a prompt of the card (its prompts: sky, product, accents)'),
        (("cells", "plain", "prompts"), ["sky", "sky"], 'cell plain: "prompts" names a prompt twice'),
        (("cells", "plain", "prompts"), [], 'cell plain: "prompts" is not a list of at least one prompt id'),
        (("prompts", "sky", "messages"), [], 'prompt sky: "messages" is not a list of at least one message'),
        (("prompts", "sky", "chat_template_kwargs"), [], 'prompt sky: "chat_template_kwargs" is not a JSON object'),
        (("prompts", "sky", "ids_sha256"), "12", 'prompt sky: "ids_sha256": "12" is not 64 lower-case hex digits'),
        (
            ("format",),
            "model-sample-benchmark-card/2",
            '"format": "model-sample-benchmark-card/2" is not read by this version, which reads model-sample-benchmark-card/1',
        ),
        (("cells",), {}, '"cells" is not a JSON object of at least one entry by its id'),
        (("cells",), {"a cell": {}}, '"cells": the id "a cell" is not 1 to 60 of the characters A-Z a-z 0-9 _ . -'),
    ]
    for at, value, sentence in cases:
        card = _card()
        holder = card
        for key in at[:-1]:
            holder = holder[key]
        holder[at[-1]] = value
        assert _refused(tmp_path, card).startswith(f"--benchmark-card card.json: {sentence}"), (at, value)


def test_a_file_that_is_no_card_and_a_cell_the_card_does_not_hold_are_refused(tmp_path):
    import benchmark_card

    path = _written(tmp_path)
    card = benchmark_card.read(str(path))
    with pytest.raises(
        benchmark_card.CardError, match=r"^--benchmark-cell \"c9\": --benchmark-card card.json holds no such cell; its cells: plain, rounds, draft$"
    ):
        card.cell("c9")
    with pytest.raises(benchmark_card.CardError, match=r"^--benchmark-card absent.json: No such file or directory$"):
        benchmark_card.read(str(tmp_path / "absent.json"))
    (tmp_path / "text.json").write_text("not JSON")
    with pytest.raises(benchmark_card.CardError, match=r"^--benchmark-card text.json: the file does not hold JSON \("):
        benchmark_card.read(str(tmp_path / "text.json"))
    (tmp_path / "list.json").write_text("[]")
    with pytest.raises(benchmark_card.CardError, match=r"^--benchmark-card list.json is not a JSON object$"):
        benchmark_card.read(str(tmp_path / "list.json"))
    # the draft list of a cell is a file beside the card with the bytes the card states: held when the cell is resolved
    assert benchmark_card.resolve(str(path), "draft").draft_list == str(tmp_path / "draft_list.json")
    (tmp_path / "draft_list.json").write_bytes(DRAFT_LIST + b"\n")
    with pytest.raises(
        benchmark_card.CardError, match=r'cell draft: "draft_list": draft_list.json has sha256 [0-9a-f]{64} and the card states [0-9a-f]{64}: not the list'
    ):
        benchmark_card.resolve(str(path), "draft")
    (tmp_path / "draft_list.json").unlink()
    with pytest.raises(benchmark_card.CardError, match=r'cell draft: "draft_list": draft_list.json: No such file or directory'):
        benchmark_card.resolve(str(path), "draft")
    assert benchmark_card.resolve(str(path), "plain").draft_list is None, "a cell without draft tokens reads no list"


def test_what_two_json_readers_take_differently_is_refused_by_name(tmp_path, capsys):
    """Nothing in a card is ignored, and a card means one thing to every reader.  A name written twice in one JSON object
    -- a field of a cell, a cell id, a prompt id, a field of a prompt, a name inside a message -- is kept once by every
    reader, the first by one and the last by another: refused with the name.  ``NaN``, ``Infinity`` and a number
    written with a fraction or an exponent that is beyond a 64-bit float are no JSON values and would be written into
    the canonical form: refused (a whole number is read at any size).  Text of a prompt that has no UTF-8 bytes (an
    escape of half a surrogate pair) has no digest: refused where the card is read, with the prompt named, not where a
    run forms the digest.  A draft list under a name no file can have is refused when the cell is resolved.  A file
    nested deeper than the reader follows is refused too.  Each is one sentence, and through the flags a usage error."""
    import benchmark_card

    whole = json.dumps(_card())
    cell, prompt = json.dumps(_card()["cells"]["plain"]), json.dumps({"messages": [{"role": "user", "content": "another text"}]})
    twice = "is written twice in one JSON object: nothing in a card is ignored, and one reader keeps the first of the two where another keeps the last"

    def refused(text: str) -> str:
        (tmp_path / "card.json").write_text(text, encoding="utf-8")
        with pytest.raises(benchmark_card.CardError) as said:
            benchmark_card.read(str(tmp_path / "card.json"))
        assert str(tmp_path) not in str(said.value) and "\n" not in str(said.value), "one sentence, the file by its own name"
        return str(said.value)

    def changed(old: str, new: str) -> str:
        assert whole.count(old) >= 1, old
        return whole.replace(old, new, 1)

    for name, text in (
        ("new_tokens", changed('"new_tokens": 257', '"new_tokens": 257, "new_tokens": 5')),  # a reader of the first runs 257, one of the last 5
        ("prompts", changed('"cells": {"plain": {"prompts": ["sky", "product"]', '"cells": {"plain": {"prompts": ["sky"], "prompts": ["sky", "product"]')),
        ("plain", changed('"cells": {', '"cells": {"plain": ' + cell + ", ")),
        ("sky", changed('"prompts": {', '"prompts": {"sky": ' + prompt + ", ")),
        ("messages", changed('"sky": {"messages"', '"sky": {"messages": [{"role": "user", "content": "another text"}], "messages"')),
        ("content", changed('"content": "Why is the sky blue?"', '"content": "Why?", "content": "Why is the sky blue?"')),
        ("enable_thinking", changed('"enable_thinking": false', '"enable_thinking": true, "enable_thinking": false')),
        ("format", changed('{"format"', '{"format": "model-sample-benchmark-card/0", "format"')),
    ):
        assert refused(text) == f'--benchmark-card card.json: the name "{name}" {twice}', name
    for word in ("NaN", "Infinity", "-Infinity"):
        said = refused(changed('"enable_thinking": false', f'"enable_thinking": {word}'))
        assert said == f"--benchmark-card card.json: {word} is not a JSON value: a number of a card is finite"
    for number in ("1e400", "-1.5E+999"):
        said = refused(changed('"enable_thinking": false', f'"enable_thinking": {number}'))
        assert said == f'--benchmark-card card.json: the number "{number}" is beyond a 64-bit float: a number of a card is finite'
    half = "half of a surrogate pair: text that has no UTF-8 bytes, so no digest"
    said = refused(changed('"content": "Why is the sky blue?"', '"content": "Why \\ud800 ?"'))
    assert said == f'--benchmark-card card.json: prompt sky: "messages" holds "\\ud800", {half}'
    said = refused(changed('"enable_thinking": false', '"enable_thinking": "\\udfff"'))
    assert said == f'--benchmark-card card.json: prompt product: "chat_template_kwargs" holds "\\udfff", {half}'
    # through the flags each is a usage error, before anything is imported
    (tmp_path / "card.json").write_text(changed('"new_tokens": 257', '"new_tokens": 257, "new_tokens": 5'), encoding="utf-8")
    said = _usage_error(capsys, ["--model", "checkpoint", "--benchmark-card", tmp_path / "card.json", "--benchmark-cell", "plain"])
    assert said == f'--benchmark-card card.json: the name "new_tokens" {twice}'
    # values nested deeper than the interpreter follows: one sentence where the card is read, and a usage error through the flags
    deep = changed('"enable_thinking": false', '"enable_thinking": ' + "[" * 100_000 + "]" * 100_000)
    nested = "--benchmark-card card.json: the file nests its values deeper than this reader follows"
    assert refused(deep) == nested
    assert _usage_error(capsys, ["--model", "checkpoint", "--benchmark-card", tmp_path / "card.json", "--benchmark-cell", "plain"]) == nested
    # what IS text and what IS a number stays a card: a whole surrogate pair, a float, a whole number of any size
    kept = changed('"content": "Why is the sky blue?"', '"content": "Why \\ud83d\\ude00 ?"').replace(
        '"enable_thinking": false', '"budget": 0.5, "seed": 1' + "0" * 30
    )
    (tmp_path / "card.json").write_text(kept, encoding="utf-8")
    card = benchmark_card.read(str(tmp_path / "card.json"))
    assert card.cells["plain"].prompts[0].messages[0]["content"] == "Why \U0001f600 ?" and len(card.cells["plain"].digest()) == 64
    assert card.cells["plain"].prompts[1].options == {"budget": 0.5, "seed": 10**30}
    # a draft list under a name no file can have: refused when the cell is resolved, and a usage error through the flags
    for name, shown in (("a\x00b", '"a\\u0000b"'), ("\ud800", '"\\ud800"')):
        unnamed = _card()
        unnamed["cells"]["draft"]["draft_list"]["file"] = name
        path = tmp_path / "card.json"
        path.write_text(json.dumps(unnamed), encoding="utf-8")  # the name as an escape of the JSON text
        sentence = f'--benchmark-card card.json: cell draft: "draft_list": {shown} is not a name a file can have (the list is a file beside the card)'
        with pytest.raises(benchmark_card.CardError) as said:
            benchmark_card.resolve(str(path), "draft")
        assert str(said.value) == sentence
        assert _usage_error(capsys, ["--model", "checkpoint", "--benchmark-card", path, "--benchmark-cell", "draft"]) == sentence
        assert benchmark_card.resolve(str(path), "plain").draft_list is None, "the cells that name no list are read"


def test_the_readme_describes_the_format_the_module_reads(capsys):
    """The format is documented for a second reader, in the README of the area: the section the help text of the flag
    points at exists once; it names the format, every field of a card, of a prompt, of a cell and of a draft list, the
    two statistics with their definitions word for word, the fields of a result, the flags a cell stands for, and the
    example card; and the family README has a row for each of the two flags."""
    import benchmark_card
    import run_options

    page = (MODELS / "README.md").read_text(encoding="utf-8")
    assert page.count("\n## The benchmark card\n") == 1, "the section the help text points at"
    section = page.split("\n## The benchmark card\n")[1].split("\n## ")[0]
    flat = " ".join(section.split())
    with pytest.raises(SystemExit):
        run_options._arguments(["--help"])
    shown = " ".join(capsys.readouterr().out.split())
    assert "--benchmark-card FILE" in shown and "--benchmark-cell ID" in shown and 'samples/models/README.md, "The benchmark card"' in shown
    assert f"format `{benchmark_card.FORMAT}`" in flat and f'"format": "{benchmark_card.FORMAT}"' in section
    fields = (*benchmark_card.CARD_FIELDS, *benchmark_card.PROMPT_FIELDS, *benchmark_card.PROMPT_OPTIONAL, *benchmark_card.CELL_FIELDS)
    for field in (*fields, *benchmark_card.DRAFT_LIST_FIELDS):
        assert f'"{field}"' in section, field
    for name, definition in benchmark_card.DEFINITIONS.items():
        assert f"- `{name}`: {definition}" in flat, name
    for flag in benchmark_card.OWNED:
        assert f"`{flag}`" in flat, flag
    resolved = benchmark_card.resolve(str(EXAMPLE), "plain-rounds")
    resolved.ran(0, [1], {})
    block = resolved.timed_result([[{"span_ms": 2.0, "steps": 1, "new_ids": [1, 2]}]], [])
    for field in (*block, *block["protocol"], *block["prompts"][0], *block["prompts"][0]["stop"], *block["statistics"]["sum_of_spans"]):
        assert f"`{field}`" in section or field in ("per_prompt_median_span_ms", "per_round_median_ms"), field
    assert "`benchmark_card_example.json`" in flat and "`DIAGNOSTIC`" in flat and "`null`" in flat
    # the lines a second reader prints, word for word, and the digest of a prompt they carry: a reader written from this page prints them
    assert _readme_lines() == [line.replace("{", "<").replace("}", ">") for line in benchmark_card.LINES.values()]
    assert f"the two words `{benchmark_card.NOT_PINNED}`" in flat
    prompt_row = (
        '| prompt (on a reader\'s line of it) | the canonical JSON of the prompt written out as it stands in the cell\'s definition: `{"id", "messages", '
    )
    assert prompt_row + '"chat_template_kwargs", "ids_sha256"}` |' in section
    # what forced asks of a reader, and what the reader of results says of a run
    assert "`new_tokens` is **forced**: every request makes exactly that count of new tokens, and an end token does not end it." in flat
    assert "`benchmark_card.table_lines(rows)`" in flat and "`no figure of`" in flat and "`rounds`" in flat and "`reason`" in flat
    family = (MODELS / "qwen_dense" / "README.md").read_text(encoding="utf-8")
    assert "\n| `--benchmark-card FILE` | -- | " in family and "\n| `--benchmark-cell ID` | -- | " in family
    assert "(../README.md#the-benchmark-card)" in family


# ------------------------------------------------------------------------------------------------------------------ the flags
OWNED = [
    (["--prompt", "Why?"], "--prompt", "the prompts"),
    (["--messages", "chat.json"], "--messages", "the prompts"),
    (["--max-tokens", "8"], "--max-tokens", "the count of new tokens"),
    (["--max-new-tokens", "8"], "--max-new-tokens", "the count of new tokens"),
    (["--force-tokens", "8"], "--force-tokens", "the count of new tokens"),
    (["--perf", "--perf-steps", "8"], "--perf-steps", "the count of new tokens"),
    (["--temperature", "0"], "--temperature", "the sampling"),
    (["--draft-tokens", "5"], "--draft-tokens", "the draft tokens"),
    (["--speculative-config", '{"method": "mtp"}'], "--speculative-config", "the draft tokens"),
    (["--draft-vocab", "list.json"], "--draft-vocab", "the draft list"),
]


@pytest.mark.parametrize("typed, flag, what", OWNED, ids=[flag for _, flag, _ in OWNED])
def test_a_flag_whose_value_the_cell_names_is_a_usage_error_beside_the_card(tmp_path, capsys, typed, flag, what):
    """The prompts, the count of new tokens, the sampling, the draft tokens and their list are read from the card's cell
    and from nowhere else: the flag that would name one of them is refused beside the card, for every cell, in a
    sentence that names the card as the owner -- before the card is opened, and whatever else was typed."""
    import benchmark_card

    sentence = f"{flag} does not apply beside --benchmark-card: the card's cell names {what} of the run, and nothing else does"
    card = _written(tmp_path)
    for cell in ("plain", "draft"):
        assert _usage_error(capsys, ["--model", "checkpoint", "--benchmark-card", card, "--benchmark-cell", cell, *typed]) == sentence
    assert _usage_error(capsys, ["--benchmark-card", tmp_path / "absent.json", "--benchmark-cell", "plain", *typed]) == sentence
    assert benchmark_card.owned_refusal(flag) == sentence and set(benchmark_card.OWNED) == {flag for _, flag, _ in OWNED}


def test_the_two_flags_go_together_need_a_checkpoint_and_a_card_that_is_one(tmp_path, capsys):
    card = _written(tmp_path)
    together = "--benchmark-card FILE and --benchmark-cell ID go together: a card holds cells, and a run is one of them"
    assert _usage_error(capsys, ["--model", "checkpoint", "--benchmark-card", card]) == together
    assert _usage_error(capsys, ["--model", "checkpoint", "--benchmark-cell", "plain"]) == together
    seeded = "--benchmark-card needs --model: the prompts of a card are language, and the seeded model has none"
    assert _usage_error(capsys, ["--benchmark-card", card, "--benchmark-cell", "plain"]) == seeded
    said = _usage_error(capsys, ["--model", "checkpoint", "--benchmark-card", card, "--benchmark-cell", "c9"])
    assert said == '--benchmark-cell "c9": --benchmark-card card.json holds no such cell; its cells: plain, rounds, draft'
    absent = _usage_error(capsys, ["--model", "checkpoint", "--benchmark-card", tmp_path / "absent.json", "--benchmark-cell", "plain"])
    assert absent == "--benchmark-card absent.json: No such file or directory"
    lacking = _card()
    del lacking["cells"]["rounds"]["statistic"]  # a field of ANOTHER cell: the whole card is held, not the cell of the run alone
    said = _usage_error(capsys, ["--model", "checkpoint", "--benchmark-card", _written(tmp_path, lacking, "lacking.json"), "--benchmark-cell", "plain"])
    assert said.startswith('--benchmark-card lacking.json: cell rounds has no field "statistic"')
    short = _card()
    short["cells"]["plain"]["new_tokens"] = 2
    arguments = ["--model", "checkpoint", "--benchmark-card", _written(tmp_path, short, "short.json"), "--benchmark-cell", "plain"]
    assert _usage_error(capsys, [*arguments, "--perf"]) == "--benchmark-cell plain: 2 new tokens; --perf times a request of 3 new tokens or more"


def test_a_count_of_the_mode_that_is_refused_beside_a_card_names_no_flag_the_card_refuses(tmp_path, capsys):
    """The counts of the performance mode a card run takes are flags of the run (``--perf-warmup``, ``--perf-requests``,
    ``--perf-trace-records``); its steps are the cell's, and ``--perf-steps`` is a usage error beside a card.  So the
    sentence that refuses a count that is no positive integer lists, beside a card, the flags the run takes and not
    the one the card refuses -- for a plain cell and for a cell with draft tokens.  Without a card it is as it was."""
    card = _written(tmp_path)
    of_cell = ["--model", "checkpoint", "--benchmark-card", card, "--benchmark-cell"]
    plain, draft = "--perf-warmup, --perf-requests and --perf-trace-records take positive integers", "--perf-warmup and --perf-requests take positive integers"
    for typed in (["--perf-warmup", "0"], ["--perf-requests", "0"], ["--perf-trace-records", "0"]):
        assert _usage_error(capsys, [*of_cell, "plain", "--perf", *typed]) == plain, typed
    for typed in (["--perf-warmup", "0"], ["--perf-requests", "0"]):
        assert _usage_error(capsys, [*of_cell, "draft", "--perf", *typed]) == draft, typed
    assert _usage_error(capsys, ["--perf", "--perf-warmup", "0"]) == plain + ", --perf-steps an integer from 2"
    assert _usage_error(capsys, ["--draft-tokens", "5", "--perf", "--perf-requests", "0"]) == draft + ", --perf-steps an integer from 2"


def test_what_the_cell_names_stands_where_the_flags_that_would_name_it_stand(tmp_path, capsys):
    """One resolver for both kinds of run and for the performance mode of each: the cell is read while the flags are, and
    the run behind it is the run of the flags the cell stands for -- the forced count (in the performance mode the
    steps of a request, one fewer), the draft tokens and their list.  A run without the two flags has no card."""
    import benchmark_card
    import run_options

    card = _written(tmp_path)
    assert run_options._arguments([]).benchmark is None and run_options._arguments(["--model", "checkpoint", "--prompt", "Why?"]).benchmark is None
    base = ["--model", "checkpoint", "--benchmark-card", str(card)]
    plain = run_options._arguments([*base, "--benchmark-cell", "plain"])
    assert isinstance(plain.benchmark, benchmark_card.Resolved) and (plain.benchmark.cell.id, plain.benchmark.card.file) == ("plain", "card.json")
    assert (plain.drafting, plain.force_tokens, plain.prompt, plain.messages, plain.temperature, plain.sequences) == (False, 257, [], [], None, [1])
    rounds = run_options._arguments([*base, "--benchmark-cell", "rounds", "--perf", "--perf-requests", "5"])
    assert (rounds.drafting, rounds.perf_steps, rounds.force_tokens, rounds.perf_requests) == (False, 255, 256, 5), "256 new tokens: the first and 255 steps"
    draft = run_options._arguments([*base, "--benchmark-cell", "draft"])
    assert (draft.drafting, draft.draft_tokens, draft.draft_vocab, draft.force_tokens, draft.forced) == (True, 5, str(tmp_path / "draft_list.json"), 257, True)
    timed = run_options._arguments([*base, "--benchmark-cell", "draft", "--perf"])
    assert (timed.drafting, timed.draft_tokens, timed.perf_steps, timed.force_tokens) == (True, 5, 256, 257)
    # the sequences of a run are not the cell's: a plain run takes a count, and a run with draft tokens is refused by the run, as without a card
    assert run_options._arguments([*base, "--benchmark-cell", "plain", "--sequences", "4"]).sequences == [4]
    assert run_options._arguments([*base, "--benchmark-cell", "draft", "--sequences", "2"]).sequences == 2
    # the requests of the run are the cell's prompts, in the cell's order, each the request body it is: messages and template options
    seen = []
    requests = rounds.benchmark.requests(lambda body, shown, checkpoint: seen.append((body, shown, checkpoint)) or shown, "checkpoint")
    assert requests == [f"--benchmark-cell rounds, prompt {name}" for name in ("product", "accents", "sky")]
    assert [body for body, _, _ in seen] == [
        {"messages": _card()["prompts"][name]["messages"], "chat_template_kwargs": _card()["prompts"][name].get("chat_template_kwargs", {})}
        for name in ("product", "accents", "sky")
    ]


# ------------------------------------------------------------------------------------------- one definition, two readers
def _digest(value) -> str:
    """The digest of a JSON value as the format describes it: keys sorted, no white space, text as UTF-8."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _readme_lines() -> list:
    """The lines a reader prints for a cell, as the README's "Two readers" holds them: nine lines, each with ``<...>`` in
    the place of what a reader derived -- the card, the cell, the count of prompts, a prompt, the new tokens, the
    sampling, the draft tokens of a cell with them and of one without, a statistic."""
    section = (MODELS / "README.md").read_text(encoding="utf-8").split("\n## The benchmark card\n")[1].split("\n## ")[0]
    readers = section.split("\n**Two readers.**", 1)[1]
    assert "\n```\n" in readers, "the README's 'Two readers' holds no lines: a reader written from it has nothing to print"
    return readers.split("\n```\n")[1].splitlines()


def _said(line: str, derived: dict) -> str:
    """One line of the README with what a reader derived in the place of every ``<...>``."""
    return re.sub(r"<([^<>]+)>", lambda field: str(derived[field.group(1)]), line)


def _second_reader(path, cell_id: str) -> list:
    """A second reader of a card, written from the format's description and from no name of the module under test -- as a
    client written for another program reads the same file: the lines it derives for one cell, in the README's words."""
    of_card, of_cell, counted, of_prompt, of_tokens, of_sampling, with_draft, without_draft, of_statistic = _readme_lines()
    raw = Path(path).read_bytes()
    card = json.loads(raw.decode("utf-8"))
    cell = card["cells"][cell_id]
    prompts = []
    for name in cell["prompts"]:
        prompt = card["prompts"][name]
        prompts.append(
            {"id": name, "messages": prompt["messages"], "chat_template_kwargs": prompt.get("chat_template_kwargs", {}), "ids_sha256": prompt.get("ids_sha256")}
        )
    listed = None if cell["draft_list"] is None else cell["draft_list"]["sha256"]
    definition = {"format": card["format"], "prompts": prompts, "draft_list_sha256": listed}
    definition.update({key: cell[key] for key in ("new_tokens", "sampling", "draft_tokens", "statistic")})
    lines = [_said(of_card, {"name": card["name"], "format": card["format"], "card digest": hashlib.sha256(raw).hexdigest()})]
    lines.append(_said(of_cell, {"cell id": cell_id, "cell digest": _digest(definition)}))
    lines.append(_said(counted, {"count of prompts": len(prompts)}))
    for prompt in prompts:
        options = json.dumps(prompt["chat_template_kwargs"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        derived = {"prompt id": prompt["id"], "count of messages": len(prompt["messages"]), "prompt digest": _digest(prompt), "template options": options}
        lines.append(_said(of_prompt, {**derived, "pinned ids digest": prompt["ids_sha256"] or "not pinned"}))
    lines.append(_said(of_tokens, {"new_tokens": cell["new_tokens"], "new_tokens - 1": cell["new_tokens"] - 1}))
    lines.append(_said(of_sampling, {"sampling": cell["sampling"]}))
    drafted = cell["draft_tokens"]
    lines.append(_said(with_draft, {"draft_tokens": drafted, "draft list digest": listed}) if drafted else without_draft)
    names = ["sum_of_spans"] if cell["statistic"] == "sum_of_spans" else ["median_of_medians", "sum_of_spans"]
    return lines + [_said(of_statistic, {"statistic": name, "definition": STATISTICS[name]}) for name in names]


def test_two_readers_of_one_card_print_the_same_protocol_for_every_cell(tmp_path, monkeypatch):
    """ONE definition, two readers.  For every cell of the example card and of a made-up card -- template options, text
    outside ASCII, a pinned ids digest, draft tokens with their list -- the module's reader and a second reader written
    from the format's description print the same protocol: the digests, every prompt, the counts, the sampling, the
    draft tokens, the statistics by name with their definitions.  Equal digests alone would not show it: the lines
    carry what each reader DERIVED.  And the comparison sees a reader that derives something else: one that reads the
    count of new tokens from elsewhere, one that writes a digest over another form of the same JSON, one that takes the
    prompts in another order."""
    import benchmark_card

    for path in (EXAMPLE, _written(tmp_path)):
        card = benchmark_card.read(str(path))
        for cell_id, cell in card.cells.items():
            first, second = benchmark_card.protocol_lines(card, cell), _second_reader(path, cell_id)
            assert first == second, (path.name, cell_id)
            assert first[1] == f"cell {cell_id} sha256 {cell.digest()}" and len(first) == 6 + len(cell.prompts) + len(cell.statistics())
            assert not any("<" in line or "{name}" in line for line in first), "every place of a line is filled"
    card = benchmark_card.read(str(tmp_path / "card.json"))
    rounds, held = card.cells["rounds"], _second_reader(tmp_path / "card.json", "rounds")
    assert benchmark_card.protocol_lines(card, rounds) == held
    # a reader that derives another benchmark from the same file prints other lines
    elsewhere = benchmark_card.Cell(rounds.id, rounds.prompts, 257, rounds.sampling, rounds.draft_tokens, rounds.draft_list, rounds.statistic)
    reordered = benchmark_card.Cell(
        rounds.id, rounds.prompts[::-1], rounds.new_tokens, rounds.sampling, rounds.draft_tokens, rounds.draft_list, rounds.statistic
    )
    for other in (elsewhere, reordered):
        differing = [a for a, b in zip(benchmark_card.protocol_lines(card, other), held) if a != b]
        assert differing and benchmark_card.protocol_lines(card, other)[0] == held[0], "the card is the same file; the cell derived is another"
    monkeypatch.setattr(benchmark_card, "canonical", lambda value: json.dumps(value, sort_keys=True).encode("utf-8"))  # white space kept
    spaced = benchmark_card.protocol_lines(card, rounds)
    assert spaced != held and spaced[2] == held[2] and spaced[-1] == held[-1], "another form of the same JSON: other digests under the same counts"


# ----------------------------------------------------------------------------------------------------------------- the digests
def test_the_card_digest_is_of_the_files_bytes_and_a_cell_digest_of_its_canonical_definition(tmp_path):
    """The card digest is the SHA-256 of the file; the cell digest is the SHA-256 of the cell's canonical definition,
    formed here from the format's description.  A field of a cell moves that cell's digest and no other cell's; a prompt
    moves the digest of every cell that names it and of no other; white space and the order of keys in the file move
    the card digest and no cell digest; another name of the draft list's file moves no cell digest, other bytes do."""
    import benchmark_card

    def digests(card, name="card.json"):
        path = _written(tmp_path, card, name)
        read = benchmark_card.read(str(path))
        assert read.digest == hashlib.sha256(path.read_bytes()).hexdigest()
        return read.digest, {cell_id: cell.digest() for cell_id, cell in read.cells.items()}

    whole, cells = digests(_card())
    definition = {
        "format": FORMAT,
        "prompts": [
            {"id": "sky", "messages": [{"role": "user", "content": "Why is the sky blue?"}], "chat_template_kwargs": {}, "ids_sha256": None},
            {"id": "product", **_card()["prompts"]["product"], "ids_sha256": None},
        ],
        "new_tokens": 257,
        "sampling": "greedy",
        "draft_tokens": 0,
        "draft_list_sha256": None,
        "statistic": "sum_of_spans",
    }
    assert cells["plain"] == _digest(definition) and len(set(cells.values())) == 3 and whole not in cells.values()
    for field, value in (("new_tokens", 256), ("statistic", "median_of_medians"), ("prompts", ["product", "sky"]), ("prompts", ["sky"])):
        card = _card()
        card["cells"]["plain"][field] = value
        moved, now = digests(card)
        assert moved != whole and now["plain"] != cells["plain"] and (now["rounds"], now["draft"]) == (cells["rounds"], cells["draft"]), field
    card = _card()
    card["cells"]["draft"]["draft_tokens"] = 3
    moved, now = digests(card)
    assert moved != whole and now["draft"] != cells["draft"] and (now["plain"], now["rounds"]) == (cells["plain"], cells["rounds"])
    for change in (
        {"messages": [{"role": "user", "content": "What is 17 times 24?"}]},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"ids_sha256": "cd" * 32},
    ):
        card = _card()
        card["prompts"]["product"].update(change)
        moved, now = digests(card)
        assert moved != whole and now["plain"] != cells["plain"] and now["rounds"] != cells["rounds"] and now["draft"] == cells["draft"], change
    # the same card written another way: other bytes, the same cells
    path = tmp_path / "compact.json"
    path.write_text(json.dumps(_card(), sort_keys=True, separators=(",", ":")), encoding="utf-8")
    compact = benchmark_card.read(str(path))
    assert compact.digest != whole and {cell_id: cell.digest() for cell_id, cell in compact.cells.items()} == cells
    card = _card()
    card["cells"]["draft"]["draft_list"]["file"] = "another_name.json"
    assert digests(card)[1] == cells, "the list is named by its bytes"
    card["cells"]["draft"]["draft_list"]["sha256"] = "ef" * 32
    assert digests(card)[1]["draft"] != cells["draft"]


def test_the_ids_digest_of_a_prompt_as_run_is_kept_and_held_against_the_digest_the_card_pins(tmp_path):
    """The ids digest is over four bytes per id, little-endian, in order.  A run tells the resolver the ids every prompt
    of the cell became: the result names each prompt with its tokens, its ids digest and the template options as run --
    what the run says it gave the template, not a copy of what the card writes; where the card pins a digest for a
    prompt, ids of another digest are refused -- the run's prompt is not the card's."""
    import benchmark_card

    ids = [3, 1, 4, 1, 5, 248046]
    digest = hashlib.sha256(b"".join(token.to_bytes(4, "little") for token in ids)).hexdigest()
    assert benchmark_card.ids_sha256(ids) == digest != benchmark_card.ids_sha256(ids[::-1])
    card = _card()
    card["prompts"]["accents"]["ids_sha256"] = digest
    resolved = benchmark_card.resolve(str(_written(tmp_path, card)), "rounds")
    resolved.ran(0, [7, 8], {"enable_thinking": False})
    resolved.ran(1, ids, {})
    assert resolved.prompts_run == [
        {"id": "product", "tokens": 2, "ids_sha256": benchmark_card.ids_sha256([7, 8]), "chat_template_kwargs": {"enable_thinking": False}},
        {"id": "accents", "tokens": 6, "ids_sha256": digest, "chat_template_kwargs": {}},
    ]
    as_run = {"enable_thinking": True, "reasoning_effort": "low"}  # not the options the card writes for this prompt
    resolved.ran(0, [7, 8], as_run)
    assert resolved.cell.prompts[0].options == {"enable_thinking": False} and resolved.prompts_run[0]["chat_template_kwargs"] == as_run
    as_run["enable_thinking"] = False
    assert resolved.prompts_run[0]["chat_template_kwargs"]["enable_thinking"] is True, "a copy: what the run changes later is not what ran"
    assert resolved.result([[1], [2]], [])["prompts"][0]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    resolved.ran(0, [7, 8], {"enable_thinking": False})
    resolved.ran(1, ids, {})
    with pytest.raises(ValueError) as said:
        resolved.ran(1, ids[:-1], {})
    expected = f"--benchmark-cell rounds, prompt accents: the card pins ids_sha256 {digest} and this checkpoint's chat template and tokenizer make 5 ids of "
    assert str(said.value) == expected + f"sha256 {benchmark_card.ids_sha256(ids[:-1])}: not the prompt of the card"
    assert len(resolved.prompts_run) == 2, "a refused prompt is not a prompt of the run"
    identity = resolved.identity()
    assert identity == {
        "format": FORMAT,
        "file": "card.json",
        "card": "made-up",
        "card_sha256": hashlib.sha256((tmp_path / "card.json").read_bytes()).hexdigest(),
        "cell": "rounds",
        "cell_sha256": resolved.cell.digest(),
        "protocol": {
            "new_tokens": 256,
            "intervals": 255,
            "sampling": "greedy",
            "draft_tokens": 0,
            "draft_list_sha256": None,
            "statistic": "median_of_medians",
            "concurrency": 1,
        },
    }
    assert str(tmp_path) not in json.dumps(identity)


# --------------------------------------------------------------------------------------------------------------- the statistics
def test_both_statistics_are_formed_from_one_set_of_spans():
    """Constructed spans of 3 rounds of 2 prompts with 10 and 20 intervals.  The sum of spans: per prompt the median of
    its span over the rounds (110 and 300 ms), their sum over the sum of the intervals.  The median form: per round the
    median over its requests of span / intervals (12.5, 13 and 18 ms), then the median over the rounds.  The two are
    other numbers of the same spans, and neither is a mean of rates."""
    import benchmark_card

    spans, intervals = [[100.0, 300.0], [120.0, 280.0], [110.0, 500.0]], [10, 20]
    both = benchmark_card.cell_statistics(spans, intervals, ("median_of_medians", "sum_of_spans"))
    assert list(both) == ["median_of_medians", "sum_of_spans"]
    assert both["sum_of_spans"]["per_prompt_median_span_ms"] == [110.0, 300.0] and both["sum_of_spans"]["time_per_output_token_ms"] == pytest.approx(410 / 30)
    assert both["median_of_medians"]["per_round_median_ms"] == [12.5, 13.0, 18.0] and both["median_of_medians"]["time_per_output_token_ms"] == 13.0
    for name, entry in both.items():
        assert entry["definition"] == STATISTICS[name] and entry["unit"] == "ms"
    mean_of_rates = 1000 / (sum(1000 / (span / count) for one in spans for span, count in zip(one, intervals)) / 6)
    assert all(entry["time_per_output_token_ms"] != pytest.approx(mean_of_rates) for entry in both.values())
    assert list(benchmark_card.cell_statistics(spans, intervals, ("sum_of_spans",))) == ["sum_of_spans"]


def _resolved_small(tmp_path, statistic="median_of_medians", new_tokens=5):
    """The cell ``rounds`` of the made-up card at ``new_tokens`` new tokens, resolved, with its three prompts told as run."""
    import benchmark_card

    card = _card()
    card["cells"]["rounds"].update(new_tokens=new_tokens, statistic=statistic)
    del card["prompts"]["accents"]["ids_sha256"]
    resolved = benchmark_card.resolve(str(_written(tmp_path, card)), "rounds")
    for index, ids in enumerate(([1, 2, 3], [4, 5], [6])):
        resolved.ran(index, ids, {})
    return resolved


def test_the_result_of_the_performance_mode_names_the_cell_and_gives_per_prompt_tokens_a_step_and_ms_a_step(tmp_path):
    """The ``benchmark_card`` field of a timed result, from the span, the steps and the new ids of every timed request:
    the identity; per prompt the ids digest as run, the stop read from its new ids, per round the span and the steps,
    and tokens a step, ms a step and ms a token; of the cell its statistic by name -- with the sum of spans beside the
    median form, from the same spans -- and a rate that is 1000 over the time per token, or none with the reason."""
    import benchmark_card

    resolved = _resolved_small(tmp_path)
    end = 99  # an end id of the made-up checkpoint
    new = [[11, 12, 13, 14, 15], [21, 22, end, 24, 25], [31, 32, 33, 34, end]]
    # per round, per prompt: a plain prompt of 4 steps, and two whose steps kept draft tokens (2 steps and 1 step for 4 new tokens behind the first)
    rounds = [
        [{"span_ms": 40.0, "steps": 4, "new_ids": new[0]}, {"span_ms": 30.0, "steps": 2, "new_ids": new[1]}, {"span_ms": 20.0, "steps": 1, "new_ids": new[2]}],
        [{"span_ms": 44.0, "steps": 4, "new_ids": new[0]}, {"span_ms": 26.0, "steps": 2, "new_ids": new[1]}, {"span_ms": 28.0, "steps": 1, "new_ids": new[2]}],
    ]
    block = resolved.timed_result(rounds, [end, 98])
    assert {key: block[key] for key in resolved.identity()} == resolved.identity() and block["rounds"] == 2
    first, second, third = block["prompts"]
    assert (first["id"], first["tokens"], first["ids_sha256"]) == ("product", 3, benchmark_card.ids_sha256([1, 2, 3]))
    assert first["stop"] == {"new_ids": 5, "new_ids_sha256": benchmark_card.ids_sha256(new[0]), "end_id_among_new_ids": False, "first_end_id_position": None}
    assert (second["stop"]["end_id_among_new_ids"], second["stop"]["first_end_id_position"]) == (True, 3)
    assert (third["stop"]["end_id_among_new_ids"], third["stop"]["first_end_id_position"]) == (True, 5)
    assert (first["intervals"], first["span_ms"], first["steps"], first["rounds_agree"]) == (4, [40.0, 44.0], [4, 4], True)
    assert (first["tokens_per_step"], first["ms_per_step"], first["ms_per_token"]) == (1.0, 10.5, 10.5)
    assert (second["tokens_per_step"], second["ms_per_step"], second["ms_per_token"]) == (2.0, 14.0, 7.0)
    assert (third["tokens_per_step"], third["ms_per_step"], third["ms_per_token"]) == (4.0, 24.0, 6.0)
    assert block["every_request_made_the_cells_new_tokens"] is True and block["statistic"] == "median_of_medians"
    assert list(block["statistics"]) == ["median_of_medians", "sum_of_spans"]
    assert block["statistics"]["median_of_medians"]["per_round_median_ms"] == [7.5, 7.0] and block["time_per_output_token_ms"] == 7.25
    assert block["statistics"]["sum_of_spans"]["time_per_output_token_ms"] == pytest.approx((42 + 28 + 24) / 12)
    assert block["tokens_per_second"] == pytest.approx(1000 / 7.25) and block["reason"] is None
    assert block["lines"] == [
        f"card.json, cell rounds: card sha256 {block['card_sha256'][:12]}, cell sha256 {block['cell_sha256'][:12]}",
        "3 prompts x 2 rounds of 5 new tokens: median_of_medians 7.250 ms per token (137.9 tokens/s)",
        "the same spans: sum_of_spans 7.833 ms per token (127.7 tokens/s)",
        "an end id among the new ids: accents at new token 3, sky at new token 5",
    ]
    json.dumps(block, allow_nan=False)
    # a run that states no rate: the times stay, the rate does not; a round that made other ids, and a request that made another count, are said
    silent = resolved.timed_result(rounds, [end], "not printed for a reduced model")
    assert silent["tokens_per_second"] is None and silent["reason"] == "not printed for a reduced model" and "tokens/s" not in " ".join(silent["lines"])
    other = [[dict(one) for one in made] for made in rounds]
    other[1][2]["new_ids"] = [31, 32, 33, 34]
    differing = resolved.timed_result(other, [end])
    assert [prompt["rounds_agree"] for prompt in differing["prompts"]] == [True, True, False]
    assert differing["every_request_made_the_cells_new_tokens"] is False, "a round behind the first made four ids in a cell of five"
    short = resolved.timed_result([[dict(one, new_ids=one["new_ids"][:4]) for one in rounds[0]]], [end])
    assert short["every_request_made_the_cells_new_tokens"] is False and short["prompts"][0]["intervals"] == 3
    # the cell that names the sum of spans is given that one alone
    alone = _resolved_small(tmp_path / "alone", "sum_of_spans").timed_result(rounds, [end])
    assert list(alone["statistics"]) == ["sum_of_spans"] and alone["time_per_output_token_ms"] == pytest.approx(94 / 12)
    assert alone["lines"][1] == "3 prompts x 2 rounds of 5 new tokens: sum_of_spans 7.833 ms per token (127.7 tokens/s)" and len(alone["lines"]) == 3


def test_the_count_of_new_tokens_is_held_on_every_request_of_every_round(tmp_path):
    """``every_request_made_the_cells_new_tokens`` says what its name says.  The stop of a prompt is read from its first
    round, so a count read from the stop would miss a later round: in a cell of five new tokens, three prompts and
    three rounds, a request of four ids -- or of six -- in ANY round of ANY prompt makes the statement false, while the
    stop of that prompt still says five where the round is not the first.  Other ids of the same count leave it true
    and are said by ``rounds_agree``: the two say two things.  The reader of results carries both into the row and
    says them on the line."""
    import benchmark_card

    resolved = _resolved_small(tmp_path)
    new = [[11, 12, 13, 14, 15], [21, 22, 23, 24, 25], [31, 32, 33, 34, 35]]
    rounds = [[{"span_ms": 40.0 + round_, "steps": 4, "new_ids": list(ids)} for ids in new] for round_ in range(3)]
    whole = resolved.timed_result(rounds, [])
    assert whole["every_request_made_the_cells_new_tokens"] is True and all(prompt["rounds_agree"] for prompt in whole["prompts"])
    for round_ in range(3):
        for prompt in range(3):
            for ids in (new[prompt][:4], [*new[prompt], 99]):  # one id fewer than the cell's count, and one more
                changed = copy.deepcopy(rounds)
                changed[round_][prompt]["new_ids"] = ids
                block = resolved.timed_result(changed, [])
                assert block["every_request_made_the_cells_new_tokens"] is False, (round_, prompt, len(ids))
                assert block["prompts"][prompt]["stop"]["new_ids"] == (len(ids) if round_ == 0 else 5), "the stop is the first round's"
                assert [one["rounds_agree"] for one in block["prompts"]] == [index != prompt for index in range(3)]
            same_count = copy.deepcopy(rounds)
            same_count[round_][prompt]["new_ids"] = [*new[prompt][:4], 77]  # another last id, the cell's count
            block = resolved.timed_result(same_count, [])
            assert block["every_request_made_the_cells_new_tokens"] is True, (round_, prompt)
            assert [one["rounds_agree"] for one in block["prompts"]] == [index != prompt for index in range(3)]
    # the case of the review: the third prompt makes four ids in round two of a five-token cell
    short = copy.deepcopy(rounds[:2])
    short[1][2]["new_ids"] = new[2][:4]
    block = resolved.timed_result(short, [])
    assert (block["every_request_made_the_cells_new_tokens"], block["prompts"][2]["rounds_agree"], block["prompts"][2]["stop"]["new_ids"]) == (False, False, 5)
    (tmp_path / "short.json").write_text(json.dumps({"benchmark_card": block}))
    (row,) = benchmark_card.table([str(tmp_path / "short.json")])
    assert (row["every_request_made_the_cells_new_tokens"], row["rounds_agree"]) == (False, False)
    assert "(NOT one list of the cell's new tokens per prompt: rounds_agree, every_request_made_the_cells_new_tokens)" in benchmark_card.table_lines([row])[0]


def test_the_result_of_a_run_without_timings_names_the_cell_and_reads_the_stop_from_the_ids(tmp_path):
    """A run that times nothing still names its benchmark: the identity, every prompt as run, and per prompt the stop
    read from its new ids -- how many, whether an end id is among them, and where the first one stands."""
    import benchmark_card

    assert benchmark_card.end_id_read([5, 6, 7], [7, 9]) == {
        "new_ids": 3,
        "new_ids_sha256": benchmark_card.ids_sha256([5, 6, 7]),
        "end_id_among_new_ids": True,
        "first_end_id_position": 3,
    }
    assert benchmark_card.end_id_read([9, 6, 9], [7, 9])["first_end_id_position"] == 1
    assert benchmark_card.end_id_read([5, 6], [])["end_id_among_new_ids"] is False
    resolved = _resolved_small(tmp_path)
    block = resolved.result([[5, 6, 7, 8, 9], [1, 2, 3, 4, 5]], [9])
    assert [prompt["stop"] and prompt["stop"]["first_end_id_position"] for prompt in block["prompts"]] == [5, None, None]
    assert block["prompts"][2]["stop"] is None, "a prompt that made no ids says so"
    assert block["lines"][-1] == "an end id among the new ids: product at new token 5" and "statistics" not in block
    assert resolved.result([[1], [2], [3]], [9])["lines"][-1] == "an end id among the new ids: in no prompt"
    # the sequences of the run, as run: a cell is one request at a time, and a run of more sequences is a fixed batch that says so
    assert block["sequences"] == [1] and len(block["lines"]) == 2
    batch = resolved.result([[1], [2], [3]], [9], [1, 4])
    said = "a fixed batch of 1, 4 sequences of every prompt, started together: the cell is one request at a time, and a figure of this run is per sequence of a batch"
    assert batch["sequences"] == [1, 4] and batch["lines"][-1] == said and batch["protocol"]["concurrency"] == 1
    timed = resolved.timed_result([[{"span_ms": 4.0, "steps": 4, "new_ids": [1, 2, 3, 4, 5]}] * 3], [9], "", [8])
    assert timed["sequences"] == [8] and timed["lines"][-1].startswith("a fixed batch of 8 sequences of every prompt, started together: ")
    assert resolved.timed_result([[{"span_ms": 4.0, "steps": 4, "new_ids": [1, 2, 3, 4, 5]}] * 3], [9])["sequences"] == [1]


# ------------------------------------------------------------------------------------------------------ the reader of a result
def test_the_reader_of_results_labels_a_run_without_a_card_and_refuses_two_cards_in_one_table(tmp_path):
    """``table`` reads results back.  A result whose ``benchmark_card`` is ``null`` was made without a card: it is
    labelled ``DIAGNOSTIC`` and carries no cell.  Results of one card are rows of one table, each with its cell and its
    figure; results of two cards -- two digests -- in one table are refused, and so is a file that holds no such field
    at all: a result of a version without the word, which cannot be labelled."""
    import benchmark_card

    resolved = _resolved_small(tmp_path)
    rounds = [[{"span_ms": 40.0, "steps": 4, "new_ids": [1, 2, 3, 4, 5]}] * 3]
    block = resolved.timed_result(rounds, [])

    def written(name, value):
        (tmp_path / name).write_text(json.dumps(value))
        return str(tmp_path / name)

    timed = written("timed.json", {"schema": "model-sample-performance/8", "benchmark_card": block})
    plain = written("plain.json", {"sample": "qwen_dense/00_decode", "benchmark_card": resolved.result([[1], [2], [3]], [])})
    typed = written("typed.json", {"schema": "model-sample-performance/8", "benchmark_card": None})
    rows = benchmark_card.table([timed, plain, typed])
    assert [(row["file"], row["label"], row["cell"]) for row in rows] == [
        ("timed.json", "BENCHMARK", "rounds"),
        ("plain.json", "BENCHMARK", "rounds"),
        ("typed.json", "DIAGNOSTIC", None),
    ]
    assert rows[0]["card_sha256"] == rows[1]["card_sha256"] == block["card_sha256"] and rows[2]["card_sha256"] is None
    assert (rows[0]["statistic"], rows[0]["time_per_output_token_ms"]) == ("median_of_medians", 10.0) and rows[1]["time_per_output_token_ms"] is None
    assert benchmark_card.table_lines(rows) == [
        f"timed.json: BENCHMARK cell rounds (card sha256 {block['card_sha256'][:12]}, cell sha256 {block['cell_sha256'][:12]}): "
        "median_of_medians 10.000 ms per token, 100.0 tokens/s over 1 round; no end id among the new ids",
        f"plain.json: BENCHMARK cell rounds (card sha256 {block['card_sha256'][:12]}, cell sha256 {block['cell_sha256'][:12]}); no end id among the new ids",
        "typed.json: DIAGNOSTIC (made without a benchmark card: a run of what was typed, no cell of a benchmark)",
    ]
    # the same cell of another card -- one more space in the file -- is another digest: not one benchmark
    other = written("other.json", {"benchmark_card": dict(block, card_sha256="0" * 64)})
    with pytest.raises(benchmark_card.CardError) as said:
        benchmark_card.table([timed, typed, other])
    sentence = f"results of 2 benchmark cards in one table (card sha256 {block['card_sha256'][:12]}: timed.json; card sha256 000000000000: other.json): "
    assert str(said.value) == sentence + "results of two cards are not one benchmark"
    assert [row["label"] for row in benchmark_card.table([typed, other])] == ["DIAGNOSTIC", "BENCHMARK"], "a run without a card is of no card"
    # a run of the cell with more sequences than its one request at a time is a row that says so
    batch = written("batch.json", {"benchmark_card": resolved.timed_result(rounds, [], "", [4])})
    rows = benchmark_card.table([timed, batch, typed])
    assert [row["sequences"] for row in rows] == [[1], [4], None]
    assert benchmark_card.table_lines(rows)[1].startswith(
        f"batch.json: BENCHMARK cell rounds (card sha256 {block['card_sha256'][:12]}, cell sha256 {block['cell_sha256'][:12]}, "
        "a fixed batch of 4 sequences of every prompt, started together): median_of_medians 10.000 ms per token"
    )
    moved = written("moved.json", {"benchmark_card": dict(block, cell_sha256="1" * 64)})
    with pytest.raises(benchmark_card.CardError, match=r"^cell rounds under two digests in one table \(moved.json\): not one benchmark$"):
        benchmark_card.table([timed, moved])
    # what cannot be labelled is refused by the file's own name
    older = written("older.json", {"schema": "model-sample-performance/7", "statistics": {}})
    with pytest.raises(benchmark_card.CardError, match=r'^older.json: no field "benchmark_card": not a result this reader can label'):
        benchmark_card.table([timed, older])
    for name, value, sentence in (
        (
            "nameless.json",
            {"benchmark_card": {"format": FORMAT, "cell": "rounds"}},
            'nameless.json: "benchmark_card" has no field "card_sha256": it does not name its benchmark',
        ),
        (
            "later.json",
            {"benchmark_card": dict(block, format="model-sample-benchmark-card/2")},
            'later.json: "benchmark_card": "format": "model-sample-benchmark-card/2" is not read',
        ),
        ("word.json", {"benchmark_card": "rounds"}, 'word.json: "benchmark_card" is neither null nor a JSON object'),
    ):
        with pytest.raises(benchmark_card.CardError) as said:
            benchmark_card.table([written(name, value)])
        assert str(said.value).startswith(sentence), name
    with pytest.raises(benchmark_card.CardError, match=r"^absent.json: No such file or directory$"):
        benchmark_card.table([str(tmp_path / "absent.json")])


def test_the_reader_of_results_gives_a_run_without_a_rate_its_reason_and_every_row_the_stop(tmp_path):
    """What a reader needs before it reads a figure as the cell's.  A run whose check did not hold states no rate and says
    why: its row carries the reason, and its line says ``no figure of`` the statistic with that reason in the place of
    the figure -- never the time per token in the form of a passing run.  A row of a timed result carries the rounds
    its figure is formed over, and its line says them.  And every row of a card carries the stop read from the new
    ids: two results of ONE cell digest, one with an end id among its new ids and one without, decoded under two
    rules, and their lines say so; a prompt that made no ids is named."""
    import benchmark_card

    resolved = _resolved_small(tmp_path)
    end = 99  # an end id of the made-up checkpoint
    new = [[11, 12, 13, 14, 15], [21, 22, end, 24, 25], [31, 32, 33, 34, end]]
    rounds = [
        [{"span_ms": 40.0, "steps": 4, "new_ids": new[0]}, {"span_ms": 30.0, "steps": 2, "new_ids": new[1]}, {"span_ms": 20.0, "steps": 1, "new_ids": new[2]}],
        [{"span_ms": 44.0, "steps": 4, "new_ids": new[0]}, {"span_ms": 26.0, "steps": 2, "new_ids": new[1]}, {"span_ms": 28.0, "steps": 1, "new_ids": new[2]}],
    ]
    differing = copy.deepcopy(rounds)
    differing[1][2]["new_ids"] = [31, 32, 33, 34, 36]  # the third prompt's second round made another token
    reason = "not printed: the timed requests of one prompt did not compute one list of tokens"
    kept_out = [[dict(one, new_ids=[token if token != end else 7 for token in one["new_ids"]]) for one in made] for made in rounds]

    def written(name, block):
        (tmp_path / name).write_text(json.dumps({"benchmark_card": block}))
        return str(tmp_path / name)

    files = [
        written("passed.json", resolved.timed_result(rounds, [end])),
        written("failed.json", resolved.timed_result(differing, [end], reason)),
        written("kept_out.json", resolved.timed_result(kept_out, [end])),
        written("untimed.json", resolved.result([new[0], new[1]], [end])),
    ]
    passed, failed, other, untimed = rows = benchmark_card.table(files)
    assert len({row["cell_sha256"] for row in rows}) == 1, "one cell by its digest"
    carried = ("rounds", "reason", "rounds_agree", "every_request_made_the_cells_new_tokens", "end_id_among_new_ids", "no_new_ids")
    assert [passed[key] for key in carried] == [2, None, True, True, ["accents", "sky"], []]
    assert [failed[key] for key in carried] == [2, reason, False, True, ["accents", "sky"], []] and failed["tokens_per_second"] is None
    assert [other[key] for key in carried] == [2, None, True, True, [], []]
    assert [untimed[key] for key in carried] == [None, None, None, None, ["accents"], ["sky"]]
    named = f"BENCHMARK cell rounds (card sha256 {passed['card_sha256'][:12]}, cell sha256 {passed['cell_sha256'][:12]})"
    lines = benchmark_card.table_lines(rows)
    assert lines == [
        f"passed.json: {named}: median_of_medians 7.250 ms per token, 137.9 tokens/s over 2 rounds; an end id among the new ids of accents, sky",
        f"failed.json: {named}: no figure of median_of_medians over 2 rounds: {reason}; an end id among the new ids of accents, sky",
        f"kept_out.json: {named}: median_of_medians 7.250 ms per token, 137.9 tokens/s over 2 rounds; no end id among the new ids",
        f"untimed.json: {named}; an end id among the new ids of accents (no new ids of sky)",
    ]
    assert "ms per token" not in lines[1] and "tokens/s" not in lines[1], "a run that states no rate has no figure of the cell"
    assert failed["time_per_output_token_ms"] is not None, "the result keeps its times; the line does not print them as the cell's figure"
    # a result that says its requests did not all make the cell's count, or that its rounds differ, beside a rate: said on the line
    short = resolved.timed_result([[dict(one, new_ids=one["new_ids"][:4]) for one in rounds[0]]], [end])
    said = benchmark_card.table_lines(benchmark_card.table([written("short.json", short)]))[0]
    assert "tokens/s over 1 round (NOT one list of the cell's new tokens per prompt: rounds_agree, every_request_made_the_cells_new_tokens); " in said
    # one round is said as one round
    single = benchmark_card.table_lines(benchmark_card.table([written("single.json", resolved.timed_result(rounds[:1], [end]))]))[0]
    assert " tokens/s over 1 round; an end id among the new ids of accents, sky" in single


def test_the_reader_of_results_refuses_what_no_run_writes_and_says_where_the_stop_is_not_stated(tmp_path):
    """The reader of results holds what it computes with before it computes with it.  A file that a run of this program
    did not write -- ``prompts`` that is no list, an entry of it that is no object or names no prompt, a time per token
    without the rounds it is formed over, rounds that are no count, a stop that is neither an object nor null, a time
    per token or a rate that is no number a 64-bit float holds, sequences that are no list of counts, values nested
    deeper than the reader follows -- is refused in one sentence that names the file by its own name, never a
    traceback.  A result that names its benchmark and carries no stop -- the identity alone, or prompts that made no
    ids -- is a row, and its line says that the stop is not stated: it is never said to hold no end id."""
    import benchmark_card

    resolved = _resolved_small(tmp_path)
    block = resolved.timed_result([[{"span_ms": 40.0, "steps": 4, "new_ids": [1, 2, 3, 4, 5]}] * 3], [])
    identity = resolved.identity()

    def lines(name, value):
        (tmp_path / name).write_text(json.dumps({"benchmark_card": value}))
        return benchmark_card.table_lines(benchmark_card.table([str(tmp_path / name)]))

    def refused(value) -> str:
        with pytest.raises(benchmark_card.CardError) as said:
            lines("other.json", value)
        assert str(tmp_path) not in str(said.value) and "\n" not in str(said.value), "one sentence, the file by its own name"
        return str(said.value)

    listed = 'other.json: "benchmark_card": "prompts" is not a list of JSON objects that each name their prompt by an "id"'
    for prompts in ([{"stop": block["prompts"][0]["stop"]}], [1], "x", {"id": "sky"}, [{"id": 7}], None):
        assert refused({**block, "prompts": prompts}) == listed, prompts
    formed = "is not a whole number from 1: a time per token is formed over rounds"
    assert refused({key: value for key, value in block.items() if key != "rounds"}) == f'other.json: "benchmark_card": "rounds": null {formed}'
    for rounds, shown in ((0, "0"), (True, "true"), (2.0, "2.0"), ("2", '"2"')):
        assert refused({**block, "rounds": rounds}) == f'other.json: "benchmark_card": "rounds": {shown} {formed}', rounds
    assert refused({**identity, "rounds": "two"}) == f'other.json: "benchmark_card": "rounds": "two" {formed}', "also where no time is stated"
    # the stop of a prompt is read as an object: any other value but null is refused, an empty or a false one too
    for stop in ("x", [1], 7, True, 0, "", [], False):
        prompts = [{**block["prompts"][0], "stop": stop}, *block["prompts"][1:]]
        assert refused({**block, "prompts": prompts}) == 'other.json: "benchmark_card": "prompts": a "stop" is neither null nor a JSON object', stop
    # the two figures are formed as numbers: text, a list, a truth value, what no 64-bit float holds
    number = "is neither null nor a number a 64-bit float holds"
    beyond = "1" + "0" * 56 + "..."  # a whole number of 401 digits, as an error shows a long value
    for name in ("time_per_output_token_ms", "tokens_per_second"):
        for value, shown in (("fast", '"fast"'), ([10.0], "[10.0]"), (True, "true"), (float("inf"), "Infinity"), (float("nan"), "NaN"), (10**400, beyond)):
            assert refused({**block, name: value}) == f'other.json: "benchmark_card": "{name}": {shown} {number}', (name, value)
    # the sequences are counts of a run: a list of whole numbers from 1, not empty
    counts = "is not a list of whole numbers from 1"
    for sequences, shown in (
        (5, "5"),
        ("two", '"two"'),
        (True, "true"),
        ([], "[]"),
        ([0], "[0]"),
        ([2.5], "[2.5]"),
        ([1, "2"], '[1, "2"]'),
        ([True], "[true]"),
    ):
        assert refused({**block, "sequences": sequences}) == f'other.json: "benchmark_card": "sequences": {shown} {counts}', sequences
    (tmp_path / "deep.json").write_text('{"benchmark_card": ' + "[" * 100_000 + "]" * 100_000 + "}")
    with pytest.raises(benchmark_card.CardError) as said:
        benchmark_card.table([str(tmp_path / "deep.json")])
    assert str(said.value) == "deep.json: the file nests its values deeper than this reader follows"
    # what a run writes is read as before
    named = f"BENCHMARK cell rounds (card sha256 {block['card_sha256'][:12]}, cell sha256 {block['cell_sha256'][:12]})"
    figure = "median_of_medians 10.000 ms per token, 100.0 tokens/s over 1 round; no end id among the new ids"
    assert lines("timed.json", block) == [f"timed.json: {named}: {figure}"]
    # ... and so is a figure written as a whole number, a result without its sequences, and a fixed batch
    assert lines("whole.json", {**block, "time_per_output_token_ms": 10, "tokens_per_second": 100}) == [f"whole.json: {named}: {figure}"]
    assert lines("unsaid.json", {**block, "sequences": None}) == [f"unsaid.json: {named}: {figure}"]
    batch = f"{named[:-1]}, a fixed batch of 2, 3 sequences of every prompt, started together)"
    assert lines("batch.json", {**block, "sequences": [2, 3]}) == [f"batch.json: {batch}: {figure}"]
    # a result that carries no stop: the identity alone, no prompts, prompts that made no ids
    assert lines("identity.json", identity) == [f"identity.json: {named}; the stop is not stated"]
    assert lines("empty.json", {**identity, "prompts": []}) == [f"empty.json: {named}; the stop is not stated"]
    silent = resolved.result([], [])
    assert [prompt["stop"] for prompt in silent["prompts"]] == [None, None, None]
    assert lines("silent.json", silent) == [f"silent.json: {named}; the stop is not stated (no new ids of product, accents, sky)"]
    (row,) = benchmark_card.table([str(tmp_path / "silent.json")])
    assert (row["stop_stated"], row["end_id_among_new_ids"], row["no_new_ids"]) == (False, [], ["product", "accents", "sky"])
    # one prompt with a stop is a stop stated: the others are named as before
    partly = resolved.result([[5, 6, 7, 8, 9]], [])
    assert lines("partly.json", partly) == [f"partly.json: {named}; no end id among the new ids (no new ids of accents, sky)"]
    assert benchmark_card.table([str(tmp_path / "partly.json")])[0]["stop_stated"] is True
