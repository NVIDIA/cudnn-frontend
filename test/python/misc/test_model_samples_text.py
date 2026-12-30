# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the text side of the model samples (``samples/models/model_samples/text_io.py``): the synthetic
tokenizer's round trip and its stream; chat requests read from JSON files; and, where ``jinja2`` and ``tokenizers`` are
installed, the text side of a checkpoint directory built here: a chat template with the constructs a checkpoint's template
uses (tool schemas, a reasoning block, tool calls and tool results, several turns, an option, a refusal) rendered against
stored strings, and a tokenizer trained in the test, encoded, decoded and streamed.  The requirement file of the area and
its dependency-update entry are checked as text.  No real tokenizer or template file is committed; no GPU, no weights.

And a request and its options (``samples/models/serving_options.py`` and the flags of the sample's program,
``run.py``): the request body a chat client sends, answered field by field -- every field that is accepted at a
neutral value, and every refusal by its own sentence; the limit of new tokens of a request against ``--max-model-len``;
the line that states the decoding rule beside the checkpoint's own generation settings, and the one that says what a
prompt costs before the first new token; where the generated text goes (standard output as it is generated, a file, or
once after the report) while every line of the run goes to standard error; and the sample's ``main()`` on the CPU, to its
last line, on a checkpoint directory generated here, with a request body from a file and from standard input.

The tests that need ``jinja2``, ``tokenizers`` or ``safetensors`` skip visibly where a package is missing."""

import errno
import hashlib
import importlib.util
import io
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

REPO = Path(__file__).resolve().parents[3]
MODELS = REPO / "samples" / "models"  # the helper layer, the sample's program and, beside it, serving_options.py
GIB = 1024**3
#: what the system says when the reader of a pipe has gone away; an ``OSError`` built with this number is that error
PIPE = os.strerror(errno.EPIPE)

#: a chat template with the constructs of a checkpoint's own: a namespace, a macro, a tool block, a system turn, reasoning
#: put back in front of an assistant's content, tool calls, grouped tool results, an option and a refusal
TEMPLATE = """\
{%- set seen = namespace(tools=0) %}
{%- macro render_content(content) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\\n# Tools\\n\\n<tools>' }}
    {%- for tool in tools %}
        {%- set seen.tools = seen.tools + 1 %}
        {{- "\\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\\n</tools>" }}
    {%- if messages[0].role == 'system' %}
        {{- '\\n\\n' + render_content(messages[0].content) }}
    {%- endif %}
    {{- '<|im_end|>\\n' }}
{%- elif messages[0].role == 'system' %}
    {{- '<|im_start|>system\\n' + render_content(messages[0].content) + '<|im_end|>\\n' }}
{%- endif %}
{%- for message in messages %}
    {%- set content = render_content(message.content) %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>user\\n' + content + '<|im_end|>\\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>assistant\\n' }}
        {%- if message.reasoning_content is string %}
            {{- '<think>\\n' + message.reasoning_content + '\\n</think>\\n\\n' }}
        {%- endif %}
        {{- content }}
        {%- if message.tool_calls is defined and message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {{- '\\n<tool_call>\\n<function=' + tool_call.function.name + '>\\n' }}
                {%- for name, value in tool_call.function.arguments|items %}
                    {{- '<parameter=' + name + '>\\n' }}
                    {{- value if value is string else value | tojson }}
                    {{- '\\n</parameter>\\n' }}
                {%- endfor %}
                {{- '</function>\\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\\n<tool_response>\\n' + content + '\\n</tool_response>' }}
        {%- if loop.last or loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<think>\\n' }}
    {%- endif %}
{%- endif %}
"""

WEATHER = {"type": "function", "function": {"name": "weather", "description": "Weather of a <city> & its sky", "parameters": {"type": "object"}}}


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path, every ``model_samples`` module, ``serving_options``
    and the program's modules beside it (``run_options``, ``run_report``, ``benchmark_card``) leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    program = ("model_samples", "serving_options", "run_options", "run_report", "benchmark_card")
    for name in [n for n in sys.modules if n in program or n.startswith("model_samples.")]:
        del sys.modules[name]


def _text_directory(directory: Path, template: str = TEMPLATE, opens_with_a_marker: bool = False, saved_cut_and_padded: bool = False) -> Path:
    """The text files of a checkpoint directory, built here: a byte-level BPE tokenizer trained on a few sentences, with the
    turn markers as special tokens and the reasoning markers as ordinary added tokens; a chat template; the end tokens.
    ``opens_with_a_marker`` gives the tokenizer a post-processor that puts a turn marker in front of what it encodes;
    ``saved_cut_and_padded`` saves it as after a call that truncated to 3 ids and padded to 8."""
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import decoders, models, pre_tokenizers, processors, trainers

    tokenizer = tokenizers.Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    trainer = trainers.BpeTrainer(vocab_size=320, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    corpus = ["why is the sky blue", "the sky is blue because air scatters blue light", "system user assistant tool", "weather in the city today"]
    tokenizer.train_from_iterator(corpus * 4, trainer)
    tokenizer.add_tokens([tokenizers.AddedToken("<think>", special=False), tokenizers.AddedToken("</think>", special=False)])
    if opens_with_a_marker:
        tokenizer.post_processor = processors.TemplateProcessing(
            single="<|im_start|> $A", special_tokens=[("<|im_start|>", tokenizer.token_to_id("<|im_start|>"))]
        )
    if saved_cut_and_padded:
        tokenizer.enable_truncation(max_length=3)
        tokenizer.enable_padding(length=8, pad_id=tokenizer.token_to_id("<|endoftext|>"), pad_token="<|endoftext|>")
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "chat_template.jinja").write_text(template, encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>", "pad_token": {"content": "<|endoftext|>"}, "model_max_length": 64}))
    end = [tokenizer.token_to_id("<|im_end|>"), tokenizer.token_to_id("<|endoftext|>")]
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": end, "do_sample": True}))
    return directory


def test_the_synthetic_tokenizer_round_trips_and_streams_what_it_decodes():
    from model_samples import TextIO

    text = TextIO.synthetic(300, seed=3)
    assert text.vocab_size == 300 and text.eos_ids == (299,) and text.synthetic_text
    for sample in ("plain ascii", "naïve café", "日本語 text", "🙂 and \x00 byte", ""):
        ids = text.encode(sample)
        assert ids.dtype == torch.int32 and ids.numel() == len(sample.encode("utf-8")), "ids 0..255 are the bytes of the text"
        assert text.decode(ids.tolist()) == sample
        stream = text.decoder()
        streamed = "".join(stream.push(i) for i in ids.tolist()) + stream.close()
        assert streamed == sample, "the streamed pieces add up to the full decode"
    stream = text.decoder()
    pieces = [stream.push(i) for i in "é".encode("utf-8")]
    assert pieces == ["", "é"], "an open multi-byte character gives no text yet"
    produced = [70, 260, 280, 299]  # a byte, two seeded pieces, the end token
    stream = text.decoder()
    streamed = "".join(stream.push(i) for i in produced) + stream.close()
    assert streamed == text.decode(produced) and text.decode(produced).endswith("<|end|>")
    assert TextIO.synthetic(300, seed=3).decode(produced) == text.decode(produced) != TextIO.synthetic(300, seed=4).decode(produced)
    chat = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}]
    assert text.render_chat(chat) == "<user>\nhi\n<assistant>\nyes\n<assistant>\n"
    assert text.render_chat(chat, add_generation_prompt=False) == "<user>\nhi\n<assistant>\nyes", "without the generation prompt the last turn stays open"
    with_tools = text.render_chat(chat[:1], tools=[{"name": "b", "arguments": {}}])
    assert with_tools.startswith('<tools>\n[{"arguments": {}, "name": "b"}]\n</tools>\n<user>'), "tool schemas are text"
    assert text.encode_chat(chat).tolist() == list(text.render_chat(chat).encode())
    with pytest.raises(ValueError, match="takes no options"):
        text.render_chat(chat, enable_thinking=False)
    with pytest.raises(ValueError, match="at least 258"):
        TextIO.synthetic(100)


def test_a_chat_request_is_read_from_a_json_file(tmp_path):
    from model_samples import load_messages

    chat = [{"role": "user", "content": "hi"}]
    (tmp_path / "list.json").write_text(json.dumps(chat))
    assert load_messages(str(tmp_path / "list.json")) == (chat, None, {})
    body = {"messages": chat, "tools": [WEATHER], "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 5}
    (tmp_path / "object.json").write_text(json.dumps(body))
    assert load_messages(str(tmp_path / "object.json")) == (chat, [WEATHER], {"enable_thinking": False}), "what the file holds beyond these three is ignored"
    for name, wrong, sentence in (
        ("empty.json", [], "needs a list of messages"),
        ("text.json", "hi", "needs a list of messages"),
        ("norole.json", [{"content": "hi"}], 'every message has a "role"'),
        ("tools.json", {"messages": chat, "tools": {"name": "x"}}, '"tools" is a list'),
        ("options.json", {"messages": chat, "chat_template_kwargs": [1]}, '"chat_template_kwargs" is an object'),
        ("own.json", {"messages": chat, "chat_template_kwargs": {"tools": [WEATHER]}}, '"chat_template_kwargs" may not hold tools; each has its own entry'),
        ("both.json", {"messages": chat, "chat_template_kwargs": {"tools": [], "messages": []}}, "may not hold messages or tools"),
        ("malformed.json", None, "not a JSON file (Expecting"),
        ("missing.json", None, "cannot be read (No such file or directory)"),
    ):
        if wrong is not None:
            (tmp_path / name).write_text(json.dumps(wrong))
        elif name == "malformed.json":
            (tmp_path / name).write_text('{"messages": [')
        with pytest.raises(ValueError, match=re.escape(sentence)) as refusal:
            load_messages(str(tmp_path / name))
        assert f"--messages {name}:" in str(refusal.value) and str(tmp_path) not in str(refusal.value), "the file's own name, never a path"
    (tmp_path / "latin.json").write_bytes(json.dumps(chat).encode() + b"\xff")
    with pytest.raises(ValueError, match="--messages latin.json: not a JSON file"):
        load_messages(str(tmp_path / "latin.json"))


def test_a_checkpoints_chat_template_renders_tools_reasoning_and_several_turns(tmp_path):
    """The stored strings below are what the template in this file must give; they hold the constructs a checkpoint's
    template uses and the settings of the environment: blocks trimmed, a ``tojson`` that keeps ``<`` and ``&``."""
    pytest.importorskip("jinja2")
    from model_samples import TextIO

    text = TextIO.from_checkpoint(str(_text_directory(tmp_path / "checkpoint")))
    assert not text.synthetic_text and "tokenizers" in text.name and "jinja2" in text.name and str(tmp_path) not in text.name
    user = [{"role": "user", "content": "Why is the sky blue?"}]
    assert text.render_chat(user) == "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert text.render_chat(user, enable_thinking=False).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "an option reaches the template"
    assert text.render_chat(user, add_generation_prompt=False) == "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n"
    turns = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Why is the sky blue?"},
        {"role": "assistant", "content": "Air scatters blue light.", "reasoning_content": "Rayleigh scattering."},
        {"role": "user", "content": "And at sunset?"},
    ]
    assert text.render_chat(turns) == (
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nRayleigh scattering.\n</think>\n\nAir scatters blue light.<|im_end|>\n"
        "<|im_start|>user\nAnd at sunset?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    ), "several turns, with the reasoning of an earlier reply put back in front of its content"
    call = {"type": "function", "function": {"name": "weather", "arguments": {"city": "Paris", "days": 2}}}
    agent = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": '{"sky": "clear"}'},
        {"role": "tool", "content": '{"wind": "calm"}'},
    ]
    assert text.render_chat(agent, tools=[WEATHER]) == (
        "<|im_start|>system\n# Tools\n\n<tools>\n"
        '{"type": "function", "function": {"name": "weather", "description": "Weather of a <city> & its sky", "parameters": {"type": "object"}}}\n'
        "</tools>\n\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nWeather in Paris?<|im_end|>\n"
        "<|im_start|>assistant\n\n<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        '<|im_start|>user\n<tool_response>\n{"sky": "clear"}\n</tool_response>\n<tool_response>\n{"wind": "calm"}\n</tool_response><|im_end|>\n'
        "<|im_start|>assistant\n<think>\n"
    ), "tool schemas, a tool call and two tool results in one turn: all of it is text by the time it is encoded"
    with pytest.raises(ValueError, match="chat template refused the messages: Unexpected message role"):
        text.render_chat([{"role": "narrator", "content": "x"}])
    with pytest.raises(ValueError, match="refused the messages: No messages provided"):
        text.render_chat([])
    named = _text_directory(tmp_path / "named", template="{{ eos_token }}|{{ pad_token }}|{{ messages[0].content }}")
    assert TextIO.from_checkpoint(str(named)).render_chat(user) == "<|im_end|>|<|endoftext|>|Why is the sky blue?", "a template may name the special tokens"
    # a tool call as a chat API writes it, with its arguments as one JSON string: the template wants a mapping and says so
    as_text = {"type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}
    with pytest.raises(ValueError, match="chat template refused the messages: "):
        text.render_chat(agent[:2] + [{"role": "assistant", "content": "", "tool_calls": [as_text]}])


def test_the_template_environment_trims_blocks_and_is_an_immutable_sandbox(tmp_path):
    """The settings of the template environment, each held by a template that needs it: a template written without
    whitespace-control dashes renders as the reference library renders it (the line break after a block tag and the indent
    before one are dropped), and a template cannot reach Python through an object it is handed or change what it is given."""
    pytest.importorskip("jinja2")
    from model_samples import TextIO

    plain = (
        "{% for message in messages %}\n"
        "<{{ message.role }}>{{ message.content }}\n"
        "{% endfor %}\n"
        "    {% if add_generation_prompt %}\n"
        "<assistant>\n"
        "    {% endif %}\n"
    )
    user = [{"role": "user", "content": "hi"}]
    text = TextIO.from_checkpoint(str(_text_directory(tmp_path / "plain", template=plain)))
    assert text.render_chat(user) == "<user>hi\n<assistant>\n", "blocks trimmed, their indent stripped"
    assert text.render_chat(user, add_generation_prompt=False) == "<user>hi\n"
    for name, template in (
        ("globals", "{{ raise_exception.__globals__['__builtins__'] }}"),  # a function's globals lead to every module
        ("class", "{{ ''.__class__.__mro__[1].__subclasses__() }}"),
        ("append", "{{ messages.append({'role': 'user', 'content': 'more'}) }}{{ messages | length }}"),  # a change to what it was given
        ("update", "{{ messages[0].update({'content': 'other'}) }}{{ messages[0].content }}"),
    ):
        text = TextIO.from_checkpoint(str(_text_directory(tmp_path / name, template=template)))
        with pytest.raises(ValueError, match="chat template refused the messages: "):
            text.render_chat(user)
    assert user == [{"role": "user", "content": "hi"}]


def test_a_checkpoints_tokenizer_encodes_decodes_and_streams(tmp_path):
    pytest.importorskip("jinja2")
    from model_samples import TextIO

    directory = _text_directory(tmp_path / "checkpoint")
    text = TextIO.from_checkpoint(str(directory))
    start, end = (int(text.encode(marker)[0]) for marker in ("<|im_start|>", "<|im_end|>"))
    assert text.eos_ids[0] == end and len(text.eos_ids) == 2 and text.vocab_size >= 320
    prompt = text.render_chat([{"role": "user", "content": "why is the sky blue"}])
    ids = text.encode(prompt)
    assert ids.dtype == torch.int32 and ids.dim() == 1
    assert int(ids[0]) == start and ids.tolist().count(start) == 2 and ids.tolist().count(end) == 1, "a turn marker is one id, written by the template"
    assert text.encode_chat([{"role": "user", "content": "why is the sky blue"}]).tolist() == ids.tolist()
    assert text.encode("why is the sky blue").numel() < len("why is the sky blue"), "the trained merges are used"
    assert (
        text.decode(ids.tolist()) == "user\nwhy is the sky blue\nassistant\n<think>\n"
    ), "special tokens are left out of the text, the reasoning marker is text"
    for sample in ("the sky is blue", "naïve café 日本 🙂", "<think>\nscatter\n</think>\n\nblue"):
        produced = text.encode(sample).tolist()
        stream = text.decoder(ids)
        streamed = "".join(stream.push(i) for i in produced) + stream.close()
        assert streamed == text.decode(produced) == sample, "the streamed pieces add up to the full decode"
    stream = text.decoder()
    pieces = [stream.push(i) for i in text.encode("é").tolist()]
    assert pieces == ["", "é"], "an open multi-byte character gives no text yet"
    stream = text.decoder()
    pieces = [stream.push(end), stream.push(int(text.encode("blue")[0]))]
    assert pieces[0] == "" and pieces[1] != "", "the end token adds nothing to the text"
    cut = text.encode("sky 🙂").tolist()[:-1]  # generation stopped inside a character: its last byte never came
    stream = text.decoder()
    pushed = "".join(stream.push(i) for i in cut)
    rest, again = stream.close(), stream.close()
    assert pushed == "sky " and rest != "" and rest == again and pushed + rest == text.decode(cut), "close() hands over what the full decode writes for it"
    marked = TextIO.from_checkpoint(str(_text_directory(tmp_path / "marked", opens_with_a_marker=True)))
    assert marked._tokenizer.encode("the sky").ids[0] == start, "this tokenizer adds a turn marker by itself when asked to"
    assert marked.encode("the sky").tolist() == text.encode("the sky").tolist(), "a rendered prompt is encoded as it is: the template wrote its markers"
    saved = _text_directory(tmp_path / "saved", saved_cut_and_padded=True)
    settings = json.loads((saved / "tokenizer.json").read_text())
    assert settings["truncation"]["max_length"] == 3 and settings["padding"]["strategy"] == {"Fixed": 8}, "this tokenizer.json cuts and pads when asked nothing"
    whole = TextIO.from_checkpoint(str(saved))
    for sample in ("why is the sky blue", "the sky"):  # longer than the saved limit, shorter than the saved padding
        assert whole.encode(sample).tolist() == text.encode(sample).tolist(), "a prompt is encoded whole and unpadded, whatever the file was saved with"
    assert whole.encode_chat([{"role": "user", "content": "why is the sky blue"}]).tolist() == ids.tolist()
    (directory / "generation_config.json").unlink()
    (directory / "config.json").write_text(json.dumps({"text_config": {"eos_token_id": 7}}))
    assert TextIO.from_checkpoint(str(directory)).eos_ids == (7,), "without a generation config the end token is the model config's"
    for wrong in ("248046", True, 7.0, [], [7, "8"], -1):  # a string would be read letter by letter, true as the id 1
        (directory / "config.json").write_text(json.dumps({"eos_token_id": wrong}))
        with pytest.raises(ValueError, match=r"--model checkpoint: eos_token_id in config.json is .* where a token id or a list of token ids is expected"):
            TextIO.from_checkpoint(str(directory))
        (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": wrong}))
        with pytest.raises(ValueError, match="--model checkpoint: eos_token_id in generation_config.json is "):
            TextIO.from_checkpoint(str(directory))
        (directory / "generation_config.json").unlink()
    (directory / "config.json").write_text(json.dumps({"text_config": [1]}))
    with pytest.raises(ValueError, match="no end-token id there"):
        TextIO.from_checkpoint(str(directory))
    (directory / "config.json").write_text(json.dumps({"eos_token_id": 7}))
    (directory / "chat_template.jinja").write_bytes(b"{{ messages[0].content }}\xff")
    with pytest.raises(ValueError, match="--model checkpoint: chat_template.jinja is not UTF-8 text") as refusal:
        TextIO.from_checkpoint(str(directory))
    assert str(tmp_path) not in str(refusal.value)


def test_a_checkpoints_text_is_encoded_for_its_ids_alone_and_anew_at_every_call(tmp_path):
    """``TextIO.encode`` asks the library for the ids of a text and for nothing else: no offsets come back with them.  The ids
    are those of the library's entry that keeps offsets, on every kind of text a prompt holds, also with a normalizer and a
    splitting pattern in front of the model.  A text is encoded at every call: the second request for a text reaches the
    library as the first did."""
    pytest.importorskip("jinja2")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import normalizers, pre_tokenizers

    from model_samples import TextIO

    plain = _text_directory(tmp_path / "plain")
    split = _text_directory(tmp_path / "split")  # the same files, with a normalizer and a pattern that isolates digits and blanks
    tokenizer = tokenizers.Tokenizer.from_file(str(split / "tokenizer.json"))
    tokenizer.normalizer = normalizers.NFC()
    pattern = pre_tokenizers.Split(tokenizers.Regex(r"\p{N}|\s+|[^\s\p{N}]+"), behavior="isolated")
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([pattern, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tokenizer.save(str(split / "tokenizer.json"))
    chat = [{"role": "system", "content": "the sky"}, {"role": "user", "content": "why is the sky blue"}]
    samples = (
        "",
        "why is the sky blue",
        "the sky is blue because air scatters blue light\n\n" * 300,  # a long prompt: thousands of ids
        "12 skies, 3.5 blue; 1999-12-31\t\n  \r\n",
        "naïve café 日本 🙂 – ‘sky’",
        "cafe\u0301 nai\u0308ve",  # letters followed by combining marks: a normalizer composes them
        "<think>\nscatter\n</think>\n\nblue<|im_end|>\n<|im_start|>user\n",
    )
    for directory in (plain, split):
        text = TextIO.from_checkpoint(str(directory))
        library = text._tokenizer
        prompt = text.render_chat(chat)
        for sample in (*samples, prompt):
            ids = text.encode(sample)
            assert ids.dtype == torch.int32 and ids.dim() == 1
            assert ids.tolist() == library.encode(sample, add_special_tokens=False).ids, "the ids of the entry that keeps offsets"
        assert text.encode(samples[2]).numel() > 2000
        asked = []  # per call of an encoding entry of the library: what it was handed, and the encodings it handed back

        class Watched:
            def __getattr__(self, name):
                entry = getattr(library, name)
                if not name.startswith("encode"):
                    return entry

                def watched(texts, *args, **kwargs):
                    result = entry(texts, *args, **kwargs)
                    asked.append((texts, result if isinstance(result, list) else [result]))
                    return result

                return watched

        text._tokenizer = Watched()
        first, second = text.encode(prompt), text.encode(prompt)
        text._tokenizer = library
        assert first.tolist() == second.tolist() and first.numel() > 8
        assert len(asked) == 2, "one call of the library per call: the second request for a text is encoded as the first was, nothing of it is kept"
        for texts, encodings in asked:
            assert texts in (prompt, [prompt]) and len(encodings) == 1 and encodings[0].ids == first.tolist(), "the whole text, once"
            assert set(encodings[0].offsets) == {(0, 0)}, "the library is asked for the ids alone: no offsets come back with them"


def test_a_directory_without_its_text_files_and_a_missing_package_are_told_apart(tmp_path, monkeypatch):
    pytest.importorskip("jinja2")
    from model_samples import TextIO

    directory = _text_directory(tmp_path / "checkpoint")
    (directory / "chat_template.jinja").unlink()
    with pytest.raises(ValueError, match="--model checkpoint: no chat template there") as refusal:
        TextIO.from_checkpoint(str(directory))
    assert str(tmp_path) not in str(refusal.value), "the directory's own name, never a path"
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages[0].content }}!"}))
    assert TextIO.from_checkpoint(str(directory)).render_chat([{"role": "user", "content": "hi"}]) == "hi!", "the template may live in the tokenizer's config"
    (directory / "chat_template.jinja").write_text("{{ messages[0].content }}?")
    assert (
        TextIO.from_checkpoint(str(directory)).render_chat([{"role": "user", "content": "hi"}]) == "hi?"
    ), "the template file comes first where both are there"
    for content in ("{% if %}", "{% generation %}x{% endgeneration %}"):  # a syntax error; a tag this environment does not have
        (directory / "chat_template.jinja").write_text(content)
        with pytest.raises(ValueError, match=re.escape("--model checkpoint: the chat template does not compile (")):
            TextIO.from_checkpoint(str(directory))
    (directory / "chat_template.jinja").unlink()
    (directory / "tokenizer_config.json").write_text("{not json")
    with pytest.raises(ValueError, match=re.escape("--model checkpoint: tokenizer_config.json is not a JSON file (")):
        TextIO.from_checkpoint(str(directory))
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages[0].content }}!"}))
    (directory / "generation_config.json").unlink()
    with pytest.raises(ValueError, match="no end-token id there"):
        TextIO.from_checkpoint(str(directory))
    (directory / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match=r"--model checkpoint: tokenizer.json is not a tokenizer the tokenizers package reads \(") as refusal:
        TextIO.from_checkpoint(str(directory))
    assert str(tmp_path) not in str(refusal.value)
    (directory / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="--model checkpoint: no tokenizer.json there; a checkpoint directory holds config.json, tokenizer.json, a chat"):
        TextIO.from_checkpoint(str(directory))
    for missing in (tmp_path / "nowhere", directory / "generation_config.json", "some-org/Some-Model"):
        with pytest.raises(
            ValueError, match=r"not a directory on local disk; pass a checkpoint directory \(a hub name is not fetched: nothing is downloaded; "
        ) as refusal:
            TextIO.from_checkpoint(str(missing))
        assert str(tmp_path) not in str(refusal.value) and f"--model {Path(str(missing)).name}:" in str(refusal.value)
        assert "README" in str(refusal.value), "the refusal points at where a checkpoint comes from"
    monkeypatch.setitem(sys.modules, "tokenizers", None)  # as if the package were not installed
    with pytest.raises(NotImplementedError, match=r"tokenizers and jinja2 packages .*: pip install -r samples/models/requirements.txt"):
        TextIO.from_checkpoint(str(directory))


def test_the_requirement_file_has_lower_bounds_a_validated_list_and_an_update_entry():
    lines = (MODELS / "requirements.txt").read_text().splitlines()
    assert lines[0] == "# Sample-only dependencies; not part of cudnn-frontend's runtime package."
    required = {}
    for line in lines:
        if line and not line.startswith("#"):
            name, bound = re.fullmatch(r"([a-z0-9_-]+)>=([0-9][0-9.]*)", line).groups()
            required[name] = tuple(int(n) for n in bound.split("."))
    assert set(required) == {"tokenizers", "jinja2", "safetensors"}, "lower bounds only: PyTorch itself requires jinja2, an exact pin would fight it"
    validated = next(line for line in lines if line.startswith("# Validated with:"))
    for name, bound in required.items():
        version = re.search(rf"{name} ([0-9.]+)", validated)
        assert version, f"the validated list names {name}"
        assert tuple(int(n) for n in version.group(1).split(".")) >= bound, f"{name}: the validated version is not below the lower bound"
    dependabot = (REPO / ".github" / "dependabot.yml").read_text()
    assert re.search(r'package-ecosystem: "?pip"?\n\s+directory: "?/samples/models"?\n', dependabot), "dependency updates watch samples/models/requirements.txt"


# --------------------------------------------------------------------------- a request body and its options

CHAT = [{"role": "user", "content": "hi"}]
#: a request body as a chat client sends it: the fields review of the first design named, and one no sample knows
CLIENT_BODY = {
    "model": "some-org/tiny-checkpoint",
    "messages": CHAT,
    "stream": True,
    "max_completion_tokens": 6,
    "seed": 7,
    "n": 1,
    "top_p": 1,
}
#: for every field of ``serving_options.NEUTRAL`` one value that would change the output: each is refused by name
REFUSED = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 20,
    "min_p": 0.05,
    "n": 2,
    "best_of": 4,
    "use_beam_search": True,
    "length_penalty": 2.0,
    "frequency_penalty": 0.5,
    "presence_penalty": -1,
    "repetition_penalty": 1.1,
    "logit_bias": {"17": -100},
    "logits_processors": [{"qualname": "my.Processor"}],
    "bad_words": ["sky"],
    "allowed_token_ids": [1, 2, 3],
    "watermarking": True,
    "stop": ["\n\n"],
    "include_stop_str_in_output": True,
    "stop_token_ids": [7],
    "ignore_eos": True,
    "min_tokens": 8,
    "repetition_detection": {"max_pattern_size": 4},
    "thinking_token_budget": 128,
    "include_reasoning": False,
    "logprobs": True,
    "top_logprobs": 5,
    "prompt_logprobs": 3,
    "logprob_token_ids": [5, 9],
    "echo": True,
    "skip_special_tokens": False,
    "spaces_between_special_tokens": False,
    "response_format": {"type": "json_object"},
    "structured_outputs": {"regex": "a+"},
    "structural_tag": '{"type": "structural_tag"}',
    "guided_json": {"type": "object"},
    "guided_regex": "a+",
    "guided_choice": ["yes", "no"],
    "guided_grammar": "root ::= answer",
    "tool_choice": "required",
    "function_call": {"name": "weather"},
    "functions": [{"name": "weather"}],
    "add_generation_prompt": False,
    "continue_final_message": True,
    "add_special_tokens": True,
    "chat_template": "{{ messages[0].content }}",
    "documents": [{"text": "a page"}],
    "truncate_prompt_tokens": 128,
    "reasoning_effort": "low",
    "extra_body": {"top_k": 20, "temperature": 0.7},
}
#: What the area guide lists as left out of a model sample, and the fields of a request that ask for it: the names of the
#: public chat request and of the sampling parameters commonly sent with it.  Each is a row of the table.
LEFT_OUT = {
    "sampling": ("temperature", "top_p", "top_k", "min_p", "n", "best_of", "use_beam_search", "length_penalty", "watermarking"),
    "stop strings": ("stop", "include_stop_str_in_output", "stop_token_ids", "repetition_detection"),
    "constrained output": ("response_format", "structured_outputs", "structural_tag", "guided_json", "guided_regex", "guided_choice", "guided_grammar"),
    "logit processors": ("logits_processors", "logit_bias", "bad_words", "allowed_token_ids", "thinking_token_budget"),
    "parsing of the output": ("tool_choice", "function_call", "functions", "include_reasoning"),
    "another prompt than the template's": ("add_generation_prompt", "continue_final_message", "add_special_tokens", "chat_template", "documents"),
    "fields a client library did not put into the body": ("extra_body",),
}


def test_a_request_body_as_a_client_sends_it_is_answered_field_by_field():
    """Every field of a body lands in exactly one class -- read, stated, not used, neutral, or not known -- and the line
    a run prints names each; a list of messages has nothing to answer."""
    import serving_options

    classes = [set(serving_options.READ), {"model"}, set(serving_options.UNUSED), set(serving_options.NEUTRAL)]
    assert sum(len(c) for c in classes) == len(set().union(*classes)), "no field is in two classes"
    assert set(serving_options.LIMITS) <= set(serving_options.READ) and {"seed", "stream"} <= set(serving_options.UNUSED)
    request = serving_options.parse_request(dict(CLIENT_BODY), "--messages body.json", checkpoint="tiny-checkpoint")
    assert (request.messages, request.tools, request.options) == (CHAT, None, {})
    assert (request.max_tokens, request.limit_field, request.shown) == (6, "max_completion_tokens", "--messages body.json")
    assert request.line() == (
        "--messages body.json: a chat request body. Read: messages (1), max_completion_tokens 6. "
        'model ".../tiny-checkpoint": names the checkpoint directory. '
        "Not used: stream true (the text goes where the command line says, as it is generated unless --no-stream); "
        "seed 7 (token choice is greedy, nothing is drawn). "
        "At the value that changes nothing: n 1, top_p 1."
    )
    other = serving_options.parse_request({"model": "gpt-4o", "messages": CHAT, "max_tokens": 9}, "--messages -", checkpoint="tiny-checkpoint")
    assert (other.max_tokens, other.limit_field) == (9, "max_tokens")
    assert 'model "gpt-4o": not the name of the checkpoint directory; the run decodes the one it was given, tiny-checkpoint.' in other.line()
    full = {
        "messages": CHAT,
        "tools": [WEATHER],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 5,
        "max_completion_tokens": 5,
        "user": "u-1",
        "service_tier": "auto",
        "parallel_tool_calls": False,
        "frobnicate": [1, 2],
        "audio": None,
        "seed": None,
    }
    request = serving_options.parse_request(full, "--messages full.json")
    assert (request.tools, request.options, request.max_tokens, request.limit_field) == ([WEATHER], {"enable_thinking": False}, 5, "max_tokens")
    line = request.line()
    assert "Read: messages (1), tools (1), chat_template_kwargs (enable_thinking), max_tokens 5, max_completion_tokens 5." in line
    assert (
        "Not used: user (one process: there is no account); service_tier (one process: there is no queue); "
        "parallel_tool_calls (the output is text: tool calls in it are not parsed)."
    ) in line
    assert "u-1" not in line and '"auto"' not in line, "a field that is not used is named; what somebody wrote into it is not printed back"
    assert line.endswith("Not known to this sample and ignored: frobnicate."), "a field no sample knows is printed, not refused and not swallowed"
    assert "audio" not in line and "seed" not in line and "model" not in line, "null is the field left out"
    for messages_only in (CHAT, {"messages": CHAT}):
        request = serving_options.parse_request(messages_only, "--messages chat.json")
        assert request.messages == CHAT and request.max_tokens is None
        assert request.line() == ("" if isinstance(messages_only, list) else "--messages chat.json: a chat request body. Read: messages (1).")
    prompt = serving_options.prompt_request("Why?", "--prompt 1")
    assert (prompt.messages, prompt.tools, prompt.options, prompt.max_tokens, prompt.line()) == ([{"role": "user", "content": "Why?"}], None, {}, None, "")


def test_the_test_names_a_refused_value_for_every_field_that_has_a_neutral_one():
    import serving_options

    assert set(REFUSED) == set(serving_options.NEUTRAL), "a field added to the table comes with a value this module refuses it at"
    for name, (values, reason) in serving_options.NEUTRAL.items():
        assert isinstance(values, tuple) and reason and reason[0].islower() and not reason.endswith("."), name


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_field_that_would_change_the_output_is_accepted_at_its_neutral_values_and_refused_by_name_elsewhere(name):
    import serving_options

    values, reason = serving_options.NEUTRAL[name]
    for value in (*values, None):
        request = serving_options.parse_request({"messages": CHAT, name: value}, "--messages body.json")
        said = request.line()
        if value is None:
            assert said == "--messages body.json: a chat request body. Read: messages (1).", "null is the field left out"
        else:
            assert f"At the value that changes nothing: {name} {json.dumps(value)}." in said
    accepted = ", ".join([json.dumps(value) for value in values] + ["null"])
    sentence = (
        f'--messages body.json: "{name}": {json.dumps(REFUSED[name])} would change the output and is not served: {reason}. '
        f"Accepted: {accepted}, or the field left out"
    )
    with pytest.raises(ValueError) as refusal:
        serving_options.parse_request({"messages": CHAT, name: REFUSED[name]}, "--messages body.json")
    assert str(refusal.value) == sentence


def test_a_neutral_value_is_held_by_its_kind():
    """``true`` is not 1 and "0" is not 0: a value of another kind than the neutral one is refused; a whole number and its
    floating-point spelling are the same value."""
    import serving_options

    for name, value in (
        ("temperature", 0.0),
        ("top_p", 1.0),
        ("n", 1.0),
        ("top_k", -1),
        ("logit_bias", {}),
        ("stop", []),
        ("response_format", {"type": "text"}),
    ):
        assert serving_options.parse_request({"messages": CHAT, name: value}, "--messages b.json").line().endswith(f"{name} {json.dumps(value)}.")
    for name, value in (
        ("n", True),
        ("temperature", False),
        ("temperature", "0"),
        ("top_p", "1"),
        ("stop", ""),
        ("stop", "</s>"),
        ("logprobs", 0),
        ("ignore_eos", 0),
        ("response_format", {"type": "text", "strict": True}),
        ("tool_choice", "none"),
        ("tool_choice", {"type": "function", "function": {"name": "weather"}}),
    ):
        with pytest.raises(ValueError, match=re.escape(f'"{name}": {json.dumps(value)} would change the output and is not served: ')):
            serving_options.parse_request({"messages": CHAT, name: value}, "--messages b.json")
    long = {"messages": CHAT, "logit_bias": {str(i): -100 for i in range(40)}}
    with pytest.raises(ValueError) as refusal:
        serving_options.parse_request(long, "--messages b.json")
    assert '"logit_bias": {"0": -100, ' in str(refusal.value) and "... would change the output" in str(refusal.value), "a long value is cut where it is shown"


def test_a_field_that_asks_for_what_a_sample_leaves_out_is_a_row_of_the_table():
    """Stop strings, constrained output, logit processors, parsing of the output: what a model sample leaves out.  A
    request field that asks for one of them is a row of the table, under every name a client sends it, and is refused by
    name; a field no row names is printed and ignored."""
    import serving_options

    for feature, names in LEFT_OUT.items():
        for name in names:
            assert name in serving_options.NEUTRAL, f"{name} asks for {feature}: a row of the table, not a field the sample does not know"
            with pytest.raises(ValueError, match=re.escape(f'--messages body.json: "{name}": ')):
                serving_options.parse_request({"messages": CHAT, name: REFUSED[name]}, "--messages body.json")
    # a client library's keyword for the fields it adds: what stands in it would be decoded without, so it is refused whole
    with pytest.raises(ValueError) as refusal:
        serving_options.parse_request({"messages": CHAT, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}, "--messages body.json")
    assert '"extra_body": ' in str(refusal.value) and str(refusal.value).endswith("Accepted: {}, null, or the field left out")
    assert serving_options.parse_request({"messages": CHAT, "extra_body": {}}, "--messages body.json").line().endswith("extra_body {}.")
    # outside the table: printed, by its name, and ignored -- the sample cannot say what such a field would change
    line = serving_options.parse_request({"messages": CHAT, "frobnicate": 1, "cache_salt": "x"}, "--messages body.json").line()
    assert line.endswith("Not known to this sample and ignored: frobnicate, cache_salt.")


def test_the_line_of_a_request_body_prints_names_and_the_values_the_table_knows_and_no_path(tmp_path):
    """What a run prints of a body: of ``model`` the last part (a model that is a directory is named by its
    path); of a field that is not used its name, and its value only where that is a number or a boolean; a name that is
    not a plain word as a JSON string, so that a line break in it cannot put a line of its own into the run."""
    import serving_options

    def said(body, checkpoint="tiny-checkpoint"):
        return serving_options.parse_request({"messages": CHAT, **body}, "--messages body.json", checkpoint=checkpoint).line()

    for model in (
        "/data/models/secret-project/tiny-checkpoint",
        "/data/models/secret-project/tiny-checkpoint/",
        "  /data/models/secret-project/tiny-checkpoint  ",
        "C:\\models\\secret-project\\tiny-checkpoint",
        "some-org/tiny-checkpoint",
    ):
        line = said({"model": model})
        assert line.endswith('model ".../tiny-checkpoint": names the checkpoint directory.'), model
        assert "secret-project" not in line and "some-org" not in line, "what stands in front of the last part is not printed"
    for whole in ("tiny-checkpoint", "tiny-checkpoint/", " tiny-checkpoint "):
        assert said({"model": whole}).endswith('model "tiny-checkpoint": names the checkpoint directory.'), whole
    other = said({"model": "/srv/weights/other-model"})
    assert other.endswith('model ".../other-model": not the name of the checkpoint directory; the run decodes the one it was given, tiny-checkpoint.')
    assert "/srv" not in other
    assert said({"model": "/srv/" + "m" * 80}).count("m" * 51 + "...:") == 1, "a long last part is cut where it is shown"
    for no_name in ("/", "//", " / ", "\\"):
        with pytest.raises(ValueError, match=re.escape(f'--messages body.json: "model": {json.dumps(no_name)} is not a name')):
            said({"model": no_name})
    # a field that is not used: its name and the reason; the value only of the two the table knows as a number and a boolean
    line = said(
        {
            "user": "alice@example.com",
            "metadata": {"ticket": "T-1234", "folder": str(tmp_path)},
            "store": True,
            "service_tier": "flex",
            "stream_options": {"include_usage": True},
            "parallel_tool_calls": True,
            "seed": 1234,
            "stream": False,
        }
    )
    assert line.endswith(
        "Not used: user (one process: there is no account); metadata (one process: nothing is stored); store (one process: nothing is stored); "
        "service_tier (one process: there is no queue); stream_options (one process: there is no response to shape); "
        "parallel_tool_calls (the output is text: tool calls in it are not parsed); seed 1234 (token choice is greedy, nothing is drawn); "
        "stream false (the text goes where the command line says, as it is generated unless --no-stream)."
    )
    for written in ("alice@example.com", "T-1234", str(tmp_path), "flex", "include_usage"):
        assert written not in line, written
    assert said({"seed": "a\n[00] PASS"}).count("\n") == 0, "a value that is shown is shown as JSON: a line break in it is escaped"
    # names: a plain word as it stands, anything else as a JSON string
    forged = "x\n[00] PASS"
    line = said({forged: 1, "frobnicate": 2, "a b": 3, "chat_template_kwargs": {forged: 4, "enable_thinking": False}, "n" * 61: 5})
    assert "\n" not in line, "one line, whatever a field is called"
    assert 'chat_template_kwargs (enable_thinking, "x\\n[00] PASS")' in line
    assert line.endswith('Not known to this sample and ignored: "x\\n[00] PASS", frobnicate, "a b", "' + "n" * 56 + "....")


def test_what_else_a_request_body_can_get_wrong_each_with_its_own_sentence():
    import serving_options

    def refused(body):
        with pytest.raises(ValueError) as refusal:
            serving_options.parse_request(body, "--messages body.json", checkpoint="tiny-checkpoint")
        return str(refusal.value)

    for wrong in (0, -3, 2.5, "8", True, [8]):
        for name in serving_options.LIMITS:
            said = refused({"messages": CHAT, name: wrong})
            assert said == f'--messages body.json: "{name}": {json.dumps(wrong)} is not a limit of new tokens; it takes a positive whole number'
    assert refused({"messages": CHAT, "max_tokens": 5, "max_completion_tokens": 9}) == (
        '--messages body.json: "max_tokens": 5 and "max_completion_tokens": 9 are two limits of new tokens that differ; a request has one'
    )
    for wrong in (3, "", "  ", ["a"], {"id": "a"}):
        assert refused({"messages": CHAT, "model": wrong}) == f'--messages body.json: "model": {json.dumps(wrong)} is not a name'
    for wrong in (1, 0, "true", "yes"):
        assert refused({"messages": CHAT, "stream": wrong}) == f'--messages body.json: "stream": {json.dumps(wrong)} is neither true nor false'
    # the shape of the request itself: the helper layer's sentences, under the name the run shows
    assert refused({"max_tokens": 5}) == '--messages body.json: needs a list of messages, or an object with "messages"; every message has a "role"'
    assert refused("hi").startswith("--messages body.json: needs a list of messages")
    assert refused({"messages": CHAT, "tools": {"name": "x"}}) == '--messages body.json: "tools" is a list of JSON tool schemas'
    assert refused({"messages": CHAT, "chat_template_kwargs": [1]}) == '--messages body.json: "chat_template_kwargs" is an object'
    # a refusal comes before anything else is said: the first field that would change the output ends the reading
    assert '"temperature": 1' in refused({"messages": CHAT, "seed": 3, "temperature": 1, "n": 4}) and '"n": 4' in refused({"messages": CHAT, "n": 4})


def test_a_request_is_read_from_a_file_or_from_standard_input(tmp_path, monkeypatch):
    import serving_options
    from model_samples import load_messages

    (tmp_path / "body.json").write_text(json.dumps(CLIENT_BODY))
    from_file = serving_options.read_request(str(tmp_path / "body.json"), "tiny-checkpoint")
    assert from_file.shown == "--messages body.json" and from_file.max_tokens == 6 and str(tmp_path) not in from_file.line()
    assert load_messages(str(tmp_path / "body.json")) == (CHAT, None, {}), "the helper layer reads the same file for what a template is given"
    from_stdin = serving_options.read_request("-", "tiny-checkpoint", stdin=io.StringIO(json.dumps(CLIENT_BODY)))
    assert from_stdin.shown == "--messages -" and from_stdin.line() == from_file.line().replace("--messages body.json", "--messages -")
    assert serving_options.read_request("-", stdin=io.StringIO(json.dumps(CHAT))).messages == CHAT, "a list of messages on standard input"
    for content, sentence in (
        ("", "--messages -: standard input is empty; pipe a request body or a list of messages into the sample"),
        ("  \n", "--messages -: standard input is empty; pipe a request body or a list of messages into the sample"),
        ('{"messages": [', "--messages -: standard input does not hold JSON (Expecting value: line 1 column 15 (char 14))"),
        ('{"messages": [{"role": "user", "content": "hi"}], "n": 3}', '--messages -: "n": 3 would change the output and is not served: '),
    ):
        with pytest.raises(ValueError, match=re.escape(sentence)):
            serving_options.read_request("-", stdin=io.StringIO(content))

    class Closed:
        def read(self):
            raise OSError(9, "Bad file descriptor")

    with pytest.raises(ValueError, match=re.escape("--messages -: standard input cannot be read (Bad file descriptor)")):
        serving_options.read_request("-", stdin=Closed())
    with monkeypatch.context() as patched:  # closed before the process started (<&-): the interpreter has None in its place
        patched.setattr(sys, "stdin", None)
        with pytest.raises(ValueError) as refusal:
            serving_options.read_request("-")
    assert str(refusal.value) == "--messages -: standard input is closed; pipe a request body or a list of messages into the sample"
    (tmp_path / "malformed.json").write_text('{"messages": [')
    for name, sentence in (("missing.json", "cannot be read (No such file or directory)"), ("malformed.json", "not a JSON file (Expecting")):
        with pytest.raises(ValueError, match=re.escape(f"--messages {name}: {sentence}")) as refusal:
            serving_options.read_request(str(tmp_path / name))
        assert str(tmp_path) not in str(refusal.value), "the file's own name, never a path"
    (tmp_path / "sampled.json").write_text(json.dumps({"messages": CHAT, "temperature": 0.6, "top_p": 0.95}))
    with pytest.raises(ValueError, match=re.escape('--messages sampled.json: "temperature": 0.6 would change the output and is not served: ')):
        serving_options.read_request(str(tmp_path / "sampled.json"))


def test_the_limit_of_new_tokens_of_a_request_is_held_against_the_context_before_anything_is_loaded():
    """Which limit applies -- ``--force-tokens``, the request's own, ``--max-tokens``, the default -- and the context a
    prompt and its new tokens share: a limit somebody asked for that does not fit is an error, the default is cut."""
    import serving_options

    assert (serving_options.MAX_TOKENS, serving_options.MAX_MODEL_LEN) == (256, 2051)
    plain = serving_options.prompt_request("hi", "--prompt 1")
    body = serving_options.parse_request({"messages": CHAT, "max_completion_tokens": 40}, "--messages body.json")
    assert serving_options.new_tokens(plain, 58, 2051) == (256, "")
    assert serving_options.new_tokens(plain, 58, 2051, flag=12) == (12, "")
    assert serving_options.new_tokens(body, 58, 2051) == (40, "")
    assert serving_options.new_tokens(body, 58, 2051, flag=40) == (40, ""), "the flag and the request agree: nothing to say"
    assert serving_options.new_tokens(body, 58, 2051, flag=12) == (
        40,
        '--messages body.json: its own "max_completion_tokens": 40 applies, not --max-tokens 12: the flag is the limit of a request that names none',
    )
    assert "not --max-new-tokens 12:" in serving_options.new_tokens(body, 58, 2051, flag=12, flag_name="--max-new-tokens")[1], "the spelling that was typed"
    assert serving_options.new_tokens(plain, 58, 2051, forced=32) == (32, "")
    assert serving_options.new_tokens(body, 58, 2051, flag=None, forced=32) == (
        32,
        '--messages body.json: its "max_completion_tokens": 40 does not apply beside --force-tokens 32, which decodes exactly 32 tokens',
    )
    # the context: positions 1 .. max_model_len hold the prompt and the new tokens
    assert serving_options.new_tokens(plain, 1795, 2051) == (256, ""), "1,795 + 256 = 2,051: the default fits exactly"
    assert serving_options.new_tokens(plain, 1796, 2051) == (
        255,
        "--prompt 1: up to 255 new tokens, not the default 256: 1,796 prompt tokens leave that many positions under --max-model-len 2,051",
    )
    assert serving_options.new_tokens(plain, 2050, 2051)[0] == 1
    assert serving_options.new_tokens(plain, 58, 2051, flag=1993) == (1993, ""), "58 + 1,993 = 2,051"
    for arguments, source in (
        ({"flag": 1994}, "--max-tokens 1994"),
        ({"flag": 1994, "flag_name": "--max-new-tokens"}, "--max-new-tokens 1994"),
        ({"forced": 1994}, "--force-tokens 1994"),
    ):
        with pytest.raises(ValueError) as refusal:
            serving_options.new_tokens(plain, 58, 2051, **arguments)
        assert str(refusal.value) == (
            f"--prompt 1: 58 prompt tokens + 1,994 new tokens ({source}) are 2,052 positions and --max-model-len is 2,051; "
            "ask for at most 1,993 new tokens, or raise --max-model-len"
        )
    with pytest.raises(ValueError) as refusal:
        serving_options.new_tokens(body, 58, 64)
    assert str(refusal.value) == (
        '--messages body.json: 58 prompt tokens + 40 new tokens ("max_completion_tokens": 40 of the request) are 98 positions and '
        "--max-model-len is 64; ask for at most 6 new tokens, or raise --max-model-len"
    )
    for prompt_tokens in (2051, 2052, 4000):
        with pytest.raises(ValueError) as refusal:
            serving_options.new_tokens(plain, prompt_tokens, 2051, flag=1)
        assert str(refusal.value) == (
            f"--prompt 1: the prompt is {prompt_tokens:,} tokens and --max-model-len is 2,051: a prompt and its new tokens share the context, "
            "and no position is left for a new token; raise --max-model-len"
        )


def test_the_decoding_rule_is_said_beside_the_checkpoints_own_generation_settings(tmp_path):
    pytest.importorskip("jinja2")
    import serving_options
    from model_samples import TextIO
    from model_samples.text_io import SAMPLING_SETTINGS

    assert TextIO.synthetic(300).generation_defaults == {}
    directory = _text_directory(tmp_path / "checkpoint")
    assert TextIO.from_checkpoint(str(directory)).generation_defaults == {"do_sample": True}, "what the file names, and nothing it does not"
    settings = {"eos_token_id": 7, "do_sample": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95, "pad_token_id": 0, "transformers_version": "5.0"}
    (directory / "generation_config.json").write_text(json.dumps(settings))
    defaults = TextIO.from_checkpoint(str(directory)).generation_defaults
    assert defaults == {"do_sample": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95} and set(defaults) <= set(SAMPLING_SETTINGS)
    assert list(defaults) == ["do_sample", "temperature", "top_k", "top_p"], "in the order of SAMPLING_SETTINGS, whatever the file's"
    assert serving_options.greedy_line(defaults) == (
        "greedy decoding: the token of the largest logit at every step; the checkpoint's own generation settings "
        "(do_sample true, temperature 1.0, top_k 20, top_p 0.95 in generation_config.json) are not applied"
    )
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": 7, "temperature": None, "repetition_penalty": 1.05}))
    defaults = TextIO.from_checkpoint(str(directory)).generation_defaults
    assert defaults == {"repetition_penalty": 1.05}, "null is a setting the file does not make"
    assert "(repetition_penalty 1.05 in generation_config.json) are not applied" in serving_options.greedy_line(defaults)
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": 7}))
    assert serving_options.greedy_line(TextIO.from_checkpoint(str(directory)).generation_defaults) == (
        "greedy decoding: the token of the largest logit at every step (the checkpoint's generation_config.json names no sampling setting)"
    )


def test_the_first_token_line_counts_decode_steps_and_states_no_time():
    import serving_options

    one = serving_options.first_token_line([("--prompt 1", 58)])
    assert one == (
        "first token: a prompt goes through the decode step, one step per prompt token (--prompt-route decode-step, the default: no prefill kernel on "
        "this route): 58 decode steps before the first new token of --prompt 1, as long as 58 new tokens take. "
        "No text is written until then; the first token line of the report has the time"
    )
    several = serving_options.first_token_line([("--prompt 1", 58), ("--messages body.json", 1204), ("--messages -", 7)])
    assert (
        "58 decode steps before the first new token of --prompt 1, as long as 58 new tokens take; 1,204 of --messages body.json; 7 of --messages -. " in several
    )
    assert not re.search(r"\d\s*(?:s|ms|seconds)\b", one + several), "a count, never a time: the report measures it"


class _Recorder:
    """A stand-in for standard output that records what it is handed and when it is flushed.  Its ``fail_at``-th write
    fails with ``error``, once: a write after it would be recorded again."""

    def __init__(self, events=None, fail_at=None, error=None):
        self.events = [] if events is None else events
        self.fail_at, self.error, self.writes = fail_at, error, 0

    def write(self, text):
        self.writes += 1
        if self.writes == self.fail_at:
            raise self.error
        self.events.append(("text", text))

    def flush(self):
        self.events.append(("flush",))


def test_where_the_generated_text_goes(tmp_path, monkeypatch):
    """Standard output or a file, piece by piece or once; a destination that stops taking text is remembered and not
    written to again; a later sequence count of a run writes nothing and says whether its text is the first count's."""
    import serving_options

    out = _Recorder()
    sink = serving_options.TextSink(stream=out)
    assert (sink.name, sink.streamed, sink.error) == ("stdout", True, "")
    assert sink.announced() == "the text of sequence 0 goes to stdout as it is generated, the report follows"
    for piece in ("The", "", " sky", "\n"):
        sink.write(piece)
    assert out.events == [
        ("text", "The"),
        ("flush",),
        ("text", " sky"),
        ("flush",),
        ("text", "\n"),
        ("flush",),
    ], "every piece is flushed; an empty one is not written"
    assert sink.reported() == "written to stdout as it was generated"
    once = serving_options.TextSink(streamed=False, stream=_Recorder())
    assert once.announced() == "the report follows, then the text of sequence 0 goes to stdout; the text is not streamed"
    assert once.reported() == "goes to stdout after this report"
    target = tmp_path / "answers" / "answer.txt"
    target.parent.mkdir()
    file = serving_options.TextSink(str(target))
    assert file.name == "answer.txt" and "answer.txt as it is generated" in file.announced() and str(tmp_path) not in file.announced() + file.reported()
    assert not target.exists(), "nothing is created before there is text"
    target.write_text("the answer of an earlier run\n")  # what the file held is replaced, not added to
    file.write("naïve ")
    assert target.read_text(encoding="utf-8") == "naïve ", "a piece is on disk when write() returns"
    file.write("café 🙂\n")
    file.close()
    file.close()
    assert target.read_bytes() == "naïve café 🙂\n".encode("utf-8") and file.error == ""
    for error, said in (
        (OSError(errno.EPIPE, PIPE), PIPE),
        (OSError(28, "No space left on device"), "No space left on device"),
        (
            UnicodeEncodeError("ascii", "é", 0, 1, "ordinal not in range(128)"),
            "'ascii' codec can't encode character '\\xe9' in position 0: ordinal not in range(128)",
        ),
    ):
        out = _Recorder(fail_at=2, error=error)
        sink = serving_options.TextSink(stream=out)
        for piece in ("a", "b", "c"):
            sink.write(piece)
        assert sink.error == said and out.events == [
            ("text", "a"),
            ("flush",),
        ], "after a failed write nothing more is written, although the stream would take it"
        assert sink.reported() == f"could not be written to stdout ({said})"
    gone = serving_options.TextSink(str(tmp_path / "no-such-folder" / "answer.txt"))
    gone.write("text")
    gone.close()
    assert gone.error == "No such file or directory" and gone.reported() == "could not be written to answer.txt (No such file or directory)"
    unnamed = serving_options.TextSink("")  # a file flag that was given an empty name is a file all the same, never standard output
    unnamed.write("text")
    assert unnamed.error == "No such file or directory" and unnamed.name != "stdout" and "stdout" not in unnamed.reported()
    # a standard output that was closed before the process started (>&-): the interpreter has None in its place
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdout", None)
        closed = serving_options.TextSink()
        for piece in ("a", "b"):
            closed.write(piece)
    assert closed.error == "standard output is closed" and closed.reported() == "could not be written to stdout (standard output is closed)"
    shut = io.StringIO()
    shut.close()  # and a stream object that was closed under the run
    closed = serving_options.TextSink(stream=shut)
    closed.write("a")
    assert closed.error.startswith("I/O operation on closed file")

    # a request gets one text: the sink of a later sequence count takes nothing, and says whose text the destination holds
    out = _Recorder()
    first = serving_options.TextSink(stream=out)
    first.write("The sky")
    first.write("\n")
    assert first.reported("The sky") == "written to stdout as it was generated"
    first.write("Rayleigh\n")
    assert first.reported("Rayleigh") == "written to stdout as it was generated"
    written = list(out.events)
    later = first.later()
    assert (later.name, later.streamed, later.path) == ("stdout", True, None)
    assert later.announced() == "the report follows; the text of this prompt went to stdout with the first sequence count and is not written again"
    for piece in ("The sky", "\n"):
        later.write(piece)
    assert later.reported("The sky") == "not written again: the same text as with the first sequence count, whose text is the one that went to stdout"
    assert later.reported("Scattering") == "not written again: ANOTHER text than with the first sequence count, whose text is the one that went to stdout"
    assert later.reported("") == "not written again: ANOTHER text than with the first sequence count, whose text is the one that went to stdout"
    assert out.events == written and later.error == "", "a later sequence count writes nothing"
    filed = serving_options.TextSink(str(target), streamed=False).later()
    assert "went to answer.txt with the first sequence count" in filed.announced() and "that went to answer.txt" in filed.reported("x")


def test_a_reader_of_standard_output_that_goes_away_ends_in_no_traceback():
    """``sample | head``: the reader closes the pipe while the run still writes.  The sink remembers it and points the
    descriptor at the null device, so the interpreter's flush at exit has nothing to fail on."""
    code = f"""
import sys
sys.path.insert(0, {str(MODELS)!r})
import serving_options
sink = serving_options.TextSink()
for piece in ("a", "b", "c"):
    sink.write(piece * 100000)
print("left over in the buffer")
sys.stderr.write("SINK ERROR=" + sink.error + "\\n")
"""
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        done = subprocess.run([sys.executable, "-c", code], stdout=write_end, stderr=subprocess.PIPE, text=True, timeout=120)
    finally:
        os.close(write_end)
    assert done.returncode == 0 and done.stderr == f"SINK ERROR={PIPE}\n", done.stderr


def test_silencing_standard_output_keeps_no_descriptor_of_its_own(monkeypatch):
    """The null device is opened to be put where standard output was, and its own descriptor is closed again: where
    there is no descriptor to take it (a replaced stream, here), and where there is one (a child process whose reader
    went away: standard output is the null device afterwards, and the process holds as many descriptors as before)."""
    import serving_options

    def held():
        return len(os.listdir("/proc/self/fd"))

    monkeypatch.setattr(sys, "stdout", io.StringIO())  # a stream with no descriptor behind it
    before = held()
    for _ in range(3):
        serving_options._silence_stdout()
    assert held() == before, "the descriptor of the null device was left open"

    code = f"""
import os, sys
sys.path.insert(0, {str(MODELS)!r})
import serving_options
before = len(os.listdir("/proc/self/fd"))
serving_options._silence_stdout()
serving_options._silence_stdout()
null = os.stat(os.devnull)
now = os.fstat(sys.stdout.fileno())
sys.stderr.write(f"HELD {{len(os.listdir('/proc/self/fd')) - before}} NULL {{(now.st_dev, now.st_ino) == (null.st_dev, null.st_ino)}}\\n")
"""
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        done = subprocess.run([sys.executable, "-c", code], stdout=write_end, stderr=subprocess.PIPE, text=True, timeout=120)
    finally:
        os.close(write_end)
    assert done.returncode == 0 and done.stderr == "HELD 0 NULL True\n", done.stderr


def test_a_standard_stream_that_was_closed_before_the_process_started_ends_in_no_traceback():
    """``sample >&-``, ``<&-``, ``2>&-``: the interpreter then starts with ``None`` where the stream would be.  Three child
    processes, each with one descriptor closed before it starts: the sink remembers a standard output that is not there,
    a read of standard input is a ``ValueError`` in the sample's words, and a line of a run goes nowhere -- not to
    standard output, which is where ``print`` sends what it is handed no stream for."""
    head = f"import sys\nsys.path.insert(0, {str(MODELS)!r})\nimport serving_options\n"
    children = {
        1: head + "sink = serving_options.TextSink()\nsink.write('a')\nsink.write('b')\n"
        "sys.stderr.write(f'stdout={sys.stdout!r} error={sink.error} reported={sink.reported()}\\n')\n",
        0: head + "try:\n    serving_options.read_request('-')\nexcept ValueError as error:\n    sys.stderr.write(f'stdin={sys.stdin!r} {error}\\n')\n",
        2: "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('sample_with_standard_error_closed', {str(MODELS / 'run.py')!r})\n"
        "sample = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(sample)\n"
        "sample._say('[00] a line of the run', 'and a table', flush=True)\nprint(f'stderr={sys.stderr!r}: the text')\n",
    }
    done = {}
    for descriptor, code in children.items():
        done[descriptor] = subprocess.run(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
            preexec_fn=lambda descriptor=descriptor: os.close(descriptor),  # in the child, before the interpreter starts
        )
    assert (done[1].returncode, done[1].stdout, done[1].stderr) == (
        0,
        "",
        "stdout=None error=standard output is closed reported=could not be written to stdout (standard output is closed)\n",
    )
    assert (done[0].returncode, done[0].stdout, done[0].stderr) == (
        0,
        "",
        "stdin=None --messages -: standard input is closed; pipe a request body or a list of messages into the sample\n",
    )
    assert (done[2].returncode, done[2].stdout, done[2].stderr) == (0, "stderr=None: the text\n", ""), "no line of the run in the text"


def _draft(arguments=()) -> list:
    """The arguments of a run with draft tokens: ``--draft-tokens 5`` in front of ``arguments`` -- unless they bring a
    client's object (``--speculative-config``), which selects that kind of run itself, with the count it names."""
    return list(arguments) if "--speculative-config" in arguments else ["--draft-tokens", "5", *arguments]


def _is_the_usage_error(sample, monkeypatch, capsys, arguments, sentence) -> None:
    """``arguments`` are refused while the flags are read: exit code 2, nothing on standard output, and standard error is
    the usage block of the program with ``sentence`` -- whole -- as its last line, under the program's name."""
    monkeypatch.setattr(sys, "argv", ["run.py"])  # the program's name in a usage error is its file's
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        sample._arguments(arguments)
    out, err = capsys.readouterr()
    assert stop.value.code == 2 and out == "" and err.startswith("usage: run.py ") and err.endswith(f"run.py: error: {sentence}\n"), (arguments, err[-400:])


def _sample_script(monkeypatch):
    """The sample's program as a module, for its own functions; what loading it changes in the process leaves with
    the test."""
    monkeypatch.setattr(sys, "path", list(sys.path))  # the program puts its folder, samples/models, on the path
    monkeypatch.setenv("KINETO_LOG_LEVEL", os.environ.get("KINETO_LOG_LEVEL", "6"))  # and sets a default for the profiler's log level
    spec = importlib.util.spec_from_file_location("model_sample_run_serving_options", MODELS / "run.py")
    sample = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sample)
    return sample


def test_the_request_flags_of_the_sample(monkeypatch, capsys):
    """``--max-tokens`` and its older spelling, ``--max-model-len``, ``--temperature``, ``--messages -``, ``--text-out``,
    ``--no-stream``: their defaults, what each applies to, and every refusal by its sentence."""
    import serving_options

    sample = _sample_script(monkeypatch)
    assert sample.serving_options is serving_options, "the program imports the module beside it"
    seeded = sample._arguments([])
    assert (seeded.max_new_tokens, seeded.limit_given, seeded.limit_flag, seeded.max_model_len) == (256, False, "--max-tokens", 2051)
    assert (seeded.temperature, seeded.text_out, seeded.no_stream, seeded.messages) == (None, None, False, [])
    assert sample._arguments(["--temperature", "0"]).temperature == 0 and sample._arguments(["--model", "d", "--temperature", "0.0"]).temperature == 0
    real = sample._arguments(["--model", "d", "--max-tokens", "8", "--max-model-len", "4096", "--messages", "-", "--messages", "chat.json"])
    assert (real.max_new_tokens, real.limit_given, real.limit_flag, real.max_model_len, real.messages) == (8, True, "--max-tokens", 4096, ["-", "chat.json"])
    for spelling in (["--max-new-tokens", "8"], ["--max-new-tokens=8"]):
        older = sample._arguments(["--model", "d", *spelling])
        assert (older.max_new_tokens, older.limit_given, older.limit_flag) == (8, True, "--max-new-tokens"), "one flag, two spellings"
    written = sample._arguments(["--model", "d", "--text-out", "answer.txt", "--no-stream"])
    assert (written.text_out, written.no_stream) == ("answer.txt", True)
    for wrong, sentence in (
        (["--max-tokens", "8"], "--max-tokens is for --model; the seeded run decodes --force-tokens N (default 32)"),
        (["--max-new-tokens", "8"], "--max-new-tokens is for --model; the seeded run decodes --force-tokens N (default 32)"),
        (["--model", "d", "--force-tokens", "4", "--max-tokens", "8"], "--force-tokens N decodes exactly N tokens; --max-tokens does not apply beside it"),
        (["--model", "d", "--max-tokens", "0"], "--sequences, --layers, --max-tokens, --max-model-len and --force-tokens take positive integers"),
        (["--max-model-len", "0"], "--sequences, --layers, --max-tokens, --max-model-len and --force-tokens take positive integers"),
        (["--max-model-len", "many"], "argument --max-model-len: invalid int value: 'many'"),
        (
            ["--model", "d", "--temperature", "0.7"],
            "--temperature 0.7: token choice is greedy, the token of the largest logit at every step; only 0 is accepted",
        ),
        (["--temperature", "1"], "--temperature 1: token choice is greedy, the token of the largest logit at every step; only 0 is accepted"),
        (["--model", "d", "--messages", "-", "--messages", "-"], "--messages - reads one request from standard input; it was given 2 times"),
        (["--text-out", "answer.txt"], "--text-out and --no-stream need --model: the seeded model's output is not language and is written nowhere"),
        (["--text-out", ""], "--text-out and --no-stream need --model: the seeded model's output is not language and is written nowhere"),
        (["--no-stream"], "--text-out and --no-stream need --model: the seeded model's output is not language and is written nowhere"),
        (["--messages", "-"], "--prompt and --messages need --model: the seeded model has no language"),
        (["--model", "d", "--port", "8000"], "unrecognized arguments: --port 8000"),
    ):
        _is_the_usage_error(sample, monkeypatch, capsys, wrong, sentence)
    with pytest.raises(SystemExit) as stop:
        sample._arguments(["--help"])
    shown = " ".join(capsys.readouterr().out.split())  # argparse wraps its lines by the terminal's width
    assert stop.value.code == 0
    for part in (
        # Python 3.13 prints the metavar of an option with two spellings once: "--max-tokens, --max-new-tokens N"
        "--max-tokens N, --max-new-tokens N" if sys.version_info < (3, 13) else "--max-tokens, --max-new-tokens N",
        "the limit of a request that names none of its own",
        "--max-model-len N",
        "the positions a prompt and its new tokens share (default 2051)",
        "--temperature 0",
        "from a file or from standard input (-)",
        "a field that would change the output is an error that names it",
        "--text-out FILE",
        "--no-stream",
        "The generated text goes to standard output; every other line of a run goes to standard error.",
    ):
        assert part in shown, part
    with pytest.raises(ValueError, match=r"^--text-out answer.txt: cannot be written there$"):
        sample._writable("--text-out", "/nowhere/at/all/answer.txt")
    for flag in ("--text-out", "--dump-tokens", "--dump-census"):  # --text-out "$OUT" with the variable unset
        for empty in ("", "  "):
            with pytest.raises(ValueError, match=rf"^{flag}: needs a file name; it was given an empty one$"):
                sample._writable(flag, empty)


# --------------------------------------------------------------------------- the sample on the CPU, on a checkpoint generated here

WORDS = 271  # the words of the generated tokenizer; the end token is the id after them, and the model's vocabulary holds both


def _tiny_model():
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=("linear_attention", "full_attention"),
        hidden=64,
        vocab=WORDS + 1,
        mlp=96,
        la_key_heads=1,
        la_value_heads=2,
        la_head_dim=8,
        attn_heads=2,
        attn_kv_heads=1,
        attn_head_dim=8,
        rotary_dim=4,
    )
    return QwenDense(geometry, reductions=("tiny geometry",))


def _save_safetensors(path: Path, tensors: dict) -> None:
    """One shard written from the format's definition: eight bytes of little-endian header length, the JSON header padded
    with spaces to a multiple of eight bytes, the tensors' bytes in header order."""
    spelling = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float8_e4m3fn: "F8_E4M3", torch.uint8: "U8"}
    header, blobs, offset = {"__metadata__": {"format": "pt"}}, [], 0
    for name in sorted(tensors):
        tensor = tensors[name].contiguous()
        raw = bytes(tensor.reshape(-1).view(torch.uint8).tolist())
        header[name] = {"dtype": spelling[tensor.dtype], "shape": list(tensor.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def _checkpoint_directory(directory: Path, generation=None, drafter=False) -> Path:
    """A whole checkpoint directory of the tiny geometry, generated here: seeded weights in the layout a quantised
    checkpoint stores (the language model under one prefix, the output head under none; 8-bit codes with their scale,
    packed 4-bit codes with block scales and a global scale), ``config.json``, and its text files -- a tokenizer of
    ``WORDS`` words ``w0 w1 ...`` with the end token after them, a chat template that writes the messages' contents, and
    ``generation_config.json`` with the checkpoint's own sampling settings (``generation``).  ``drafter``: the checkpoint
    carries a drafter -- its own tensors in bf16 under ``mtp.`` and the two entries of ``config.json`` that describe it."""
    pytest.importorskip("safetensors")
    pytest.importorskip("jinja2")
    tokenizers = pytest.importorskip("tokenizers")
    from model_samples import Checkpoint
    from tokenizers import models, pre_tokenizers

    model = _tiny_model()
    geometry, source, tensors = model.geometry, Checkpoint.synthetic(model, seed=5), {}
    for spec in model.tensor_specs():
        key = spec.name if spec.name.startswith("lm_head.") else "model.language_model." + spec.name
        stored = source.load(spec.name, "cpu")
        if spec.fmt == "scalar":
            tensors[key] = torch.tensor(stored, dtype=torch.float32)
        elif spec.fmt == "fp8":
            tensors[key], tensors[key + "_scale"] = stored.codes.view(torch.float8_e4m3fn), torch.tensor(stored.scale, dtype=torch.float32)
        elif spec.fmt == "nvfp4":
            tensors[key], tensors[key + "_scale"] = stored.codes, stored.block_scales.view(torch.float8_e4m3fn)
            tensors[key + "_scale_2"] = torch.tensor(stored.scale, dtype=torch.float32)
        else:
            tensors[key] = stored
    if drafter:
        from model_samples.qwen_dense import QwenDenseDrafter

        own = QwenDenseDrafter.seeded(model, seed=5)
        drawn = Checkpoint.synthetic(own, seed=5)
        tensors.update({"mtp." + spec.name[len("drafter.") :]: drawn.load(spec.name, "cpu") for spec in own.tensor_specs() if spec.name.startswith("drafter.")})
    directory.mkdir(parents=True, exist_ok=True)
    _save_safetensors(directory / "model.safetensors", tensors)
    config = {
        "model_type": "qwen3_5_text",
        "layer_types": list(geometry.layer_kinds),
        "hidden_size": geometry.hidden,
        "vocab_size": geometry.vocab,
        "intermediate_size": geometry.mlp,
        "linear_num_key_heads": geometry.la_key_heads,
        "linear_num_value_heads": geometry.la_value_heads,
        "linear_key_head_dim": geometry.la_head_dim,
        "linear_value_head_dim": geometry.la_head_dim,
        "linear_conv_kernel_dim": geometry.la_conv_width,
        "num_attention_heads": geometry.attn_heads,
        "num_key_value_heads": geometry.attn_kv_heads,
        "head_dim": geometry.attn_head_dim,
        "rope_parameters": {"partial_rotary_factor": geometry.rotary_dim / geometry.attn_head_dim, "rope_theta": geometry.rope_theta},
        "rms_norm_eps": geometry.norm_eps,
        "attn_output_gate": True,
        "hidden_act": "silu",
        **({"mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False} if drafter else {}),
    }
    (directory / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": config}))
    tokenizer = tokenizers.Tokenizer(models.WordLevel({f"w{index}": index for index in range(WORDS)}, unk_token="w0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["<|im_end|>"])
    assert tokenizer.token_to_id("<|im_end|>") == WORDS
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "chat_template.jinja").write_text("{% for message in messages %}{{ message.content + ' ' }}{% endfor %}")
    settings = {"do_sample": True, "temperature": 0.6, "top_p": 0.95} if generation is None else generation
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": WORDS, **settings}))
    return directory


def _stated_clock(monkeypatch) -> tuple:
    """The clock a chat template reads (``strftime_now``), stated here: ``(clock, renders, at_load)``.  ``clock["minute"]``
    is the minute every read gets; from the first load of a session on it is ``clock["behind_the_load"]`` where a test
    sets one -- a text that moves once, behind the run's own read of its prompts.  ``renders`` fills with the minute
    of every read, ``at_load`` with the count of reads at every load."""
    import datetime

    from model_samples import loop

    clock, renders, at_load, real, load = {"minute": 4}, [], [], datetime.datetime, loop.Session.load

    class Stated(real):
        @classmethod
        def now(cls, tz=None):
            renders.append(clock["minute"])
            return real(2000, 1, 1, 0, clock["minute"])

    def loaded(self):
        clock["minute"] = clock.get("behind_the_load", clock["minute"])
        at_load.append(len(renders))
        return load(self)

    monkeypatch.setattr(datetime, "datetime", Stated)
    monkeypatch.setattr(loop.Session, "load", loaded)
    return clock, renders, at_load


def _template_that_prints_the_time(directory: Path, of_one_message_only: bool = False) -> None:
    """The chat template of the generated checkpoint ``directory`` made to print the time, as a checkpoint's own template
    may (``strftime_now``): behind the messages' contents it writes the word of the minute, so a prompt ends in one
    token more, the minute's id -- with ``of_one_message_only`` only where the request has one message."""
    minute = "w{{ strftime_now('%M') | int }}"
    minute = "{% if messages | length == 1 %}" + minute + "{% endif %}" if of_one_message_only else minute
    (directory / "chat_template.jinja").write_text("{% for message in messages %}{{ message.content + ' ' }}{% endfor %}" + minute)


def _sample_on_the_cpu(monkeypatch, loads=True):
    """The sample's program as a module whose runs stay on the CPU: stated device facts (compute capability 10.0), every
    session on the CPU, and the environment check answered.  With ``loads`` false a load is an ``AssertionError``: what
    such a test looks at comes before it."""
    pytest.importorskip("cudnn")
    from model_samples import blocks

    model_samples = importlib.import_module("model_samples")  # the package as an object: its names are patched below
    real_session = model_samples.Session

    def session(model, text, **options):
        return real_session(model, text, **dict(options, device="cpu"))

    def no_load(self):
        raise AssertionError("reached a load")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (80 * GIB, 180 * GIB))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 180 * GIB, 80 * GIB)))
    monkeypatch.setattr(model_samples, "check_environment", lambda: model_samples.Environment("1.33.0", "1.33.0", True, "0123456789ab", "2.13.0", "4.8.0"))
    if not loads:
        monkeypatch.setattr(real_session, "load", no_load)
    monkeypatch.setattr(model_samples, "Session", session)
    return _sample_script(monkeypatch)


def _lines(text, start):
    return [line for line in text.splitlines() if line.startswith(start)]


def test_the_text_is_written_between_the_steps_of_the_loop_and_every_other_line_goes_to_standard_error(tmp_path, monkeypatch, capsys):
    """The sample's own loop function on a CPU session with a checkpoint's text side: the pieces of sequence 0 reach the
    sink while the loop still steps, the line break after the last one, and the report after that; not streamed, the
    text is handed over once, after the report; seeded weights are written nowhere."""
    import serving_options
    from model_samples import Session, StopRule, TextIO, tie_out

    sample = _sample_script(monkeypatch)
    model = _tiny_model()
    text = TextIO.from_checkpoint(str(_checkpoint_directory(tmp_path / "tiny-checkpoint")))
    session = Session(model, text, sequences=2, stack="reference", device="cpu", capacity=32)
    session.plan_table()
    session.load()
    prompts = [text.encode("w3 w1 w4")] * 2
    events = []
    real_step, real_say = session.step, sample._say

    def step(ids):
        events.append(("step",))
        return real_step(ids)

    def say(*lines, flush=False):
        events.append(("line", " ".join(str(line) for line in lines).split("\n")[0][:24]))
        real_say(*lines, flush=flush)

    monkeypatch.setattr(session, "step", step)
    monkeypatch.setattr(sample, "_say", say)
    capsys.readouterr()
    forced = StopRule(text.eos_ids, max_new_tokens=256, force_tokens=6)
    ok, judged, produced, _ = sample._decode(
        session, text, forced, prompts, tie_out, check=False, checked_steps=16, sink=serving_options.TextSink(stream=_Recorder(events))
    )
    captured = capsys.readouterr()
    assert (
        ok and judged == 0 and [len(ids) for ids in produced] == [6, 6] and captured.out == ""
    ), "the sink is the stand-in: nothing else writes to standard output"
    kinds = [event[0] for event in events if event[0] != "flush"]
    written = [event[1] for event in events if event[0] == "text"]
    assert kinds[0] == "line" and events[0][1].startswith("[00] decoding: 3 prompt"), "said before the loop"
    assert kinds[1 : 1 + 12] == ["text", "step"] * 5 + ["text", "text"], "a piece after every host read, before the next launch; then the line break"
    assert kinds[13:] and set(kinds[13:]) == {"line"}, "the report follows the text"
    assert "".join(written) == text.decode(produced[0]) + "\n" and written[-1] == "\n" and all(written[:-1]), "sequence 0, piece by piece, then one line break"
    assert all(kind != "text" or events[index + 1] == ("flush",) for index, kind in enumerate(event[0] for event in events)), "every piece is flushed"
    err = captured.err
    assert _lines(err, "[00] decoding: ") == [
        "[00] decoding: 3 prompt tokens through the decode step, then 6 new tokens and a traced pass; "
        "the text of sequence 0 goes to stdout as it is generated, the report follows"
    ]
    assert _lines(err, "text out ") == ["text out              sequence 0, 6 tokens, stopped after 6 tokens: written to stdout as it was generated"]
    assert "  | " not in err and text.decode(produced[0]) not in err, "the text is not repeated among the lines of the run"

    # not streamed: the same text, once, after the report
    session.reset(fresh=True)
    session.new_report()
    del events[:]
    again = sample._decode(
        session, text, forced, prompts, tie_out, check=False, checked_steps=16, sink=serving_options.TextSink(streamed=False, stream=_Recorder(events))
    )
    kinds = [event[0] for event in events if event[0] != "flush"]
    assert again[2] == produced and kinds.count("text") == 1 and kinds[-1] == "text" and events[-2] == ("text", text.decode(produced[0]) + "\n")
    assert kinds[:6] == ["line"] + ["step"] * 5 and events[-3][1].startswith("text out "), "nothing is written inside the loop"
    err = capsys.readouterr().err
    assert err.splitlines()[0].endswith("; the report follows, then the text of sequence 0 goes to stdout; the text is not streamed")
    assert _lines(err, "text out ") == ["text out              sequence 0, 6 tokens, stopped after 6 tokens: goes to stdout after this report"]

    # without a sink of the caller's: standard output itself
    session.reset(fresh=True)
    session.new_report()
    monkeypatch.setattr(sample, "_say", real_say)
    sample._decode(session, text, forced, prompts, tie_out, check=False, checked_steps=16)
    captured = capsys.readouterr()
    assert captured.out == text.decode(produced[0]) + "\n" and "[00] decoding: " in captured.err and "[00]" not in captured.out

    # a destination that stopped taking text: the loop goes on, and the report says what is missing
    session.reset(fresh=True)
    session.new_report()
    closed = serving_options.TextSink(stream=_Recorder(fail_at=3, error=OSError(errno.EPIPE, PIPE)))
    still = sample._decode(session, text, forced, prompts, tie_out, check=False, checked_steps=16, sink=closed)
    assert still[2] == produced and closed.error == PIPE
    assert _lines(capsys.readouterr().err, "text out ") == [
        f"text out              sequence 0, 6 tokens, stopped after 6 tokens: could not be written to stdout ({PIPE})"
    ]

    # what a sequence that stopped inside a character still owes: written before the line break, streamed or not
    class Owing:
        def __init__(self, stream):
            self._stream = stream

        def push(self, token):
            return self._stream.push(token)

        def close(self):
            return "<owed>"

    real_decoder = text.decoder
    monkeypatch.setattr(text, "decoder", lambda prompt_ids=None: Owing(real_decoder(prompt_ids)))
    for streamed in (True, False):
        session.reset(fresh=True)
        session.new_report()
        owed = _Recorder()
        sample._decode(session, text, forced, prompts, tie_out, check=False, checked_steps=16, sink=serving_options.TextSink(streamed=streamed, stream=owed))
        assert "".join(event[1] for event in owed.events if event[0] == "text") == text.decode(produced[0]) + "<owed>\n", streamed
    monkeypatch.setattr(text, "decoder", real_decoder)
    capsys.readouterr()

    # a later sequence count of a run: the loop writes nothing, and its line says whether the text is the first count's
    kept = _Recorder()
    first = serving_options.TextSink(stream=kept)
    session.reset(fresh=True)
    session.new_report()
    sample._decode(session, text, forced, prompts, tie_out, check=False, checked_steps=16, sink=first)
    written = list(kept.events)
    capsys.readouterr()
    for again, said in ((prompts, "the same text as"), ([text.encode("w9 w9 w9")] * 2, "ANOTHER text than")):
        session.reset(fresh=True)
        session.new_report()
        other = sample._decode(session, text, forced, again, tie_out, check=False, checked_steps=16, sink=first.later())
        assert (other[2] == produced) == (again is prompts), "another prompt, other tokens"
        err = capsys.readouterr().err
        assert err.splitlines()[0].endswith(
            "; the report follows; the text of this prompt went to stdout with the first sequence count and is not written again"
        )
        assert _lines(err, "text out ") == [
            f"text out              sequence 0, 6 tokens, stopped after 6 tokens: not written again: {said} with the first sequence count, "
            "whose text is the one that went to stdout"
        ]
    assert kept.events == written, "nothing more reached the destination"

    # seeded weights: not language; the same loop writes it nowhere, whatever sink it is handed
    seeded_text = TextIO.synthetic(model.geometry.vocab)
    seeded = Session(model, seeded_text, sequences=1, stack="reference", device="cpu", capacity=32)
    seeded.plan_table()
    seeded.load()
    unused = _Recorder()
    sample._decode(
        seeded, seeded_text, forced, [seeded_text.encode("abc")], tie_out, check=False, checked_steps=None, sink=serving_options.TextSink(stream=unused)
    )
    captured = capsys.readouterr()
    assert unused.events == [] and captured.out == ""
    assert captured.err.splitlines()[0].endswith("; the report and the text follow, the text is not streamed")
    assert _lines(captured.err, "text out ")[0].startswith("text out              sequence 0, 6 tokens (seeded weights: not language): ")


def test_a_client_body_runs_to_the_last_line_with_the_text_on_standard_output(tmp_path, monkeypatch, capsys):
    """``main()`` on the CPU, on a checkpoint directory generated here, on the reference stack: a request body as a
    client sends it, from a file and from standard input.  Standard output holds the generated text and nothing else;
    the lines of the run -- among them the decoding rule, the body's line and the first-token line, each before the
    load -- are on standard error; the body's limit is the loop's bound."""
    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint")
    sample = _sample_on_the_cpu(monkeypatch)
    body = dict(CLIENT_BODY, messages=[{"role": "user", "content": "w3 w1 w4 w1 w5"}])
    (tmp_path / "body.json").write_text(json.dumps(body))
    arguments = ["--model", str(directory), "--stack", "reference", "--dump-tokens", str(tmp_path / "ids.json")]
    capsys.readouterr()
    code = sample.main([*arguments, "--messages", str(tmp_path / "body.json")])
    out, err = capsys.readouterr()
    assert code == 0 and err.splitlines()[-1] == "[00] RAN reference stack (no provider checked)", err[-3000:]
    assert str(tmp_path) not in out + err
    ids = json.loads((tmp_path / "ids.json").read_text())["runs"][0]
    assert ids["prompt_ids"] == [[3, 1, 4, 1, 5]] and 1 <= len(ids["ids"][0]) <= 6, "the body's max_completion_tokens bounds the loop"
    words = " ".join(f"w{token}" for token in ids["ids"][0] if token != WORDS)
    assert out == words + "\n" and out.strip(), "standard output: the text of sequence 0 and one line break"
    lines = err.splitlines()
    rule = "[00] greedy decoding: the token of the largest logit at every step; the checkpoint's own generation settings "
    rule += "(do_sample true, temperature 0.6, top_p 0.95 in generation_config.json) are not applied"
    said = (
        "[00] --messages body.json: a chat request body. Read: messages (1), max_completion_tokens 6. "
        'model ".../tiny-checkpoint": names the checkpoint directory. '
        "Not used: stream true (the text goes where the command line says, as it is generated unless --no-stream); "
        "seed 7 (token choice is greedy, nothing is drawn). At the value that changes nothing: n 1, top_p 1."
    )
    first = "[00] first token: a prompt goes through the decode step, one step per prompt token (--prompt-route decode-step, the default: no prefill "
    first += "kernel on this route): 5 decode steps before the first new token of --messages body.json, as long as 5 new tokens take. "
    first += "No text is written until then; the first token line of the report has the time"
    table = next(index for index, line in enumerate(lines) if line.startswith("served by (decided before the load"))
    load = next(index for index, line in enumerate(lines) if line.startswith("[00] stage "))
    assert lines.index(rule) < lines.index(said) < lines.index(first) < table < load, "each of the three before the table, and so before the load"
    assert any(
        line.startswith(
            "[00] decoding: 5 prompt tokens through the decode step, then up to 6 new tokens and a traced pass; the text of sequence 0 goes to stdout"
        )
        for line in lines
    )
    assert any(line.startswith("text out              sequence 0, ") and line.endswith(": written to stdout as it was generated") for line in lines)
    assert "[00] checkpoint weights, greedy decoding; ids hash " in lines[-2]

    # the same body on standard input: the same tokens, the same text
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(body)))
    code = sample.main([*arguments, "--messages", "-"])
    again_out, again_err = capsys.readouterr()
    assert code == 0 and again_out == out and json.loads((tmp_path / "ids.json").read_text())["runs"][0] == ids
    assert again_err.splitlines()[0] == "[00] --messages -: reading the request from standard input"
    assert said.replace("--messages body.json", "--messages -") in again_err.splitlines()

    # --text-out: the file holds what standard output would have held; --no-stream: once, after the report
    target = tmp_path / "answer.txt"
    code = sample.main([*arguments, "--messages", str(tmp_path / "body.json"), "--text-out", str(target)])
    filed_out, filed_err = capsys.readouterr()
    assert code == 0 and filed_out == "" and target.read_text(encoding="utf-8") == out
    assert any(line.endswith(": written to answer.txt as it was generated") for line in filed_err.splitlines())
    code = sample.main([*arguments, "--messages", str(tmp_path / "body.json"), "--no-stream"])
    late_out, late_err = capsys.readouterr()
    assert code == 0 and late_out == out
    assert any(line.endswith("; the report follows, then the text of sequence 0 goes to stdout; the text is not streamed") for line in late_err.splitlines())
    assert any(line.endswith(": goes to stdout after this report") for line in late_err.splitlines())

    # two requests in one run, each with its own limit; the flag is the limit of the one that names none
    (tmp_path / "chat.json").write_text(json.dumps([{"role": "user", "content": "w9 w9"}]))
    code = sample.main([*arguments, "--messages", str(tmp_path / "body.json"), "--messages", str(tmp_path / "chat.json"), "--max-tokens", "3"])
    both_out, both_err = capsys.readouterr()
    runs = json.loads((tmp_path / "ids.json").read_text())["runs"]
    assert code == 0 and [len(run["prompt_ids"][0]) for run in runs] == [5, 2] and runs[0]["ids"] == ids["ids"] and len(runs[1]["ids"][0]) <= 3
    assert both_out.count("\n") == 2 and both_out.startswith(out), "one text and one line break per request, in order"
    note = '[00] --messages body.json: its own "max_completion_tokens": 6 applies, not --max-tokens 3: the flag is the limit of a request that names none'
    assert note in both_err.splitlines() and "then up to 3 new tokens" in both_err and "then up to 6 new tokens" in both_err
    assert "5 decode steps before the first new token of --messages body.json, as long as 5 new tokens take; 2 of --messages chat.json. " in both_err

    # the reader of the text went away: the run ends in one ERROR line that keeps its verdict
    class Gone:
        def write(self, text):
            raise OSError(errno.EPIPE, PIPE)

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", Gone())
    code = sample.main([*arguments, "--messages", str(tmp_path / "body.json")])
    monkeypatch.undo()
    last = capsys.readouterr().err.splitlines()[-1]
    assert (
        code == 1
        and last == f"[00] ERROR the generated text could not be written to stdout: {PIPE} (the run itself: RAN reference stack (no provider checked))"
    )


def test_a_checkpoint_run_on_route_prompt_pass_writes_the_text_of_the_default_route(tmp_path, monkeypatch, capsys):
    """``main()`` on the CPU, on a checkpoint directory generated here, on the reference stack, with ``--prompt-route
    prompt-pass``: the same request as on the default route gives the same tokens and the same text.  Before the load
    the first-token line names the route, the parts of the prompt and what serves a pass; the run says that its
    prompt goes through prompt passes; behind its report it holds its passes against decode steps of the reference
    stack -- the whole prompt, which is shorter than the bound of a checkpoint run -- and its last line stands on
    that.  A longer prompt is held on its first 64 tokens, and the line names both counts; ``--pass-check-tokens
    all`` holds it whole, and then a pass that is wrong only behind the first page -- which the bounded check does
    not see -- is the run's ``[00] FAIL``.  A run at several sequence counts names the parts of a prompt per count
    where they differ, before its first load."""
    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint")
    sample = _sample_on_the_cpu(monkeypatch)
    body = {"messages": [{"role": "user", "content": "w3 w1 w4 w1 w5"}], "max_tokens": 6}
    (tmp_path / "body.json").write_text(json.dumps(body))
    arguments = ["--model", str(directory), "--stack", "reference", "--messages", str(tmp_path / "body.json"), "--dump-tokens", str(tmp_path / "ids.json")]
    capsys.readouterr()
    assert sample.main(arguments) == 0
    text, plain = capsys.readouterr()
    ids = json.loads((tmp_path / "ids.json").read_text())["runs"][0]
    assert "pass check" not in plain and "[00] decoding: 5 prompt tokens through the decode step, then up to 6 new tokens" in plain

    code = sample.main([*arguments, "--prompt-route", "prompt-pass"])
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert code == 0 and lines[-1] == "[00] RAN reference stack (no provider checked)", err[-3000:]
    assert out == text and json.loads((tmp_path / "ids.json").read_text())["runs"][0] == ids, "the tokens and the text of the default route"
    first = "[00] first token: a prompt goes through prompt passes (--prompt-route prompt-pass), a part of two tokens or more as one pass: "
    first += "5 tokens of --messages body.json as 5 tokens; every block of a pass is a reference chain: no prefill kernel. "
    first += "No text is written until then; the first token line of the report has the time"
    load = next(index for index, line in enumerate(lines) if line.startswith("[00] stage "))
    assert lines.index(first) < load, "before the load"
    assert any(line.startswith("[00] decoding: 5 prompt tokens in prompt passes (5 tokens), then up to 6 new tokens and a traced pass; ") for line in lines)
    assert any(
        line.startswith("first token ") and "prefill route: prompt pass, 5 tokens as 5 tokens; not a time to first token of record" in line for line in lines
    )
    said = (
        "[00] pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token (the whole prompt of 5 tokens)"
    )
    head = "pass check (the whole prompt of 5 tokens; the passes of stack reference against decode steps of the reference stack)"
    at = lines.index(head)
    assert lines.index(said) == at - 1 and lines[at + 1] == "prompt passes against decode steps (1 sequence, a prompt of 5 tokens fed as 5 tokens; 2 layers)"
    assert [line.rsplit("    ", 1)[-1] for line in lines[at + 2 : at + 9]] == ["PASS"] * 7, lines[at : at + 9]

    # a prompt longer than the bound of a checkpoint run: held on its first 64 tokens
    long = " ".join(f"w{1 + index % 7}" for index in range(70))
    routed = ["--model", str(directory), "--stack", "reference", "--prompt", long, "--max-tokens", "2", "--prompt-route", "prompt-pass"]
    announced = "[00] pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token "
    code = sample.main(routed)
    lines = capsys.readouterr().err.splitlines()
    assert code == 0 and lines[-1] == "[00] RAN reference stack (no provider checked)", "\n".join(lines[-12:])
    tokens = int(next(line for line in lines if line.startswith("[00] decoding: ")).split("[00] decoding: ", 1)[1].split(" ", 1)[0])
    assert tokens > 64
    assert announced + f"(the first 64 of {tokens} prompt tokens, fed as a prompt of their own)" in lines
    head = f"pass check (the first 64 of {tokens} prompt tokens, fed as a prompt of their own; the passes of stack reference against decode steps of the reference stack)"
    assert lines[lines.index(head) + 1] == "prompt passes against decode steps (1 sequence, a prompt of 64 tokens fed as 64 tokens; 2 layers)"

    # --pass-check-tokens: the whole prompt, or another count of its first tokens
    code = sample.main([*routed, "--pass-check-tokens", "all"])
    lines = capsys.readouterr().err.splitlines()
    assert code == 0 and lines[-1] == "[00] RAN reference stack (no provider checked)", "\n".join(lines[-12:])
    whole = f"pass check (the whole prompt of {tokens} tokens; the passes of stack reference against decode steps of the reference stack)"
    assert announced + f"(the whole prompt of {tokens} tokens)" in lines
    assert lines[lines.index(whole) + 1] == f"prompt passes against decode steps (1 sequence, a prompt of {tokens} tokens fed as {tokens} tokens; 2 layers)"
    code = sample.main([*routed, "--pass-check-tokens", "66"])
    lines = capsys.readouterr().err.splitlines()
    assert code == 0 and announced + f"(the first 66 of {tokens} prompt tokens, fed as a prompt of their own)" in lines, "\n".join(lines[-12:])

    # a pass that is wrong behind the first page of the attention cache alone: the bound of a checkpoint run does not see it, the whole prompt does
    from model_samples import loop
    from model_samples.qwen_dense import QwenDense, configs

    prompt_pass = QwenDense.prompt_pass

    def wrong_behind_the_first_page(self, call, weights, state, ids, tokens):
        out = prompt_pass(self, call, weights, state, ids, tokens)
        if state.position > configs.ATTENTION_PAGE:
            state.pass_hidden.copy_(state.pass_hidden.roll(1, dims=1))  # the final-norm rows of another token
        return out

    with monkeypatch.context() as patched:
        patched.setattr(QwenDense, "prompt_pass", wrong_behind_the_first_page)
        code = sample.main(routed)
        bounded = capsys.readouterr().err.splitlines()
        assert (
            code == 0 and bounded[-1] == "[00] RAN reference stack (no provider checked)"
        ), "the stated limit of the bound: 64 tokens are held, and they are right"
        code = sample.main([*routed, "--pass-check-tokens", "all"])
        held = capsys.readouterr().err.splitlines()
    assert code == 1 and held[-1] == "[00] FAIL", "\n".join(held[-14:])
    assert [line[2:20].strip() for line in held if line.endswith("    FAIL")] == ["last rows"], "the line of the item, and no other"

    # several sequence counts: the chunk of a pass follows the count, and the line in front of the load names the parts per count
    def no_load(self):
        raise AssertionError("reached a load")

    page, rows = configs.ATTENTION_PAGE, configs.PASS_ROWS
    most = rows // page  # the sequences a pass of one page each has rows for: the model's limit, no number of this test
    with monkeypatch.context() as patched:
        patched.setattr(loop.Session, "load", no_load)
        with pytest.raises(AssertionError, match="reached a load"):
            sample.main([*routed, "--sequences", f"1,{most}"])
        both = next(line for line in capsys.readouterr().err.splitlines() if line.startswith("[00] first token: "))
        with pytest.raises(AssertionError, match="reached a load"):
            sample.main([*routed, "--sequences", "1,2"])
        same = next(line for line in capsys.readouterr().err.splitlines() if line.startswith("[00] first token: "))
    parts = {count: loop.parts_text(loop.prompt_chunks(0, tokens, page * (rows // (page * count)), page)) for count in (1, 2, most)}
    assert parts[1] == parts[2] == f"{tokens} tokens" and parts[most] == f"{page} + {tokens - page} tokens", parts
    assert f" as {parts[1]} at 1 sequence, {parts[most]} at {most} sequences; every block of a pass is a reference chain: no prefill kernel. " in both
    assert f" as {tokens} tokens; every block of a pass is a reference chain: no prefill kernel. " in same, "one term where every count feeds the same parts"


def test_a_request_gets_one_text_whatever_the_sequence_counts_and_no_line_of_a_run_reaches_standard_output(tmp_path, monkeypatch, capsys):
    """``main()`` on the CPU.  A list of sequence counts decodes every prompt once per count: the text of a prompt is
    written once, with the first count, and the report of a later count says whether it produced the same text.  The
    lines of a run never reach standard output, also where standard error was closed before the process started.  And
    the line of a request body names no path and prints back nothing somebody wrote into the body."""
    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint")
    sample = _sample_on_the_cpu(monkeypatch)
    model = ["--model", str(directory), "--stack", "reference"]
    body = {"messages": [{"role": "user", "content": "w3 w1 w4 w1 w5"}], "max_tokens": 4}
    (tmp_path / "body.json").write_text(json.dumps(body))
    capsys.readouterr()
    assert sample.main([*model, "--messages", str(tmp_path / "body.json")]) == 0
    text = capsys.readouterr().out
    assert text.count("\n") == 1 and text.strip()

    # two sequence counts: one text on standard output, and the later count says whose it is
    assert sample.main([*model, "--messages", str(tmp_path / "body.json"), "--sequences", "1,2"]) == 0
    out, err = capsys.readouterr()
    assert out == text, "one request, one text: not one per sequence count"
    assert [line.split(": ", 1)[1] for line in _lines(err, "text out ")] == [
        "written to stdout as it was generated",
        "not written again: the same text as with the first sequence count, whose text is the one that went to stdout",
    ]
    decoding = _lines(err, "[00] decoding: ")
    assert decoding[0].endswith("; the text of sequence 0 goes to stdout as it is generated, the report follows")
    assert decoding[1].endswith("; the report follows; the text of this prompt went to stdout with the first sequence count and is not written again")
    # two prompts at two counts into a file, not streamed: the file holds each prompt's text once, in order
    target = tmp_path / "answers.txt"
    arguments = [*model, "--prompt", "w1 w2", "--prompt", "w7 w8", "--max-tokens", "3", "--sequences", "2,1"]
    assert sample.main([*arguments, "--text-out", str(target), "--no-stream", "--dump-tokens", str(tmp_path / "ids.json")]) == 0
    out, err = capsys.readouterr()
    runs = json.loads((tmp_path / "ids.json").read_text())["runs"]
    assert [(run["sequences"], run["prompt"]) for run in runs] == [(2, 0), (2, 1), (1, 0), (1, 1)], "every count decodes every prompt"
    texts = [" ".join(f"w{token}" for token in run["ids"][0] if token != WORDS) + "\n" for run in runs]
    assert out == "" and target.read_text(encoding="utf-8") == texts[0] + texts[1], "the texts of the first count, each once"
    assert [line.split(": ", 1)[1] for line in _lines(err, "text out ")] == [
        "goes to answers.txt after this report",
        "goes to answers.txt after this report",
        "not written again: the same text as with the first sequence count, whose text is the one that went to answers.txt",
        "not written again: the same text as with the first sequence count, whose text is the one that went to answers.txt",
    ]

    # standard error closed before the process started (2>&-): the lines of the run go nowhere, never into the text
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stderr", None)
        code = sample.main([*model, "--messages", str(tmp_path / "body.json")])
    out, err = capsys.readouterr()
    assert code == 0 and out == text and err == "", "print() sends a line to standard output where it is handed no stream: the sample hands it none"

    # the line of a body: no path, nothing somebody wrote into the body, no line of its own from a field's name
    forged = "x\n[00] PASS"
    odd = {**body, "model": str(directory), "user": "alice@example.com", "metadata": {"ticket": "T-1234"}, forged: 1, "chat_template_kwargs": {forged: 2}}
    (tmp_path / "odd.json").write_text(json.dumps(odd))
    assert sample.main([*model, "--messages", str(tmp_path / "odd.json")]) == 0
    out, err = capsys.readouterr()
    said = _lines(err, "[00] --messages odd.json: a chat request body. ")
    assert len(said) == 1 and 'model ".../tiny-checkpoint": names the checkpoint directory.' in said[0]
    assert str(tmp_path) not in err and "alice@example.com" not in err and "T-1234" not in err
    assert not [line for line in err.splitlines() if line.startswith("[00] PASS")] and err.splitlines()[-1] == "[00] RAN reference stack (no provider checked)"


def test_a_request_beyond_the_context_is_an_error_before_the_load(tmp_path, monkeypatch, capsys):
    """``--max-model-len``: a prompt and the new tokens somebody asked for that do not fit are one ``[00] ERROR`` line with
    exit code 1 before anything is planned or loaded -- from the flag, from the body, from ``--force-tokens``, and in the
    seeded run; the default limit is cut to the room that is left, with a line; a field that would change the output and
    a file that cannot be written end the same way."""
    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint", generation={})
    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    model = ["--model", str(directory), "--stack", "reference"]

    def last(arguments):
        code = sample.main(arguments)
        out, err = capsys.readouterr()
        assert out == "" and str(tmp_path) not in err and "served by" not in err, err
        return code, err.splitlines()[-1]

    capsys.readouterr()
    beyond = (
        "3 prompt tokens + 2,049 new tokens ({}) are 2,052 positions and --max-model-len is 2,051; ask for at most 2,048 new tokens, or raise --max-model-len"
    )
    assert last([*model, "--prompt", "w1 w2 w3", "--max-tokens", "2049"]) == (1, "[00] ERROR --prompt 1: " + beyond.format("--max-tokens 2049"))
    assert last([*model, "--prompt", "w1 w2 w3", "--max-new-tokens", "2049"]) == (1, "[00] ERROR --prompt 1: " + beyond.format("--max-new-tokens 2049"))
    assert last([*model, "--prompt", "w1 w2 w3", "--force-tokens", "2049"]) == (1, "[00] ERROR --prompt 1: " + beyond.format("--force-tokens 2049"))
    (tmp_path / "long.json").write_text(json.dumps({"messages": [{"role": "user", "content": "w1 w2 w3"}], "max_tokens": 30}))
    small = '[00] ERROR --messages long.json: 3 prompt tokens + 30 new tokens ("max_tokens": 30 of the request) are 33 positions and --max-model-len is 32; '
    small += "ask for at most 29 new tokens, or raise --max-model-len"
    assert last([*model, "--messages", str(tmp_path / "long.json"), "--max-model-len", "32"]) == (1, small)
    assert last([*model, "--prompt", "w1 w2", "--prompt", "w1 w2 w3", "--max-model-len", "3"]) == (
        1,
        "[00] ERROR --prompt 2: the prompt is 3 tokens and --max-model-len is 3: a prompt and its new tokens share the context, "
        "and no position is left for a new token; raise --max-model-len",
    )
    assert last(["--force-tokens", "2026"]) == (
        1,
        "[00] ERROR the seeded prompt: 26 prompt tokens + 2,026 new tokens (--force-tokens 2026) are 2,052 positions and --max-model-len is 2,051; "
        "ask for at most 2,025 new tokens, or raise --max-model-len",
    )
    (tmp_path / "sampled.json").write_text(json.dumps({"messages": [{"role": "user", "content": "w1"}], "temperature": 0.6}))
    code, line = last([*model, "--messages", str(tmp_path / "sampled.json")])
    assert code == 1 and line.startswith(
        '[00] ERROR --messages sampled.json: "temperature": 0.6 would change the output and is not served: token choice is greedy'
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert last([*model, "--messages", "-"]) == (
        1,
        "[00] ERROR --messages -: standard input is empty; pipe a request body or a list of messages into the sample",
    )
    assert last([*model, "--text-out", str(tmp_path / "no-such-folder" / "answer.txt")]) == (1, "[00] ERROR --text-out answer.txt: cannot be written there")
    # a file flag that was given an empty name (--text-out "$OUT", the variable unset) is not "no flag"
    for flag in ("--text-out", "--dump-tokens"):
        assert last([*model, "--prompt", "w1", flag, ""]) == (1, f"[00] ERROR {flag}: needs a file name; it was given an empty one")
    assert last(["--model", str(directory), "--prompt", "w1", "--dump-census", ""]) == (
        1,
        "[00] ERROR --dump-census: needs a file name; it was given an empty one",
    )
    # a standard stream that was closed before the process started: the interpreter has None in its place
    (tmp_path / "chat.json").write_text(json.dumps([{"role": "user", "content": "w1"}]))
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdin", None)
        closed_input = sample.main([*model, "--messages", "-"])
    assert (closed_input, capsys.readouterr().err.splitlines()[-1]) == (
        1,
        "[00] ERROR --messages -: standard input is closed; pipe a request body or a list of messages into the sample",
    )
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdout", None)
        closed_output = sample.main([*model, "--messages", str(tmp_path / "chat.json")])
        with pytest.raises(AssertionError, match="reached a load"):  # with a file for the text, or without language, nothing is missing
            sample.main([*model, "--messages", str(tmp_path / "chat.json"), "--text-out", str(tmp_path / "answer.txt")])
        with pytest.raises(AssertionError, match="reached a load"):
            sample.main(["--stack", "reference"])
    err = capsys.readouterr().err
    assert closed_output == 1 and err.count("[00] ERROR ") == 1 and "served by" not in err.split("[00] ERROR ", 1)[0], "said before anything is planned"
    assert "[00] ERROR standard output is closed and the generated text has nowhere to go; redirect it, or name a file with --text-out" in err.splitlines()

    # what fits reaches the load: the context holds the prompt and the limit exactly; the default is cut to the room, and says so
    for arguments in (
        [*model, "--prompt", "w1 w2 w3", "--max-tokens", "2048"],
        [*model, "--messages", str(tmp_path / "long.json"), "--max-model-len", "33"],
        ["--stack", "reference", "--force-tokens", "2025"],
    ):
        with pytest.raises(AssertionError, match="reached a load"):
            sample.main(arguments)
        assert "ERROR" not in capsys.readouterr().err
    with pytest.raises(AssertionError, match="reached a load"):
        sample.main([*model, "--prompt", "w1 w2 w3", "--max-model-len", "100"])
    err = capsys.readouterr().err
    assert "[00] --prompt 1: up to 97 new tokens, not the default 256: 3 prompt tokens leave that many positions under --max-model-len 100" in err.splitlines()
    assert (
        "[00] greedy decoding: the token of the largest logit at every step (the checkpoint's generation_config.json names no sampling setting)"
        in err.splitlines()
    )
    assert "served by (decided before the load" in err and err.index("[00] first token: ") < err.index("served by (decided before the load")


def test_both_kinds_of_run_hand_the_context_length_to_every_session_they_build(monkeypatch, capsys):
    """``--max-model-len`` is a constant of the run: every session a run builds is handed it (``Session(max_model_len=)``),
    the default and a typed one.  A run with draft tokens builds its sessions for the positions its last verify step
    writes, which lie behind the last new token: a request that fills the context with them reaches the load."""
    import serving_options

    model_samples = importlib.import_module("model_samples")
    for kind in ([], _draft()):
        with monkeypatch.context() as patched:
            sample = _sample_on_the_cpu(patched, loads=False)
            through, built = model_samples.Session, []
            patched.setattr(model_samples, "Session", lambda model, text, **options: built.append(through(model, text, **options)) or built[-1])
            for typed, length in (([], serving_options.MAX_MODEL_LEN), (["--max-model-len", "300"], 300)):
                built.clear()
                with pytest.raises(AssertionError, match="reached a load"):
                    sample.main([*kind, "--stack", "reference", *typed])
                assert len(built) == 2 and {session.max_model_len for session in built} == {length}, (kind, typed)
                assert [session.draft_tokens for session in built] == [
                    None,
                    5 if kind else None,
                ], "a plain session; then the batched one, or the one that drafts"
            capsys.readouterr()
            if kind:  # its sessions hold more positions than the prompt and its new tokens
                fits = max(session.capacity for session in built)
                with pytest.raises(AssertionError, match="reached a load"):
                    sample.main([*kind, "--stack", "reference", "--max-model-len", str(fits)])
                assert {session.max_model_len for session in built[-2:]} == {fits} and "ERROR" not in capsys.readouterr().err


# ----------------------------------------------------------------------------------- a run of a benchmark card, on the CPU
def _card_file(directory: Path, prompts: dict, cells: dict, name: str = "card.json") -> Path:
    """A benchmark card of the format ``model-sample-benchmark-card/1`` written into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps({"format": "model-sample-benchmark-card/1", "name": "made-up", "prompts": prompts, "cells": cells}))
    return directory / name


def _ids_digest(ids) -> str:
    """The digest of token ids as the card's format describes it: SHA-256 over four bytes per id, little-endian."""
    return hashlib.sha256(b"".join(int(token).to_bytes(4, "little") for token in ids)).hexdigest()


def _stop_read(new: list, ends=(WORDS,)) -> dict:
    """The stop of a request as a result of a card run states it, read here from the new ids the run dumped and the end
    ids of the checkpoint (``ends``; the generated checkpoint has one, the id behind its words)."""
    end = next((place + 1 for place, token in enumerate(new) if token in ends), None)
    return {"new_ids": len(new), "new_ids_sha256": _ids_digest(new), "end_id_among_new_ids": end is not None, "first_end_id_position": end}


CARD_PROMPTS = {
    "pi": {"messages": [{"role": "user", "content": "w3 w1 w4 w1 w5"}]},
    "nines": {"messages": [{"role": "system", "content": "w7"}, {"role": "user", "content": "w9 w9"}], "chat_template_kwargs": {"enable_thinking": False}},
}


def test_a_run_of_a_benchmark_card_takes_its_prompts_and_its_count_from_the_cell_and_names_the_cell_in_what_it_writes(tmp_path, monkeypatch, capsys):
    """``main()`` with ``--benchmark-card FILE --benchmark-cell ID`` on the CPU, on a checkpoint directory generated here,
    on the reference stack, to its last line.  The requests are the cell's prompts in the cell's order, each with its
    template options, and every one makes the cell's count of new tokens; the run names its benchmark before the load,
    and the file of ``--dump-tokens`` holds a ``benchmark_card`` field: the digest of the card's bytes and of the cell's
    canonical definition (both formed here), every prompt with the digest of the ids it became and the template options
    as run, and the stop read from its new ids.  A card that pins the ids digests of this checkpoint runs the same; a
    pin that is not the prompt's is one ERROR line before the load.  A run without the two flags writes ``null``."""
    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint")
    sample = _sample_on_the_cpu(monkeypatch)
    cell = {"prompts": ["nines", "pi"], "new_tokens": 6, "sampling": "greedy", "draft_tokens": 0, "draft_list": None, "statistic": "sum_of_spans"}
    card = _card_file(tmp_path / "cards", CARD_PROMPTS, {"c": cell, "another": {**cell, "new_tokens": 4}})
    arguments = ["--model", str(directory), "--stack", "reference", "--dump-tokens", str(tmp_path / "ids.json")]
    capsys.readouterr()
    code = sample.main([*arguments, "--benchmark-card", str(card), "--benchmark-cell", "c"])
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert code == 0 and lines[-1] == "[00] RAN reference stack (no provider checked)", err[-3000:]
    assert str(tmp_path) not in out + err, "the card is named by its file's own name"
    dumped = json.loads((tmp_path / "ids.json").read_text())
    runs, block = dumped["runs"], dumped["benchmark_card"]
    assert [run["prompt_ids"] for run in runs] == [[[7, 9, 9]], [[3, 1, 4, 1, 5]]], "the cell's prompts, in the cell's order"
    assert [len(run["ids"][0]) for run in runs] == [6, 6] and out.count("\n") == 2, "the cell's count of new tokens, for every prompt"
    # the identity, formed here: the bytes of the file, the canonical definition of the cell
    digest = hashlib.sha256(card.read_bytes()).hexdigest()
    named = [{"id": "nines", **CARD_PROMPTS["nines"], "ids_sha256": None}, {"id": "pi", **CARD_PROMPTS["pi"], "chat_template_kwargs": {}, "ids_sha256": None}]
    protocol = {"new_tokens": 6, "sampling": "greedy", "draft_tokens": 0, "draft_list_sha256": None, "statistic": "sum_of_spans"}
    definition = {"format": "model-sample-benchmark-card/1", "prompts": named, **protocol}
    of_cell = hashlib.sha256(json.dumps(definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    assert {key: block[key] for key in ("format", "file", "card", "card_sha256", "cell", "cell_sha256")} == {
        "format": "model-sample-benchmark-card/1",
        "file": "card.json",
        "card": "made-up",
        "card_sha256": digest,
        "cell": "c",
        "cell_sha256": of_cell,
    }
    assert block["protocol"] == {**protocol, "intervals": 5, "concurrency": 1}
    # every prompt as run: the ids it became, the template options, and the stop read from its new ids
    assert block["prompts"] == [
        {
            "id": "nines",
            "tokens": 3,
            "ids_sha256": _ids_digest([7, 9, 9]),
            "chat_template_kwargs": {"enable_thinking": False},
            "stop": _stop_read(runs[0]["ids"][0]),
        },
        {"id": "pi", "tokens": 5, "ids_sha256": _ids_digest([3, 1, 4, 1, 5]), "chat_template_kwargs": {}, "stop": _stop_read(runs[1]["ids"][0])},
    ]
    # the lines: the benchmark before the load, the result behind the runs
    before = "[00] benchmark card card.json, cell c: 2 prompts, 6 new tokens each (forced), greedy, plain decode, statistic sum_of_spans; "
    before += f"card sha256 {digest[:12]}, cell sha256 {of_cell[:12]}"
    table = next(index for index, line in enumerate(lines) if line.startswith("served by (decided before the load"))
    assert lines.index(before) < table and "the default prompt" not in err
    behind = [line[len("[00] benchmark card: ") :] for line in lines if line.startswith("[00] benchmark card: ")]
    assert behind == block["lines"] and behind[0] == f"card.json, cell c: card sha256 {digest[:12]}, cell sha256 {of_cell[:12]}"
    assert behind[1].startswith("an end id among the new ids: ") and len(behind) == 2

    # the other cell of the same card: the same card digest, another cell digest, its own count
    code = sample.main([*arguments, "--benchmark-card", str(card), "--benchmark-cell", "another"])
    capsys.readouterr()
    other = json.loads((tmp_path / "ids.json").read_text())
    assert code == 0 and [len(run["ids"][0]) for run in other["runs"]] == [4, 4]
    assert other["benchmark_card"]["card_sha256"] == digest and other["benchmark_card"]["cell_sha256"] != of_cell
    assert [run["ids"][0] for run in other["runs"]] == [run["ids"][0][:4] for run in runs], "the same prompts: the same tokens, as far as they go"

    assert block["sequences"] == [1] and other["benchmark_card"]["sequences"] == [1]
    # two sequences: a fixed batch of every prompt -- the same benchmark by its digests, and the result and the run's lines say it
    code = sample.main([*arguments, "--benchmark-card", str(card), "--benchmark-cell", "c", "--sequences", "2"])
    batch_err = capsys.readouterr().err.splitlines()
    batch = json.loads((tmp_path / "ids.json").read_text())
    assert code == 0 and [len(run["ids"]) for run in batch["runs"]] == [2, 2] and batch["benchmark_card"]["sequences"] == [2]
    assert (batch["benchmark_card"]["cell_sha256"], batch["benchmark_card"]["protocol"]) == (of_cell, block["protocol"])
    said = "[00] benchmark card: a fixed batch of 2 sequences of every prompt, started together: the cell is one request at a time, "
    assert said + "and a figure of this run is per sequence of a batch" in batch_err

    # a card that pins the ids digests of this checkpoint: the same run, under the digest of a cell that holds the pins
    pins = {"pi": _ids_digest([3, 1, 4, 1, 5]), "nines": _ids_digest([7, 9, 9])}
    pinned = _card_file(tmp_path / "cards", {name: {**prompt, "ids_sha256": pins[name]} for name, prompt in CARD_PROMPTS.items()}, {"c": cell}, "pinned.json")
    code = sample.main([*arguments, "--benchmark-card", str(pinned), "--benchmark-cell", "c"])
    capsys.readouterr()
    held = json.loads((tmp_path / "ids.json").read_text())
    assert code == 0 and held["runs"] == runs and [prompt["ids_sha256"] for prompt in held["benchmark_card"]["prompts"]] == [pins["nines"], pins["pi"]]
    assert held["benchmark_card"]["cell_sha256"] != of_cell, "a pin is part of the cell's definition"
    # a pin that is not the digest of what the prompt becomes here: the run's prompt is not the card's, said before the load
    wrong = {"pi": {**CARD_PROMPTS["pi"], "ids_sha256": _ids_digest([3, 1, 4, 1, 6])}, "nines": CARD_PROMPTS["nines"]}
    (tmp_path / "ids.json").rename(tmp_path / "ids_of_the_pinned_run.json")
    code = sample.main([*arguments, "--benchmark-card", str(_card_file(tmp_path / "cards", wrong, {"c": cell}, "wrong.json")), "--benchmark-cell", "c"])
    refused = capsys.readouterr().err.splitlines()
    sentence = f"[00] ERROR --benchmark-cell c, prompt pi: the card pins ids_sha256 {_ids_digest([3, 1, 4, 1, 6])} and this checkpoint's chat template and "
    sentence += f"tokenizer make 5 ids of sha256 {pins['pi']}: not the prompt of the card"
    assert code == 1 and refused[-1] == sentence, refused[-3:]
    assert not any(line.startswith(("served by (decided before the load", "[00] stage ")) for line in refused) and not (tmp_path / "ids.json").exists()

    # a run without the two flags is a run of what was typed, and its file says so
    code = sample.main([*arguments, "--prompt", "w3 w1 w4 w1 w5", "--force-tokens", "6"])
    typed = capsys.readouterr().err
    plain = json.loads((tmp_path / "ids.json").read_text())
    assert code == 0 and "benchmark_card" in plain and plain["benchmark_card"] is None and "benchmark card" not in typed
    assert plain["runs"][0]["ids"] == runs[1]["ids"], "the same prompt and count typed by hand: the same tokens, and nothing that says which benchmark"
    # the flags a cell stands for are refused beside it by the program's own usage error
    typed_beside = ["--model", str(directory), "--benchmark-card", str(card), "--benchmark-cell", "c", "--prompt", "w3"]
    sentence = "--prompt does not apply beside --benchmark-card: the card's cell names the prompts of the run, and nothing else does"
    _is_the_usage_error(sample, monkeypatch, capsys, typed_beside, sentence)


def test_a_run_of_a_benchmark_card_with_draft_tokens_takes_the_count_and_the_list_from_the_cell(tmp_path, monkeypatch, capsys):
    """``main()`` on the cell of a card that names draft tokens, on the CPU, on a checkpoint directory with a drafter, on
    the reference stack: the run is the run with draft tokens -- the cell's count a step, proposed from the list the
    card names beside itself and whose bytes it states -- on every prompt of the cell, each making the cell's count of
    new tokens.  The file of ``--dump-tokens`` names the card and the cell, the draft tokens and the digest of their
    list.  More than one sequence stays refused, in the session's own sentence."""
    from model_samples import loop, sampling

    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint", drafter=True)
    listed = json.dumps(list(range(0, WORDS + 1, 2))).encode()
    cell = {"prompts": ["pi", "nines"], "new_tokens": 9, "sampling": "greedy", "draft_tokens": 3, "statistic": "median_of_medians"}
    cell["draft_list"] = {"file": "draft_vocab.json", "sha256": hashlib.sha256(listed).hexdigest()}
    card = _card_file(tmp_path / "cards", CARD_PROMPTS, {"drafted": cell})
    (tmp_path / "cards" / "draft_vocab.json").write_bytes(listed)
    sample = _sample_on_the_cpu(monkeypatch)
    arguments = ["--model", str(directory), "--stack", "reference", "--benchmark-card", str(card), "--benchmark-cell", "drafted"]
    windows, compared = [], sampling.accepted
    monkeypatch.setattr(sampling, "accepted", lambda window, greedy: compared(window, greedy) if windows.append(list(window)) is None else None)
    capsys.readouterr()
    code = sample.main([*arguments, "--dump-tokens", str(tmp_path / "ids.json")])
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert code == 0 and lines[-1] == "[02] RAN reference stack (no provider checked)", err[-3000:]
    assert str(tmp_path) not in out + err
    drafts = [token for window in windows for token in window[1:]]
    assert len(drafts) == 3 * len(windows) > 0 and all(token % 2 == 0 for token in drafts), "3 draft tokens a step, proposed from the card's list"
    dumped = json.loads((tmp_path / "ids.json").read_text())
    runs, block = dumped["runs"], dumped["benchmark_card"]
    assert (dumped["sample"], dumped["draft_tokens"]) == ("qwen_dense/02_speculative_decode", 3)
    assert [run["prompt_ids"] for run in runs] == [[[3, 1, 4, 1, 5]], [[7, 9, 9]]] and [len(run["ids"][0]) for run in runs] == [9, 9]
    digest = hashlib.sha256(card.read_bytes()).hexdigest()
    assert (block["file"], block["card_sha256"], block["cell"]) == ("card.json", digest, "drafted")
    assert block["protocol"] == {
        "new_tokens": 9,
        "intervals": 8,
        "sampling": "greedy",
        "draft_tokens": 3,
        "draft_list_sha256": cell["draft_list"]["sha256"],
        "statistic": "median_of_medians",
        "concurrency": 1,
    }
    assert block["prompts"] == [
        {"id": "pi", "tokens": 5, "ids_sha256": _ids_digest([3, 1, 4, 1, 5]), "chat_template_kwargs": {}, "stop": _stop_read(runs[0]["ids"][0])},
        {
            "id": "nines",
            "tokens": 3,
            "ids_sha256": _ids_digest([7, 9, 9]),
            "chat_template_kwargs": {"enable_thinking": False},
            "stop": _stop_read(runs[1]["ids"][0]),
        },
    ]
    before = "[02] benchmark card card.json, cell drafted: 2 prompts, 9 new tokens each (forced), greedy, 3 draft tokens a step, statistic median_of_medians; "
    before += f"card sha256 {digest[:12]}, cell sha256 {block['cell_sha256'][:12]}"
    listing = "[02] draft vocabulary draft_vocab.json: 136 ids of the model's 272, in ascending order (136 entries listed, none dropped)"
    table = next(index for index, line in enumerate(lines) if line.startswith("served by (decided before the load"))
    assert lines.index(before) < table and lines.index(listing) < table and "1 sequence, 3 drafted tokens a step | stack reference" in lines[1]
    assert [line[len("[02] benchmark card: ") :] for line in lines if line.startswith("[02] benchmark card: ")] == block["lines"]
    # concurrency stays 1: a cell with draft tokens and more than one sequence is the session's refusal, as without a card
    code = sample.main([*arguments, "--sequences=2"])
    out, err = capsys.readouterr()
    assert (code, out, err.splitlines()[-1]) == (1, "", f"[02] ERROR --sequences 2: {loop.ONE_SEQUENCE}")
    # a list that is not the bytes the card states is not the card's list: a usage error, before anything is read of the checkpoint
    (tmp_path / "cards" / "draft_vocab.json").write_bytes(listed + b"\n")
    with pytest.raises(SystemExit) as stop:
        sample.main(arguments)
    said = capsys.readouterr().err.splitlines()[-1]
    assert (
        stop.value.code == 2
        and ' error: --benchmark-card card.json: cell drafted: "draft_list": draft_vocab.json has sha256 ' in said
        and said.endswith(": not the list of this card")
    )


def test_a_run_of_a_benchmark_card_reads_the_stop_with_the_end_ids_of_its_checkpoint(tmp_path, monkeypatch, capsys):
    """The stop of a card run is read from the new ids AND the end ids of the run's checkpoint: through ``main()``, on a
    checkpoint whose ``generation_config.json`` names two end ids -- the id behind the words and an id the cell's forced
    tokens hold on a checkpoint that does not name it -- the read of every prompt is handed exactly those two, in the
    plain run and in the run with draft tokens, and the ``stop`` of every prompt in the file of ``--dump-tokens`` is
    the read made here from the ids the file holds.  The count of a cell is a forced count, so the loop keeps both ids
    out of the model's token choice: the run's tokens are the other checkpoint's up to the place of that id and
    another id there, and the stop of every prompt says that no end id is among its new ids."""
    import benchmark_card

    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint", drafter=True)
    listed = json.dumps(list(range(0, WORDS + 1, 2))).encode()
    cell = {"prompts": ["nines", "pi"], "new_tokens": 6, "sampling": "greedy", "draft_tokens": 0, "draft_list": None, "statistic": "sum_of_spans"}
    drafted = {**cell, "new_tokens": 9, "draft_tokens": 3, "draft_list": {"file": "draft_vocab.json", "sha256": hashlib.sha256(listed).hexdigest()}}
    card = _card_file(tmp_path / "cards", CARD_PROMPTS, {"c": cell, "d": drafted})
    (tmp_path / "cards" / "draft_vocab.json").write_bytes(listed)
    sample = _sample_on_the_cpu(monkeypatch)

    def run(checkpoint, cell_id):
        arguments = ["--model", str(checkpoint), "--stack", "reference", "--benchmark-card", str(card), "--dump-tokens", str(tmp_path / "ids.json")]
        code = sample.main([*arguments, "--benchmark-cell", cell_id])
        last = capsys.readouterr().err.splitlines()[-1]
        assert code == 0 and last.endswith("RAN reference stack (no provider checked)"), last
        return json.loads((tmp_path / "ids.json").read_text())

    made = run(directory, "c")["runs"][1]["ids"][0]  # the six forced tokens of the prompt pi
    place = max(index for index, token in enumerate(made) if token not in made[:index])  # the last of them that is not made before
    ends = (made[place], WORDS)
    ending = _checkpoint_directory(tmp_path / "ending", generation={"eos_token_id": list(ends), "do_sample": True}, drafter=True)
    handed, read = [], benchmark_card.end_id_read
    monkeypatch.setattr(benchmark_card, "end_id_read", lambda ids, end_ids: handed.append(tuple(end_ids)) or read(ids, end_ids))
    for cell_id, count in (("c", 6), ("d", 9)):
        del handed[:]
        dumped = run(ending, cell_id)
        assert len(handed) == 2 and all(sorted(given) == sorted(ends) for given in handed), (cell_id, handed)
        stops = [prompt["stop"] for prompt in dumped["benchmark_card"]["prompts"]]
        assert stops == [_stop_read(each["ids"][0], ends) for each in dumped["runs"]] and [stop["new_ids"] for stop in stops] == [count, count]
        said = [f"{prompt['id']} at new token {prompt['stop']['first_end_id_position']}" for prompt in dumped["benchmark_card"]["prompts"]]
        said = [line for line, stop in zip(said, stops) if stop["end_id_among_new_ids"]]
        assert dumped["benchmark_card"]["lines"][-1] == f"an end id among the new ids: {', '.join(said) if said else 'in no prompt'}"
        # the forced count of the cell: neither end id is chosen -- the id of the other checkpoint's run is replaced where it stood
        ids = dumped["runs"][1]["ids"][0]
        assert ids[:place] == made[:place] and ids[place] != made[place], (cell_id, ids, made)
        assert not set(ends) & {token for each in dumped["runs"] for token in each["ids"][0]} and not said, (cell_id, said)


def test_a_count_of_a_cell_beyond_the_context_names_the_cell_and_no_flag_the_card_refuses(tmp_path, monkeypatch, capsys):
    """``--max-model-len`` is not the cell's, and it cannot cut a forced count: a cell whose count does not fit beside a
    prompt is one ``ERROR`` line before the load, in both kinds of run.  The line names the cell as the source of the
    count and offers the context length alone -- never ``--force-tokens``, which nobody typed and which is a usage
    error beside the card, and never a lower count to ask for.  A count typed by hand keeps its flag in the line."""
    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint", drafter=True)
    listed = json.dumps(list(range(0, WORDS + 1, 2))).encode()
    cell = {"prompts": ["nines", "pi"], "new_tokens": 7, "sampling": "greedy", "draft_tokens": 0, "draft_list": None, "statistic": "sum_of_spans"}
    drafted = {**cell, "prompts": ["pi"], "new_tokens": 9, "draft_tokens": 3}
    drafted["draft_list"] = {"file": "draft_vocab.json", "sha256": hashlib.sha256(listed).hexdigest()}
    card = _card_file(tmp_path / "cards", CARD_PROMPTS, {"c": cell, "d": drafted})
    (tmp_path / "cards" / "draft_vocab.json").write_bytes(listed)
    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    of_card = ["--model", str(directory), "--stack", "reference", "--benchmark-card", str(card), "--benchmark-cell"]

    def last_line(arguments):
        capsys.readouterr()
        code = sample.main(arguments)
        return code, capsys.readouterr().err.splitlines()[-1]

    code, last = last_line([*of_card, "c", "--max-model-len", "9"])
    sentence = "[00] ERROR --benchmark-cell c, prompt nines: 3 prompt tokens + 7 new tokens (the count of the card's cell) are 10 positions and "
    assert (code, last) == (1, sentence + "--max-model-len is 9; raise --max-model-len")
    code, last = last_line([*of_card, "c", "--max-model-len", "10"])  # the first prompt fits, the second does not
    sentence = "[00] ERROR --benchmark-cell c, prompt pi: 5 prompt tokens + 7 new tokens (the count of the card's cell) are 12 positions and "
    assert (code, last) == (1, sentence + "--max-model-len is 10; raise --max-model-len")
    code, last = last_line([*of_card, "d", "--max-model-len", "12"])
    sentence = "[02] ERROR --benchmark-cell d, prompt pi: 5 prompt tokens + 9 new tokens (the count of the card's cell) and the rows the last verify step "
    assert (code, last) == (1, sentence + "writes behind the last new token (2) are 16 positions and --max-model-len is 12; raise --max-model-len")
    with pytest.raises(AssertionError, match="reached a load"):  # the context that holds the cell: the run goes on to its load
        sample.main([*of_card, "c", "--max-model-len", "12"])
    # the same count typed by hand: the flag is the source, and a lower count is a remedy
    code, last = last_line(["--model", str(directory), "--stack", "reference", "--prompt", "w7 w9 w9", "--force-tokens", "7", "--max-model-len", "9"])
    sentence = "[00] ERROR --prompt 1: 3 prompt tokens + 7 new tokens (--force-tokens 7) are 10 positions and --max-model-len is 9; "
    assert (code, last) == (1, sentence + "ask for at most 6 new tokens, or raise --max-model-len")


def _sample_and_the_sessions_of_its_runs(monkeypatch):
    """The sample's program on the CPU, where a load is an ``AssertionError``, and the list that every session a
    call of its ``main()`` builds is added to."""
    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    model_samples = importlib.import_module("model_samples")
    through, built = model_samples.Session, []
    monkeypatch.setattr(model_samples, "Session", lambda model, text, **options: built.append(through(model, text, **options)) or built[-1])
    return sample, built


def _a_request_of_a_drafting_checkpoint(tmp_path):
    """The arguments of a speculative run on the reference stack with a generated checkpoint that carries a drafter, its
    draft vocabulary and one prompt."""
    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint", drafter=True)
    (tmp_path / "draft_vocab.json").write_text(json.dumps(list(range(0, WORDS + 1, 2))))
    return ["--model", str(directory), "--stack", "reference", "--draft-vocab", str(tmp_path / "draft_vocab.json"), "--prompt", "w1 w2 w3"]


def _prompt_and_rows(line):
    """The prompt tokens a line of the limit counts and the rows behind the last new token it counts beside them."""
    (prompt,) = re.findall(r"(\d+) prompt tokens|the prompt is (\d+) tokens", line)
    (rows,) = re.findall(r"verify step writes behind the last new token \((\d+)\)", line)
    return int(prompt[0] or prompt[1]), int(rows)


def test_a_speculative_request_that_names_no_limit_is_cut_to_what_fits_with_its_last_verify_step(tmp_path, monkeypatch, capsys):
    """The last verify step of a speculative run writes a row for every drafted token, all but one of them behind the
    last new token: the limit of new tokens is held against the context together with those rows.  A request that
    names no limit, under a context its default limit does not fit, has the default cut to what fits: the run says so
    in one line and reaches the load with sessions that hold exactly the context length.  The count that line names is
    the limit: asked for, it fills the context the same way, and one more does not fit."""
    sample, built = _sample_and_the_sessions_of_its_runs(monkeypatch)
    request = [*_a_request_of_a_drafting_checkpoint(tmp_path), "--max-model-len", "100"]
    capsys.readouterr()
    with pytest.raises(AssertionError, match="reached a load"):
        sample.main(_draft(request))
    err = capsys.readouterr().err
    assert "ERROR" not in err and len(built) == 2 and {(session.capacity, session.max_model_len) for session in built} == {(100, 100)}
    (said,) = [line for line in err.splitlines() if "not the default" in line]
    assert said.startswith("[02] --prompt 1: ") and "--max-model-len 100" in said, said
    (cut,) = re.findall(r"up to (\d+) new tokens", said)
    assert sum(_prompt_and_rows(said)) + int(cut) == 100, said  # the prompt, the rows behind the last new token and the cut fill the context
    built.clear()
    with pytest.raises(AssertionError, match="reached a load"):
        sample.main(_draft([*request, "--max-tokens", cut]))
    assert {session.capacity for session in built} == {100} and "not the default" not in capsys.readouterr().err
    assert sample.main(_draft([*request, "--max-tokens", str(int(cut) + 1)])) == 1


def test_the_count_an_error_line_of_a_run_with_draft_tokens_names_reaches_the_load_and_one_more_does_not(tmp_path, monkeypatch, capsys):
    """A limit of new tokens somebody asked for that does not fit the context together with the rows of the last verify
    step is one ``[02] ERROR`` line before anything is planned.  The count that line names is the largest that fits:
    asked for, it reaches the load with sessions that hold exactly the context length, and one more is the line again,
    with the same count.  With a checkpoint (``--max-tokens``) and in the seeded run (``--force-tokens``)."""
    sample, built = _sample_and_the_sessions_of_its_runs(monkeypatch)
    checkpoint = [*_a_request_of_a_drafting_checkpoint(tmp_path), "--max-model-len", "100"]
    for arguments, flag in ((checkpoint, "--max-tokens"), (["--stack", "reference", "--max-model-len", "50"], "--force-tokens")):
        length = int(arguments[-1])

        def refused(asked):
            capsys.readouterr()
            code = sample.main(_draft([*arguments, flag, str(asked)]))
            out, err = capsys.readouterr()
            last = err.splitlines()[-1]
            assert code == 1 and out == "" and "served by" not in err and err.count(" ERROR ") == 1, (flag, asked, err[-600:])
            assert last.startswith("[02] ERROR ") and f"({flag} {asked})" in last and f"--max-model-len is {length}" in last, last
            (most,) = re.findall(r"ask for at most (\d+) new tokens", last)
            (positions,) = re.findall(r"are (\d+) positions", last)
            return int(most), int(positions), last

        most, positions, line = refused(200)
        built.clear()
        with pytest.raises(AssertionError, match="reached a load"):
            sample.main(_draft([*arguments, flag, str(most)]))
        assert "ERROR" not in capsys.readouterr().err, (flag, most)
        assert len(built) == 2 and {(session.capacity, session.max_model_len) for session in built} == {(length, length)}, (flag, most)
        assert positions == 200 + length - most == 200 + sum(_prompt_and_rows(line)), line  # the prompt, the tokens asked for, the rows behind them
        assert refused(most + 1)[:2] == (most, length + 1), (flag, most)


def test_a_speculative_request_no_count_fits_for_is_one_error_line_that_names_none(tmp_path, monkeypatch, capsys):
    """Where the prompt and the rows of the last verify step leave no position for a new token, a request -- one that
    names no limit and one that names one -- is one ``[02] ERROR`` line before anything is planned.  No line of that
    run names a count of new tokens, neither to decode nor to ask for; the line says to raise ``--max-model-len``.
    One position more, and one new token fits."""
    sample, built = _sample_and_the_sessions_of_its_runs(monkeypatch)
    request = _a_request_of_a_drafting_checkpoint(tmp_path)
    with pytest.raises(AssertionError, match="reached a load"):
        sample.main(_draft([*request, "--max-tokens", "1"]))
    full = max(session.capacity for session in built) - 1  # the prompt and the rows behind the last new token: a context they fill
    for limit in ([], ["--max-tokens", "1"]):
        capsys.readouterr()
        code = sample.main(_draft([*request, "--max-model-len", str(full), *limit]))
        out, err = capsys.readouterr()
        last = err.splitlines()[-1]
        assert code == 1 and out == "" and "served by" not in err and err.count(" ERROR ") == 1, (limit, err[-600:])
        assert last.startswith("[02] ERROR --prompt 1: ") and last.endswith("raise --max-model-len") and sum(_prompt_and_rows(last)) == full, last
        assert re.findall(r"\d+ new tokens", err) == [], (limit, err[-600:])
    built.clear()
    with pytest.raises(AssertionError, match="reached a load"):
        sample.main(_draft([*request, "--max-model-len", str(full + 1), "--max-tokens", "1"]))
    assert {(session.capacity, session.max_model_len) for session in built} == {(full + 1, full + 1)}


def test_the_rows_the_speculative_limit_holds_are_one_fewer_than_the_tokens_the_configuration_drafts(tmp_path, monkeypatch, capsys):
    """The rows the limit of new tokens is held with are the ones the last verify step writes behind the last new
    token: one fewer than the tokens ``--speculative-config`` drafts.  A step that drafts one token writes none, and
    the line of a limit that does not fit names none; a step that drafts two writes one, and the line names it.  At
    either count the count the line names reaches the load with sessions that hold exactly the context length, one
    more does not, and one more drafted token leaves one new token fewer."""
    sample, built = _sample_and_the_sessions_of_its_runs(monkeypatch)
    request = [*_a_request_of_a_drafting_checkpoint(tmp_path), "--max-model-len", "100"]
    fits = {}
    for drafted in (1, 2):
        config = json.dumps({"method": "mtp", "num_speculative_tokens": drafted, "use_local_argmax_reduction": True})
        arguments = [*request, "--speculative-config", config]
        capsys.readouterr()
        assert sample.main(_draft([*arguments, "--max-tokens", "200"])) == 1
        last = capsys.readouterr().err.splitlines()[-1]
        rows = re.findall(r"verify step writes behind the last new token \((\d+)\)", last)
        assert last.startswith("[02] ERROR ") and rows == [str(drafted - 1)][: drafted - 1], last  # a run that writes no row names none
        (most,) = re.findall(r"ask for at most (\d+) new tokens", last)
        built.clear()
        with pytest.raises(AssertionError, match="reached a load"):
            sample.main(_draft([*arguments, "--max-tokens", most]))
        assert len(built) == 2 and {(session.capacity, session.max_model_len) for session in built} == {(100, 100)}, drafted
        assert sample.main(_draft([*arguments, "--max-tokens", str(int(most) + 1)])) == 1
        fits[drafted] = int(most)
    assert fits[1] - fits[2] == 1, fits


# --------------------------------------------------------------------------- a run with draft tokens: its configuration, its flags, its last line

SPECULATIVE = {"method": "mtp", "num_speculative_tokens": 5, "use_local_argmax_reduction": True}
#: every key of a speculative configuration the sample holds, with one value it is refused at; a refused key is refused at any
SPECULATIVE_KEYS = {
    "method": "eagle3",
    "num_speculative_tokens": 0,
    "use_local_argmax_reduction": False,
    "rejection_sample_method": "synthetic",
    "draft_sample_method": "probabilistic",
    "enable_adaptive_verification": True,
    "disable_padded_drafter_batch": True,
    "parallel_drafting": True,
    "use_heterogeneous_vocab": True,
    "model": "/data/somebody/another-drafter",
    "quantization": "fp8",
    "revision": "a-branch-of-somebody",
    "code_revision": "a-branch-of-somebody",
    "draft_load_config": {"download_dir": "/data/somebody"},
    "draft_lm_head_quantization": "nvfp4",
    "max_model_len": 4096,
    "synthetic_acceptance_rates": [0.9, 0.8, 0.7, 0.6, 0.5],
    "synthetic_acceptance_length": 4.5,
    "num_speculative_tokens_per_batch_size": [[1, 8, 5]],
    "enforce_eager": True,
    "tensor_parallel_size": 2,
    "draft_tensor_parallel_size": 1,
    "moe_backend": "auto",
    "attention_backend": "auto",
    "kv_cache_dtype": "auto",
    "index_share_for_mtp_iteration": True,
    "disable_eagle_block_drop": False,
    "disable_lookahead_block_hashes": False,
    "prompt_lookup_max": 4,
    "prompt_lookup_min": 2,
    "suffix_decoding_max_tree_depth": 24,
    "suffix_decoding_max_cached_requests": 10000,
    "suffix_decoding_max_spec_factor": 1.0,
    "suffix_decoding_min_token_prob": 0.1,
    "dspark_draft_topk": 4,
    "xpress_topc": 2,
    "fly_window_size": 4,
    "fly_entropy_threshold": 0.3,
    "fly_entropy_top_k": 3,
}
SHOWN = "--speculative-config"


def _configured(**keys):
    """The line and the count of the default object with ``keys`` set (``None``: as JSON ``null``)."""
    import serving_options

    return serving_options.parse_speculative_config(json.dumps({**SPECULATIVE, **keys}), SHOWN)


def test_the_speculative_configuration_is_one_json_object_answered_key_by_key():
    """Every key of the object lands in exactly one table -- read, neutral, refused -- and a key no table holds is refused
    by its name: a key of this object selects what is launched, so none is printed and ignored.  The line a run prints
    holds the names of the keys and the values the tables know; a boolean is compared with a boolean only."""
    import serving_options

    read, neutral, refused = serving_options.SPECULATIVE_READ, serving_options.SPECULATIVE_NEUTRAL, serving_options.SPECULATIVE_REFUSED
    assert len(read) + len(neutral) + len(refused) == len({*read, *neutral, *refused}) == 39, "no key is in two tables"
    assert set(SPECULATIVE_KEYS) == {*read, *neutral, *refused}, "a key added to a table comes with a value this module refuses it at"
    assert (list(read), list(neutral)[:2]) == (list(SPECULATIVE), ["rejection_sample_method", "draft_sample_method"])
    for reason in (*(why for _, why in read.values()), *(why for _, why in neutral.values()), *refused.values()):
        assert reason and reason[0].islower() and not reason.endswith("."), reason
    drafted, line = serving_options.parse_speculative_config(serving_options.SPECULATIVE_DEFAULT, f"{SHOWN} (the default)")
    said = f'{SHOWN} (the default): read: method "mtp", num_speculative_tokens 5, '
    assert (drafted, line) == (5, said + "use_local_argmax_reduction true.") and json.loads(serving_options.SPECULATIVE_DEFAULT) == SPECULATIVE
    # the count is any whole number from 1: which counts a stack serves is its rows' answer, at the plan
    assert [_configured(num_speculative_tokens=count)[0] for count in (1, 3, 7, 12)] == [1, 3, 7, 12]
    full = _configured(draft_sample_method="greedy", rejection_sample_method="standard", parallel_drafting=False, use_heterogeneous_vocab=None, model=None)
    assert full[1].endswith(
        'use_local_argmax_reduction true. At the value that changes nothing: draft_sample_method "greedy", rejection_sample_method "standard", '
        "parallel_drafting false."
    ), "null is the key left out, for a neutral key and for a refused one"
    # true is not 1, and a count is a whole number: nothing is converted
    for name, value in (
        ("num_speculative_tokens", True),
        ("num_speculative_tokens", 5.0),
        ("num_speculative_tokens", "5"),
        ("num_speculative_tokens", -1),
        ("use_local_argmax_reduction", 1),
        ("use_local_argmax_reduction", "true"),
        ("method", "MTP"),
        ("method", ["mtp"]),
    ):
        with pytest.raises(ValueError, match=re.escape(f'{SHOWN}: "{name}": {json.dumps(value)} is not served: ')):
            _configured(**{name: value})
    for name, value in (("enable_adaptive_verification", 0), ("parallel_drafting", "false"), ("draft_sample_method", "Greedy")):
        with pytest.raises(ValueError, match=re.escape(f'{SHOWN}: "{name}": {json.dumps(value)} would change what is launched and is not served: ')):
            _configured(**{name: value})
    # a key no table holds: refused by its name, as a JSON string -- a name is whatever the object's author wrote
    unknown = (("frobnicate", '"frobnicate"', 1), ("num_speculative_token", '"num_speculative_token"', None), ("a\n[02] PASS", '"a\\n[02] PASS"', 1))
    for name, shown, value in unknown:  # ... whatever it holds: null is a key left out for a key a table holds, not for a mistyped name
        with pytest.raises(ValueError) as refusal:
            _configured(**{name: value})
        assert str(refusal.value).startswith(f"{SHOWN}: {shown} ") and "not a key this sample holds" in str(refusal.value), name
    # a reason is true of its key: "another speculative method" is said of no option of the method mtp or of a way to keep tokens
    other = {name for name, reason in refused.items() if reason.startswith("it is an option of another speculative method")}
    kept = {"synthetic_acceptance_rates", "synthetic_acceptance_length", "fly_window_size", "fly_entropy_threshold", "fly_entropy_top_k"}
    assert len(other) == 10 and not other & {"index_share_for_mtp_iteration", *kept} and len({refused[name] for name in kept}) == 1
    assert refused["index_share_for_mtp_iteration"].startswith("it overrides a field of the drafter's own configuration: ")
    # text that is not a JSON object
    for text, token in (
        ("{'method': 'mtp'}", "not JSON"),
        ("", "not JSON"),
        ("[1, 2]", "is not a JSON object"),
        ('"mtp"', "is not a JSON object"),
        ("5", "is not a JSON object"),
        ("null", "is not a JSON object"),
    ):
        with pytest.raises(ValueError) as refusal:
            serving_options.parse_speculative_config(text, SHOWN)
        assert str(refusal.value).startswith(f"{SHOWN}: ") and token in str(refusal.value), text


@pytest.mark.parametrize("name", sorted(SPECULATIVE_KEYS))
def test_a_key_of_the_speculative_configuration_is_answered_by_the_table(name):
    """One case per key: a key that is read is held to what is accepted and must be named; a neutral key is accepted at its
    value and at ``null`` and refused by name at another; a key the table refuses is refused at any value, with its
    reason, and what it holds is not printed back."""
    import serving_options

    wrong = SPECULATIVE_KEYS[name]
    if name in serving_options.SPECULATIVE_READ:
        values, reason = serving_options.SPECULATIVE_READ[name]
        accepted = ", ".join(json.dumps(value) for value in values) or "a whole number from 1"
        with pytest.raises(ValueError) as refusal:
            _configured(**{name: wrong})
        assert str(refusal.value) == f'{SHOWN}: "{name}": {json.dumps(wrong)} is not served: {reason}. Accepted: {accepted}'
        without = {key: value for key, value in SPECULATIVE.items() if key != name}
        for text in (json.dumps(without), json.dumps({**without, name: None})):  # left out, or null: the same
            with pytest.raises(ValueError) as refusal:
                serving_options.parse_speculative_config(text, SHOWN)
            assert str(refusal.value) == f'{SHOWN}: "{name}" is not named: {reason}. Accepted: {accepted}'
        assert f"{name} {json.dumps(SPECULATIVE[name])}" in _configured()[1]
    elif name in serving_options.SPECULATIVE_NEUTRAL:
        values, reason = serving_options.SPECULATIVE_NEUTRAL[name]
        for value in values:
            drafted, line = _configured(**{name: value})
            assert drafted == 5 and line.endswith(f" At the value that changes nothing: {name} {json.dumps(value)}.")
        assert _configured(**{name: None}) == _configured(), "null is the key left out"
        accepted = ", ".join([json.dumps(value) for value in values] + ["null"])
        with pytest.raises(ValueError) as refusal:
            _configured(**{name: wrong})
        assert str(refusal.value) == (
            f'{SHOWN}: "{name}": {json.dumps(wrong)} would change what is launched and is not served: {reason}. Accepted: {accepted}, or the key left out'
        )
    else:
        reason = serving_options.SPECULATIVE_REFUSED[name]
        with pytest.raises(ValueError) as refusal:
            _configured(**{name: wrong})
        assert str(refusal.value) == f'{SHOWN}: "{name}" is not served: {reason}. Leave the key out'
        assert "somebody" not in str(refusal.value), "what somebody wrote into the key is not printed back"
        assert _configured(**{name: None}) == _configured(), "null is the key left out"


def test_the_line_before_the_load_of_a_speculative_run_states_a_rule_and_counts():
    """What a speculative run says before anything is loaded: per prompt the decode steps and the drafter's passes before
    the first token, then what every step is -- counts, never a time."""
    import serving_options

    one = serving_options.speculative_line([("the default prompt", 58)], 5)
    assert one == (
        "prompt of 58 tokens = 58 decode steps and 57 passes of the drafter before the first token; then every step is 5 draft passes and one "
        "verify step of 6 tokens, and keeps 1 to 6 of them"
    )
    two = serving_options.speculative_line([("--prompt 1", 1234), ("--messages chat.json", 1)], 1)
    assert two == (
        "prompt of 1,234 tokens (--prompt 1) = 1,234 decode steps and 1,233 passes of the drafter before the first token; "
        "prompt of 1 tokens (--messages chat.json) = 1 decode steps and 0 passes of the drafter before the first token; "
        "then every step is 1 draft pass and one verify step of 2 tokens, and keeps 1 to 2 of them"
    )
    assert not re.search(r"\d ?(?:ms|s)\b", one + two), "no time: the report measures it"


def test_the_flags_of_a_run_with_draft_tokens_say_what_they_apply_to(tmp_path, monkeypatch, capsys):
    """The flags of a run with draft tokens (``--draft-tokens 5`` here): its defaults, what each applies to and every refusal
    by its sentence -- a draft vocabulary without a checkpoint, ``--dump-census``, each the usage error (a block of the
    drafter in ``--provider`` is none: it selects a row of the drafter's plan); ``--sequences`` other than 1, a list included, one ``ERROR`` line in the session's own sentence,
    before the plan.  And what selects such a run: a client's object alone does; a draft vocabulary alone is the usage error
    of a plain run, under the program's name."""
    import serving_options
    from model_samples import loop

    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    assert sample.serving_options is serving_options and (sample.TAG, sample.DRAFT_TAG) == ("[00]", "[02]") and set(sample.STACKS) == set(loop.STACKS)
    assert sample.STACKS == (sample.SAMPLE_STACK, *sample.VALIDATION_STACKS) and sample.SAMPLE_STACK == "native", "the sample's stack first, the default"
    seeded = sample._arguments(_draft())
    assert (seeded.model, seeded.sequences, seeded.layers, seeded.force_tokens, seeded.stack) == (None, 1, 2, 32, "native")
    assert (seeded.speculative_config, seeded.draft_vocab, seeded.max_new_tokens, seeded.max_model_len) == (None, None, 256, 2051)
    assert (seeded.drafting, seeded.draft_tokens) == (True, 5)
    config = '{"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": true}'
    real = sample._arguments(["--model", "d", "--draft-vocab", "ids.json", "--speculative-config", config, "--max-tokens", "8", "--stack", "native"])
    assert (real.draft_vocab, real.speculative_config, real.max_new_tokens, real.force_tokens, real.stack) == ("ids.json", config, 8, None, "native")
    chosen = sample._arguments(_draft(["--provider", "draft.projection=torch_ref.linear"]))
    assert chosen.provider == ["draft.projection=torch_ref.linear"], "a row of the drafter is selected like a row of the model: the plan holds it"
    for wrong, sentence in (
        (["--draft-vocab", "ids.json"], "--draft-vocab needs --model: the seeded run draws its draft vocabulary from the seed"),
        (
            ["--dump-census", "census.json"],
            "--dump-census: not with draft tokens; a plain run writes the launch records of a decode step",
        ),
        (["--check-kernels", "--stack", "reference"], "--check-kernels is for a provider stack; --stack reference checks no kernel"),
        (["--model", "d", "--messages", "-", "--messages", "-"], "--messages - reads one request from standard input; it was given 2 times"),
        (["--max-tokens", "8"], "--max-tokens is for --model; the seeded run produces --force-tokens N (default 32)"),
        (["--model", "d", "--force-tokens", "40", "--max-tokens", "8"], "--force-tokens N produces exactly N tokens; --max-tokens does not apply beside it"),
        (["--model", "d", "--layers", "4"], "--layers is for the reduced model; a checkpoint has the depth it has"),
        (["--prompt", "hi"], "--prompt and --messages need --model: the seeded model has no language"),
        (["--no-stream"], "--text-out and --no-stream need --model: the seeded model's output is not language and is written nowhere"),
        (["--temperature", "0.5"], "--temperature 0.5: token choice is greedy, the token of the largest logit at every step; only 0 is accepted"),
        (["--layers", "0"], "--layers, --max-tokens, --max-model-len and --force-tokens take positive integers"),
    ):
        _is_the_usage_error(sample, monkeypatch, capsys, _draft(wrong), sentence)
    with pytest.raises(SystemExit) as stop:
        sample._arguments(["--help"])
    shown = " ".join(capsys.readouterr().out.split())  # argparse wraps its lines by the terminal's width
    assert stop.value.code == 0
    for part in (
        "--draft-tokens N",
        "--speculative-config JSON",
        '(--draft-tokens N stands for {"method": "mtp", "num_speculative_tokens": N, "use_local_argmax_reduction": true})',
        "--draft-vocab FILE",
        "with --model, required: a JSON list of the token ids the drafter proposes from",
        "With draft tokens accepted at 1 only: such a run serves one request",
        "it selects the rows of the drafter's own table: on native and fe-entries a block of a draft pass that has a kernel of cuDNN Frontend "
        "runs on it where the GPU has its row and the row serves the row counts of the run, on native its attention core and its head are calls "
        "of FlashInfer as well, a block the table names no kernel for is a reference chain or PyTorch's own launches, and the printed table "
        "says which.",
        "speculative decoding with the checkpoint's drafter: one request, one sequence.",
        "or of a block of the drafter (draft.<block>), in its passes",
        "The generated text goes to standard output; every other line of a run goes to standard error.",
        "samples/models/qwen_dense/README.md",
    ):
        assert part in shown, part
    # what a user can get wrong beyond a flag's usage: one ERROR line each, before the plan, exit code 1
    for wrong, line in (
        (["--sequences", "2"], f"[02] ERROR --sequences 2: {loop.ONE_SEQUENCE}"),
        (["--sequences", "0"], f"[02] ERROR --sequences 0: {loop.ONE_SEQUENCE}"),
        (["--sequences", "1,4"], f"[02] ERROR --sequences 1,4: {loop.ONE_SEQUENCE}"),  # the list of a plain run: the same sentence
        (
            ["--force-tokens", "16"],
            "[02] ERROR --force-tokens 16: the seeded run schedules its steps to keep 0 to 5 drafted tokens in turn and needs 17 new tokens "
            "to keep every count once",
        ),
        (
            ["--speculative-config", '{"method": "mtp", "num_speculative_tokens": 5}'],
            '[02] ERROR --speculative-config: "use_local_argmax_reduction" is not named: the draft token is the largest of the listed rows of the '
            "head: the one form of the drafter's head this sample runs. Accepted: true",
        ),
        (["--dump-tokens", str(tmp_path / "nowhere" / "ids.json")], "[02] ERROR --dump-tokens ids.json: cannot be written there"),
        (["--model", "d", "--text-out", str(tmp_path / "nowhere" / "answer.txt")], "[02] ERROR --text-out answer.txt: cannot be written there"),
    ):
        capsys.readouterr()
        code = sample.main(_draft(wrong))
        assert (code, capsys.readouterr().err.splitlines()) == (1, [line]), wrong
    # a standard stream that was closed before the process started: no text without a place for it is said before the plan,
    # and a line of the run goes nowhere -- never to standard output; a file in an ERROR line is named by its own name
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdout", None)
        code = sample.main(_draft(["--model", "d"]))
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stderr", None)
        sample._say("a line of the run")
    closed = "[02] ERROR standard output is closed and the generated text has nowhere to go; redirect it, or name a file with --text-out\n"
    assert (code, *capsys.readouterr()) == (1, "", closed)
    assert sample._reason(OSError(errno.ENOENT, "No such file or directory", "/data/somebody/request.json")) == "request.json: No such file or directory"
    assert loop.ONE_SEQUENCE == "a session with a drafter serves one sequence: one request, as the drafter rows are for"
    # a client's object alone selects a run with draft tokens, with the count it names: no usage error ...
    alone = sample._arguments(["--speculative-config", config])
    assert (alone.drafting, alone.draft_tokens, alone.speculative_config, alone.sequences) == (True, None, config, 1)
    # ... and a draft vocabulary alone does not: the usage error of a plain run, exit code 2, under the program's name
    for wrong in (["--draft-vocab", "ids.json"], ["--model", "d", "--draft-vocab", "ids.json"]):
        _is_the_usage_error(sample, monkeypatch, capsys, wrong, "--draft-vocab needs --draft-tokens N or --speculative-config JSON: a plain run has no drafter")


#: a client's object that drafts three tokens a step: another count than the 5 of ``_draft``
THREE = '{"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": true}'
NEEDS_PERF = "a flag of the performance mode; it needs --perf"
TRACE_RECORDS = "--perf-trace-records: not with draft tokens; the traced request of such a run is held to its first recorded steps"
NO_PROVIDER_TO_TIME = "--perf times a provider stack and holds it against the reference; --stack reference has no provider to time"
NEEDS_DRAFT_TOKENS = "--draft-vocab needs --draft-tokens N or --speculative-config JSON: a plain run has no drafter"
FROM_ONE = "--draft-tokens takes a whole number from 1: the number of tokens a step drafts"


def test_the_flags_say_which_kind_of_run_it_is(monkeypatch, capsys):
    """One program makes two kinds of run, and two flags decide which: a run that names neither ``--draft-tokens`` nor
    ``--speculative-config`` is a plain run, and its flags parse to what they did before the program knew draft tokens;
    either flag, or both, is a run with draft tokens; ``--draft-vocab`` selects nothing.  ``main()`` makes the run the
    flags name: every tagged line of it carries that kind's tag, ``[00]`` or ``[02]``."""
    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    plain = sample._arguments([])
    assert (plain.drafting, plain.draft_tokens, plain.speculative_config, plain.draft_vocab) == (False, None, None, None)
    assert (plain.sequences, plain.force_tokens, plain.layers, plain.stack) == ([1, 4], 32, 2, "native"), "the seeded default of a plain run"
    assert sample._arguments(["--model", "d"]).sequences == [1] and sample._arguments(["--sequences", "2,8"]).sequences == [2, 8]
    assert not any(sample._arguments(flags).drafting for flags in (["--check-kernels"], ["--no-capture"], ["--dump-tokens", "ids.json"], ["--perf"]))
    for selects, count, config in (
        (["--draft-tokens", "5"], 5, None),
        (["--draft-tokens", "3"], 3, None),
        (["--speculative-config", THREE], None, THREE),
        (["--draft-tokens", "3", "--speculative-config", THREE], 3, THREE),
    ):
        drafting = sample._arguments(selects)
        assert (drafting.drafting, drafting.draft_tokens, drafting.speculative_config) == (True, count, config), selects
        assert (drafting.sequences, drafting.force_tokens, drafting.layers, drafting.stack) == (1, 32, 2, "native"), selects
    _is_the_usage_error(sample, monkeypatch, capsys, ["--draft-vocab", "ids.json"], NEEDS_DRAFT_TOKENS)
    # main() makes the run the flags name, under that kind's tag
    for kind, tag in (([], "[00] "), (["--draft-tokens", "5"], "[02] "), (["--speculative-config", THREE], "[02] ")):
        with pytest.raises(AssertionError, match="reached a load"):
            sample.main([*kind, "--stack", "reference"])
        tagged = [line for line in capsys.readouterr().err.splitlines() if line.startswith("[")]
        assert len(tagged) > 2 and all(line.startswith(tag) for line in tagged), (kind, tagged[:4])


@pytest.mark.parametrize(
    "arguments, sentence",
    [
        (["--draft-vocab", "ids.json"], NEEDS_DRAFT_TOKENS),
        (["--model", "d", "--draft-vocab", "ids.json"], NEEDS_DRAFT_TOKENS),
        (
            ["--draft-tokens", "5", "--dump-census", "census.json"],
            "--dump-census: not with draft tokens; a plain run writes the launch records of a decode step",
        ),
        (
            ["--speculative-config", THREE, "--dump-census", "census.json"],
            "--dump-census: not with draft tokens; a plain run writes the launch records of a decode step",
        ),
        (["--draft-tokens", "5", "--perf", "--perf-trace-records", "100"], TRACE_RECORDS),
        (["--speculative-config", THREE, "--perf", "--stack", "reference"], NO_PROVIDER_TO_TIME),
        (["--draft-tokens", "5", "--perf-steps", "8"], f"--perf-steps: {NEEDS_PERF}"),  # without --perf: the sentence of both kinds of run
        (["--draft-tokens", "5", "--perf-report", "report.txt", "--perf-warmup", "2"], f"--perf-warmup, --perf-report: {NEEDS_PERF}"),
        (["--draft-tokens", "5", "--perf-clock-lock", "2000"], f"--perf-clock-lock: {NEEDS_PERF}"),
        (["--draft-tokens", "0"], FROM_ONE),
        (["--draft-tokens", "-2"], FROM_ONE),
        (["--draft-tokens", "0", "--speculative-config", THREE], FROM_ONE),
    ],
    ids=[
        "draft-vocab-alone",
        "draft-vocab-and-model-alone",
        "dump-census",
        "dump-census-beside-an-object",
        "perf-trace-records",
        "perf-on-the-reference-stack-beside-an-object",
        "perf-steps-without-perf",
        "two-perf-flags-without-perf",
        "perf-clock-lock-without-perf",
        "draft-tokens-0",
        "draft-tokens-below-0",
        "draft-tokens-0-beside-an-object",
    ],
)
def test_a_flag_of_one_kind_of_run_beside_the_other_is_a_usage_error_by_its_sentence(arguments, sentence, monkeypatch, capsys):
    """What the two kinds of run refuse of each other: a draft vocabulary without draft tokens; the launch records
    with draft tokens; of the performance mode, which a run with draft tokens takes, the flag it does not take there,
    the reference stack, and a flag of the mode without ``--perf`` -- named as they were given; and a count of draft
    tokens below 1.  Each is the usage error, exit code 2, under the program's name,
    before anything is imported: the sentence is the last thing standard error holds, behind the usage block."""
    sample = _sample_script(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run.py"])  # the program's name in a usage error is its file's
    with pytest.raises(SystemExit) as stop:
        sample._arguments(arguments)
    out, err = capsys.readouterr()
    assert stop.value.code == 2 and out == "" and err.startswith("usage: run.py ") and err.endswith(f"run.py: error: {sentence}\n"), err[-400:]
    assert not any(name in sys.modules for name in ("model_samples.perf", "model_samples.observe")), "a usage error imports no module of a mode"


CENSUS_NOT_HERE = "--dump-census: not with draft tokens; a plain run writes the launch records of a decode step"
NO_KERNEL = "--check-kernels is for a provider stack; --stack reference checks no kernel"
SEEDED_LIST = "--draft-vocab needs --model: the seeded run draws its draft vocabulary from the seed"


@pytest.mark.parametrize(
    "arguments, sentence",
    [
        # a run with draft tokens: its count, the performance mode (also beside --no-capture), the launch records, the kernel check
        # on the reference stack (a row of the drafter in --provider is no refusal: the next one speaks), a draft vocabulary without a
        # checkpoint -- then what both kinds refuse
        (["--draft-tokens", "0", "--perf"], FROM_ONE),
        (["--draft-tokens", "5", "--perf", "--perf-trace-records", "9", "--no-capture"], TRACE_RECORDS),
        (["--draft-tokens", "5", "--no-capture", "--dump-census", "census.json"], CENSUS_NOT_HERE),  # --no-capture is such a run's own flag
        (["--draft-tokens", "5", "--dump-census", "census.json", "--provider", "draft.head=torch_ref.linear"], CENSUS_NOT_HERE),
        (["--draft-tokens", "5", "--provider", "draft.head=torch_ref.linear", "--check-kernels", "--stack", "reference"], NO_KERNEL),
        (["--draft-tokens", "5", "--check-kernels", "--stack", "reference", "--draft-vocab", "ids.json"], NO_KERNEL),
        (["--draft-tokens", "5", "--draft-vocab", "ids.json", "--prompt", "hi"], SEEDED_LIST),
        (["--draft-tokens", "5", "--prompt", "hi", "--no-stream"], "--prompt and --messages need --model: the seeded model has no language"),
        # a plain run: a draft vocabulary, a flag of the performance mode without --perf, the checks on the reference stack -- then the same
        (["--draft-vocab", "ids.json", "--perf-steps", "3"], NEEDS_DRAFT_TOKENS),
        (["--perf-warmup", "3", "--check-kernels", "--stack", "reference"], "--perf-warmup: a flag of the performance mode; it needs --perf"),
        (
            ["--perf", "--stack", "reference", "--check-kernels"],
            "--perf times a provider stack and holds it against the reference; --stack reference has no provider to time",
        ),
        (
            ["--check-kernels", "--stack", "reference", "--prompt", "hi"],
            "--check-kernels and --dump-census are for a provider stack; --stack reference checks nothing",
        ),
        (
            ["--dump-census", "census.json", "--stack", "reference"],
            "--check-kernels and --dump-census are for a provider stack; --stack reference checks nothing",
        ),
    ],
    ids=[
        "count-before-perf",
        "perf-trace-records-before-no-capture",
        "dump-census-beside-no-capture",
        "dump-census-before-a-drafter-row",
        "a-drafter-row-before-check-kernels",
        "check-kernels-before-draft-vocab",
        "draft-vocab-before-prompt",
        "prompt-before-no-stream",
        "plain-draft-vocab-before-perf",
        "plain-perf-flag-before-check-kernels",
        "plain-perf-before-check-kernels",
        "plain-check-kernels-before-prompt",
        "plain-dump-census-is-a-kernel-check",
    ],
)
def test_two_refusals_in_one_command_are_answered_in_the_order_of_the_kind_of_run(arguments, sentence, monkeypatch, capsys):
    """A command that earns two refusals is answered with one, and which one is fixed per kind of run: a run with draft
    tokens answers for its count first, then the performance mode, ``--no-capture``, ``--dump-census``, a row of the
    drafter, the kernel check on the reference stack and a draft vocabulary without a checkpoint, and only then what
    both kinds refuse; a plain run answers for a draft vocabulary, then the performance mode, then the checks on the
    reference stack.  Each case names two, and the earlier one is the usage error; the last case names one, the kernel
    check that ``--dump-census`` asks for."""
    _is_the_usage_error(_sample_script(monkeypatch), monkeypatch, capsys, arguments, sentence)


def test_a_prefix_two_flags_share_is_the_usage_error_that_names_both(monkeypatch, capsys):
    """The parser takes a prefix of a flag's name for the flag where one flag starts with it.  One parser holds the flags
    of both kinds of run, so a prefix that two of them share is the usage error that names both: ``--draft`` (a count or
    a vocabulary) and ``--no`` (the text or the recorded step); a prefix of one flag stays that flag."""
    sample = _sample_script(monkeypatch)
    for arguments, shared in (
        (["--draft-tokens", "5", "--model", "d", "--draft", "ids.json"], "--draft could match --draft-tokens, --draft-vocab"),
        (["--draft", "5"], "--draft could match --draft-tokens, --draft-vocab"),
        (["--model", "d", "--no"], "--no could match --no-stream, --no-capture"),
    ):
        _is_the_usage_error(sample, monkeypatch, capsys, arguments, f"ambiguous option: {shared}")
    whole = sample._arguments(["--draft-t", "3", "--mod", "d", "--draft-v", "ids.json", "--no-s"])
    assert (whole.drafting, whole.draft_tokens, whole.model, whole.draft_vocab, whole.no_stream) == (True, 3, "d", "ids.json", True)
    assert sample._arguments(["--no-c"]).no_capture and not sample._arguments(["--no-c"]).drafting


def test_a_flag_a_run_with_draft_tokens_refuses_is_a_plain_runs_own(monkeypatch, capsys):
    """The flags a run with draft tokens refuses are a plain run's, and stay so: each parses there to what it did, and a
    flag of the performance mode without ``--perf`` keeps the plain run's own sentence."""
    sample = _sample_script(monkeypatch)
    assert sample._arguments(["--dump-census", "census.json"]).dump_census == "census.json"
    assert sample._arguments(["--no-capture"]).no_capture and sample._arguments(["--perf"]).perf
    _is_the_usage_error(sample, monkeypatch, capsys, ["--perf-steps", "8"], "--perf-steps: a flag of the performance mode; it needs --perf")
    _is_the_usage_error(sample, monkeypatch, capsys, ["--draft-tokens", "many"], "argument --draft-tokens: invalid int value: 'many'")


def test_the_count_of_draft_tokens_reaches_the_configuration_line_and_the_session(monkeypatch, capsys):
    """``--draft-tokens N`` stands for the default object with N drafted tokens: the run prints that object key by key
    under the flag's own name, plans steps of N draft passes and one verify step of N + 1 tokens, and builds a plain
    session and a session that drafts N.  Beside a client's object of the same count the object is the one that is
    read, under its flag's name; beside one of another count the run is one ``[02] ERROR`` line that names both, exit
    code 1, before anything is planned."""
    sample, built = _sample_and_the_sessions_of_its_runs(monkeypatch)
    steps = {
        5: "5 draft passes and one verify step of 6 tokens, and keeps 1 to 6 of them",
        3: "3 draft passes and one verify step of 4 tokens, and keeps 1 to 4 of them",
        1: "1 draft pass and one verify step of 2 tokens, and keeps 1 to 2 of them",
    }
    for count, step in steps.items():
        built.clear()
        capsys.readouterr()
        with pytest.raises(AssertionError, match="reached a load"):
            sample.main(["--draft-tokens", str(count), "--stack", "reference"])
        lines = capsys.readouterr().err.splitlines()
        assert f'[02] --draft-tokens {count}: read: method "mtp", num_speculative_tokens {count}, use_local_argmax_reduction true.' in lines, count
        assert sum(line.startswith("[02] --") and ": read: method" in line for line in lines) == 1, "one configuration line"
        assert sum(line.startswith("[02] prompt of ") and line.endswith(f"; then every step is {step}") for line in lines) == 1, count
        assert [session.draft_tokens for session in built] == [None, count], "a plain session, then the one that drafts"
    # beside a client's object: the same count is one run, read from the object; another count is refused by both
    built.clear()
    extra = THREE.replace("}", ', "draft_sample_method": "greedy"}')
    with pytest.raises(AssertionError, match="reached a load"):
        sample.main(["--draft-tokens", "3", "--speculative-config", extra, "--stack", "reference"])
    lines = capsys.readouterr().err.splitlines()
    read = '[02] --speculative-config: read: method "mtp", num_speculative_tokens 3, use_local_argmax_reduction true. '
    assert read + 'At the value that changes nothing: draft_sample_method "greedy".' in lines and not any(
        line.startswith("[02] --draft-tokens") for line in lines
    )
    assert [session.draft_tokens for session in built] == [None, 3]
    built.clear()
    code = sample.main(["--draft-tokens", "5", "--speculative-config", THREE, "--stack", "reference"])
    out, err = capsys.readouterr()
    two = "[02] ERROR --draft-tokens 5 and --speculative-config name two counts of drafted tokens, 5 and 3; a run has one"
    assert (code, out, err.splitlines(), built) == (1, "", [two], []), err


def test_a_run_with_draft_tokens_takes_one_sequence_and_refuses_a_list_or_a_word_by_one_line(monkeypatch, capsys):
    """``--sequences`` is a plain run's list.  A run with draft tokens serves one request: ``1`` is accepted, and every
    other value -- another count, the list a plain run takes, a word -- is one ``[02] ERROR`` line in the session's
    own sentence with the value as it was typed, exit code 1, before anything is planned.  A plain run keeps its list
    and its own usage error for a word."""
    from model_samples import loop

    sample, built = _sample_and_the_sessions_of_its_runs(monkeypatch)
    with pytest.raises(AssertionError, match="reached a load"):
        sample.main(_draft(["--sequences", "1", "--stack", "reference"]))
    assert "ERROR" not in capsys.readouterr().err and [session.sequences for session in built] == [1, 1]
    for typed in ("2", "0", "-1", "1,4", "1,1", "two"):
        built.clear()
        code = sample.main(_draft([f"--sequences={typed}", "--stack", "reference"]))
        out, err = capsys.readouterr()
        assert (code, out, err.splitlines(), built) == (1, "", [f"[02] ERROR --sequences {typed}: {loop.ONE_SEQUENCE}"], []), typed
    assert sample._arguments(["--sequences", "1,4"]).sequences == [1, 4]
    _is_the_usage_error(sample, monkeypatch, capsys, ["--sequences", "two"], "--sequences takes N or N,N,...")


def test_a_run_on_a_host_without_a_cuda_gpu_is_the_one_skip_line_of_its_kind(monkeypatch, capsys):
    """Without a CUDA GPU a run is one ``SKIP`` line under the tag of its kind, exit code 0, and nothing else: the line of
    a plain run under ``[00]``, of a run with draft tokens under ``[02]``.  The ``ERROR`` lines of a run stand behind its
    imports and this check: a sequence count a run with draft tokens would refuse ends in the ``SKIP`` line here, while a
    usage error is printed on every host."""
    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for arguments, tag in (
        ([], "[00]"),
        (["--stack", "reference", "--sequences", "2"], "[00]"),
        (["--draft-tokens", "5"], "[02]"),
        (["--speculative-config", THREE, "--stack", "reference"], "[02]"),
        (["--draft-tokens", "5", "--sequences", "2"], "[02]"),
    ):
        code = sample.main(arguments)
        assert (code, *capsys.readouterr()) == (0, "", f"{tag} SKIP needs a CUDA GPU\n"), arguments
    # --no-capture with draft tokens is a run, the one whose every step is launched from Python: here it skips as the others do
    assert (sample.main(["--draft-tokens", "5", "--no-capture"]), *capsys.readouterr()) == (0, "", "[02] SKIP needs a CUDA GPU\n")


def _step_counts_of_a_run(monkeypatch, sample):
    """What a run of ``sample`` on the CPU hands over, as four lists that fill: the ``record_steps`` of every session it
    builds, the count of every traced pass, ``(max_steps, max_prompt_steps)`` of every call of the checks, and ``(check,
    checked_steps)`` of every call of a plain run's loop."""
    from model_samples import loop, tie_out

    model_samples = importlib.import_module("model_samples")
    through, traced_pass, checks, plain_loop = model_samples.Session, loop.Session.trace, tie_out.run_checks, sample._decode
    recorded, traced, checked, decoded = [], [], [], []

    def decode(*arguments, **options):
        decoded.append((options["check"], options["checked_steps"]))
        return plain_loop(*arguments, **options)

    def session(model, text, **options):
        recorded.append(options.get("record_steps"))
        return through(model, text, **options)

    def trace(self, steps=32, **more):
        traced.append(steps)
        return traced_pass(self, steps, **more)

    def run_checks(session, **options):
        checked.append((options.get("max_steps"), options.get("max_prompt_steps")))
        return checks(session, **options)

    monkeypatch.setattr(model_samples, "Session", session)
    monkeypatch.setattr(loop.Session, "trace", trace)
    monkeypatch.setattr(tie_out, "run_checks", run_checks)
    monkeypatch.setattr(sample, "_decode", decode)
    return recorded, traced, checked, decoded


def test_each_kind_of_run_records_traces_and_checks_the_steps_of_its_own_counts(tmp_path, monkeypatch, capsys):
    """One program holds the step counts of both kinds of run, and each kind reads its own.  On a checkpoint a plain run
    hands its session 32 steps to record, traces 32 and hands its loop 16 steps to check -- on the reference stack with
    the checks off; a run with draft tokens hands its plain session 1 step and the session that drafts 16, traces 16,
    and hands the checks 8 steps behind 16 prompt steps.  Two of the six counts are equal as shipped, so each is given a
    value of its own here as well: a run follows the counts of its kind, and the counts of the other kind move nothing
    in it."""
    request = _a_request_of_a_drafting_checkpoint(tmp_path)
    plain_request = [*request[:4], *request[6:], "--max-tokens", "6"]  # the same checkpoint and prompt, without the draft vocabulary
    sample = _sample_on_the_cpu(monkeypatch)
    counted = _step_counts_of_a_run(monkeypatch, sample)

    def run(arguments, tag):
        for counts in counted:
            del counts[:]
        capsys.readouterr()
        code = sample.main(arguments)
        lines = capsys.readouterr().err.splitlines()
        assert code == 0 and lines[-1] == f"{tag} RAN reference stack (no provider checked)", lines[-12:]
        return [list(counts) for counts in counted], lines

    def header(lines):
        return next(line for line in lines if line.startswith("[02] checks on "))

    drafting = _draft([*request, "--max-tokens", "12"])
    # the steps recorded per session, the traced steps, the steps of the checks, and what the loop of a plain run is handed
    assert run(plain_request, "[00]")[0] == [[32], [32], [], [(False, 16)]], "one session; the reference stack is checked against nothing"
    counts, lines = run(drafting, "[02]")
    assert counts == [[1, 16], [16], [(8, 16)], []], "a plain session that records one step, then the session that drafts"
    assert header(lines).startswith("[02] checks on the first 16 steps: ") and "; then on the first 16 prompt steps and the first 8 steps against " in header(
        lines
    )
    # every count a value of its own: plain 11 checked, 13 traced, 2 self-fed; with draft tokens 7 prompt steps, 5 steps, 9 traced
    for name, value in (("CHECKED_STEPS", 11), ("TRACED_STEPS", 13), ("SELF_FED_STEPS", 2)):
        monkeypatch.setattr(sample, name, value)
    for name, value in (("DRAFT_CHECKED_PROMPT_STEPS", 7), ("DRAFT_CHECKED_STEPS", 5), ("DRAFT_TRACED_STEPS", 9)):
        monkeypatch.setattr(sample, name, value)
    assert run(plain_request, "[00]")[0] == [[13], [13], [], [(False, 11)]]
    counts, lines = run(drafting, "[02]")
    assert counts == [[1, 9], [9], [(5, 7)], []]
    assert header(lines).startswith("[02] checks on the first 9 steps: ") and "; then on the first 7 prompt steps and the first 5 steps against " in header(
        lines
    )
    monkeypatch.setattr(sample, "DRAFT_CHECKED_PROMPT_STEPS", 10)  # the session that drafts records the larger of its two counts
    assert run(drafting, "[02]")[0] == [[1, 10], [9], [(5, 10)], []]


def test_a_plain_run_asks_for_a_recorded_step_on_its_own_stack_unless_the_flag_says_no(monkeypatch, capsys):
    """A plain run asks its sessions to record their step (``Session(capture=True)``) on the sample's own stack, by name
    or by default, and nowhere else: ``--no-capture`` and every functional-validation stack ask for none.  A run with
    draft tokens asks the same of its session with the drafter -- whose verify step and prompt's decode step are then
    recorded -- and never of the plain session that makes its token stream."""
    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    model_samples = importlib.import_module("model_samples")

    class Built(Exception):
        """Carries the options of the first session a run builds; the run ends there."""

    def session(model, text, **options):
        raise Built(options)

    monkeypatch.setattr(model_samples, "Session", session)
    for arguments, asked in (
        ([], True),
        (["--stack", "native", "--sequences", "2"], True),
        (["--no-capture"], False),
        (["--stack", "native", "--no-capture"], False),
        (["--stack", "fe-entries"], False),
        (["--stack", "fe-cublas"], False),
        (["--stack", "reference"], False),
    ):
        with pytest.raises(Built) as built:
            sample.main(arguments)
        assert built.value.args[0]["capture"] is asked, arguments
    built_with = []

    def sessions(model, text, **options):
        built_with.append(options)
        if len(built_with) == 2:  # the plain session, then the session with the drafter: the run ends there
            raise Built(options)

    monkeypatch.setattr(model_samples, "Session", sessions)
    for arguments, asked in ((_draft(), True), (_draft(["--no-capture"]), False), (_draft(["--stack", "reference"]), False)):
        built_with.clear()
        with pytest.raises(Built) as built:
            sample.main(arguments)
        assert "capture" not in built_with[0] and built.value.args[0]["capture"] is asked and "drafter" in built.value.args[0], arguments
    capsys.readouterr()


def test_the_lines_behind_the_load_and_of_the_first_launches_are_those_of_the_kind_of_run(monkeypatch, capsys):
    """Two places where the kinds of run print different sentences, on the seeded tiny model on the CPU.  Behind the load a
    run says once why its steps are launched from Python: on the reference stack a plain run names the reference blocks
    in that line, a run with draft tokens does not (its verify step is recorded on the stack ``native`` alone).  At the end a run prints
    what the first launch of a block took outside PyTorch's pool, where a block measured it: a plain run for the blocks
    of its plan; a run with draft tokens for its three plans of the model, each line naming the kind of step."""
    from model_samples import providers
    from model_samples.qwen_dense import QwenDense

    sample = _sample_on_the_cpu(monkeypatch)
    monkeypatch.setattr(QwenDense, "reduced", classmethod(lambda cls, layers=2, vocab=15520: _tiny_model()))

    def measured(block):
        """The stand-in of a block's measurement: the linear-attention step of every plan took 3 MiB at one row."""
        return {1: 3 * 2**20} if type(block).__name__ == "GdnDecodeStep" else {}

    validation = "is a functional-validation stack, taken by --stack alone -- what the checks compare against, "
    took = "device memory outside PyTorch's pool: 1 row 3 MiB"
    for arguments, tag, launched, first in (
        (
            ["--stack", "reference", "--sequences", "1", "--force-tokens", "6"],
            "[00]",
            f"launched from Python: reference {validation}no step recorded (the plain-PyTorch reference blocks), no speed stated; the sample's stack is native",
            [
                f"first launch of linear_attention.step, {took} (measured in this process, other processes' changes included; the plan allows none on this class)"
            ],
        ),
        (
            _draft(["--stack", "reference", "--force-tokens", "24"]),
            "[02]",
            f"launched from Python: reference {validation}no step recorded, no speed stated; the sample's stack is native",
            [
                f"first launch of linear_attention.step ({kind}), {took} (measured in this process; the plan allows none on this class)"
                for kind in ("the plain decode step", "the verify step", "the prompt's decode step")
            ],
        ),
    ):
        code = sample.main(arguments)
        out, err = capsys.readouterr()
        assert (code, out, err.splitlines()[-1]) == (0, "", f"{tag} RAN reference stack (no provider checked)"), err[-3000:]
        assert [line for line in err.splitlines() if "launched from Python: " in line] == [f"{tag} {launched}"], tag
        assert not any(" first launch of " in line for line in err.splitlines()), "no block of a reference plan measures a launch"
        with monkeypatch.context() as patched:
            patched.setattr(providers.BlockBase, "first_launch", measured)
            code = sample.main(arguments)
        lines = capsys.readouterr().err.splitlines()
        assert code == 0 and [line for line in lines if " first launch of " in line] == [f"{tag} {line}" for line in first], tag


def test_the_program_and_its_flags_import_neither_cudnn_nor_pytorch_and_a_run_imports_cudnn_first():
    """The import contract of the program, in a fresh interpreter.  Loading it, reading the flags of a plain run and of a
    run with draft tokens, and printing the help import the standard library, the program's own ``run_options`` and
    ``run_report``, ``serving_options`` and ``benchmark_card``, and nothing else:
    not PyTorch, not ``cudnn``, no module of the helper layer.  A run then asks for ``cudnn`` before anything else of
    the three, in both kinds: with a finder that records what is asked for and has no ``cudnn`` to give, each run is
    its one ``SKIP`` line, exit code 0, and PyTorch and the helper layer were never asked for."""
    code = f"""
import contextlib, importlib.abc, importlib.util, io, sys
before = set(sys.modules)
spec = importlib.util.spec_from_file_location("the_program", {str(MODELS / 'run.py')!r})
program = importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)
kinds = [program._arguments(flags).drafting for flags in ([], ["--draft-tokens", "5"], ["--speculative-config", program.serving_options.SPECULATIVE_DEFAULT])]
shown = io.StringIO()
try:
    with contextlib.redirect_stdout(shown):
        program._arguments(["--help"])
except SystemExit as stop:
    helped = stop.code
new = set(sys.modules) - before - {{"the_program"}}
heavy = sorted(name for name in new if name.split(".")[0] in ("torch", "cudnn", "model_samples"))
beyond = sorted(name for name in new if name.split(".")[0] not in sys.stdlib_module_names)
print(kinds, helped, "--draft-tokens N" in shown.getvalue(), heavy, beyond)

asked = []
class Recorder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "cudnn", "model_samples"):
            asked.append(name)
            if name == "cudnn":
                raise ModuleNotFoundError("No module named 'cudnn'", name="cudnn")
        return None
for name in [n for n in sys.modules if n.split(".")[0] in ("torch", "cudnn", "model_samples")]:
    del sys.modules[name]
sys.meta_path.insert(0, Recorder())
for flags in ([], ["--draft-tokens", "5"]):
    asked.clear()
    print(program.main(flags), asked)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    loaded = "['benchmark_card', 'run_options', 'run_report', 'serving_options']"  # beyond the standard library: the program's own modules and no other
    assert (done.returncode, done.stdout) == (0, f"[False, True, True] 0 True [] {loaded}\n0 ['cudnn']\n0 ['cudnn']\n"), done.stderr[-2000:]
    skip = " SKIP needs nvidia-cudnn-frontend and PyTorch (No module named 'cudnn'): see samples/models/README.md"
    assert done.stderr.splitlines() == ["[00]" + skip, "[02]" + skip]


def test_a_run_with_draft_tokens_imports_no_module_of_the_performance_mode(monkeypatch, capsys):
    """The performance mode and the module that reads the profiler's records for it are a plain run's, imported where
    ``--perf`` asks for them.  A run with draft tokens, to its last line on the CPU, imports neither, and the package
    holds neither name afterwards."""
    from model_samples.qwen_dense import QwenDense

    sample = _sample_on_the_cpu(monkeypatch)
    monkeypatch.setattr(QwenDense, "reduced", classmethod(lambda cls, layers=2, vocab=15520: _tiny_model()))
    model_samples = importlib.import_module("model_samples")
    for name in ("model_samples.perf", "model_samples.observe"):
        monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.delattr(model_samples, name.rsplit(".", 1)[1], raising=False)
    code = sample.main(_draft(["--stack", "reference", "--force-tokens", "24"]))
    out, err = capsys.readouterr()
    assert (code, out, err.splitlines()[-1]) == (0, "", "[02] RAN reference stack (no provider checked)"), err[-3000:]
    assert "model_samples.perf" not in sys.modules and "model_samples.observe" not in sys.modules
    assert not hasattr(model_samples, "perf") and not hasattr(model_samples, "observe")


def test_one_help_text_holds_both_kinds_of_run_and_names_no_other_program(monkeypatch, capsys):
    """``--help`` is one text for both kinds of run: the flags of a plain run with what each does with draft tokens, the
    three flags of a run with draft tokens, and the notes behind them for a plain run and for one with draft tokens.
    It names the program it is the help of and the family's README, and no other program file."""
    sample = _sample_script(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    with pytest.raises(SystemExit) as stop:
        sample._arguments(["--help"])
    out, err = capsys.readouterr()
    shown = " ".join(out.split())  # argparse wraps its lines by the terminal's width
    assert stop.value.code == 0 and err == "" and shown.startswith("usage: run.py [-h] [--model DIR]")
    for part in (
        "--sequences N[,N...]",  # a plain run's list, and what a run with draft tokens takes of it
        "With draft tokens accepted at 1 only: such a run serves one request",
        "--no-capture",
        "--dump-census FILE",
        "--perf ",
        "; not with draft tokens",
        "--draft-tokens N",
        "--speculative-config JSON",
        "--draft-vocab FILE",
        "read only beside one of the two flags above",
        "With draft tokens (--draft-tokens N, or --speculative-config JSON for a client's object): one request; its verify step is recorded and "
        "replayed, and so are the drafter's passes where their blocks can be recorded.",
        "with draft tokens the verify step and the prompt's decode step too",
        "python samples/models/run.py --model DIR --draft-tokens 5 --draft-vocab FILE --prompt TEXT",
        "Compute capability 10.0 has run with draft tokens, and compute capability 10.3 and 10.7 with the checkpoint on the stack native alone: "
        "the figures of their other stacks and of compute capability 12.x are the plan's, and no run was made for them.",
        "a run with draft tokens: --draft-tokens or --speculative-config makes the run one; no other flag does",
        "The generated text goes to standard output; every other line of a run goes to standard error.",
        "samples/models/qwen_dense/README.md",
    ):
        assert part in shown, part
    assert shown.count("; not with draft tokens") == 2, "--dump-census and --perf-trace-records: each flag such a run refuses says so"
    assert "it traces the first that do; not with draft tokens (default 160000)" in shown
    assert (
        "With --draft-tokens N: the decode rate at N draft tokens; the report says what the steps of its timed requests launched from Python" in shown
    ), "--perf serves both kinds"
    assert sorted(set(re.findall(r"[\w/.-]+\.py\b", out))) == [
        "run.py",
        "samples/models/run.py",
    ], "the program, by its name and by its path: no other program file"


COMPARED = ("tokens", "kept state", "position", "prompt", "recorded", "bytes", "rejected rows", "drafter cache", "draft proposals")


def _compared(lines, name):
    """The line ``name`` of the comparison of a speculative run with decode steps (the first of that name in a run)."""
    return next(line for line in lines if line.startswith(f"  {name} ".ljust(20)) or line.startswith(f"  {name}  "))


def test_the_speculative_sample_runs_to_its_last_line_on_the_cpu(tmp_path, monkeypatch, capsys):
    """``main()`` of a run with draft tokens on the CPU, on the reference stack, on a checkpoint directory with a
    drafter that is generated here: a request body from a file and from standard input.  Standard output holds the
    generated text and nothing else; standard error every line of the run, in its order, to the verdict -- what a prompt
    and a step are before the load, the measured acceptance before the comparison, the drafter's lines among the checks.
    The tokens of the run are those of the README's library loop on the same checkpoint and list."""
    import serving_options
    from model_samples import Checkpoint, Session, TextIO, sampling
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    directory = _checkpoint_directory(tmp_path / "tiny-checkpoint", drafter=True)
    (tmp_path / "draft_vocab.json").write_text(json.dumps(list(range(0, WORDS + 1, 2))))
    sample = _sample_on_the_cpu(monkeypatch)
    body = dict(CLIENT_BODY, messages=[{"role": "user", "content": "w3 w1 w4 w1 w5"}], max_completion_tokens=20)
    (tmp_path / "body.json").write_text(json.dumps(body))
    config = '{"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": true, "draft_sample_method": "greedy"}'
    arguments = ["--model", str(directory), "--stack", "reference", "--draft-vocab", str(tmp_path / "draft_vocab.json")]
    arguments += ["--speculative-config", config, "--dump-tokens", str(tmp_path / "ids.json")]
    windows, compared = [], sampling.accepted
    monkeypatch.setattr(sampling, "accepted", lambda window, greedy: compared(window, greedy) if windows.append(list(window)) is None else None)
    capsys.readouterr()
    code = sample.main(_draft([*arguments, "--messages", str(tmp_path / "body.json")]))
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert code == 0 and lines[-1] == "[02] RAN reference stack (no provider checked)", err[-3000:]
    assert str(tmp_path) not in out + err
    drafts = [token for window in windows for token in window[1:]]
    assert len(drafts) == 3 * len(windows) > 0 and all(token % 2 == 0 for token in drafts), "the drafter proposes from the list --draft-vocab names"
    dumped = json.loads((tmp_path / "ids.json").read_text())
    (run,) = dumped["runs"]
    assert (dumped["sample"], dumped["stack"], dumped["draft_tokens"]) == ("qwen_dense/02_speculative_decode", "reference", 3)
    assert run["prompt_ids"] == [[3, 1, 4, 1, 5]] and 1 <= len(run["ids"][0]) <= 20, "the body's max_completion_tokens bounds the loop"
    ids, kept = run["ids"][0], run["kept"]
    assert all(0 <= count <= 3 for count in kept) and len(ids) <= 1 + sum(count + 1 for count in kept), "every step keeps 1 to 4 tokens"
    assert len(ids) > 1 + sum(count + 1 for count in kept[:-1]), "only the last step's tokens can lie behind the end token or the limit"
    words = " ".join(f"w{token}" for token in ids if token != WORDS)
    assert out == words + "\n" and out.strip(), "standard output: the text and one line break"
    # the tokens are those of the library loop of the family README on this checkpoint and this list
    checkpoint = Checkpoint.describe(str(directory))
    model = QwenDense.describe(checkpoint)
    drafter = QwenDenseDrafter.describe(checkpoint, model, draft_vocab=str(tmp_path / "draft_vocab.json"))
    text = TextIO.from_checkpoint(str(directory))
    session = Session(model, text, stack="reference", device="cpu", capacity=5 + 20 + 2, draft_tokens=3, drafter=drafter, checkpoint=checkpoint)
    session.load()
    new, counts = session.read(session.prefill([text.encode("w3 w1 w4 w1 w5 ")])), []
    while len(new) < len(ids):
        ((window, greedy),) = session.read(session.speculate())
        counts.append(sampling.accepted(window, greedy))
        session.accept(counts[-1])
        new += greedy[: counts[-1] + 1]
    assert new[: len(ids)] == ids and counts == kept, "the program's loop is the library's: the same tokens, the same counts"
    checkpoint.close()
    # before the load: the configuration key by key, the list, the rule and the counts of a prompt and a step
    said = (
        '[02] --speculative-config: read: method "mtp", num_speculative_tokens 3, '
        'use_local_argmax_reduction true. At the value that changes nothing: draft_sample_method "greedy".'
    )
    listed = "[02] draft vocabulary draft_vocab.json: 136 ids of the model's 272, in ascending order (136 entries listed, none dropped)"
    before = "[02] " + serving_options.speculative_line([("--messages body.json", 5)], 3)
    load = next(index for index, line in enumerate(lines) if line.startswith("[02] stage "))
    table = next(index for index, line in enumerate(lines) if line.startswith("served by (decided before the load"))
    assert lines.index(said) < lines.index(listed) < lines.index(before) < table < load
    assert lines[0].endswith(" | the drafter runs on reference blocks") and "1 sequence, 3 drafted tokens a step | stack reference" in lines[1]
    assert any(line.startswith("[02] --messages body.json: a chat request body. Read: messages (1), max_completion_tokens 20.") for line in lines)
    assert any(
        line.startswith("[02] greedy decoding: the token of the largest logit at every step; the checkpoint's own generation settings") for line in lines
    )
    decoding = _lines(err, "[02] decoding: ")
    assert decoding == [
        "[02] decoding: 5 prompt tokens through the decode step, each but the first behind one pass of the drafter, then up to 20 new tokens in "
        "steps of 3 draft passes and one verify step, and a traced pass; the text of sequence 0 goes to stdout as it is generated, the report follows"
    ]
    # the report stands in front of the comparison, with the measured acceptance: no schedule on a checkpoint
    report = lines.index(next(line for line in lines if line.startswith("acceptance            kept tokens per step ")))
    against = lines.index(next(line for line in lines if line.startswith("speculative against decode (1 sequence x 4 tokens per sequence, ")))
    steps = len(kept)
    mean = f"kept tokens per step {1 + sum(kept) / steps:.2f} of 4 (1 + accepted drafted tokens / steps), {steps} steps; kept "
    assert lines[report].startswith("acceptance            " + mean) and lines[report + 1].startswith("                      accepted per draft: 1: ")
    assert report < against and "scheduled, not measured" not in err
    assert "rate                  not printed while blocks of the drafter run on reference chains (kept tokens per step: the acceptance line)" in lines
    assert any(line.startswith("bytes per step        model ") and " + drafter 3 x " in line for line in lines[:against])
    text_out = _lines(err, "text out ")
    ended = "ended at the end token" if ids[-1] == WORDS else f"stopped after {len(ids)} tokens"
    assert text_out == [f"text out              {len(ids)} tokens in {steps} steps, {ended}: written to stdout as it was generated"]
    assert lines.index(text_out[0]) < against
    # the comparison: a checkpoint declares no band, so its token line is reported; every other line holds, on this stack the bytes too
    assert _compared(lines, "tokens").endswith("    REPORTED") and " kept tokens equal to those of the decode steps of the same tokens (" in _compared(
        lines, "tokens"
    )
    for name in COMPARED[2:]:
        assert _compared(lines, name).endswith("    PASS"), _compared(lines, name)
    assert _compared(lines, "kept state").endswith(("    PASS", "    REPORTED"))
    assert not any(line.startswith(("  acceptance ", "  ids ")) for line in lines), "nothing was scheduled, and no plain run made a stream"
    assert "  replay            ids, logits and the drafter's proposals byte-identical on a second run from a fresh state    PASS" in lines
    checks = next(line for line in lines if line.startswith("[02] checks on "))
    assert checks.startswith(
        "[02] checks on the first 16 steps: the run against decode steps of the same tokens (tokens, kept state, position, prompt, recorded, bytes, "
        "rejected rows, the drafter's cache and proposals); then on the first 16 prompt steps and the first 8 steps against the fp64-accumulated reference"
    )
    # ... on the steps the header names: the comparison on what the run recorded (16 steps), the block check on the first 8 of them
    assert steps > 16, "the seeded drafter of this checkpoint is seldom accepted: twenty tokens are more steps than a run records"
    assert lines[against].startswith("speculative against decode (1 sequence x 4 tokens per sequence, 16 speculative steps behind a prompt of 5 tokens; ")
    assert any(
        line.startswith("checks (1 sequence x 4 tokens per sequence, the first 8 verify steps; ") and line.endswith("; behind a prompt of 5 decode steps)")
        for line in lines
    )
    assert f"where the session's own run ended is not held (it ran {steps} verify steps and recorded 16)" in _compared(lines, "position")
    scale = next(line for line in lines if line.startswith("  tokens ") and "greedy tokens equal to the reference stack's; " in line)
    assert "for scale, the reference stack with ieee-fp32 accumulation is " in scale, "a checkpoint run prints a second reference"
    assert lines[-3].startswith("[02] checkpoint weights, greedy decoding; ids hash ")
    assert lines[-2] == (
        "[02] the drafter ran on reference blocks: none of its blocks was compared with a provider "
        "(the drafter's table names no kernel for them in this run)"
    )
    assert "[02] token ids and kept counts of 1 prompt(s) written to ids.json" in lines

    # the same body on standard input: the same tokens, the same text
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(body)))
    code = sample.main(_draft([*arguments, "--messages", "-"]))
    again_out, again_err = capsys.readouterr()
    assert code == 0 and again_out == out and json.loads((tmp_path / "ids.json").read_text())["runs"][0] == run
    assert again_err.splitlines()[0] == "[02] --messages -: reading the request from standard input"
    # two prompts in one run, the default configuration, not streamed, into a file: a session keeps nothing between two prompts
    target = tmp_path / "answers.txt"
    two = ["--model", str(directory), "--stack", "reference", "--draft-vocab", str(tmp_path / "draft_vocab.json"), "--dump-tokens", str(tmp_path / "ids.json")]
    code = sample.main(_draft([*two, "--prompt", "w3 w1 w4 w1 w5", "--prompt", "w9 w9", "--max-tokens", "9", "--text-out", str(target), "--no-stream"]))
    both_out, both_err = capsys.readouterr()
    runs = json.loads((tmp_path / "ids.json").read_text())["runs"]
    assert code == 0 and both_out == "" and [(each["prompt"], len(each["prompt_ids"][0])) for each in runs] == [(0, 5), (1, 2)]
    texts = [" ".join(f"w{token}" for token in each["ids"][0] if token != WORDS) + "\n" for each in runs]
    assert target.read_text(encoding="utf-8") == texts[0] + texts[1] and all(len(each["ids"][0]) <= 9 for each in runs)
    assert '[02] --draft-tokens 5: read: method "mtp", num_speculative_tokens 5, use_local_argmax_reduction true.' in both_err.splitlines()
    assert (
        "[02] prompt of 5 tokens (--prompt 1) = 5 decode steps and 4 passes of the drafter before the first token; prompt of 2 tokens (--prompt 2) = "
        "2 decode steps and 1 passes of the drafter before the first token; then every step is 5 draft passes and one verify step of 6 tokens, "
        "and keeps 1 to 6 of them"
    ) in both_err.splitlines()
    assert both_err.count("\nspeculative against decode (") == 2 and both_err.splitlines()[-1] == "[02] RAN reference stack (no provider checked)"
    # a request whose first new token ends it: no step ran, nothing is compared, and the line says so
    code = sample.main(_draft([*two, "--prompt", "w3 w1 w4 w1 w5", "--max-tokens", "1"]))
    short_out, short_err = capsys.readouterr()
    assert code == 0 and short_out.count("\n") == 1 and "text out              1 tokens in 0 steps, " in short_err
    nothing = "speculative against decode: no step ran behind the prompt (its first new token ended the request): nothing to compare    REPORTED"
    assert nothing in short_err.splitlines() and "acceptance            no step ran" in short_err.splitlines()
    # a text that ends at an end token behind its steps is compared as any other: the eleventh new token of this run made the end token
    assert ids[10] not in ids[:10], "the token that ends the text is not produced before"
    ending = _checkpoint_directory(tmp_path / "ending", generation={"eos_token_id": ids[10], "do_sample": True}, drafter=True)
    code = sample.main(_draft(["--model", str(ending), *two[2:], "--prompt", "w3 w1 w4 w1 w5", "--max-tokens", "20"]))
    ended = capsys.readouterr().err.splitlines()
    assert code == 0 and "text out              11 tokens in 10 steps, ended at the end token: written to stdout as it was generated" in ended
    assert any(line.startswith("speculative against decode (1 sequence x 6 tokens per sequence, 10 speculative steps behind ") for line in ended)
    assert _compared(ended, "position").endswith("the session's own run ended there    PASS") and nothing not in ended

    # what a user can get wrong about the drafter: one line each, before the plan
    code = sample.main(_draft(["--model", str(directory), "--stack", "reference"]))
    last = capsys.readouterr().err.splitlines()[-1]
    assert code == 1 and last.startswith("[02] ERROR a checkpoint's drafter needs a draft vocabulary: a JSON list of the token ids its head is cut to.")
    assert "README.md" in last, "the error names where a draft vocabulary is made"
    (tmp_path / "not_a_list.json").write_text('{"ids": [1, 2]}')
    code = sample.main(_draft(["--model", str(directory), "--draft-vocab", str(tmp_path / "not_a_list.json")]))
    last = capsys.readouterr().err.splitlines()[-1]
    assert code == 1 and last == "[02] ERROR draft vocabulary not_a_list.json: holds an object where a JSON list of token ids is expected"
    plain = _checkpoint_directory(tmp_path / "no-drafter")
    code = sample.main(_draft(["--model", str(plain), "--draft-vocab", str(tmp_path / "draft_vocab.json")]))
    last = capsys.readouterr().err.splitlines()[-1]
    assert code == 0 and last.startswith("[02] SKIP checkpoint no-drafter (local) holds no drafter"), last
    # ... and about the text side: a prompt that renders to no token; a tokenizer of more ids than the model's table has rows
    code = sample.main(_draft([*two, "--prompt", ""]))
    last = capsys.readouterr().err.splitlines()[-1]
    assert code == 1 and last == "[02] ERROR --prompt 1: the checkpoint's chat template and tokenizer turn it into no token; there is nothing to decode from"
    tokenizers = pytest.importorskip("tokenizers")
    tokenizers.Tokenizer(tokenizers.models.WordLevel({f"w{index}": index for index in range(300)}, unk_token="w0")).save(str(plain / "tokenizer.json"))
    code = sample.main(_draft(["--model", str(plain), "--draft-vocab", str(tmp_path / "draft_vocab.json")]))
    last = capsys.readouterr().err.splitlines()[-1]
    mismatch = "the tokenizer has 300 ids, the model's embedding table 272 rows: not the tokenizer of this checkpoint"
    assert code == 1 and last == f"[02] ERROR --model no-drafter: {mismatch}"
    # a body's tools and its template options reach the checkpoint's template: both kinds of run decode the prompt the body asks for
    template = "{% if tools %}w7 {% endif %}{% if flag %}w8 {% endif %}{% for message in messages %}{{ message.content + ' ' }}{% endfor %}"
    (directory / "chat_template.jinja").write_text(template)
    (tmp_path / "tools.json").write_text(json.dumps(dict(body, tools=[WEATHER], chat_template_kwargs={"flag": True}, max_completion_tokens=1)))
    for more in (_draft(two[2:]), [*two[2:4], *two[6:]]):  # with draft tokens; and plain, without the draft vocabulary
        code = sample.main(["--model", str(directory), *more, "--messages", str(tmp_path / "tools.json")])
        assert code == 0 and "Read: messages (1), tools (1), chat_template_kwargs (flag), max_completion_tokens 1." in capsys.readouterr().err
        assert json.loads((tmp_path / "ids.json").read_text())["runs"][0]["prompt_ids"] == [[7, 8, 3, 1, 4, 1, 5]]

    # the reader of the text went away: the run ends in one ERROR line that keeps its verdict
    class Gone:
        def write(self, text):
            raise OSError(errno.EPIPE, PIPE)

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", Gone())
    code = sample.main(_draft([*arguments, "--messages", str(tmp_path / "body.json")]))
    monkeypatch.undo()
    last = capsys.readouterr().err.splitlines()[-1]
    assert (
        code == 1
        and last == f"[02] ERROR the generated text could not be written to stdout: {PIPE} (the run itself: RAN reference stack (no provider checked))"
    )


def _keeps_one_more(real):
    """A loop that keeps a drafted token the comparison rejected: the count one above the compared one."""

    def accepted(window, greedy):
        return min(real(window, greedy) + 1, len(window) - 1)

    return accepted


def _emits_the_drafted_token(real):
    """A loop that emits the first rejected drafted token where the verify step chose another: the count is the compared
    one, and the token the caller reads at the last kept row is the draft behind it."""

    def accepted(window, greedy):
        kept = real(window, greedy)
        if kept + 1 < len(window):
            greedy[kept] = window[kept + 1]
        return kept

    return accepted


def _keeps_one_fewer(real):
    """A loop that keeps one drafted token fewer than the comparison accepted: every token it emits is the model's, and no
    step keeps what it was scheduled to keep."""

    def accepted(window, greedy):
        return max(real(window, greedy) - 1, 0)

    return accepted


WRONG_LOOPS = [
    (None, ()),
    (_emits_the_drafted_token, ("ids",)),
    (_keeps_one_more, ("tokens", "drafter cache", "draft proposals", "acceptance", "ids")),
    (_keeps_one_fewer, ("acceptance",)),
]


@pytest.mark.parametrize("wrong, failing", WRONG_LOOPS)
def test_a_wrong_loop_of_a_run_with_draft_tokens_fails_its_line(monkeypatch, capsys, wrong, failing):
    """The seeded run with draft tokens (``--draft-tokens 5``) through ``main()``, on the CPU, the tiny geometry and the
    reference stack -- and the same run with ONE thing wrong in its loop.  A drafted token emitted where the verify
    step chose another reaches no line of the comparison (the next window is the session's): the run's own ``ids``
    fails.  A count kept beyond the compared one fails the token line's greedy rule, the schedule and the drafter's two
    lines (the first pass of the next step takes the greedy token of a kept row for the token that follows it); one
    kept below it fails the schedule alone.  A failed line ends the run in ``[02] FAIL``, exit code 1, on this stack too."""
    from model_samples import sampling
    from model_samples.qwen_dense import QwenDense

    sample = _sample_on_the_cpu(monkeypatch)
    monkeypatch.setattr(QwenDense, "reduced", classmethod(lambda cls, layers=2, vocab=15520: _tiny_model()))
    if wrong is not None:
        monkeypatch.setattr(sampling, "accepted", wrong(sampling.accepted))
    capsys.readouterr()
    code = sample.main(_draft(["--stack", "reference", "--force-tokens", "24"]))
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert out == "", "a seeded run writes nothing to standard output"
    assert (code, lines[-1]) == ((1, "[02] FAIL") if failing else (0, "[02] RAN reference stack (no provider checked)")), err[-3000:]
    failed = [name for name in (*COMPARED, "acceptance", "ids") if _compared(lines, name).endswith("    FAIL")]
    assert tuple(sorted(failed)) == tuple(sorted(failing)), failed
    assert "acceptance            scheduled, not measured (reduction): " in err, "the run hands force=: nothing was measured"
    report, against = lines.index(next(line for line in lines if line.startswith("bytes per step "))), lines.index(
        next(line for line in lines if line.startswith("speculative against decode ("))
    )
    assert report < against, "the report is printed before the comparison: its bytes of a step follow where the session stands"
    if not failing:
        assert _compared(lines, "acceptance").endswith("every count from 0 to 5 was kept at least once    PASS")
        ids = _compared(lines, "ids")
        assert re.fullmatch(
            r"  ids               the 24 new tokens of the speculative run against the plain run's of this process: ids hash ([0-9a-f]{12}), plain \1    PASS",
            ids,
        ), ids
        assert f"[02] seeded weights: the output is not language; ids hash {ids.split('ids hash ')[1].split(',')[0]}" in lines
        assert "  bytes             the logits of " in err and _compared(lines, "bytes").endswith("    PASS"), "gated on the reference stack"


def test_a_verify_step_and_a_decode_step_are_served_by_other_rows_for_two_blocks_per_stack():
    """In the stacks ``native`` and ``fe-entries`` on compute capability 10.0 a verify step and a decode step are served by
    other rows for the linear-attention step and for the out-projection of the linear-attention layers up to 16 rows of a
    step; in ``fe-cublas`` for the linear-attention step only."""
    from model_samples import blocks
    from model_samples.qwen_dense import QwenDense

    model = QwenDense.reduced()
    facts = blocks.DeviceFacts((10, 0), "stated device", 148, 0, 80 * GIB)

    def served(stack, sequences, tokens):
        plan = blocks.plan(model.provider_table, model.regimes, facts, sequences, tokens, stack, model=model)
        keys = {}
        for _, name, _, row, _ in plan.parts():
            keys.setdefault(name, set()).add(row.key)
        return keys

    def differing(stack, sequences, tokens):
        decode, verify = served(stack, sequences, 1), served(stack, sequences, tokens)
        return {name for name in decode if decode[name] != verify[name]}

    assert differing("native", 1, 6) == differing("fe-entries", 1, 6) == {"linear_attention.step", "projection.fp8.out"}
    assert differing("fe-cublas", 1, 6) == {"linear_attention.step"}
    assert differing("native", 2, 8) == {"linear_attention.step", "projection.fp8.out"} and differing("native", 3, 6) == {
        "linear_attention.step"
    }, "16 rows, 18 rows"


def test_an_open_ended_plain_run_of_the_program_ends_at_its_end_token_and_a_forced_one_holds_none(tmp_path, monkeypatch, capsys):
    """The program on a generated checkpoint, plain runs on the CPU.  The schedule: of an open-ended answer of 12 tokens
    the sixth is declared the checkpoint's end token.  An open-ended run (``--max-tokens 20``) then chooses among every
    id and ends at that token, on both routes of the prompt: six tokens, the last of them the end token.  A forced
    count on the same checkpoint (``--force-tokens 12``) makes its twelve tokens with no end token among them, equal to
    the open answer in front of the end token.  The program tells its session to keep the end tokens out for a forced
    count and for nothing else."""
    sample = _sample_on_the_cpu(monkeypatch)
    dumped = tmp_path / "ids.json"
    common = ["--stack", "reference", "--prompt", "w3 w1 w4 w1 w5", "--dump-tokens", str(dumped)]

    def run(directory, *more):
        capsys.readouterr()
        code = sample.main(["--model", str(directory), *common, *more])
        lines = capsys.readouterr().err.splitlines()
        assert code == 0, lines[-3:]
        return json.loads(dumped.read_text())["runs"][0]["ids"][0], next(line for line in lines if line.startswith("text out  "))

    answer, _ = run(_checkpoint_directory(tmp_path / "tiny-checkpoint"), "--max-tokens", "12")
    end = answer[5]
    assert len(answer) == 12 and end not in answer[:5], "the token that is to end the text is not produced before"
    ending = _checkpoint_directory(tmp_path / "ending", generation={"eos_token_id": end, "do_sample": True})
    for route in ("decode-step", "prompt-pass"):
        ids, line = run(ending, "--max-tokens", "20", "--prompt-route", route)
        assert ids == answer[:6] and ids[-1] == end, f"{route}: the tokens of a choice among every id, ended at the end token"
        assert line == "text out              sequence 0, 6 tokens, ended at the end token: written to stdout as it was generated", route
    ids, line = run(ending, "--force-tokens", "12")
    assert len(ids) == 12 and end not in ids and ids[:5] == answer[:5] and ids[5] != end, "the forced count, with no end token"
    assert line == "text out              sequence 0, 12 tokens, stopped after 12 tokens: written to stdout as it was generated"


def test_the_speculative_loop_writes_the_tokens_a_step_kept_and_ends_inside_a_step_at_an_end_token(tmp_path, monkeypatch, capsys):
    """The loop function of a run with draft tokens on a CPU session with a checkpoint's text side and scheduled
    drafts (its steps keep 0, 1, 2 drafted tokens): the tokens a step kept reach the sink between that step's host read
    and the next launch; an end token inside a step ends the text there, and the step still counts in full."""
    import serving_options
    from model_samples import Session, StopRule, TextIO, sampling, tie_out
    from model_samples.qwen_dense import QwenDenseDrafter

    sample = _sample_script(monkeypatch)
    model = _tiny_model()
    text = TextIO.from_checkpoint(str(_checkpoint_directory(tmp_path / "tiny-checkpoint")))  # a checkpoint's tokenizer: its text is language
    common = dict(sequences=1, stack="reference", device="cpu", capacity=5 + 12 + 4)
    plain = Session(model, text, **common)
    session = Session(model, text, share=plain, draft_tokens=5, drafter=QwenDenseDrafter.seeded(model), **common)
    plain.plan_table([session])
    plain.load()
    session.load()
    prompt = text.encode("w3 w1 w4 w1 w5")
    ids = plain.prefill([prompt])
    stream = plain.read(ids)
    for _ in range(12 + 5 - 2):
        ids = plain.step(ids)
        stream += plain.read(ids)
    forced = torch.tensor([[tie_out.forced_drafts(stream[done:], length, 5, WORDS + 1) for length in range(6)] for done in range(1, 12)], dtype=torch.int32)
    # the schedule: the first token from the prompt, then steps that emit new tokens 2 | 3, 4 | 5, 6, 7: token 6 stands inside the third step
    end = stream[5]
    assert end not in stream[:5], "the token that ends the text is not produced before"
    events = []
    real_step, real_say = session.speculate, sample._say
    monkeypatch.setattr(session, "speculate", lambda force=None: real_step(force) if events.append(("step",)) is None else None)
    monkeypatch.setattr(sample, "_say", lambda *lines, flush=False: real_say(*lines, flush=flush) if events.append(("line",)) is None else None)
    capsys.readouterr()
    sink = serving_options.TextSink(stream=_Recorder(events))
    produced, kept, scheduled = sample._speculate(session, text, StopRule([end], max_new_tokens=12), prompt, sampling, forced, sink)
    assert produced == stream[:6] and kept == scheduled == [0, 1, 2], "three steps, each counted in full; the seventh token was kept and is not written"
    kinds = [event[0] for event in events if event[0] != "flush"]
    order = "line text step text step text text step text text"
    assert " ".join(kinds[:10]) == order, "a step's tokens behind its host read, in front of the next launch"
    assert kinds[10] == "text" and set(kinds[11:]) == {"line"}, "the line break, then the report"
    written = [event[1] for event in events if event[0] == "text"]
    assert "".join(written) == text.decode(stream[:6]) + "\n" and written[-1] == "\n"
    err = capsys.readouterr().err
    assert _lines(err, "text out ") == ["text out              6 tokens in 3 steps, ended at the end token: written to stdout as it was generated"]
    assert "acceptance            scheduled, not measured (reduction): 3 steps; kept 1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0" in err
    assert session.record.count == 3 and session.record.forced == 3 and session.state.position == 5 + 1 + 2 + 3, "the state stands behind the whole third step"
    # the limit of new tokens ends a text inside a step as well: five tokens are the first, one, two and one of the third step's three
    session.reset(fresh=True)
    session.new_report()
    limited = sample._speculate(session, text, StopRule([WORDS], max_new_tokens=5), prompt, sampling, forced, serving_options.TextSink(stream=_Recorder()))
    assert limited[0] == stream[:5] and limited[1] == [0, 1, 2]
    said = _lines(capsys.readouterr().err, "text out ")
    assert said == ["text out              5 tokens in 3 steps, stopped after 5 tokens: written to stdout as it was generated"]
    # the checked request of the performance mode: nothing reaches the sink before the checks and the report -- the loop hands
    # the text back, the mode writes it once behind its report, and the line says where it will go
    session.reset(fresh=True)
    session.new_report()
    waiting, owed = [], []
    quiet = serving_options.TextSink(streamed=False, stream=_Recorder(waiting))
    held = sample._speculate(session, text, StopRule([WORDS], max_new_tokens=5), prompt, sampling, forced, quiet, traced=False, later=owed)
    assert held[0] == stream[:5] and owed == [text.decode(stream[:5])] and not [event for event in waiting if event[0] == "text"]
    assert _lines(capsys.readouterr().err, "text out ") == [
        "text out              5 tokens in 3 steps, stopped after 5 tokens: goes to stdout after the performance report"
    ]
