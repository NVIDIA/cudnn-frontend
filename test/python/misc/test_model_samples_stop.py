# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of what a forced count of new tokens does in the model samples (``samples/models``): while a count is
forced (``--force-tokens N``, the seeded run's default, the performance mode) the end tokens are kept out of the token
choice -- the model's choice, and the same way in the reference stack of a run's checks -- so the N forced tokens hold
no end token and nothing is decoded past one.  A drafter's proposals are not touched.

* The rule and its constants: ``StopRule.end_tokens_out``, ``sampling.kept_out`` and ``sampling.without`` on stated
  logits -- the columns of the end tokens; the largest logit of the other ids; the logits themselves untouched.
* A plain run of the reduced seeded model on the CPU, through the sample's own loop function, on a schedule whose answer
  holds the end token where the choice is among every id: the forced run makes its N tokens, none of them an end token,
  equal to that answer up to the first position where it chose the end token; the head's logits stay as the head wrote
  them and name the end token there; the run's checks against the reference stack hold with every token equal: the
  reference chooses the same way.  On route ``prompt-pass`` the first new token is a prompt pass's choice, and is no
  end token either.
* The token check of such a run decides a step by the reference's margin among the ids a token was chosen from.
* The same with draft tokens: the forced tokens hold no end token, and the drafter's proposals are not touched -- its
  token choice reads its head's own logits, it proposes an end token where that is its best id, and no step keeps one:
  every kept count is the greedy rule's on the recorded proposals.
* The kept counts of such a run are those of a drafter whose proposals are not touched: with a drafter that agrees with
  the model, the step that verifies a proposed end token keeps the drafts in front of it and none from it on, and the
  counts of the whole run are the list written out by hand.
* Where no count is forced nothing changes: the choice is among every id, the token choice is handed the head's own
  logits, no launch is added, and an end token ends the sequence.
* The program has no flag for it, and the documents of the sample say what a forced count does.

No GPU, no checkpoint, no package beyond PyTorch."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

REPO = Path(__file__).resolve().parents[3]
MODELS = REPO / "samples" / "models"
sys.path.insert(0, str(MODELS))  # the helper layer ``model_samples`` and, beside it, the modules of the sample's program

VOCAB = 272
NEW = 12  # the forced count of new tokens of these runs


def _sample_script(monkeypatch):
    """The sample's program as a module, for its own functions; what loading it changes in the process leaves with
    the test."""
    monkeypatch.setattr(sys, "path", list(sys.path))  # the program puts its folder, samples/models, on the path
    monkeypatch.setenv("KINETO_LOG_LEVEL", os.environ.get("KINETO_LOG_LEVEL", "6"))  # and sets a default for the profiler's log level
    spec = importlib.util.spec_from_file_location("model_sample_run_stop_rule", MODELS / "run.py")
    sample = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sample)
    return sample


def _tiny_model():
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=("linear_attention", "full_attention"),
        hidden=64,
        vocab=VOCAB,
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


def _text(ends):
    """The synthetic text side of the tiny model with ``ends`` as its end tokens."""
    from model_samples import TextIO

    text = TextIO.synthetic(VOCAB)
    text.eos_ids = tuple(int(i) for i in ends)
    return text


def _prompts(text, sequences):
    return [
        text.encode_chat([{"role": "user", "content": "a"}, {"role": "assistant", "content": str(s)}], add_generation_prompt=False) for s in range(sequences)
    ]


def _plain(text, rule, sequences=2, capacity=40, route="decode-step"):
    """A loaded session of the reference stack on the CPU, built for ``rule`` as the program builds the sessions of a run;
    ``route``: how it feeds a prompt (``--prompt-route``)."""
    from model_samples import Session

    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity, prefill=route)
    session = Session(_tiny_model(), text, end_tokens_out=rule.end_tokens_out, **common)
    session.plan_table()
    session.load()
    return session


def _first(ids, ends):
    """The first position of ``ids`` that holds one of ``ends``, or ``None``."""
    return next((at for at, token in enumerate(ids) if token in ends), None)


def _by_hand(prompt, ends, count):
    """The rule written out by hand, on a session that keeps nothing out: ``count`` new tokens behind ``prompt``, each chosen
    here, on the host, from the logits the session recorded -- the largest among the ids that are none of ``ends``, the
    lowest id on a tie -- and fed to the next decode step.  ``(the logits of every new token as the head wrote them, the
    id a choice among every id takes at each, the tokens)``."""
    from model_samples import StopRule

    engine = _plain(_text(()), StopRule((), max_new_tokens=count), sequences=1, capacity=int(prompt.numel()) + count)
    engine.prefill([prompt])
    others = [token for token in range(VOCAB) if token not in ends]
    rows, best, tokens = [], [], []
    for _ in range(count):
        row = engine.record.logits[engine.record.count - 1, 0].clone()
        values = row.float().tolist()
        rows.append(row)
        best.append(max(range(VOCAB), key=lambda token: (values[token], -token)))
        tokens.append(max(others, key=lambda token: (values[token], -token)))
        engine.step(torch.tensor([tokens[-1]], dtype=torch.int32))
    return rows, best, tokens


def test_the_rule_and_the_columns_a_forced_count_keeps_out_of_a_choice():
    """``StopRule.end_tokens_out`` is the forced count and nothing else.  ``sampling.kept_out`` marks the columns of the end
    tokens -- column = id -- and ``sampling.without`` hands the choice the logits with ``-inf`` there, in a tensor of its
    own: the choice is then the largest logit of the other ids, and the logits it was handed are not written."""
    from model_samples import StopRule, sampling

    assert StopRule((7, 9), force_tokens=5).end_tokens_out is True and StopRule((7, 9), max_new_tokens=5).end_tokens_out is False
    assert StopRule((), force_tokens=5).end_tokens_out is True, "the word is the forced count's; a text side without end tokens keeps nothing out"
    forced = StopRule((7,), max_new_tokens=256, force_tokens=3)
    assert forced.limit == 3 and not forced.ends(7), "a forced count ends at its count"
    assert StopRule((7,), max_new_tokens=3).ends(7) and not StopRule((7,), max_new_tokens=3).ends(6)

    logits = torch.tensor([[0.0, 5.0, 1.0, 4.0, 2.0, 3.0], [9.0, 0.0, 8.0, 1.0, 7.0, 2.0]], dtype=torch.bfloat16)
    kept = logits.clone()
    out = sampling.kept_out((1, 0), 6, "cpu")
    mask, floor = out
    assert mask.tolist() == [True, True, False, False, False, False] and mask.dtype == torch.bool
    assert floor.dtype == torch.bfloat16 and floor.dim() == 0 and float(floor) == float("-inf")
    read = sampling.without(logits, out)
    assert read is not logits and read.dtype == torch.bfloat16 and bool(torch.equal(logits, kept)), "the head's logits are not written"
    assert bool(torch.isinf(read[:, :2]).all()) and bool(torch.equal(read[:, 2:], logits[:, 2:])), "every other element as it is"
    assert sampling.greedy(logits).tolist() == [1, 0] and sampling.greedy(read).tolist() == [3, 2], "the largest logit of the other ids"
    assert sampling.without(logits, None) is logits, "nothing kept out: the logits themselves, and no launch"
    # no column stands for one of the ids: nothing to keep out, said as None; an id outside the vocabulary is no column
    assert sampling.kept_out((), 6, "cpu") is None and sampling.kept_out((6, 99), 6, "cpu") is None


def test_a_forced_count_keeps_the_end_token_out_of_a_plain_run_and_of_its_reference(monkeypatch, capsys):
    """The reduced seeded model on the CPU through the sample's own loop function.  The schedule: the answer of a choice
    among every id, 12 tokens, of which token 5 of sequence 0 is declared the end token.  A forced count of 12 then makes
    12 tokens of every sequence with no end token among them, equal to that answer up to the first position where it
    chose the end token; at that position the head's logits -- untouched, finite -- still name the end token as their
    largest and the run took another id.  The run's checks hold with every token equal to the reference stack's: the
    reference of the checks, built on the session's weights, chooses the same way -- one that chose among every id would
    take the end token at that step and differ there."""
    from model_samples import StopRule, tie_out

    sample = _sample_script(monkeypatch)
    # the schedule: what the choice among every id answers, with no end token in the way (no id of the vocabulary is one)
    nowhere = _text(())
    free = _plain(nowhere, StopRule(nowhere.eos_ids, force_tokens=NEW))
    assert free.end_tokens_out and free.kept_out is None, "a text side without end tokens: nothing to keep out"
    prompts = _prompts(nowhere, 2)
    _, _, answer, _ = sample._decode(free, nowhere, StopRule(nowhere.eos_ids, force_tokens=NEW), prompts, tie_out, check=False, checked_steps=None)
    assert [len(ids) for ids in answer] == [NEW, NEW]
    end = answer[0][4]
    at = [_first(ids, (end,)) for ids in answer]
    assert at[0] is not None and at[0] <= 4, "the answer of sequence 0 holds the end token"

    text = _text((end,))
    rule = StopRule(text.eos_ids, max_new_tokens=256, force_tokens=NEW)
    session = _plain(text, rule)
    assert session.end_tokens_out and session.kept_out is not None and session.kept_out[0].nonzero().flatten().tolist() == [end]
    _, _, produced, _ = sample._decode(session, text, rule, prompts, tie_out, check=False, checked_steps=None)
    assert [len(ids) for ids in produced] == [NEW, NEW], "the forced count is made"
    assert all(end not in ids for ids in produced), "no end token among the forced tokens"
    for s, ids in enumerate(produced):
        upto = NEW if at[s] is None else at[s]
        assert ids[:upto] == answer[s][:upto], "equal to the answer of a choice among every id up to its first end token"
    assert produced[0][at[0]] != answer[0][at[0]] == end
    # the record: the head's logits as the head wrote them, and at that step the end token is their largest
    record = session.record
    assert bool(torch.isfinite(record.logits[: record.count].float()).all()), "the kept-out columns are not written into the logits a step returns"
    prompt_tokens = int(prompts[0].numel())
    row = record.logits[prompt_tokens - 1 + at[0], 0]  # the step that made new token at[0] of sequence 0
    assert int(row.argmax()) == end and int(record.outputs[prompt_tokens - 1 + at[0], 0]) == produced[0][at[0]] != end
    # the same request under the run's checks: the reference stack was built on the session's weights and chose the same way
    session.reset(fresh=True)
    capsys.readouterr()
    ok, judged, again, _ = sample._decode(session, text, rule, prompts, tie_out, check=True, checked_steps=None)
    err = capsys.readouterr().err
    assert ok and judged == 0 and again == produced, err
    tokens = [line for line in err.splitlines() if line.strip().startswith("tokens")]
    steps = 2 * (prompt_tokens + NEW - 1)  # every step of both sequences: the prompt's and the forced ones behind the first new token
    assert tokens and " ".join(tokens[0].split()).startswith(f"tokens {steps} of {steps} greedy tokens equal to the reference stack's; "), tokens
    assert tokens[0].rstrip().endswith("PASS"), tokens


def test_the_first_new_token_of_a_prompt_pass_is_no_end_token_either(monkeypatch):
    """Route ``prompt-pass``: the first new token of a request is the choice of a prompt pass, not of a decode step.  The
    schedule: the first new token of sequence 0, of a choice among every id, is declared the end token.  The forced run
    on that route then starts with another id, holds no end token, and makes the tokens of the same request on the
    route ``decode-step``, whose every choice is a decode step's."""
    from model_samples import StopRule, tie_out

    sample = _sample_script(monkeypatch)
    nowhere = _text(())
    prompts = _prompts(nowhere, 2)
    open_rule = StopRule(nowhere.eos_ids, force_tokens=NEW)
    free = _plain(nowhere, open_rule, route="prompt-pass")
    _, _, answer, _ = sample._decode(free, nowhere, open_rule, prompts, tie_out, check=False, checked_steps=None)
    end = answer[0][0]

    text = _text((end,))
    rule = StopRule(text.eos_ids, force_tokens=NEW)
    made = {}
    for route in ("prompt-pass", "decode-step"):
        session = _plain(text, rule, route=route)
        assert session.end_tokens_out and session.kept_out is not None
        _, _, made[route], _ = sample._decode(session, text, rule, prompts, tie_out, check=False, checked_steps=None)
    produced = made["prompt-pass"]
    assert [len(ids) for ids in produced] == [NEW, NEW] and all(end not in ids for ids in produced), "the forced count, with no end token"
    assert produced[0][0] != end == answer[0][0], "the first new token: the prompt pass took another id than the end token"
    assert produced == made["decode-step"], "the same tokens on both routes"


def test_the_reference_of_a_runs_checks_chooses_as_the_run_does_and_a_reference_that_does_not_is_seen():
    """A session on shared weights takes the word of the session it shares with: every reference session of a run's checks
    is built that way.  One that is told otherwise chooses the end token where the run does not, so its tokens differ
    from the run's at that step."""
    from model_samples import Session, StopRule

    nowhere = _text(())
    free = _plain(nowhere, StopRule((), max_new_tokens=NEW), sequences=1)
    ids = free.prefill(_prompts(nowhere, 1))
    answer = free.read(ids)
    for _ in range(5):
        ids = free.step(ids)
        answer += free.read(ids)
    end = answer[3]
    assert end not in answer[:3]

    text = _text((end,))
    session = _plain(text, StopRule(text.eos_ids, force_tokens=NEW), sequences=1)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=40, share=session)
    same, other = Session(session.model, text, **common), Session(session.model, text, end_tokens_out=False, **common)
    assert same.end_tokens_out is True and other.end_tokens_out is False
    runs = []
    for each in (session, same, other):
        if each is not session:
            each.load()
        ids = each.prefill(_prompts(text, 1))
        made = each.read(ids)
        for _ in range(5):
            ids = each.step(ids)
            made += each.read(ids)
        runs.append(made)
    assert runs[0] == runs[1] and end not in runs[0], "the reference on shared weights chooses as the run does"
    assert runs[2] == answer and runs[2][3] == end != runs[0][3] and runs[2][:3] == runs[0][:3], "a choice among every id takes the end token there"


def test_the_token_check_takes_a_steps_margin_among_the_ids_a_token_was_chosen_from():
    """The token check decides a step by the reference's margin.  Of a run that keeps the end tokens out, that margin is the
    one among the ids a token was chosen from.  Where the end token leads the head's logits by far and the two ids behind
    it are a near-tie, two stacks that took one each differ at a near-tie: counted, not failed.  Where the two ids behind
    it are far apart, another token fails the line.  Read without the word, the same two steps are judged the other way
    round, by how far the end token is ahead of the id behind it."""
    from model_samples import sampling, tie_out

    # 2 steps of 1 sequence, 5 ids, id 0 the end token.  The largest logit is 64: one bf16 unit there is 0.5, a band of
    # 2 units is 1, and a margin must exceed 2 to decide a step
    logits = torch.tensor([[[64.0, 20.0, 19.5, 0.0, -3.0]], [[64.0, 63.5, 30.0, 0.0, -3.0]]], dtype=torch.bfloat16)
    out = sampling.kept_out((0,), 5, "cpu")
    ids = torch.stack([sampling.greedy(sampling.without(step, out)) for step in logits])
    assert ids.reshape(-1).tolist() == [1, 1], "the choice among the other ids"
    held, text = tie_out.token_check(logits, logits.clone(), ids, ids.clone(), 2.0, kept_out=out)
    assert held and "1 of 1 decidable" in text and "1 near-ties" in text, text  # step 0: 20 against 19.5; step 1: 63.5 against 30
    near, far = ids.clone(), ids.clone()
    near[0, 0], far[1, 0] = 2, 2  # the other id of step 0's near-tie; the id far behind in step 1
    assert tie_out.token_check(logits, logits, near, ids, 2.0, kept_out=out)[0], "another token at a near-tie among those ids is counted, not failed"
    held, text = tie_out.token_check(logits, logits, far, ids, 2.0, kept_out=out)
    assert not held and "0 of 1 decidable" in text, text
    # without the word the margin is how far the end token is ahead: step 0 decides (64 against 20) and step 1 is a near-tie (64 against 63.5)
    assert not tie_out.token_check(logits, logits, near, ids, 2.0)[0] and tie_out.token_check(logits, logits, far, ids, 2.0)[0]
    assert bool(torch.isfinite(logits).all()), "the logits handed to the check are the heads': nothing is written into them"


def test_a_forced_count_leaves_the_drafters_proposals_as_they_are_and_no_step_keeps_an_end_token(monkeypatch, capsys):
    """A session with the seeded drafter of the tiny model on the CPU, through the loop function of a run with draft
    tokens, on the drafter's own proposals.  The schedule: of a run whose choice is among every id, a token the model
    chose and a token the drafter proposed are declared the end tokens.  The forced run then makes its 12 tokens with
    neither among them, equal to that run up to the first position where it chose one.  The drafter's proposals are not
    touched: its token choice is handed the very tensor its head returned, so it proposes that end token again, and the
    step that verifies it keeps nothing; every kept count is the greedy rule's on the recorded proposals and the
    model's own choices.  The comparison with the plain run's decode steps holds, which chose the same way.

    The seeded drafter proposes the model's own choice in no row of this run, so every kept count here is 0 whatever
    its proposals are read from; the counts of a drafter that agrees with the model are held by the next test."""
    import serving_options
    from model_samples import Session, StopRule, sampling, tie_out
    from model_samples.qwen_dense import QwenDenseDrafter

    sample = _sample_script(monkeypatch)
    drafted = 3

    def run(text, rule):
        model = _tiny_model()
        prompt = _prompts(text, 1)[0]
        common = dict(sequences=1, stack="reference", device="cpu", capacity=int(prompt.numel()) + NEW + drafted, end_tokens_out=rule.end_tokens_out)
        plain = Session(model, text, **common)
        session = Session(model, text, share=plain, draft_tokens=drafted, drafter=QwenDenseDrafter.seeded(model), **common)
        plain.plan_table([session])
        plain.load()
        session.load()
        head, choice = [], []  # of every pass: what the drafter's head returned, and what its token choice was handed

        def tap(name, index, block, operands):
            out = block(*operands)
            if name == "draft.head":
                head.append(out)
            elif name == "draft.token_choice":
                choice.append(operands[0])
            return out

        session.draft_tap = tap
        produced, kept, _ = sample._speculate(session, text, rule, prompt, sampling, None, serving_options.TextSink(), traced=False, later=[])
        session.draft_tap = None
        assert len(head) == len(choice) > 0 and all(a is b for a, b in zip(head, choice)), "nothing stands between the drafter's head and its token choice"
        return plain, session, produced, kept

    nowhere = _text(())
    _, free, answer, _ = run(nowhere, StopRule((), force_tokens=NEW))
    proposed = free.record.proposals[: free.record.count].reshape(-1).tolist()
    assert len(answer) == NEW and free.kept_out is None
    chosen, drafted_id = answer[5], proposed[0]
    assert chosen != drafted_id
    ends = (chosen, drafted_id)
    at = _first(answer, ends)
    assert at is not None

    text = _text(ends)
    rule = StopRule(text.eos_ids, force_tokens=NEW)
    capsys.readouterr()
    plain, session, produced, kept = run(text, rule)
    assert plain.end_tokens_out and session.end_tokens_out, "both sessions of the run"
    assert sorted(session.kept_out[0].nonzero().flatten().tolist()) == sorted(ends), "the columns of the model's token choice"
    assert drafted_id in session.draft_weights.head_ids.tolist(), "the list the drafter's head is cut to holds that end token"
    assert len(produced) == NEW and not set(produced) & set(ends), "the forced count is made, with no end token among its tokens"
    assert produced[:at] == answer[:at] and produced[at] != answer[at], "equal up to the first position where the other run chose an end token"
    # the drafter's proposals as its head made them: the end token is proposed again, and the step that verifies it keeps nothing
    record = session.record
    proposals = record.proposals[: record.count, 0].tolist()
    assert proposals[0][0] == drafted_id == proposed[0] and kept[0] == 0, "a proposed end token is never kept"
    assert record.count == len(kept) and sum(kept) + len(kept) >= NEW - 1
    for step, drafts in enumerate(proposals):  # the greedy rule: a drafted token is kept while it is the model's own choice of the row in front of it
        own = record.outputs[step].tolist()
        assert kept[step] == next((index for index in range(drafted) if drafts[index] != own[index]), drafted), step
        assert not set(own[: kept[step] + 1]) & set(ends), "the model chooses no end token, so none is kept"
    # the comparison of the run with decode steps of the plain session, which keeps the end tokens out of its choice the same way
    checks = tie_out.speculative_checks(session, plain)
    assert checks.ok, checks.text()
    assert bool(torch.isfinite(record.logits[: record.count].float()).all())


def test_the_kept_counts_of_a_forced_run_are_those_of_a_drafter_whose_proposals_are_not_touched(monkeypatch):
    """A drafter that agrees with the model, 3 draft tokens: it lists every id, and the tap of its passes hands its token
    choice, as its head's logits, the model's own logits of the new token the pass predicts -- so it proposes what a
    choice among every id takes there, an end token included.  The schedule: of the answer of a choice among every id,
    ``answer[6]`` is the second draft of the second step and ``answer[7]`` its third; each in turn is the end token.  The
    forced run makes the tokens of the rule written out by hand, and its drafter proposes, draft by draft, the id a
    choice among every id takes.  The step that verifies the proposed end token keeps the drafts in front of it and none
    from it on -- its kept count is the index of that proposal, 1 and 2 -- and the model's own token stands in its
    place; every other step keeps all 3.  A drafter whose proposals had the end tokens kept out would propose the
    model's token there, and every step would keep 3."""
    import serving_options
    from model_samples import Session, StopRule, sampling
    from model_samples.qwen_dense import QwenDenseDrafter

    sample = _sample_script(monkeypatch)
    drafted = 3
    prompt = _prompts(_text(()), 1)[0]
    fed = int(prompt.numel())

    def run(end, rows):
        text = _text((end,))
        rule = StopRule(text.eos_ids, force_tokens=NEW)
        model = _tiny_model()
        common = dict(sequences=1, stack="reference", device="cpu", capacity=fed + NEW + drafted, end_tokens_out=rule.end_tokens_out)
        plain = Session(model, text, **common)
        session = Session(model, text, share=plain, draft_tokens=drafted, drafter=QwenDenseDrafter.seeded(model, rows=VOCAB), **common)
        plain.plan_table([session])
        plain.load()
        session.load()
        assert session.kept_out[0].nonzero().flatten().tolist() == [end], "the column of the model's token choice"
        assert session.draft_weights.head_ids.tolist() == list(range(VOCAB)), "the drafter lists every id: column = id"

        def tap(name, index, block, operands):
            out = block(*operands)
            if name == "draft.head":  # pass ``index`` of a step predicts the new token ``index + 1`` behind the one the run kept last
                out = rows[session.state.position - fed + 1 + index].to(out.dtype).reshape(out.shape)
            return out

        session.draft_tap = tap
        produced, kept, _ = sample._speculate(session, text, rule, prompt, sampling, None, serving_options.TextSink(), traced=False, later=[])
        session.draft_tap = None
        record = session.record
        assert record.count == len(kept)
        return produced, kept, record.proposals[: record.count, 0].tolist(), [record.outputs[step].tolist() for step in range(record.count)]

    _, _, answer = _by_hand(prompt, (), NEW)
    for at, step, draft, by_hand in ((6, 1, 1, [3, 1, 3, 3]), (7, 1, 2, [3, 2, 3])):
        end = answer[at]
        rows, best, tokens = _by_hand(prompt, (end,), NEW + drafted)  # the passes of the last step predict up to 3 tokens past the count
        assert tokens[:at] == answer[:at] and [i for i, token in enumerate(best) if token == end] == [at], "the schedule: the end token leads once, there"
        starts = [1 + sum(count + 1 for count in by_hand[:s]) for s in range(len(by_hand))]  # the new token the first draft of a step predicts
        assert starts[step] + draft == at, "the schedule: that token is draft 1 / draft 2 of the second step"
        # the list by hand is the greedy rule on the rule's own tokens: a draft is kept while a choice among every id takes the rule's token
        assert by_hand == [next((j for j in range(drafted) if best[n + j] != tokens[n + j]), drafted) for n in starts]

        produced, kept, proposals, own = run(end, rows)
        assert produced == tokens[:NEW] and end not in produced, "the tokens of the rule written out by hand, with no end token among them"
        assert kept == by_hand, "the kept counts of a drafter whose proposals are not touched"
        assert proposals == [best[n : n + drafted] for n in starts], "every proposal is what a choice among every id takes at its position"
        assert proposals[step][draft] == end and kept[step] == draft, "the proposed end token is not kept, and the drafts in front of it are"
        assert own[step][draft] == tokens[at] != end, "the model's own token stands in its place"


def test_nothing_changes_where_no_count_is_forced(monkeypatch, capsys):
    """An open-ended rule (``max_new_tokens``): the session keeps nothing out and holds no constants; its token choice is
    handed the very tensor the output head returned, where a session that keeps the end token out hands it another one
    with ``-inf`` in that column; the tokens are those of a choice among every id; and the sample's loop ends the
    sequence at the end token."""
    from model_samples import Session, StopRule, tie_out

    sample = _sample_script(monkeypatch)
    nowhere = _text(())
    free = _plain(nowhere, StopRule((), max_new_tokens=NEW), sequences=1)
    prompts = _prompts(nowhere, 1)
    ids = free.prefill(prompts)
    answer = free.read(ids)
    for _ in range(7):
        ids = free.step(ids)
        answer += free.read(ids)
    end = answer[4]
    assert end not in answer[:4]

    text = _text((end,))
    rule = StopRule(text.eos_ids, max_new_tokens=NEW)
    assert rule.end_tokens_out is False
    session = _plain(text, rule, sequences=1)
    assert session.end_tokens_out is False and session.kept_out is None
    assert Session(_tiny_model(), text, device="cpu", stack="reference").end_tokens_out is False, "the default of a session: among every id"

    def tapped(each):
        seen = []

        def tap(name, layer, block, operands):
            out = block(*operands)
            seen.append((name, operands, out))
            return out

        each.tap = tap
        each.reset(fresh=True)
        chosen = each.read(each.step(each.prefill(prompts)))
        each.tap = None
        head = [out for name, _, out in seen if name == "output_head"]
        choice = [operands[0] for name, operands, _ in seen if name == "token_choice"]
        assert len(head) == len(choice) > 0
        return head, choice, chosen

    head, choice, _ = tapped(session)
    assert all(a is b for a, b in zip(head, choice)), "the token choice reads the head's own logits: nothing stands between the two blocks"
    forced = _plain(text, StopRule(text.eos_ids, force_tokens=NEW), sequences=1)
    head, choice, _ = tapped(forced)
    assert all(a is not b for a, b in zip(head, choice)) and all(
        bool(torch.isinf(b[:, end]).all()) and bool(torch.isfinite(a).all()) for a, b in zip(head, choice)
    )
    assert all(bool(torch.equal(a[:, :end], b[:, :end])) and bool(torch.equal(a[:, end + 1 :], b[:, end + 1 :])) for a, b in zip(head, choice))

    session.reset(fresh=True)
    capsys.readouterr()
    ok, _, produced, _ = sample._decode(session, text, rule, prompts, tie_out, check=True, checked_steps=None)
    assert ok and produced == [answer[:5]] and produced[0][-1] == end, "the tokens of a choice among every id, ended at the end token"
    assert rule.ends(produced[0][-1])


def test_the_program_has_no_flag_for_it_and_the_documents_say_what_a_forced_count_does(monkeypatch, capsys):
    """No new option: a forced count is what it was typed as, and what it does is said where a forced count is described --
    the flag's help text, the READMEs of the area and the agent guide, each in the same words."""
    sample = _sample_script(monkeypatch)
    with pytest.raises(SystemExit):
        sample._arguments(["--help"])
    usage = " ".join(capsys.readouterr().out.split())
    flags = {word.rstrip(",") for word in usage.split() if word.startswith("--")}
    assert not [flag for flag in flags if "end" in flag or "eos" in flag or "stop" in flag or "min-tokens" in flag], "no flag of its own"
    said = "the end tokens are kept out of the token choice"
    assert f"decode exactly N tokens, none of them an end token: while a count is forced {said}" in usage
    family = " ".join((MODELS / "qwen_dense" / "README.md").read_text().split())
    area = " ".join((MODELS / "README.md").read_text().split())
    guide = " ".join((MODELS / "AGENTS.md").read_text().split())
    for name, document in (("qwen_dense/README.md", family), ("README.md", area), ("AGENTS.md", guide)):
        assert said in document, f"{name} says what a forced count does"
        assert "ignoring the end token" not in document and "end token ignored" not in document and "end token is ignored" not in document, name
    assert "A forced count is a stop rule, not a filter on the output" in guide
    for name, document in (("qwen_dense/README.md", family), ("README.md", area), ("AGENTS.md", guide)):
        assert "drafter's proposals are not touched" in document, f"{name} says that the rule is the model's choice alone"
    assert f"`--force-tokens N` | `32` without `--model`, off with it | decode exactly N tokens per sequence, none of them an end token: {said}" in family
    # no field of a request body either: of the two a client names for a fixed count, the one a forced count answers points at the flag
    import serving_options

    for name, value, points in (("min_tokens", 8, True), ("ignore_eos", True, False)):
        with pytest.raises(ValueError, match=name) as refusal:
            serving_options.parse_request({"messages": [{"role": "user", "content": "a"}], name: value}, "--messages body.json")
        assert ("--force-tokens N" in str(refusal.value)) is points, str(refusal.value)
