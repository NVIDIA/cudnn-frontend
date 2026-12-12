# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The hand-over from the chunked GDN prefill (``gated_delta_net``, plan ``gdn_frost``) to the fused decode step
(``cudnn.GdnDecodeFused``) at the dense model's geometry: 16 key heads, 48 value heads of width 128, bf16.

A prompt of N tokens runs two ways over the same token rows and the same layer parameters.  The all-decode path takes every
token as one decode step from a zero state and a zero conv history.  The prefill path runs the N tokens as ONE op call -- on
the conv output and the gate logits the decode steps consumed (the dumps of the entry's ``debug`` form), with the q / k
normalization, the beta sigmoid and the safe gate in the kernel -- written in place into a state pool in the decode step's
layout through the decode step's own slot table; the caller hands over the conv history, which is the last three token rows.
Token N then runs as one decode step on each path.

Gated:

* the op's output rows and final state are inside the op's own band of the fp64 recurrence on these operands;
* the op leaves every state row outside the slot table as it was: the decode step's null row and the row no prompt addresses;
* the output of token N after the hand-over is inside the decode step's own output band against the all-decode path;
* the conv history handed over is bitwise the all-decode path's after N steps, and bitwise again after token N;
* a control step from the all-decode path's own state and history returns that path's bytes (output, 8-bit output, state,
  conv history), so a difference after the hand-over comes from the handed-over state alone;
* the debug form the dumps come from leaves the plain form's bytes (state and conv history after N steps).

The decode step normalizes its output per head, so the output band is nearly blind to a state that is off by a common
factor; the op's own band on the final state sees it, which is why both stand here.

Reported, not gated (``frost_routing.measured``): the distance of the op's final state from the decode steps' state after N
tokens.  The op sums the recurrence over a chunk of tokens and the decode step one token at a time: two summation orders of
one recurrence, each inside its own band against the fp64 recurrence.  The two fp32 states are therefore not equal bytes, and
by measurement their largest difference lies outside the decode step's state band: that band bounds one step against its own
model, not one summation order against the other.  For the same reason neither the byte equality of the two states nor the
equality of the 8-bit outputs after the hand-over is pinned.

The cells run where a FROST engine serves the op (compute capability 10.0, 10.3, 10.7); elsewhere they skip."""

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

import frost_routing  # noqa: E402
from cudnn.linear_attention.frost.kernel import gdn_decode_fused_config as kcfg  # noqa: E402
from determinism_utils import assert_bitwise, snapshot  # noqa: E402
from linear_attention import test_la as la  # noqa: E402
from linear_attention.frost import test_gdn_decode_fused as dec  # noqa: E402

pytestmark = [pytest.mark.L0]

GEOMETRY = kcfg.DEFAULT_GEOMETRY  # 16 key heads, 48 value heads, hidden 5120
WIDTH = 128
EPS = 1e-6
ROWS = 2  # prompts per cell
SLOT_TABLE = [2, 1]  # prompt n lives at slot SLOT_TABLE[n]; slot 0 is the decode step's null row and slot 3 belongs to nobody
SLOTS = ROWS + 2
SENTINEL = 3.25  # what the state rows outside the table hold
PROMPT_TOKENS = [2, 58, 64, 65, 257]  # two tokens, inside one chunk, one chunk, one token past it, one token past four
A_LOG_SHIFTS = {"decay_as_drawn": 0.0, "slow_decay": -4.0}  # added to the drawn A_log: about one half and 0.99 per token

# The decode step's own bands, as test_gdn_decode_fused.py::test_deterministic_and_matches_the_torch_model applies them:
# max |err| <= RTOL * max |ref| + ATOL.
DECODE_OUT_RTOL, DECODE_OUT_ATOL = 2e-2, 1e-3
DECODE_STATE_RTOL, DECODE_STATE_ATOL = 1e-3, 1e-5


@pytest.fixture(scope="module")
def decode_steps():
    """``(device, plain form, debug form)`` of the decode step, compiled once for the module: the plain form is the one that
    serves, the debug form hands out what each step consumed."""
    reason = la.frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    dev = dec._device_or_skip()
    return dev, cudnn.GdnDecodeFused(dev, EPS), cudnn.GdnDecodeFused(dev, EPS, debug=True)


@pytest.fixture
def handover(decode_steps):
    """Each cell builds its own op plans."""
    la.clear_caches()
    try:
        yield decode_steps
    finally:
        la.clear_caches()


def layer_and_tokens(dev, tokens, a_log_shift, seed=20):
    """The layer's parameters as the decode test draws them (``a_log_shift`` added to its A_log) at ``SLOT_TABLE``, and
    ``tokens`` rows per prompt of the step inputs: the QKV + Z slab ``[tokens, ROWS, 16384]`` and the hidden state
    ``[tokens, ROWS, 5120]``.  CPU draws, so the cells see the same data on every GPU."""
    layer = dec.make_operands(rows=ROWS, device=dev, slots=SLOTS, seed=seed)
    layer.update(al=layer["al"] + a_log_shift, idx=torch.tensor(SLOT_TABLE, dtype=torch.int32, device=dev))
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    slab = (torch.randn(tokens, ROWS, GEOMETRY.QKV_CHANNELS + GEOMETRY.OUT_ROW, generator=gen) * 2).bfloat16().to(dev)
    hidden = torch.randn(tokens, ROWS, GEOMETRY.HIDDEN, generator=gen).bfloat16().to(dev)
    return layer, slab, hidden


def fresh_prompt(dev):
    """``(state, conv)`` of a fresh prompt in the decode step's layout: state ``[SLOTS, 48, 128, 128]`` fp32 with zeros at the
    table's slots and ``SENTINEL`` in every other row, conv history ``[SLOTS, 3, 10240]`` bf16 of zeros."""
    state = torch.full((SLOTS, GEOMETRY.V_HEADS, WIDTH, WIDTH), SENTINEL, device=dev)
    state[SLOT_TABLE] = 0.0
    return state, torch.zeros(SLOTS, 3, GEOMETRY.QKV_CHANNELS, dtype=torch.bfloat16, device=dev)


def decode_step(step, layer, slab, hidden, t, state, conv):
    """Token ``t`` of every prompt as one decode step that advances ``state`` and ``conv`` in place; clones of the step's
    borrowed buffers: ``out``, ``qout`` and, from the debug form, ``convout`` and ``baout``."""
    qkv = GEOMETRY.QKV_CHANNELS
    operands = dict(layer, x=slab[t, :, :qkv], z=slab[t, :, qkv:].view(ROWS, GEOMETRY.V_HEADS, WIDTH), hidden=hidden[t], state=state, cs=conv.transpose(-1, -2))
    qout = dec._run(step, operands).clone()
    buffers = step.outputs(ROWS)
    names = ("out", "convout", "baout") if step.debug else ("out",)
    return dict({name: buffers[name].clone() for name in names}, qout=qout)


def decode_prompt(step, layer, slab, hidden, tokens):
    """``tokens`` decode steps from a fresh prompt: ``(state, conv, the per-step results)``."""
    state, conv = fresh_prompt(slab.device)
    return state, conv, [decode_step(step, layer, slab, hidden, t, state, conv) for t in range(tokens)]


def prefill_operands(consumed):
    """The op's operands for the prompt, prompt after prompt: q, k, v = the conv output the decode steps consumed, beta and
    g = their logits."""
    tokens = len(consumed)
    conv = torch.stack([step["convout"] for step in consumed], dim=1).reshape(ROWS * tokens, GEOMETRY.QKV_CHANNELS)
    logits = torch.stack([step["baout"] for step in consumed], dim=1).reshape(ROWS * tokens, 2 * GEOMETRY.V_HEADS)
    k0, v0 = GEOMETRY.K_CHANNEL0, GEOMETRY.V_CHANNEL0
    return dict(
        q=conv[:, :k0].reshape(-1, GEOMETRY.K_HEADS, WIDTH).contiguous(),
        k=conv[:, k0:v0].reshape(-1, GEOMETRY.K_HEADS, WIDTH).contiguous(),
        v=conv[:, v0:].reshape(-1, GEOMETRY.V_HEADS, WIDTH).contiguous(),
        g=logits[:, GEOMETRY.V_HEADS :].contiguous(),
        beta=logits[:, : GEOMETRY.V_HEADS].contiguous(),
        cu=torch.arange(ROWS + 1, dtype=torch.int32, device=conv.device) * tokens,
    )


def prefill_prompt(layer, operands, pool):
    """The prompt as one op call, written in place into ``pool`` through the decode step's slot table; the op's ``o``."""
    o, _ = la.la_ops.gated_delta_net(
        *(operands[name] for name in ("q", "k", "v", "g", "beta", "cu")),
        initial_state=pool,
        state_indices=layer["idx"],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        a_log=layer["al"],
        dt_bias=layer["dt"],
        plan_name="gdn_frost",
    )
    return o


def exact_prompt(layer, operands):
    """``(o, final_state)`` of the fp64 recurrence on the op's operands, q and k normalized as the op normalizes them."""
    tensors = {name: operands[name][None] for name in ("v", "g", "beta")}
    tensors.update(q=la.l2norm_ref(operands["q"].float())[None], k=la.l2norm_ref(operands["k"].float())[None])
    return la.reference_call("gdn", tensors, cu_seqlens=operands["cu"], safe_gate=True, a_log=layer["al"], dt_bias=layer["dt"], use_beta_sigmoid=True)


def handed_over_history(slab, tokens):
    """The conv history a caller hands over after ``tokens`` tokens: the last three token rows of each prompt at its slot,
    oldest first, zeros before the prompt."""
    history = torch.zeros(SLOTS, 3, GEOMETRY.QKV_CHANNELS, dtype=torch.bfloat16, device=slab.device)
    for tap in range(3):
        t = tokens - 3 + tap
        if t >= 0:
            history[SLOT_TABLE, tap] = slab[t, :, : GEOMETRY.QKV_CHANNELS]
    return history


def record_state_distance(key, pool, decode_state, qout, decode_qout):
    """The non-gating record: the op's state rows against the decode steps', and the 8-bit outputs of the token after."""
    got, ref = pool[SLOT_TABLE].double(), decode_state[SLOT_TABLE].double()
    worst = (got - ref).abs().max().item()
    band = DECODE_STATE_RTOL * ref.abs().max().item() + DECODE_STATE_ATOL
    codes = torch.count_nonzero(qout.view(torch.uint8) != decode_qout.view(torch.uint8)).item()
    frost_routing.measured(
        key,
        f"op state vs decode-step state: rms ratio {la.rms_ratio(got, ref):.3e}, max |d| {worst:.3e} = {worst / band:.2f} x the decode step's "
        f"state band; 8-bit outputs of the next token that differ: {codes} of {qout.numel()}",
    )


@pytest.mark.parametrize("decay", list(A_LOG_SHIFTS))
@pytest.mark.parametrize("tokens", PROMPT_TOKENS)
def test_prefill_hands_over_to_the_decode_step(handover, tokens, decay):
    """Two prompts of ``tokens`` tokens: the op's rows and state are within the op's band of the fp64 recurrence, and its
    state with the caller's conv history serves token ``tokens`` as the all-decode path does, within the decode step's
    output band."""
    dev, plain, debug = handover
    layer, slab, hidden = layer_and_tokens(dev, tokens + 1, A_LOG_SHIFTS[decay])

    # the all-decode path: the prompt, a copy of where it stands, then token N
    state, conv, _ = decode_prompt(plain, layer, slab, hidden, tokens)
    after_prompt = snapshot({"state": state, "conv_history": conv})
    want = decode_step(plain, layer, slab, hidden, tokens, state, conv)

    # the debug form over the same prompt: what each step consumed
    debug_state, debug_conv, consumed = decode_prompt(debug, layer, slab, hidden, tokens)
    assert_bitwise(snapshot({"state": debug_state, "conv_history": debug_conv}), after_prompt, "debug form after the prompt")

    # the prefill path: one op call in place, inside the op's own band of the fp64 recurrence on the same operands
    pool, _ = fresh_prompt(dev)
    operands = prefill_operands(consumed)
    o = prefill_prompt(layer, operands, pool)
    outside = [slot for slot in range(SLOTS) if slot not in SLOT_TABLE]
    assert (pool[outside] == SENTINEL).all(), "a state row outside the slot table changed"
    o_ref, state_ref = exact_prompt(layer, operands)
    la.assert_rms_close("o", o, o_ref, la.FWD_TOL[torch.bfloat16])
    la.assert_rms_close("final_state", pool[SLOT_TABLE], state_ref, la.STATE_TOL[torch.bfloat16])

    # the hand-over: the conv history from the caller, then token N on the pool the op wrote
    history = handed_over_history(slab, tokens)
    assert_bitwise(snapshot({"conv_history": history}), {"conv_history": after_prompt["conv_history"]}, "handed over")
    handed_state = pool.clone()
    got = decode_step(plain, layer, slab, hidden, tokens, pool, history)
    record_state_distance(f"gdn prefill-to-decode hand-over [{tokens} tokens, {decay}]", handed_state, after_prompt["state"], got["qout"], want["qout"])
    live = want["out"].double().abs().max()
    err = (got["out"].double() - want["out"].double()).abs().max()
    assert err <= DECODE_OUT_RTOL * live + DECODE_OUT_ATOL, f"token {tokens} after the hand-over: out max |err| {err} vs max |ref| {live}"
    assert_bitwise(snapshot({"conv_history": history}), snapshot({"conv_history": conv}), "after the handed-over token")

    # control: the same step from the all-decode path's own state and history returns that path's bytes
    control_state, control_conv = after_prompt["state"].clone(), after_prompt["conv_history"].clone()
    control = decode_step(plain, layer, slab, hidden, tokens, control_state, control_conv)
    assert_bitwise(
        snapshot({"out": control["out"], "qout": control["qout"], "state": control_state, "conv_history": control_conv}),
        snapshot({"out": want["out"], "qout": want["qout"], "state": state, "conv_history": conv}),
        "control step from the all-decode state",
    )
