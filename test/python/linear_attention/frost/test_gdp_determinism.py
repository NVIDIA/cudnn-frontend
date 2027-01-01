# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import test_gdp_block_fused as block
from cudnn.linear_attention.ops import (
    gated_delta_product,
    gated_delta_product_open_chunk_size,
    gated_delta_product_train_state_slots,
    gated_delta_product_window_limit,
)
from determinism_utils import assert_bitwise, assert_golden, assert_replays
from linear_attention.determinism import LinearAttentionDeterminism, check_partitions, check_reference, pack, run, sequences, split

# call_invariant: forward only (its backward is declined), K = 128, V = 64, three steps, served by gdp_step_frost
STEP = dict(call_invariant=True, plan_name="gdp_step_frost")
ROWS = (("q", 1), ("k", 3), ("v", 3), ("g", 1), ("beta", 3))
GOLDEN_HEADS = pytest.mark.parametrize("heads", [2, 24], ids=["h2", "h24"])


def slot_calls(samples, schedule, indices, rows, long=False):
    """Feed ``samples`` through ``open_chunk`` slots of a pool of ``rows`` rows: call ``c`` brings sequence ``i`` to
    ``schedule[c][i]`` tokens.  Returns ``O`` in packed order, the pool and the slots' live bytes (what lies behind the
    open tokens is not specified), and the buffer itself."""
    from cudnn.linear_attention.frost.common.gdp_slot import live_bytes

    first = samples[0]
    heads = first["q"].shape[1]
    pool = torch.zeros(rows, *first["initial_state"].shape[1:], device="cuda")
    pool[indices.long()] = torch.cat([sample["initial_state"] for sample in samples])
    chunk = torch.zeros(rows, gated_delta_product_open_chunk_size(heads, long_sequences=long), dtype=torch.uint8, device="cuda")
    done, outs = [0] * len(samples), [[] for _ in samples]
    for upto in schedule:
        spans = list(zip(done, upto))
        piece = [torch.cat([s[name][a * r : b * r] for s, (a, b) in zip(samples, spans)]) for name, r in ROWS]
        cu = torch.tensor([0] + [b - a for a, b in spans], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
        out, _ = gated_delta_product(*piece, cu, 3, initial_state=pool, state_indices=indices, open_chunk=chunk, positions=done, batch_invariant=True, **STEP)
        for parts, part in zip(outs, out.split([b - a for a, b in spans])):
            parts.append(part)
        done = list(upto)
    live = torch.zeros_like(chunk)
    for row, position in zip(indices.tolist(), done):
        for offset, length in live_bytes(position, heads, heads, heads, True, first["g"].element_size(), first["beta"].element_size(), long):
            live[row, offset : offset + length] = chunk[row, offset : offset + length]
    return {"out": torch.cat([part for parts in outs for part in parts]), "pool": pool, "open_chunk": live}, chunk


def uniform(shape, width, center=0.0, dtype=torch.float32):
    """A CPU draw in ``center +- width / 2`` from ``torch.rand`` and separately rounded operations only."""
    return ((torch.rand(shape) - 0.5) * width + center).to(dtype)


def golden_samples(lengths, heads, zero_state=False):
    """``sequences`` in the ``call_invariant`` domain with every operand redrawn by ``uniform``: the host's ``log`` rounds
    differently between CPUs, and a stored input hash must not depend on a host math routine."""
    samples = sequences("gdp", lengths, heads=heads, key_dim=128)
    for index, sample in enumerate(samples):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261228 + index)
            for name, width, center in (("q", 1.0, 0.0), ("k", 0.25, 0.0), ("v", 1.0, 0.0), ("g", 0.5, -0.25), ("beta", 1.0, 0.5)):
                sample[name] = uniform(sample[name].shape, width, center, sample[name].dtype).cuda()
            sample["initial_state"] = torch.zeros_like(sample["initial_state"]) if zero_state else uniform(sample["initial_state"].shape, 0.2).cuda()
            sample["do"] = uniform(sample["do"].shape, 1.0, 0.0, sample["do"].dtype).cuda()
            sample["dfs"] = uniform(sample["dfs"].shape, 0.4).cuda()
    return samples


def block_model(heads, lengths):
    """A fused block of ``heads`` heads over four slots and one sequence of rows per length; the parameters and rows
    are redrawn by ``uniform`` (see ``golden_samples``)."""
    model = block.Model(heads, 4, block.served_device())
    conv_weight, a_log, dt_bias, norm_weight = model.weights
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261228)
        weights = [
            uniform(conv_weight.shape, 1.5, 0.0, conv_weight.dtype),
            uniform(a_log.shape, 1.5, -3.125),
            dt_bias,
            uniform(norm_weight.shape, 0.3, 1.0, norm_weight.dtype),
        ]
        rows = [uniform((length, model.rows(1, 0).shape[1]), 1.5, 0.0, torch.bfloat16).to(model.device) for length in lengths]
    model.weights = [weight.to(model.device) for weight in weights]
    return model, rows


def block_reference(model, rows, out):
    """Each sequence of ``out`` against the fp32 torch model of the block's stages, within the block suite's bounds."""
    for index, (x, got) in enumerate(zip(rows, out.split([x.shape[0] for x in rows]))):
        want = block.reference(model, x)
        error = (got.float() - want).abs()
        assert error.max().item() < 0.1 and (error.mean() / want.abs().mean()).item() < 0.01, f"sequence {index} vs the torch model"


def window_calls(samples, starts=(21, 43, 63), long_sequences=False):
    """Three sequences prefilled to ``starts`` on ``open_chunk`` slots and decoded in windows of five drafts, of which
    the next call keeps one, three or all tokens: the kept rows, the pool and the slots' headers; ``long_sequences``:
    rows of the long size, and the heads' long regions too."""
    lengths = [sample["q"].shape[0] for sample in samples]
    n = samples[0]["k"].shape[0] // lengths[0]
    size = gated_delta_product_open_chunk_size(samples[0]["q"].shape[1], long_sequences=long_sequences)
    indices = torch.tensor([2, 0, 3], dtype=torch.int32, device="cuda")
    names = (("q", 1), ("k", n), ("v", n), ("g", 1), ("beta", n))
    pool = torch.zeros(4, *samples[0]["initial_state"].shape[1:], device="cuda")
    pool[indices.long()] = torch.cat([sample["initial_state"] for sample in samples])
    chunk = torch.zeros(4, size, dtype=torch.uint8, device="cuda")
    at, kept, outs, first = list(starts), None, [[] for _ in samples], True
    while first or any(a < length for a, length in zip(at, lengths)):
        if first:
            tokens = [list(range(a)) for a in at]
            positions, counts, keep = [0, 0, 0], None, list(at)
        else:
            limits = gated_delta_product_window_limit(at)
            rows = [min(6, limit, length - a) for limit, length, a in zip(limits, lengths, at)]
            keep = [min(k, r) for k, r in zip((1, 3, 6), rows)]
            tokens = [[a + j if j < k else (a + j + 11) % length for j in range(r)] for a, r, k, length in zip(at, rows, keep, lengths)]
            positions, counts = list(at), torch.tensor(kept, dtype=torch.int32, device="cuda")
        ids = [torch.tensor(t, dtype=torch.int64, device="cuda") for t in tokens]
        piece = [torch.cat([s[name].view(-1, r, *s[name].shape[1:])[i].flatten(0, 1) for s, i in zip(samples, ids)]) for name, r in names]
        cu = torch.tensor([0] + [len(t) for t in tokens], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
        out, _ = gated_delta_product(
            *piece,
            cu,
            n,
            initial_state=pool,
            state_indices=indices,
            open_chunk=chunk,
            positions=torch.tensor(positions, dtype=torch.int64, device="cuda"),
            num_accepted_tokens=counts,
            batch_invariant=True,
            call_invariant=True,
            plan_name="gdp_step_frost",
        )
        for parts, part, k in zip(outs, out.split([len(t) for t in tokens]), keep):
            parts.append(part[:k])
        at = list(at) if first else [a + k for a, k in zip(at, keep)]
        # a sequence that is done stays in the call without tokens, with the count it passed last
        kept, first = ([1, 1, 1] if first else [k if t else old for k, t, old in zip(keep, tokens, kept)]), False
    fed = {"out": torch.cat([part for parts in outs for part in parts]), "pool": pool, "open_chunk": chunk[:, :16]}
    if long_sequences:  # the heads' long regions lie behind the rows of the default size
        fed["long"] = chunk[indices.long(), gated_delta_product_open_chunk_size(samples[0]["q"].shape[1]) :]
    return fed


class TestGDP(LinearAttentionDeterminism):
    variant = "gdp"

    @pytest.mark.L0
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    @pytest.mark.parametrize("num_householder", [1, 2], ids=["householder1", "householder2"])
    def test_householder_steps(self, backward, num_householder):
        samples = sequences(self.variant, (17, 3), num_householder=num_householder)
        inputs = pack(samples)
        check_reference(self.variant, inputs, run(self.variant, inputs, backward), backward)
        check_partitions(self.variant, samples, backward)

    @pytest.mark.L0
    @pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop"])
    @pytest.mark.parametrize("eps", [None, 1e-10], ids=["eps-default", "eps-1e-10"])
    def test_qk_l2norm(self, backward, eps):
        """The fused q/k normalization (``use_qk_l2norm_in_kernel``) at its default epsilon and at a ``qk_l2norm_eps``:
        the normalize kernel runs ahead of the main kernels in the same launch, so its rows, and the inverse norms the
        backward projects dQ / dK through, are part of the replayed and batch-invariant bytes.  Half of the q / k rows
        are scaled to squared norms around both epsilons, where the normalized row depends on the epsilon."""
        samples = sequences(self.variant, (65, 17, 3))
        for sample in samples:
            for name in ("q", "k"):
                sample[name][0::4] *= 1e-4
                sample[name][1::4] *= 1e-5
        options = dict(use_qk_l2norm_in_kernel=True) if eps is None else dict(use_qk_l2norm_in_kernel=True, qk_l2norm_eps=eps)
        inputs = pack(samples)
        check_reference(self.variant, inputs, run(self.variant, inputs, backward, **options), backward, l2norm_eps=1e-6 if eps is None else eps)
        check_partitions(self.variant, samples, backward, **options)

    @pytest.mark.L0
    def test_call_invariant_fprop(self):
        """``call_invariant`` (BF16, K = 128, V = 64, three steps): reference, four executions and the partitions of
        sequences below, at and above one 64-row chunk and three chunks.  The backward is unsupported: every engine
        declines it (``test_gdp_call_invariant_backward_is_declined`` in ``test_la.py``)."""
        samples = sequences(self.variant, (65, 17, 3, 192, 22), key_dim=128)
        inputs = pack(samples)
        check_reference(self.variant, inputs, run(self.variant, inputs, False, **STEP), False)
        check_partitions(self.variant, samples, False, **STEP)

    @pytest.mark.L0
    def test_call_invariant_many_work_items_fprop(self):
        heads = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // 4 + 1
        inputs = pack(sequences(self.variant, (129, 17, 65, 1), heads=heads, key_dim=128))
        assert_replays(lambda: run(self.variant, inputs, False, **STEP))

    @pytest.mark.L0
    @pytest.mark.parametrize("length", [1, 21, 22, 63, 64, 65, 128, 187, 192], ids=lambda length: f"fprop-bf16-first{length}-of-400")
    def test_call_invariant_prefix(self, length):
        """A call that ends after ``length`` tokens of a sequence returns, for those tokens, the bytes of the call that
        runs all 400: a token's output does not depend on the tokens behind it or on where the call ends."""
        (whole,) = sequences(self.variant, (400,), key_dim=128)
        n = whole["k"].shape[0] // whole["q"].shape[0]
        rows = {name: length * n if name in ("k", "v", "beta") else length for name in ("q", "k", "v", "g", "beta", "do")}
        prefix = {name: value[: rows[name]].clone() if name in rows else value for name, value in whole.items()}
        expected = assert_replays(lambda: run(self.variant, pack([whole]), False, **STEP), repeats=4)
        actual = run(self.variant, pack([prefix]), False, **STEP)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"][:length]}, f"first {length} tokens")

    @pytest.mark.L0
    def test_call_invariant_open_chunk(self):
        """``open_chunk`` slots (BF16, K = 128, V = 64, three steps, fprop; the backward is unsupported): five sequences
        fed in four packed calls return the bytes of a single ``call_invariant`` call over the batch.
        The second call advances every sequence by one token to exercise the step kernel between prefill calls."""
        samples = sequences(self.variant, (65, 17, 3, 192, 22), key_dim=128)
        lengths = [sample["q"].shape[0] for sample in samples]
        n = samples[0]["k"].shape[0] // lengths[0]
        size = gated_delta_product_open_chunk_size(samples[0]["q"].shape[1])
        indices = torch.tensor([4, 1, 0, 5, 2], dtype=torch.int32, device="cuda")

        def fed():
            pool = torch.zeros(6, *samples[0]["initial_state"].shape[1:], device="cuda")
            pool[indices.long()] = torch.cat([sample["initial_state"] for sample in samples])
            chunk = torch.zeros(6, size, dtype=torch.uint8, device="cuda")
            done, outs = [0] * len(samples), [[] for _ in samples]
            for upto in ([20, 16, 0, 99, 0], [21, 17, 1, 100, 1], [64, 17, 2, 129, 22], lengths):
                spans = list(zip(done, upto))
                rows = (("q", 1), ("k", n), ("v", n), ("g", 1), ("beta", n))
                piece = [torch.cat([s[name][a * r : b * r] for s, (a, b) in zip(samples, spans)]) for name, r in rows]
                cu = torch.tensor([0] + [b - a for a, b in spans], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
                out, _ = gated_delta_product(
                    *piece,
                    cu,
                    n,
                    initial_state=pool,
                    state_indices=indices,
                    open_chunk=chunk,
                    positions=done,
                    batch_invariant=True,
                    call_invariant=True,
                    plan_name="gdp_step_frost",
                )
                for parts, part in zip(outs, out.split([b - a for a, b in spans])):
                    parts.append(part)
                done = upto
            return {"out": torch.cat([part for parts in outs for part in parts]), "pool": pool, "open_chunk": chunk}

        actual = assert_replays(fed, repeats=4)
        expected = run(self.variant, pack(samples), False, **STEP)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"]}, "slots vs one call")

    @pytest.mark.L0
    def test_call_invariant_window_calls(self):
        """Window calls on ``open_chunk`` slots (``num_accepted_tokens``; BF16, fprop): three sequences prefilled to
        tokens 21, 43 and 63 and decoded in windows of five drafts, of which the next call keeps one, three or all
        tokens (a dropped draft is another token's rows), return for the kept tokens, in four executions from fresh
        slots, the bytes of the one ``call_invariant`` call over the batch."""
        samples = sequences(self.variant, (90, 110, 130), key_dim=128)
        actual = assert_replays(lambda: window_calls(samples), repeats=4)
        expected = run(self.variant, pack(samples), False, **STEP)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"]}, "kept window rows vs one call")

    @pytest.mark.L0
    def test_call_invariant_window_calls_past_token_8192(self):
        """The same window calls on ``open_chunk`` rows of the long size, across token 8192 and the block close behind
        it: three sequences prefilled to tokens 8170, 8191 and 8255 return for the kept tokens, in four executions
        from fresh slots, the bytes of the one ``call_invariant`` call over the batch."""
        samples = sequences(self.variant, (8260, 8300, 8330), key_dim=128)
        actual = assert_replays(lambda: window_calls(samples, (8170, 8191, 8255), True), repeats=4)
        expected = run(self.variant, pack(samples), False, **STEP)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"]}, "kept window rows vs one call")

    @pytest.mark.L0
    @GOLDEN_HEADS
    def test_call_invariant_golden(self, heads):
        """The stateless ``call_invariant`` call (BF16, K = 128, V = 64, three steps, fprop): replay, the reference and
        each sequence alone, then the stored bytes of this runtime."""
        samples = golden_samples((65, 17, 3, 192, 22), heads)
        inputs = pack(samples)
        actual = assert_replays(lambda: run(self.variant, inputs, False, **STEP), repeats=3)
        check_reference(self.variant, inputs, actual, False)
        for sample, part in zip(samples, split(self.variant, actual, samples)):
            assert_bitwise(run(self.variant, pack([sample]), False, **STEP), part, "a sequence alone")
        assert_golden(f"gdp-call-invariant-h{heads}-fprop", inputs, actual)

    @pytest.mark.L0
    @GOLDEN_HEADS
    def test_call_invariant_state_pool_golden(self, heads):
        """The pool form (``state_indices``): the bytes of the stateless call and its final states in the pool rows, an
        unnamed row unwritten, then the stored bytes."""
        samples = golden_samples((65, 17, 3, 192, 22), heads)
        inputs = pack(samples)
        indices = torch.tensor([4, 1, 0, 5, 2], dtype=torch.int32, device="cuda")

        def fed():
            pool = torch.ones(6, *inputs["initial_state"].shape[1:], device="cuda")
            pool[indices.long()] = inputs["initial_state"]
            operands = [inputs[name] for name, _ in ROWS]
            out, _ = gated_delta_product(
                *operands, inputs["cu"], 3, initial_state=pool, state_indices=indices, output_final_state=True, batch_invariant=True, **STEP
            )
            return {"out": out, "pool": pool}

        actual = assert_replays(fed, repeats=3)
        expected = run(self.variant, inputs, False, **STEP)
        check_reference(self.variant, inputs, expected, False)
        assert_bitwise({"out": actual["out"], "final_state": actual["pool"][indices.long()]}, expected, "pool form vs stateless call")
        assert (actual["pool"][3] == 1).all(), "a pool row no sequence names was written"
        assert_golden(f"gdp-call-invariant-pool-h{heads}-fprop", {**inputs, "state_indices": indices}, actual)

    @pytest.mark.L0
    @GOLDEN_HEADS
    def test_call_invariant_open_chunk_golden(self, heads):
        """``open_chunk`` slots: a prefill to tokens 101, 64 and 3, then six one-token calls.  ``O`` is the stateless
        call's; ``O``, the pool and the slots' live bytes are then looked up."""
        samples = golden_samples((107, 70, 9), heads)
        inputs = pack(samples)
        indices = torch.tensor([2, 0, 3], dtype=torch.int32, device="cuda")
        schedule = [[101 + step, 64 + step, 3 + step] for step in range(7)]
        actual = assert_replays(lambda: slot_calls(samples, schedule, indices, 4)[0], repeats=3)
        expected = run(self.variant, inputs, False, **STEP)
        check_reference(self.variant, inputs, expected, False)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"]}, "slots vs one call")
        assert_bitwise(actual, slot_calls(samples, schedule[-1:], indices, 4)[0], "prefill and steps vs one prefill of the slots")
        assert_golden(f"gdp-open-chunk-h{heads}-fprop", {**inputs, "state_indices": indices}, actual)

    @pytest.mark.L0
    @GOLDEN_HEADS
    def test_call_invariant_window_golden(self, heads):
        """Window calls (``num_accepted_tokens``): the kept rows are the stateless call's; they, the pool and the slots'
        headers are then looked up."""
        samples = golden_samples((90, 110, 130), heads)
        inputs = pack(samples)
        actual = assert_replays(lambda: window_calls(samples), repeats=3)
        expected = run(self.variant, inputs, False, **STEP)
        check_reference(self.variant, inputs, expected, False)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"]}, "kept window rows vs one call")
        slots, chunk = slot_calls(samples, [[90, 110, 130]], torch.tensor([2, 0, 3], dtype=torch.int32, device="cuda"), 4)
        kept = {"pool": actual["pool"], "open_chunk": actual["open_chunk"]}
        assert_bitwise(kept, {"pool": slots["pool"], "open_chunk": chunk[:, :16]}, "window calls vs one prefill of the slots")
        assert_golden(f"gdp-window-h{heads}-fprop", inputs, actual)

    @pytest.mark.L0
    def test_call_invariant_long_rows_golden(self):
        """A sequence past 8192 tokens on slot rows of the long size (two heads): a prefill to token 8190, six
        one-token calls across the first boundary of the schedule and the rest in one call.  ``O`` is the stateless
        call's; ``O``, the pool and the slot's live bytes are then looked up."""
        samples = golden_samples((8300,), 2)
        inputs = pack(samples)
        indices = torch.tensor([1], dtype=torch.int32, device="cuda")
        schedule = [[8190 + step] for step in range(7)] + [[8300]]
        actual = assert_replays(lambda: slot_calls(samples, schedule, indices, 2, long=True)[0], repeats=3)
        expected = run(self.variant, inputs, False, **STEP)
        check_reference(self.variant, inputs, expected, False)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"]}, "long slot rows vs one call")
        assert_bitwise(actual, slot_calls(samples, schedule[-1:], indices, 2, long=True)[0], "prefill and steps vs one prefill of the slot")
        assert_golden("gdp-long-rows-h2-fprop", {**inputs, "state_indices": indices}, actual)

    @pytest.mark.L0
    def test_call_invariant_span_golden(self):
        """Span calls (``positions`` and ``open_piece``, two heads): a sequence of 8300 tokens cut at 4096 and 8192.
        ``O`` is the stateless call's and the carry rows are those of a slot after a prefill of the same tokens; ``O``,
        the carried state and the piece are then looked up."""
        from cudnn.linear_attention.frost.common.gdp_slot import LONG_BYTES, slot_tables

        samples = golden_samples((8300,), 2)
        inputs = pack(samples)
        heads, key_dim = inputs["q"].shape[1:]

        def fed():
            state = inputs["initial_state"].clone()
            piece = torch.full((1, heads, 256, key_dim), 5.0, device="cuda")
            outs = []
            for a, b in ((0, 4096), (4096, 8192), (8192, 8300)):
                operands = [inputs[name][a * r : b * r] for name, r in ROWS]
                cu = torch.tensor([0, b - a], dtype=torch.int32, device="cuda")
                outs.append(gated_delta_product(*operands, cu, 3, initial_state=state, positions=[a], open_piece=piece, batch_invariant=True, **STEP)[0])
            return {"out": torch.cat(outs), "state": state, "open_piece": piece}

        actual = assert_replays(fed, repeats=3)
        expected = run(self.variant, inputs, False, **STEP)
        check_reference(self.variant, inputs, expected, False)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"]}, "spans vs one call")
        slot, chunk = slot_calls(samples, [[8300]], torch.tensor([0], dtype=torch.int32, device="cuda"), 1, long=True)
        start = slot_tables(heads, heads, heads, True).long
        region = chunk[0, start : start + heads * LONG_BYTES].clone().view(torch.float32).view(1, heads, 256, key_dim)
        assert_bitwise({"state": actual["state"], "open_piece": actual["open_piece"]}, {"state": slot["pool"], "open_piece": region}, "carry vs slot")
        assert_golden("gdp-span-h2-fprop", inputs, actual)

    @pytest.mark.L0
    @GOLDEN_HEADS
    def test_call_invariant_train_states_golden(self, heads):
        """``train_states`` (the stateless call from the zero state): ``O`` and the final state are those of the call
        without the buffer; they and the buffer are then looked up."""
        samples = golden_samples((187, 64, 1, 400, 65), heads, zero_state=True)
        inputs = pack(samples)
        operands = [inputs[name] for name, _ in ROWS]
        rows = gated_delta_product_train_state_slots(int(inputs["cu"][-1]), len(samples)) + 2

        def fed(stored=True):
            states = torch.full((rows, *inputs["initial_state"].shape[1:]), -7.25, device="cuda") if stored else None
            with torch.no_grad():
                out, final = gated_delta_product(*operands, inputs["cu"], 3, output_final_state=True, batch_invariant=True, train_states=states, **STEP)
            return {"out": out, "final_state": final, **({"train_states": states} if stored else {})}

        actual = assert_replays(fed, repeats=3)
        expected = fed(stored=False)
        check_reference(self.variant, inputs, expected, False)
        assert_bitwise({name: actual[name] for name in expected}, expected, "with train_states vs without")
        used = sum(-(-sample["q"].shape[0] // 64) for sample in samples)
        assert (actual["train_states"][used:] == -7.25).all(), "rows behind the last sequence's were written"
        series, row = [], 0
        for sample in samples:
            blocks = -(-sample["q"].shape[0] // 64)
            series += [(sample, 64 * j, row + j) for j in range(1, blocks)]
            assert (actual["train_states"][row] == 0).all(), "a sequence's first row is not the zero state"
            row += blocks
        firsts = pack([{name: sample[name][: tokens * r] for name, r in ROWS} for sample, tokens, _ in series])
        with torch.no_grad():
            _, front = gated_delta_product(*(firsts[name] for name, _ in ROWS), firsts["cu"], 3, output_final_state=True, batch_invariant=True, **STEP)
        stored = {"train_states": actual["train_states"][[at for _, _, at in series]]}
        assert_bitwise(stored, {"train_states": front}, "stored rows vs the final states of the calls that end there")
        assert_golden(f"gdp-train-states-h{heads}-fprop", inputs, actual)

    @pytest.mark.L0
    @GOLDEN_HEADS
    def test_block_prefill_golden(self, heads):
        """``GdpBlockFused``, a packed prefill on slots: the torch model of its stages and the stateless call's bytes,
        then the stored bytes of ``out`` and of the state and convolution rows."""
        lengths = [150, 64, 9]
        model, rows = block_model(heads, lengths)
        x = torch.cat(rows)

        def fed():
            for buffer in (model.state, model.open_chunk, model.conv_state):
                buffer.zero_()
            return {"out": model.call(x, lengths, [2, 0, 3], [0, 0, 0]), "state": model.state, "conv_state": model.conv_state}

        actual = assert_replays(fed, repeats=3)
        block_reference(model, rows, actual["out"])
        assert_bitwise({"out": actual["out"]}, {"out": model.stateless(x, lengths)}, "prefill on slots vs stateless call")
        for buffer in (model.state, model.open_chunk, model.conv_state):
            buffer.zero_()
        model.call(torch.cat([rows[0][:100], rows[1], rows[2][:3]]), [100, 64, 3], [2, 0, 3], [0, 0, 0])
        model.call(torch.cat([rows[0][100:], rows[2][3:]]), [50, 6], [2, 3], [100, 3])
        rows_left = {"state": actual["state"], "conv_state": actual["conv_state"]}
        assert_bitwise(rows_left, {"state": model.state, "conv_state": model.conv_state}, "one prefill vs a prefill in two calls")
        assert_golden(f"gdp-block-prefill-h{heads}-fprop", {"x": x, **dict(zip(block.NAMES[2:], model.weights))}, actual)

    @pytest.mark.L0
    @GOLDEN_HEADS
    def test_block_decode_golden(self, heads):
        """``GdpBlockFused``, decode: a prefill to tokens 101, 64 and 3, then six one-token calls.  Every row is the
        stateless call's; ``out`` and the state and convolution rows are then looked up."""
        lengths, starts = [107, 70, 9], [101, 64, 3]
        model, rows = block_model(heads, lengths)
        slots = [2, 0, 3]

        def call_order(source):
            parts = [x[:start] for x, start in zip(source, starts)]
            return torch.cat(parts + [x[start + step : start + step + 1] for step in range(6) for x, start in zip(source, starts)])

        ordered = call_order(rows)

        def fed():
            for buffer in (model.state, model.open_chunk, model.conv_state):
                buffer.zero_()
            outs = [model.call(ordered[: sum(starts)], starts, slots, [0, 0, 0])]
            for step in range(6):
                at = sum(starts) + 3 * step
                outs.append(model.call(ordered[at : at + 3], [1, 1, 1], slots, [start + step for start in starts]))
            return {"out": torch.cat(outs), "state": model.state, "conv_state": model.conv_state}

        actual = assert_replays(fed, repeats=3)
        whole = model.stateless(torch.cat(rows), lengths)
        block_reference(model, rows, whole)
        assert_bitwise({"out": actual["out"]}, {"out": call_order(whole.split(lengths))}, "prefill and decode on slots vs stateless call")
        for buffer in (model.state, model.open_chunk, model.conv_state):
            buffer.zero_()
        model.call(torch.cat(rows), lengths, slots, [0, 0, 0])
        rows_left = {"state": actual["state"], "conv_state": actual["conv_state"]}
        assert_bitwise(rows_left, {"state": model.state, "conv_state": model.conv_state}, "prefill and decode vs one prefill of the slots")
        assert_golden(f"gdp-block-decode-h{heads}-fprop", {"x": ordered, **dict(zip(block.NAMES[2:], model.weights))}, actual)
