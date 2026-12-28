# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from cudnn.linear_attention.ops import gated_delta_product, gated_delta_product_open_chunk_size, gated_delta_product_window_limit
from determinism_utils import assert_bitwise, assert_replays
from linear_attention.determinism import LinearAttentionDeterminism, check_partitions, check_reference, pack, run, sequences

# call_invariant: forward only (its backward is declined), K = 128, V = 64, three steps, served by gdp_step_frost
STEP = dict(call_invariant=True, plan_name="gdp_step_frost")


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
        fed in three packed calls that leave them inside chunks and blocks return, in four executions from fresh slots,
        the bytes of the one ``call_invariant`` call over the batch."""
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
            for upto in ([21, 17, 1, 100, 0], [64, 17, 2, 129, 22], lengths):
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

    def window_calls(self, lengths, starts, long_sequences):
        """Sequences of ``lengths`` tokens prefilled to ``starts`` and decoded in windows of five drafts, of which the
        next call keeps one, three or all tokens (a dropped draft is another token's rows): the kept rows of four
        executions from fresh slots against the one ``call_invariant`` call over the batch."""
        samples = sequences(self.variant, lengths, key_dim=128)
        lengths = [sample["q"].shape[0] for sample in samples]
        n = samples[0]["k"].shape[0] // lengths[0]
        size = gated_delta_product_open_chunk_size(samples[0]["q"].shape[1], long_sequences=long_sequences)
        indices = torch.tensor([2, 0, 3], dtype=torch.int32, device="cuda")
        names = (("q", 1), ("k", n), ("v", n), ("g", 1), ("beta", n))

        def fed():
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
            fed_rows = {"out": torch.cat([part for parts in outs for part in parts]), "pool": pool, "open_chunk": chunk[:, :16]}
            if long_sequences:  # the heads' long regions lie behind the rows of the default size
                fed_rows["long"] = chunk[indices.long(), gated_delta_product_open_chunk_size(samples[0]["q"].shape[1]) :]
            return fed_rows

        actual = assert_replays(fed, repeats=4)
        expected = run(self.variant, pack(samples), False, **STEP)
        assert_bitwise({"out": actual["out"]}, {"out": expected["out"]}, "kept window rows vs one call")

    @pytest.mark.L0
    def test_call_invariant_window_calls(self):
        """Window calls on ``open_chunk`` slots (``num_accepted_tokens``; BF16, fprop): three sequences prefilled to
        tokens 21, 43 and 63 and decoded in windows of five drafts, of which the next call keeps one, three or all
        tokens (a dropped draft is another token's rows), return for the kept tokens, in four executions from fresh
        slots, the bytes of the one ``call_invariant`` call over the batch."""
        self.window_calls((90, 110, 130), (21, 43, 63), False)

    @pytest.mark.L0
    def test_call_invariant_window_calls_past_token_8192(self):
        """The same window calls on ``open_chunk`` rows of the long size, across token 8192 and the block close behind
        it: three sequences prefilled to tokens 8170, 8191 and 8255 return for the kept tokens, in four executions
        from fresh slots, the bytes of the one ``call_invariant`` call over the batch."""
        self.window_calls((8260, 8300, 8330), (8170, 8191, 8255), True)
