# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from cudnn.linear_attention.ops import gated_delta_product, gated_delta_product_open_chunk_size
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
