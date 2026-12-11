# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from determinism_utils import assert_bitwise
from linear_attention.test_la import EXPANDED_LEAVES
from linear_attention.determinism import LinearAttentionDeterminism, check_partitions, check_reference, pack, run, sequences, split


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
    @pytest.mark.parametrize("prompt_length", [None, 187, 192], ids=["packed-vs-solo", "prefill187-decode6", "prefill192-decode6"])
    def test_forward_invariance_open_chunk(self, prompt_length):
        """Changing peers, or resuming from a slot, must preserve every output and state bit.  The slot holds the fp32 state
        at the last 64-token boundary and the rows of the chunk that is still open; a resumed call runs the open chunk
        from that state, so its arithmetic is the whole-sequence run's."""
        chunk = 64
        target, peer = sequences("gdp", (198, 17), heads=12, key_dim=128, value_dim=64, num_householder=3)
        for sample in (target, peer):
            sample["g"] = sample["g"].exp()

        def forward(samples):
            return run("gdp", pack(samples), False, gate_domain="linear", use_qk_l2norm_in_kernel=True)

        whole = forward([target])
        if prompt_length is None:
            packed = [peer, target]
            assert_bitwise(split("gdp", forward(packed), packed)[1], whole, "target packed after peer")
            return

        def segment(start, stop, state):
            part = {"initial_state": state}
            for name in ("q", "k", "v", "g", "beta"):
                stride = 3 if name in EXPANDED_LEAVES else 1
                part[name] = target[name][start * stride : stop * stride]
            return forward([part])

        initial = target["initial_state"]
        boundary, state, outs = prompt_length // chunk * chunk, initial, []
        if boundary:
            closed = segment(0, boundary, initial)
            state = closed["final_state"]
            outs.append(closed["out"])
        if boundary < prompt_length:
            outs.append(segment(boundary, prompt_length, state)["out"])
        assert_bitwise({"out": torch.cat(outs)}, {"out": whole["out"][:prompt_length]}, "prefill")
        for token in range(prompt_length, prompt_length + 6):
            resumed = segment(boundary, token + 1, state)
            prefix = segment(0, token + 1, initial)
            actual = {"out": resumed["out"][-1:], "final_state": resumed["final_state"]}
            expected = {"out": whole["out"][token : token + 1], "final_state": prefix["final_state"]}
            assert_bitwise(actual, expected, f"prompt {prompt_length}, token {token + 1}")
            if (token + 1) % chunk == 0:
                boundary, state = token + 1, resumed["final_state"]
