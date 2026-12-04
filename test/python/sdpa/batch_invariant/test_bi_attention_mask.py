# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The explicit-key-set class (custom masks on the prefill operations): a row sees its own mask row ANDed with the window;
its bits depend on that row, its head and its request's keys alone. Paged and ragged agree, the packed and the boolean mask
are one input, a row without a visible key is zeros with an LSE of ``-inf``, and the outputs match an fp32 reference."""

from typing import List

import pytest
import torch


from attention_problem import Problem, assert_close_to_reference, assert_same_bits, reference, run_prefill_paged, run_prefill_ragged

pytestmark = pytest.mark.L0


def _masks(pr: Problem, seed: int) -> List[torch.Tensor]:
    """Random per-request masks with a band of visible keys, a fully masked row and an all-visible row where there is room."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for ql, kl in zip(pr.q_lens, pr.kv_lens):
        m = torch.rand(ql, kl, generator=g) < 0.4
        if ql > 1:
            m[0] = False  # a row without a visible key
            m[-1] = True
        out.append(m)
    return out


def _packed(masks: List[torch.Tensor]) -> torch.Tensor:
    """Every request's mask bits little-endian from a byte boundary."""
    parts = []
    for m in masks:
        flat = m.reshape(-1).to(torch.uint8)
        pad = (-flat.numel()) % 8
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)]).view(-1, 8)
        parts.append((flat << torch.arange(8, dtype=torch.uint8)).sum(-1).to(torch.uint8))
    return torch.cat(parts)


def test_custom_mask_matches_the_reference_and_agrees(bi_device):
    pr = Problem([5, 1, 40, 3], [700, 9, 40, 1200], seed=53)
    masks = _masks(pr, 1)
    flat = torch.cat([m.reshape(-1) for m in masks]).to(bi_device)
    res = run_prefill_paged(pr, plan_kw=dict(custom_mask=flat), return_lse=True, lse_base="ln")
    ref_out, ref_lse = reference(pr, masks=masks)
    assert_close_to_reference(res["out"], ref_out, "custom mask", pr)
    finite = torch.isfinite(ref_lse)
    torch.testing.assert_close(res["lse"][finite], ref_lse[finite], atol=1e-3, rtol=1e-4)
    assert torch.isneginf(res["lse"][~finite]).all()
    assert torch.count_nonzero(res["out"][pr.rows_of(0)][0]) == 0, "a row without a visible key is +0"
    assert_same_bits(run_prefill_ragged(pr, plan_kw=dict(custom_mask=flat))["out"], res["out"], "ragged custom mask")
    assert_same_bits(run_prefill_paged(pr, plan_kw=dict(packed_custom_mask=_packed(masks)))["out"], res["out"], "packed mask")
    # the same rows in another batch
    sub = pr.subset([3, 0])
    sub_flat = torch.cat([masks[3].reshape(-1), masks[0].reshape(-1)])
    got = run_prefill_paged(sub, plan_kw=dict(custom_mask=sub_flat))["out"]
    assert_same_bits(got[sub.rows_of(0)], res["out"][pr.rows_of(3)], "request 3 in another batch")
    assert_same_bits(got[sub.rows_of(1)], res["out"][pr.rows_of(0)], "request 0 in another batch")


def test_custom_mask_with_window_and_the_causal_mask(bi_device):
    pr = Problem([30, 7], [500, 7], seed=59)
    causal = [torch.ones(ql, kl, dtype=torch.bool).tril(kl - ql) for ql, kl in zip(pr.q_lens, pr.kv_lens)]
    flat = torch.cat([m.reshape(-1) for m in causal])
    windowed = run_prefill_paged(pr, plan_kw=dict(custom_mask=flat, window_left=48))
    ref_out, _ = reference(pr, masks=causal, window_left=48)
    assert_close_to_reference(windowed["out"], ref_out, "causal mask with a window", pr)
    # the explicit key set of the causal rows is a different class than the causal class; both are near the reference
    assert_close_to_reference(run_prefill_paged(pr, plan_kw=dict(window_left=48))["out"], ref_out, "causal class", pr)
