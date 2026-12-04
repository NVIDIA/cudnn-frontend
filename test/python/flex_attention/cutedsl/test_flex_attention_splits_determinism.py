# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay, batch composition, and independent references for partitioned logits."""

import pytest
import torch

from cudnn.flex_attention import create_mask_plan, flex_attn_func
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("single_cut", [True, False], ids=["single", "multiple"])
def test_split_max_logit_determinism(dtype, single_cut):
    if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3)):
        pytest.skip("Flex Attention requires SM90, SM100 or SM103")
    torch.manual_seed(1701)
    q, k, v = [torch.randn((2, n, 2, 64), dtype=dtype, device="cuda") for n in (133, 259, 259)]
    dout = torch.randn_like(q)
    dlse = torch.randn((2, 2, 133), device=q.device)
    qcut = torch.tensor([[37], [101]], dtype=torch.int32, device=q.device)
    kcuts = torch.tensor([[31, 131], [79, 128]], dtype=torch.int32, device=q.device)
    if single_cut:
        kcuts = kcuts[:, :1].contiguous()
    allowed = {"maxima": -torch.inf}

    def run(ids):
        x, y, z = [t[ids].detach().requires_grad_() for t in (q, k, v)]
        ends = torch.full((1, 1, len(ids) * q.shape[1]), 257, dtype=torch.int32, device=q.device)
        plan = create_mask_plan(ends, x, y, z, pack_gqa=False)
        out, lse, maxima = flex_attn_func(
            x, y, z, mask_plan=plan, deterministic=True, return_lse=True, return_max_logit=True, max_logit_splits=(qcut[ids], kcuts[ids])
        )
        grads = torch.autograd.grad((out, lse), (x, y, z), (dout[ids], dlse[ids]))
        return dict(out=out, lse=lse, maxima=maxima, dq=grads[0], dk=grads[1], dv=grads[2])

    expected = assert_replays(lambda: run([0, 1]), allowed_inf=allowed)
    single = [snapshot(run([i]), allowed_inf=allowed) for i in range(2)]
    merged = {name: torch.maximum(single[0][name], single[1][name]) if name == "maxima" else torch.cat([x[name] for x in single]) for name in expected}
    assert_bitwise(merged, expected, "split batch")
    reordered = run([1, 0])
    assert_bitwise({name: x if name == "maxima" else x.flip([0]) for name, x in reordered.items()}, expected, "reordered batch")

    # Fill multiple scheduling waves with identical copies of the same two samples.
    ids = [0, 1] * 64
    duplicated = run(ids)
    repeated = {name: value if name == "maxima" else value[ids] for name, value in expected.items()}
    assert_bitwise(duplicated, repeated, "duplicated batch")

    # Check all results against dense attention on the same visible keys.
    x, y, z = [t.double().requires_grad_() for t in (q, k, v)]
    scores = torch.einsum("bqhd,bkhd->bhqk", x, y) / 8
    visible_scores = scores[..., :257]
    out_ref = torch.einsum("bhqk,bkhd->bqhd", visible_scores.softmax(-1), z[:, :257])
    lse_ref = visible_scores.logsumexp(-1)
    gradients = torch.autograd.grad((out_ref, lse_ref), (x, y, z), (dout.double(), dlse.double()))
    for name, reference in zip(("out", "lse", "dq", "dk", "dv"), (out_ref, lse_ref, *gradients)):
        torch.testing.assert_close(expected[name].float(), reference.float(), atol=5e-2, rtol=5e-2)
    for b in range(2):
        qs, ks = [0, *qcut[b].tolist(), 133], [0, *kcuts[b].tolist(), 257]
        reference = torch.stack([scores[b, :, i:j, m:n].amax((1, 2)) for i, j in zip(qs, qs[1:]) for m, n in zip(ks, ks[1:])]).reshape(
            2, kcuts.shape[-1] + 1, 2
        )
        torch.testing.assert_close(single[b]["maxima"], reference.float(), atol=1e-4, rtol=1e-4)

    inputs = dict(q=q, k=k, v=v, dout=dout, dlse=dlse, qcut=qcut, kcuts=kcuts)
    mode = "single" if single_cut else "multiple"
    assert_golden(f"flex_max_logit_{mode}_{dtype}", inputs, expected, allowed_inf=allowed)
