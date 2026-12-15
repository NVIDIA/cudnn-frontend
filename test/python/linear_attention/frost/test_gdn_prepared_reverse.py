# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

import pytest
import torch


def reverse_reference(q, k, do, gate, inverse, block, scale):
    width = k.shape[-1]
    repeat = do.shape[1] // k.shape[1]
    keys = k.double().repeat_interleave(repeat, dim=1)
    queries = q.double().repeat_interleave(repeat, dim=1)
    gradients = do.double()
    state = torch.zeros((do.shape[1], width, width), dtype=torch.float64)
    for chunk in range(len(q) // block - 1, -1, -1):
        tile = slice(chunk * block, (chunk + 1) * block)
        kc, qc, dc = (tensor[tile].transpose(0, 1) for tensor in (keys, queries, gradients))
        log = gate[tile].T.double().cumsum(-1)
        decay = log.exp().unsqueeze(-1)
        tail = (log[:, -1:] - log).exp().unsqueeze(-1)
        pair = torch.tril((log.unsqueeze(-1) - log.unsqueeze(-2)).exp())
        attention = (qc @ kc.transpose(-1, -2)) * pair * scale
        rhs = tail * (kc @ state.transpose(-1, -2)) + attention.transpose(-1, -2) @ dc
        adjoint = inverse[chunk].double().transpose(-1, -2) @ rhs
        state = decay[:, -1:] * state + (decay * dc * scale).transpose(-1, -2) @ qc - (decay * adjoint).transpose(-1, -2) @ kc
    return state


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("dtype,padded", [(torch.bfloat16, False), (torch.float16, False), (torch.bfloat16, True)], ids=("bf16", "fp16", "bf16_padded"))
def test_prepared_reverse_observes_bound_payload(dtype, padded):
    from cudnn.frost.device import current_device, multiprocessor_count
    from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
    from cudnn.linear_attention.frost.common.piece_chain import chain_rows_per_cta, piece_table_layout
    from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS
    from cudnn.linear_attention.frost.kernel import gdn_bprop_summary_f16 as bprop
    from cudnn.linear_attention.frost.kernel import gdn_chain_backward_f16 as chain
    from cudnn.linear_attention.frost.kernel import gdn_recompute_f16 as recompute

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("The prepared GDN backward summary requires SM100, SM103, or SM107")
    device = current_device()
    sms = multiprocessor_count(device)
    block = bprop.CFG.B_T
    chunks, pieces, heads, width = 8, 4, 4, 128
    length = chunks * block
    scale = width**-0.5
    geometry = piece_table_layout(1, pieces, heads)
    rng = torch.Generator().manual_seed(773821)

    def empty(shape, dtype=torch.int32):
        return torch.empty(shape, device=device, dtype=dtype)

    q = (torch.randn(length, heads // 2, width, generator=rng) * 0.09).to(dtype)
    k = (torch.randn(length, heads // 2, width, generator=rng) * 0.09).to(dtype)
    do = (torch.randn(length, heads, width, generator=rng) * 0.2).to(dtype)
    gate = -0.001 - 0.002 * torch.rand(length, heads, generator=rng)
    inverse = torch.full((chunks + 1, heads, block, block), float("nan"), dtype=dtype)
    inverse[:-1] = torch.eye(block, dtype=dtype) * 0.125
    scheduler = empty((6,))
    if padded:
        transition_storage = empty((pieces, heads + 1, width + 1, width + 8), torch.bfloat16).fill_(31)
        state_m = transition_storage[:, :heads, :width, :width]
    else:
        state_m = empty((pieces, heads, width, width), torch.bfloat16)
    buffers = dict(
        q=q.to(device),
        k=k.to(device),
        do=do.to(device),
        gate=gate.to(device),
        a_log=None,
        dt_bias=None,
        cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device=device),
        cu_pieces=empty((pieces + 1,)),
        main_rows=empty((2,)),
        summary_rows=empty((2,)),
        main_count=empty((1,)),
        summary_count=empty((1,)),
        work_items=empty((geometry.item_rows, WORK_ITEM_FIELDS)),
        scheduler_all=scheduler,
        scheduler_m=scheduler[2:4],
        scheduler_summary=scheduler[:2],
        tinv_words=None,
        tinv_rows=None,
        tinv_row_count=None,
        tinv=inverse.to(device),
        recompute_m_words=empty((tensormap_workspace_bytes(recompute, pieces) // 8,), torch.int64),
        bprop_summary_words=empty((tensormap_workspace_bytes(bprop, pieces) // 8,), torch.int64),
        state_m=state_m,
        state_g=empty((pieces, heads, width, width), torch.float32),
        dstate_in=None,
        dstate0=empty((1, heads, width, width), torch.float32),
        transition=None,
        pieces=pieces,
        heads_out=heads,
        num_seqs=1,
        scale=scale,
    )
    buffers["beta"] = buffers["gate"]
    stream = torch.cuda.current_stream(device)
    config = dict(
        **buffers,
        unit_chunks=chunks // pieces,
        b_t=block,
        expand_num=1,
        length_rule=False,
        log_gate=True,
        safe_gate=False,
        use_beta_sigmoid=False,
        allow_neg_eigval=False,
        chain_rows=chain_rows_per_cta(width, width, 1, heads, sms),
        device=device,
        num_sm=sms,
        stream=stream.cuda_stream,
        tail=True,
    )
    prepare = chain.build_chain_summary_backward(**config, metadata_mode=chain.METADATA_PREPARE)
    replay = chain.build_chain_summary_backward(**config, metadata_mode=chain.METADATA_REPLAY)
    chain.run_chain_summary_backward(prepare, **buffers, stream=stream.cuda_stream)
    chain.run_chain_summary_backward(replay, **buffers, stream=stream.cuda_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        buffers["dstate0"].fill_(float("nan"))
        chain.run_chain_summary_backward(replay, **buffers, stream=torch.cuda.current_stream(device).cuda_stream)
    first = None
    for gradient_scale, factor_scale in ((1, 1), (-0.25, 1), (1, 2), (1, 1)):
        supplied = do * gradient_scale
        factors = inverse * factor_scale
        buffers["do"].copy_(supplied)
        buffers["tinv"].copy_(factors)
        graph.replay()
        obtained = buffers["dstate0"][0].cpu()
        expected = reverse_reference(q, k, supplied, gate, factors, block, scale)
        torch.testing.assert_close(obtained.double(), expected, atol=0.003, rtol=0.02)
        if first is None:
            first = obtained
        elif (gradient_scale, factor_scale) == (1, 1):
            assert torch.equal(obtained.view(torch.int32), first.view(torch.int32))
    if padded:
        assert (transition_storage[:, heads:] == 31).all()
        assert (transition_storage[:, :, width:] == 31).all()
        assert (transition_storage[:, :, :, width:] == 31).all()
