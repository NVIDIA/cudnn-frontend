# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from linear_attention.determinism import LinearAttentionDeterminism


class TestGDN(LinearAttentionDeterminism):
    variant = "gdn"


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize(
    "dtype,offset_dtype,tokens,seeded",
    [(torch.bfloat16, torch.int32, 4096, False), (torch.float16, torch.int64, 4097, True)],
    ids=("bf16", "seeded-fp16"),
)
def test_one_wave_summary_offset_rebind(dtype, offset_dtype, tokens, seeded, monkeypatch):
    from cudnn.linear_attention.frost.kernel import gdn_chain_forward_f16 as chain
    from cudnn.linear_attention.ops import gdn
    from linear_attention.test_la import frost_la_unavailable

    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    if torch.cuda.get_device_capability() != (10, 0) or torch.cuda.get_device_properties().multi_processor_count < 96:
        pytest.skip("GDN summary requires a 96-CTA SM100 wave")

    heads, width = 16, 128
    rng = torch.Generator(device="cuda").manual_seed(40229)
    k = torch.randn((tokens, heads // 4, width), device="cuda", dtype=dtype, generator=rng) / 8
    v = torch.randn((tokens, heads, width), device="cuda", dtype=dtype, generator=rng) / 8
    gate = -torch.rand((tokens, heads), device="cuda", dtype=torch.float32, generator=rng) / 8
    beta = torch.rand((tokens, heads), device="cuda", dtype=torch.float32, generator=rng) / 4 + 0.125
    seed = torch.randn((1, heads, width, width), device="cuda", dtype=torch.float32, generator=rng) / 16 if seeded else None
    cu = torch.tensor((0, tokens), dtype=offset_dtype, device="cuda")

    def run():
        state, transition = gdn.gated_delta_net_summary(k, v, gate, beta, cu, initial_state=seed, use_qk_l2norm_in_kernel=True, plan_name="gdn_summary_frost")
        return {"state": state, "transition": transition}

    decisions = []
    device_capability = chain.compute_capability

    def capability(device):
        arch = device_capability(device)
        decisions.append(arch)
        return arch

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream), monkeypatch.context() as direct:
            direct.setattr(gdn, "summary_cache", {})
            direct.setattr(chain, "compute_capability", capability)
            run()
            with torch.cuda.graph(graph, stream=stream):
                captured = run()
        assert decisions and all(arch == (10, 0) for arch in decisions), "the one-wave summary dispatch was not reached"

        with torch.cuda.stream(stream), monkeypatch.context() as fallback:
            fallback.setattr(gdn, "summary_cache", {})
            fallback.setattr(chain, "compute_capability", lambda device: (10, 3))
            for start, end in ((0, tokens), (73, 106), (73, 73), (73, tokens - 59), (0, tokens)):
                cu.copy_(torch.tensor((start, end), dtype=cu.dtype, device=cu.device))
                expected = snapshot(run())
                for _ in range(2):
                    for output in captured.values():
                        output.fill_(float("nan"))
                    graph.replay()
                    assert_bitwise(captured, expected, f"GDN summary extent [{start}, {end})")
    finally:
        stream.synchronize()
        graph.reset()


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_state_chain_mixes_zero_and_live_transitions():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from cudnn.linear_attention.frost.common.piece_chain import CHAIN_M_BUFFERS, launch_state_chain
    from linear_attention.test_la import frost_la_unavailable
    from warm_stress import StressCase, assert_warm_stress

    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)

    batch, pieces, heads, width, rows = 8, 6, 8, 64, 8
    shape = (batch, pieces, heads, width, width)
    updates = (torch.arange(torch.Size(shape).numel(), device="cuda", dtype=torch.int32).reshape(shape) % 17 - 8).float() / 16
    updates[..., 0, 0] = -0.0
    scales = torch.tensor([0.0, 0.0, 0.5, 0.0, 0.25, 0.0], device="cuda")
    diagonal = scales[None, :, None, None].expand(batch, pieces, heads, width).clone()
    diagonal[:, 4, :, 0] = 0.0
    transitions = torch.diag_embed(diagonal)
    transitions[:, 1].fill_(-0.0)
    transitions[:, 0].fill_(float("nan"))
    transitions[:, -1].fill_(float("nan"))
    entries = torch.empty_like(updates)
    reference = torch.empty_like(entries)
    state = torch.zeros_like(updates[:, 0])
    for piece in range(pieces):
        reference[:, piece].copy_(state)
        state = updates[:, piece] + (state * diagonal[:, piece, :, None, :] + 0.0)
    starts = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * (pieces * heads)

    @cute.jit
    def host(h: cute.Tensor, m: cute.Tensor, x: cute.Tensor, main_rows: cute.Tensor, stream: cuda.CUstream):
        launch_state_chain(
            cutlass.Int32(heads),
            width,
            width,
            rows,
            cutlass.Int32(pieces),
            False,
            False,
            False,
            False,
            False,
            True,
            cutlass.Int32(batch),
            h,
            m,
            x,
            None,
            None,
            None,
            main_rows,
            None,
            None,
            stream,
            skip_zero_transition=True,
        )

    buffers = (updates.flatten(0, 1), transitions.flatten(0, 1), entries.flatten(0, 1), starts)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    launch = cute.compile(host, *(from_dlpack(tensor, assumed_align=16) for tensor in buffers), stream, options="--enable-tvm-ffi --opt-level 2")
    assert_warm_stress(
        StressCase(
            name="GDN state chain with zero and live transitions",
            launch=lambda: launch(*buffers, stream),
            outputs={"entries": entries},
            reference={"entries": reference},
            thread_blocks=batch * heads * (width // rows),
            refills_per_launch=pieces - 2 - CHAIN_M_BUFFERS,
        )
    )


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=("bf16", "fp16"))
@pytest.mark.parametrize("heads_per_key", [2, 4])
@pytest.mark.parametrize("key_width", [64, 128], ids=("d64", "d128"))
def test_chunk_inverse_dense_shared_key(dtype, heads_per_key, key_width):
    from cudnn.frost.device import current_device
    from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
    from cudnn.linear_attention.frost.kernel import gdn_tinv_f16 as kernel

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("FROST chunk inverse requires SM100, SM103, or SM107")
    device = current_device()
    rng = torch.Generator(device=device).manual_seed(887)
    block = kernel.CFG.B_T
    heads = 16

    def operands(length):
        k = torch.randn(length, heads // heads_per_key, key_width, device=device, generator=rng)
        k = torch.nn.functional.normalize(k, dim=-1).to(dtype)
        gate = -0.01 - 0.15 * torch.rand(length, heads, device=device, generator=rng)
        beta = 0.1 + 0.3 * torch.rand(length, heads, device=device, generator=rng)
        return k, gate, beta

    def execute(inputs, lengths, *, dense=False):
        k, gate, beta = inputs
        offsets = torch.tensor([0, *lengths], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
        rows = kernel.tinv_rows(k.shape[0], len(lengths))
        tinv = torch.full((rows, heads, block, block), -7, dtype=dtype, device=device)
        table = torch.full((rows, 4), -1, dtype=torch.int32, device=device)
        count = torch.full((1,), -1, dtype=torch.int32, device=device)
        workspace = torch.empty(tensormap_workspace_bytes(kernel, len(lengths), 1) // 8, dtype=torch.int64, device=device)
        kernel.chunk_gdn_tinv(
            k,
            gate,
            beta,
            offsets,
            tinv,
            log_gate=True,
            workspace=workspace,
            row_table=table,
            row_count=count,
            device=device,
            stream=torch.cuda.current_stream(device).cuda_stream,
            dense_full_sequence=dense,
        )
        return {"tinv": tinv, "table": table, "count": count}

    inputs = operands(4 * block)
    before = snapshot(dict(zip(("k", "gate", "beta"), inputs)))
    dense = assert_replays(lambda: execute(inputs, [4 * block], dense=True))
    generic = execute(inputs, [4 * block])
    assert_bitwise({"tinv": dense["tinv"]}, {"tinv": generic["tinv"]}, "full sequence")
    assert (generic["count"] == 4).all()
    assert (dense["count"] == -1).all() and (dense["table"] == -1).all()
    assert (dense["tinv"][-1] == -7).all()

    # A partial neighboring chunk uses the metadata path. Keep the selected
    # sequence's inputs identical and compare all of its factor tile bytes.
    neighbor = operands(block - 5)
    packed = tuple(torch.cat((left, right)) for left, right in zip(neighbor, inputs))
    packed_tinv = execute(packed, [block - 5, 4 * block])["tinv"]
    assert_bitwise({"tinv": dense["tinv"][:4]}, {"tinv": packed_tinv[1:5]}, "packed neighbor")
    reordered = tuple(torch.cat((left, right)) for left, right in zip(inputs, neighbor))
    reordered_tinv = execute(reordered, [4 * block, block - 5])["tinv"]
    assert_bitwise({"tinv": dense["tinv"][:4]}, {"tinv": reordered_tinv[:4]}, "reordered neighbor")
    assert_bitwise(dict(zip(("k", "gate", "beta"), inputs)), before, "unchanged inputs")

    # Solve the triangular systems in FP64, independently of the CuTe inverse.
    k, gate, beta = (t[:block].cpu().double() for t in inputs)
    k = k.repeat_interleave(heads_per_key, dim=1).transpose(0, 1)
    prefix = gate.transpose(0, 1).cumsum(-1)
    lower = torch.tril((k @ k.transpose(-1, -2)) * (prefix[:, :, None] - prefix[:, None, :]).exp() * beta.T[:, :, None], diagonal=-1)
    eye = torch.eye(block, dtype=torch.float64).expand_as(lower)
    reference = torch.linalg.solve_triangular(eye + lower, eye, upper=False, unitriangular=True) * beta.T[:, None, :]
    torch.testing.assert_close(dense["tinv"][0].cpu().double(), reference, atol=0.002, rtol=0.02)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=("bf16", "fp16"))
def test_prepared_summary_packed_transition_replay(dtype):
    from cudnn.frost.device import current_device, multiprocessor_count
    from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
    from cudnn.linear_attention.frost.common.piece_chain import chain_rows_per_cta, piece_table_layout
    from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS
    from cudnn.linear_attention.frost.kernel import gdn_chain_forward_f16, gdn_summary_f16

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("FROST prepared summary requires SM100, SM103, or SM107")
    device = current_device()
    b_t = gdn_summary_f16.CFG.B_T
    length, heads, width, pieces = 8 * b_t, 4, 128, 4
    rng = torch.Generator().manual_seed(670887)
    k = (torch.randn(length, heads // 2, width, generator=rng) * 0.09).to(dtype)
    v = (torch.randn(length, heads, width, generator=rng) * 0.2).to(dtype)
    gate = -0.001 - 0.002 * torch.rand(length, heads, generator=rng)
    # The tail transitions stay nonzero so the fold must consume each piece.
    inverse = torch.full((length // b_t + 1, heads, b_t, b_t), float("nan"), dtype=dtype)
    inverse[:-1] = torch.eye(b_t, dtype=dtype) * 0.125

    keys = k.double().repeat_interleave(2, dim=1)
    values = v.double()
    carry = torch.zeros((heads, width, width), dtype=torch.float64)
    for chunk, start in enumerate(range(0, length, b_t)):
        sample = slice(start, start + b_t)
        kc = keys[sample].transpose(0, 1)
        vc = values[sample].transpose(0, 1)
        prefix = gate[sample].T.double().cumsum(-1)
        residual = vc - (kc @ carry.transpose(-1, -2)) * prefix.exp().unsqueeze(-1)
        update = inverse[chunk].double() @ residual
        tail = (prefix[:, -1:] - prefix).exp().unsqueeze(-1)
        carry = carry * prefix[:, -1:].exp().unsqueeze(-1) + update.transpose(-1, -2) @ (tail * kc)

    operands = {"k": k.to(device), "v": v.to(device), "gate": gate.to(device), "tinv": inverse.to(device)}
    before = {name: value.clone() for name, value in operands.items()}
    sms = multiprocessor_count(device)
    layout = piece_table_layout(1, pieces, heads)

    def frame():
        def empty(shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device=device)

        scheduler = empty((6,))
        return dict(
            **operands,
            beta=operands["gate"],
            a_log=None,
            dt_bias=None,
            cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device=device),
            cu_pieces=empty((pieces + 1,)),
            main_rows=empty((2,)),
            summary_rows=empty((2,)),
            main_count=empty((1,)),
            summary_count=empty((1,)),
            work_items=empty((layout.item_rows, WORK_ITEM_FIELDS)),
            scheduler_all=scheduler,
            scheduler_summary=scheduler[:2],
            tinv_words=None,
            tinv_rows=None,
            tinv_row_count=None,
            summary_words=empty((tensormap_workspace_bytes(gdn_summary_f16, pieces) // 8,), torch.int64),
            state_h=empty((pieces, heads, width, width), torch.float32),
            state_m=empty((pieces, heads, width, width), torch.float32),
            seed=None,
            final_state=empty((1, heads, width, width), torch.float32),
            transition=None,
            pieces=pieces,
            heads_out=heads,
            num_seqs=1,
        )

    frames = [frame(), frame()]
    current = torch.cuda.current_stream(device)
    compiled = gdn_chain_forward_f16.build_chain_summary(
        **frames[0],
        unit_chunks=1,
        b_t=b_t,
        expand_num=1,
        length_rule=False,
        log_gate=True,
        safe_gate=False,
        use_beta_sigmoid=False,
        allow_neg_eigval=False,
        chain_rows=chain_rows_per_cta(width, width, 1, heads, sms),
        device=device,
        num_sm=sms,
        stream=current.cuda_stream,
        tail=True,
        prepared_tensor_fold=True,
    )
    streams = [torch.cuda.Stream(device=device) for _ in frames]
    graphs = []
    for buffers, stream in zip(frames, streams):
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            gdn_chain_forward_f16.run_chain_summary(compiled, **buffers, stream=stream.cuda_stream)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            buffers["final_state"].fill_(float("nan"))
            buffers["state_m"].fill_(float("nan"))
            gdn_chain_forward_f16.run_chain_summary(compiled, **buffers, stream=stream.cuda_stream)
        graphs.append(graph)

    reference = None
    for _ in range(4):
        for graph, stream in zip(graphs, streams):
            with torch.cuda.stream(stream):
                graph.replay()
        torch.cuda.synchronize(device)
        for buffers in frames:
            output = {"state": buffers["final_state"]}
            if reference is None:
                torch.testing.assert_close(output["state"][0].cpu().double(), carry, atol=0.003, rtol=0.02)
                reference = snapshot(output)
            assert_bitwise(output, reference, "prepared summary replay")
    assert_bitwise(operands, before, "prepared input bytes")
