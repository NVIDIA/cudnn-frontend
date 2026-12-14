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
def test_chunk_inverse_dense_shared_key(dtype):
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
        k = torch.randn(length, heads // 2, 128, device=device, generator=rng)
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
    k = k.repeat_interleave(2, dim=1).transpose(0, 1)
    prefix = gate.transpose(0, 1).cumsum(-1)
    lower = torch.tril((k @ k.transpose(-1, -2)) * (prefix[:, :, None] - prefix[:, None, :]).exp() * beta.T[:, :, None], diagonal=-1)
    eye = torch.eye(block, dtype=torch.float64).expand_as(lower)
    reference = torch.linalg.solve_triangular(eye + lower, eye, upper=False, unitriangular=True) * beta.T[:, None, :]
    torch.testing.assert_close(dense["tinv"][0].cpu().double(), reference, atol=0.002, rtol=0.02)
