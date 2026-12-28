# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BF16 MegaMoE shares forward arithmetic between rollout and training. The factory has no backward entry."""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays


def _reference(x, indices, scores, w1, w2):
    # Each FC2 contribution is rounded to BF16 before the ordered FP32 slot reduction.
    terms = torch.zeros((*indices.shape, x.shape[1]), device=x.device)
    saved = {}
    for expert in range(len(w1)):
        rows, slots = (indices == expert).nonzero(as_tuple=True)
        routed = x[rows]
        c = routed.float() @ w1[expert].float()
        gate, up = c.reshape(len(rows), -1, 2, 16).unbind(2)
        gated = (torch.nn.functional.silu(gate) * up).flatten(1) * scores[rows, slots, None]
        terms[rows, slots] = (gated.bfloat16().float() @ w2[expert].float()).bfloat16().float()
        saved[f"x{expert}"] = routed
        saved[f"c{expert}"] = c.bfloat16()
    result = torch.zeros_like(x, dtype=torch.float32)
    for term in terms.unbind(1):
        result += term
    return result.bfloat16(), saved


def _prepare(w1, w2, topk, capacity, *, training):
    from cuda.bindings.driver import CUstream
    from cutlass.utils import HardwareInfo

    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl

    require_megamoe_cutedsl()

    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ImplDesc, ProblemDesc
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.batch_invariant import BatchInvariantMegaMoE
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost

    device = w1.device
    clusters = HardwareInfo(device_id=device.index).get_max_active_clusters(2)
    impl = ImplDesc(dict(launch_cluster_count=int(clusters)))
    experts, hidden, gateup = w1.shape
    problem = ProblemDesc(
        dict(
            batch_invariant=True,
            quant_kind="bf16",
            expert_count=experts,
            intermediate_gateup_size=gateup,
            hidden_size=hidden,
            world_size=1,
            topk=topk,
            max_tokens_per_rank=capacity,
        )
    )
    kernel = BatchInvariantMegaMoE(problem, impl, is_inference=not training)
    assert kernel.generate_c == kernel.external_dispatch_pool == training
    compiled = kernel.aot_compile()
    local, shared = (torch.empty(size, dtype=torch.uint8, device=device) for size in kernel.get_workspace_sizes())
    for buffer, count in zip((local, shared), kernel.require_zero_workspace_leading_bytes):
        buffer[:count].zero_()
    peer = SymmetricBufferHost(shared.data_ptr(), (0,), 0, 1)

    def launch(x, indices, scores, output, overflow, fc1_c=None, fc1_activation=None):
        compiled(
            x,
            indices,
            scores,
            w1,
            w2,
            output,
            local.data_ptr(),
            shared.data_ptr(),
            peer,
            CUstream(torch.cuda.current_stream().cuda_stream),
            overflow,
            fc1_c,
            fc1_activation,
        )

    return kernel, launch


@pytest.fixture
def device():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("BF16 MegaMoE requires SM100, SM103 or SM107")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_bf16_rollout_matches_training(device):
    tokens, hidden, intermediate, experts, topk = 257, 256, 256, 4, 3
    generator = torch.Generator().manual_seed(7927)

    def data(*shape):
        # Dyadic operands make FC1 exactly representable in FP32 even when matmul uses TF32.
        return (torch.randint(-3, 4, shape, generator=generator) / 16).to(device=device, dtype=torch.bfloat16)

    x = data(tokens, hidden)
    # Identify the source of each saved row independently of the receiver's dispatch order.
    x[:, 0] = (torch.arange(tokens, device=device) - 128) / 128
    w1 = data(experts, 2 * intermediate, hidden).transpose(1, 2)
    w2 = data(experts, hidden, intermediate).transpose(1, 2)
    indices = torch.randint(experts, (tokens, topk), generator=generator).to(device)
    indices[:, 0] = 0
    indices[1, 1] = -1
    indices[2, 1] = 0
    indices[4] = -1
    scores = torch.rand(indices.shape, generator=generator).to(device)
    scores.masked_fill_(indices == -1, torch.nan)
    inputs = dict(x=x, indices=indices, scores=scores, w1=w1, w2=w2)
    before = {name: t.clone() for name, t in inputs.items()}
    reference, saved = _reference(**inputs)

    kernel, train = _prepare(w1, w2, topk, tokens, training=True)

    def training_forward():
        output = torch.full_like(x, torch.nan)
        overflow = torch.full((1,), -1, dtype=torch.int32, device=device)
        aux = {name: torch.full(shape, torch.nan, dtype=x.dtype, device=device) for name, shape in kernel.get_aux_output_shapes().items()}
        train(x, indices, scores, output, overflow, **aux)
        assert overflow.item() == 0
        result = {"output": output}
        offset = 0
        for expert in range(experts):
            count = len(saved[f"x{expert}"])
            section = slice(offset, offset + count)
            routed = aux["fc1_activation"][section]
            order = routed[:, 0].argsort()
            result[f"x{expert}"] = routed[order]
            result[f"c{expert}"] = aux["fc1_c"][section][order]
            offset += (count + 127) // 128 * 128
        return result

    expected = assert_replays(training_forward)
    assert_bitwise({key: expected[key] for key in saved}, saved, "training auxiliary outputs")
    y = expected["output"]
    torch.testing.assert_close(y, reference, rtol=0.02, atol=0.002)
    assert y.count_nonzero() > 0
    assert y[4].count_nonzero() == 0

    _, infer = _prepare(w1, w2, topk, tokens - 1, training=False)

    def rollout(rows):
        output = torch.full((len(rows), hidden), torch.nan, dtype=x.dtype, device=device)
        overflow = torch.full((1,), -1, dtype=torch.int32, device=device)
        infer(x[rows], indices[rows], scores[rows], output, overflow)
        assert overflow.item() == 0
        return {"output": output}

    selected = torch.arange(tokens, device=device)[::2].flip(0)
    assert_bitwise(assert_replays(lambda: rollout(selected)), {"output": y[selected]}, "rollout prefill")
    # Reuse the workspace across a shorter live prefix, a masked first row and duplicated rows.
    for rows in (torch.tensor([2], device=device), torch.tensor([4, 1, 2, 2], device=device), selected):
        assert_bitwise(rollout(rows), {"output": y[rows]}, "rollout versus training")
    assert_bitwise(inputs, before, "input mutation")
    assert_golden("megamoe_bf16_forward", inputs, expected)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_bf16_rollout_warm_stress(device):
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    tokens, hidden, intermediate = 129, 1024, 256
    # Give successive K64 tiles different payloads so reusing the preceding stage changes the dot product.
    signs = (torch.arange(hidden, device=device) // 64 % 2 * 2 - 1).bfloat16()
    magnitude = (1 + torch.arange(tokens, device=device) % 2).bfloat16()[:, None]
    x = magnitude * signs
    indices = torch.zeros((tokens, 1), device=device, dtype=torch.int64)
    scores = torch.ones((tokens, 1), device=device)
    w1 = (signs / 128).repeat(1, 2 * intermediate, 1).transpose(1, 2)
    w2 = x.new_full((1, hidden, intermediate), 1 / intermediate).transpose(1, 2)
    kernel, launch = _prepare(w1, w2, 1, tokens, training=False)
    output = torch.empty_like(x)
    overflow = torch.empty(1, dtype=torch.int32, device=device)
    # The dot products are 8 or 16. SwiGLU rounds to 64 or 256 at the BF16 handoff and FC2 averages the channels.
    reference = (64 * magnitude.square()).expand_as(output).contiguous()
    assert_warm_stress(
        StressCase(
            "BF16 MegaMoE rollout",
            lambda: launch(x, indices, scores, output, overflow),
            {"output": output, "overflow": overflow},
            reference={"output": reference, "overflow": torch.zeros_like(overflow)},
            thread_blocks=kernel.launch_cluster_count * 2,
            refills_per_launch=hidden // kernel.mma_tiler_mnk[2] - kernel._mainloop.num_ab_pipeline_stages,
        ),
        validation=stress_validation(device, cluster=2),
    )
