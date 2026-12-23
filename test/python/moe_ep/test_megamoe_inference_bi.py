# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EP1 replay and row invariance for MegaMoE inference formats without training forward or backward."""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays


def _first_column(values, width, dtype):
    # With only K=0 populated, each FP4 pair has a zero high nibble. The
    # fixtures use integer magnitudes up to 4, all exactly representable.
    if dtype in (torch.uint8, torch.float4_e2m1fn_x2):
        codes = torch.tensor([0, 2, 4, 5, 6], device=values.device, dtype=torch.uint8)
        data = torch.zeros((*values.shape, width // 2), device=values.device, dtype=torch.uint8)
        data[..., 0] = codes[values.abs()] | ((values < 0).byte() << 3)
        return data.view(dtype)
    data = torch.zeros((*values.shape, width), device=values.device)
    data[..., 0] = values
    return data.to(dtype)


def _inputs(kind, tokens, hidden, intermediate, experts, topk):
    a16 = kind.startswith("bf16_")
    nvfp4 = kind.endswith("nvfp4")
    w4a16 = kind == "bf16_nvfp4"
    if a16:
        weight_type = torch.uint8 if w4a16 else torch.float8_e5m2 if kind.endswith("e5m2") else torch.float8_e4m3fn
        activation_type = torch.bfloat16
    else:
        weight_type = torch.float4_e2m1fn_x2
        activation_type = torch.float8_e4m3fn if kind == "mxfp4_mxfp8" else weight_type

    def scales(rows, width):
        result = torch.ones((rows, width // (16 if nvfp4 else 32)), device="cuda").to(torch.float8_e4m3fn if nvfp4 else torch.float8_e8m0fnu)
        return result.view(torch.uint8) if w4a16 else result

    row = torch.arange(tokens, device="cuda")
    x = 2 + 2 * ((row // 3) % 2)
    ids = (row[:, None] + torch.arange(topk, device="cuda")) % experts
    ids[0] = -1
    ids[2, 1] = -1
    scores = torch.tensor([0.75, 0.375, 0.1875] if nvfp4 else [0.5, 0.25], device="cuda")[:topk].repeat(tokens, 1)
    scores.masked_fill_(ids < 0, float("nan"))

    # Every gate and up channel sees 4*x. FC2 selects the first intermediate
    # channel with an expert-specific multiplier. The routing scores make the
    # rounded SwiGLU values exactly representable even at the FP4 handoff.
    gate_up = torch.full((experts, 2 * intermediate), 4, device="cuda")
    down = 1 + (torch.arange(experts, device="cuda")[:, None] + torch.arange(hidden, device="cuda")) % 4
    down[:, 1::2].neg_()
    weights = dict(
        fc1_weight=_first_column(gate_up, hidden, weight_type).transpose(1, 2),
        fc1_weight_sf=scales(experts, 2 * intermediate * hidden),
        fc2_weight=_first_column(down, intermediate, weight_type).transpose(1, 2),
        fc2_weight_sf=scales(experts, hidden * intermediate),
    )
    if nvfp4:
        weights.update(fc1_alpha=torch.ones(experts, device="cuda"), fc2_alpha=torch.ones(experts, device="cuda"))
        if not a16:
            weights["fc1_norm_const"] = torch.ones(experts, device="cuda")

    inputs = dict(activation=_first_column(x, hidden, activation_type))
    if a16:
        inputs.update(topk_idx=ids, topk_weights=scores)
    else:
        inputs.update(topk_indices=ids, topk_scores=scores, activation_sf=scales(tokens, hidden))

    projected = 4.0 * x
    activated = (torch.nn.functional.silu(projected) * projected).bfloat16().float()
    reference = (activated[:, None] * scores.masked_fill(ids < 0, 0))[:, :, None] * down[ids]
    return inputs, weights, reference.sum(1).bfloat16()


_KINDS = ("bf16_nvfp4", "bf16_mxfp8_e4m3", "bf16_mxfp8_e5m2", "nvfp4", "mxfp4_mxfp8", "mxfp4")


def _require_support(kind):
    import cutlass

    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl

    capability = torch.cuda.get_device_capability()
    if capability not in ((10, 0), (10, 3), (10, 7)) or (kind == "mxfp4" and capability != (10, 7)):
        pytest.skip(f"{kind} MegaMoE inference is unavailable on {capability}")
    if kind == "bf16_nvfp4" and (cutlass.CUDA_VERSION.major, cutlass.CUDA_VERSION.minor) < (13, 2):
        pytest.skip("W4A16 requires CUDA 13.2 or newer")
    if kind.startswith("bf16_mxfp8") and cutlass.CUDA_VERSION.major < 13:
        pytest.skip("W8A16 requires CUDA 13 or newer")
    require_megamoe_cutedsl()


def _prepare(kind, count, hidden, intermediate, experts, topk, *, genphase=False):
    from cuda.bindings import driver
    from cutlass.utils import HardwareInfo

    from cudnn.moe_ep._megamoe_backend.cutedsl_src._deps.pre_unification.comm.sym_buffer import SymBufferHost as A16SymmetricBufferHost
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ImplDesc, ProblemDesc
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.batch_invariant import BatchInvariantMegaMoE
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost

    a16 = kind.startswith("bf16_")
    device = torch.device("cuda", torch.cuda.current_device())
    problem = ProblemDesc(
        dict(
            batch_invariant=True,
            quant_kind=kind,
            max_tokens_per_rank=count,
            world_size=1,
            expert_count=experts,
            topk=topk,
            hidden_size=hidden,
            intermediate_gateup_size=2 * intermediate,
            apply_topk_at_fc1=kind not in ("bf16_nvfp4", "mxfp4_mxfp8"),
        )
    )
    clusters = HardwareInfo(device_id=device.index).get_max_active_clusters(4 if genphase else 2)
    kernel = BatchInvariantMegaMoE(problem, ImplDesc(dict(implementation="genphase" if genphase else "standard", launch_cluster_count=int(clusters))))
    compiled = kernel.aot_compile()
    local_size, shared_size = kernel.get_workspace_sizes()

    def bind(inputs, weights, out):
        local = torch.zeros(local_size, device="cuda", dtype=torch.uint8)
        shared = torch.zeros(shared_size, device="cuda", dtype=torch.uint8)
        # EP1 maps all peer accesses to their original device pointers.
        mapper = A16SymmetricBufferHost if a16 else SymmetricBufferHost
        args = dict(peer_rank_ptr_mapper_host=mapper(shared.data_ptr(), (0,), 0, 1), stream=driver.CUstream(torch.cuda.current_stream().cuda_stream))
        if a16:
            args.update(local_workspace=local, shared_workspace=shared)
        elif not genphase:
            tmp = torch.empty(kernel.get_tmp_buffer_bytes(), device="cuda", dtype=torch.uint8)
        if kind == "bf16_nvfp4":
            args.update(reduced_output=out, combine_output=torch.empty((count, topk, hidden), device="cuda", dtype=out.dtype))
        else:
            args["output_activation"] = out

        def launch():
            # Retain the allocations backing the raw pointers until the last replay.
            if not a16:
                args.update(local_workspace=local.data_ptr(), shared_workspace=shared.data_ptr())
                if not genphase:
                    args["tmp_buffer"] = tmp.data_ptr()
            compiled(**inputs, **weights, **args)

        return launch

    return kernel, bind


@pytest.mark.gpu_exclusive
@pytest.mark.L0
@pytest.mark.parametrize("kind", _KINDS)
def test_megamoe_inference_batch_invariance(kind):
    _require_support(kind)
    a16 = kind.startswith("bf16_")
    tokens, hidden, experts = 257, 512, 4
    intermediate = 256 if a16 else 512
    topk = 3 if kind == "nvfp4" else 2
    inputs, weights, reference = _inputs(kind, tokens, hidden, intermediate, experts, topk)

    original = {name: tensor.clone() for name, tensor in weights.items()}

    def evaluate(rows, *, genphase=False):
        count = rows.numel()
        _, bind = _prepare(kind, count, hidden, intermediate, experts, topk, genphase=genphase)
        # Select the same packed bytes, including each token's scale factors.
        selected = {name: tensor.view(torch.uint8).index_select(0, rows).view(tensor.dtype) for name, tensor in inputs.items()}

        def run():
            out = torch.full((count, hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
            launch = bind(selected, weights, out)
            launch()
            return {"output": out}

        before = {name: tensor.clone() for name, tensor in selected.items()}
        result = assert_replays(run)
        assert_bitwise(selected, before, "input mutation")
        return result

    full = evaluate(torch.arange(tokens, device="cuda"))
    assert torch.count_nonzero(full["output"])
    torch.testing.assert_close(full["output"], reference, rtol=0, atol=0)
    for indices in ([4], [4, 2, 256, 0, 4]):
        rows = torch.tensor(indices, device="cuda")
        reordered = evaluate(rows, genphase=not a16)
        assert_bitwise(reordered, {"output": full["output"][rows]}, f"rows={indices}")
    assert_bitwise(weights, original, "weight mutation")
    golden_inputs = {name: tensor[4] for name, tensor in inputs.items()}
    assert_golden(f"megamoe_inference_bi_{kind}", golden_inputs | weights, {"output": full["output"][4]})


@pytest.mark.gpu_exclusive
@pytest.mark.L0
@pytest.mark.parametrize(("kind", "genphase"), [(kind, False) for kind in _KINDS] + [(kind, True) for kind in _KINDS if not kind.startswith("bf16_")])
def test_megamoe_inference_warm_stress(kind, genphase):
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    _require_support(kind)
    # Only the first FC1 tile contributes. A premature refill of that stage
    # replaces the contribution with zeros before the consumer reads it.
    hidden = 4096
    shape = (5, hidden, 512, 2, 2)
    kernel, bind = _prepare(kind, *shape, genphase=genphase)
    inputs, weights, reference = _inputs(kind, *shape)
    output = torch.empty_like(reference)
    if kind == "bf16_nvfp4":
        refills = kernel._fc1_k_tiles - kernel.num_activation_stages
    elif kind.startswith("bf16_"):
        refills = hidden // kernel.tma_k_tile - kernel.num_b_stage
    else:
        stages = kernel._mainloop.num_token_ab_stages if genphase else kernel._mainloop.num_ab_pipeline_stages
        refills = hidden // kernel.mma_tiler_mnk[2] - stages
    cluster = 4 if genphase else 2
    assert_warm_stress(
        StressCase(
            f"MegaMoE {kind} {'genphase' if genphase else 'standard'}",
            bind(inputs, weights, output),
            {"output": output},
            reference={"output": reference},
            thread_blocks=kernel.launch_cluster_count * cluster,
            refills_per_launch=refills,
        ),
        validation=stress_validation(output.device, cluster=cluster),
    )


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4", "mxfp4_mxfp8"])
def test_megamoe_block_scaled_input_bytes(kind):
    """Check the BF16 staging ABI independently of the prequantized forward inputs."""
    _require_support(kind)
    from cuda.bindings.driver import CUstream

    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ProblemDesc
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.batch_invariant import BatchInvariantMegaMoE

    problem = ProblemDesc(dict(batch_invariant=True, quant_kind=kind, hidden_size=128))
    quantize = BatchInvariantMegaMoE.input_quantization(problem).aot_compile()
    mixed = kind == "mxfp4_mxfp8"
    norm = 2.0 if kind == "nvfp4" else None
    block = 16 if norm else 32
    limit = 448 if mixed else 6
    values = torch.tensor([limit, -limit, 2, -1], device="cuda", dtype=torch.bfloat16).repeat(32)
    factors = torch.tensor([0.5, 1, 2, 4], device="cuda").repeat(128 // block // 4)
    factors = torch.stack((factors, factors.flip(0)))
    source = (values * factors.repeat_interleave(block, dim=1)).bfloat16()
    if mixed:
        expected = values.to(torch.float8_e4m3fn)
    else:
        # E2M1 packs the first element of each pair in the low nibble.
        expected = torch.tensor([0xF7, 0xA4], dtype=torch.uint8, device="cuda").repeat(32).view(torch.float4_e2m1fn_x2)
    scales = torch.zeros((2, 16), device="cuda", dtype=torch.uint8)
    scale_dtype = torch.float8_e4m3fn if norm else torch.float8_e8m0fnu
    scales[:, : factors.shape[1]] = (factors * (norm or 1)).to(scale_dtype).view(torch.uint8)
    for rows in (2, 1):
        payload = torch.empty((rows, expected.numel()), device="cuda", dtype=expected.dtype)
        sf = torch.full_like(scales[:rows], 0x42).view(scale_dtype)
        quantize(source[:rows], payload, sf, CUstream(torch.cuda.current_stream().cuda_stream), norm)
        assert torch.equal(payload.view(torch.uint8), expected.view(torch.uint8).expand(rows, -1))
        assert torch.equal(sf.view(torch.uint8), scales[:rows])
