# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent dense references, active rows and isolated error-mode checks for Rubin EP4."""

import functools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from moe_ep.moe_ep_test_support import _training_config, _unpack_wgrad_scale_part_bytes, quantize_mxfp8
from moe_ep.test_moe_ep_multinode import torchrun_world as torchrun_world
from moe_ep.test_moe_ep_shared_expert_abi import _pack_probe_weights

_M = 129
_EXTENTS = ((129,) * 4, (0,) * 4, (0, 1, 127, 128), (129, 127, 128, 1), (129,) * 4)


def _config(rank, hidden, intermediate, drop):
    return _training_config(
        ep_size=4,
        ep_rank=rank,
        ep_global_ranks=(0, 1, 2, 3),
        ep_group=dist.group.WORLD,
        num_experts=8,
        hidden_size=hidden,
        intermediate_size=intermediate,
        max_tokens_per_rank=_M,
        physical_recv_pool_rows=640,
        drop_on_overflow=drop,
        combine_format="bf16",
    )


def _outputs(op, device):
    from cudnn import MoeEpTrainingForwardOutputs

    requirements = op.prepare_training(device=device, enable_shared_expert=True)
    buffers = op.training_symmetric_buffers()
    guards = []
    outputs = {"output": buffers["output"]}
    for name, (shape, stride, dtype, alignment) in requirements.items():
        if name == "output":
            continue
        # Reserve a guard on both sides of every caller-owned destination.
        nbytes = (1 + sum((n - 1) * step for n, step in zip(shape, stride))) * dtype.itemsize
        storage = torch.full((nbytes + 2 * alignment,), 0xA5, device=device, dtype=torch.uint8)
        guards.extend((storage[:alignment], storage[-alignment:]))
        outputs[name] = storage[alignment:-alignment].view(dtype).as_strided(shape, stride)
    return MoeEpTrainingForwardOutputs(**outputs), buffers, guards


def _logical_weights(device, seed, experts, hidden, intermediate):
    from cudnn.moe_ep import MoeEpForwardWeights

    rng = torch.Generator(device=device).manual_seed(seed)

    def matrix(k, n, gain):
        values = torch.randn((experts, k, n), device=device, generator=rng) * (gain / k**0.5)
        return quantize_mxfp8(values, axis=1)

    return MoeEpForwardWeights(matrix(hidden, 2 * intermediate, 1.0), matrix(intermediate, hidden, 0.45))


def _pack(weights):
    from cudnn.moe_ep import MoeEpForwardWeightStaging, pack_forward_weights

    def allocate(weight):
        e, k, n = weight.data.shape
        payload = torch.empty_strided((e, k, n), (k * n, 1, k), device=weight.device, dtype=weight.data.dtype)
        scale = torch.empty((e, n * (k // 32)), device=weight.device, dtype=weight.scale.dtype)
        return payload, scale

    return pack_forward_weights(weights, out=MoeEpForwardWeightStaging(*allocate(weights.fc1), *allocate(weights.fc2)))


def _reference(x, weights, scores):
    # Logical, unpacked weights. The shared path has one expert and no route score.
    first, second = weights.fc1.dequantize(), weights.fc2.dequantize()
    results = []
    for expert in range(first.shape[0]):
        pre = x @ first[expert]
        gate, up = pre.chunk(2, dim=-1)
        post = torch.nn.functional.silu(gate) * up
        if scores is not None:
            post = post * scores[:, expert : expert + 1]
        encoded = quantize_mxfp8(post).dequantize()
        results.append((encoded @ second[expert]).bfloat16().float())
    return torch.stack(results).sum(0).bfloat16(), pre


def _check(metrics, name, actual, expected, atol=0.0625):
    diff = (actual.float() - expected.float()).abs().flatten()
    metrics[name] = dict(
        elements=diff.numel(), mean=diff.mean().item(), p99=diff.kthvalue(max(1, int(0.99 * diff.numel()))).values.item(), maximum=diff.max().item()
    )
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0.05)


def _blocked(scale):
    # Separate logical indexing from the FE packing implementation.
    rows, columns = scale.shape
    data = torch.zeros(((rows + 127) // 128 * 128, columns), dtype=torch.uint8, device=scale.device)
    data[:rows] = scale.view(torch.uint8)
    return data.view(-1, 4, 32, columns // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view_as(data).view(scale.dtype)


def _assert_ep4(world):
    if world.world_size != 4 or world.local_world_size != 4 or torch.cuda.get_device_capability(world.device) != (10, 7):
        pytest.skip("requires single-node Rubin EP4")


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.moe_ep_multinode
@pytest.mark.parametrize(("hidden", "intermediate"), [(1024, 512), (4096, 2048)])
def test_shared_expert_dense(torchrun_world, hidden, intermediate):
    from cudnn import MoeEp
    from cudnn.moe_ep._contracts import training_preflight

    world = torchrun_world
    _assert_ep4(world)
    rank, device = world.rank, world.device
    config = _config(rank, hidden, intermediate, True)
    check = functools.partial(training_preflight, config, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream), MoeEp(config.public_config) as op:
        out, buffers, guards = _outputs(op, device)
        with check(stage="shared dense reference"):
            owner = (rank + 1) % 4
            rng = torch.Generator(device=device).manual_seed(31415 + rank)
            source = torch.randn((_M, hidden), device=device, generator=rng).bfloat16()
            source[::3] *= 0.5
            x = quantize_mxfp8(source)
            blocked = _blocked(x.scale)
            scores = torch.rand((_M, 2), device=device, generator=rng) * 0.5 + 0.25
            routes = torch.tensor([2 * owner, 2 * owner + 1], device=device, dtype=torch.int32).expand(_M, 2).contiguous()
            shared = _logical_weights(device, 2000 + rank, 1, hidden, intermediate)
            local = _pack(_logical_weights(device, 1000 + rank, 2, hidden, intermediate))
            native = _pack(shared)
            # Reconstruct the remote weights by owner seed, without using dispatch results.
            remote = _logical_weights(device, 1000 + owner, 2, hidden, intermediate)
            decoded = x.dequantize()
            routed_ref, _ = _reference(decoded, remote, scores)
            shared_ref, pre = _reference(decoded, shared, None)
            pre = pre.reshape(_M, 2, -1, 32).transpose(1, 2).reshape(_M, -1).bfloat16()
            state = op._training_state
            entry = state.forward_prepared.shared_expert
            workspace = state.views(token_count=_M).forward.workspace
            count = workspace.local["kernel_local_workspace"].narrow(0, entry._token_count_offset, 4).view(torch.int32)
            landing = workspace.symmetric["kernel_shared_workspace"].narrow(0, entry._landing_offset, 4 * entry._landing_words)
            metrics = {"rank": rank, "hidden": hidden, "intermediate": intermediate, "extents": []}

        def forward(n, value):
            return op.training_forward(value, routes[:n], scores[:n], weights=local, out=out, shared_weights=native, shared_activation_scale=blocked)

        def validate(n, received, result):
            assert count.item() == n
            assert result.shape == (n, hidden)
            assert out.valid_route_counts.tolist() == [received, received]
            padded = (received + 127) // 128 * 128
            assert out.expert_offsets.tolist() == [padded, padded * 2]
            assert bool((torch.cat(guards) == 0xA5).all())
            if n:
                torch.testing.assert_close(result, routed_ref[:n], atol=0.0625, rtol=0.05)
                torch.testing.assert_close(out.shared_output[:n], shared_ref[:n], atol=0.0625, rtol=0.05)

        with check(stage="shared FC2 store alignment"):
            assert out.shared_output.data_ptr() % 64 == 32
            assert state.public_requirements()["shared_output"][3] == 32
            # The previous 16-byte requirement admitted this invalid destination.
            storage = torch.empty(out.shared_output.numel() + 8, device=device, dtype=torch.bfloat16)
            misaligned = storage[8:].view_as(out.shared_output)
            assert misaligned.data_ptr() % 32 == 16
        with pytest.raises(ValueError, match="shared_output must be 32-byte aligned"):
            op.training_forward(
                x, routes, scores, weights=local, out=replace(out, shared_output=misaligned), shared_weights=native, shared_activation_scale=blocked
            )

        cold = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(cold, stream=stream):
                count.zero_()
                with pytest.raises(RuntimeError, match="compiled before CUDA Graph capture"):
                    forward(_M, x)
        finally:
            cold.reset()
        with check(stage="cold capture left no callable"):
            assert state.shared_compiled is None

        for step, extents in enumerate(_EXTENTS):
            n, received = extents[rank], extents[(rank - 1) % 4]
            with check(stage="poison previous landing and inactive rows"):
                landing.fill_(0xFF)
                buffers["forward_input"][n:].view(torch.uint8).fill_(0xFF)
                count.fill_(-1)
            value = x if n == _M else source[:n]
            print(f"dense {hidden} step={step} T={n} rank={rank}", flush=True)
            result = forward(n, value)
            with check(stage=f"shared active rows {step}"):
                if step == 0:
                    _check(metrics, "routed", result, routed_ref)
                    _check(metrics, "shared", out.shared_output, shared_ref)
                    _check(metrics, "sum", result + out.shared_output, routed_ref + shared_ref, 0.125)
                    _check(metrics, "preactivation", out.shared_fc1_preact[:n], pre)
                    # Decode the column-quantized saved activation along the token dimension.
                    sf = _unpack_wgrad_scale_part_bytes(out.shared_fc1_sfa.view(torch.uint8), hidden, 8).T
                    column = quantize_mxfp8(decoded, axis=0)
                    assert torch.equal(sf[:5], column.scale.view(torch.uint8))
                    assert torch.equal(out.shared_fc1_a[:n].view(torch.uint8), column.data.view(torch.uint8))
                validate(n, received, result)
                metrics["extents"].append([n, count.item(), received])
            if step not in (2, 3):
                continue
            # Each rank captures its own fixed extent again when the shape changes.
            graph = torch.cuda.CUDAGraph()
            compiled = state.shared_compiled
            try:
                with torch.cuda.graph(graph, stream=stream):
                    previous = torch.cuda.get_sync_debug_mode()
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        result = forward(n, value)
                    finally:
                        torch.cuda.set_sync_debug_mode(previous)
                for _ in range(20):
                    count.fill_(-1)
                    out.shared_output.fill_(float("nan"))
                    graph.replay()
                    with check(stage=f"shared fixed extent replay {step}"):
                        validate(n, received, result)
                        assert state.shared_compiled is compiled
            finally:
                stream.synchronize()
                graph.reset()
        result = forward(_M, source.float())
        with check(stage="FP32 staging and shared metrics"):
            validate(_M, _M, result)
            _check(metrics, "fp32_shared", out.shared_output, shared_ref)
            _check(metrics, "fp32_routed", result, routed_ref)
            folder = os.getenv("MOE_EP_SYNC_EVIDENCE")
            if folder:
                (Path(folder) / f"dense-{hidden}-rank{rank}.json").write_text(json.dumps(metrics, indent=2) + "\n")


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("hidden", [8192, 9216], ids=["at-int32-boundary", "above-int32-boundary"])
def test_shared_landing_clear_large_capacity(hidden):
    """Exercise the actual initializer without allocating full training weights or peer workspaces."""
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (10, 7):
        pytest.skip("Shared Expert forward requires Rubin SM107")

    from cudnn.moe_ep._megamoe_backend.mxfp8._shared_forward import _shared_forward_toolchain_error, prepare_shared_forward

    if error := _shared_forward_toolchain_error():
        pytest.skip(error)

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    capacity, top_k = 65536, 8
    config = _training_config(
        ep_size=4,
        ep_global_ranks=(0, 1, 2, 3),
        num_experts=32,
        hidden_size=hidden,
        intermediate_size=2048,
        top_k=top_k,
        max_tokens_per_rank=capacity,
        physical_recv_pool_rows=4096,
        drop_on_overflow=True,
        combine_format="bf16",
    )
    entry = prepare_shared_forward(config, device).shared_expert
    words = capacity * top_k * hidden // 2
    assert entry._landing_words == words

    @cute.jit
    def clear(landing: cute.Pointer, count: cute.Pointer, stream: cuda.CUstream):
        entry._initialize(landing, count, cutlass.Int32(1)).launch(grid=(words // 256, 1, 1), block=(256, 1, 1), stream=stream)

    # Keep even a wrapped signed offset inside the allocation on a regression.
    prefix = 1 << 31
    storage = torch.full((prefix + words + 1,), -1, dtype=torch.int32, device=device)
    plane = storage[prefix:-1]
    count = torch.full((1,), -1, dtype=torch.int32, device=device)
    clear(
        cute.runtime.make_ptr(cutlass.Uint32, plane.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        cute.runtime.make_ptr(cutlass.Int32, count.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    assert count.item() == 1
    assert storage[-1].item() == -1
    for region, expected in ((storage[:prefix], -1), (plane, 0)):
        for chunk in region.split(1 << 27):
            assert torch.count_nonzero(chunk != expected).item() == 0


def _overflow_child(store, mode):
    from cudnn import MoeEp
    from cudnn.moe_ep._contracts import training_preflight

    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=store, rank=rank, world_size=4, device_id=device, timeout=timedelta(seconds=180))
    config = _config(rank, 1024, 512, False)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        op = MoeEp(config.public_config)
        out, _, _ = _outputs(op, device)
        with training_preflight(config, device=device, stage="shared overflow inputs"):
            x = torch.ones((_M, 1024), device=device, dtype=torch.bfloat16)
            scale = _blocked(quantize_mxfp8(x).scale)
            routed = _pack_probe_weights(2, 1024, 512, device)
            shared = _pack_probe_weights(1, 1024, 512, device)
            owner = (rank + 1) % 4
            routes = torch.tensor([owner * 2, owner * 2 + 1], device=device, dtype=torch.int32).expand(_M, 2).contiguous()
            scores = torch.ones((_M, 2), device=device)

        def run():
            op.training_forward(x, routes, scores, weights=routed, out=out, shared_weights=shared, shared_activation_scale=scale)

        run()
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run()
            graph.replay()
        stream.synchronize()
        with training_preflight(config, device=device, stage="balanced control"):
            assert out.valid_route_counts.tolist() == [_M, _M]
            assert torch.isfinite(out.shared_output).all()
            # 516 rows for each expert at rank zero exceed the 640-row pool.
            routes[:, 0].zero_()
            routes[:, 1].fill_(1)
            stream.synchronize()
        try:
            if mode == "graph":
                graph.replay()
            else:
                run()
            stream.synchronize()
        except RuntimeError as exc:
            if "device-side assert triggered" in str(exc) or "MegaMoE receive route-pool overflow" in str(exc):
                print(f"SHARED_OVERFLOW_PASS {mode} rank={rank}", flush=True)
                # A device assertion invalidates this worker's CUDA context.
                os._exit(0)
            raise
        raise AssertionError("expected global receive-pool overflow on every rank")


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.moe_ep_multinode
@pytest.mark.parametrize("mode", ["eager", "graph"])
def test_shared_expert_overflow_error(torchrun_world, mode):
    world = torchrun_world
    _assert_ep4(world)
    # Each parent rank owns one fresh child with a separate process group.
    with tempfile.TemporaryDirectory() as tmp:
        address = [(Path(tmp) / "store").as_uri() if world.rank == 0 else None]
        dist.broadcast_object_list(address, src=0)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH"))))
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), address[0], mode], env=env, capture_output=True, text=True, timeout=480)
        marker = f"SHARED_OVERFLOW_PASS {mode} rank={world.rank}"
        errors = [None] * world.world_size
        dist.all_gather_object(
            errors,
            "" if proc.returncode == 0 and marker in proc.stdout else f"rank {world.rank} exit {proc.returncode}: {proc.stdout[-1500:]} {proc.stderr[-3000:]}",
        )
        assert not any(errors), errors
        print(marker, flush=True)


if __name__ == "__main__":
    _overflow_child(sys.argv[1], sys.argv[2])
