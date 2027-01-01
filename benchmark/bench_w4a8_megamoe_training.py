# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure a W4A8 MegaMoE training layer with prepacked weights.

Run with torchrun --standalone --nproc-per-node=gpu benchmark/bench_w4a8_megamoe_training.py
Pass --repack to include materialization from pre-quantized MXFP4 on each step.
Use a fresh process per capacity for comparable cold and steady allocator peaks.
"""

import argparse
from dataclasses import replace
import json
import os
import statistics

import torch
import torch.distributed as dist

import cudnn
from cudnn import (
    BlockScaledTensor,
    MoeEp,
    MoeEpForwardWeights,
    MoeEpBackwardWeights,
    MoeEpForwardWeightStaging,
    MoeEpBackwardWeightStaging,
    MoeEpConfig,
    MoeEpModelConfig,
    MoeEpNativeForwardWeights,
    MoeEpNativeBackwardWeights,
    MoeEpNativeWeight,
    MoeEpNativeWeightLayout,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingWgradOutputs,
    MoeEpTuningConfig,
    MoeFormat,
)


def run(args):
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank()
        torch.manual_seed(2026 + rank)
        t, e, h, i, k = args.tokens, args.experts, args.hidden, args.intermediate, args.topk
        model = MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k)
        config = MoeEpConfig.for_w4a8_training(model, max_tokens_per_rank=t, ep_group=dist.group.WORLD, capacity_factor=args.capacity_factor)
        config = replace(
            config,
            data_path=replace(config.data_path, combine_format=MoeFormat.MXFP8),
            training_forward_tuning=MoeEpTuningConfig(scheduling=args.scheduling),
            validation_mode="trusted",
        )

        def weight(rows, cols, layout):
            data = torch.randint(256, (local, rows, cols // 2), device=device, dtype=torch.uint8)
            sf = torch.full((local, rows * cols // 32), 120, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
            return MoeEpNativeWeight(data, sf, layout)

        torch.cuda.reset_peak_memory_stats()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), MoeEp(config) as op:
            local = op.experts_per_rank
            req = op.prepare_training(device=device)
            sym = op.training_symmetric_buffers()

            def buf(name):
                if name in sym:
                    return sym[name]
                shape, stride, dtype, _ = req[name]
                return torch.empty_strided(shape, stride, dtype=dtype, device=device)

            layout = MoeEpNativeWeightLayout
            fw = MoeEpNativeForwardWeights(
                weight(2 * i, h, layout.FORWARD_FC1_W4A8_GATE_UP_INTERLEAVED_32_V1), weight(h, i, layout.FORWARD_FC2_W4A8_K_MAJOR_V1)
            )
            bw = MoeEpNativeBackwardWeights(
                weight(i, h, layout.BACKWARD_W2_W4A8_DGRAD_NK_ROW_MAJOR_V1),
                weight(h, 2 * i, layout.BACKWARD_W1_W4A8_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1),
            )
            f = MoeEpTrainingForwardOutputs(**{n: buf(n) for n in ("output", "fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets")})
            b = MoeEpTrainingBackwardOutputs(**{n: buf(n) for n in ("grad_activation", "dprob", "fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb")})
            dw = MoeEpTrainingWgradOutputs(
                torch.empty((local, h, 2 * i), dtype=torch.bfloat16, device=device), torch.empty((local, i, h), dtype=torch.bfloat16, device=device)
            )
            x, dy = torch.randn((2, t, h), dtype=torch.bfloat16, device=device).unbind()
            idx = torch.rand((t, e), device=device).argsort(dim=1)[:, :k].int().contiguous()
            probs = torch.randn((t, k), device=device).softmax(dim=1)

            if args.repack:

                def source(rows, cols):
                    data = torch.randint(256, (local, rows // 2, cols), device=device, dtype=torch.uint8)
                    sf = torch.full((local, rows // 32, cols), 120, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
                    return BlockScaledTensor(data, sf, MoeFormat.MXFP4, (local, rows, cols), axis=1)

                forward = MoeEpForwardWeights(source(h, 2 * i), source(i, h))
                backward = MoeEpBackwardWeights(source(h, i), source(2 * i, h))
                fstage = MoeEpForwardWeightStaging(fw.fc1.payload, fw.fc1.scale, fw.fc2.payload, fw.fc2.scale)
                bstage = MoeEpBackwardWeightStaging(bw.w2_transpose.payload, bw.w2_transpose.scale, bw.w1_transpose.payload, bw.w1_transpose.scale)

            def step(repack):
                if repack:
                    op.pack_forward_weights(forward, out=fstage)
                    op.pack_backward_weights(backward, out=bstage)
                op.training_forward(x, idx, probs, weights=fw, out=f)
                _, _, operands = op.training_backward(
                    dy,
                    idx,
                    probs,
                    weights=bw,
                    fc1_preact=f.fc1_preact,
                    fc1_a=f.fc1_a,
                    fc1_sfa=f.fc1_sfa,
                    valid_route_counts=f.valid_route_counts,
                    expert_offsets=f.expert_offsets,
                    out=b,
                )
                op.training_wgrad(operands, out=dw, accumulate=False)

            for _ in range(3):
                step(args.repack)
            stream.synchronize()
            cold = torch.cuda.max_memory_allocated()

            def measure(repack):
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph, stream=stream):
                        step(repack)
                    for _ in range(5):
                        graph.replay()
                    stream.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    timings = []
                    for _ in range(args.rounds):
                        dist.barrier()
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(args.iters):
                            graph.replay()
                        end.record()
                        end.synchronize()
                        timings.append(start.elapsed_time(end) / args.iters)
                finally:
                    graph.reset()
                free, total = torch.cuda.mem_get_info(device)
                stats = torch.tensor(
                    [(total - free) / 2**20, cold / 2**20, torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20, *timings],
                    device=device,
                )
                dist.all_reduce(stats, op=dist.ReduceOp.MAX)
                used, peak, steady, reserved, *times = stats.tolist()
                for value in (f.output, b.grad_activation, b.dprob, dw.fc1, dw.fc2):
                    if not torch.isfinite(torch.linalg.vector_norm(value, dtype=torch.float32)).item():
                        raise RuntimeError("non-finite values detected in benchmark outputs")
                if rank == 0:
                    print(
                        json.dumps(
                            dict(
                                cudnn=cudnn.__version__,
                                tokens=t,
                                ep_size=dist.get_world_size(),
                                experts=e,
                                hidden=h,
                                intermediate=i,
                                topk=k,
                                padded_rows=op.physical_recv_pool_rows,
                                scheduling=args.scheduling,
                                repack=repack,
                                cold_peak_MiB=peak,
                                sources_resident=args.repack,
                                device_used_MiB=used,
                                steady_peak_MiB=steady,
                                reserved_MiB=reserved,
                                median_ms=statistics.median(times),
                                rounds_ms=times,
                            ),
                            allow_nan=False,
                        ),
                        flush=True,
                    )

            measure(args.repack)
            if args.repack:
                # Same resident sources and packed weights. Isolate the cost
                # of the training launches without another initialization.
                measure(False)
            stream.synchronize()
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, default in dict(tokens=4096, experts=256, hidden=7168, intermediate=2048, topk=8).items():
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--capacity-factor", type=float)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--scheduling", choices=["phase_interleave", "static"], default="phase_interleave")
    parser.add_argument("--repack", action="store_true")
    run(parser.parse_args())
