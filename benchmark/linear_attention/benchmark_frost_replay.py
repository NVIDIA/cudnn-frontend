# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

"""Measure public FROST linear attention with one operation per CUDA Graph replay."""

import argparse
import hashlib
import importlib.metadata
import json
import statistics

import torch

SEED = 20261104
GATE_MODES = ("strong", "weak", "unsampled")
CASES = (
    "mamba2-forward",
    "mamba2-backward",
    "kda-2048-strong",
    "kda-4095-mixed",
    *(f"gdn2-{length}-{gate}" for length in (2048, 8192) for gate in GATE_MODES),
)


def tensor_records(tensors, *, require_finite=False):
    records = {}
    for name, tensor in tensors.items():
        data = tensor.detach().cpu().contiguous()
        if require_finite and not torch.isfinite(data).all():
            raise ValueError(f"non-finite output in {name}")
        records[name] = {
            "dtype": str(data.dtype),
            "shape": list(data.shape),
            "sha256": hashlib.sha256(data.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
        }
    return records


def measure(run, warmup, samples):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            eager = run()
            stream.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                captured = run()
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(samples)]
            for begin, end in events:
                begin.record()
                end.record()
            for _ in range(warmup):
                graph.replay()
            for begin, end in events:
                begin.record()
                graph.replay()
                end.record()
            stream.synchronize()
            elapsed = [begin.elapsed_time(end) * 1_000 for begin, end in events]
            outputs = tensor_records(captured, require_finite=True)
            if outputs != tensor_records(eager, require_finite=True):
                raise ValueError("captured outputs differ from eager output bytes")
        return {"warmup_replays": warmup, "sample_count": samples, "median_us": statistics.median(elapsed), "samples_us": elapsed, "outputs": outputs}
    finally:
        stream.synchronize()
        graph.reset()


def case_inputs(case):
    generator = torch.Generator().manual_seed(SEED)

    def normal(shape, scale):
        return (torch.randn(shape, generator=generator, dtype=torch.float32) * scale).to(torch.bfloat16).cuda()

    def offsets(batch, length):
        return (torch.arange(batch + 1, dtype=torch.int32) * length).cuda()

    if case.startswith("kda-"):
        from cudnn.linear_attention.ops import kimi_delta_attention

        _, length, gate_mode = case.split("-")
        length = int(length)
        shape = (length, 12, 128)
        q, k, v = [normal(shape, 1.0) for _ in range(3)]
        g = torch.randn(shape, generator=generator, dtype=torch.float32).to(torch.bfloat16)
        if gate_mode == "mixed":
            g[:, ::2].fill_(-12.0)
        beta = torch.rand(shape[:2], generator=generator, dtype=torch.float32).cuda()
        inputs = dict(q=q, k=k, v=v, g=g.cuda(), beta=beta, cu_seqlens=offsets(1, length))

        def run():
            output, final_state = kimi_delta_attention(**inputs, use_qk_l2norm_in_kernel=True, safe_gate=True, gate_lower_bound=-5.0, plan_name="kda_frost")
            return dict(output=output, final_state=final_state)

        return inputs, run

    if case.startswith("gdn2-"):
        from cudnn.linear_attention.ops import gated_delta_net_v2

        _, length, gate_mode = case.split("-")
        length = int(length)
        shape = (length, 16, 128)
        q, k, v, beta = [normal(shape, 1.0) for _ in range(4)]
        w = torch.rand(shape, generator=generator).to(torch.bfloat16).cuda()
        g = torch.full(shape, -2.0 if gate_mode == "strong" else -8.0, dtype=torch.float32)
        if gate_mode == "unsampled":
            # The admission hint samples these entries. The rest of the gate retains the weak decay.
            g[:: length // 8, :, :4].zero_()
        inputs = dict(q=q, k=k, v=v, g=g.cuda(), beta=beta, w=w, cu_seqlens=offsets(1, length))

        def run():
            output, final_state = gated_delta_net_v2(
                **inputs,
                use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=True,
                gate_lower_bound=-5.0,
                plan_name="gdn2_frost",
            )
            return dict(output=output, final_state=final_state)

        return inputs, run

    from cudnn.linear_attention.ops import mamba2

    forward = case == "mamba2-forward"
    batch, length, heads, groups = (1, 8192, 16, 2) if forward else (4, 2048, 64, 8)
    total = batch * length
    x = normal((total, heads, 64), 0.125)
    b, c = [normal((total, groups, 128), 0.125) for _ in range(2)]
    dt = torch.full((total, heads), 2.0 if forward else -1.0, dtype=torch.float32, device="cuda")
    a = torch.full((heads,), -1.0 if forward else -0.75, dtype=torch.float32, device="cuda")
    inputs = dict(x=x, dt=dt, A=a, B=b, C=c, cu_seqlens=offsets(batch, length))
    if forward:

        def run():
            y, final_state = mamba2(**inputs, plan_name="mamba2_frost")
            return dict(y=y, final_state=final_state)

    else:
        inputs["dy"] = normal(x.shape, 0.125)

        def run():
            outputs = torch.ops.cudnn.mamba2_bwd(**inputs, plan_name="mamba2_frost")
            names = ("dx", "ddt", "dA", "dB", "dC", "dD", "ddt_bias", "dz", "d_initial_state")
            return dict(zip(names, outputs, strict=True))

    return inputs, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append", help="select one or more cases, defaults to all")
    parser.add_argument("--warmup", type=int, default=5, help="untimed graph replays per case")
    parser.add_argument("--samples", type=int, default=20, help="timed graph replays per case")
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 1:
        parser.error("warmup must be nonnegative and samples must be positive")

    import cudnn

    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    metadata = {
        "instrument": "CUDA Graph events, one replay per sample",
        "seed": SEED,
        "cudnn_python": cudnn.__file__,
        "cudnn_backend": cudnn.backend_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
        "gpu": device.name,
        "gpu_uuid": str(device.uuid) if hasattr(device, "uuid") else None,
        "compute_capability": [device.major, device.minor],
        "sm_count": device.multi_processor_count,
    }
    print(json.dumps(metadata, sort_keys=True), flush=True)
    for case in args.case or CASES:
        inputs, run = case_inputs(case)
        before = tensor_records(inputs)
        result = measure(run, args.warmup, args.samples)
        if tensor_records(inputs) != before:
            raise ValueError(f"{case} changed its inputs")
        print(json.dumps({"case": case, "inputs": before, **result}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
