# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

"""Measure FROST linear attention with one operation per CUDA Graph replay."""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import socket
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


@dataclass(frozen=True)
class DeltaCase:
    tokens: int
    heads: int
    gate: str
    dtype: torch.dtype = torch.bfloat16
    seeded: bool = False


@dataclass(frozen=True)
class MambaCase:
    batch: int
    tokens: int
    heads: int
    groups: int
    dt: float
    backward: bool = False
    context: bool = False
    dtype: torch.dtype = torch.bfloat16


KDA_CASES = {
    **{f"kda-{tokens}-{gate}": DeltaCase(tokens, 12, gate) for tokens in (2048, 4095, 8192) for gate in ("strong", "weak", "mixed")},
    **{f"kda-{tokens}-{gate}-h24": DeltaCase(tokens, 24, gate) for tokens in (2516, 2517) for gate in ("strong", "weak", "mixed")},
    "kda-2048-strong-h24-seeded": DeltaCase(2048, 24, "strong", seeded=True),
    "kda-2048-strong-h24-fp16-seeded": DeltaCase(2048, 24, "strong", dtype=torch.float16, seeded=True),
    **{
        f"kda-2048-{gate}-{precision}-seeded": DeltaCase(2048, 12, gate, dtype=dtype, seeded=True)
        for gate in ("strong", "weak")
        for precision, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16))
    },
}
GDN2_CASES = {
    **{f"gdn2-{tokens}-{gate}": DeltaCase(tokens, 16, gate) for tokens in (2048, 8192) for gate in GATE_MODES},
    **{f"gdn2-{tokens}-{gate}": DeltaCase(tokens, 16, gate) for tokens in (2047, 2049, 8191, 8193) for gate in ("strong", "unsampled")},
    **{f"gdn2-{tokens}-strong-h{heads}": DeltaCase(tokens, heads, "strong") for tokens in (2048, 8192) for heads in (15, 17)},
    **{f"gdn2-{tokens}-strong-fp16": DeltaCase(tokens, 16, "strong", dtype=torch.float16) for tokens in (2048, 8192)},
    **{f"gdn2-{tokens}-strong-seeded": DeltaCase(tokens, 16, "strong", seeded=True) for tokens in (2048, 8192)},
    "gdn2-2048-strong-h24-seeded": DeltaCase(2048, 24, "strong", seeded=True),
    "gdn2-2048-strong-h24-fp16-seeded": DeltaCase(2048, 24, "strong", dtype=torch.float16, seeded=True),
}
MAMBA_CASES = {
    "mamba2-forward": MambaCase(1, 8192, 16, 2, 2.0),
    "mamba2-backward": MambaCase(4, 2048, 64, 8, -1.0, backward=True),
    "mamba2-forward-weak": MambaCase(1, 8192, 16, 2, -8.0),
    "mamba2-forward-context": MambaCase(1, 8192, 16, 2, 2.0, context=True),
    "mamba2-forward-context-weak": MambaCase(1, 8192, 16, 2, -8.0, context=True),
    "mamba2-forward-long-low-heads": MambaCase(1, 16384, 8, 2, 2.0),
    "mamba2-forward-long-low-heads-weak": MambaCase(1, 16384, 8, 2, -8.0),
    "mamba2-forward-long-low-heads-context": MambaCase(1, 16384, 8, 2, 2.0, context=True),
    "mamba2-backward-partial": MambaCase(4, 2047, 64, 8, -1.0, backward=True),
    "mamba2-backward-fp16": MambaCase(4, 2048, 64, 8, -1.0, backward=True, dtype=torch.float16),
}
GDN_INVERSE_CASES = {"gdn-inverse-4096": False, "gdn-inverse-4096-dense": True}
SUMMARY_CASES = ("kda-summary-4096-h24", "gdn-summary-4096-h16")
RECOMPUTE_CASES = {
    f"{family}-recompute-4096-{gate}": (family, gate)
    for family in ("kda", "gdn2") for gate in ("strong", "weak")
}
REVERSE_SUMMARY_CASES = {
    f"{family}-reverse-summary-4096-{gate}": (family, heads, gate) for family, heads in (("kda", 24), ("gdn2", 16)) for gate in ("strong", "weak")
}
KDA_RAGGED_CASE = "kda-ragged-32k-h24"
GDP_CASE = "gdp-8192-h16"
MAMBA_SUMMARY_BWD_CASES = {f"mamba2-adjoint-summary-{length}": length for length in (513, 1537)}
RISK_CASES = tuple(
    case for case in (*MAMBA_CASES, *MAMBA_SUMMARY_BWD_CASES, *KDA_CASES, *GDN2_CASES,
                      *GDN_INVERSE_CASES, *SUMMARY_CASES, *RECOMPUTE_CASES, KDA_RAGGED_CASE, GDP_CASE)
    if case not in CASES
)
ALL_CASES = (*CASES, *RISK_CASES)
CASE_MATRICES = {"baseline": CASES, "risk": RISK_CASES, "all": ALL_CASES, "reverse-summary": tuple(REVERSE_SUMMARY_CASES)}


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
            eager_records = tensor_records(eager, require_finite=True)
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
            if outputs != eager_records:
                raise ValueError("captured outputs differ from eager output bytes")
        return {
            "warmup_replays": warmup,
            "sample_count": samples,
            "median_us": statistics.median(elapsed),
            "p95_us": sorted(elapsed)[math.ceil(0.95 * samples) - 1],
            "samples_us": elapsed,
            "outputs": outputs,
        }
    finally:
        stream.synchronize()
        graph.reset()


def case_inputs(case, seed=SEED, *, reverse_summary_path="prepared"):
    generator = torch.Generator().manual_seed(seed)

    def normal(shape, scale, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=generator, dtype=torch.float32) * scale).to(dtype).cuda()

    def offsets(batch, length):
        return (torch.arange(batch + 1, dtype=torch.int32) * length).cuda()

    if case in REVERSE_SUMMARY_CASES:
        from importlib import import_module

        from cudnn.frost.device import current_device, multiprocessor_count
        from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
        from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS

        family, heads, gate = REVERSE_SUMMARY_CASES[case]
        namespace = "cudnn.linear_attention.frost.kernel"
        dispatch = import_module(f"{namespace}.{family}_uncut_backward_f16")
        kernel = import_module(f"{namespace}.{family}_bprop_summary_f16")
        tokens, width = 4096, 128
        shape = (tokens, heads, width)
        gate_logit = -12.0 if gate == "weak" else (1.0 if family == "kda" else -2.0)
        inputs = dict(
            q=normal(shape, 1.0),
            k=normal(shape, 1.0),
            do=normal(shape, 0.5),
            gate=torch.full(shape, gate_logit, dtype=torch.bfloat16, device="cuda"),
            beta=normal(shape[:2] if family == "kda" else shape, 1.0) - 0.5,
            cu_seqlens=offsets(1, tokens),
        )
        state = torch.empty((1, heads, width, width), dtype=torch.float32, device="cuda")
        scheduler = torch.empty(2, dtype=torch.int32, device="cuda")
        buffers = dict(
            inputs,
            a_log=None,
            dt_bias=None,
            dstate0=state,
            dstate_in=None,
            work_items=torch.empty((heads, WORK_ITEM_FIELDS), dtype=torch.int32, device="cuda"),
            work_count=torch.empty(1, dtype=torch.int32, device="cuda"),
            scheduler=scheduler,
            scheduler_all=scheduler,
            workspace=torch.empty(tensormap_workspace_bytes(kernel, 1) // 8, dtype=torch.int64, device="cuda"),
            dstate_scratch=torch.empty_like(state),
            transition=None,
            transition_m=None,
            transition_words=None,
            scheduler_transition=None,
        )
        device = current_device()
        stream = torch.cuda.current_stream(device).cuda_stream
        scale = width**-0.5
        options = dict(
            scale=scale,
            device=device,
            num_sm=multiprocessor_count(device),
            b_t=16,
            log_gate=True,
            safe_gate=True,
            gate_lower_bound=-5.0,
            use_qk_l2norm=True,
            use_beta_sigmoid=True,
            allow_neg_eigval=False,
            transition_rows=1,
        )
        if family == "gdn2":
            options["beta_guard"] = False
        ordered = dispatch.build_uncut_summary_backward(**buffers, **options, stream=stream)
        prepared = None
        scratch = None
        if reverse_summary_path == "prepared":
            certificate = import_module(f"{namespace}.{family}_certified_reverse_f16")
            scratch = torch.empty(certificate.CertifiedReverseWorkspace("int32").size, dtype=torch.uint8, device="cuda")
            prepared = dispatch.prepare_dense_uncut_summary_backward(scratch, buffers, ordered, **options, stream=stream)
            if prepared is None:
                raise ValueError(f"{case}: prepared reverse summary requires SM100 with at least 144 SMs")

        def run():
            stream = torch.cuda.current_stream(device).cuda_stream
            if prepared is None:
                dispatch.run_uncut_summary_backward(ordered, **buffers, scale=scale, stream=stream)
            else:
                prepared.run(scratch, buffers, stream=stream)
            return dict(d_initial_state=state)

        return inputs, run

    if case == KDA_RAGGED_CASE:
        from itertools import accumulate

        from cudnn.linear_attention.ops import kimi_delta_attention

        lengths = (16384, 4096, 4096, 2048, 2048, 1024, 1024, 2048)
        shape = (sum(lengths), 24, 128)
        inputs = dict(
            q=normal(shape, 1.0), k=normal(shape, 1.0), v=normal(shape, 0.5), g=normal(shape, 1.0) - 3,
            beta=normal(shape[:2], 1.0) - 0.5,
            cu_seqlens=torch.tensor((0, *accumulate(lengths)), dtype=torch.int32, device="cuda"),
        )

        def run():
            output, _ = kimi_delta_attention(
                **inputs, output_final_state=False, safe_gate=True, gate_lower_bound=-5.0,
                use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, plan_name="kda_frost",
            )
            return dict(output=output)

        return inputs, run

    if case in RECOMPUTE_CASES:
        from importlib import import_module

        from cudnn.frost.device import current_device, multiprocessor_count
        from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
        from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS

        family, gate = RECOMPUTE_CASES[case]
        namespace = "cudnn.linear_attention.frost.kernel"
        dispatch = import_module(f"{namespace}.{family}_uncut_forward_f16")
        recompute = import_module(f"{namespace}.{family}_recompute_f16")
        heads = 24 if family == "kda" else 16
        shape = (4096, heads, 128)
        inputs = dict(k=normal(shape, 1.0), v=normal(shape, 0.5), gate=normal(shape, 1.0) - 3, cu_seqlens=offsets(1, shape[0]))
        inputs["beta"] = normal(shape[:2] if family == "kda" else shape, 1.0) - 0.5
        if gate == "weak":
            inputs["gate"].fill_(-12.0)
        if family == "gdn2":
            inputs["w"] = (0.05 + 0.9 * torch.rand(shape, generator=generator)).to(torch.bfloat16).cuda()
        state = torch.empty((1, heads, 128, 128), dtype=torch.float32, device="cuda")
        scheduler = torch.empty(2, dtype=torch.int32, device="cuda")
        buffers = dict(
            inputs, a_log=None, dt_bias=None, state_in=None, state_out=state, transition=None,
            work_items=torch.empty((heads, WORK_ITEM_FIELDS), dtype=torch.int32, device="cuda"),
            work_count=torch.empty(1, dtype=torch.int32, device="cuda"), scheduler=scheduler, scheduler_all=scheduler,
            workspace=torch.empty(tensormap_workspace_bytes(recompute, 1) // 8, dtype=torch.int64, device="cuda"),
        )
        device = current_device()
        stream = torch.cuda.current_stream(device).cuda_stream
        compile_args = dict(
            device=device, num_sm=multiprocessor_count(device), b_t=16, log_gate=True, safe_gate=True,
            gate_lower_bound=-5.0, use_qk_l2norm=True, use_beta_sigmoid=True, allow_neg_eigval=False,
        )
        if family == "gdn2":
            compile_args["beta_guard"] = False
        reference = dispatch.build_uncut_summary(**buffers, **compile_args, stream=stream)
        prepared = None
        if hasattr(dispatch, "prepare_dense_uncut_summary"):
            certificate = import_module(f"{namespace}.{family}_certified_recompute_f16")
            scratch = torch.empty(certificate.CertifiedRecomputeWorkspace("int32").size, dtype=torch.uint8, device="cuda")
            prepared = dispatch.prepare_dense_uncut_summary(scratch, buffers, reference, **compile_args, stream=stream)

        def run():
            stream = torch.cuda.current_stream(device).cuda_stream
            if prepared is None:
                dispatch.run_uncut_summary(reference, **buffers, stream=stream)
            else:
                prepared.run(scratch, buffers, stream=stream)
            return dict(final_state=state)

        return inputs, run

    if case in KDA_CASES:
        from cudnn.linear_attention.ops import kimi_delta_attention

        cfg = KDA_CASES[case]
        shape = (cfg.tokens, cfg.heads, 128)
        q, k, v = [normal(shape, 1.0, cfg.dtype) for _ in range(3)]
        g = torch.randn(shape, generator=generator, dtype=torch.float32).to(cfg.dtype)
        if cfg.gate == "mixed":
            g[:, ::2].fill_(-12.0)
        if cfg.gate == "weak":
            g.fill_(-12.0)
        beta = torch.rand(shape[:2], generator=generator, dtype=torch.float32).cuda()
        inputs = dict(q=q, k=k, v=v, g=g.cuda(), beta=beta, cu_seqlens=offsets(1, cfg.tokens))
        if cfg.seeded:
            inputs["initial_state"] = normal((1, cfg.heads, 128, 128), 0.05, torch.float32)

        def run():
            output, final_state = kimi_delta_attention(
                **inputs, output_final_state=cfg.seeded, use_qk_l2norm_in_kernel=True, safe_gate=True, gate_lower_bound=-5.0, plan_name="kda_frost"
            )
            return dict(output=output, final_state=final_state)

        return inputs, run

    if case in GDN2_CASES:
        from cudnn.linear_attention.ops import gated_delta_net_v2

        cfg = GDN2_CASES[case]
        shape = (cfg.tokens, cfg.heads, 128)
        q, k, v, beta = [normal(shape, 1.0, cfg.dtype) for _ in range(4)]
        w = torch.rand(shape, generator=generator).to(cfg.dtype).cuda()
        g = torch.full(shape, -2.0 if cfg.gate == "strong" else -8.0, dtype=torch.float32)
        if cfg.gate == "unsampled":
            # Keep most gates weak while the overlap hint's sampled entries are strong.
            g[:: cfg.tokens // 8, :, :4].zero_()
        inputs = dict(q=q, k=k, v=v, g=g.cuda(), beta=beta, w=w, cu_seqlens=offsets(1, cfg.tokens))
        if cfg.seeded:
            inputs["initial_state"] = normal((1, cfg.heads, 128, 128), 0.05, torch.float32)

        def run():
            output, final_state = gated_delta_net_v2(
                **inputs,
                output_final_state=cfg.seeded,
                use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=True,
                gate_lower_bound=-5.0,
                plan_name="gdn2_frost",
            )
            return dict(output=output, final_state=final_state)

        return inputs, run

    if case in GDN_INVERSE_CASES:
        from cudnn.frost.device import current_device
        from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
        from cudnn.linear_attention.frost.kernel import gdn_tinv_f16 as inverse

        tokens, heads, key_heads, width = 4096, 16, 4, 128
        k = torch.nn.functional.normalize(normal((tokens, key_heads, width), 1.0, torch.float32), dim=-1).to(torch.bfloat16)
        gate = (-0.01 - 0.15 * torch.rand((tokens, heads), generator=generator)).cuda()
        beta = (0.1 + 0.3 * torch.rand((tokens, heads), generator=generator)).cuda()
        inputs = dict(k=k, gate=gate, beta=beta, cu_seqlens=offsets(1, tokens))
        rows = inverse.tinv_rows(tokens, 1)
        block = inverse.CFG.B_T
        device = current_device()
        tinv = torch.full((rows, heads, block, block), -7, dtype=k.dtype, device=device)
        workspace = torch.empty(tensormap_workspace_bytes(inverse, 1, 1) // 8, dtype=torch.int64, device=device)
        row_table = torch.empty((rows, 4), dtype=torch.int32, device=device)
        row_count = torch.empty((1,), dtype=torch.int32, device=device)
        dense_options = {"dense_full_sequence": True} if GDN_INVERSE_CASES[case] else {}

        def run():
            inverse.chunk_gdn_tinv(
                **inputs,
                tinv=tinv,
                log_gate=True,
                workspace=workspace,
                row_table=row_table,
                row_count=row_count,
                device=device,
                stream=torch.cuda.current_stream(device).cuda_stream,
                **dense_options,
            )
            return dict(tinv=tinv)

        return inputs, run

    if case in SUMMARY_CASES:
        from cudnn.linear_attention.ops.gdn import gated_delta_net_summary
        from cudnn.linear_attention.ops.kda import kimi_delta_attention_summary

        tokens, width = 4096, 128
        kda = case == "kda-summary-4096-h24"
        key_heads, heads = (24, 24) if kda else (4, 16)
        g_shape = (tokens, heads, width) if kda else (tokens, heads)
        inputs = dict(
            k=normal((tokens, key_heads, width), 1.0),
            v=normal((tokens, heads, width), 0.5),
            g=(-0.01 - 0.24 * torch.rand(g_shape, generator=generator)).cuda(),
            beta=(0.05 + 0.8 * torch.rand((tokens, heads), generator=generator)).cuda(),
            cu_seqlens=offsets(1, tokens),
        )
        summary = kimi_delta_attention_summary if kda else gated_delta_net_summary
        plan = "kda_summary_frost" if kda else "gdn_summary_frost"

        def run():
            state, transition = summary(**inputs, use_qk_l2norm_in_kernel=True, plan_name=plan)
            return dict(final_state=state, transition=transition)

        return inputs, run

    if case == GDP_CASE:
        from cudnn.linear_attention.ops.gdp import gated_delta_product

        tokens, heads, updates = 8192, 16, 3
        inputs = dict(
            q=normal((tokens, heads, 128), 1.0),
            k=normal((tokens, updates, heads, 128), 1.0),
            v=normal((tokens, updates, heads, 64), 0.5),
            g=(-0.01 - 0.24 * torch.rand((tokens, heads), generator=generator)).cuda(),
            beta=(0.05 + 0.8 * torch.rand((tokens, updates, heads), generator=generator)).cuda(),
            cu_seqlens=offsets(1, tokens),
        )

        def run():
            output, state = gated_delta_product(**inputs, num_householder=updates, output_final_state=True, use_qk_l2norm_in_kernel=True, plan_name="gdp_frost")
            return dict(output=output, final_state=state)

        return inputs, run

    if case in MAMBA_SUMMARY_BWD_CASES:
        from cudnn.linear_attention.ops.mamba2 import mamba2_summary_bwd

        batch, heads, groups = 4, 18, 2
        length = MAMBA_SUMMARY_BWD_CASES[case]
        tokens = batch * length
        rng = torch.Generator(device="cuda").manual_seed(seed)

        def sample(shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng) / 8

        q = sample((tokens, groups, 128))
        dy = sample((tokens, heads, 64))
        a = -torch.ones(heads, device="cuda", dtype=torch.float32)
        dt = torch.rand((tokens, heads), device="cuda", dtype=torch.float32, generator=rng) * 3 - 5
        seed_state = sample((batch, heads, 64, 128)).float()
        inputs = dict(dy=dy, dt=dt, A=a, C=q, cu_seqlens=offsets(batch, length), d_final_state=seed_state)

        def run():
            return dict(d_initial_state=mamba2_summary_bwd(**inputs, plan_name="mamba2_summary_frost"))

        return inputs, run

    from cudnn.linear_attention.ops import mamba2

    cfg = MAMBA_CASES[case]
    total = cfg.batch * cfg.tokens
    x = normal((total, cfg.heads, 64), 0.125, cfg.dtype)
    b, c = [normal((total, cfg.groups, 128), 0.125, cfg.dtype) for _ in range(2)]
    dt = torch.full((total, cfg.heads), cfg.dt, dtype=torch.float32, device="cuda")
    a = torch.full((cfg.heads,), -0.75 if cfg.backward else -1.0, dtype=torch.float32, device="cuda")
    inputs = dict(x=x, dt=dt, A=a, B=b, C=c, cu_seqlens=offsets(cfg.batch, cfg.tokens))
    if not cfg.backward:

        def run():
            y, final_state, *context = mamba2(**inputs, output_context=cfg.context, plan_name="mamba2_frost")
            if cfg.context and not context[0].numel():
                raise ValueError("Mamba-2 did not produce the requested context")
            return dict(y=y, final_state=final_state)

    else:
        inputs["dy"] = normal(x.shape, 0.125, cfg.dtype)

        def run():
            outputs = torch.ops.cudnn.mamba2_bwd(**inputs, plan_name="mamba2_frost")
            names = ("dx", "ddt", "dA", "dB", "dC", "dD", "ddt_bias", "dz", "d_initial_state")
            return dict(zip(names, outputs, strict=True))

    return inputs, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*ALL_CASES, *REVERSE_SUMMARY_CASES), action="append", help="select one or more named cases")
    parser.add_argument("--matrix", choices=CASE_MATRICES, default="baseline", help="select a suite when --case is omitted")
    parser.add_argument("--reverse-summary-path", choices=("ordered", "prepared"), default="prepared", help="set the reverse-summary replay path")
    parser.add_argument("--list-cases", action="store_true", help="list cases in the selected suite and exit")
    parser.add_argument("--seed", type=int, default=SEED, help="seed for all input generators")
    parser.add_argument("--warmup", type=int, default=5, help="untimed graph replays per case")
    parser.add_argument("--samples", type=int, default=20, help="timed graph replays per case")
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 1:
        parser.error("warmup must be nonnegative and samples must be positive")
    cases = args.case or CASE_MATRICES[args.matrix]
    if args.list_cases:
        print(*cases, sep="\n")
        return

    import cudnn

    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    metadata = {
        "instrument": "CUDA Graph events, one replay per sample",
        "seed": args.seed,
        "cudnn_python": cudnn.__file__,
        "cudnn_backend": cudnn.backend_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
        "host": socket.gethostname(),
        "gpu": device.name,
        "compute_capability": [device.major, device.minor],
        "sm_count": device.multi_processor_count,
        "device_memory_bytes": device.total_memory,
    }
    print(json.dumps(metadata, sort_keys=True), flush=True)
    for case in cases:
        inputs, run = case_inputs(case, args.seed, reverse_summary_path=args.reverse_summary_path)
        before = tensor_records(inputs)
        result = measure(run, args.warmup, args.samples)
        if tensor_records(inputs) != before:
            raise ValueError(f"{case} changed its inputs")
        if case in REVERSE_SUMMARY_CASES:
            result["reverse_summary_path"] = args.reverse_summary_path
        print(json.dumps({"case": case, "inputs": before, **result}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
