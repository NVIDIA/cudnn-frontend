# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Attention inference benchmark runner.

Expands an InferenceBenchmarkConfig into (model, phase, shape, backend) cases,
runs each in a subprocess (clean CUDA context, independent failures), collects
CSV results, and generates one chart per phase (context / generation).

Usage:
    python -m benchmark.attention_inference.runner --config llama
    python -m benchmark.attention_inference.runner --config kimi_k3 --dry-run
    python -m benchmark.attention_inference.runner --config deepseek_v4 --backend flashinfer
"""

import argparse
import itertools
import json
import logging
import os
import sqlite3
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .checkpoint import benchmark_environment as _benchmark_environment, checkpoint_case, open_checkpoint
from .config_types import BenchmarkResult, InferenceBenchmarkConfig, ModelPreset, attn_mask

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

# The backends whose generation phase reads a paged KV cache, and so sweep ``config.page_sizes``; the cudnn graph paths and fa4
# attend over dense K / V and take one case per shape at ``config.page_size``.
PAGED_BACKENDS = ("flashinfer", "flashinfer_fa2", "flashinfer_cudnn", "flash_mla", "b12x")
CUDNN_LEGS = ("cudnn", "cudnn_oss", "cudnn_auto")
# FlashInfer with a pinned attention backend: like the cudnn legs they sweep config.kv_layouts in both phases (a paged prefill
# reads the paged wrapper).
FI_PINNED_LEGS = ("flashinfer_fa2", "flashinfer_cudnn")


_META_FIELDS = ("cudnn_backend_version", "dsl_version", "host_build_ms", "host_exec_us", "oss_plans", "oss_plan_errors")


def kv_layouts_for(config, backend, phase, model=None) -> List[str]:
    """The cudnn legs sweep ``config.kv_layouts``; every other backend runs its native layout once (the paged-KV backends
    page their generation cache, except b12x's dense sliding-window GQA fallback; their prefill reads contiguous K/V)."""
    if backend in CUDNN_LEGS:
        return list(config.kv_layouts)
    if backend in FI_PINNED_LEGS:
        # Context sweeps FlashInfer's ragged and paged prefill; its generation always reads a paged cache.
        return list(config.kv_layouts) if phase == "context" else ["paged"]
    if backend == "b12x" and model is not None and model.kind == "gqa" and model.sliding_window_size:
        return ["dense"]
    return ["paged" if backend in PAGED_BACKENDS and phase == "generation" else "dense"]


def kv_min_fills_for(config, backend, kv_layout) -> List[float]:
    """Per-request KV lengths are wired for the paged cudnn legs and flashinfer; the rest run equal lengths."""
    if (backend in CUDNN_LEGS and kv_layout == "paged") or backend.startswith("flashinfer"):
        return list(config.kv_min_fills)
    return [1.0]


def _device_cc() -> tuple:
    try:
        import torch

        return torch.cuda.get_device_capability()
    except Exception:
        return (0, 0)


def _cudnn_total_q(config, case) -> Optional[str]:
    """The total-Q declaration a cudnn leg's graph carries; only a paged prefill declares one."""
    paged_prefill = case["phase"] == "context" and case.get("kv_layout") == "paged"
    return config.cudnn_context_total_q if case["backend"] in CUDNN_LEGS and paged_prefill else None


def backend_supported(backend: str, model: ModelPreset, phase: str, cc: tuple) -> Optional[str]:
    """Return a skip reason if this (backend, model, phase) is known-unsupported, else None.

    Only *structural* impossibilities are skipped here (wrong arch, kernels
    that do not exist). Anything a backend might plausibly run is attempted so
    genuine NOT_SUPPORTED errors are recorded in the CSV instead of silently
    dropped.
    """
    if backend == "b12x":
        if cc[0] != 12:
            return "b12x targets SM12x only"
    if backend == "flash_mla":
        if cc[0] not in (9, 10):
            return "flash_mla targets SM90/SM100 only"
        if model.kind != "mla_absorbed":
            return "flash_mla only serves absorbed-MLA shapes"
        if phase != "generation":
            return "flash_mla benchmarked for generation only"
    if backend == "flash_attention_4":
        if cc[0] not in (9, 10, 11):
            return "fa4 supports cc 9.x/10.x/11.x"
        if model.kind == "mla_absorbed":
            return "fa4 dense path has no shared-KV MLA contract"
    if model.kind == "mla_absorbed" and model.head_dim_qk != model.head_dim_vo and phase == "context":
        # True latent absorption (e.g. Kimi K3 576/512) only exists at decode;
        # prefill runs unabsorbed — that's the training suite's config.
        # Shared-K=V MQA with equal dims (DeepSeek-V4) prefills as-is and runs.
        return "context phase for latent-absorbed MLA runs unabsorbed (see training suite prefill)"
    return None


def _case_command(case):
    config, model = case["config"], case["model"]
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_single_attention.py")
    cmd = [
        sys.executable,
        script,
        "--phase",
        case["phase"],
        "--backend",
        case["backend"],
        "--batch_size",
        str(case["batch_size"]),
        "--q_tokens",
        str(case["q_tokens"]),
        "--kv_len",
        str(case["kv_len"]),
        "--num_q_heads",
        str(model.num_q_heads),
        "--num_kv_heads",
        str(model.num_kv_heads),
        "--head_dim_qk",
        str(model.head_dim_qk),
        "--head_dim_vo",
        str(model.head_dim_vo),
        "--kind",
        model.kind,
        "--page_size",
        str(case.get("page_size", config.page_size)),
        "--data_type",
        case["data_type"],
        "--kv_cache_dtype",
        case["kv_cache_dtype"],
        "--num_iterations",
        str(config.num_iterations),
        "--num_warmup_iterations",
        str(config.num_warmup_iterations),
        "--kv_layout",
        case.get("kv_layout", "dense"),
        "--kv_min_fill",
        str(case.get("kv_min_fill", 1.0)),
        "--q_min_fill",
        str(case.get("q_min_fill", 1.0)),
        "--cudnn_total_q",
        config.cudnn_context_total_q,
    ]
    if case["phase"] == "context" and config.context_causal:
        cmd.append("--causal")
    if model.sliding_window_size:
        cmd += ["--sliding_window_size", str(model.sliding_window_size)]
    if model.sm_scale is not None:
        cmd += ["--sm_scale", str(model.sm_scale)]
    if model.has_sink:
        cmd.append("--has_sink")
    if case["backend"] == "cudnn_oss" and case.get("oss_plans", 0) > 1:
        cmd += ["--oss_plans", str(case["oss_plans"])]
    return cmd


def _case_identity(case) -> str:
    # The command captures every option the worker receives, including options
    # absent from the CSV. The config and model identify the row labels.
    return json.dumps([case["config"].name, asdict(case["model"]), _case_command(case)[2:]], sort_keys=True)


class InferenceBenchmarkRunner:
    def __init__(self, verbose: bool = True, oss_plans: int = 0):
        self.verbose = verbose
        self.oss_plans = oss_plans

    @staticmethod
    def page_sizes_for(config: InferenceBenchmarkConfig, backend: str, model: Optional[ModelPreset] = None) -> List[int]:
        """Generation pages, deduplicated after applying the model's backend layout constraints.

        Without a model, return the requested backend axis. Case expansion supplies
        the model so subprocess arguments, logs and result rows use effective sizes.
        """
        pages = config.page_sizes if backend in PAGED_BACKENDS and config.page_sizes else [config.page_size]
        if backend == "b12x" and model is not None:
            # Match setup_b12x: sliding-window GQA uses contiguous K/V; d576 MLA
            # honors the requested page; the remaining paged paths require >=64.
            if model.kind == "gqa" and model.sliding_window_size:
                return [config.page_size]
            if not (model.kind == "mla_absorbed" and model.head_dim_qk == 576):
                pages = [max(int(p), 64) for p in pages]
        return list(dict.fromkeys(int(p) for p in pages))

    def expand_config(self, config: InferenceBenchmarkConfig) -> Iterator[Dict[str, Any]]:
        for model in config.models:
            for backend in config.backends:
                for data_type in config.data_types:
                    for kv_layout in kv_layouts_for(config, backend, "context"):
                        for s_q, s_kv in [(s, s) for s in config.context_seqlens] + list(config.context_chunked_shapes):
                            yield {
                                "config": config,
                                "model": model,
                                "backend": backend,
                                "data_type": data_type,
                                "kv_cache_dtype": data_type,
                                "phase": "context",
                                "batch_size": config.context_batch_size,
                                "q_tokens": s_q,
                                "kv_len": s_kv,
                                "page_size": config.page_size,
                                "kv_layout": kv_layout,
                                "kv_min_fill": 1.0,
                            }
                        for cc_case in config.context_cases:
                            yield {
                                "config": config,
                                "model": model,
                                "backend": backend,
                                "data_type": data_type,
                                "kv_cache_dtype": data_type,
                                "phase": "context",
                                "batch_size": cc_case["batch_size"],
                                "q_tokens": cc_case["q_tokens"],
                                "kv_len": cc_case["kv_len"],
                                "page_size": cc_case.get("page_size", config.page_size),
                                "kv_layout": kv_layout,
                                "kv_min_fill": cc_case.get("kv_min_fill", 1.0),
                                "q_min_fill": cc_case.get("q_min_fill", 1.0),
                            }
                    for kv_layout in kv_layouts_for(config, backend, "generation", model):
                        for q_tokens, kv_len in config.generation_shapes:
                            for batch in config.generation_batch_sizes:
                                # mixed cache lengths need a batch to mix
                                fills = kv_min_fills_for(config, backend, kv_layout) if batch > 1 else [1.0]
                                for kv_dtype, page_size, fill in itertools.product(config.kv_cache_dtypes, self.page_sizes_for(config, backend, model), fills):
                                    yield {
                                        "config": config,
                                        "model": model,
                                        "backend": backend,
                                        "data_type": data_type,
                                        "kv_cache_dtype": kv_dtype,
                                        "phase": "generation",
                                        "batch_size": batch,
                                        "q_tokens": q_tokens,
                                        "kv_len": kv_len,
                                        "page_size": page_size,
                                        "kv_layout": kv_layout,
                                        "kv_min_fill": fill,
                                    }

    def run_single(self, case: Dict[str, Any], cc: tuple) -> BenchmarkResult:
        config: InferenceBenchmarkConfig = case["config"]
        model: ModelPreset = case["model"]
        base = dict(
            config_name=config.name,
            model_name=model.name,
            phase=case["phase"],
            backend=case["backend"],
            data_type=case["data_type"],
            kv_cache_dtype=case["kv_cache_dtype"],
            batch_size=case["batch_size"],
            q_tokens=case["q_tokens"],
            kv_len=case["kv_len"],
            num_q_heads=model.num_q_heads,
            num_kv_heads=model.num_kv_heads,
            head_dim_qk=model.head_dim_qk,
            head_dim_vo=model.head_dim_vo,
            kind=model.kind,
            sliding_window_size=model.sliding_window_size,
            page_size=case.get("page_size", config.page_size),
            num_iterations=config.num_iterations,
            kv_layout=case.get("kv_layout", "dense"),
            kv_min_fill=case.get("kv_min_fill", 1.0),
            attn_mask=attn_mask(case["phase"], config.context_causal, case["q_tokens"], case["kv_len"], model.sliding_window_size),
            has_sink=model.has_sink,
            q_min_fill=case.get("q_min_fill", 1.0),
            cudnn_total_q=_cudnn_total_q(config, case),
        )

        skip = backend_supported(case["backend"], model, case["phase"], cc)
        if skip:
            return BenchmarkResult(**base, time_ms=float("inf"), tflops=0.0, gbps=0.0, sol_pct=None, success=False, error_message=f"SKIPPED: {skip}")

        cmd = _case_command(case)

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
            line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT,")), None)
            if proc.returncode != 0 or line is None:
                tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-12:])
                return BenchmarkResult(**base, time_ms=float("inf"), tflops=0.0, gbps=0.0, sol_pct=None, success=False, error_message=tail[-1500:])
            _, ms, tflops, gbps, sol, gpu, detail = line.split(",", 6)
            meta = next((json.loads(l[5:]) for l in proc.stdout.splitlines() if l.startswith("META,")), {})
            return BenchmarkResult(
                **{**base, **{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in meta.items() if k in _META_FIELDS}},
                time_ms=float(ms),
                tflops=float(tflops),
                gbps=float(gbps),
                sol_pct=float(sol) if sol else None,
                success=True,
                gpu_name=gpu,
                backend_detail=detail,
            )
        except subprocess.TimeoutExpired:
            return BenchmarkResult(**base, time_ms=float("inf"), tflops=0.0, gbps=0.0, sol_pct=None, success=False, error_message="timeout")

    def run_config(self, config, filter_backend=None, filter_model=None, filter_phase=None, *, checkpoint=None, resume=False) -> List[BenchmarkResult]:
        if resume and checkpoint is None:
            raise ValueError("resume requires a checkpoint path")
        cases = [dict(c, oss_plans=self.oss_plans) for c in self.expand_config(config)]
        if filter_backend:
            cases = [c for c in cases if c["backend"] == filter_backend]
        if filter_model:
            cases = [c for c in cases if filter_model in c["model"].name]
        if filter_phase:
            cases = [c for c in cases if c["phase"] == filter_phase]
        if checkpoint is None or not cases:
            return self._run_cases(config.name, [(None, case) for case in cases], _device_cc())

        unique_cases = {}
        for case in cases:
            unique_cases.setdefault(_case_identity(case), case)
        environment = _benchmark_environment()
        with open_checkpoint(checkpoint, environment, resume) as db:
            return self._run_cases(config.name, list(unique_cases.items()), tuple(environment["capability"]), db)

    def _run_cases(self, config_name, cases, cc, checkpoint=None) -> List[BenchmarkResult]:
        logger.info(f"Running {len(cases)} cases from config '{config_name}' (cc {cc[0]}.{cc[1]})")
        results = []
        for i, (key, case) in enumerate(cases, 1):
            m = case["model"]
            kvd = "" if case["kv_cache_dtype"] == case["data_type"] else f" | kv={case['kv_cache_dtype']}"
            pg = f" | page={case['page_size']}" if case["phase"] == "generation" and case["backend"] in PAGED_BACKENDS else ""
            if case["backend"] in CUDNN_LEGS and case.get("kv_layout") == "paged":
                pg += " | paged"
            if case.get("kv_min_fill", 1.0) < 1.0:
                pg += f" | kv_fill={case['kv_min_fill']:g}"
            if case.get("q_min_fill", 1.0) < 1.0:
                pg += f" | q_fill={case['q_min_fill']:g}"
            logger.info(
                f"[{i}/{len(cases)}] {m.name} | {case['phase']} | b={case['batch_size']} "
                f"q={case['q_tokens']} kv={case['kv_len']} | {case['backend']} | {case['data_type']}{kvd}{pg}"
            )
            if checkpoint is None:
                r = self.run_single(case, cc)
            else:
                r, reused = checkpoint_case(checkpoint, key, lambda: self.run_single(case, cc))
                if reused:
                    logger.info("  -> reused checkpoint")
            results.append(r)
            if r.success:
                sol = f", {r.sol_pct:.0f}% mem-SOL" if r.sol_pct else ""
                metric = f"{r.tflops:.0f} TFLOPS" if r.phase == "context" else f"{r.gbps:.0f} GB/s{sol}"
                logger.info(f"  -> {r.time_ms:.3f} ms ({metric}) [{r.backend_detail}]")
            else:
                logger.warning(f"  -> FAILED: {((r.error_message or '').strip().splitlines() or ['(no error message)'])[-1][:140]}")
        return results

    def results_to_dataframe(self, results):
        import pandas as pd

        return pd.DataFrame([asdict(r) for r in results])

    def save_csv(self, results, config, output: Optional[Path] = None, *, checkpoint: Optional[Path] = None) -> Path:
        df = self.results_to_dataframe(results)
        if output is None:
            outdir = Path(config.output_dir)
            outdir.mkdir(parents=True, exist_ok=True)
            output = outdir / f"{config.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        if checkpoint is not None and Path(output).exists() and Path(output).samefile(checkpoint):
            raise ValueError("--checkpoint and the CSV output must use different paths")
        df.to_csv(output, index=False)
        logger.info(f"Saved {len(df)} rows to {output}")
        return output


def main():
    parser = argparse.ArgumentParser(description="Attention inference benchmark runner")
    parser.add_argument("--config", required=False, help="config module name under configs/")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--backend", dest="filter_backend")
    parser.add_argument("--filter", dest="filter_model")
    parser.add_argument("--phase", dest="filter_phase", choices=["context", "generation"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="save completed cases to a SQLite checkpoint")
    parser.add_argument("--resume", action="store_true", help="reuse successful cases from an existing --checkpoint")
    parser.add_argument("--output-dir", type=Path, help="override config.output_dir (CSV + charts land here)")
    parser.add_argument("--no-chart", action="store_true")
    parser.add_argument("--oss-plans", type=int, default=0, metavar="K", help="cudnn_oss rows: also time the first K FROST plans (oss_plans column)")
    parser.add_argument(
        "--replot",
        type=Path,
        metavar="CSV",
        help="redraw the config's charts from an existing results CSV (no benchmarking; charts land in --output-dir or config.output_dir)",
    )
    parser.add_argument("--list-configs", action="store_true")
    args = parser.parse_args()

    from .configs import list_configs, load_config

    if args.list_configs:
        print("Available configurations:")
        for name in list_configs():
            print(f"  {name}")
        return
    if not args.config:
        parser.error("--config is required")

    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint is not None and args.output is not None:
        same_file = args.checkpoint.exists() and args.output.exists() and args.output.samefile(args.checkpoint)
        if args.checkpoint.resolve() == args.output.resolve() or same_file:
            parser.error("--checkpoint and --output must use different paths")

    config = load_config(args.config)
    if args.output_dir:
        config.output_dir = str(args.output_dir)
    if args.filter_backend and args.filter_backend not in config.backends:
        # a backend the config does not list (a paged-KV reference backend on a cudnn-only config) runs ALONE over the
        # config's models, shapes and page sizes; a listed one is filtered as before
        logger.info(f"backend '{args.filter_backend}' is not in config '{config.name}' ({config.backends}); running it alone over the config's axes")
        config.backends = [args.filter_backend]
    if args.replot:
        import pandas as pd

        from .charts import generate_charts

        for path in generate_charts(pd.read_csv(args.replot), config):
            logger.info(f"Chart: {path}")
        return

    runner = InferenceBenchmarkRunner(oss_plans=args.oss_plans)

    if args.dry_run:
        cases = list(runner.expand_config(config))
        if args.filter_backend:
            cases = [c for c in cases if c["backend"] == args.filter_backend]
        if args.filter_model:
            cases = [c for c in cases if args.filter_model in c["model"].name]
        if args.filter_phase:
            cases = [c for c in cases if c["phase"] == args.filter_phase]
        print(f"Would run {len(cases)} cases from '{config.name}':")
        for i, c in enumerate(cases, 1):
            pg = f" | page={c['page_size']}" if c["phase"] == "generation" and c["backend"] in PAGED_BACKENDS else ""
            if c["backend"] in CUDNN_LEGS and c.get("kv_layout") == "paged":
                pg += " | paged"
            if c.get("kv_min_fill", 1.0) < 1.0:
                pg += f" | kv_fill={c['kv_min_fill']:g}"
            print(f"  [{i}] {c['model'].name} | {c['phase']} | b={c['batch_size']} q={c['q_tokens']} kv={c['kv_len']} | {c['backend']} | {c['data_type']}{pg}")
        return

    try:
        results = runner.run_config(config, args.filter_backend, args.filter_model, args.filter_phase, checkpoint=args.checkpoint, resume=args.resume)
        if results:
            runner.save_csv(results, config, args.output, checkpoint=args.checkpoint)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        if args.checkpoint is None:
            raise
        parser.error(str(exc))
    if not results:
        print("No results", file=sys.stderr)
        sys.exit(1)

    if not args.no_chart:
        try:
            from .charts import generate_charts

            for path in generate_charts(runner.results_to_dataframe(results), config):
                logger.info(f"Chart: {path}")
        except Exception as e:
            logger.warning(f"Chart generation failed: {e}")


if __name__ == "__main__":
    main()
