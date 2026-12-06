# Attention Inference Benchmark

Benchmarks attention for **inference**, split into two phases (mirroring
forward/backward in `../attention_training`):

- **context** — prefill, in two kinds, both reported in **TFLOPS**:
  - *full*: `s_q == s_kv`, contiguous Q/K/V, compute-bound;
  - *chunked*: a small incoming chunk (512/1024 tokens) attends to a long
    cache (64k/128k) with bottom-right causal alignment.
- **generation** — decode: `q_tokens = 1 + MTP` new tokens (MTP 0–3) attend to
  a long cached KV. Bandwidth-bound; reported in **ms** and **GB/s** with
  **% of memory SOL** annotations (algorithmic-minimum bytes ÷ peak DRAM
  bandwidth).

## Backends

The configs sweep three cuDNN frontend paths:

| Backend | What it measures |
|---|---|
| `cudnn` | cuDNN frontend graph API, native backend engines only (heur A + FALLBACK; the FROST SDPA engines are deselected by name, since the SM100/SM120 f16 rows are default candidates), contiguous KV |
| `cudnn_auto` | the same graph with the frontend's **default dispatch**: no engine deselected or pinned, FROST opt-in unset, so graduated FROST rows compete through placement exactly as for a user; the plan the heuristics picked is recorded per case. Compare it with the faster of `cudnn` / `cudnn_oss` (`python -m benchmark.heuristics_regret`) |
| `cudnn_oss` | the same graph planned with `heur_mode.OPENSOURCE` and `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`: only the frontend's open-source engines (frost python engines + the backend's OSS candidates) may serve it; the winning plan is recorded per case |

Unsupported combinations are recorded (not hidden) and show up as blank slots
in the charts. Additional reference backends (`flashinfer`, `flash_mla`,
`b12x`, `flash_attention_4`) remain implemented in
`benchmark_single_attention.py` for ad-hoc runs via `--backend` -- on the
single-case script, or on the runner, where a backend the config does not
list runs alone over the config's models, shapes and (for the paged-KV
backends) `page_sizes`, e.g. `--config qwen35 --backend flashinfer --phase
generation` sweeps the Qwen 3.5 shards at pages 16 / 32 / 64. Cases, logs and
CSV rows use the effective backend page size: b12x paged GQA/shared-KV rounds
pages below 64 up to 64 and runs each resulting size once. Its 576-wide MLA
path retains the requested pages; its dense sliding-window GQA fallback runs
once without a page sweep.

CPU-only case-expansion and result-metadata tests:

```bash
python -m unittest discover -s benchmark/attention_inference/tests -v
```

## Batch-invariant SDPA against FlashInfer

`benchmark_batch_invariant_sdpa.py` times the `BATCH_INVARIANT` SDPA forward (`cudnn_bi`, every plan the note offers)
against FlashInfer's `batch_invariant=True` decode, paged prefill and ragged prefill wrappers (`flashinfer_bi`) on the
same tensors: decode at batch 1 to 64 over 8K to 128K keys, multi-token decode, prefill, batched, ragged and chunked
prefill. Both run as CUDA-graph replays in rotating rounds; the report gives each implementation's median time per call
and CV, and the median of the per-round ratios `cudnn_bi / flashinfer_bi` for the graph's first plan and its fastest
one. An implementation that declines a case is recorded, not timed.

```bash
python benchmark/attention_inference/benchmark_batch_invariant_sdpa.py
python benchmark/attention_inference/benchmark_batch_invariant_sdpa.py --cases 'decode_*' --head-dim 64 --page 1 --csv bi.csv
python benchmark/attention_inference/benchmark_batch_invariant_sdpa.py --kv ragged --cases 'ragged_*' 'prefill_*'
python benchmark/attention_inference/benchmark_batch_invariant_sdpa.py --kv-dtype e4m3 --capacity 4
```

## Model configs

| Config | Attention | Notes |
|---|---|---|
| `llama` | GQA d=128: 64/8 | bf16 + fp8 KV |
| `qwen35` | GQA d=256: 32/2 (TP shards 16/1, 8/1, 4/1) | wide-head GQA; bf16 + fp8 KV; requests pages 16 / 32 / 64 (`page_sizes`), with b12x using page 64 once |
| `gpt_oss` | GQA d=64 + per-head sinks: SWA-128 and full-attention layer types | bf16 + fp8 KV, page 16 |
| `deepseek_v4` | shared-K=V MQA, 64 or 128 q-heads, d=512 | official HF configs; dense core only (CSA/HCA pools out of scope) |
| `kimi_k3` | absorbed MLA, 96 heads, 576/512, scale 1/√192, page 32 | context swept but structurally unabsorbed at prefill → blank slots (see training suite) |
| `auto_regressive_dit` | dense 9/9, d=128, bidirectional | chunked AR steps live in the context phase's chunked kind |

Model dimensions come from the official HuggingFace configs. Every LLM model
is swept across tensor-parallel shards (**TP 1/2/4/8**, framework rules: q
heads divide evenly, kv heads divide or replicate) — the `-tpN` presets are
the per-GPU shapes deployments actually execute: few local heads, large
batches. The 9-head video DiT is not head-shardable and runs whole-model
(deployments use sequence/context parallelism there). Generation
additionally sweeps the KV-cache dtype (`kv_cache_dtypes`): this corresponds
to the fp8-KV-cache serving configuration, realized on the cudnn paths as
the full fp8 attention graph (q/k/v/o e4m3 with unit descales). Sinks
(`has_sink`) add per-head attention-sink logits (gpt-oss-style), in the bf16
and the fp8 graph alike.

**Serving form of the cuDNN call.** `kv_layouts=["dense", "paged"]` runs each
cudnn leg twice. `dense` is contiguous K/V. `paged` is what a serving stack
hands cuDNN (FlashInfer's cudnn backend): K/V in an HND page pool behind a
*shuffled* block table (a live cache is fragmented), per-request
`seq_len_q/kv` with a padding mask, and THD Q/O (ragged offsets) for a
prefill. `kv_min_fills=[1.0, 0.25]` adds decode batches whose caches differ in
length: each request's KV length is drawn (seeded) from
[0.25 * kv_len, kv_len] (batch > 1 only; the paged cudnn legs and flashinfer).
FLOPs and bytes are counted at each request's own lengths. The CSV carries
`kv_layout` and `kv_min_fill`, and the charts give those rows their own
clusters. `llama`, `qwen35`, `gpt_oss`, `deepseek_v4` and `kimi_k3` enable
both axes.

MLA models run **absorbed** in generation (`kind="mla_absorbed"`: K reads the
full record, V a leading slice of the *same* record, so KV bytes are counted
once) and **unabsorbed** in prefill — which is dense training-style attention
and lives in `../attention_training`.

## Usage

```bash
python -m benchmark.attention_inference.runner --list-configs
python -m benchmark.attention_inference.runner --config llama
python -m benchmark.attention_inference.runner --config kimi_k3 --dry-run
python -m benchmark.attention_inference.runner --config llama --backend cudnn_oss
python -m benchmark.attention_inference.runner --config llama --phase generation
python -m benchmark.attention_inference.runner --config serving_prefill --replot results/serving_prefill/<gpu>/serving_prefill_<ts>.csv
```

`--replot` redraws a config's charts from an existing results CSV without
benchmarking (e.g. after a chart-code change); they land in `--output-dir` or
the config's output dir.

Results are organized per architecture as `results/<config>/<gpu>/`, each
holding the CSV plus two charts: `<config>_context.webp` (subplots stacked by
prefill kind) and `<config>_generation.webp` (subplots stacked by MTP width).
Every expanded case owns an x slot whether or not it ran, so coverage gaps
are visible. Architectures are reported in isolation, never merged.

## Resuming a sweep

Pass `--checkpoint` with a new path to write successful results as cases complete.
After an interruption, add `--resume` to pick up from that checkpoint.

```bash
python -m benchmark.attention_inference.runner --config llama --backend cudnn --checkpoint llama.sqlite
python -m benchmark.attention_inference.runner --config llama --backend cudnn --checkpoint llama.sqlite --resume
```

The checkpoint is a SQLite file and has its own path. The runner retries failed
or interrupted cases and reuses successful cases with identical options. The final
CSV and charts include the current selection in sweep order, with one row per
case. Use the same GPU, benchmark source, software versions, and runtime settings
when resuming. The runner reports a mismatch before reusing any results.

## Measurement notes

- TFLOPS counts the QK and PV multiplies over each request's unmasked query/key pairs.
  Causal chunks and multi-token decode use bottom-right alignment. A causal window
  of width W includes at most W keys per query, including the diagonal.
- The default timing is the median of `num_iterations` profiler samples,
  each summing the matched CUDA kernel durations after an L2 flush. Setup and
  warmup happen outside the timed region.
- On the single-case script, `--graph_replay N` captures `N` cuDNN executions
  in one CUDA graph and uses CUDA events to report median time per execution
  during warm replay. Results are tagged `[graph-replay xN]`. Compare runs
  using the same timing mode.
- Peak-bandwidth table for % SOL lives in `benchmark_single_attention.py`
  (`PEAK_BW_GBPS`). GH200 uses the CUDA-reported memory clock and bus width for its
  HBM variant. Set `CUDNN_BENCH_PEAK_BW_GBPS=<GB/s>` to supply a peak explicitly.
- fp8 KV on the cudnn paths runs the fp8 attention graph (q/k/v e4m3, unit
  descales).
- cuDNN `sink_token` does not support s_q==1; sink decode rows on cudnn
  record that limitation.
