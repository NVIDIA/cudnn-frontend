# Scaled Dot Product Attention Benchmark

## Introduction

This directory contains benchmarking tools for Scaled Dot Product Attention (SDPA) operations across various backends. The benchmarks target training use cases with support for causal masking and grouped query attention (GQA).

## Contents

- `Dockerfile` - Docker container setup for running benchmarks
- `benchmark_single_sdpa.py` - Single SDPA benchmark script
- `benchmark_nvfp4_qat_backward.py` - Triton NVFP4 QAT backward benchmark
- `benchmark_mxfp8_bwd_sm100_d128.py` - Compare SM100 / SM103 D128 MXFP8 backward with the cuDNN backend and FROST SM100 engine.
- `configs/` - Benchmark configuration files
  - `llama.py` - Llama 3.1 GQA benchmarks (causal + non-causal)
  - `dsv3.py` - DeepSeek V3 MLA benchmarks (asymmetric head dims, causal + non-causal)
  - `kimiK26.py` - Kimi-K2.6 MLA benchmarks (asymmetric head dims, causal + non-causal)
  - `wan22.py` - Wan 2.2 A14B video DiT self-attention benchmarks (bidirectional, no mask)
  - `ltx2.py` - LTX-2 video DiT self-attention benchmarks (bidirectional, no mask)
  - `gpt_oss.py` - GPT-OSS sliding-window-attention GQA benchmarks (causal, SWA=128)
  - `qwen35.py` - Qwen 3.5 GQA benchmarks (head_dim=256, causal, bf16 bidirectional — Blackwell fp8/fa4 limits)
  - `auto_regressive_dit.py` - Autoregressive video DiT (short Q, long cached KV, bf16/mxfp8, no_mask)
  - `kimi_k3.py` - Kimi K3 MLA benchmarks (96 heads, unabsorbed 192/128, NoPE)
  - `deepseek_v4.py` - DeepSeek-V4 shared-K=V MQA benchmarks (head_dim=512, SWA=128)
  - `context_parallel_a2a.py` - Per-rank THD attention of CP4 all-to-all context parallelism (64 x 8192-token causal batch, 8/2 heads per rank, d128/d256, bf16 and fp8)
  - `context_parallel_allgather.py` - Per-rank THD attention calls of load-balanced AllGather context parallelism (Q chunk vs gathered KV, bottom-right causal, d256)
- `runner.py` - Configuration-based benchmark runner
- `config_types.py` - Data types for benchmark configuration
- `charts.py` - Chart generation utilities
- `../results/` - Benchmark outputs (CSV and charts)

## Quick Start

### 1. Build Docker Container

```bash
docker build -t cudnn_attention_benchmark .

docker run -it --gpus all --rm cudnn_attention_benchmark
```

### 2. Run Benchmarks

```bash
# Run Llama 3.1 benchmark suite
python -m benchmark.attention_training.runner --config llama

# Run DeepSeek V3 benchmark suite
python -m benchmark.attention_training.runner --config dsv3

# Run Kimi-K2.6 benchmark suite
python -m benchmark.attention_training.runner --config kimiK26

# Run GPT-OSS benchmark suite (sliding window attention, W=128)
python -m benchmark.attention_training.runner --config gpt_oss

# Run Wan 2.2 A14B benchmark suite
python -m benchmark.attention_training.runner --config wan22

# Run LTX-2 benchmark suite
python -m benchmark.attention_training.runner --config ltx2

# Run Qwen 3.5 benchmark suite (cuDNN bf16 at head_dim=256)
python -m benchmark.attention_training.runner --config qwen35

# Run Autoregressive video DiT benchmark suite (short Q, long cached KV)
python -m benchmark.attention_training.runner --config auto_regressive_dit

# Run Kimi K3 benchmark suite (MLA, 96 heads)
python -m benchmark.attention_training.runner --config kimi_k3

# Run DeepSeek-V4 benchmark suite (shared-K=V MQA, head_dim=512)
python -m benchmark.attention_training.runner --config deepseek_v4

# Run the context-parallel THD suites (cuDNN legs, equal-length and ragged sequences)
python -m benchmark.attention_training.runner --config context_parallel_a2a
python -m benchmark.attention_training.runner --config context_parallel_allgather

# Dry run (show what would be executed)
python -m benchmark.attention_training.runner --config llama --dry-run

# Filter by backend
python -m benchmark.attention_training.runner --config llama --backend cudnn

# Filter by data type
python -m benchmark.attention_training.runner --config llama --dtype bfloat16
```

## Configuration-Based Benchmarking

### Creating Custom Configurations

1. Copy the template:
   ```bash
   cp configs/llama.py configs/my_config.py
   ```

2. Edit your config:
   ```python
   from ..config_types import ModelPreset, BenchmarkConfig

   MY_MODEL = ModelPreset(
       name="my_model",
       num_q_heads=32,
       num_kv_heads=8,
       head_dim=128,
   )

   CONFIG = BenchmarkConfig(
       name="my_benchmark",
       models=[MY_MODEL],
       seqlens=[(4096, 4096), (8192, 8192)],
       backends=["cudnn", "flash_attention_4"],
       data_types=["bfloat16", "fp8"],
       attn_masks=["top_left", "no_mask"],
       profile_pass="fwd",  # "fwd", "bwd", or "both"
       num_iterations=20,
   )
   ```

3. Run:
   ```bash
   python -m benchmark.attention_training.runner --config my_config
   ```

### Configuration Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `models` | List of `ModelPreset` to benchmark | Required |
| `seqlens` | List of `(q_seqlen, kv_seqlen)` tuples | Required |
| `backends` | Backends to compare | `["cudnn"]` |
| `data_types` | Data types to test | `["bfloat16"]` |
| `attn_masks` | Attention masks (`top_left`, `no_mask`) | `["top_left"]` |
| `profile_pass` | Which pass to profile (`fwd`, `bwd`, `both`) | `"fwd"` |
| `batch_size` | Batch size | `1` |
| `num_iterations` | Iterations per benchmark (the median drops the first 5) | `20` |
| `deterministic_bwd` | Deterministic modes for backward | `[False]` |
| `sliding_window_size` | Sliding window attention size (requires `top_left` mask) | `None` |
| `layout` | `bshd`, or `thd` for packed variable-length sequences (cuDNN legs, bf16/fp16/fp8; `batch_size` counts sequences, each `seqlens` entry is the longest) | `"bshd"` |
| `thd_min_fills` | THD only: shortest sequence as a fraction of the longest, one case per entry (`1.0` = equal lengths) | `[1.0]` |

### Model Presets

Standard model:
```python
LLAMA3_1 = ModelPreset(
    name="llama3.1",
    num_q_heads=64,
    num_kv_heads=8,
    head_dim=128,
)
```

Asymmetric head dimensions (DeepSeek V3):
```python
DSV3 = ModelPreset(
    name="dsv3",
    num_q_heads=128,
    num_kv_heads=128,
    head_dim_qk=192,  # Q/K head dimension
    head_dim_vo=128,  # V/O head dimension
)
```

Sliding window attention (GPT-OSS):
```python
GPT_OSS = ModelPreset(
    name="gpt_oss",
    num_q_heads=64,
    num_kv_heads=8,  # GQA with 8:1 ratio
    head_dim=64,
)

CONFIG = BenchmarkConfig(
    ...
    sliding_window_size=128,  # Look back 128 tokens from diagonal (requires top_left mask)
)
```

### Output

The runner produces (in `benchmark/results/`):
- **CSV**: `<config>_<timestamp>.csv` — one row per (backend, dtype, mask, seqlen, profile_pass, deterministic_bwd)
- **Charts**: Separate chart per mask type:
  - `<config>_top_left.webp` (causal)
  - `<config>_no_mask.webp` (non-causal)
  - `<config>_<mask>_det_overhead.webp` — bwd bf16 only, comparing deterministic vs non-deterministic for cuDNN and FAv4 side-by-side
- Main charts filter to `deterministic_bwd=False`; the det-overhead chart shows both modes
- Backend legends include the cuDNN backend version (e.g. `cudnn 9.22.0 (BF16)`)

## Single Benchmark Script

For running individual benchmarks. Unless `--skip_ref` is passed, the script
imports FlashAttention 4 (`flash_attn.cute`) as its reference and checks
non-FP8 results against it, so FlashAttention 4 must be installed and must
support the GPU (the Docker image above provides it). FlashAttention 4 does
not run on SM8x; add `--skip_ref` there.

For dense BF16/FP16, a backward-only run checks the forward output used to
prepare backward and the three input gradients. The CSV's `max_diff` is the
largest absolute difference across the checked tensors and iterations.
A skipped reference or a failed check produces `NaN` (an empty field in the runner CSV).
Timing can still succeed when reference validation fails.

FlashAttention counts window radii inclusively, so a width of W uses a
left radius of W−1 on its native causal diagonal. For a rectangular
top-left mask, the timed FlashAttention leg uses shifted radii when both
bounds are representable and reports an unsupported case otherwise.
The untimed FA4 reference can also reverse the sequence axes to check
these masks at their original lengths.

```bash
# cuDNN Frontend (BF16)
python benchmark_single_sdpa.py \
    --batch_size 1 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 8 --head_dim 128 \
    --sdpa_backend cudnn --data_type bfloat16 \
    --attn_mask top_left --fwd_bwd

# cuDNN OSS FROST engines (BF16) — same graph API, but the open-source
# CuTe-DSL kernels (cudnn.sdpa, routed via cudnn.engines) are pinned to
# serve the graph instead of the native cuDNN backend. Configurations no
# FROST engine covers exit with a dedicated "unsupported" code and are
# skipped by the runner/charts.
python benchmark_single_sdpa.py \
    --batch_size 1 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 8 --head_dim 128 \
    --sdpa_backend cudnn_oss --data_type bfloat16 \
    --attn_mask top_left --profile_pass fwd

# cuDNN Frontend (FP8)
python benchmark_single_sdpa.py \
    --batch_size 1 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 8 --head_dim 128 \
    --sdpa_backend cudnn --data_type fp8 \
    --attn_mask top_left --fwd_bwd

# cuDNN OSS FROST engines, FP8 or MXFP8 inputs with a block-scaled O epilogue
# (forward-only inference): `fp8_nvfp4` / `mxfp8_nvfp4` write O as FP4 (E2M1,
# two per byte) with one E4M3 scale per 16 head-dim elements, `fp8_mxfp8` /
# `mxfp8_mxfp8` write E4M3 O with one UE8M0 scale per 32, all into the extra
# `sf_o` output of `sdpa_fp8` / `sdpa_mxfp8` in the F8_128x4 atom order a
# block-scaled GEMM consumes directly. d = 128 only.
python benchmark_single_sdpa.py \
    --batch_size 1 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 8 --head_dim 128 \
    --sdpa_backend cudnn_oss --data_type fp8_nvfp4 \
    --attn_mask no_mask --profile_pass fwd
python benchmark_single_sdpa.py \
    --batch_size 1 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 8 --head_dim 128 \
    --sdpa_backend cudnn_oss --data_type mxfp8_mxfp8 \
    --attn_mask no_mask --profile_pass fwd

# cuDNN OSS FROST engine, MXFP8 causal forward that stops at the completed 32-token
# V scale block (sdpa_mxfp8 causal_exclude_own_block=32); compare with the same
# command without the flag. Forward only, d = 128.
python benchmark_single_sdpa.py \
    --batch_size 2 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 16 --num_kv_heads 16 --head_dim 128 \
    --sdpa_backend cudnn_oss --data_type mxfp8 \
    --attn_mask top_left --profile_pass fwd --causal_exclude_own_block 32

# cuDNN Frontend, packed THD: 64 sequences of 4096-8192 tokens (seeded), causal
python benchmark_single_sdpa.py \
    --batch_size 64 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 8 --num_kv_heads 2 --head_dim 128 \
    --sdpa_backend cudnn_auto --data_type bfloat16 \
    --attn_mask top_left --layout thd --thd_min_fill 0.5 --fwd_bwd

# FlashAttention 4
python benchmark_single_sdpa.py \
    --batch_size 1 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 8 --head_dim 128 \
    --sdpa_backend flash_attention_4 --data_type bfloat16 \
    --attn_mask top_left --fwd_bwd
```

Run `python benchmark_single_sdpa.py --help` for all options.

The experimental NVFP4 QAT backward API has a separate benchmark because its
fake-quantized STE contract is not interchangeable with regular SDPA:

```bash
python benchmark/attention_training/benchmark_nvfp4_qat_backward.py \
    --batch-size 1 --heads 16 --query-length 4096 --kv-length 4096
```

## Comparing With `test_repro --perf`

The benchmark script above is useful for standalone SDPA timing. To compare those numbers against the Python SDPA test harness, use `pytest ...::test_repro --perf`.

`--perf` enables timing-only execution for `test_repro`. In this mode, the test prints the median `graph.execute` time and skips the reference path so the measurement matches the benchmark workflow more closely.

### Timing Methods

- `--timing_method cupti`: Uses `torch.profiler` device time. This is the default and is the closest match to `benchmark_single_sdpa.py`.
- `--timing_method events`: Uses CUDA events for comparison.

### Example: Causal Training Case

```bash
# benchmark (CUPTI-style timing)
python benchmark/attention_training/benchmark_single_sdpa.py \
    --batch_size 1 --q_seqlen 8192 --kv_seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 8 --head_dim 128 \
    --sdpa_backend cudnn --data_type bfloat16 \
    --attn_mask top_left --skip_ref --fwd_bwd

# test_repro --perf (CUPTI by default)
pytest -vv -s test/python/sdpa/graph/test_mhas_v2.py::test_repro --perf --repro "{
    'data_type': 'torch.bfloat16',
    'is_infer': False,
    'is_padding': False, 'is_alibi': None, 'is_bias': None, 'is_dropout': None,
    'with_sink_token': False, 'with_score_max': False, 'with_score_sum_exp': False,
    'batches': 1, 'd_qk': 128, 'd_v': 128,
    's_q': 8192, 's_kv': 8192,
    'h_q': 64, 'h_k': 8, 'h_v': 8,
    'shape_q': (1, 64, 8192, 128), 'stride_q': (67108864, 128, 8192, 1),
    'shape_k': (1, 8, 8192, 128),  'stride_k': (8388608, 128, 1024, 1),
    'shape_v': (1, 8, 8192, 128),  'stride_v': (8388608, 128, 1024, 1),
    'shape_o': (1, 64, 8192, 128), 'stride_o': (67108864, 128, 8192, 1),
    'diag_align': 'cudnn.diagonal_alignment.TOP_LEFT',
    'right_bound': 0,
    'rng_data_seed': 42, 'rng_geom_seed': 42,
}"

# test_repro --perf with CUDA events instead of CUPTI
pytest -vv -s test/python/sdpa/graph/test_mhas_v2.py::test_repro --perf --timing_method events --repro "{
    'data_type': 'torch.bfloat16',
    'is_infer': False,
    'is_padding': False, 'is_alibi': None, 'is_bias': None, 'is_dropout': None,
    'with_sink_token': False, 'with_score_max': False, 'with_score_sum_exp': False,
    'batches': 1, 'd_qk': 128, 'd_v': 128,
    's_q': 8192, 's_kv': 8192,
    'h_q': 64, 'h_k': 8, 'h_v': 8,
    'shape_q': (1, 64, 8192, 128), 'stride_q': (67108864, 128, 8192, 1),
    'shape_k': (1, 8, 8192, 128),  'stride_k': (8388608, 128, 1024, 1),
    'shape_v': (1, 8, 8192, 128),  'stride_v': (8388608, 128, 1024, 1),
    'shape_o': (1, 64, 8192, 128), 'stride_o': (67108864, 128, 8192, 1),
    'diag_align': 'cudnn.diagonal_alignment.TOP_LEFT',
    'right_bound': 0,
    'rng_data_seed': 42, 'rng_geom_seed': 42,
}"
```

## Programmatic Usage

```python
from benchmark.attention_training import (
    BenchmarkRunner,
    BenchmarkConfig,
    ModelPreset,
    load_config,
)

# Load existing config
config = load_config("llama")

# Or create programmatically
config = BenchmarkConfig(
    name="custom",
    models=[ModelPreset("test", 64, 8, 128)],
    seqlens=[(4096, 4096)],
    backends=["cudnn"],
)

runner = BenchmarkRunner()
results = runner.run_config(config)
runner.save_csv(results, config)
```

## Supported Backends

| Backend | Description |
|---------|-------------|
| `cudnn` | cuDNN (native, via cuDNN Frontend) |
| `cudnn_oss` | cuDNN OSS FROST engines (open-source CuTe-DSL kernels, via cuDNN Frontend) |
| `cudnn_auto` | cuDNN Frontend default dispatch: the plan the heuristics pick (native or FROST), nothing deselected or pinned. Should match the faster of `cudnn` / `cudnn_oss`; see `python -m benchmark.heuristics_regret` |
| `flash_attention_4` | FlashAttention 4 |
| `flash_attention_3` | FlashAttention 3 |
| `pyt_flash_attention` | PyTorch FlashAttention |
| `pyt_cudnn` | PyTorch cuDNN backend |
| `pyt_efficient_attention` | PyTorch xFormers |

## Benchmark Results

Results are organized by `<config>/<gpu>/`. The plots compare cuDNN against FAv4 across BF16, MXFP8, and FP8 (cuDNN-only for FP8/MXFP8). Per-config layout:

The current drops include the `cudnn_oss` backend measured in the same run
and environment as the native rows. Configurations no FROST engine covers
(e.g. bwd passes on non-sm120 GPUs, sliding-window, d_qk > 512) are recorded
as skipped rather than failed; the charts omit their bars. Charts also carry
a dashed line per dtype at the dense-MMA peak for the GPU, computed at the
boost clock sampled during the measurement window (the `peak_mma_tflops`
CSV column).

```
results/<config>/<gpu>/
    <config>_<timestamp>.csv
    <config>_<mask>.webp                  # main fwd+bwd chart, non-deterministic only
    <config>_<mask>_det_overhead.webp     # bwd bf16: det vs non-det comparison
```

Runs were captured on H200, GB200, GB300 and RTX PRO 6000 Server Edition (GB300 results shown below).

### GB300 - Llama 3.1 Causal (top_left)
![Llama 3.1 Causal on GB300](results/llama3.1/gb300/llama3.1_top_left.webp)
- `batch=2; num_q_heads=64; num_kv_heads=8; head_dim=128`

### GB300 - Llama 3.1 Non-Causal (no_mask)
![Llama 3.1 Non-Causal on GB300](results/llama3.1/gb300/llama3.1_no_mask.webp)
- `batch=2; num_q_heads=64; num_kv_heads=8; head_dim=128`

### GB300 - DeepSeek V3 (MLA, asymmetric head dims)
![DeepSeek V3 Causal on GB300](results/dsv3/gb300/dsv3_top_left.webp)
![DeepSeek V3 Non-Causal on GB300](results/dsv3/gb300/dsv3_no_mask.webp)
- `batch=2; num_q_heads=128; num_kv_heads=128; head_dim_qk=192; head_dim_vo=128`

### GB300 - Kimi-K2.6 (MLA, asymmetric head dims)
![Kimi-K2.6 Causal on GB300](results/kimiK26/gb300/kimiK26_top_left.webp)
![Kimi-K2.6 Non-Causal on GB300](results/kimiK26/gb300/kimiK26_no_mask.webp)
- `batch=2; num_q_heads=64; num_kv_heads=64; head_dim_qk=192; head_dim_vo=128`

### GB300 - Wan 2.2 (video DiT, bidirectional)
![Wan 2.2 Non-Causal on GB300](results/wan22/gb300/wan22_no_mask.webp)
- `batch=1; num_q_heads=40; num_kv_heads=40; head_dim=128`

### GB300 - LTX-2 (video DiT, bidirectional)
![LTX-2 Non-Causal on GB300](results/ltx2/gb300/ltx2_no_mask.webp)
- `batch=1; num_q_heads=32; num_kv_heads=32; head_dim=128`

### GB300 - GPT-OSS (sliding window attention, W=128)
![GPT-OSS Causal on GB300](results/gpt_oss/gb300/gpt_oss_top_left.webp)
- `batch=2; num_q_heads=128; num_kv_heads=128; head_dim=64; sliding_window_size=128`

### GB300 - Qwen 3.5 (head_dim=256)
![Qwen 3.5 Causal on GB300](results/qwen35/gb300/qwen35_top_left.webp)
- `batch=2; num_q_heads=32; num_kv_heads=2; head_dim=256` — cuDNN BF16 at head_dim=256 on Blackwell

### GB300 - Autoregressive video DiT (short Q, long cached KV)
![Autoregressive DiT on GB300](results/auto_regressive_dit/gb300/auto_regressive_dit_no_mask.webp)
- `batch=1; num_q_heads=9; num_kv_heads=9; head_dim=128; s_q ∈ {985..8192}; s_kv=62208`
- Forward-only (autoregressive inference). cuDNN 9.30.0 with prefill split-K on bf16/fp8/mxfp8; FAv4 BF16 swept over `num_splits ∈ {1, 2, 4, 8, 16, 32}` with the best annotated on each bar (`ks=`). FAv4 FP8/MXFP8 are absent — the CuTe-DSL FAv4 build rejects those input types.
- Reproduce with `python -m benchmark.attention_training.bench_ar_dit_peak --out <path>`.

Results on other archs are available under the same layout at `results/<config>/`.

Inference-phase benchmarks (context vs generation decode, MTP widths,
cudnn vs the frontend's open-source engines) live in
[`../attention_inference/`](../attention_inference/README.md).
