# Linear Attention Benchmark

## Introduction

This directory contains benchmarking tools for linear attention operations (GDN/KDA/GDN-2/GDP/Mamba-2) across various backends. The benchmarks target training use cases with support for forward and backward passes.

## Contents

- `Dockerfile` - Docker container setup for running benchmarks
- `benchmark_single_linear_attention.py` - Single linear attention benchmark script
- `benchmark_frost_replay.py` - Matched public KDA, GDN-2, and Mamba-2 CUDA Graph timings with input and output hashes
- `plot_results.py` - Renders the charts under `results/` from a sweep CSV
- `steep_decay/` - Standalone GDN-2 steep-decay reproduction and its summary script (see its notes)
- `results/<variant>/<gpu>/` - Dated sweep CSVs and the charts rendered from them

## Quick Start

### 1. Build Docker Container

```bash
docker build -t cudnn_linear_attention_benchmark .

docker run -it --gpus all --rm cudnn_linear_attention_benchmark
```

### 2. Run Benchmarks

```bash
# cuDNN Frontend (BF16, GDN, forward + backward)
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 16 --num_kv_heads 64 --head_dim 128 \
    --la_backend cudnn --variant gdn --data_type bfloat16 \
    --skip_ref --fwd_bwd

# cuDNN Frontend (KDA, backward pass only)
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 16 --num_kv_heads 16 --head_dim 128 \
    --la_backend cudnn --variant kda --data_type bfloat16 \
    --skip_ref --profile_pass bwd

# cuDNN Frontend (GDN-2, forward pass)
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 16 --num_kv_heads 16 --head_dim 128 \
    --la_backend cudnn --variant gdn2 --data_type bfloat16 \
    --skip_ref --profile_pass fwd

# cuDNN Frontend (GDP, n Householder sub-tokens per token; q / k / v are column slices of one
# [V | K | Q] projection buffer, k / v token-major [T, n, H, D], beta [T, n, HO])
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 64 --head_dim_qk 128 --head_dim_vo 64 \
    --la_backend cudnn --variant gdp --num_householder 3 --data_type bfloat16 \
    --skip_ref --fwd_bwd

# cuDNN Frontend (Mamba-2 SSD: dt is the decay exponent and the write strength; B / C at the
# group count, x at the head count; state dim N = 128, head dim P = 64)
python benchmark_single_linear_attention.py \
    --batch_size 4 --seqlen 8192 \
    --num_q_heads 8 --num_kv_heads 64 --head_dim_qk 128 --head_dim_vo 64 \
    --la_backend cudnn --variant mamba2 --data_type bfloat16 \
    --skip_ref --fwd_bwd

# GQA (q-heads grouped over v-heads, backward pass only)
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 64 --num_kv_heads 8 --head_dim_qk 128 --head_dim_vo 128 \
    --la_backend cudnn --variant gdn --data_type bfloat16 \
    --skip_ref --profile_pass bwd

# FLA (flash-linear-attention) comparison point
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 16 --num_kv_heads 64 --head_dim 128 \
    --la_backend fla --variant gdn --data_type bfloat16 \
    --skip_ref --fwd_bwd

# FlashQLA (TileLang) comparison point (gdn variant only)
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 16 --num_kv_heads 64 --head_dim 128 \
    --la_backend flash_qla --variant gdn --data_type bfloat16 \
    --skip_ref --fwd_bwd

# FlashKDA comparison point (kda variant only, forward only, bf16)
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 32 --num_kv_heads 32 --head_dim 128 \
    --la_backend flash_kda --variant kda --data_type bfloat16 \
    --skip_ref

# mamba_ssm comparison point (mamba2 variant only; B / C at the group count)
python benchmark_single_linear_attention.py \
    --batch_size 4 --seqlen 8192 \
    --num_q_heads 8 --num_kv_heads 64 --head_dim_qk 128 --head_dim_vo 64 \
    --la_backend mamba_ssm --variant mamba2 --data_type bfloat16 \
    --skip_ref --fwd_bwd

# Input initial state and dump state for every chunk
python benchmark_single_linear_attention.py \
    --batch_size 1 --seqlen 8192 \
    --num_q_heads 16 --num_kv_heads 64 --head_dim 128 \
    --la_backend cudnn --variant gdn --data_type bfloat16 \
    --skip_ref --fwd_bwd --initial_state --store_on
```

Run `python benchmark_single_linear_attention.py --help` for all options.

Every variant, except Mamba-2, applies the q/k L2 normalization; pass `--no_qk_l2norm` to opt out.

The decay gates are all ones (alpha = 1, log gate 0) for every variant and backend, so the measured schedule does not depend on the input draw; kda and gdn2 feed the raw safe-gate logit of that gate, whose in-kernel `lower_bound * sigmoid` transform reproduces alpha = 1 exactly in fp32. The write strengths (beta, and w for GDN-2) stay random.  Mamba-2 feeds a raw dt of -30 (A = -1, zero dt_bias): softplus makes dt vanish, so its decay exp(A dt) is 1 in fp32 as well.

### FROST recurrent attention replay

The default `benchmark_frost_replay.py` suite times seedless BF16 cases. It measures KDA prefill
with 12 heads and 128 key and value channels at 2,048 tokens and at 4,095
tokens with mixed head decay and a partial final tile. It measures GDN-2
prefill at 2,048 and 8,192 tokens with 16 heads, 128 key and value channels, and
strong, weak, or weak decay outside the sampled entries. It also measures
Mamba-2 prefill at `[1, 8192]` with 16 heads and 2 groups and standalone
backward at `[4, 2048]` with 64 heads and 8 groups. Both Mamba-2 cases use a
key width of 128 and a value width of 64.

Build and select each revision with the same runtime dependencies. Run the same
script by absolute path against each installation in fresh processes on the same
idle GPU, in stock, candidate, stock order. Confirm `cudnn_python` in each report
points to the intended build and match the input hashes before comparing timings.

```bash
python benchmark/linear_attention/benchmark_frost_replay.py --warmup 5 --samples 20
```

Each JSON line for a case contains the warmup count, individual CUDA-event
samples, median and p95 in microseconds, and SHA-256 hashes of the tensor bytes. The
script excludes input generation, compilation, capture, and correctness checks
from timing. It checks that captured and eager output bytes match on each build
and that inputs remain unchanged. Compare output hashes between builds as a
separate check. Pass `--case` repeatedly to select a subset, for example
`--case gdn2-8192-unsampled --case mamba2-backward`.

The optional risk suite exercises these additional dispatch and input regimes.

- **Mamba-2.** Weak decay and saved forward context at 8,192 tokens, a long
  16,384-token forward chain with 8 heads, and backward controls using FP16 or
  a partial final tile. Context cases time the export and hash the forward
  outputs. The Mamba-2 regression tests check the backward use of the opaque
  context.
- **KDA.** Strong, weak, and mixed head decay for 12-head chains and for
  24-head chains at 2,516 and 2,517 tokens. The neighboring lengths check that
  guarded BF16 inputs retain the chain across the shape-only value-split
  crossover on a 148-SM B200. The seeded 24-head cases exercise BF16 and FP16
  prepared value-split dispatch with a final state.
- **GDN-2.** Lengths near 2,048 and 8,192 tokens, 15 and 17 heads beside the
  16-head case, FP16 and seeded cases, and seeded 24-head cases with value-split
  geometry. The weak-decay cases include an input whose slow channels a sparse
  gate sample can miss. Compare each gate distribution separately to detect
  data-dependent latency changes.

```bash
python benchmark/linear_attention/benchmark_frost_replay.py --matrix risk --list-cases
python benchmark/linear_attention/benchmark_frost_replay.py \
  --case kda-2516-weak-h24 --case kda-2517-weak-h24 \
  --case gdn2-2048-weak --case gdn2-2048-unsampled \
  --case mamba2-forward-long-low-heads-weak --warmup 5 --samples 30
```

Use `--matrix all` to include the default and additional cases. Use the same
`--seed` in every arm when repeating a comparison on different input draws.

### Prepared reverse summaries on B200

The `reverse-summary` matrix covers one 4,096-token BF16 sequence with 24
KDA or 16 GDN-2 heads and 128 key and value channels. It uses explicit
`[0, 4096]` offsets and measures the standalone state-only reverse-summary
launchers. The ordered path runs the full reverse recurrence. The prepared
path includes the certificate work and the stream synchronization in the
timed graph replay. Strong decay uses raw gate logits of `+1` for KDA and
`-2` for GDN-2. Weak decay uses `-12` for both.

Use a B200 with at least 144 SMs and run on the same idle GPU throughout the
comparison. Match the input and output hashes across arms. The prepared arm
also compares its captured output against the eager ordered output.

```bash
for path in ordered prepared ordered; do
  python benchmark/linear_attention/benchmark_frost_replay.py \
    --matrix reverse-summary --reverse-summary-path "$path" --warmup 5 --samples 30
done
```

### Packed-ragged KDA schedule

`benchmark_kda_e2e.py --ragged-suite` exercises packed batches whose declared
`B * H` tile count can hide a long-sequence tail. A KDA plan the ordinary
selector leaves uncut carries the device-side length-rule piece table as a
second launch group, and the gate of its first kernel takes that group when
the sequences it would cut fill at most half the SMs with their tiles and the
cut halves the longest item (`forward_schedule` / `backward_schedule` read
`device`). Sequences of at most 16384 tokens remain one piece; longer
sequences use three or more pieces, up to the count that keeps one sequence's
heads in one wave (no group above a third of the SMs in heads).

The schedule changes plan selection only. It does not change the public KDA
API, arithmetic, checkpoint format, or the `batch_invariant=True` contract.
The piece table reads the actual `cu_seqlens` on the device, so runtime lengths
do not enter the compile key and no device-to-host read is required.

```bash
python benchmark_kda_e2e.py \
  --ragged-suite --heads 32 --checkpoint 0 \
  --json /tmp/kda_ragged.json

# Diagnostic controls: keep the same inputs and force uncut or four pieces.
python benchmark_kda_e2e.py \
  --ragged-suite --heads 32 --checkpoint 0 --force-pieces 0 \
  --json /tmp/kda_ragged_uncut.json
python benchmark_kda_e2e.py \
  --ragged-suite --heads 32 --checkpoint 0 --force-pieces 4 \
  --json /tmp/kda_ragged_four_pieces.json
```

## Supported Backends

| Backend | Description |
|---------|-------------|
| `cudnn` | cuDNN (native, via the cuDNN Frontend torch custom ops) |
| `fla`   | FLA (flash-linear-attention, Triton; `gdn`, `kda`, `gdn2`, `gdp`, and `mamba2` through `chunk_simple_gla` with the Mamba-2 pre-scaling of k by dt and g = A dt) |
| `flash_qla` | FlashQLA (TileLang fused GDN kernels, `gdn` variant only) |
| `flash_kda` | FlashKDA (`kda` forward variant only) |
| `mamba_ssm` | mamba_ssm (the reference Mamba-2 SSD Triton kernel `mamba_chunk_scan_combined`, `mamba2` variant only; takes B / C at the group count natively, chunk size 128) |

The cuDNN backend routes through the pygraph engines: FROST (Cutlass DSL) on SM100-SM103 and SM107, the cuTile engines elsewhere. `gdn2`, `gdp` and `mamba2` are FROST-only.

Default head counts are per variant: `kda` 96, `gdp` 40, 64 otherwise (`gdn`, `gdn2`, and the `mamba2` x heads; Mamba-2's B / C default to 8 groups, `--num_q_heads` being the group count; GDN's q / k heads default to 16, one per 4 value heads).  For Mamba-2 only, `--d_skip` adds the Mamba-2 D skip (`y += D x`, a per-head `D`; `--d_per_channel` makes it `[heads, P]`). 

## Results

Forward and backward TFLOPS, rendered by `plot_results.py` from the dated CSVs
under `results/<variant>/<gpu>/`. Three sweeps per variant: batch 4 over the
sequence length (`<variant>_fixed_batch_*`), sequence length 8192 over the
batch (`<variant>_fixed_seq_*`), and the low-occupancy point batch 1 with 16
heads over the sequence length (`<variant>_low_bh_*`, the regime the exact
piece chain serves). The `cudnn (state on)` bars dump the per-chunk
state-checkpoint series in the forward pass and reuse it in the backward
pass. Runs were captured on GB200 and GB300 (GB300 results shown below).

### GB300 - GDN
![GDN on GB300](results/gdn/gb300/gdn_fixed_batch_flops.webp)
![GDN on GB300, batch 1](results/gdn/gb300/gdn_low_bh_flops.webp)

### GB300 - KDA
![KDA on GB300](results/kda/gb300/kda_fixed_batch_flops.webp)
![KDA on GB300, batch 1](results/kda/gb300/kda_low_bh_flops.webp)

### GB300 - GDN-2
![GDN-2 on GB300](results/gdn2/gb300/gdn2_fixed_batch_flops.webp)
![GDN-2 on GB300, batch 1](results/gdn2/gb300/gdn2_low_bh_flops.webp)

### GB300 - GDP
![GDP on GB300](results/gdp/gb300/gdp_fixed_batch_flops.webp)
![GDP on GB300, batch 1](results/gdp/gb300/gdp_low_bh_flops.webp)

### GB300 - Mamba-2
![Mamba-2 on GB300](results/mamba2/gb300/mamba2_fixed_batch_flops.webp)
![Mamba-2 on GB300, batch 1](results/mamba2/gb300/mamba2_low_bh_flops.webp)
