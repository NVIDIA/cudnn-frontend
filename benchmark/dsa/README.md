# DSA Sparse Attention Benchmarks

Benchmarks for the cuDNN Frontend DeepSeek Sparse Attention (DSA) kernels
(`cudnn.DSA.SparseAttentionForward` / `SparseAttentionBackward`). Two ways to
run them:

- **Configuration-based suite** (`runner.py` + `configs/`) — sweeps model
  presets over sequence lengths and passes, writes a CSV and a fwd/bwd chart
  per run. Arranged like [`../attention_training`](../attention_training/README.md)
  and [`../attention_inference`](../attention_inference/README.md).
- **Single scripts** (`benchmark_dsa_sparse_attention_forward.py`,
  `benchmark_dsa_sparse_attention_backward.py`,
  `benchmark_dsa_indexer_h32.py`) — ad-hoc shapes, execute-vs-wrapper split,
  compact-H32 adapter comparisons, and `profile` mode for nsys/ncu.

## Contents

- `configs/` - Benchmark configuration files
  - `deepseek_v4.py` - DeepSeek-V4 Flash (H64, K=640) and Pro (H128, K=1152), 2k..32k
  - `deepseek_v41.py` - DeepSeek-V4.1 Flash (H64, K=640, same per-query gather as V4), 2k..32k
  - `glm53.py` - GLM-5.3 (H64, d=576/512, K=2048) and GLM-5.3-Flash (H64, NoPE d=512, K=2048), 2k..32k
  - `qsa.py` - Query Sparse Attention (24Q/2KV, d=256, 512 four-token blocks per query) at TP 1/2/4/8, 2k..32k
- `runner.py` - Configuration-based benchmark runner (one subprocess per case)
- `benchmark_single_dsa.py` - Single-case worker the runner calls for `kind="dsa"` presets; prints a `RESULT,` line
- `benchmark_single_qsa.py` - The same for `kind="qsa"` presets (`cudnn.ops.qsa_forward` / `qsa_backward`)
- `config_types.py` - `ModelPreset`, `with_tp_shards`, `DsaBenchmarkConfig`, `BenchmarkResult`
- `charts.py` - Chart generation
- `run_all.sh` - Runs configs and lands results in `results/<config>/<gpu>/`
- `results/` - Benchmark outputs (CSV and charts)

## Configuration-Based Suite

```bash
# from the repository root
python -m benchmark.dsa.runner --list-configs
python -m benchmark.dsa.runner --config deepseek_v4
python -m benchmark.dsa.runner --config deepseek_v4 --dry-run
python -m benchmark.dsa.runner --config deepseek_v4 --filter flash --pass fwd
python -m benchmark.dsa.runner --config deepseek_v4 --output-dir benchmark/dsa/results/deepseek_v4/b200

# all configs for one architecture label (optionally pinning a GPU)
benchmark/dsa/run_all.sh b200 GPU-<uuid>
```

Requires an SM100-family GPU for the forward pass, SM90 or SM100 for the
backward pass, PyTorch with CUDA, `pip install nvidia-cudnn-frontend[cutedsl]`
(or a development install of this repository's `python/` package), and
`pandas`/`matplotlib`/`seaborn` for CSV and charts. `pynvml` is optional; with
it each row records the dense-MMA peak at the sampled SM clock
(`peak_mma_tflops`) and the chart draws it as a dashed line.

### What a case measures

A case is one `(model, (s_q, s_kv), backend, dtype, pass)` tuple. Inputs are
flat MQA tensors — `q (s_q, H, d_qk)`, one shared `kv (s_kv, d_qk)` record
read as both K and V, and `topk_idxs (s_q, topk)` holding unique random rows of
the KV pool for every query, plus per-head sink logits and a full-length
`topk_length` (production passes it; it selects a different compiled variant).

- **fwd** times `SparseAttentionForward.execute` with preallocated outputs
  (`out`, `max_logits`, `lse`, and `lse_indexer` when `indexer_topk > 0`).
- **bwd** times `SparseAttentionBackward.execute` with preallocated `dq`/`dkv`
  and a reusable workspace; the `out`/`lse` it consumes come from a chunked
  PyTorch reference so no forward launch is in the timed region. Gradient
  zeroing the kernel performs itself is included, as a training step pays it.

Timing is CUDA events around each call after a 256 MiB L2 flush, median of
`num_iterations` after warmup (kernel compilation happens in warmup). Each
case runs in its own subprocess: a clean CUDA context and CuTe DSL compile
state, and one failure cannot take down the sweep. Shapes the kernels'
`check_support` rejects are recorded as `skipped=True` rows, distinct from
failures.

TFLOPS count only the gathered rows:

```
fwd FLOPs = 2 * s_q * H * topk * (d_qk + d_v)
bwd FLOPs = 2 * s_q * H * topk * (3 * d_qk + 2 * d_v)
```

so they are independent of `s_kv` and directly comparable to the dense
suites' numbers.

### Model presets

`deepseek_v4` (`configs/deepseek_v4.py`): V4's sparse core is flat MQA over a
shared K=V record of `d=512`. The lightning indexer selects 512 (Flash) /
1024 (Pro) entries per query and the softmax runs over their union with the
last 128 tokens and a per-head sink; folding the window into the index list
gives logical `K = 640` / `1152` with `indexer_topk = 512` / `1024` (the
indexer-selected prefix whose LSE the forward kernel also emits). Heads: 64
(Flash) / 128 (Pro). Sequence lengths 2k, 4k, 8k, 16k, 32k with `s_q == s_kv`;
every query gathers the full top-k, i.e. the per-token upper bound.

`deepseek_v41` (`configs/deepseek_v41.py`): V4.1-Flash keeps the V4 sparse
core (H=64, shared d=512 record, 512 indexer-selected entries + 128-token
window, sink); its 2x-compressed / uncompressed pools and cross-layer KV and
index sharing change what the indexer selects from, not the per-query
gather, so the preset is V4-Flash's (`K = 640`, `indexer_topk = 512`). Only
a Flash checkpoint is published.

`glm53` (`configs/glm53.py`): GLM-5.3 (GLM-5.2's architecture) runs
V3.2-style DSA on the MLA latent: the absorbed query attends a 576-wide
shared record (512 KV latent + 64 RoPE) and reads the 512 latent channels
back as V; token top-2048, no window fold, no sink, so `indexer_topk = 0`.
`glm53_flash`'s sparse layers are NoPE MLA, so the record is 512 wide; its
indexer selects 512 four-token pools = 2048 raw tokens (the incomplete tail
pool, <= 3 tokens, is omitted). Like every preset here, the rows are
gathered as independent random rows, not as 4-row pools.

`qsa` (`configs/qsa.py`, `kind="qsa"`): Query Sparse Attention, the
block-sparse attention of the packed Miles training interface
([docs](../../docs/operations/sparse_attention/qsa.md)). Unlike the DSA
presets it is GQA over per-head K/V (no shared record), `d = 256`, and the
selection is a bitmap of four-token blocks: each query gets up to 512 random
complete causal blocks plus its partial tail block, i.e. the indexer's block
budget, so early queries gather fewer blocks than the budget. The case is one
packed sequence (`s_kv == s_q`), timed as the public `qsa_forward` /
`qsa_backward` call (allocation, selection compaction and kernels — QSA has no
preallocated execute path); TFLOPS count the tokens actually gathered. The
24Q/2KV model is swept across tensor-parallel shards with
`with_tp_shards(..., [1, 2, 4, 8])`, the same rule as
[`../attention_inference`](../attention_inference/README.md): q heads divide,
the two KV heads divide at TP 2 and replicate from TP 4 on, so the per-rank
shapes are 24/2, 12/1, 6/1 and 3/1 (`qsa`, `qsa-tp2`, `qsa-tp4`, `qsa-tp8`).
The kernels serve the first three; `qsa-tp8` is declined by the QSA contract
and lands as a `skipped=True` row.

To add a model, copy `configs/deepseek_v4.py`, edit the `ModelPreset`s
(`num_q_heads`, `head_dim_qk` in `{512, 576}`, `topk`, `indexer_topk`,
`has_sink`) and the `DsaBenchmarkConfig` (`seqlens`, `profile_pass`,
`deterministic_bwd`, iteration counts), and run `--config <name>`. Supported
SM100 forward variants are H64, H96 and H128 with `d_qk` in `{512, 576}` and
`indexer_topk` in `{0, 512, 1024, 2048}`; backward accepts any
head count with `d_qk` in `{512, 576}` and a deterministic mode on SM90/SM100 for
H16/H32/H64/H96/H128. A QSA preset (`kind="qsa"`, `num_kv_heads`,
`block_size=4`, `head_dim_qk = head_dim_vo = 256`) is served for 24/2, 12/1
and 6/1 query/KV heads on SM100-family GPUs; wrap either kind in
`with_tp_shards` to sweep tensor-parallel shards.

### Output

```
results/<config>/<gpu>/
    <config>_<timestamp>.csv   # one row per case (see BenchmarkResult)
    <config>.webp               # fwd | bwd TFLOPS vs seqlen, one bar per model
```

### Results

#### B200 - DeepSeek-V4

![DeepSeek-V4 DSA on B200](results/deepseek_v4/b200/deepseek_v4.webp)
- `dsv4_flash: H=64, d=512, K=640 (indexer_topk=512)`; `dsv4_pro: H=128, d=512, K=1152 (indexer_topk=1024)`; bf16, sink + `topk_length`, non-deterministic backward.

#### SM100 (development part) - QSA at TP 1/2/4/8

![QSA at TP 1/2/4/8 on an SM100 development part](results/qsa/sm100/qsa.webp)
- `qsa: H24/2`, `qsa-tp2: H12/1`, `qsa-tp4: H6/1`; `d=256`, bf16, up to 512
  complete causal four-token blocks + the tail block per query, one packed
  sequence per case; `qsa-tp8` (H3/1) is in the CSV as `skipped`.
- Measured on a 68-SM, 33 MB-L2 compute-capability 10.0 development part
  (`gpu_name` in the CSV), not a B200: read the rows as a functional reference
  and for the shard-to-shard ratios, not as the architecture's throughput.
  Entries for production GPUs land in `results/qsa/<arch>/` from
  `run_all.sh <arch> "" qsa`.
- Ratios that carry over: at 16k+ the TP 4 forward costs about the TP 2
  forward (six valid columns of the same 16-column tile), and the TP 4
  backward is ~0.85x the TP 2 backward per token at 32k (four 6-head queries
  batched per CTA against two 12-head queries). On this part the TFLOPS fall
  beyond 8k although the gathered tokens per query are flat (~1.8k at 8k,
  ~2.0k at 32k); a production run decides how much of that is the part.

## Single Scripts

### Standalone Indexer Top-K

`benchmark_dsa_indexer_top_k.py` compares `tie_break=0` and `2` with 8K local
queries, KV=8K/32K/128K/512K, K=1024/2048, FP32 scores, `next_n=1`, and
`return_val=False`. Causal lengths follow one rank of a single-sequence zigzag
CP partition: for Q local queries, H=Q/2 and rank r, concatenate lengths
`[r*H+1, (r+1)*H]` and `[KV-(r+1)*H+1, KV-r*H]`. CP=KV/Q; CP1 naturally
covers every query. Rank 0 is the default. All local rows are measured without
extrapolation. The largest default score matrix occupies 16 GiB, plus outputs
and scratch. Internal scratch row chunks and all their launches are included.

```bash
python -m benchmark.dsa.benchmark_dsa_indexer_top_k --csv topk-random.csv
python -m benchmark.dsa.benchmark_dsa_indexer_top_k --distribution duplicates --csv topk-duplicates.csv
# An interior rank; CP=128K/8K=16:
python -m benchmark.dsa.benchmark_dsa_indexer_top_k --tokens 131072 --cp-rank 7
```

Timing follows the existing [DSA per-call event median](benchmark_single_dsa.py)
and [CSA graph replay](../csa/bench_csa_compressor.py) patterns: 20 side-stream
warmup calls before capture, one complete API call per graph, and 50 timed
replays. Both policies share score/length addresses and alternate measurement
order. A 256 MiB buffer flushes L2 before each start event, so flush time is
excluded. Events are primed and reused, following
[causal-convolution timing](../causal_conv1d_update_sm100.py). Both graphs are
warmed again after CPU validation. CSV reports every
sample (milliseconds to six decimal places) and the median; `--warmup` and
`--samples` control the counts.

Compilation, capture, score generation and sampled CPU references are outside
timing. `speedup_0_over_2 = time(0) / time(2)`; values below one mean tie policy 2
is slower. These are selector GPU timings, excluding CPU enqueue overhead and
score computation. They do not measure CP communication, sparse attention or
complete DSA forward/training latency. The fixed local matrix does not reproduce
Megatron's separate front/back calls, smaller score-budget chunks or per-call KV
cropping.

The reference samples the first/middle/last local rows and the K boundary when
present in the shard, checking
causal bounds, uniqueness and the selected set without requiring output order.
Use `--distribution equal`, `sparse-left` or `sparse-right` for additional tie
patterns; the sparse cases put k−1 strict winners and two cutoff ties near one
end of each causal prefix. `--num-queries` must be even and divide every KV
length, and `--cp-rank` must be valid for every selected case. `--tokens`,
`--top-k`, `--samples` and `--warmup` can narrow or repeat the workload.
SM90+ is required; memory admission is an
estimate and does not guarantee allocation success.

### Compact-H32 Indexer Backward

`benchmark_dsa_indexer_h32.py` measures the SM100 indexer-backward wrapper
with compact H32 tensors against caller-side `torch.nn.functional.pad` to H64
(fp32 `d_index_k` by default; `--d-index-k-dtype bf16` measures the BF16
scratch path with a preallocated workspace). Outputs are preallocated, H64 output slicing
is excluded, case order is rotated, and L2 is flushed before each CUDA-event
sample. The script validates the H64 result against the compact path before
timing. Profile mode also exposes already-padded H64 inputs as a kernel-only
sanity control.

```bash
python -m benchmark.dsa.benchmark_dsa_indexer_h32
python -m benchmark.dsa.benchmark_dsa_indexer_h32 profile --profile-case compact_h32
```

Add `--deterministic` to benchmark the fixed-owner dK path with its reported
caller-owned workspace. Add `--topk-indices-global` for the flat KV-id contract
used by packed DSA forward. For example, a 1M-context/r4 indexer at CP64 has
16K local query rows and 256K compressed KV rows:

```bash
python -m benchmark.dsa.benchmark_dsa_indexer_h32 \
  --seqlen-q 16384 --seqlen-k 262144 --topk 512 \
  --topk-indices-global --deterministic
```

### Pooled indexer components

`benchmark_pooled_components.py` measures the internal `ExpandIndices` plan and
`PoolCacheUpdate` on Blackwell. It reports eager wall time, CUDA
event span, and full CUDA graph replay time. Compilation and input setup
are outside timing; repeated calls reuse fixed metadata and warm caches.

```bash
python benchmark/dsa/benchmark_pooled_components.py --with-vllm --output pooled-components.json
python benchmark/dsa/benchmark_pooled_components.py --with-vllm --check-only --rows 1 64
```

The optional vLLM comparison uses its existing output-expansion stage and
FP8 cache-write stage, including casts, gathers, and tail updates. BF16 and
MXFP4 cache writers have no native vLLM baseline. The suite checks shared
FP8 outputs exactly before timing. Run `deepseek_sparse_attention/cutedsl/test_pooled_dsa.py` first
for the new cache formats and ragged decode coverage.

These are component measurements, not `SparseAttnIndexerKpool.forward_native`
or end-to-end attention measurements. Prefill uses one pool-aligned chunk;
decode uses one token per request and sweeps every pool phase. The JSON
records source paths, GPU state, options, and individual timing samples.

The full prepared indexer is documented in
[`pooled_dsa.md`](../../docs/operations/sparse_attention/pooled_dsa.md). It includes paged
scoring and top-k, with optional cache updates. Component timings alone
do not establish full-indexer performance.

### Sparse Attention Forward

`benchmark_dsa_sparse_attention_forward.py` benchmarks the public SM100
`cudnn.DSA.sparse_attention_forward_wrapper` API for H64, H96 and H128 with
D512 or D576. The default shape is the H64 production
anchor `S_q=4096, S_kv=5120, K=640, indexer_topk=512`.

Two cuDNN Frontend timings are reported:

- **DSA execute path (preallocated)** — the concrete CuTe kernel is
  compiled before timing, all enabled output buffers are reused, and each
  iteration calls the same `SparseAttentionForward.execute()` object.
- **DSA public wrapper** — each iteration calls
  `sparse_attention_forward_wrapper`, including any GPU work caused by output
  allocation and logical-K padding/layout normalization.

Both timings use CUDA events on the current stream after independent warmup.
The execute measurement is not raw kernel-only time: it still includes the
lightweight public execution adapter, and for a non-multiple-of-64 logical K
it also includes internal index padding. CUDA events measure GPU elapsed time;
Python/host-side wrapper and allocation overhead is not separately captured.
The script prints both logical and padded K so that distinction is visible.

Run the default H64/D512 case or select another frozen specialization:

```bash
python benchmark_dsa_sparse_attention_forward.py
python benchmark_dsa_sparse_attention_forward.py --heads 64 --head-dim 576 --topk 640 --indexer-topk 512
python benchmark_dsa_sparse_attention_forward.py --heads 128 --head-dim 512 --topk 1152 --indexer-topk 1024
python benchmark_dsa_sparse_attention_forward.py --heads 96 --head-dim 576 --topk 2048 --indexer-topk 0 --no-attn-sink
python benchmark_dsa_sparse_attention_forward.py --heads 128 --head-dim 576 --topk 2048 --indexer-topk 0 --no-attn-sink
```

Common options are `--seqlen-q`, `--seqlen-kv`, `--heads`, `--head-dim`,
`--topk`, `--indexer-topk`, `--warmup`, `--repeat`, `--seed`,
`--no-attn-sink`, and `--use-topk-length`. Forward
requires an SM100-family GPU, BF16 inputs, PyTorch with CUDA support, and the
cuDNN Frontend `[cutedsl]` dependencies.

### Sparse Attention Backward

Microbenchmark for the DeepSeek Sparse Attention (DSA) backward kernel in the
cuDNN Frontend CuTe DSL package, driven through a compiled
`DSA.SparseAttentionBackward` plan. Setup compiles the plan, and timed
iterations call `plan.execute(...)` directly.

#### What is measured

Inputs are flat MQA tensors: `q (S_q, H, d_qk)`, a shared
`kv (S_kv, d_qk)` buffer (K = V), and per-query global top-k indices
`topk_idxs (S_q, topk)` with unique random indices per query row. The forward
`out`/`lse` consumed by the backward kernel come from a chunked PyTorch
reference so that this benchmark isolates backward and does not include a
forward launch.

The benchmark allocates the compiled plan, gradient buffers, and workspace
during setup. Each timed iteration reuses those buffers and executes the
compiled backward plan. Timing uses a single CUDA-event window around
`--repeat` iterations and reports the average.

Reported TFLOPS use the 5-matmul model of the backward pass (recompute S, dV,
dP, dQ, dK):

```
FLOPs = 2 * S_q * H * topk * (3 * d_qk + 2 * d_v)
```

#### Requirements

- Hopper (SM90) or Blackwell (SM100) GPU
- PyTorch with CUDA support
- `pip install nvidia-cudnn-frontend` (or a development install of
  this repository's `python/` package) -- the CuTe DSL dependencies are
  required dependencies and come with either installation method

#### How to run

Default sweep (`seqlens 4096,8192 x topks 128,512,1024,2048`, bf16,
`d_qk = d_v = 512`, 64 heads):

```bash
python benchmark_dsa_sparse_attention_backward.py
```

Custom shapes and CSV output:

```bash
python benchmark_dsa_sparse_attention_backward.py --seqlens 4096,8192,16384 --topks 512,2048 --csv results.csv
python benchmark_dsa_sparse_attention_backward.py --head-dim 576   # 512 value dims + 64 RoPE dims
python benchmark_dsa_sparse_attention_backward.py --nheads 16 --head-dim 576  # SM100 H16/D576 M128 backend
python benchmark_dsa_sparse_attention_backward.py --nheads 128  # SM100/SM103 BF16 H128/D512 two-CTA backend
python benchmark_dsa_sparse_attention_backward.py --nheads 128 --head-dim 576 --csv d576_2cta.csv  # SM100/SM103 BF16 H128/D576 two-CTA backend
```

The H128/D576 two-CTA route uses the same compiled-plan measurement, with
workspace allocation during setup and buffer reuse in timed calls. Add
`--no-topk-length` to cover the variant without a lengths tensor; the default
passes a full-length tensor.
The existing benchmark arguments and CSV format apply to both variants.

Options:

- `--seqlens` — comma-separated total query lengths; `seqlen_kv = seqlen_q`
  for every config. Configs with `topk > seqlen_kv` are skipped.
- `--topks` — comma-separated top-k values.
- `--nheads` — number of query heads (default 64).
- `--head-dim` — QK head dim, `512` or `576`; `head_dim_v` is derived (512).
- `--dtype` — `bfloat16` (default) or `float16`.
- `--no-attn-sink` — disable the attention sink (passes `-inf` sink logits).
- `--no-topk-length` — omit the `topk_length` tensor. Kernels with and
  without `topk_length` are different compiled variants; the default
  benchmarks the `topk_length` variant with every row at the full top-k
  count.
- `--deterministic` — benchmark deterministic execution `off`, `on`, or
  `both` (default `off`).
- `--deterministic-relay-cluster-size` — force logical C4/C8/C16/C32/C64.
  On SM90 this explicitly selects the shard relay instead of the default
  conflict-rank records path; SM100 keeps its automatic large-context policy.
  SM90 queries CUDA cluster occupancy and uses the widest launchable physical
  C16/C8/C4 cluster no larger than the logical relay. Wider logical relays use
  ordered same-stream phases without changing the FP32 relay-plane count.
- `--deterministic-dkv-mode` — `deterministic_dkv_mode` of deterministic
  plans: `records` (default), `chain` or `shards` (see the deterministic dKV
  storage section of `docs/operations/sparse_attention/dsa.md`). SM90 records
  use four conflict-rank planes, while an explicit relay size
  selects its shard relay. The option also selects the dKV storage of SM100
  generic M64 and H128 two-CTA plans (`shards` keeps the two-CTA private-plane
  layout). `chain` is rejected on SM90, on the two-CTA routes, on devices other
  than SM100/SM103 (where `records` runs as `shards`), and together with
  `--deterministic-relay-cluster-size`.
- `--warmup` / `--repeat` — iterations per config (defaults 10 / 50; the
  first warmup iteration also triggers kernel compilation).
- `--csv` — write results to a CSV file.

#### Results

##### B200

Generated on an NVIDIA B200 with the default
sweep settings (`nheads=64`, `d_qk = d_v = 512`, bf16, attention sink and
`topk_length` enabled, `warmup=10`, `repeat=50`), using `torch 2.12.1`,
`nvidia-cutlass-dsl 4.5.2`, and `nvidia-cudnn-frontend` built from this
repository. That DSL release predates the package's current `>=4.6.2` floor;
the numbers are a historical measurement and have not been re-run on a
supported DSL.

| seqlen_q | seqlen_kv | topk | BWD ms | BWD TFLOPS |
|---------:|----------:|-----:|-------:|-----------:|
|     4096 |      4096 |  128 |  0.563 |     305.09 |
|     4096 |      4096 |  512 |  1.243 |     552.87 |
|     4096 |      4096 | 1024 |  2.198 |     625.35 |
|     4096 |      4096 | 2048 |  4.168 |     659.46 |
|     8192 |      8192 |  128 |  1.094 |     313.97 |
|     8192 |      8192 |  512 |  2.489 |     552.16 |
|     8192 |      8192 | 1024 |  4.538 |     605.76 |
|     8192 |      8192 | 2048 |  8.562 |     642.06 |

##### SM90 conflict-rank long-context backward (2026-11-17)

Measured on NVIDIA H20-3e with BF16 H64/Dqk512/Dv512, Q=16384, KV=262144,
top-k 2048, full runtime lengths, synthetic forward statistics, two warm-ups,
and five allocation-free calls. The environment used PyTorch 2.8.0+cu129,
CuTe DSL 4.8.1, cuDNN 9.10.2, and `cuda-bindings` 12.9.10. The baseline is
upstream plus the H20 physical-cluster selection from PR #2715: it retains a
logical C16 relay but splits it into physical C8 launches. The candidate uses
the default `--deterministic-dkv-mode records`.

| dKV layout | BWD ms | BWD TFLOPS | Workspace GiB | Speedup |
| --- | ---: | ---: | ---: | ---: |
| C16 logical / C8 physical relay | 484.915 | 22.67 | 4.508 | 1.00x |
| Four-plane conflict rank | **119.223** | **92.22** | **3.008** | **4.07x** |

##### SM90 conflict-rank H200 wave scheduling (2026-11-17)

Measured on the AIStudio H200 allocation (runtime name `NVIDIA L20X`) with
BF16 H64, Q=16384, KV=262144, top-k 2048, full runtime lengths, synthetic
forward statistics, five warmups, and 20 allocation-free calls. The environment
used PyTorch 2.12.1+cu130, CuTe DSL 4.8.1 with its CUDA 13 extra (CUDA 13.4
lowering), cuDNN 9.19.0, and `cuda-bindings` 13.0.3. The records plan selected
one cooperative 128-CTA wave because the allocation has at least 128 SMs. Each records/C32
endpoint was repeated after reversing the measurement order.

| Dqk / Dv | dKV layout | BWD ms | BWD TFLOPS | Workspace GiB | Speedup vs C16 |
| --- | --- | ---: | ---: | ---: | ---: |
| 512 / 512 | C16 relay | 84.643 | 129.90 | 4.508 | 1.00x |
| 512 / 512 | C32 relay | 75.936--75.970 | 144.73--144.79 | **2.508** | 1.11x |
| 512 / 512 | Four-plane conflict rank | **69.147--69.217** | **158.85--159.01** | 3.008 | **1.22x** |
| 576 / 512 | C16 relay | 100.126 | 118.05 | 5.008 | 1.00x |
| 576 / 512 | C32 relay | 94.546 | 125.02 | **2.758** | 1.06x |
| 576 / 512 | Four-plane conflict rank | **83.164--83.285** | **141.93--142.13** | 3.258 | **1.20x** |

For D512, records cut time by 9.0% versus the manually tuned C32 relay while
using 0.5 GiB more workspace. For D576, records cut time by 12.0% versus C32
with the same 0.5 GiB tradeoff. C16 remains the upstream default shard-relay
comparison. This version follows the conflict-record design direction of
PR #2313: four rank planes handle the first four writers, while overflow
writers reuse plane zero in stable rank order. The SM90 specialization adds
four independent column-phase tickets for D512 and two for D576, allowing
adjacent overflow ranks to pipeline disjoint columns. In an all-queries-share-
the-same-2048-rows stress, this reduced D512 from 151.586 to 87.678 ms (1.73x)
and D576 from 195.635 to 139.779 ms (1.40x) versus the previous single-ticket
records path. The two-launch H20 schedule retains one ticket per row because
additional intra-launch barriers regress that already stream-ordered plan.
The H200 numbers above were collected before the records launches were marked
cooperative to make their co-residency contract explicit. The launch geometry
and kernel body are unchanged; a final H200 rerun is pending test-allocation
control-plane recovery. The final cooperative H20 run measured 119.223 ms for
D512 and 117.632 ms for D576, within noise of the earlier values.

##### SM90 deterministic relay scheduling (2026-11-02)

Measured on NVIDIA H200 (SM90) with BF16 H64/Dqk576/Dv512, KV=65536,
top-k 2048, full runtime lengths, synthetic forward statistics, five warm-ups,
and 20 allocation-free calls. The environment used PyTorch 2.12.1+cu130,
CuTe DSL 4.8.1 (CUDA 13.4 lowering), and cuDNN 9.20.0. Each explicit relay
width was run in a separate process with `--deterministic both`; the small
non-deterministic variation between rows is measurement noise.

| Q | Logical relay | Non-det ms | Det ms | Det / non-det | Non-det workspace GiB | Det workspace GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | C4  | 3.996 | 7.672 | 1.920x | 0.141 | 4.508 |
| 1024 | C8  | 3.988 | 6.745 | 1.691x | 0.141 | 2.258 |
| 1024 | C16 | 3.988 | 6.153 | 1.543x | 0.141 | 1.133 |
| 1024 | C32 | 3.987 | **5.457** | **1.369x** | 0.141 | 0.571 |
| 1024 | C64 | 3.983 | 9.158 | 2.299x | 0.141 | **0.290** |
| 4096 | C4  | 15.390 | 23.904 | 1.553x | 0.143 | 4.533 |
| 4096 | C8  | 15.331 | 23.494 | 1.532x | 0.143 | 2.283 |
| 4096 | C16 | 15.334 | 22.686 | 1.479x | 0.143 | 1.158 |
| 4096 | C32 | 15.362 | **20.601** | **1.341x** | 0.143 | 0.596 |
| 4096 | C64 | 15.364 | 35.813 | 2.331x | 0.143 | **0.314** |
| 16384 | C4  | 60.093 | 88.537 | 1.473x | 0.148 | 4.633 |
| 16384 | C8  | 60.126 | 90.433 | 1.504x | 0.148 | 2.383 |
| 16384 | C16 | 60.133 | 88.509 | 1.472x | 0.148 | 1.258 |
| 16384 | C32 | 60.105 | **81.453** | **1.355x** | 0.148 | 0.695 |
| 16384 | C64 | 60.098 | 142.370 | 2.369x | 0.148 | **0.414** |

C32 is the best time/memory point in this workload: it lowers deterministic
overhead to 1.34--1.37x while using about half the C16 workspace. C64 is the
memory-first endpoint, but its four serialized physical C16 phases on H200 raise the
overhead to 2.30--2.37x. These are explicit shard-relay plan-time choices;
conflict-rank records are now the SM90 default when no relay size is supplied.

##### SM100 deterministic relay scheduling (2026-10-30)

Against merged commit `1dea4471a6e6c05e29d3bf281281fd156d345a84`, the
deterministic H64/D576 relay path improved from 6.957 to 4.466 ms at Q=1K,
KV=64K and from 101.409 to 64.426 ms at Q=16K, KV=512K with the same
10.008 GiB workspace.
Inputs were BF16 with top-k 2048, full runtime lengths, synthetic forward
statistics, five warm-ups, and 40 allocation-free calls on the SM100 test
environment (PyTorch 2.14.1+cu130, CuTe DSL 4.8.1, cuDNN 9.24.0).

The automatic policy keeps the conservative eight-CTA relay below Q=8K
because the earlier cluster-4 crossover did not generalize across SM100
devices. An explicit Q=4K cluster-4 profiling experiment attributed its local
gain primarily to the 32 main-kernel waves, whose total fell from 22.941 to
9.696 ms; this is implementation evidence, not the portable automatic policy.
Use `--deterministic-relay-cluster-size {4,8,16,32,64}` with `--deterministic on`
to benchmark an exact relay specialization. The option applies only to
deterministic cases when `--deterministic both` is selected; omitted means the
automatic policy. Under the default `--deterministic-dkv-mode records`,
large-context plans whose conflict-rank records fit the relay workspace store
dKV in records instead; the relay measurements in this section correspond to
`--deterministic-dkv-mode shards`. The relay size option is valid only for
large-context generic-M64 cases and may
request more workspace than the automatic memory-first budget. The logical
cluster-32 option uses two ordered 16-CTA hardware-cluster phases and four
FP32 planes, halving the dominant data-plane workspace from cluster-16.
Cluster-64 is an explicit emergency memory-first option with four ordered
16-CTA phases, two FP32 planes, and a 64-bit packed row mask; the automatic
policy never selects it.
On the SM100 test environment, a CP64-sized Q=16K/KV=1M H64/D576 case with
BF16 and top-k 64 reduced complete scratch from 20.008 GiB to 11.008 GiB and
changed warmed `execute()` latency from 10.915 ms to 8.303 ms. At
Q=4K/KV=65537 H64/D512 and top-k 129, complete scratch fell from 1.033 GiB to
0.533 GiB and latency changed from 2.101 ms to 2.052 ms. Both measurements use
three timed calls after warm-up; the option remains workload-specific rather
than part of the automatic policy.

An explicit cluster-64 experiment shows the remaining tradeoff. All rows use
the same SM100 BF16 input generator and ten warm-ups; top-k 129 and 64 use 50
timed calls, while top-k 2048 uses 30.

| Shape | Top-k | Logical CTAs/group | Workspace GiB | Latency ms | TFLOPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4096 / KV65537 / H64 / D512 | 129 | 16 | 1.033 | 2.095 | 82.64 |
| Q4096 / KV65537 / H64 / D512 | 129 | 32 | 0.533 | **2.050** | **84.47** |
| Q4096 / KV65537 / H64 / D512 | 129 | 64 | **0.283** | 3.478 | 49.78 |
| Q16384 / KV1048576 / H64 / D576 | 64 | 16 | 20.008 | 11.129 | 33.19 |
| Q16384 / KV1048576 / H64 / D576 | 64 | 32 | 11.008 | **8.258** | **44.73** |
| Q16384 / KV1048576 / H64 / D576 | 64 | 64 | **6.508** | 10.971 | 33.67 |
| Q16384 / KV1048576 / H64 / D576 | 2048 | 16 | 20.008 | 73.000 | 161.92 |
| Q16384 / KV1048576 / H64 / D576 | 2048 | 32 | 11.008 | **68.901** | **171.55** |
| Q16384 / KV1048576 / H64 / D576 | 2048 | 64 | **6.508** | 126.322 | 93.57 |

Cluster-64 saves another 40.9% of complete CP64-sized scratch relative to
cluster-32, but regresses latency by 32.9% at top-k 64 and 83.3% at top-k
2048. Four serialized phases expose only 32 CTAs per phase, compared with two
64-CTA phases for cluster-32, and the row protocol uses 64-bit rather than
32-bit atomics. Prefer cluster-32 unless the 11.008 GiB allocation does not fit.
The optimized trace has no separate dKV prefold kernel; fixed-order conversion
takes 1.452 ms and workspace clearing 0.658 ms.

NCU reports 96 registers per thread and 231.42 KiB dynamic shared memory for
the cluster-4 main kernel, limiting residency to one CTA per SM; achieved
occupancy is 26.33%, with 57.37% DRAM and 35.07% compute throughput. A
144-CTA-wave experiment was rejected: 36 four-CTA clusters spill beyond one
resident cluster wave and regress Q=4K from 12.017 ms/4.533 GiB to
14.932 ms/5.096 GiB. The 128-CTA, 32-cluster wave is therefore intentional.

#### Profiling

`profile` mode runs a single warmed-up backward call (using the first value
of `--seqlens` and the last value of `--topks`) wrapped in
`cudaProfilerStart/Stop` and an NVTX range, so nsys/ncu capture only the
kernels of interest:

```bash
nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -o dsa_bwd \
  python benchmark_dsa_sparse_attention_backward.py profile --seqlens 8192 --topks 2048

ncu --profile-from-start off -o dsa_bwd \
  python benchmark_dsa_sparse_attention_backward.py profile --seqlens 8192 --topks 2048
```
