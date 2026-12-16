# MSA forward benchmark

Times `cudnn.ops.msa.sparse_attention_forward`, `cudnn.ops.msa.indexer_forward`
and `cudnn.ops.msa.top_k_forward` against another implementation of MiniMax
Sparse Attention, or against themselves.

```bash
# Attention: msa_v1 (baseline) vs cuDNN Frontend (candidate), 7 alternating process pairs per case.
python benchmark/msa/benchmark_msa.py --op attention --frontend-source "$PWD" --output msa-attention.json

# Indexer, selected cases only.
python benchmark/msa/benchmark_msa.py --op indexer --cases single_8k,single_32k

# A/A noise floor of one implementation.
python benchmark/msa/benchmark_msa.py --baseline cudnn --candidate cudnn --cases single_32k

# The NSA selection forward on MSA's configuration as the baseline.
python benchmark/msa/benchmark_msa.py --op attention --baseline nsa --cases single_4k,single_16k,pack_8x4k

# FlashInfer's MSA ops as the baseline (attention and top-k).
python benchmark/msa/benchmark_msa.py --op top_k --baseline flashinfer --cases single_16k,single_32k
```

`msa_v1` is the `minimax-msa` package built from the `nv_dev` branch of
[MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA) (measured at commit
`d86bfc80135674a338550c348b32e1e6b0f27218`), installed separately; only its public
`attention.prepare` / `attention.forward` and `indexer.forward` entry points
are called. Its attention expects the own block in the last valid slot of each
row, so the benchmark reorders `block_ids` before timing. The cuDNN Frontend
side needs no reordering.

`nsa` is `cudnn.ops.nsa.selection_attention_forward` with block size 128 and
`is_causal=True`, the configuration it accepts for MiniMax-style selection. It
takes the selected ids compacted to the front of `[T, Hkv, K]` plus per-row
counts, so the benchmark converts `block_ids` before timing. It needs
`cu_seqlens_q == cu_seqlens_k`, so it runs only on cases without
context-parallel fragments, and it has no indexer counterpart.

`flashinfer` is `flashinfer.msa_ops` from FlashInfer's main branch
([flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)),
importable separately; its first call compiles kernels with `nvcc`. Attention
calls `msa_sparse_attention` (causal, with LSE) with `block_ids` sorted
ascending before timing, or its decode entry point `msa_sparse_decode_attention`
when every segment has the same query count of at most 16. It has no
context-parallel key sharing, so before timing each segment of a case with
fragments gets its own copy of its key range. Top-k calls `msa_topk_select`, which takes
the scores as `(H, N, T)` and, on SM100/SM103, one valid-block bound for the
whole call: each token's own block is set to `+inf` and later blocks to `-inf`
before timing, so it selects the own block and the 15 best earlier blocks,
reading every score column of every token. It has no BF16 indexer on
SM100/SM103.

`vllm` is `fmha_sm100` from [vllm-project/MSA](https://github.com/vllm-project/MSA)
(measured at commit `80434d7f67877c6570ca19cac444b84bc9855dac`), called as
vLLM's MiniMax prefill calls it. Attention runs `build_k2q_csr` then
`sparse_atten_func` on every call, as vLLM does per layer. The indexer runs the
score-only `fmha_sm100` pass then `sparse_topk_select(force_end_blocks=1)`,
with the plan, which reads the lengths on the host, built once before timing.
Its block scores match ours, but it forces each request's last block where MSA
forces each token's own block, and it returns no LSE. Top-k runs
`sparse_topk_select` on the scores prepared as for `flashinfer`. Like
`flashinfer`, its attention gets each segment's own copy of the keys on cases
with fragments; its indexer runs only where `cu_seqlens_q == cu_seqlens_k`. It
needs its own environment (it was written against CuTe DSL 4.6.2 and
`quack-kernels` 0.6.4); `--python vllm=/path/to/python` runs its legs there:

```bash
python benchmark/msa/benchmark_msa.py --op attention --baseline vllm --python vllm=$VLLM_MSA_ENV/bin/python
```

`msa_v1` caches compiled kernels in `~/.cache/minfer/msa_v1` (or
`MSA_V1_AOT_CACHE`), keyed by its source and the kernel arguments but not by
GPU architecture or host CPU. When a home directory is shared between machines,
set `MSA_V1_AOT_CACHE` to a directory per machine type. Otherwise an SM103 GPU
loads SM100 kernels (`no kernel image is available`) and an aarch64 host loads
x86-64 objects (`Illegal instruction`).

## Method

- Every run is a fresh process. It builds the inputs from `--seed` with the
  generators in `test/python/msa/msa_reference.py`, fingerprints them, calls
  the op once (compilation), warms up, then records `--iters` calls with CUDA
  events. The run's time is the median call.
- The timed call is the whole public call. For cuDNN Frontend that includes
  output allocation and the selection metadata. For `msa_v1` attention it
  includes `prepare` with the forward-only schedule.
- A call shorter than its host launch cost times the host, not the GPU.
  `--graph N` captures `N` calls in one CUDA graph after the warmup and times
  its replays (a sample is the replay time over `N`): device time without the
  launch cost. An implementation that cannot be captured fails the run.
- The parent runs `--pairs` baseline/candidate pairs and alternates which side
  goes first. The speedup is the median of the per-pair `baseline / candidate`
  ratios, so drift within a pair cancels.
- Each leg's between-run CV is the spread of its run medians. A case is
  reportable only if both legs have a CV of at most `--max-cv` (5%). Otherwise
  it is printed as `unmeasurable`, without a ratio. More iterations do not fix a
  high between-run CV; fix the environment (clocks, other GPU work).
- Both sides of a case must report the same input fingerprint, or the case
  fails.
- `--frontend-source` puts a checkout's `python/` first on `sys.path`. An
  editable install of `cudnn` is imported ahead of `sys.path`, so a run that
  imports another checkout fails instead of timing it.

Lock both the SM and the memory clock before measuring, for example
`nvidia-smi -lgc <sm_mhz> -lmc <mem_mhz>`, and use a GPU without other work. The
JSON report records the `nvidia-smi` clocks, driver and package versions, the
`cudnn` module each run imported, and every run's samples.

## Cases

Built in: single documents of 4K to 32K tokens with the `recent` selection
(each token's 15 most recent earlier blocks, the MiniMax training selection),
32K documents with the other selection patterns of the MSA tests (`first`,
`evenly_spaced`, MiniMax's `b0p99_local_recent`, `b0p99_local_hot4` and
`b0p99_local_spread`, and `random`; see `generate_block_ids` in
`test/python/msa/msa_reference.py`), a pack of eight 4K documents, and four
rank layouts of MiniMax's 192K-token, 16-way context-parallel training cases
(`cp16_*`). Operands are N(0, 0.2) BF16, as in the MiniMax tests. For
`--op top_k` the scores are random, and the `recent` cases add a rising trend
over the block id. Heads default to 64 query heads, 4 KV heads and 4 index heads
(`--heads`).

`--layouts` adds cases from a JSON list. Each entry has a `name`, either
`docs` (document lengths) or `cp_docs` (context-parallel fragments as
`[doc_len, [[q_begin, q_end], ...]]`), and optionally a `pattern`:

```json
[{"name": "cp_rank_example", "cp_docs": [[36864, [[1024, 2048], [24576, 25600], [35840, 36864]]]], "pattern": "b0p99_local_hot4"}]
```
