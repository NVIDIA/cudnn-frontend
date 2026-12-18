# BSA benchmarks

| Script | What it measures |
| --- | --- |
| `benchmark_sm100_fp8_blk64.py` | SM100/SM103: Sage FP8 blk64 auto vs fixed KV splits, including the cost of quantization |
| `benchmark_sm90_blk128.py` | SM90: native blk128 vs. the same sparse graph expressed in blk64 |
| `benchmark_sm120_blk64.py` | SM120: BF16 blk64 forward with matched uniform and variable KV budgets |
| `benchmark_sm120_blk128.py` | SM120: native blk128 BF16 forward |
| `benchmark_sm120_fp8_blk128.py` | SM120: FP8 blk64 vs blk128, or blk128 per-16-token vs per-token K scaling |
| `benchmark_sm100_kpage.py` | SM100/SM103 and SM90: blk128 BSA with and without `kpage` on layouts from open-source video sparse-attention systems |

## SM100/SM103 Sage FP8 blk64 forward

Run on an idle GPU with the intended cuDNN Frontend checkout installed.
Vary the batch while keeping the work per head fixed.

```bash
for b in 1 4 8 16; do
  python benchmark/bsa/benchmark_sm100_fp8_blk64.py --batch "$b" --heads 4 \
    --sq 1024 --sk 16384 --topk 128 --splits 1 2 4 8 16 --output "fp8-$b.json"
done
```

Inputs are synthetic BF16 BHSD tensors with D=128. Every Q block selects
`--topk` distinct random 64-token KV blocks. The same inputs and lists serve
all configurations. The public API chooses its own split count. Fixed counts
use the underlying launcher with the same quantizer and CLC disabled.
Pass `--splits` without values to time auto alone. Each captured graph retains
its own buffers, so reduce the number of comparisons if workspace is tight.

JSON reports standalone quantization, prequantized attention (including any
combine), and the complete forward call. Each uses CUDA-event times for
graph replay, with alternating comparison order. Compilation, capture,
index generation and FP32 spot checks are outside timing. The split count
is recorded after workspace selection. Effective TFLOP/s counts QK and PV
only, using `4 * 128 * batch * heads * sq * topk * 64` FLOPs.

## SM120 BF16 blk64 forward

Use this benchmark to compare query-row lengths at a fixed number of selected
KV blocks. Requires SM120, CUDA-enabled PyTorch and CuTe DSL >= 4.8.0.
Run on an idle device with the intended cuDNN Frontend installation.

```bash
for n in 8192 16384 32768 65536; do
  python benchmark/bsa/benchmark_sm120_blk64.py --sequence "$n" --heads 8 \
    --densities 0.05 0.10 0.20 0.50 1.0 --warmup 10 --repeats 51
done
```

Each run uses BF16 BHSD [1, heads, sequence, 128] and 64-token blocks.
For N blocks, the requested density is rounded to a whole number of blocks
per row. Each pattern spends the same total budget per head. All use the
same padded index table, with the first `--prefix-blocks` KV blocks (default
2) followed by a strided permutation of the video blocks.

| Pattern | Query rows |
| --- | --- |
| `uniform` | Equal counts for every row |
| `prefix` | Fully connected prefix, remaining budget divided evenly among video rows |
| `variable` | Alternating shorter and longer rows without a dense prefix |
| `long-tail` | Dense prefix, variable video rows and extra full video rows when the budget allows |

Select a subset with `--patterns`. The sequence must be a multiple of 64.
Allow enough budget for each non-dense row to read the prefix and at least
one video block. At full density all patterns coincide. These are synthetic
masks, not model traces.

The script checks sampled output and log-sum-exp against FP32 PyTorch before
timing. It reports median CUDA event time, median absolute deviation (MAD)
and mean wall time per call to `ops.block_sparse_attention_forward`. Mask
construction, compilation and validation are outside the timed region.
Effective TFLOP/s counts QK and PV only, using
`4 * 128 * 64² * heads * sum(row_counts)` FLOPs for the shared row counts.

## SM120 per-token FP8 Q/K

Requires an SM120 GPU and CuTe DSL >= 4.8.0. Q uses one scale per
token/head in both modes; `--compare-per-token` compares K scales over
16 tokens against K scales over one token, with D=128 and unchanged
per-channel V. The default invocation still compares blk64 against blk128.

```bash
python benchmark/bsa/benchmark_sm120_fp8_blk128.py \
  --compare-per-token --sequence 4096 --densities 0.125 0.5 1 \
  --patterns strided local --repeats 21
```

The report separates prequantized attention from the public wrapper including
Q/K/V quantization, checks sampled output error, and alternates A/B graph
replays on the same sparse mask. Finer scaling can increase attention-only
latency even when faster preprocessing improves the total. Neither synthetic
error nor latency is an end-to-end model-quality measurement.

## `benchmark_sm100_kpage.py`

`kpage_layouts.py` provides blk128 sparse layouts of three open-source video
sparse-attention systems: HunyuanVideo-1.5 SSTA, Sliding Tile Attention and
FastVideo VSA. They are rebuilt from the released tile geometry, padding rule,
resolution and frame count; block occupancy does not depend on sample
content, so no data files are needed. Q/K/V are synthetic (random normal) in
every case.
`kpage_layouts.BENCHMARK_LAYOUTS` lists the eight default layouts:

| layout | system | configuration | heads x tokens | what makes blocks partial |
| --- | --- | --- | --- | --- |
| `ssta_hy15_480p_121f` | HunyuanVideo-1.5 SSTA | 848x480, 121 frames: latent 31x30x53 in (6,8,8) tiles; per head a (3,3,3) tile window plus top-32 tiles; 356 text tokens | 16 x 55168 | a full tile is 384 tokens = 3 blocks; boundary tiles and the text tokens end in partial blocks (10% padding) |
| `ssta_hy15_480p_241f` | HunyuanVideo-1.5 SSTA | 848x480, 241 frames, window + top-64 | 16 x 106368 | as above (8.5%) |
| `ssta_hy15_720p_121f` | HunyuanVideo-1.5 SSTA | 1280x720, 121 frames, window + top-32 | 16 x 116864 | as above (4.2%) |
| `ssta_hy15_720p_241f` | HunyuanVideo-1.5 SSTA | 1280x720, 241 frames, window + top-64 | 16 x 225664 | as above (2.5%) |
| `sta_hy_720p_117f` | Sliding Tile Attention | 1280x720, 117 frames, per-head windows of the HunyuanVideo mask search, 256 text tokens | 24 x 109056 | tile-aligned in time: only the spatial boundary and the text tokens are partial (0.7%), the near-dense regime |
| `vsa_wan_480p_81f_t64` | FastVideo VSA on Wan2.1 | 832x480, 81 frames, (4,4,4) cubes of 64 tokens, sparsity 0.875 | 12 x 79872 | every cube gets its own block, so every block is at most half full (59%); all query blocks take the M64 x N256 route |
| `vsa_wan_720p_81f_t256` | FastVideo VSA on Wan2.1 | 1280x720, 81 frames, (4,8,8) cubes of 256 tokens | 40 x 84480 | a full cube is 2 blocks; boundary cubes are partial (10.5%) |
| `vsa_wan_720p_81f_t64` | FastVideo VSA on Wan2.1 | 1280x720, 81 frames, (4,4,4) cubes | 40 x 184320 | as the 480p (4,4,4) layout, 2.3x more tokens (59%) |

All of these pad every tile on the query side as well as on the key side, so
the KPage layout is built with `kpage_prepare_layout(..., q_block_sizes=...)`;
the base path has no query-side padding and computes those rows.

```bash
cd benchmark/bsa
python benchmark_sm100_kpage.py --check                       # eight layouts, fp32 spot checks
python benchmark_sm100_kpage.py --layouts vsa:832x480x81:64:0.875:12 --iters 20
```

Columns: `pad%` is the fraction of padding rows after blk128 placement
(query / key when the partitions differ), `part%` the fraction of nonempty KV
blocks that are not full, `x` the base-BSA / KPage time ratio. Both paths
run with the same `block_sizes`; the base path has no query-side padding and
computes those rows. `--check` compares O (both paths) and dQ (KPage) of sampled query
blocks against an fp32 reference.

One run on an SM103 GPU (148 SMs, CUDA 13.2, PyTorch 2.12.0a0, CuTe DSL 4.8.0, 10 iterations after 3 warmups and a one-second clock warm-up):

| layout | tokens | H | pad% | part% | BSA fwd ms | KPage fwd ms | x | BSA f+b ms | KPage f+b ms | x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ssta_hy15_480p_121f | 55168 | 16 | 10.0 | 18.3 | 6.28 | 4.94 | 1.27 | 24.81 | 21.81 | 1.14 |
| ssta_hy15_480p_241f | 106368 | 16 | 8.5 | 15.5 | 21.83 | 19.01 | 1.15 | 79.76 | 73.11 | 1.09 |
| ssta_hy15_720p_121f | 116864 | 16 | 4.2 | 12.2 | 16.09 | 14.14 | 1.14 | 58.48 | 56.84 | 1.03 |
| ssta_hy15_720p_241f | 225664 | 16 | 2.5 | 9.1 | 54.14 | 47.69 | 1.14 | 194.31 | 180.09 | 1.08 |
| sta_hy_720p_117f | 109056 | 24 | 0.7 | 5.9 | 57.82 | 52.52 | 1.10 | 208.76 | 201.82 | 1.03 |
| vsa_wan_480p_81f_t64 | 79872 | 12 | 59.0 | 100.0 | 4.08 | 1.27 | 3.23 | 12.98 | 6.11 | 2.13 |
| vsa_wan_720p_81f_t256 | 84480 | 40 | 10.5 | 16.7 | 14.85 | 12.50 | 1.19 | 55.41 | 52.07 | 1.06 |
| vsa_wan_720p_81f_t64 | 184320 | 40 | 59.0 | 100.0 | 71.67 | 18.78 | 3.82 | 222.82 | 101.12 | 2.20 |

`tokens` is the padded sequence length.

The same run on an SM90 GPU (H100 SXM, 132 SMs, CUDA 13.4, PyTorch 2.14.0a0, CuTe DSL 4.8.0). The base path
is the SM90 blk128 kernel, and KPage runs the blk64 kernels on the metadata's 64-row halves:

| layout | tokens | H | pad% | part% | BSA fwd ms | KPage fwd ms | x | BSA f+b ms | KPage f+b ms | x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ssta_hy15_480p_121f | 55168 | 16 | 10.0 | 18.3 | 17.90 | 13.64 | 1.31 | 53.17 | 45.49 | 1.17 |
| ssta_hy15_480p_241f | 106368 | 16 | 8.5 | 15.5 | 56.25 | 45.66 | 1.23 | 166.14 | 144.99 | 1.15 |
| ssta_hy15_720p_121f | 116864 | 16 | 4.2 | 12.2 | 41.20 | 33.72 | 1.22 | 122.57 | 110.68 | 1.11 |
| ssta_hy15_720p_241f | 225664 | 16 | 2.5 | 9.1 | 128.19 | 106.43 | 1.20 | 386.43 | 359.43 | 1.08 |
| sta_hy_720p_117f | 109056 | 24 | 0.7 | 5.9 | 142.45 | 117.44 | 1.21 | 428.69 | 393.08 | 1.09 |
| vsa_wan_480p_81f_t64 | 79872 | 12 | 59.0 | 100.0 | 10.05 | 2.68 | 3.75 | 29.41 | 11.84 | 2.48 |
| vsa_wan_720p_81f_t256 | 84480 | 40 | 10.5 | 16.7 | 38.42 | 27.72 | 1.39 | 118.84 | 99.88 | 1.19 |
| vsa_wan_720p_81f_t64 | 184320 | 40 | 59.0 | 100.0 | 172.55 | 48.11 | 3.59 | 500.22 | 185.80 | 2.69 |
