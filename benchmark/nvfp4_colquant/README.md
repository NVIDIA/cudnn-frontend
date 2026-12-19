# NVFP4 MoE backward: fusing the colwise RHT quantization into the FC2 dgrad (dSReLU) kernel

The FC2 weight gradient of an NVFP4 MoE wants the recomputed activation (`moe_act`, a tanh-clamped squared ReLU) Hadamard-transformed
over 16 tokens and quantized to NVFP4 along the token dimension. Unfused, the grouped dSReLU kernel writes that activation in BF16 and a
second kernel (TransformerEngine's colwise RHT NVFP4 quantizer) reads it back. This directory measures the fusion of the second step into
the first, `GroupedGemmDsreluSm100(sample_rht_col=..., sample_sfrht_col=..., sample_rht_norm_const=...[, sample_rht_amax=...])` /
`grouped_gemm_dsrelu_wrapper_sm100(..., rht_norm_const_tensor=..., generate_rht_amax=...)`; see
`docs/operations/gemm_fusions/grouped_gemm_dsrelu.md` for the API.

## Contents

| File | What |
|---|---|
| `bench_baseline.py` | the unfused path: dSReLU kernel (BF16 activation out) + TE colwise RHT NVFP4 quant; prints the software environment |
| `bench_fused.py` | unfused vs fused through the class API (`--rht-amax` adds the exact post-RHT amax of dH1; `--profile` brackets one launch for ncu) |
| `bench_steady.py` | steady-state interleaved A/B of every candidate with NVML clock / power (what matters on power-capped trays); `--rht-amax` adds the exact-amax variant |
| `bench_overlap.py` | both paths while an NCCL all-to-all runs (torchrun, 4 GPUs), sweeping `use_dynamic_sched` and `CUDNNFE_CLUSTER_OVERLAP_MARGIN` |
| `real_expert_m.json` | per-expert token counts of the 8 local experts of a rank, taken from a real MoE routing trace (see below) |

Run from the repository root with a CuTeDSL-capable GPU environment (SM100/SM103; the TE baselines need `transformer_engine`):

```bash
python benchmark/nvfp4_colquant/bench_baseline.py --vectors median_total               # the unfused path (--skip-te: the dSReLU kernel alone)
python benchmark/nvfp4_colquant/bench_fused.py --vectors median_total,max_total        # add --rht-amax for the exact amax
python benchmark/nvfp4_colquant/bench_steady.py --vectors median_total --out steady.json
torchrun --nproc_per_node=4 benchmark/nvfp4_colquant/bench_overlap.py --vector median_total
```

Shapes: 8 experts per rank, `moe_act` width N = 10240, FC2 output K = 3072 (`M x 10240 x 3072`), `activation_func_tanh_clamp_scale = 16`.
The per-expert M are **not** uniform. `real_expert_m.json` holds representative vectors of the observed rank loads (rank totals
49.5k-114.5k rows, per-expert 9-34.7k, median 10 k; the balanced 8 x 10240 case is `uniform_mean`).

## Method

CUDA-event timing, 10 warm-up launches, median of 50, class API (so no wrapper allocation in the timed region), GB300 (152 SMs), one
GPU. The BF16 activation is written to gmem in the unfused case and not at all in the fused one. The TE call quantizes the whole
padded activation as one tensor (not per expert) and, as configured, also computes the post-RHT amax (`with_post_rht_amax=True`).
The table below uses stock TE 2.21.0 with its flat `NVFP4Quantizer` call; the next subsection repeats the baseline with NVIDIA/TransformerEngine
PR #3740 applied and with TE's grouped (per-expert) quantizer.

Environment of the numbers up to the "Second stack" section: GB300, CuTeDSL 4.8.0 (cu13 flavor, CUDA 13.4 compiler), torch 2.14.0a0
(CUDA 13.4), TE 2.21.0, cuDNN backend 9.26.0, this checkout's Python overlaid on FE binding 1.29.1. The second stack (TE 2.20.0.dev0, torch
2.13.0a0, cuDNN backend 9.24, CUDA 13.3 toolchain) is measured in its own section below.

## Results

### Fused vs unfused (no overlap), ms

| vector | padded rows | (a) dSReLU, BF16 act | (b) TE col quant | (c) unfused = a + b | (d) fused | (c)/(d) | saved |
|---|---|---|---|---|---|---|---|
| uniform 8 x 10240 | 81920 | 1.322 | 0.596 | 1.918 | 1.319 | 1.45x | 0.599 |
| median total | 83456 | 1.335 | 0.608 | 1.943 | 1.326 | 1.47x | 0.617 |
| most skewed (34.7k on one expert) | 101376 | 1.614 | 0.725 | 2.339 | 1.623 | 1.44x | 0.716 |
| max total | 115712 | 1.828 | 0.818 | 2.646 | 1.859 | 1.42x | 0.788 |
| min total | 50176 | 0.817 | 0.390 | 1.206 | 0.808 | 1.49x | 0.398 |

`d_row` (dH1) is bit-identical with and without the fusion on every vector. The fused kernel costs the same as the dSReLU kernel alone:
the col quant is hidden. Run-to-run noise is about 1.5 %. The TE kernel moves 3.4-3.5 GB at 5.6-5.8 TB/s, i.e. it is memory bound as expected.

(d) above does **not** include the exact post-RHT amax of dH1 (the 4x bound is free); see the section after next.

### The unfused baseline with TE PR #3740 ("Optimize NVFP4 RHT cast-fusion kernels") and TE's grouped quantizer

PR #3740 (head 6e8a54b9) touches only the Hadamard cast-fusion kernels. Its diff applies cleanly to the TE of this stack (none of the five
files changed on main in between), so only `libtransformer_engine.so` was rebuilt (CUDA 13.4, archs 100/100a/103a; it exports the same 328
`nvte_*` symbols as the stock library) and swapped in through a copy of the `transformer_engine` package on `PYTHONPATH`. The PR's own
quantize test file passes completely with it (592 tests; on the stock library its new `test_grouped_rowwise_equal_splits_without_first_dims`
is the first failure with `-x`, which also shows the swap took effect).

TE colwise RHT NVFP4 quantization of the activation, ms (the post-RHT amax is included):

| vector | flat `quantizer(act)`, stock | flat, PR #3740 | grouped per expert, stock | grouped per expert, PR #3740 |
|---|---|---|---|---|
| uniform 8 x 10240 | 0.599 | 0.600 | 0.759 | 0.592 |
| median total | 0.606 | 0.611 | 0.770 | 0.605 |
| most skewed | 0.723 | 0.725 | 0.916 | 0.726 |
| max total | 0.820 | 0.823 | 1.033 | 0.814 |

The PR does not change the flat path and makes the grouped path about 21 % faster, to the flat path's time. The flat-path baseline used throughout
this README therefore equals the PR's grouped quantizer, and the fused kernel's advantage is unchanged against it: 1.44-1.46x (saves 0.59-0.82 ms).
Against the unpatched grouped quantizer, which is what an unpatched stack would run, it is 1.56-1.58x (saves 0.76-1.02 ms).

### Post-RHT amax of dH1

The global scale of dH1's own colwise quantization needs the post-RHT amax of dH1 (`generate_rht_amax` / `sample_rht_amax`). Two ways:

| (class API, no overlap, ms) | median total | max total |
|---|---|---|
| dSReLU kernel alone | 1.339 | 1.851 |
| fused, `4 * amax_tensor` as the bound (free, a looser scale) | 1.324 | 1.832 |
| fused, exact amax in the RHT warps | 1.666 | 2.287 |
| fused, exact amax in four dedicated amax warps (what ships, 512 threads) | 1.627 | 2.235 |

Here and below, "the 4x bound" is an estimate, not a strict bound: the kernel transforms the BF16-rounded activation and rounds the result through BF16
again, so the exact post-RHT amax can exceed `4 * amax_tensor` by up to 0.8 % (`(1 + 2**-8) ** 2 - 1`; scale by `(1 + 2**-8) ** 2` where a
strict bound is needed).

The exact value is a second 16-token transform per subtile (about 300 more instructions and 16 more shared loads per thread, which have a 2-way
bank conflict). Moving it to its own warps recovered only 3 %, so it is bound by issue slots / shared-memory bandwidth, not by one warp's latency.
It costs 0.29-0.38 ms (22-27 %). The unfused flow needs a separate pass over dH1 for the same number, which I did not measure (one read of
1.7 GB, roughly 0.3 ms), so exact-amax fused is about 1.35x the unfused path and the 4x-bound variant 1.45x. Not tried: a tensor-core
16 x 16 Hadamard for the amax, and a conflict-free layout for the colwise shared-memory reads (it would help the quantization warps too).

### ncu (median-total vector, GB300)

| | unfused dSReLU kernel | fused kernel |
|---|---|---|
| duration (ncu clocks) | 1.32 ms | 1.31 ms |
| DRAM traffic / throughput | 5.62 GB, 4.27 TB/s (54 % of peak) | 4.3 GB, 3.25 TB/s (41 %) |
| issue slots busy / IPC per SM | 28.5 % / 1.16 | 55 % / 2.24 |
| epilogue warp: instructions per 128 x 32 subtile | 466 (7 FMUL, 2 FFMA, 1 MUFU, 1 F2FP per element) | act warps 485, RHT warps 457 |
| epilogue warp: cycles per subtile | ~1865 (25 % of them issuing) | ~1880 |

The hypothesis that the dSReLU epilogue is issue bound is **not** supported: the single epilogue warp per SM sub-partition issues only about a
quarter of the time and the issue slots are 71 % idle. What bounds the kernel is the epilogue's latency: with `num_d_stage == 1` (BF16 output)
every subtile waits for its TMA store to finish reading shared memory between two 4-warp named barriers (34 % of the epilogue samples are barrier
stalls, 21 % long scoreboard). Evidence from stubbing parts out (median-total vector): mainloop only 0.69 ms; K = 128 (epilogue only) 1.29 ms of
the 1.40 ms; two D stages 1.29 ms with bit-identical output (an 8 % win for the unfused kernel that is *not* applied here). Extra C stages, a
third D stage and packed f32x2 math (`vector_f32`, a packed FWHT) gave nothing; the packed FWHT was 3.6 % slower.

The fused design therefore does not add the work to the act warps: four more warps (RHT warps) read the BF16 activation tile the act warps
already stage in shared memory and quantize it, and also issue the dH1 TMA stores, so the act warps never wait on them. The RHT warps issue
~22 % of the time and wait on the act warps ~44 %, i.e. they are not the bottleneck; the SM sub-partitions' issue slots go from 28 % to 55 % busy.

### NCCL overlap (4 GPUs, all-to-all of 250 / 500 MB per rank, median-total vector), ms until the kernel(s) finish

| scheduler | margin (2-SM clusters removed) | fused 250 MB | unfused 250 MB | fused 500 MB | unfused 500 MB |
|---|---|---|---|---|---|
| static | 0 | 1.837 | 2.487 | 2.297 | 2.977 |
| static | 16 | 1.741 | 2.353 | 1.757 | 2.391 |
| dynamic | 0 | 1.489 | 2.078 | 1.577 | 2.193 |
| dynamic | 16 | 1.752 | 2.334 | 1.767 | 2.364 |

(without communication: fused 1.32, unfused 1.94). Dynamic scheduling at margin 0 is best; among static configurations only a large margin
helps. The all-to-all always finished before the kernels did (combined = kernel time + ~3 us), so the kernel slowdown is SM contention, and
the fused kernel stays ~0.6 ms ahead in every cell. The payload sizes are my choice (80 k routed tokens x 3072 latent x BF16 = 500 MB is the
realistic upper end); a real expert-parallel dispatcher (for example HybridEP) runs its own SM budget, so the margin that matters there should
be re-swept in the real stack.

### CuTeDSL version / compiler flavor (python/cudnn/AGENTS.md Rule 7)

The 7 layout / amax / wrapper tests pass cold (empty JIT caches, separate processes) on DSL 4.8.0 and 4.8.1, each with the cu12 (CUDA 12.9) and
cu13 (CUDA 13.4) compilers. The fused kernel takes 1.33-1.34 ms (median total) / 1.61-1.64 ms (most skewed) in every flavor; the unfused dSReLU
kernel the same within 0.5 %. The kernel stack needs DSL >= 4.8.0 (4.6.0 cannot import it at all: `FastDivmodDivisorV2`).

### Second stack (GB300 trays at a 1400 W power cap)

The same measurements on a second software stack: GB300 tray (1400 W cap, 2070 MHz max SM clock), CUDA 13.3 toolchain (ptxas 13.3), torch
2.13.0a0, **stock TE 2.20.0.dev0** (it has `tex.group_quantize`), cuDNN backend 9.24. The stack's own FE (1.28.0) has none of these kernels, so
this checkout's `python/cudnn` is laid over the FE 1.33.0 native module on `PYTHONPATH`. The numbers below were measured with the stack's
bundled CuTeDSL build; the correctness tests were also run with the public 4.8.0 wheels in front of it.

This section was re-measured on the final tree, after the rebase onto the current `develop`. Everything above it (the first stack, TE PR #3740, the amax
and ncu tables, the DSL-flavor matrix) was measured earlier, on the tree before that rebase, and can differ from this section by a few percent. The
kernel file at the end of that work differs from the final one only in two `set_name_prefix` calls and an `Int32` cast.

*Correctness.* The 8 tests of `test_grouped_gemm_dsrelu_rht_col.py` and the 7 of `test_grouped_gemm_dsrelu_rht_col_determinism.py` (replay, neighbor
isolation, warm stress) pass with public 4.8.0 in front of the stack (15 passed). With the bundled DSL 13 pass and the 2 warm-stress tests skip, because
their positive control cannot be built there. Of the first file, seven tests check the
layout, scales, amax and wrapper behaviour. The eighth, `test_dsrelu_fused_rht_col_feeds_wgrad`, hands the fused buffers to
`grouped_gemm_wgrad_wrapper_sm100(input_order="tensor_ragged")` as its B operand (data viewed as the K-major `(tokens, N)` operand, scales as
`sfb_tensor`, global decode scale `1 / rht_norm_const`), and the resulting dW is **bit-identical** to an independent decode of the same buffers
followed by a float32 product (max |dW - ref| = 0, max |dW| = 260). Against the unquantized post-RHT activation dW has the expected NVFP4 error
(relative Frobenius 0.093). Operand A (the FC2 output gradient in a real pipeline) is a random NVFP4 tensor in that test. The test is RED on three
mis-fed variants (scale buffer shifted by one 512-byte atom, data shifted by one byte, global decode scale doubled).

*Burst timing* (event timing as in Method; (b) = TE's flat quantizer, (b') = TE's grouped per-expert quantizer), ms. The dH1 output is
bit-identical to the unfused kernel's on every vector:

| vector | padded rows | (a) dSReLU | (b) TE flat | (c) = a + b | (b') TE grouped | (c') = a + b' | (d) fused | (c)/(d) | (c')/(d) |
|---|---|---|---|---|---|---|---|---|---|
| uniform 8 x 10240 | 81920 | 1.381 | 0.606 | 1.987 | 0.760 | 2.141 | 1.320 | 1.50x | 1.62x |
| median total | 83456 | 1.400 | 0.614 | 2.014 | 0.768 | 2.167 | 1.324 | 1.52x | 1.64x |
| most skewed | 101376 | 1.693 | 0.730 | 2.424 | 0.910 | 2.604 | 1.619 | 1.50x | 1.61x |
| max total | 115712 | 1.922 | 0.824 | 2.746 | 1.028 | 2.949 | 1.838 | 1.49x | 1.60x |
| min total | 50176 | 0.860 | 0.400 | 1.260 | 0.493 | 1.353 | 0.815 | 1.55x | 1.66x |

Stock TE 2.20's flat quantizer is as fast as 2.21's and its grouped quantizer as slow (0.77 ms vs 0.76 ms on the median vector), so TE 2.20's grouped
path is the slower baseline that PR #3740 speeds up on newer TE. In this run the fused kernel takes 0.95-0.96x the time of the dSReLU kernel alone (it
does not write the BF16 activation), where the same measurement before the rebase, on another tray, gave 1.00x (dSReLU alone 1.345 ms against 1.400 ms
here on the median vector; I did not isolate the cause). The speedups here are therefore about 0.05x above the earlier second-stack ones
(1.44-1.47x flat, 1.54-1.59x grouped) and the first stack's (1.42-1.49x). The steady-state table below compares in clock-independent terms.

With the exact post-RHT amax of dH1 (`bench_fused.py --rht-amax`, same method, another tray), median / max / min total: dSReLU alone 1.402 / 1.931 /
0.862 ms, TE flat quantizer 0.622 / 0.832 / 0.402, unfused 2.024 / 2.764 / 1.264, fused with the exact amax 1.465 / 2.009 / 0.899 (1.04x of the dSReLU
time), i.e. 1.38x / 1.38x / 1.41x against the flat quantizer and 1.48x / 1.48x / 1.51x against the grouped one. The 4x bound stays free.

*The unfused kernel is unchanged by this change.* On one node, interleaved three times (`bench_baseline.py --skip-te`, wrapper API, so the absolute
times include its allocations): the base commit's kernel and API against this branch with the fused mode off give 1.483 / 1.477 ms (median total, mean of
three medians) and 1.999 / 1.999 ms (max total), with identical dH1 fingerprints. The shift of the dSReLU baseline against the pre-rebase run above is
therefore not caused by this change.

*Steady state* (`bench_steady.py`: every candidate runs back to back for 2 s, three interleaved rounds, mean; NVML clock and power), ms:

| | median total | max total | min total |
|---|---|---|---|
| (a) dSReLU | 1.403 | 1.946 | 0.846 |
| (b) TE flat | 0.557 | 0.765 | 0.344 |
| (c) = a then b in one loop | 1.933 | 2.670 | 1.179 |
| (b') TE grouped | 0.715 | 0.973 | 0.444 |
| (c') = a then b' | 2.092 | 2.880 | 1.281 |
| (d) fused | 1.358 | 1.877 | 0.819 |
| (d) + exact post-RHT amax of dH1 | 1.489 | 2.060 | 0.902 |
| (c)/(d) | 1.42x | 1.42x | 1.44x |
| (c')/(d) | 1.54x | 1.53x | 1.56x |
| time saved vs (c) / (c') | 0.57 / 0.73 | 0.79 / 1.00 | 0.36 / 0.46 |
| cost of the exact amax | +0.13 (10 %) | +0.18 (10 %) | +0.08 (10 %) |

The dSReLU kernel, the fused kernel and the exact-amax variant run at the 1400 W cap for 100 % of the samples, at 1.97-2.03 GHz (95-98 % of the
maximum) and 1.36-1.37 kW; the TE quantizers are memory bound and do not reach the cap (2.07 GHz, 0.9-1.1 kW). The work per call in
clock-independent terms (ms x MHz) is 2.673 Mcycles fused vs 2.832 for the dSReLU kernel alone on the median vector (-5.6 %): the quantization costs
no cycles under the cap, and the fused kernel is 3-5 % faster in time than the BF16-writing kernel it extends. A likely reason is its two D stages (the
act warps do not wait for a TMA store), which the ncu section above measured as an 8 % win for the unfused kernel; I did not isolate it. NVFP4 is far
less power-hungry than BF16 GEMMs of this size, so the cap only costs about 2-5 % of the clock here. The steady-state speedup (1.42-1.44x / 1.53-1.56x) is below the burst one
(1.49-1.55x / 1.60-1.66x) because a back-to-back TE quantizer amortizes its launch gap (0.557 ms against 0.614 ms in the burst); the saved time is
0.4-1.0 ms per call. A first steady-state run on another tray gave dSReLU 1.435 ms and fused 1.368 ms on the median vector (1.43x / 1.53x), so
trays differ by a few percent in the absolute times and by 0.01x in the ratios. The exact amax costs 10 % on top of the fused kernel here (15 % in an earlier
steady-state run of this stack, 22-27 % in the first stack's burst numbers), i.e. the "free" 4x bound remains the cheaper switch.

*NCCL overlap* (4 GPUs of one tray, all-to-all of 250 / 500 MB per rank from a side thread, median-total vector, flat TE quantizer in the
unfused arm), ms until the kernel(s) finish:

| scheduler | margin | fused 250 MB | unfused 250 MB | fused 500 MB | unfused 500 MB |
|---|---|---|---|---|---|
| static | 0 | 1.837 | 2.532 | 2.292 | 3.026 |
| static | 16 | 1.726 | 2.420 | 1.751 | 2.455 |
| dynamic | 0 | 1.471 | 2.130 | 1.565 | 2.236 |
| dynamic | 16 | 1.717 | 2.405 | 1.740 | 2.429 |

The same picture as on the first stack: `use_dynamic_sched` at margin 0 is best for both arms; a margin of 16 helps the static scheduler (0.11 ms at
250 MB, 0.54-0.57 ms at 500 MB) and costs the dynamic one 0.2-0.3 ms; and the fused kernel stays 0.66-0.73 ms ahead in every cell. The 4 GPUs of a
tray share one NVLink domain, so this does not model the SM budget of a real expert-parallel dispatcher (for example HybridEP) either.

*TE PR #3740 on TE 2.20.0.dev0.* It does not apply: the PR is built on a TE main from December, TE 2.20.0.dev0 (October) lacks the null-amax
handling and the thread layout of that main, and a 3-way merge of the PR onto it conflicts in 3 of the 4 kernel files (4 hunks in
`*_row_cast_col_hadamard_transform_cast_fusion.cu`). Backporting it means reworking the warp-group layout of those kernels, which is TE's job. The
baseline above is therefore stock TE 2.20; the first stack shows what the PR gives on a newer TE.

## Not covered

* An earlier attempt that adds the quantization to the existing act warps was not measured. The analysis above predicts that it does not pay (it
  lengthens a latency-bound critical path).
* MXFP8: the fusion is the NVFP4 colwise RHT quantization and has no MXFP8 counterpart here.
* An end-to-end training step (MCore + TE calling the fused kernel and the wgrad GEMM): the wgrad consumption is tested at the kernel level only
  (above), and operand A of that test is random NVFP4 data.
* TE PR #3740 on TE 2.20 (does not apply, see above).
