# NVFP4 MoE backward: fusing the colwise RHT quantization into the FC2 dgrad (dSReLU) kernel

The FC2 weight gradient of an NVFP4 MoE wants the recomputed activation (`moe_act`, a tanh-clamped squared ReLU) Hadamard-transformed
over 16 tokens and quantized to NVFP4 along the token dimension. Unfused, the grouped dSReLU kernel writes that activation in BF16 and a
second kernel (TransformerEngine's colwise RHT NVFP4 quantizer) reads it back. This directory measures the fusion of the second step into
the first, `GroupedGemmDsreluSm100(sample_rht_col=..., sample_sfrht_col=..., sample_rht_norm_const=...[, sample_rht_amax=...], rht_sign_mask=...)` /
`grouped_gemm_dsrelu_wrapper_sm100(..., rht_norm_const_tensor=..., generate_rht_amax=..., rht_sign_mask=...)`; see
`docs/operations/gemm_fusions/grouped_gemm_dsrelu.md` for the API.

## Contents

| File | What |
|---|---|
| `bench_baseline.py` | the unfused path: dSReLU kernel (BF16 activation out) + TE colwise RHT NVFP4 quant; prints the software environment |
| `bench_fused.py` | unfused vs fused through the class API (`--rht-sign-mask 0xD7E8 --per-expert-norm`: TE's configuration; `--rht-amax` adds the exact post-RHT amax of dH1 and TE's own pass for it; `--profile` brackets one launch for ncu) |
| `bench_steady.py` | steady-state interleaved A/B of every candidate with NVML clock / power (what matters on power-capped trays); same flags |
| `bench_overlap.py` | both paths while an NCCL all-to-all runs (torchrun, 4 GPUs), sweeping `use_dynamic_sched` and `CUDNNFE_CLUSTER_OVERLAP_MARGIN` |
| `synthetic_expert_m.json` | synthetic per-expert token counts of 8 local experts (seeded, not measured routing data; see below) |

Run from the repository root with a CuTeDSL-capable GPU environment (SM100, SM103 or SM107; the TE baselines need `transformer_engine`):

```bash
TE_CFG="--rht-sign-mask 0xD7E8 --per-expert-norm"
python benchmark/nvfp4_colquant/bench_baseline.py --vectors median_total               # the unfused path (--skip-te: the dSReLU kernel alone)
python benchmark/nvfp4_colquant/bench_fused.py --vectors median_total,max_total --rht-amax $TE_CFG
python benchmark/nvfp4_colquant/bench_steady.py --vectors median_total --rht-amax $TE_CFG --out steady.json
torchrun --nproc_per_node=4 benchmark/nvfp4_colquant/bench_overlap.py --vector median_total --rht-sign-mask 0xD7E8
```

Shapes: 8 experts per rank, `moe_act` width N = 10240, FC2 output K = 3072 (`M x 10240 x 3072`), `activation_func_tanh_clamp_scale = 16`.
The per-expert M are **not** uniform. The vectors of `synthetic_expert_m.json` are synthetic per-expert token counts: seeded Dirichlet
splits of round totals, with the skew of MoE routing. They are not measured routing data. The tables below use `bench_fused.py`'s five
default vectors; the file also holds `p25_total`, `p75_total` and `tiny_expert` (one expert with 16 tokens), which can be passed to `--vectors`.

| Vector | M_e (8 experts) | Σ M_e |
|---|---|---:|
| `min_total` | 5542, 4520, 4694, 6295, 4410, 14550, 4673, 4468 | 49,152 |
| `uniform_mean` | 10240 × 8 | 81,920 |
| `median_total` | 9573, 11192, 14756, 6746, 13195, 9916, 7655, 8887 | 81,920 |
| `most_skewed` | 9089, 10742, 5847, 8896, 34322, 12656, 11965, 4787 | 98,304 |
| `max_total` | 12540, 25341, 7822, 18995, 7889, 10868, 6546, 24687 | 114,688 |

## Method

*Burst*: CUDA-event timing, 10 warm-up launches, median of 50, class API (so no wrapper allocation in the timed region), one GPU; every
candidate of a vector is measured in the same process. *Steady state*: `bench_steady.py` runs every candidate back to back for 2 s, in
three interleaved rounds, and samples the SM clock and board power through NVML.

The fused kernel runs in TransformerEngine's NVFP4 configuration: `rht_sign_mask=0xD7E8`, the random sign mask of TE's default
`NVFP4Quantizer` (which the TE baselines below also use, so both paths compute the same transform), and one global encode scale per expert
(`2688 / (4 * amax)` of each expert's activation; the values change which codes are written, not the work). The BF16 activation is written
to gmem in the unfused case and not at all in the fused one. TE's flat quantizer quantizes the whole padded activation as one tensor, its
grouped quantizer (`tex.group_quantize`) every expert on its own, as a training stack does; both also compute the post-RHT amax
(`with_post_rht_amax=True`).

Stack: one GB300 tray (152 SMs per GPU, 1400 W power cap, 2070 MHz maximum SM clock), driver 580.167.08, torch 2.13.0a0 (CUDA 13.3),
stock TE 2.20.0.dev0, cuDNN backend 9.24, public CuTeDSL 4.8.0 wheels (cu13 flavor, CUDA 13.4 compiler) in front of the stack's own
CuTeDSL build, and this checkout's `python/cudnn` over the FE 1.33.0 native module.

## Results

### Fused vs unfused, burst, ms

(b) = TE's flat quantizer, (b') = TE's grouped per-expert quantizer.

| vector | (a) dSReLU, BF16 act | (b) TE flat | (c) = a + b | (b') TE grouped | (c') = a + b' | (d) fused | (c)/(d) | (c')/(d) | saved vs (c) / (c') |
|---|---|---|---|---|---|---|---|---|---|
| uniform 8 x 10240 | 1.379 | 0.628 | 2.007 | 0.782 | 2.162 | 1.336 | 1.50x | 1.62x | 0.67 / 0.83 |
| median total | 1.383 | 0.624 | 2.006 | 0.767 | 2.150 | 1.338 | 1.50x | 1.61x | 0.67 / 0.81 |
| most skewed | 1.652 | 0.741 | 2.393 | 0.912 | 2.564 | 1.611 | 1.49x | 1.59x | 0.78 / 0.95 |
| max total | 1.931 | 0.844 | 2.775 | 1.048 | 2.979 | 1.902 | 1.46x | 1.57x | 0.87 / 1.08 |
| min total | 0.858 | 0.418 | 1.277 | 0.512 | 1.371 | 0.834 | 1.53x | 1.64x | 0.44 / 0.54 |

`d_row` (dH1) is bit-identical to the unfused kernel's on every vector, with and without the exact amax below. The fused kernel takes
0.97-0.99x the time of the dSReLU kernel alone: the quantization is hidden behind the GEMM and the BF16 activation is no longer written.
Run-to-run noise is about 1.5 %.

The TE configuration costs nothing measurable. The same GPU with the plain transform and one repeated encode scale (`--skip-te`, no
flags) gave 1.345 ms (median total) and 1.859 ms (max total) for (d), against 1.338 and 1.902 ms above, i.e. -0.5 % and +2.3 %, inside
the spread of the individual launches (1.84-1.92 ms on the max-total vector). The mask resolves into negations at trace time, and the
per-expert scale is one more load per tile.

### The post-RHT amax of dH1

TE quantizes dH1 (the FC1 output gradient) rowwise for the FC1 dgrad and colwise with the RHT for the FC1 wgrad, which needs the
per-expert pre-RHT and post-RHT amax of dH1. The pre-RHT amax is `amax_tensor`, which the kernel always writes. The post-RHT amax can
come three ways, ms:

| vector | (d) fused, 4x bound from `amax_tensor` (free) | (e) fused, exact amax in-kernel | (e) - (d) | (f) TE's amax pass of dH1 | (d) + (f) | (d) + (f) - (e) | bound / exact |
|---|---|---|---|---|---|---|---|
| uniform 8 x 10240 | 1.336 | 1.508 | +0.172 (13 %) | 0.242 | 1.578 | 0.070 | 6.6-7.0 |
| median total | 1.338 | 1.495 | +0.157 (12 %) | 0.244 | 1.583 | 0.088 | 6.0-7.9 |
| most skewed | 1.611 | 1.793 | +0.181 (11 %) | 0.289 | 1.901 | 0.108 | 6.3-7.4 |
| max total | 1.902 | 2.081 | +0.179 (9 %) | 0.335 | 2.237 | 0.156 | 6.3-7.3 |
| min total | 0.834 | 0.935 | +0.101 (12 %) | 0.155 | 0.989 | 0.053 | 5.9-7.0 |

- (e) is `generate_rht_amax` (`--rht-amax`): four more warps transform each dH1 subtile a second time and reduce it to the per-expert
  maximum. It costs 9-13 % of the fused kernel.
- (f) is the device time of TE's amax kernels (`GraphSafeGroupHadamardAmaxTmaKernel` plus the zeroing of its outputs) inside TE's grouped
  quantization of dH1 (rowwise + colwise RHT), read from the PyTorch profiler: this TE has no standalone entry for that pass (newer TE has
  `tex.nvfp4_group_hadamard_amax`, which `bench_fused.py` times directly when present). The kernel computes the pre- and post-RHT amax
  in one read of dH1. With (e) the TE side can skip it, so (e) is 0.05-0.16 ms faster than (d) followed by (f).
- Counting that pass on the unfused side, the exact-amax fused kernel is 1.49-1.53x the flat and 1.59-1.63x the grouped unfused path,
  i.e. ((c) + (f)) / (e) and ((c') + (f)) / (e).
- The free alternative is the bound `4 * (1 + 2**-8) ** 2 * amax_tensor`, which held on every expert. On these random inputs it is
  5.9-7.9 times the exact value. A global scale that much too large divides every block scale of dH1's colwise quantization by the same
  factor (about 2.6-3 binades): blocks whose scale then falls below E4M3's normal range lose precision. Whether that matters for training
  is a convergence question these random inputs cannot answer.

### Steady state

`bench_steady.py`, same configuration (`--rht-amax`, TE flags), mean of three interleaved 2 s rounds, ms:

| | median total | max total | min total |
|---|---|---|---|
| (a) dSReLU | 1.410 | 1.970 | 0.861 |
| (b) TE flat | 0.560 | 0.773 | 0.348 |
| (c) = a then b in one loop | 1.942 | 2.701 | 1.194 |
| (b') TE grouped | 0.710 | 0.981 | 0.446 |
| (c') = a then b' | 2.070 | 2.872 | 1.282 |
| (d) fused | 1.389 | 1.942 | 0.855 |
| (e) fused, exact post-RHT amax | 1.542 | 2.155 | 0.944 |
| (c)/(d) | 1.40x | 1.39x | 1.40x |
| (c')/(d) | 1.49x | 1.48x | 1.50x |
| time saved vs (c) / (c') | 0.55 / 0.68 | 0.76 / 0.93 | 0.34 / 0.43 |
| cost of the exact amax, (e) - (d) | +0.15 (11 %) | +0.21 (11 %) | +0.09 (11 %) |

The dSReLU kernel, the fused kernel and the exact-amax variant run at the 1400 W cap for 100 % of the samples, at 1.93-1.99 GHz (93-96 % of
the maximum) and 1.36-1.38 kW; the TE quantizers are memory bound and stay below the cap (2.07 GHz, 1.0-1.24 kW). The fused kernel draws
more power per cycle than the dSReLU kernel (1.94 against 1.98 GHz under the same cap) and is still 0.7-1.5 % faster in time; in
clock-independent terms (ms x MHz) it needs 2.69 Mcycles against 2.80 on the median vector (-3.8 %; -3.8 % max, -2.6 % min). The
steady-state speedups (1.39-1.40x / 1.48-1.50x) are below the burst ones (1.46-1.53x / 1.57-1.64x) mainly because a back-to-back TE
quantizer amortizes its launch gap (0.560 ms against 0.624 ms in the burst on the median vector). The exact amax costs 11 % here, in line
with the 9-13 % of the burst.

### NCCL overlap

4 GPUs of one tray, an all-to-all of 250 / 500 MB per rank from a side thread, median-total vector, flat TE quantizer in the unfused arm,
`--rht-sign-mask 0xD7E8` with one shared encode scale (the scale values do not change the work, see above). Median over ranks of the per-rank
median, ms until the kernel(s) finish:

| scheduler | margin (2-SM clusters removed) | fused 250 MB | unfused 250 MB | fused 500 MB | unfused 500 MB |
|---|---|---|---|---|---|
| static | 0 | 1.831 | 2.534 | 2.306 | 3.017 |
| static | 16 | 1.758 | 2.381 | 1.769 | 2.416 |
| dynamic | 0 | 1.486 | 2.117 | 1.579 | 2.228 |
| dynamic | 16 | 1.744 | 2.393 | 1.768 | 2.416 |

`use_dynamic_sched` at margin 0 is best for both arms; a margin of 16 helps the static scheduler (0.07-0.15 ms at 250 MB, 0.54-0.60 ms at
500 MB) and costs the dynamic one 0.19-0.28 ms; the fused kernel stays 0.62-0.71 ms ahead in every cell. The 4 GPUs of a tray share one
NVLink domain, so this does not model the SM budget of a real expert-parallel dispatcher (for example HybridEP).

### On SM107

One VR NVL72 GPU (SM107, 2300 W power cap, 2424 MHz maximum SM clock, driver 620.70.10) with CuTe DSL 4.8.0 (CUDA 13.4 compiler),
PyTorch 2.14.0a0 (CUDA 13.4), TE 2.20.2 and cuDNN backend 9.26.0, this change's `python/cudnn` over the FE 1.32.0 native module (every
run logged that no `cudnn` module loaded from outside the tree). Same flags and vectors as above. The test runs are recorded in
[test/python/determinism_goldens/README.md](../../test/python/determinism_goldens/README.md). Burst, ms, median of two rounds:

| vector | (a) dSReLU, BF16 act | (c) = a + b | (c') = a + b' | (d) fused | (e) fused, exact amax | (c)/(d) | (c')/(d) | (d)/(a) |
|---|---|---|---|---|---|---|---|---|
| uniform 8 x 10240 | 0.812 | 1.223 | 1.249 | 0.740 | 0.848 | 1.65x | 1.69x | 0.910 |
| median total | 0.794 | 1.212 | 1.252 | 0.745 | 0.853 | 1.63x | 1.68x | 0.939 |
| most skewed | 0.940 | 1.429 | 1.487 | 0.890 | 1.019 | 1.61x | 1.67x | 0.947 |
| max total | 1.087 | 1.601 | 1.728 | 1.035 | 1.185 | 1.55x | 1.67x | 0.952 |
| min total | 0.488 | 0.748 | 0.779 | 0.468 | 0.533 | 1.60x | 1.66x | 0.959 |

Steady state (`bench_steady.py`, as above):

| | median total | max total |
|---|---|---|
| (c)/(d) / (c')/(d) | 1.43x / 1.47x | 1.43x / 1.47x |
| (d)/(a) | 0.997 | 1.001 |
| cost of the exact amax, (e) - (d) | +10.4 % | +10.7 % |
| SM clock, (a) / (d) / (e) | 2286 / 2174 / 2262 MHz | 2290 / 2174 / 2257 MHz |

- **The GB300 results hold on SM107.** Against the unfused paths the fused kernel is 1.55-1.65x / 1.66-1.69x in burst (GB300:
  1.46-1.53x / 1.57-1.64x) and 1.43x / 1.47x in steady state (GB300: 1.39-1.40x / 1.48-1.50x). `d_row` is bit-identical to the
  unfused kernel's with and without the exact amax, and the exact amax stays within the bound on every expert.
- **Under the power cap the fused kernel only matches the dSReLU kernel alone.** Every dSReLU variant runs at the 2300 W cap. The
  fused kernel needs 5 % fewer cycles (1.772 against 1.870 Mcycles on the median vector), but its clock settles 4.9 % lower (GB300: 2 %).
- The exact amax costs 14-15 % in burst and 10-11 % in steady state (GB300: 9-13 % and 11 %).
- `vector_f32=True` is slower here too: +3.1 to +3.7 % for (d), +4.6 to +7.4 % for (e).

### In TransformerEngine and a training step

A trial TransformerEngine change routes the NVFP4 SReLU grouped MLP's FC2 dgrad through the fused path: sign mask 0xD7E8, one encode
scale per expert, and either the 4x bound or the exact post-RHT amax of dH1 (which replaces TE's own amax pass). TE's NVFP4 RHT
grouped-MLP tests passed with both amax choices.

In a 64-GPU NVFP4 MoE training run on GB300 trays, one run of 250 iterations per arm, rank 0's profile showed:

- **Kernel time.** Both arms also ran a faster FC1 GLU-Hadamard kernel. Against a baseline with neither change, the FC1, dSReLU,
  colwise RHT cast, Hadamard amax and NVFP4 transpose kernels took 16.5 ms less per step with the bound and 22.9 ms less with the exact
  amax (0.9 % and 1.2 % of the step). FC1 accounts for about 10 ms of each.
- **Per call.** The fused kernel took about 9 % longer than the dSReLU kernel it replaces, against 0.97-0.99x in the benchmark above.
  It removes a 0.32 ms colwise RHT cast per call, plus a 0.26 ms amax pass with the exact amax. The run predates the fix in the next
  section: its activations have many all-zero blocks, which the benchmark's random input does not.
- **Step time.** -0.22 % (bound) and -0.51 % (exact) against the baseline, within one standard error of the run (0.4-0.8 %).

### All-zero 16-token blocks

Trained squared-ReLU activations are mostly zero, so many 16-token blocks are all zero and get decode scale 0. The encode scale of a
block is `min(1 / (decode scale * gd), FLT_MAX)` with an IEEE reciprocal (`rcp.rn.f32`, which keeps TE's bytes). A zero input fails
the reciprocal's fast-path range check, so those lanes called its slow subroutine and their warps diverged. A GPU-metrics profile of the
training run above showed the fused kernel spending 11 % more cycles per call than the dSReLU kernel at the same SM clock, with equal
tensor-core and DRAM work. `encode_scale_rcp` now returns `FLT_MAX` for a +0 input, the value the reciprocal gave, without computing it.

The outputs are unchanged byte for byte. Every output of the three kernels below matches the previous kernel's in every data mode,
except `dprob`, which already differs between two runs of the previous kernel. The helper also matches `min(rcp.rn(x), FLT_MAX)` on
all 2^32 f32 inputs on both GPUs.

The kernels are called as TE calls them: the wrapper with the dynamic scheduler, `use_dsrelu_reuse`, discrete expert weights, sign mask
0xD7E8 and one encode scale per expert, on the uniform 8 x 10240 vector. Times are the median of 40 CUDA-graph replays in ms, averaged
over two runs in opposite order on two GPUs, previous kernel -> this one:

| GPU | activation input | zero-scale blocks | (a) dSReLU | (d) fused | (e) fused, exact amax | (d)/(a) |
|---|---|---|---|---|---|---|
| GB300 | uniform random | 0.1 % | 1.391 | 1.291 -> 1.297 (+0.5 %) | 1.479 -> 1.477 (-0.2 %) | 0.928 -> 0.933 |
| GB300 | 90 % of values negative | 31.5 % | 1.389 | 1.526 -> 1.296 (-15.1 %) | 1.725 -> 1.475 (-14.5 %) | 1.099 -> 0.933 |
| GB300 | all negative | 100 % | 1.390 | 1.462 -> 1.295 (-11.4 %) | 1.667 -> 1.474 (-11.6 %) | 1.052 -> 0.932 |
| SM107 | uniform random | 0.1 % | 0.809 | 0.737 -> 0.770 (+4.5 %) | 0.942 -> 0.944 (+0.2 %) | 0.911 -> 0.952 |
| SM107 | 90 % of values negative | 31.5 % | 0.809 | 0.889 -> 0.770 (-13.4 %) | 1.004 -> 0.943 (-6.0 %) | 1.099 -> 0.952 |
| SM107 | all negative | 100 % | 0.809 | 0.853 -> 0.770 (-9.8 %) | 0.978 -> 0.944 (-3.5 %) | 1.055 -> 0.952 |

- **The fused kernel no longer depends on the data.** With 90 % of the inputs negative it was 1.10x the dSReLU kernel, close to the
  training run. Now it takes 0.93x (GB300) and 0.95x (SM107) of it on every input.
- **Uniform random input costs (d) +4.5 % on SM107** and nothing beyond noise elsewhere. Two other exact forms of the guard, a
  hand-written reciprocal fast path and a branch around the reciprocal, cut that to +2.1 % and +2.5 %. On SM107 they cost (e) +3.7 % and
  +2.3 % instead, and on GB300 they cost (d) +1.6 % and +2.2 %. These differences come from how the whole epilogue is scheduled, not
  from the guard's own latency.
- The burst and steady-state tables above were measured before this change, on uniform random input.

## Earlier measurements

Measured before the switch to synthetic token counts, on unpublished vectors with the same names and similar totals, and on the tree
before the sign mask, the per-expert encode scales and the rebase onto `develop`. They explain the design and are not repeated above.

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

The exact post-RHT amax is a second 16-token transform per subtile (about 300 more instructions and 16 more shared loads per thread, which have a
2-way bank conflict). Computed in the RHT warps it was 2-3 % slower than in the four dedicated amax warps that ship, so it is bound by issue
slots / shared-memory bandwidth, not by one warp's latency. Not tried: a tensor-core 16 x 16 Hadamard for the amax, and a conflict-free layout for the
colwise shared-memory reads (it would help the quantization warps too).

### The unfused baseline with TE PR #3740 ("Optimize NVFP4 RHT cast-fusion kernels")

On TE 2.21 (CUDA 13.4), with only `libtransformer_engine.so` rebuilt from NVIDIA/TransformerEngine PR #3740 (head 6e8a54b9), TE colwise RHT
NVFP4 quantization of the activation, ms (the post-RHT amax is included):

| vector | flat `quantizer(act)`, stock | flat, PR #3740 | grouped per expert, stock | grouped per expert, PR #3740 |
|---|---|---|---|---|
| uniform 8 x 10240 | 0.599 | 0.600 | 0.759 | 0.592 |
| median total | 0.606 | 0.611 | 0.770 | 0.605 |
| most skewed | 0.723 | 0.725 | 0.916 | 0.726 |
| max total | 0.820 | 0.823 | 1.033 | 0.814 |

The PR does not change the flat path and makes the grouped path about 21 % faster, to the flat path's time. With it, the fused kernel's
advantage over the grouped quantizer becomes the one over the flat quantizer, the (c)/(d) column above. The PR does not apply to TE 2.20
(the stack above): a 3-way merge conflicts in 3 of its 4 kernel files, because TE 2.20 lacks the null-amax handling and the thread layout
the PR builds on.

### CuTeDSL version / compiler flavor (python/cudnn/AGENTS.md Rule 7)

The layout / amax / wrapper tests passed cold (empty JIT caches, separate processes) on DSL 4.8.0 and 4.8.1, each with the cu12 (CUDA 12.9) and
cu13 (CUDA 13.4) compilers. The fused kernel took 1.33-1.34 ms on the median-total vector in every flavor, and the unfused dSReLU kernel the
same time within 0.5 %. The kernel stack needs DSL >= 4.8.0 (4.6.0 cannot import it at all: `FastDivmodDivisorV2`).

## Not covered

* SM100 (B200): neither timings nor tests.
* The NCCL overlap sweep on SM107.
* MXFP8: the fusion is the NVFP4 colwise RHT quantization and has no MXFP8 counterpart here.
* The convergence effect of the 4x bound. The wgrad consumption is tested at the kernel level (`test_dsrelu_fused_rht_col_feeds_wgrad`),
  with a random NVFP4 operand A.
* The training step with the all-zero-block fix: the run was not repeated. The 90 %-negative input reproduces its per-call ratio.
* An earlier design that adds the quantization to the existing act warps was not measured; the ncu analysis predicts that it does not pay (it
  lengthens a latency-bound critical path).
