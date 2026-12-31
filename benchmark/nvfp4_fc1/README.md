# NVFP4 MoE FC1 forward on GB300: fused SReLU and RHT amax epilogue

These benchmarks time `GroupedGemmGluHadamardSm100` with `act_func="srelu"`, `tanh_clamp_scale=16.0` and
Transformer Engine's (TE) columnwise sign mask `0xD7E8`. This is the MoE FC1 forward GEMM. It writes four outputs:

- C, the BF16 pre-activation;
- D, the BF16 `moe_act = s² · tanh(relu(α·acc) / s)² · prob`, with s = 16;
- Amax, the per-expert amax of D;
- PostRhtAmax, the per-expert amax of D after the 16-point random Hadamard transform (RHT).

TE then quantizes D to NVFP4 twice: rowwise for the FC2 forward and columnwise with the RHT for the FC2 weight
gradient. When FC1 hands TE both amaxes, TE no longer needs its own Hadamard amax pass over D.

## Problem

- **Shapes:** 8 experts per GPU. A is M_e × K and B_e is N × K, with N = 10240 and K = 3072. M_e is padded to 256 per expert.
- **Formats:** NVFP4 throughout: E2M1 values with an E4M3 scale per 16 elements.
- **Kernel configuration:** 2-CTA `tcgen05` MMA, a 256 × 256 tile, cluster (2, 1) and the dynamic persistent scheduler
  (`use_dynamic_sched=True`, which is what TE passes).
- **Token counts:** M_e vectors are synthetic per-expert token counts
  ([synthetic_expert_m.json](synthetic_expert_m.json)): seeded Dirichlet splits of round totals, with the skew of
  MoE routing. They are not measured routing data.

| Vector | M_e (8 experts) | Σ M_e |
|---|---|---:|
| `min_total` | 5542, 4520, 4694, 6295, 4410, 14550, 4673, 4468 | 49,152 |
| `uniform_mean` | 10240 × 8 | 81,920 |
| `median_total` | 9573, 11192, 14756, 6746, 13195, 9916, 7655, 8887 | 81,920 |
| `most_skewed` | 9089, 10742, 5847, 8896, 34322, 12656, 11965, 4787 | 98,304 |
| `max_total` | 12540, 25341, 7822, 18995, 7889, 10868, 6546, 24687 | 114,688 |

Most timings below were measured on unpublished token-count vectors with the same names, 49K to 115K tokens in total
and a similar skew. [On the synthetic vectors](#on-the-synthetic-vectors) repeats the develop A/B, TE's quantization and
the overlap sweep on the vectors above, and every conclusion holds there. Across the 30 timings both sets report
(develop and final, three variants, five vectors), the synthetic vectors' medians range from 2.6 % lower to 1.0 %
higher. `most_skewed` differs most, at 2.2–2.6 % lower.

## Running

```bash
python -c "import cudnn; print(cudnn.__file__)"   # an editable install pins one checkout: confirm it is this one
python benchmark/nvfp4_fc1/bench_fc1.py           # every variant on the five vectors above
python benchmark/nvfp4_fc1/bench_fc1.py --vectors median_total --variants fused,epi_proxy
python benchmark/nvfp4_fc1/bench_fc1.py --vectors median_total --profile fused   # one launch between cudaProfilerStart/Stop, for ncu
torchrun --nproc_per_node=4 benchmark/nvfp4_fc1/bench_overlap.py                 # FC1 under a concurrent NCCL all-to-all
python benchmark/nvfp4_fc1/fc1_steady.py          # steady state: 2 s back to back per candidate, NVML clock and power
```

| Variant | What it runs |
|---|---|
| `fused` | `GroupedGemmGluHadamardSm100(act_func="srelu")`: C, D, Amax, PostRhtAmax (shared-memory RHT) |
| `fused_tmem` | the same with `use_tmem_post_rht_amax=True` (the RHT as a tensor-core MMA in tensor memory) |
| `srelu` | `GroupedGemmSreluSm100`: C, D, Amax. This is the FC1 kernel TE runs without the fusion. |
| `te_quant` | TE `tex.group_quantize(D)` with an RHT NVFP4 quantizer, rowwise and columnwise. TE runs this after `srelu`, and each of its kernels is timed with CUPTI. |
| `te_rowq` | TE `tex.nvfp4_group_quantize_with_amax(D)`, rowwise only, using the fused kernel's Amax |
| `epi_proxy` | `fused` at K = 256 (`--proxy-k`): almost all epilogue |

**Timing.** Each variant is timed with CUDA events around every launch, after 10 warmup launches. The figure is the
median of 50. All launches are queued behind one spin kernel, so the events time GPU work only. Inputs are allocated
once, outside the timed region. The padded rows of A are zero and have prob 0, as the token permute leaves them.

**Recorded facts.** Each run prints the DSL distributions, the DSL's CUDA, ptxas, torch, TE, the GPU clocks and power
limit, and the module path and a source hash for every kernel it loads.

**Checks.** The fused variants check three things:

- that both amaxes equal TE's, computed on the same D with `te_quant`;
- that the TMEM and SMEM post-RHT paths give the same bytes;
- with `--vector-f32`, that `vector_f32=False` gives the same C, D, Amax and PostRhtAmax bytes.

**Mainloop floor.** The mainloop floor quoted below is not a variant of the script; it took a temporary kernel patch.
The patch ran no epilogue subtiles in either epilogue role, and the activation warps released the accumulator as soon
as it was full. What remains is the TMA loads, the MMAs and the scheduler.

## Results

Up to the estimate in "Effect on the full FC1 forward", the results were measured on one NVIDIA GB300 (SM103, 152 SMs,
1400 W limit, driver 620.78). The software was PyTorch 2.14.0a0+b2c75dd062.nv26.09, CUDA 13.4, cuDNN backend 9.26.0,
CuTe DSL 4.8.0 and TE 2.21.0, on 2026-12-16. The final source, the direct FC1-forward measurement and the overlap sweep
ran on a second GB300 with an older software stack; see [Final source on a second GB300](#final-source-on-a-second-gb300).

Times are medians in ms. The same configuration measured again in another job lands within 0.2 % for `fused` and within
1 % for the other variants.

### Baseline: develop `690340523`

| Vector | `fused` | `fused_tmem` | `srelu` | TE Hadamard amax kernel | `srelu` + TE amax | Mainloop floor | `epi_proxy` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `min_total` | 0.9245 | 1.1563 | 0.7500 | 0.1525 | 0.9025 | 0.3721 | 0.8254 |
| `uniform_mean` | 1.4892 | 1.8755 | 1.2109 | 0.2406 | 1.4515 | 0.6002 | 1.3375 |
| `median_total` | 1.5144 | 1.9053 | 1.2323 | 0.2443 | 1.4766 | 0.6081 | 1.3663 |
| `most_skewed` | 1.8332 | 2.3063 | 1.4923 | 0.2935 | 1.7858 | 0.7355 | 1.6569 |
| `max_total` | 2.0953 | 2.6319 | 1.7052 | 0.3337 | 2.0389 | 0.8365 | 1.8926 |

TE's quantization of D (develop; the kernel times are CUPTI medians):

| Vector | `te_quant` total | Hadamard amax kernel | row + col RHT cast kernel | `te_rowq` (rowwise, given amax) |
|---|---:|---:|---:|---:|
| `min_total` | 0.5244 | 0.1525 | 0.3584 | 0.2292 |
| `uniform_mean` | 0.8232 | 0.2406 | 0.5705 | 0.3565 |
| `median_total` | 0.8387 | 0.2443 | 0.5824 | 0.3617 |
| `most_skewed` | 1.0073 | 0.2935 | 0.7016 | 0.4330 |
| `max_total` | 1.1436 | 0.3337 | 0.7984 | 0.4938 |

- **Develop's fused kernel lost to the unfused pair.** On every vector it was 2.4–2.8 % slower than `srelu` followed
  by TE's Hadamard amax kernel.
- **The epilogue sets the kernel time.** The epilogue proxy runs 2.2× the mainloop floor. The fused kernel finishes
  within 0.10–0.20 ms of the proxy.
- **The TMEM post-RHT path was 25–26 % slower than the shared-memory one.**
- **Both amaxes agree with TE.** The fused kernel's Amax and PostRhtAmax equal the amaxes TE's `group_quantize`
  computes from the same D, on all five vectors.
- **`srelu` matches the fused kernel in C but not in D.** Its C is identical to the fused kernel's. Its D and Amax
  differ in some low bits; this was not investigated here.

ncu of develop's `fused` on `median_total`:

- **Neither the tensor pipe nor DRAM is saturated:** the tensor pipe is active 32.6 % of the elapsed time, and DRAM
  runs at 31.3 % of peak.
- **Activation warps (warps 0–3):** 424 warp instructions per 128 × 32 subtile. 35 % of their stall samples sit on
  the four named barriers taken every subtile:
  - an ACT + RHT barrier, 16.5 % of the samples by itself;
  - three activation-warp barriers around the C and D TMA stores. One of them holds every activation warp while the
    first waits for the stores to read the single C and D stage.
- **RHT warps (warps 4–7):** 60 % of their samples wait for the activation warps' D.

### Changes

**v2: one shared-memory stage carries both C and D, and there are two stages.**

1. The activation warps write C and D into a stage, fence, and signal it full.
2. The first RHT warp issues both TMA stores. All four RHT warps take the post-RHT amax of D.
3. The stage is freed once the stores have read it, behind a read of every value each lane loaded
   ([python/cudnn/AGENTS.md](../../python/cudnn/AGENTS.md) Rule 11).

There is no per-subtile barrier any more: the activation warps wait only when both stages are in flight.

**v3: fewer conversions and amax roundings.**

- C and D are converted to BF16 two values per `cvt.rn.bf16x2.f32`, and C is widened back by bit moves.
- Each amax keeps an FP32 maximum and rounds it once per tile. This equals rounding every element, because
  round-to-nearest is monotone and odd and keeps NaN.

**v4: the RHT path is packed and the amaxes reduce per warp.**

- The RHT warps read two D columns per 32-bit shared-memory word.
- The 16-point transform runs in packed FP32 (`add`/`sub.f32x2`).
- Each warp folds its amax into the per-expert value with one atomic. This replaces a per-tile barrier and a
  shared-memory reduction.

A 32-bit view of the swizzled D stage has to be built from the shared-storage member. `cute.recast_tensor` drops the
swizzle; see [python/cudnn/AGENTS.md](../../python/cudnn/AGENTS.md), "Indexing and memory".

**The outputs match develop's.** Amax and PostRhtAmax equal develop's exactly on `median_total`, `max_total` and
`min_total`, on both RHT paths. C and D were compared through three-sum fingerprints (sum, sum of squares and a
position-weighted sum of the bit patterns), which matched; a fingerprint match is strong evidence but not a byte
comparison. The new
L0 test `test_grouped_gemm_glu_hadamard_srelu_amaxes_match_dsrelu_regeneration` adds a forward/backward check: with
clamp 16 and mask `0xD7E8`, D equals the dSReLU backward's regeneration from the saved C byte for byte, and the two
amaxes are the amaxes of that regeneration.

Each cell is `fused` / `fused_tmem` / `epi_proxy`. v2 and v3 ran in one job and v4 in another, each with develop
alongside. The develop column is from the v4 job; the other job's develop was within 1 % of it.

| Vector | develop | v2 | v3 | v4 | v4 vs develop |
|---|---|---|---|---|---:|
| `min_total` | 0.9260 / 1.1584 / 0.8265 | 0.8023 / 0.8945 / 0.7303 | 0.7166 / 0.7846 / 0.6013 | 0.6700 / 0.7761 / 0.5430 | −27.6 % / −33.0 % / −34.3 % |
| `median_total` | 1.5160 / 1.9049 / 1.3661 | 1.3160 / 1.4690 / 1.2055 | 1.1757 / 1.2893 / 0.9884 | 1.0959 / 1.2720 / 0.8920 | −27.7 % / −33.2 % / −34.7 % |
| `max_total` | 2.0953 / 2.6583 / 1.8925 | 1.8181 / 2.0274 / 1.6693 | 1.6199 / 1.7797 / 1.3692 | 1.5215 / 1.7533 / 1.2329 | −27.4 % / −34.0 % / −34.9 % |

v2 was also run on `uniform_mean` (1.2951 ms) and `most_skewed` (1.5956 ms). v3 and v4 were not.

Fused v4 compared with the unfused path measured on develop:

- **25.4–25.8 % faster than `srelu` plus TE's Hadamard amax kernel.**
- **10.7–11.1 % faster than `srelu` alone, which computes less.**

Four C/D stages instead of two moved v4 by −0.4 % (`median_total`), −1.8 % (`max_total`) and −0.3 % (`min_total`).
This was not adopted.

### Profile after the change (ncu, `fused`, `median_total`)

| | develop | v2 | v3 | v4 |
|---|---:|---:|---:|---:|
| Duration under ncu (ms) | 1.51 | 1.33 | 1.17 | 1.08 |
| Tensor pipe active (% of elapsed) | 32.6 | 38.5 | 43.4 | 46.4 |
| DRAM throughput (% of peak) | 31.3 | 35.7 | 40.5 | 43.7 |
| Issue slots busy (%) | 35.0 | 46.3 | 43.6 | 39.3 |
| Warp instructions executed (M) | 624.3 | 722.5 | 601.9 | 501.8 |
| Shared-memory bank conflicts / LSU wavefronts (M) | 64.8 / 123.0 | 47.7 / 105.1 | 61.7 / 118.8 | 40.7 / 84.2 |
| Registers per thread | 88 | 125 | 95 | 95 |

The SASS for each role is counted per subtile per warp, and stall samples are split by the role's address range:

| | develop | v3 | v4 |
|---|---:|---:|---:|
| Activation warps: instructions | 423.9 | 330.9 | 334.3 |
| RHT warps: instructions | 284.1 | 343.2 | 227.1 |

In v4, the activation warps' instruction mix per subtile is:

| FMUL | F2FP | PRMT | MUFU.TANH | FMNMX3 | MOV | STS |
|---:|---:|---:|---:|---:|---:|---:|
| 160 | 32 | 32 | 32 | 16 | 15 | 8 |

Their largest stalls in v4:

- waiting for a free stage: 23 % of their samples;
- the `fence.proxy.async` before the full signal: 10 %;
- the full-barrier arrive: 6 %.

In v4, the RHT warps' instruction mix per subtile is:

| FADD2 | PRMT | LOP3 | SHF | LDS | FMNMX3 |
|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 27 | 17 | 16 | 16 |

Their largest stalls in v4:

- waiting for a full stage: 43 % of their samples;
- the store warp's wait for the TMA stores to read the stage: 11 % of the RHT samples, all from that one warp.

### Effect on the full FC1 forward

The full FC1 forward is FC1 followed by TE's NVFP4 quantization of D. This estimate sums measured kernel times on
`median_total`. It assumes TE's row + column cast kernel costs the same whether TE computes the amaxes itself or is
handed them.

| Path | Kernels | ms |
|---|---|---:|
| Unfused (TE today) | `srelu` 1.2323 + `te_quant` 0.8387 | 2.071 |
| Fused, develop | `fused` 1.5144 + cast 0.5824 | 2.097 |
| Fused, v4 | `fused` 1.0959 + cast 0.5824 | 1.678 (−19 %) |

`bench_overlap.py` measured both paths end to end on the second machine, with no communication (dynamic scheduler,
margin 0; see [Under a concurrent all-to-all](#under-a-concurrent-all-to-all)):

| Vector | `srelu+q` (`srelu`, then `te_quant`) | `fused+q` (`fused`, then TE's cast with the kernel's amaxes) | Change |
|---|---:|---:|---:|
| `median_total` | 2.071 | 1.679 | −18.9 % |
| `max_total` | 2.853 | 2.313 | −18.9 % |

The estimate of 1.678 ms holds.

### Final source on a second GB300

The final source is v4 without two experiment-only environment switches, whose branches were compile-time dead at
their defaults. It ran on a second GB300 (SM103, 152 SMs, 1400 W limit, 2070 MHz maximum SM clock, driver 580.167.08)
with PyTorch 2.13.0a0+9186a08b2c.nv26.07, CUDA 13.3, cuDNN backend 9.24.0, CuTe DSL 4.8.0 and a TE 2.20 development build.
The Python sources were this checkout's, over the native module of the `nvidia-cudnn-frontend` 1.35.1 wheel. Each run
printed the path and source hash of every kernel module it loaded.

Develop, v4 and the final source ran in the same jobs: two rounds for every vector, and a third for `min_total` and
`max_total`. Each cell is the median of the rounds, as `fused` / `fused_tmem` / `epi_proxy`:

| Vector | develop | final | final vs develop |
|---|---|---|---:|
| `min_total` | 0.9251 / 1.1571 / 0.8257 | 0.6660 / 0.7745 / 0.5423 | −28.0 % / −33.1 % / −34.3 % |
| `uniform_mean` | 1.4913 / 1.8722 / 1.3377 | 1.0825 / 1.2555 / 0.8770 | −27.4 % / −32.9 % / −34.4 % |
| `median_total` | 1.5166 / 1.9089 / 1.3664 | 1.0941 / 1.2712 / 0.8921 | −27.9 % / −33.4 % / −34.7 % |
| `most_skewed` | 1.8364 / 2.3106 / 1.6572 | 1.3265 / 1.5407 / 1.0823 | −27.8 % / −33.3 % / −34.7 % |
| `max_total` | 2.0972 / 2.6361 / 1.8927 | 1.5124 / 1.7560 / 1.2339 | −27.9 % / −33.4 % / −34.8 % |

- **The final source runs as fast as v4.** Every cell is within 0.1 % of v4's except `fused` on `max_total`, at
  −0.5 %. That cell's rounds spread over 1.506–1.525 ms in both revisions, apart from one final-source round at
  1.657 ms.
- **The fused kernel beats the unfused pair on this machine too.** It is 25.5–26.5 % faster than `srelu` plus TE's
  Hadamard amax kernel, and 10.8–11.7 % faster than `srelu` alone.
- **The outputs did not change.** Amax and PostRhtAmax were identical, and the C and D fingerprints matched, across
  develop, v4 and the final source, on all five vectors and in every round. `fused_tmem` gave the same D fingerprint
  and PostRhtAmax as `fused`; a later run compared its D byte for byte (see [Review fixes](#review-fixes)). The C and D
  fingerprints equal the first machine's on the three vectors fingerprinted there (`min_total`, `median_total` and
  `max_total`); the amaxes equal its amaxes on all five.
- **TE agrees with the final kernel.** TE's columnwise sign mask is `0xD7E8`, and the amaxes TE computes from D equal
  the fused kernel's on all five vectors. TE's times were within 1.6 % of the first machine's.
- **The tests pass.** The run and its commands are recorded in
  [test/python/determinism_goldens/README.md](../../test/python/determinism_goldens/README.md), under "Hadamard SReLU
  epilogue: two-stage ACT/RHT handoff".
- **`vector_f32=True` is 1.5 % faster with the same outputs.** It packs the α, 1/s, t² and prob products of the
  activation warps. It made `fused` 1.5 % faster on `median_total` and `min_total`, and `epi_proxy` 2.4–2.5 % faster on
  those two and `max_total`. On `max_total`, `fused` varied too much between rounds to resolve the gain. In these runs
  the amaxes equalled the default path's and the C and D fingerprints matched. A later run compared bytes (see
  [On the synthetic vectors](#on-the-synthetic-vectors)). The flag is the caller's, and this change leaves its default
  off.

### Under a concurrent all-to-all

[bench_overlap.py](bench_overlap.py) ran on 4 GPUs of one node of the second machine, each GPU with the same M vector.
It sweeps the scheduler (static or dynamic) and `CUDNNFE_CLUSTER_OVERLAP_MARGIN` (0, 2, 4, 8 or 16 clusters of 2 SMs
taken from the persistent grid). For each setting it times the compute alone and under an NCCL all-to-all of 250 or
500 MB per GPU:

- **Start:** both streams wait behind one spin kernel. The all-to-all starts either with the compute ("at start") or
  100 µs later ("+100 µs"), when the compute already holds its SMs.
- **Figures:** "combined" is the time from the start until both have finished. Each figure is the median over the 4
  GPUs of each GPU's median of 20 runs.
- **The all-to-all alone** takes 0.408 ms at 250 MB and 0.785 ms at 500 MB.
- **Variants:** `fused+q` and `srelu+q` are the two full FC1 forwards above. The margin applies only to the FE
  kernels; TE's kernels do not read it.

`fused`, combined ms on `median_total`:

| Scheduler, margin | No all-to-all | 250 MB at start | 250 MB +100 µs | 500 MB at start | 500 MB +100 µs |
|---|---:|---:|---:|---:|---:|
| static, 0 | 1.101 | 1.580 | 1.574 | 2.061 | 2.067 |
| static, 8 | 1.220 | 1.233 | 1.282 | 2.045 | 2.049 |
| static, 16 | 1.375 | 1.386 | 1.387 | 1.769 | 1.864 |
| dynamic, 0 | 1.093 | 1.198 | 1.573 | 1.294 | 2.063 |
| dynamic, 8 | 1.212 | 1.267 | 1.645 | 1.320 | 2.110 |
| dynamic, 16 | 1.364 | 1.380 | 1.376 | 1.395 | 1.861 |

`fused+q` / `srelu+q`, combined ms on `median_total`:

| Scheduler, margin | No all-to-all | 250 MB at start | 250 MB +100 µs | 500 MB at start | 500 MB +100 µs |
|---|---|---|---|---|---|
| static, 0 | 1.687 / 2.073 | 1.824 / 2.204 | 1.824 / 2.206 | 2.278 / 2.574 | 2.286 / 2.577 |
| static, 8 | 1.808 / 2.218 | 1.821 / 2.228 | 1.827 / 2.229 | 2.311 / 2.329 | 2.324 / 2.622 |
| static, 16 | 1.961 / 2.400 | 1.972 / 2.411 | 1.973 / 2.411 | 1.993 / 2.431 | 2.004 / 2.436 |
| dynamic, 0 | 1.679 / 2.071 | 1.840 / 2.205 | 1.819 / 2.206 | 2.292 / 2.582 | 2.279 / 2.582 |
| dynamic, 8 | 1.800 / 2.212 | 1.835 / 2.218 | 1.861 / 2.219 | 2.307 / 2.331 | 2.355 / 2.624 |
| dynamic, 16 | 1.950 / 2.394 | 1.968 / 2.403 | 1.962 / 2.403 | 1.986 / 2.422 | 1.998 / 2.428 |

- **Each 2 clusters of margin cost about 2.5 % when nothing overlaps.** Margin 16 costs 25 %. Margins 2 and 4 were not
  the fastest setting in any cell, on either vector.
- **An all-to-all that starts with FC1 overlaps it at margin 0 under the dynamic scheduler.** FC1 slows by 9 %
  (250 MB) or 18 % (500 MB). Under the static scheduler at margin 0, the all-to-all ran after FC1 instead. Why the two
  schedulers start in a different order was not investigated.
- **An all-to-all that arrives once FC1 holds its SMs waits for FC1 at margin 0.** A margin makes room for it:
  - 250 MB: a static margin of 8 hides most of it (1.282 ms, against 1.220 ms without it). The dynamic scheduler
    needs 16 (1.376 ms).
  - 500 MB: no margin hides it. Margin 16 gives 1.86 ms, against 2.06 ms at margin 0.
- **With TE's quantization after FC1, a 250 MB all-to-all needs no margin.** At margin 0 on `median_total` it adds
  0.14–0.16 ms to `fused+q`, less than half its own time. Margin 0 is also the best setting on `max_total`.
- **A 500 MB all-to-all does need one.** On `median_total`, margin 16 gives 1.986–2.004 ms against 2.28–2.29 ms at
  margin 0 (−12 to −13 %). On `max_total`, a static margin of 8 is best: 2.545–2.555 ms against 2.78–2.79 ms (−8 %).
- **The fused path keeps its lead under communication.** At each cell's best setting, `fused+q` is 0.34–0.43 ms faster
  than `srelu+q` on `median_total` and 0.53–0.54 ms faster on `max_total`.

### Review fixes

The final source then gained a logical-N guard: with a cluster wider than the output in N, the excess cluster CTAs
still run every pipeline step but issue no C/D stores and fold no amax. The new L0 test
`test_grouped_gemm_glu_hadamard_srelu_discrete_cluster_n_past_logical_n` runs discrete weights with one expert,
M = N = K = 256 and cluster (2, 2), and compares five launches with cluster (2, 1) byte for byte. That test also passed
without the guard on this GB300, so the race it guards against was not observed there.

The harness now compares outputs byte for byte against independently initialized destinations (`fused_tmem` against
`fused`, and `srelu` against `fused`). It also zeros both amax buffers after the alpha calibration, gives `srelu` its
own amax buffer, checks that the amaxes handed to TE are the fused kernel's, and keys its compiled APIs by expert count.

On the second GB300, two rounds each of the PR head and the guarded source on `median_total`, `max_total` and
`min_total`:

- **Speed:** every `fused`, `fused_tmem` and `epi_proxy` median is within 0.4 % between the two, in both directions.
- **Outputs:** amaxes and C/D fingerprints are equal between the two and to the earlier runs. TE's amaxes equal the
  kernel's, and `fused_tmem`'s D equals `fused`'s byte for byte.

### On the synthetic vectors

The same second GB300, software and harness, on the vectors of [synthetic_expert_m.json](synthetic_expert_m.json):
develop against the guarded final source, two rounds each in one job, then TE's quantization and the overlap sweep.
Each cell is the median of the rounds, as `fused` / `fused_tmem` / `epi_proxy`:

| Vector | develop | final | final vs develop | `srelu` (final) |
|---|---|---|---:|---:|
| `min_total` | 0.9200 / 1.1603 / 0.8341 | 0.6628 / 0.7718 / 0.5427 | −27.9 % / −33.5 % / −34.9 % | 0.7464 |
| `uniform_mean` | 1.4882 / 1.8684 / 1.3361 | 1.0779 / 1.2522 / 0.8759 | −27.6 % / −33.0 % / −34.4 % | 1.2114 |
| `median_total` | 1.5006 / 1.8862 / 1.3523 | 1.0836 / 1.2580 / 0.8841 | −27.8 % / −33.3 % / −34.6 % | 1.2218 |
| `most_skewed` | 1.7955 / 2.2550 / 1.6194 | 1.2921 / 1.5025 / 1.0563 | −28.0 % / −33.4 % / −34.8 % | 1.4644 |
| `max_total` | 2.1114 / 2.6248 / 1.8883 | 1.5017 / 1.7487 / 1.2300 | −28.9 % / −33.4 % / −34.9 % | 1.7075 |

- **Speed:** the same gains as on the unpublished vectors. Develop's `max_total` `fused` median includes one slow
  round (2.131 ms against 2.092 ms), which accounts for its −28.9 %. `fused` is 11.0–12.1 % faster than `srelu` alone.
- **Outputs:** `fused_tmem`'s D and PostRhtAmax equal `fused`'s byte for byte, and both amaxes TE computes from D
  equal the fused kernel's, on all five vectors. With `--vector-f32`, the `vector_f32=False` rendering wrote C and D
  into NaN-filled buffers and the amaxes into zeroed ones, and all four equalled the `vector_f32=True` outputs byte
  for byte on all five vectors.
- **End to end** (`bench_overlap.py`, no communication, dynamic scheduler, margin 0): `fused+q` against `srelu+q` is
  1.663 against 2.050 ms on `median_total` (−18.9 %) and 2.304 against 2.847 ms on `max_total` (−19.1 %).
- **Under an all-to-all:** the overlap sweep reproduces every pattern above, with times within 0.03 ms of the earlier sweep. At margin 0, a 250 MB
  all-to-all adds 0.14–0.15 ms to `fused+q` on `median_total`. At 500 MB, margin 16 gives 1.962–1.984 ms against
  2.267–2.288 ms at margin 0 on `median_total`, and a static margin of 8 gives 2.541–2.550 ms against 2.772–2.779 ms on
  `max_total`. Started together at margin 0, a 250 MB all-to-all overlaps `fused` under the dynamic scheduler
  (1.389 ms) and runs after it under the static one (1.567 ms).

### On SM107

One VR NVL72 GPU (SM107, 2300 W limit, 2424 MHz maximum SM clock, driver 620.70.10) with CuTe DSL 4.8.0 (CUDA 13.4
compiler), PyTorch 2.14.0a0 (CUDA 13.4), TE 2.20.2 and cuDNN backend 9.26.0. Develop `0873161c2` and this change on the
same base ran through a source overlay on the FE 1.32.0 native module. Each run logged that no `cudnn` module loaded
from outside its tree. The test runs are recorded in
[test/python/determinism_goldens/README.md](../../test/python/determinism_goldens/README.md). Burst timings, ms, median of two rounds that agree within 0.1 %, develop → change:

| Vector | `fused` | `fused_tmem` | `epi_proxy` |
|---|---|---|---|
| `min_total` | 0.5245 → 0.3871 (−26.2 %) | 0.6783 → 0.4482 (−33.9 %) | 0.4821 → 0.3389 (−29.7 %) |
| `uniform_mean` | 0.8454 → 0.6199 (−26.7 %) | 1.0964 → 0.7199 (−34.3 %) | 0.7797 → 0.5470 (−29.9 %) |
| `median_total` | 0.8477 → 0.6256 (−26.2 %) | 1.1006 → 0.7255 (−34.1 %) | 0.7905 → 0.5516 (−30.2 %) |
| `most_skewed` | 1.0120 → 0.7438 (−26.5 %) | 1.3122 → 0.8850 (−32.6 %) | 0.9481 → 0.6605 (−30.3 %) |
| `max_total` | 1.1766 → 0.8629 (−26.7 %) | 1.5291 → 1.0308 (−32.6 %) | 1.1056 → 0.7679 (−30.5 %) |

- **The GB300 results hold on SM107** within about 2 points for `fused` (GB300: −27.6 to −28.9 %), and within 4–5 points
  for the epilogue proxy.
- `fused` takes 0.894–0.902 of the time of `srelu` alone. The TMEM post-RHT path is 16 % slower than the shared-memory
  one, as on GB300. The static scheduler is 1.6–2.3 % slower than the dynamic one TE uses.
- `vector_f32=True` makes `fused` 3.5–3.8 % faster, with C, D, Amax and PostRhtAmax byte-identical to the default path
  on all five vectors.
- Both amaxes equal TE's, and the TMEM and shared-memory paths write the same D bytes.

### Steady state under the power cap

`fc1_steady.py`, three interleaved rounds of 2 s per candidate on one GPU with the other three idle. Rounds agree
within 0.15 %. The SM107 GPU is the one above. The GB300 (1400 W, 2070 MHz, driver 620.78) ran PyTorch 2.14.0a0,
CuTe DSL 4.8.0 and TE 2.21.0 over the FE 1.29.1 native module. Develop → change, `median_total` / `max_total`:

| | GB300 | SM107 |
|---|---|---|
| `fused`, burst (above) | −27.8 / −28.9 % | −26.2 / −26.7 % |
| `fused`, steady-state time | −23.0 / −22.9 % | −20.0 / −19.9 % |
| `fused`, steady-state cycles (ms × MHz) | −29.0 / −30.3 % | −26.6 / −27.0 % |
| change's SM clock against develop's | −7.8 / −9.5 % | −8.2 / −8.9 % |
| `fused` against `srelu` alone, steady state | 0.930 / 0.930 | 0.951 / 0.951 |
| `vector_f32=True` on the change, steady state | −1.0 / −0.9 % | −1.3 / −1.1 % |

- **Under sustained load the gain shrinks by 5–6 points on both GPUs.** Develop's kernel stays under the power cap at
  full clock (1284–1307 W of 1400 on GB300). The change does the same work in 29–30 % fewer cycles, so it reaches the cap
  and its clock drops by 8–10 %.
- `srelu`, which neither tree changes, timed the same in both trees within 0.1 %.
- `vector_f32` keeps its cycle saving (3–4 %) under the cap, but most of it turns into a lower clock.

## Verdict

**The fusion pays only with the restructured epilogue.** Develop's fused kernel was slower than the unfused pair, so
turning the fusion on in TE would have cost time. With the final source, FC1 plus quantization takes 19 % less time,
measured end to end: 0.39 ms less per call on `median_total` and 0.54 ms on `max_total`. The lead holds under a
concurrent all-to-all.

**Under sustained load the gain is smaller but holds.** Back to back on one GPU, the fused kernel is 23 % faster than
develop's on GB300 and 20 % on SM107, against 28 % and 26 % in burst: it saves the same cycles, but reaches the power
cap that develop's kernel stays under.

**Keep the overlap margin at 0 unless a large all-to-all overlaps FC1.** Each 2 clusters of margin cost about 2.5 % of
FC1. With TE's quantization after FC1, a 250 MB all-to-all added 0.13–0.21 ms at margin 0, and no margin did
measurably better. A 500 MB one is worth a margin of 8–16 clusters, which saved 8–13 %.

**The kernel is still epilogue-bound, and the activation warps are now the long pole:**

- **The epilogue runs past the mainloop.** The epilogue proxy (0.89 ms) still exceeds the mainloop floor (0.61 ms).
  The tensor pipe is active 46 % of the time and DRAM runs at 44 % of peak.
- **The activation warps wait mostly on the stage round trip.** About 40 % of their samples wait on it.
- **The RHT warps wait for the activation warps.**
- **The store warp's TMA stores serialize.** It waits for each stage's stores to read the stage before it frees it, so
  only one stage of stores is in flight at a time. That would explain why more stages alone barely help.

## Not done yet

- **SM100 (B200).** Neither the timings nor the tests ran there. The determinism page marks it unverified.
- **JAX.** No run here covered the JAX entry point. Its test was skipped on the second machine, whose image has no JAX.
- **Scheduler start order.** When an all-to-all starts with FC1 at margin 0, it waited for FC1 under the static
  scheduler and ran alongside it under the dynamic one. The cause was not investigated.
- **Next experiments, by evidence:**
  1. Keep two stages of TMA stores in flight. The store warp would free the previous stage after issuing the next
     one's stores, which needs three or more stages. Evidence: the store warp's read wait is 11 % of all RHT samples,
     the activation warps wait 23 % for a free stage, and four stages alone gave at most 1.8 %.
  2. Have TE pass `vector_f32=True`. The flag saves about 64 of the 334 instructions per subtile in the activation
     warps. It made `fused` 1.5 % faster (see "Final source on a second GB300") with byte-identical outputs (see "On
     the synthetic vectors"). A trial TE change that passes it ran TE's NVFP4 SReLU grouped-MLP tests. Every test
     passed, and each FC1 call, rerun with `vector_f32=False`, gave the same C, D, Amax and PostRhtAmax bytes. On a
     GB300 it made FC1 1.6–2.0 % faster in burst and 1.1–1.35 % in steady state; that run timed weights in one dense
     tensor, while TE passes per-expert weight pointers.
  3. Remove the 2-way bank conflict of the RHT pair loads: rows t and t + 16 share a bank half. 22.8 M of the
     load-side conflicts remain.
  4. Apply the same handoff to `GroupedGemmSreluSm100`. With BF16 D it has one C and one D stage, and its first
     epilogue warp waits for each TMA store to read its stage right after issuing it. It is now slower than the fused
     kernel.
