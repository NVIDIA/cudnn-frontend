# Rubin canonical GLU interleave128 qualification

## Revision and environment

The candidate stacks the Rubin changes from PR #2926 (previous head
`b24c9451de54761d78394d2f51ad962ac016f76f`) on Blackwell PR #3086
`f9282f155ca1eb45c72ef1567f541ca51fdeacc7`. Measurements below were taken on
2026-12-02 with the candidate working tree, before its publication commit.
The benchmark JSON records the base commit and full working-tree diff hash.

- GPU: NVIDIA VR NVL72, SM107, 212 SMs; clocks unlocked.
- PyTorch: `2.14.0a0+b2c75dd062.nv26.09`; CUDA 13.4; cuDNN 9.26.1.
- CUTLASS DSL: 4.8.0.
- TE Python source: PR #3851, `4e309cd58c4ceb1c097d2a7b0e95c13011d07e1d`,
  plus the test-helper correction described below. Existing native binaries
  were reused after verifying that their native source was unchanged; this
  was not a new TE native build.

Canonical FC1 loads B in G128/U128 order and SFB as complete scale atoms.
The dedicated scale-quarter reorder and its synchronization are removed.
The ordinary AB/TMA pipeline still owns scale readiness, and MMA still owns
AB-stage release. Saved C, bias, outputs and output-scale contracts do not
change. The public layout remains `gate_then_up`.

Rubin uses two disjoint accumulator stages when they fit in the existing
TMEM allocation: the default block-scaled configuration uses 512 accumulator
columns plus 48 scale columns within 576 allocated columns. This avoids the
epilogue/MMA overlap penalty observed with the first overlapping-buffer port.
The shared H+amax path selects this capacity only for canonical SM107;
Blackwell retains its previous allocator and staging.

## Numerical and integration results

| Suite | Result |
|---|---|
| GLU branch layout, L0 and L1 | 124 passed, 72 skipped, 2 xfailed, 1 xpassed |
| H+quant, H+amax layout and Hadamard determinism, L0 and L1 | 186 passed, 99 skipped |
| dGLU | 35 passed, 35 skipped |
| TE canonical grouped-MLP selection | 125 passed |

The FE selection covers independent numerical references, saved-C and scale
contracts, packed/discrete weights, empty experts, tails, changed-input CUDA
Graph replay and stage-wrap stress. TE covers training forward/backward,
CUDA Graphs, capability fallbacks and Rubin UE5M3 recipes. No numerical
tolerances were relaxed.

The expanded Blackwell matrix exposes existing Rubin limitations rather than
newly qualifying every combination:

- `sample_c=None` remains explicitly rejected on SM107. Its numerical cases
  skip; two rejection-contract tests check the admission error.
- At the time of this snapshot, three discrete-weight partial-N-cluster
  configurations at F=128 had numerical failures: MXFP8 and NVFP4 with
  tile M=128/cluster N=2, and NVFP4
  with tile M=256/cluster N=4. They were reproduced on the previous #2926
  implementation and the legacy layout. Narrow expected-failure marks retained
  these cases; the last was intermittent and passed in the recorded run.
  These failures were subsequently fixed and the expected-failure marks removed;
  see the passing [SM107 discrete GLU singleton N-tile stores follow-up](../../../test/python/determinism_goldens/README.md#sm107-discrete-glu-singleton-n-tile-stores---2026-12-03).
  The counts above are retained as the historical results of this snapshot.
- Other skips include explicit SM100/103-only configurations and absent
  architecture-specific stored goldens. A skipped golden is not a numerical
  pass. Independent reference tests are separate.
- No new Blackwell GPU qualification was performed in this run.

TE production dispatch already works with the stacked frontend. Its only
follow-up is test-only: PyTorch may copy the dummy gradient in AccumulateGrad,
so the Megatron helper checks dummy values and the accumulation flag instead
of requiring identical storage pointers. Both old and new FE reproduced the
original assertion failure. A regression test accepts an equal copy and
rejects corrupted values.

## Sanitizer and generated code

- Final GLU scale-stage-tail memcheck: 6 passed, zero reported errors.
- Final H+quant changed-input graph memcheck: 12 passed, 12 architecture
  skips, zero reported errors; includes E4M3 and UE5M3 cases.
- Synccheck is **not clean**: divergent-barrier reports occur in the unchanged
  BF16 path and the block-scaled GLU path, and reproduce on old #2926. This
  comparison does not establish that the reports are false positives.
- TE graph memcheck is **not clean**: reports include invalid shared writes
  and a cluster-size diagnostic in the unchanged native
  `group_row_col_rht_gemm_device_graph_safe` quantization kernel. The old-FE
  control reproduces them. Ordinary TE numerical/graph tests pass, which is
  not a substitute for a clean sanitizer run.

Fresh MXFP8, NVFP4, H+amax and H+quant PTX/CUBIN artifacts were retained.
The changed plain GLU kernels use 224-thread CTAs without bias, and generated
TMA/TCGEN instructions retain two-CTA operation. Source inspection confirms
removal of the scale-quarter permutation and dedicated reorder warp, not
removal of normal scale transport or synchronization. Other shared-memory
loads/stores remain necessary.

## Paired FC1 performance

`benchmark_rubin_canonical_glu.py` measures **FE FC1 only**, not full MLP or
training throughput. Inputs are already quantized and laid out. Timing
includes the invoked wrapper's GPU descriptor/setup work and fused
activation/quantization, but excludes input/weight quantization, layout
preparation, compilation, FC2 and backward. H+quant disables the forward
activation second-level scale; no backward quantization settings change.

Each pair uses the same mathematical inputs, G=32 discrete experts,
N=4096, K=7168, tile 256x256 / 2CTA, three seconds of clock warmup, and
21 randomized paired rounds of 30 calls per CUDA Graph. Output equivalence
is checked before timing. Latency delta is the median of paired ratios,
not the ratio of independently aggregated medians. IQR is over paired deltas.

| Case | M | Interleave32 us | Canonical us | Paired delta | Delta IQR |
|---|---:|---:|---:|---:|---:|
| BF16 | 1024 | 719.136 | 719.282 | -0.097% | [-0.326, 0.035]% |
| MXFP8 | 1024 | 355.984 | 352.654 | -0.831% | [-1.089, -0.694]% |
| NVFP4 SwiGLU | 1024 | 178.845 | 178.681 | -0.144% | [-0.233, -0.007]% |
| NVFP4 H+amax | 1024 | 209.751 | 198.572 | -5.016% | [-5.304, -4.896]% |
| NVFP4 H+quant | 1024 | 194.338 | 185.673 | -4.476% | [-4.644, -4.249]% |
| BF16 | 256 | 215.513 | 217.214 | 0.780% | [0.723, 0.862]% |
| MXFP8 | 256 | 110.138 | 110.630 | 0.377% | [0.226, 0.633]% |
| NVFP4 SwiGLU | 256 | 61.414 | 61.295 | -0.195% | [-0.301, -0.063]% |
| NVFP4 H+amax | 256 | 66.427 | 65.870 | -0.931% | [-1.072, -0.836]% |
| NVFP4 H+quant | 256 | 62.908 | 63.661 | 1.174% | [0.988, 1.449]% |

GEMM throughput, if derived, is `2 * G * M * N * K / time`; it excludes
activation FLOPs while the timed GPU work includes the indicated fusion.
Unclocked measurements across separate old/new processes are not controlled
absolute speedups. For context, the previous #2926 M=1024 canonical medians
were 368.59 us (MXFP8), 187.38 us (NVFP4), 216.31 us (H+amax), and
213.44 us (H+quant). Prefer the within-process paired comparison above.
