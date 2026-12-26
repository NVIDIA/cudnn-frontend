# Grouped GEMM + GLU (SM100 and SM90 BF16)

**This is an experimental API and subject to change.**

`cudnn.ops.grouped_gemm_glu_forward` is the public entry. It takes the
arguments of `grouped_gemm_glu_wrapper_sm100` in the same order, returns the
same `TupleDict`, and runs on the GPU that holds `a_tensor` (CUDA torch tensors
only; other inputs raise `ValueError`):

- On an SM100-family GPU (tcgen05) it calls `grouped_gemm_glu_wrapper_sm100`, so
  the outputs are the wrapper's bytes for the same call.
- On SM90 it runs the Hopper BF16 kernel; see [SM90 (Hopper)](#sm90-hopper).
- Any other GPU raises `RuntimeError`.

`mma_tiler_mn` and `use_dynamic_sched` default to `None`, the architecture's
default: `(256, 256)` and the static scheduler on SM100, the schedule's tile and
the dynamic scheduler on SM90.

```python
import cudnn

out = cudnn.ops.grouped_gemm_glu_forward(
    a_tensor=a,
    sfa_tensor=None,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    b_tensor=b,
    prob_tensor=prob,
    generate_c=True,
)
c, d = out["c_tensor"], out["d_tensor"]
```

## JAX support

**Canonical MXFP8 (block-scaled, dense weights):** the `jax.jit`-compatible entry point `grouped_gemm_glu_jax_sm100` takes the canonical operands as keywords. They are `b_tensor` `(experts, n, k)`, already MMA-packed E8M0 `sfa_tensor`/`sfb_tensor` bytes (physical or flat), and an explicit `norm_const_tensor`, along with A `(m, k)`, prob `(m,)` fp32/bf16, alpha, an FP8 `d_dtype`, and `act_func` `"swiglu"`, `"geglu"`, or `"situglu"`. It returns a `TupleDict` with the eager wrapper's keys. It runs the Rubin GLU kernel on SM107 and the SM100 kernel otherwise. The activation scalars are compile-time constants of the traced call. `discrete_col_sfd=True` packs column scales by expert, and C is returned only with `generate_c=True`. Outputs are not initialized, so rows at or past `padded_offsets[-1]` are unspecified, as in the Torch path. `grouped_gemm_glu_wrapper_sm100` dispatches JAX inputs with dense `b_tensor` and `sfa_tensor` to it; set `sf_vec_size=32` and an FP8 `d_dtype`. Bias, discrete weights, `b_major="n"`, and `sf_fp8_dtype_override` raise `ValueError`. It uses the dynamic tile scheduler by default (`use_dynamic_sched=True`, for block-scaled and BF16 dense weights; pass `False` for the static schedule), while the shared wrapper keeps its static default (`use_dynamic_sched=False`) and forwards the value it is given. Its claim counter is a scratch output of the same custom call, reset by the kernel's helper before every launch, so it is safe under `jax.jit` and command buffers, and outputs are bitwise identical to the static schedule. It keeps the persistent kernel balanced when concurrent kernels such as NCCL collectives hold SMs.

For `act_func="situglu"`, the JAX entry supports MXFP8 inputs on SM100/SM103 only. `situ_beta1` sets the gate soft cap (default `4.0`), and `situ_beta2` sets the up-branch soft cap (default `25.0`). Both must be finite and positive and are static arguments of the traced JAX call.

**Canonical FP4 and BF16 (dense weights):** the same entry also takes packed FP4 A/B with `sf_vec_size` (keyword). Packed FP4 operands travel as `uint8` with two values per byte (JAX has no packed FP4 dtype), so K is twice the array extent; their scale buffers are E4M3 with `sf_vec_size=16` for NVFP4, or E8M0. FP4 inputs take a BF16/FP16 `d_dtype` and no `norm_const_tensor`, and return D and the per-expert amax `(experts, 1)` instead of D_col and the SFD buffers. With a BF16 `b_tensor` `(experts, n, k)` and no scale tensors it runs the BF16 kernel on canonical A `(m, k)` and fp32 prob `(m,)`, returning C (with `generate_c`) and D. `grouped_gemm_glu_wrapper_sm100` dispatches JAX inputs with any dense `b_tensor` to the entry.

**BF16 backend:** supports **JAX arrays** in discrete weight mode (swiglu and geglu): `b_ptrs` as a packed little-endian uint8 pointer array (8 bytes per pointer; int64 accepted with jax x64 mode), outputs allocated as n-major C-contiguous `jnp` arrays. Dense BF16 `b_tensor`, column-major `bias_tensor`, and discrete block-scaled weights are not expressible as JAX arrays and raise clear errors. The wrapper is eager, on the CUDA legacy default stream: `block_until_ready` inputs, synchronize before reading outputs; keep weight arrays alive until the kernel completes.

For jitted BF16 JAX programs use the same entry point `grouped_gemm_glu_jax_sm100` with `b_ptrs` and `n` (built on `cutlass.jax.cutlass_call`; discrete mode, no bias, `b_major="k"`): outputs are fresh XLA-managed arrays with rows at/past `padded_offsets[-1]` unspecified, as in the Torch path; no manual synchronization needed. `linear_offset` is a compile-time constant (each distinct value compiles a new specialization). Under tracing the `padded_offsets` *values* cannot be host-validated, and the per-expert weight buffers behind `b_ptrs` must stay alive and unmoved across every execution of the traced computation.

## Overview

**Unified Grouped GEMM + GLU fusion**: one public class and wrapper select a
plain BF16 or legacy block-scaled grouped GEMM fused with a GLU epilogue
(SwiGLU, GeGLU, or SM100/SM103 SiTU-GLU) on NVIDIA Blackwell GPUs (SM100/SM103)
and Rubin (SM107). The operation is implemented with CUTLASS/CuTe DSL.

This is a **unified API** that supports both weight layout modes:
- **Dense mode**: All expert weights packed into a single contiguous `(N, K, L)` tensor
- **Discrete mode**: Per-expert weight pointers (no weight stacking required)

Supported activation functions:
- **SwiGLU**: `act_func="swiglu"` (default)
- **GeGLU**: `act_func="geglu"`
- **SiTU-GLU**: `act_func="situglu"` (SM100/SM103 only)

Groups are contiguous in the M dimension and described by `padded_offsets` (cumulative aligned end offsets).

### Backend dispatch

| Operand contract | Selected backend |
| --- | --- |
| `A` and `B` are BF16 | BF16 |
| matching supported FP4/FP8 `A` and `B` plus scale descriptors | block-scaled |

Mixed families and unsupported pairs are rejected before allocation or
compilation. Each backend's argument contract is described below.
SiTU-GLU is supported on SM100/SM103 for both BF16 and block-scaled Torch
forward paths, and is not available on Rubin.
Both the BF16 and block-scaled GeGLU forward paths support runtime activation
alpha, clamp limits, and linear offset. The corresponding
[dGeGLU backward path](/operations/Matmul/gemm_fusions/grouped_gemm_dglu) supports the same activation
configuration, with the parameter values included in the backward compiled-kernel
cache key.

With Torch tensors, the kernel is selected, compiled and launched for the GPU
that holds the operands, even when another GPU is current, and the caller's
current device is restored on return. On a host with GPUs of different
architectures, CuTe DSL's default compile target and its occupancy query follow
the process's default target, not the operands' GPU, and the call can fail
with `CUDA_ERROR_NO_BINARY_FOR_GPU`. In that case set `CUTE_DSL_ARCH` to the
operands' architecture (for example `CUTE_DSL_ARCH=sm_100a`) in that process.

## BF16 contract

Pass `sfa_tensor=None`, `sfb_tensor=None` (or `sfb_ptrs=None`), and
`norm_const_tensor=None`; keep `sf_vec_size=16` and `discrete_col_sfd=False`.
Non-`None` scale controls are an error.

### Tensors, layouts, and equation

For padded rows `M`, reduction dimension `K`, pre-GLU width `N`, and `L`
experts, BF16 uses:

- `A`: `(M, K, 1)`, stride `(K, 1, M*K)`, BF16;
- dense `B`: `(N, K, L)`, K-major stride `(K, 1, N*K)`, BF16;
- discrete `b_ptrs`: contiguous CUDA int64 pointers to expert `(N, K)` BF16
  matrices, with `n=N`, `b_dtype=torch.bfloat16`, and `b_major="k"` or `"n"`;
- `padded_offsets`: `(L,)`, stride `(1,)`, int32 or int64 cumulative 256-aligned ends
  (values fit in int32);
- `alpha`: `(L,)`, FP32; `prob`: `(M, 1, 1)`, stride `(1, 1, 1)`, FP32;
- optional bias: `(N, L)`, stride `(1, N)`, BF16/FP16/FP32;
- `C`: `(M, N, 1)`, stride `(N, 1, M*N)`;
- `D`: `(M, N/2, 1)`, stride `(N/2, 1, M*N/2)`.

Torch callers may instead pass the canonical layouts: contiguous `A` `(M, K)`, dense
`B` `(L, N, K)`, and `prob` `(M,)`. With 2-D `A`, the wrapper returns `C` `(M, N)` and
`D` `(M, N/2)`. The wrapper advertises `supports_bf16_canonical_layouts`.

`padded_offsets` values and `b_ptrs` entries are a **device-data contract**: the kernel
reads them on device and `execute()` does not copy them to the host. Set
`CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES=1` (read once at import) to turn on
blocking debug checks of those values at `execute()`.

For expert `g`, first compute

$$
C_g = \alpha_g A_g B_g^T + \mathrm{bias}_g.
$$

Columns are paired as alternating 32-wide gate/up blocks. For SwiGLU,

$$
D_g = \mathrm{prob}_g \cdot \mathrm{up}(C_g) \cdot
      \mathrm{silu}(\mathrm{gate}(C_g)).
$$

For GeGLU, let `gate = min(gate(C), glu_clamp_max)`,
`up = clamp(up(C), glu_clamp_min, glu_clamp_max)` (defaults: `glu_clamp_max=7.0`,
`glu_clamp_min=-7.0`, `geglu_alpha=1.702`, `linear_offset=1.0`):

$$
D_g = \mathrm{prob}_g \cdot (\mathrm{up}+\mathrm{linear\_offset})
      \cdot \mathrm{gate} \cdot \sigma(\mathrm{geglu\_alpha}\,\mathrm{gate}).
$$

For SiTU-GLU on SM100/SM103 (defaults: `situ_beta1=4.0`, `situ_beta2=25.0`):

$$
D_g = \mathrm{prob}_g \cdot \left(\beta_1 \tanh\!\left(\frac{\mathrm{gate}(C_g)}{\beta_1}\right)\sigma(\mathrm{gate}(C_g))\right)
      \cdot \left(\beta_2 \tanh\!\left(\frac{\mathrm{up}(C_g)}{\beta_2}\right)\right).
$$

`C`/`D` may be BF16, FP16, or FP32. `N` is divisible by 64. The pointer-array
tensor is stream-recorded; every pointed allocation must remain alive and
unchanged until the launch stream completes.

The wrapper return order is exactly `c_tensor`, `d_tensor`, `d_col_tensor`,
`amax_tensor`, `sfd_row_tensor`, `sfd_col_tensor`. On BF16,
`d_col_tensor`, `amax_tensor`, `sfd_row_tensor`, and `sfd_col_tensor` are
always `None`; `c_tensor` is `None` unless `generate_c=True`.

## SM90 (Hopper)

On SM90 GPUs `cudnn.ops.grouped_gemm_glu_forward` runs a Hopper kernel for the
BF16 contract (WGMMA and TMA, accumulator in registers). `GroupedGemmGluSm100`
and `grouped_gemm_glu_wrapper_sm100` require an SM100-class GPU and do not run on SM90. Each
argument the SM90 kernel does not implement raises `ValueError` naming the
parameter:

- `act_func` is `"swiglu"` or `"geglu"`, with `glu_layout="interleaved_32"` or
  `glu_layout="gate_then_up"` (see [gate_then_up on SM90](#gate_then_up-on-sm90)).
- BF16 A and B only: `sfa_tensor`, `sfb_tensor`, `sfb_ptrs`, `norm_const_tensor`,
  `sf_vec_size`, `sf_fp8_dtype_override` and `discrete_col_sfd` (block-scaled
  inputs) are not supported.
- Dense K-major `B` only (`b_tensor`, `b_major="k"`); discrete `b_ptrs` and
  `bias_tensor` are not supported.
- `C` and `D` are BF16 or FP16; `c_dtype` / `d_dtype` FP32 is not supported.
- `vector_f32=True`, `use_single_group_runtime_offsets=True` and
  `scheduler_counter_tensor` are not supported.
- SM90 runs the dynamic scheduler (atomic counter) only: `use_dynamic_sched=None`
  (the default) or `True` selects it, and `False` is not supported.
- `padded_offsets` may be int32 or int64; int64 values must fit in int32.
- The SM90 kernel picks its warp-group schedule from the problem shape, and
  `mma_tiler_mn=None` (the default) takes that schedule's tile: `(128, 256)`,
  or `(128, 192)` for short K (`K <= 3072`, pre-activation `N >= 2048`), with
  or without `generate_c`. The short-K schedule runs
  only on a `(128, 192)` tile with a `(2, 1)` cluster (given or defaulted); any
  other tile or cluster runs the default schedule.
  An explicit SM90 tile has M in `{64, 128}` and N a multiple of 64 up to 256.
  `cluster_shape_mn=None` selects `(2, 1)`; an
  explicit cluster has power-of-two sides, at most 8 CTAs, and a cluster M tile
  (`tile_m * cluster_m`) that divides 256.

### Streaming input on SM90

`cudnn.ops.grouped_gemm_glu_forward` also runs the SM90 kernel as the consumer of a concurrent producer
that writes A one 256-row M tile at a time (for example an expert-parallel dispatch).
On SM90 it takes `streaming_signal_capacity`, `device_layout`, `use_pdl` and
`launch_pdl_dependents_at_entry`; `compact_sfa_sf_warp=True` raises `ValueError`.
It takes them with the caller-owned `streaming_signal_workspace`
(`streaming_signal_workspace_offsets(streaming_signal_capacity=, num_experts=)["total_bytes"]`
bytes, reset by the caller before every call), on a CTA tile with M 128 and a `(2, 1)`
cluster; see [the streaming signal contract](../moe/streaming_signal_contract.md),
section 4d. The defaults leave the call and its compiled kernel unchanged.

### gate_then_up on SM90

With `glu_layout="gate_then_up"`, B holds the gate weights in rows `[0, N/2)` and
the up weights in rows `[N/2, N)`, and the saved C holds the gate pre-activation
in columns `[0, N/2)` and the up pre-activation in `[N/2, N)`; D is unchanged. Each
branch's `N/2` must be divisible by 128 (`NotImplementedError` otherwise; padding
is not implicit), as on SM100. Every SM90 tile, cluster and schedule supports it,
both activations, BF16 or FP16 C/D, with or without `generate_c`.

The kernel loads each tile's gate rows (`n0 + [0, tile_n/2)`) and up rows
(`N/2 + n0 + [0, tile_n/2)`) as two TMA boxes into the two halves of the B stage,
so the accumulator holds the tile's gate columns and then its up columns, and the
epilogue pairs column `j` with `j + tile_n/2`. C stores go to the branch's columns.
In a partial last N tile the gate columns past `N/2` are computed from up rows
but never stored: D's bounds clip them, and their C stores are moved out of
bounds. Each output element is the same products in the same K order as with
`interleaved_32`, so D is bitwise equal, and C is bitwise equal after the column
permutation, for weights permuted between the two layouts.

## Block-scaled contract

### Gate/up storage order (BF16 and block-scaled)

The Torch wrapper and class accept `glu_layout="interleaved_32"` (the default)
or `glu_layout="gate_then_up"`. The latter keeps FC1 weights, bias and saved
preactivation C in conventional `[gate | up]` order. D and its row/column
scale buffers keep the ordinary activated-channel order in either mode.
`supports_glu_layouts` on the public wrapper/class advertises this option;
`supports_canonical_layouts` only describes tensor ranks and strides.

`gate_then_up` requires Torch tensors, K-major FC1 weights, and `N/2` divisible
by 128 (SM90: see [gate_then_up on SM90](#gate_then_up-on-sm90)). Both packed expert weights and discrete expert pointers are supported.
On SM100 and SM103, it supports SwiGLU (`swiglu`), GeGLU (`geglu`, including
parameterized clamped SwiGLU), and SiTU-GLU (`situglu`) with BF16, NVFP4, or
MXFP8. On SM107, `gate_then_up` currently supports `swiglu` only. Saved C
contains the unclamped preactivation in either layout. The supported precision
contracts are:

| A/B | Input scales | Saved C | D | GPUs |
| --- | --- | --- | --- | --- |
| BF16 | None | BF16 | BF16 | SM100, SM103, SM107 |
| NVFP4 E2M1 | E4M3, `sf_vec_size=16` | BF16 | BF16 | SM100, SM103, SM107 |
| NVFP4 E2M1 | UE5M3, `sf_vec_size=16`, `sf_fp8_dtype_override="e5m3"` | BF16 | BF16 | SM107 |
| MXFP8 E4M3 | E8M0, `sf_vec_size=32` | BF16 | E4M3 with row/column scales | SM100, SM103, SM107 |

`supports_gate_then_up_precisions` advertises these precision names
(`"bf16"`, `"nvfp4"`, `"mxfp8"`). This layout is not supported with JAX.
On SM107, block-scaled canonical GLU requires tile N=256 and does not support
M512/B-reuse. UE5M3 is advertised separately by
`supports_gate_then_up_sf_fp8_dtype_overrides=("e5m3",)`. Its SFA/SFB tensors
use E4M3 carrier storage containing actual UE5M3 bytes; the override does not
convert E4M3 values. The existing MMA-packed scale layout is unchanged.
The wrapper and public class advertise `preferred_gate_then_up_mma_tiler=(256, 256)`
for the optimized two-CTA canonical path. Consumers may use this preference for
regular block-scaled GLU, while keeping `(128, 256)` as a fallback with older
frontends that support canonical storage but do not expose the preference.
Specialized GLU + Hadamard kernels have their own supported tile metadata.

This is a separate constraint from the existing token alignment: expert
token counts still follow the 256-row padded-offset contract.

For canonical block-scaled weights, nested TMA views load 128 gate channels
followed by 128 up channels. Weight-scale loads pair complete 128-row
F8_128x4 atoms, preserving their internal swizzle. The existing AB pipeline
covers A, B, SFA and SFB completion; no SFB permutation, dedicated reorder
warp or separate cross-CTA scale handshake is needed. The epilogue pairs the
two accumulator halves and waits until overlapping TMEM columns have been
consumed before releasing them. Both 1CTA and 2CTA configurations retain
this behavior without new alignment or padding requirements.

On SM107 the canonical block-scaled path uses two disjoint accumulator
stages when they fit beside the scale columns in the existing 576-column
TMEM allocation. The 256-column tile uses 512 accumulator columns and 48
scale columns, avoiding the early-release dependency of overlapping
accumulators. This is internal to the kernel; callers keep
`glu_layout="gate_then_up"` and do not select an interleave128 layout.

Rubin's no-C class specialization remains explicitly rejected. The expanded
SM107 tests also retain narrow expected-failure records for pre-existing
partial-N-cluster cases with F=128 and discrete weights, reproduced on the
pre-interleave128 implementation and legacy layout. These cases are not
qualified by the default `(256,256)/(2,1)` validation.

BF16 keeps its existing operand/output views. Bias loads and saved-C stores
retain their canonical address mapping; no persistent weight permutation or
additional global repacking kernel is required. Canonical
[dGLU (`grouped_gemm_dglu`)](grouped_gemm_dglu.md) consumes C and writes FC1
gradients in the same canonical order for `dswiglu`, `dgeglu` (including
clamped SwiGLU), and `dsituglu` across Torch BF16, MXFP8, and NVFP4 on
SM100/SM103. On SM107, `gate_then_up` currently supports `dswiglu` only.

The remaining block-scaled examples use the default interleaved layout unless
they explicitly select `gate_then_up`.

#### Historical canonical-layout cost (interleave32 inside the kernel)

On GB200 SM100 (2026-11-10 UTC), a balanced DeepSeek-V3 MoE workload with
H=7168, F=2048, 256 experts, top-8, EP8/TP1 and one 4096-token microbatch per
EP rank has 32 local groups, each with M=1024. FC1 has `(M,N,K)=(1024,4096,7168)`;
FC2 dgrad plus dSwiGLU has `(1024,2048,7168)`. Total local rows are 32768.
No token or channel padding is added for this shape.

These historical measurements predate the interleave128 scale-load simplification
and do not measure the current canonical kernel. The captured-device measurements include the descriptor fence fix
described below and use preallocated outputs, saved BF16 C and identical
logical payloads/scales. All rows use `(256,256)` tiles and `(2,1)` clusters
in both layouts. Each comparison has 24 paired repetitions of 30-call graph
bundles with alternating forward/reverse variant order. Times are medians in microseconds;
changes are medians of the per-repetition ratios, rather than ratios of the
reported median times. Deterministic payload and scale bytes match before
and after graph timing; backward's atomic dprob reduction is checked with
numerical tolerances (`rtol=1e-5`, `atol=1e-6`).

| Precision | Operation | Weight storage | Interleaved32 (us) | Gate-then-up (us) | Paired change |
| --- | --- | --- | ---: | ---: | ---: |
| BF16 | FC1 + SwiGLU | dense | 1399.3 | 1391.1 | -0.3% |
| BF16 | FC2 dgrad + dSwiGLU | dense | 763.4 | 756.5 | -0.1% |
| BF16 | FC1 + SwiGLU | discrete | 1398.0 | 1401.3 | +0.1% |
| BF16 | FC2 dgrad + dSwiGLU | discrete | 762.4 | 763.0 | +0.1% |
| NVFP4 | FC1 + SwiGLU | dense | 361.6 | 382.4 | +4.9% |
| NVFP4 | FC2 dgrad + dSwiGLU | dense | 249.0 | 247.7 | -0.4% |
| NVFP4 | FC1 + SwiGLU | discrete | 375.2 | 381.5 | +3.6% |
| NVFP4 | FC2 dgrad + dSwiGLU | discrete | 253.0 | 250.5 | -1.2% |
| MXFP8 | FC1 + SwiGLU | dense | 738.2 | 738.8 | -1.0% |
| MXFP8 | FC2 dgrad + dSwiGLU | dense | 474.6 | 477.7 | +0.9% |
| MXFP8 | FC1 + SwiGLU | discrete | 760.7 | 743.8 | -3.9% |
| MXFP8 | FC2 dgrad + dSwiGLU | discrete | 474.7 | 479.4 | +1.0% |

The optimized canonical forward reduces latency by 29–30% relative to the
previous one-CTA canonical configuration on these quantized cases. The remaining
canonical overhead relative to the current interleaved32 kernel is 3.6–4.9%
for NVFP4; MXFP8 is within approximately 4% and is faster in these samples.
BF16 and backward results remain within about 1.2% of their corresponding
interleaved32 results. These are kernel measurements, excluding routing,
weight quantization, RHT and FC2 forward. They do not establish end-to-end
training throughput or performance on other shapes.

Profiling isolated the earlier threefold two-CTA slowdown to scale-factor
synchronization, rather than the canonical B TMA view. With uniform scale
factors, a diagnostic that omitted only their reorder matched interleaved32
time. Local scale-load completion and the shared-restricted publication
sequence used in that implementation removed the expensive cross-CTA notification and broad release
ordering while retaining the required memory-ordering guarantees.

The default interleaved32 arithmetic and layout are preserved. The forward
optimization leaves legacy dense/discrete NVFP4 and MXFP8 normalized PTX
unchanged, as verified with CUDA 13.4 AOT compilation; canonical one-CTA PTX
is also unchanged. Paired legacy controls against the frozen implementation
from before this optimization ranged from -1.5% to +2.7% in this run, so
small timing differences should not be interpreted as code-generation gains.

Separately, runtime TMA descriptor publication uses release/acquire proxy
fences: stream ordering alone does not invalidate the tensormap cache when
graph replay reuses scale allocations. This correctness fix also applies to
the ordinary grouped GEMM used by FC2 and changes descriptor-handling
instructions relative to the original implementation. Against that original
frozen source, the discrete NVFP4 backward control retained about 1.9%
overhead (approximately 254 to 259 us); a single release publishes B and SFB
together in its descriptor helper. The optimization baseline above already
contains this fix. A strict zero-performance-regression claim against the
original implementation is therefore not supported. SM103 has not been
measured.

Reproduce the dense selected-tile comparison from the repository root:

```bash
python benchmark/gemm/benchmark_grouped_glu_layouts.py \
  --ep 8 --context 4096 --precision all --direction both \
  --tile-m 256 --canonical-forward-tile-m 256 --repeats 24 --bundle 30 \
  --json grouped-glu-layouts.json
```

Runtime: Torch `2.13.0a0+8145d630e8.nv26.06`, CUDA 13.3, driver API 13030,
CuTe DSL 4.8.0 with its CUDA 13.4 compiler, source frontend 1.33.0.

The block-scaled backend performs:
1. **Block-scaled grouped GEMM**: Low-precision GEMM (FP4, FP8) with per-block scale factors across multiple expert groups
2. **GLU activation**: Fused SwiGLU, GeGLU, or SiTU-GLU activation applied to the GEMM output
3. **Optional quantized output**: Produces row and column scale factors for downstream quantization

### Shapes

### Equations

For SiTU-GLU, with gate branch `G` and up branch `U`, the fused epilogue computes

$$
D = \mathrm{prob}\,
    \left[\beta_1\tanh(G/\beta_1)\sigma(G)\right]
    \left[\beta_2\tanh(U/\beta_2)\right].
$$

where `beta_1 = situ_beta1` and `beta_2 = situ_beta2`, with defaults
`beta_1 = 4.0` and `beta_2 = 25.0`. `situ_beta1` specializes the compiled kernel
and is part of its cache key; `situ_beta2` is a runtime FP32 scalar and does not
create a new compiled-kernel cache entry.

- **Inputs**
  - `A`: contiguous activation tensor across all groups, shape `(valid_m, K, 1)`
  - `B` (dense): weight tensor across all groups, shape `(N, K, L)`
  - `B` (discrete): per-expert weight pointers, `b_ptrs` shape `(num_experts,)` of int64
  - `SFA`: scale factor tensor for A, shape `(32, 4, ceil(valid_m/128), 4, ceil(ceil(K/sf_vec_size)/4), 1)`
  - `SFB` (dense): scale factor tensor for B, shape `(32, 4, ceil(N/128), 4, ceil(ceil(K/sf_vec_size)/4), L)`
  - `SFB` (discrete): per-expert SFB pointers, `sfb_ptrs` shape `(num_experts,)` of int64
  - `padded_offsets`: cumulative sum of aligned group M sizes, shape `(L,)`. `valid_m = padded_offsets[-1]`
  - `alpha`: per-group scaling factors, shape `(L,)`
  - `bias` (optional): per-expert bias tensor, shape `(N, L)` with stride `(1, N)`
  - `prob`: per-row gating probabilities, shape `(valid_m, 1, 1)`
  - `norm_const`: normalization constant for FP8 quantization, shape `(1,)`
- **Outputs**
  - `C`: intermediate GEMM result, shape `(valid_m, N, 1)`
  - `D`: row-quantized GLU output, shape `(valid_m, N/2, 1)`
  - `D_col`: column-quantized GLU output, shape `(valid_m, N/2, 1)`
  - `SFD_row`: row scale factors (when `d_dtype` is FP8), shape `(32, 4, ceil(valid_m/128), 4, ceil(ceil((N/2)/sf_vec_size)/4), 1)`
  - `SFD_col`: column scale factors (when `d_dtype` is FP8), shape `(32, 4, ceil((N/2)/128), 4, ceil(ceil(valid_m/sf_vec_size)/4), 1)`
  - `amax`: per-group amax (when `d_dtype` is bf16/fp16), shape `(L, 1)`

**Step 1: Block-scaled grouped GEMM** (per group `g` with rows `m` in `[padded_offsets[g-1], padded_offsets[g])`):

$$
C[m, n] = \alpha_g \sum_{k} \text{dequantize}(A[m, k], \text{SFA}) \cdot \text{dequantize}(B[n, k, g], \text{SFB})
$$

**Step 2: GLU epilogue** (performed by pairing 32-column blocks along `N`):

Let block size `G = 32`. For each pair of consecutive 32-wide column blocks:
- Gate block: `G_b = C[:, 2·b·G : 2·b·G + G]`
- Up block: `U_b = C[:, 2·b·G + G : 2·b·G + 2·G]`

For **SwiGLU** (`act_func="swiglu"`):

$$
D[:, bG:(b+1)G] = \text{prob} \cdot U_b \cdot \text{swish}(G_b), \quad \text{swish}(x) = x \cdot \sigma(x)
$$

For **GeGLU** (`act_func="geglu"`):

$$
\widehat{G}_b = \min(G_b, \text{glu\_clamp\_max}), \qquad
\widehat{U}_b = \operatorname{clamp}(U_b, \text{glu\_clamp\_min}, \text{glu\_clamp\_max})
$$

$$
D[:, bG:(b+1)G] = \text{prob} \cdot
    (\widehat{U}_b + \text{linear\_offset}) \cdot
    \widehat{G}_b \cdot \sigma(\text{geglu\_alpha} \cdot \widehat{G}_b)
$$

Only the gate's upper bound is clamped. The offset is added after clamping
the up branch. The gate nonlinearity is `g * sigmoid(geglu_alpha * g)`;
`silu(geglu_alpha * g)` would introduce an extra factor of `geglu_alpha`.
The optional `C` output stores the GEMM result before clamping. The epilogue
uses the FP32 accumulator, without rounding it to the `C` output dtype first.

The defaults are `geglu_alpha=1.702`, `glu_clamp_max=7.0`,
`glu_clamp_min=-7.0`, and `linear_offset=1.0`. For DeepSeek V4 clamped SwiGLU,
select `act_func="geglu"` with `geglu_alpha=1.0`, `linear_offset=0.0`,
`glu_clamp_max=L`, and `glu_clamp_min=-L`, where `L` is the model's clamp
limit. `act_func="swiglu"` does not apply these clamp parameters.

For BF16 and block-scaled dense and discrete calls, these four activation
parameters are runtime FP32 scalars: changing their values reuses the same
compiled kernel. `geglu_alpha` scales the sigmoid input and is independent of
the per-expert GEMM scaling tensor `alpha_tensor`.

**Step 3: Optional output quantization** (when SFD outputs are generated):

$$
\text{SFD\_row}[m, n] = \text{norm\_const} \cdot \max_{k \in \text{block}} |D[m, k]| \cdot \text{rcp\_max}
$$

$$
D_{\text{quantized}}[m, n] = D[m, n] \cdot \frac{\text{norm\_const}}{\text{SFD\_row}[m, n]}
$$

### Diagram

```text
 A (valid_m×K×1)    B (N×K×L) or b_ptrs    padded_offsets
 SFA                SFB or sfb_ptrs              |
   |                 |                           |
   |    +------------+                           |
   |    |                                        |
   v    v                                        v
  Dequantize → Grouped GEMM (per group ranges) → Select B[:,:,group_idx]
                    |
                    | × alpha[group_idx]
                    v
               C (valid_m×N×1)
                    |
                    | Pair 32-col blocks: [G0|U0|G1|U1|...]
                    |     U_b × swish(G_b)  [SwiGLU]
                    |     clamp gate/up, then
                    |     (U_b+offset) × G_b·σ(alpha·G_b)  [GeGLU]
                    v
                    | × prob
                    v
               D (valid_m×N/2×1)
                    |
         +----------+-----------+
         |                      |
         v                      v
    Row Quantize           Col Quantize
         |                      |
         v                      v
    D_row, SFD_row        D_col, SFD_col
```

---

## API usage

### BF16

#### High-level wrapper

```python
import cudnn
import torch

# Dense wrapper. The required scale positions are explicitly None for BF16.
out = cudnn.grouped_gemm_glu_wrapper_sm100(
    a_tensor=a,
    sfa_tensor=None,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    b_tensor=b,
    sfb_tensor=None,
    bias_tensor=bias,
    prob_tensor=prob,
    act_func="swiglu",
    generate_c=True,
    use_dynamic_sched=True,
)
c, d, d_col, amax, sfd_row, sfd_col = out

# Discrete wrapper.
out = cudnn.grouped_gemm_glu_wrapper_sm100(
    a_tensor=a,
    sfa_tensor=None,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    b_ptrs=b_ptrs,
    sfb_ptrs=None,
    n=N,
    b_dtype=torch.bfloat16,
    prob_tensor=prob,
    act_func="geglu",
)
```

#### Class API

```python
op = cudnn.GroupedGemmGluSm100(
    sample_a=a,
    sample_c=c,
    sample_d=d,
    sample_d_col=None,
    sample_sfa=None,
    sample_padded_offsets=padded_offsets,
    sample_alpha=alpha,
    sample_b=b,
    sample_sfb=None,
    sample_prob=prob,
    act_func="swiglu",
    generate_c=True,
)
assert op.check_support()
op.compile()
op.execute(
    a_tensor=a, c_tensor=c, d_tensor=d, sfa_tensor=None,
    padded_offsets=padded_offsets, alpha_tensor=alpha,
    b_tensor=b, sfb_tensor=None, prob_tensor=prob,
)
```

`use_dynamic_sched=False` uses static scheduling; `True` caches a dynamic-M
callable for compatible shapes. Wrapper calls allocate their scheduler counter
and tensor maps per call, so same-signature wrapper calls may overlap on
different streams. Cache keys include compile-sensitive layouts,
dtypes, features, activation, scheduler, tile/cluster, output policy, and
overlap margin, but not the runtime GeGLU `linear_offset`.

### Block-scaled

#### High-level wrapper

**Dense mode:**

```python
from cudnn import grouped_gemm_glu_wrapper_sm100
from cuda.bindings import driver as cuda

stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

outputs = grouped_gemm_glu_wrapper_sm100(
    a_tensor=a,
    sfa_tensor=sfa,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    bias_tensor=bias,
    # Dense mode weights:
    b_tensor=b,
    sfb_tensor=sfb,
    # Common:
    norm_const_tensor=norm_const,
    prob_tensor=prob,
    acc_dtype=torch.float32,
    c_dtype=torch.bfloat16,
    d_dtype=torch.bfloat16,
    cd_major="n",
    mma_tiler_mn=(256, 256),
    cluster_shape_mn=(2, 1),
    sf_vec_size=32,
    vector_f32=False,
    m_aligned=256,
    discrete_col_sfd=False,
    act_func="swiglu",
    current_stream=stream,
)

# dictionary access:
c = outputs["c_tensor"]
d = outputs["d_tensor"]
d_col = outputs["d_col_tensor"]
amax = outputs["amax_tensor"]
sfd_row = outputs["sfd_row_tensor"]
sfd_col = outputs["sfd_col_tensor"]

# or tuple unpacking:
c, d, d_col, amax, sfd_row, sfd_col = outputs
```

**Discrete mode:**

```python
outputs = grouped_gemm_glu_wrapper_sm100(
    a_tensor=a,
    sfa_tensor=sfa,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    # Discrete mode weights:
    b_ptrs=b_ptrs,       # int64 tensor of per-expert B data pointers
    sfb_ptrs=sfb_ptrs,   # int64 tensor of per-expert SFB data pointers
    n=n_dim,             # B weight N dimension
    b_dtype=torch.uint8, # B weight data type
    b_major="k",         # B tensor major dimension
    # Common:
    norm_const_tensor=norm_const,
    prob_tensor=prob,
    act_func="geglu",    # GeGLU activation
    current_stream=stream,
)
```

`bias_tensor` must use the kernel layout expected by the fused bias path: shape `(N, L)` and stride `(1, N)`.

#### Class API

**Dense mode:**

```python
from cudnn import GroupedGemmGluSm100
from cuda.bindings import driver as cuda

stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

api = GroupedGemmGluSm100(
    sample_a=a,
    sample_c=c,
    sample_d=d,
    sample_sfa=sfa,
    sample_padded_offsets=padded_offsets,
    sample_alpha=alpha,
    sample_d_col=d_col,
    sample_bias=bias,
    # Dense mode:
    sample_b=b,
    sample_sfb=sfb,
    # Optional quantization outputs
    sample_sfd_row=sfd_row,
    sample_sfd_col=sfd_col,
    sample_amax=amax,
    sample_norm_const=norm_const,
    sample_prob=prob,
    # Configuration
    acc_dtype=torch.float32,
    mma_tiler_mn=(256, 256),
    cluster_shape_mn=(2, 1),
    sf_vec_size=32,
    act_func="swiglu",
)
assert api.check_support()
api.compile()
api.execute(
    a_tensor=a, c_tensor=c, d_tensor=d,
    sfa_tensor=sfa, padded_offsets=padded_offsets, alpha_tensor=alpha,
    b_tensor=b, sfb_tensor=sfb, bias_tensor=bias,
    d_col_tensor=d_col, sfd_row_tensor=sfd_row, sfd_col_tensor=sfd_col,
    amax_tensor=amax, norm_const_tensor=norm_const, prob_tensor=prob,
    current_stream=stream,
)
```

`sample_bias` and runtime `bias_tensor` must both use shape `(N, L)` and stride `(1, N)`.

**Discrete mode:**

```python
api = GroupedGemmGluSm100(
    sample_a=a,
    sample_c=c,
    sample_d=d,
    sample_sfa=sfa,
    sample_padded_offsets=padded_offsets,
    sample_alpha=alpha,
    sample_d_col=d_col,
    # Discrete mode:
    num_experts=num_experts,
    b_shape=(n, k),
    b_dtype=torch.uint8,
    # Configuration
    act_func="geglu",
    b_major="k",
)
assert api.check_support()
api.compile()
api.execute(
    a_tensor=a, c_tensor=c, d_tensor=d,
    sfa_tensor=sfa, padded_offsets=padded_offsets, alpha_tensor=alpha,
    b_ptrs=b_ptrs, sfb_ptrs=sfb_ptrs,
    d_col_tensor=d_col, prob_tensor=prob,
    current_stream=stream,
)
```

---

## Parameters

### Weight Mode

The weight mode is auto-detected from constructor arguments:
- **Dense**: Provide `sample_b` and `sample_sfb` (contiguous weight tensors)
- **Discrete**: Provide `num_experts`, `b_shape`, and `b_dtype` (per-expert pointer mode)

Providing both or neither raises `ValueError`.

### Input/Output Tensors

- **Input tensor A**: `a_tensor` / `sample_a`
  - Shape: `(valid_m, K, 1)`
  - Stride: `(K, 1, valid_m·K)` -- must be K-major
  - Dtype (`ab_dtype`): `{float4_e2m1fn_x2, uint8, float8_e4m3fn, float8_e5m2}`

- **Input tensor B** (dense mode): `b_tensor` / `sample_b`
  - Shape: `(N, K, L)` where `L = num_groups`
  - Stride: `(K, 1, N·K)` -- must be K-major
  - Dtype: Must match A

- **Input B pointers** (discrete mode): `b_ptrs`
  - Shape: `(num_experts,)` -- 1-D int64 device tensor of per-expert B data pointers
  - Build via: `torch.tensor([b.data_ptr() for b in experts], dtype=torch.int64, device="cuda")`

- **Output tensor C**: returned in wrapper dict or `c_tensor` in class
  - Shape: `(valid_m, N, 1)`
  - Stride: `(N, 1, valid_m·N)` -- **must be N-major**
  - Dtype (`c_dtype`): `{float16, bfloat16}` for FP4 inputs; `{float32, float16, bfloat16, float8_e4m3fn, float8_e5m2, float4_e2m1fn_x2}` otherwise

- **Output tensor D**: `d_tensor` / `sample_d`
  - Shape: `(valid_m, N/2, 1)`
  - Stride: `(N/2, 1, valid_m·N/2)` -- **must be N-major**
  - Dtype (`d_dtype`): `{bfloat16, float32}` for FP4 inputs; `{float16, bfloat16, float8_e4m3fn, float8_e5m2, float4_e2m1fn_x2}` otherwise

- **Output tensor D_col**: `d_col_tensor` / `sample_d_col`
  - Shape: `(valid_m, N/2, 1)` -- must match D dtype and stride

- **Scale factor tensors**: Same as contiguous swiglu (SFA, SFB, SFD_row, SFD_col)
  - SFB (discrete mode): use `sfb_ptrs` (1-D int64 device tensor of per-expert SFB pointers)

- **Group offsets**: `padded_offsets` -- shape `(L,)`, dtype `int32` or `int64` (values fit in int32)

- **Scaling tensors**: `alpha` shape `(L,)`, `prob` shape `(valid_m, 1, 1)`, `amax` shape `(L, 1)`, `norm_const` shape `(1,)`

### Common Parameters

- `acc_dtype`: Must be `torch.float32`
- `mma_tiler_mn`: Kernel tile size `(TILE_M, TILE_N)`. Default: `(256, 256)`
  - `TILE_M ∈ {128, 256}`
  - `TILE_N = 256`; dense block-scaled weights on SM100 also accept `TILE_N = 128`
- `cluster_shape_mn`: Thread Block cluster shape. Default: `(2, 1)` when `TILE_M=256`, `(1, 1)` otherwise
- `sf_vec_size`: Scale factor vector size. `{16, 32}`. Default: `16`
- `vector_f32`: Enable packed f32x2 operations in the epilogue. Default: `None`, which selects `True` on the block-scaled backend and `False` on BF16
- `m_aligned`: Must be `256` (FIX_PAD_SIZE). Default: `256`
- `discrete_col_sfd`: Generate discrete col-major scale factors. Default: `False`
- `act_func`: Activation function. `"swiglu"` (default), `"geglu"`, or `"situglu"` (SM100/SM103)
- `linear_offset`: Offset added to the clamped GeGLU up branch. Default: `1.0` for GeGLU
- `geglu_alpha`: GeGLU sigmoid input scale. Default: `1.702`
- `glu_clamp_max`: GeGLU upper bound for gate and up. Default: `7.0`
- `glu_clamp_min`: GeGLU lower bound for up only. Default: `-7.0`
- The activation alpha and clamp controls above are supported as runtime FP32 scalars by both the BF16 and block-scaled Torch forward backends
- `situ_beta1`: Positive finite gate tanh scale for SiTU-GLU. Default: `4.0`
- `situ_beta2`: Positive finite up-branch tanh scale for SiTU-GLU. Default: `25.0`
- `b_major` (discrete only): B tensor major dimension. `"k"` (default) or `"n"`. Must be `"k"` for FP4.

### Wrapper-specific Parameters

- `c_dtype`: Intermediate C tensor data type. Default: `torch.bfloat16`
- `d_dtype`: Output D tensor data type. Default: `torch.bfloat16`
- `cd_major`: Must be `"n"`. Default: `"n"`
- `n` (discrete only): B weight N dimension (full N before GLU split)
- `b_dtype` (discrete only): B weight data type

### Wrapper Return Values

Returns a `TupleDict` (dictionary + tuple unpacking):
- `c_tensor`: Intermediate GEMM result
- `d_tensor`: Row-quantized GLU output
- `d_col_tensor`: Column-quantized GLU output
- `amax_tensor`: Per-group amax (when `d_dtype` is bf16/fp16)
- `sfd_row_tensor`: Row scale factors (when SFD enabled)
- `sfd_col_tensor`: Column scale factors (when SFD enabled)

---

## Support Surface and Constraints

### Layouts and Strides

- `A` must be **K-major**
- `B` must be **K-major** (dense mode). For discrete mode: K-major or N-major (K-major required for FP4)
- `C`, `D`, `D_col` must be **N-major**
- All tensors must be **16-byte aligned** along the contiguous dimension

### Data Types

| Format | ab_dtype | sf_dtype | sf_vec_size | d_dtype |
|--------|----------|----------|-------------|---------|
| **MXFP8** | `float8_e4m3fn` or `float8_e5m2` | `float8_e8m0fnu` | 32 | `{float16, bfloat16, float8_e4m3fn, float8_e5m2}` |
| **NVF4** | `float4_e2m1fn_x2` or `uint8` | \{`float8_e4m3fn`, `float8_e8m0fnu`\} | \{16, 32\} | `{bfloat16, float32}` |

### Additional Type Constraints

- `A` and `B` must have the same dtype
- Scale factor tensors (SFA, SFB, SFD_row, SFD_col) must have the same dtype
- `D` and `D_col` must have the same dtype
- `bias` must be one of `{float16, bfloat16, float32}`
- `bias` must have shape `(N, L)` and stride `(1, N)`
- For non-bias paths, FP4 `ab_dtype` with `sf_vec_size=16` and `d_dtype=float32` is not supported
- FP4 `ab_dtype` requires `c_dtype` in `{float16, bfloat16}`

### Shapes and Divisibility

- `N` must be divisible by 64 (two consecutive 32-column blocks for GLU pairing)
- Expert count must be `<= 1024`
- Each group's M dimension is aligned to `m_aligned` (256)
- Bias, discrete weights, and Rubin require `mma_tiler_mn[1] == 256`
- `use_single_group_runtime_offsets=True` is supported only by the block-scaled
  kernel with exactly one expert. In this mode the kernel derives
  `padded_offsets[0]` from runtime `A.shape[0]` and does not load its value from
  device memory; the argument must still be an int32 tensor with shape `(1,)`.

### Environment

- Requires CUDA with **SM100/SM103** (Blackwell), or **SM107** (Rubin) for the block-scaled forward backend
- Rubin MXFP8 uses matching FP8 A/B operands, E8M0 scale factors, and `sf_vec_size=32`

---

## Usage Examples

For usage examples, see test cases in `test/python/gemm/cutedsl/test_grouped_gemm_glu.py` (dense mode, unified API) and `test/python/gemm/cutedsl/test_discrete_grouped_gemm_swiglu.py` (discrete mode).

### Natural layouts for block-scaled GLU

The unified GLU wrapper also accepts row-major `A (m, k)`, contiguous
`B (experts, n, k)`, and contiguous `prob (m,)`. Each operand may independently
use its natural or legacy representation. BF16-input GLU retains its legacy
layout contract.

`SFA` and `SFB` may be contiguous buffers of any rank with the exact packed
element count. These buffers must already contain the MMA-tiled scale bytes
in physical storage order; ordinary row-major logical scale values are not
accepted as a substitute.

A two-dimensional `A` selects two-dimensional `C`, `D`, and `D_col` outputs.
Output scales are contiguous physical buffers with shape
`(1, ceil(rows / 128), ceil(ceil(cols / sf_vec_size) / 4), 32, 4, 4)`;
row scales use `(rows, cols) = (m, n / 2)` and column scales swap those dimensions.
Canonical operands bind directly to their compiled signatures. Kernel-facing
views are reconstructed at compile time, without per-execution tensor views,
copies, or repacking. `grouped_gemm_glu_wrapper_sm100.supports_canonical_layouts`
allows consumers to detect this support without relying on a development version.

### Prepared execution

`prepare_grouped_gemm` compiles an operation once without executing a GEMM.
It supports dense canonical MXFP8 E4M3 A/B with E8M0 packed scales, nonzero M,
and n-major outputs. GLU requires BF16/FP16 C and E4M3 D; quant requires
BF16/FP16 D with `generate_amax=False`.

```python
from cudnn.gemm.cutedsl.grouped.prepared import prepare_grouped_gemm

kwargs = dict(
    a_tensor=a, b_tensor=b, sfa_tensor=sfa, sfb_tensor=sfb,
    padded_offsets=padded_offsets, alpha_tensor=alpha,
    norm_const_tensor=norm_const, prob_tensor=prob,
    c_dtype=torch.bfloat16, d_dtype=torch.float8_e4m3fn,
    sf_vec_size=32, act_func="swiglu", use_dynamic_sched=True,
)
plan = prepare_grouped_gemm("glu", **kwargs)
outputs = plan.run(**kwargs)
```

Preparation fixes tensor shapes other than the routed row count M, strides,
dtypes, devices, optional-operand presence, scalar configuration, and
environment specialization. Each `run` receives the current tensor operands,
including current routing offsets, and may change M (A, prob, and the SFA
buffer size); outputs follow the call's M without recompiling. Preparation does
not retain sample inputs. Tensor values and addresses may change. Prepare
another plan when other metadata or configuration changes.

Each plan belongs to its preparation CUDA stream. That stream must be current
during preparation and execution; use separate plans for other streams. Plans
with the same configuration on one stream share one compiled kernel and its
workspace. `run(check=True)` validates the contract by default.
`check=False` skips metadata/configuration checks and the current-PyTorch-stream
check: the caller must guarantee all those invariants and ordered execution
on the preparation stream. It does not permit concurrent use of a plan.

With `reuse_row_outputs=True`, GLU retains only `d_tensor` and
`sfd_row_tensor` as scratch. The next call with the same M overwrites them, so queue all their
consumers before that call on the same stream, joining other-stream consumers
first. Retaining a returned dictionary does not preserve those row outputs.
C, D_col, and SFD_col receive fresh storage on every call for backward consumers.
Without this option, outputs are fresh. Explicit `outputs={name: tensor}`
arguments supply caller-owned buffers with matching output metadata and
caller-managed lifetimes.

### Caller-owned scheduler counter

For dense block-scaled calls with `use_dynamic_sched=True`, optionally pass
`scheduler_counter_tensor`: a nonempty contiguous one-dimensional CUDA int32
tensor on A's device. The kernel uses its first element. Initialize that element
to zero **before every launch**, on the execution stream, and retain the buffer
until execution completes. Its value after execution is not reusable as an
initial value. Separate overlapping invocations and GEMMs need distinct counters.

The wrapper and prepared API accept `scheduler_counter_tensor`; the class API
accepts `sample_scheduler_counter` at construction and
`scheduler_counter_tensor` at execution, with matching optional presence.
Omitting it preserves internal initialization. Supplying it bypasses the
internal counter-initialization launch, allowing existing caller preparation
work to write the zero. A standalone `counter.zero_()` still adds a launch.
Detect support with
`grouped_gemm_glu_wrapper_sm100.supports_external_scheduler_counter`.

### Streaming input (SM100 and SM107)

The block-scaled wrapper can run as the consumer of a concurrent producer, for example an expert-parallel dispatch that
writes A and SFA while the GEMM already runs. Keywords, appended at the end of the signature (defaults leave the call
and its compiled kernel unchanged):

- `streaming_signal_capacity=None`: the producer releases A and SFA one 256-row M tile at a time through `signal[]` in
  `streaming_signal_workspace`.
- `streaming_signal_workspace=None`: the caller-owned contiguous CUDA uint8 workspace, 128-byte aligned, of at least
  `streaming_signal_workspace_offsets(streaming_signal_capacity=, num_experts=)["total_bytes"]` bytes
  (`cudnn.gemm.cutedsl.grouped.moe_kernel_helpers`). Reset it before every call with
  `reset_streaming_signal_workspace(workspace, streaming_signal_capacity=, num_experts=)`; the wrapper never allocates or
  resets it, and a missing, wrong or unexpected workspace raises `ValueError`.
- `device_layout=False`: the producer also writes the expert layout; `padded_offsets` is the view `layout[1:]`.
- `use_pdl=False`: launch the GEMM as the programmatic dependent of the kernel before it on the stream. No amax is
  allocated, so nothing is enqueued between that kernel and the GEMM.
- `launch_pdl_dependents_at_entry=False`: let the GEMM's own dependent launch at its entry.
- `compact_sfa_sf_warp=False`: take `sfa_tensor` as compact E8M0 rows `[M, K / 32]` (MXFP8, `K % 512 == 0`); on SM107
  also compact E4M3 rows `[M, K / 16]` (NVFP4), and MXFP8 rows only with an FP8 `d_dtype` (a 16-bit D raises
  `ValueError`: its epilogue and the SFD outputs leave too few A/B stages).

They need dense weights and `use_dynamic_sched=True`, join the compile-cache and memo keys, and raise
`NotImplementedError` on the BF16 backend and with JAX arrays. On SM107 they run the Rubin GLU kernel, with the same
keywords and workspace; it needs C (`generate_c=True`) and cluster (2, 1) with the 256-row 2-CTA tile. The signal semantics, memory ordering
and liveness rules are in the [streaming signal contract](../moe/streaming_signal_contract.md) (sections 1, 2, 4a and
4c). Tests: `test/python/gemm/cutedsl/test_grouped_gemm_blockscaled_streaming_signal.py`.
