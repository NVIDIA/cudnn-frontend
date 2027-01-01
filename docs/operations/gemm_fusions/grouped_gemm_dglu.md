# Grouped GEMM + dGLU (SM100 and SM90 BF16)

**This is an experimental API and subject to change.**

`cudnn.ops.grouped_gemm_dglu_backward` is the public entry, used in the
examples below. On an SM100-family GPU (tcgen05) it runs
`grouped_gemm_dglu_wrapper_sm100`, the existing SM100-only name with the same
arguments and outputs. On SM90 it runs the Hopper BF16 kernel on CUDA torch
tensors; see [SM90 (Hopper)](#sm90-hopper). Other GPUs raise `RuntimeError`, and
a CPU tensor raises `ValueError`.

## JAX support

**Canonical MXFP8 (block-scaled, dense weights):** the `jax.jit`-compatible entry point `grouped_gemm_dglu_jax_sm100` takes the canonical operands as keywords. They are `b_tensor` `(experts, n, k)`, already MMA-packed E8M0 `sfa_tensor`/`sfb_tensor` bytes (physical or flat), and an explicit `norm_const_tensor`, along with A `(m, k)`, saved C `(m, 2n)` BF16/FP16, prob `(m,)` fp32/bf16, alpha and beta `(experts,)` fp32, `d_dtype` e4m3, and `act_func` `"dswiglu"`, `"dgeglu"`, or `"dsituglu"`. It returns a `TupleDict` with the eager wrapper's keys (`dbias_tensor` and `amax_tensor` are None). It runs the Rubin dGLU kernel on SM107 and the SM100 kernel otherwise. The activation scalars are compile-time constants of the traced call, and `discrete_col_sfd=True` packs column scales by expert. Only `dprob` is zero-initialized, because the kernel accumulates into it; other outputs are not initialized, so rows at or past `padded_offsets[-1]` are unspecified, as in the Torch path. `grouped_gemm_dglu_wrapper_sm100` dispatches JAX inputs with dense `b_tensor` and `sfa_tensor` to it; set `sf_vec_size=32`, an e4m3 `d_dtype`, and `dprob_tensor=None`. dbias, discrete weights, deterministic reduction, and `round_dgrad_to_input_dtype` raise `ValueError`. It uses the dynamic tile scheduler by default, as the GLU JAX entry does (`use_dynamic_sched=True`; pass `False` for the static schedule); the shared wrapper keeps its static default and forwards the value it is given; outputs other than the atomically accumulated `dprob` are bitwise identical to the static schedule.

For `act_func="dsituglu"`, the JAX entry supports MXFP8 inputs on SM100/SM103 only. `situ_beta1` sets the gate soft cap (default `4.0`), and `situ_beta2` sets the up-branch soft cap (default `25.0`). Both must be finite and positive and are static arguments of the traced JAX call.

**Canonical FP4 and BF16 (dense weights):** the same entry also takes packed FP4 A/B with `sf_vec_size` (keyword). Packed FP4 operands travel as `uint8` with two values per byte (JAX has no packed FP4 dtype), so K is twice the array extent; their scale buffers are E4M3 with `sf_vec_size=16` for NVFP4, or E8M0. FP4 inputs take a BF16/FP16 `d_dtype` and no `norm_const_tensor`, and return D_row, dprob and the per-expert amax `(experts, 2, 1)`; D_col is not produced. With a BF16 `b_tensor` and no scale tensors it runs the BF16 kernel on canonical A `(m, k)`, C `(m, 2n)` and fp32 prob `(m,)`, returning D_row and dprob. `grouped_gemm_dglu_wrapper_sm100` dispatches JAX inputs with any dense `b_tensor` to the entry.

**BF16 backend:** supports **JAX arrays** in discrete weight mode (dswiglu and dgeglu), including `generate_dbias=True` and caller-provided zero-initialized `dprob`. Dense BF16 `b_tensor` and discrete block-scaled weights are not expressible as JAX arrays and raise clear errors. The wrapper is eager, on the CUDA legacy default stream: `block_until_ready` inputs, synchronize before reading outputs; keep weight arrays alive until the kernel completes.

For jitted BF16 JAX programs use the same entry point `grouped_gemm_dglu_jax_sm100` with `b_ptrs` and `n` (built on `cutlass.jax.cutlass_call`; discrete mode): `dprob` and (with `generate_dbias=True`) `dbias` come back as bridge-managed zero-initialized accumulator outputs — no caller-zeroed buffers, no manual synchronization. The `padded_offsets` values and `b_ptrs` entries follow the device-data contract in the BF16 section, and the per-expert weight buffers behind `b_ptrs` must stay alive and unmoved across every execution of the traced computation.

## Overview

**Unified Grouped GEMM + dGLU fusion**: one public class and wrapper select a
plain BF16 or legacy block-scaled grouped GEMM fused with a dGLU backward
epilogue (dSwiGLU, dGeGLU, or dSiTU-GLU) on NVIDIA Blackwell GPUs
(SM100/SM103). On Rubin (SM107), only dSwiGLU and dGeGLU are available.
The operation is implemented with CUTLASS/CuTe DSL.

This is a **unified API** that supports both weight layout modes:
- **Dense mode**: All expert weights packed into a single contiguous `(N, K, L)` tensor
- **Discrete mode**: Per-expert weight pointers (no weight stacking required)

And three backward activation functions:
- **dSwiGLU**: `act_func="dswiglu"` (default)
- **dGeGLU**: `act_func="dgeglu"`
- **dSiTU-GLU**: `act_func="dsituglu"` (Torch BF16 and block-scaled on SM100/SM103)

Groups are contiguous in the M dimension and described by `padded_offsets` (cumulative aligned end offsets).

### Backend dispatch

| Operand contract | Selected backend |
| --- | --- |
| `A` and `B` are BF16 | BF16 |
| matching supported FP4/FP8 `A` and `B` plus scale descriptors | block-scaled |

Mixed families and unsupported pairs are rejected before allocation or
compilation. Each backend's argument contract is described below.
`dsituglu` is not available on SM107/Rubin or with BF16 JAX operands.
The block-scaled dGeGLU path supports configurable activation alpha, clamp
bounds, and linear offset on both Blackwell and Rubin in dense and discrete
weight modes. These values are constructor configuration and remain part of
the backward wrapper's compiled-kernel cache key.

With Torch tensors, the kernel is selected, compiled and launched for the GPU
that holds the operands, even when another GPU is current, and the caller's
current device is restored on return. On a host with GPUs of different
architectures, CuTe DSL's default compile target and its occupancy query follow
the process's default target, not the operands' GPU, and the call can fail
with `CUDA_ERROR_NO_BINARY_FOR_GPU`. In that case set `CUTE_DSL_ARCH` to the
operands' architecture (for example `CUTE_DSL_ARCH=sm_100a`) in that process.

## BF16 contract

Pass `sfa_tensor=None`, `sfb_tensor=None` (or `sfb_ptrs=None`), and
`norm_const_tensor=None`; keep `sf_vec_size=16`, `discrete_col_sfd=False`, and
`epilogue_op=None`. BF16 supports finite positive `geglu_alpha` and finite
ordered `glu_clamp_min < glu_clamp_max`; defaults are 1.702 and [-7,7].
Use `geglu_alpha=1`, `glu_clamp_max=10`, `glu_clamp_min=-10`, and
`linear_offset=0` for V4.1's clamped SwiGLU. The slope and bounds are compile
constants and participate in plan caching; `linear_offset` is a runtime scalar.

### Tensors, layouts, and equation

For padded rows `M`, reduction dimension `K`, compact gradient width `N`, and
`L` experts, BF16 uses:

- `A`: `(M, K, 1)`, stride `(K, 1, M*K)`, BF16;
- dense `B`: `(N, K, L)`, K-major stride `(K, 1, N*K)`, BF16;
- discrete `b_ptrs`: contiguous CUDA int64 pointers to expert `(N, K)` BF16
  matrices, with `n=N`, `b_dtype=torch.bfloat16`, and `b_major="k"` or `"n"`;
- `C`: `(M, 2N, 1)`, stride `(2N, 1, 2M*N)`, BF16/FP16/FP32;
- `padded_offsets`: `(L,)` int32 or int64 cumulative 256-aligned ends (values fit in int32);
- `alpha`, `beta`: `(L,)` FP32; `prob`: `(M, 1, 1)` FP32;
- caller-zeroed `dprob`: `(M, 1, 1)`, stride `(1, 1, 1)`, FP32;
- `D_row`: `(M, 2N, 1)`, stride `(2N, 1, 2M*N)`, BF16/FP16/FP32;
- caller-zeroed optional `dbias`: `(L, 2N, 1)`, stride `(2N, 1, 1)`, BF16.

Torch callers may instead pass the canonical layouts: contiguous `A` `(M, K)`,
`C` `(M, 2N)`, `prob` and `dprob` `(M,)`, and dense `B` `(L, N, K)`, or the N-major
`(L, K, N)` buffer with `b_major="n"`. With 2-D `A`, the wrapper returns `D_row`
`(M, 2N)`. The wrapper advertises `supports_bf16_canonical_layouts`.

`padded_offsets` values and `b_ptrs` entries are a **device-data contract**: the kernel
reads them on device, and neither `check_support()` nor `execute()` copies them to
the host (a blocking read would serialize the launch stream and is illegal under
CUDA-graph capture). Malformed values (a decreasing or unaligned offset, a last
offset outside `(0, M]`, a null or misaligned pointer) are
undefined behaviour, as for any raw-pointer interface. Set
`CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES=1` (read once at import) to turn on
blocking debug checks of those values at `execute()`; that mode raises
`RuntimeError` when the launch stream is capturing instead of syncing.

For expert `g`, the compact GEMM gradient and scaled forward activation are

$$
R_g = \alpha_g^2 A_g B_g^T, \qquad X_g = \beta_g C_g.
$$

Split `X` into alternating 32-wide gate/input blocks. For dSwiGLU, with
`s = sigmoid(gate)`:

$$
d\mathrm{input} = R\,\mathrm{prob}\,(\mathrm{gate}\,s),
$$

$$
d\mathrm{gate} = R\,\mathrm{prob}\,\mathrm{input}\,s
                  (1 + \mathrm{gate}(1-s)).
$$

For dGeGLU, distinguish raw values, clamped activation values, and inclusive
clamp derivative masks. With the default slope and bounds:

```text
raw_gate = gate(X)
raw_input = input(X)
clamped_gate = min(raw_gate, 7)
clamped_input = clamp(raw_input, -7, 7)
gate_filter = 1 if raw_gate <= 7 else 0
input_filter = 1 if -7 <= raw_input <= 7 else 0
s = sigmoid(1.702 * clamped_gate)
```

With the default `linear_offset=1`, the kernel computes

$$
d\mathrm{gate} = R\,\mathrm{prob}\,
                  (\mathrm{clamped\_input}+\mathrm{linear\_offset})\,s
                  (1 + 1.702\,\mathrm{clamped\_gate}(1-s))\,
                  \mathrm{gate\_filter},
$$

$$
d\mathrm{input} = R\,\mathrm{prob}\,\mathrm{clamped\_gate}\,s\,
                   \mathrm{input\_filter}.
$$

These masks correct the earlier BF16 implementation, which multiplied by
the raw input values inside the clamp interval and therefore did not compute
the derivative of the forward activation. Scalar and packed FP32x2 paths are
checked against independent FP64 autograd, including values on the boundaries.

`dprob` accumulates the row sum of the matching unscaled activation times `R`;
`dbias` is the per-expert row reduction of interleaved `D_row`. The
pointer-array tensor is stream-recorded, while every pointed allocation must
remain alive and unchanged until that stream completes.

Class-API `execute()` requires `workspace=`, a caller-owned, contiguous,
128-byte-aligned device buffer of at least `op.scratch_workspace_bytes()` bytes
(never 0); the API allocates nothing and the wrapper allocates it per call on the
launch stream. See the workspace contract in [grouped_gemm.md](/operations/Matmul/gemm_fusions/grouped_gemm).
The carved scratch byte range must not overlap any live operand. Direct buffer
spans (including packed uint8 FP4 storage and pointer tables) are checked using
host metadata before launch. Disjoint views of one allocation are allowed.
For discrete weights, the caller must also keep the pointed-to weight and scale
allocations disjoint from scratch; execute never reads device pointer tables
back to the host.
`sample_padded_offsets` may be a metadata-only `cudnn.api_base.TensorDesc`.

The wrapper return order is exactly `d_row_tensor`, `d_col_tensor`,
`dprob_tensor`, `dbias_tensor`, `amax_tensor`, `sfd_row_tensor`,
`sfd_col_tensor`. On BF16, `d_col_tensor`, `amax_tensor`, `sfd_row_tensor`, and
`sfd_col_tensor` are `None`; `dbias_tensor` is `None` unless
`generate_dbias=True`. With `generate_d_col=False`, `d_col_tensor` and
`sfd_col_tensor` are `None`.

### Optional recomputed activation for training

For Torch BF16 `C` and `D_row` with `act_func="dgeglu"`, `"dswiglu"` or
`"dsituglu"` (SM100/SM103 only for dSiTU-GLU), the class accepts
`sample_activation` at construction and requires the corresponding
`activation_tensor` on every execution. Both parameters default to `None`.
An undeclared output is rejected at execution. The wrapper accepts the same
caller-allocated `activation_tensor` and appends it as an eighth result only
when supplied; calls without it retain the original seven-result order.

The output is BF16 with shape `(M, N, 1)`, row-contiguous stride
`(N, 1, M*N)` modulo unit dimensions, and a 32-byte-aligned data pointer.
Let `gate` and `up` be the two halves of `beta[expert] * C` in the selected
`glu_layout`. For each expert, the epilogue stores

```text
dgeglu:  activation = BF16(((clamped_gate * sigmoid(geglu_alpha * clamped_gate))
                            * (clamped_input + linear_offset)) * prob)
dswiglu: activation = BF16(((gate * sigmoid(gate)) * up) * prob)
dsituglu: activation = BF16(((situ_beta1 * tanh(gate / situ_beta1) * sigmoid(gate))
                             * (situ_beta2 * tanh(up / situ_beta2))) * prob)
```

dSwiGLU uses no clamp or linear offset, as the SwiGLU forward does. Its
operations run in the order of the BF16 GLU forward with the same
`vector_f32` setting. When `beta * C` equals the forward's FP32 gate and up
values, the dSwiGLU `activation` is bitwise equal to the forward `D`. This
holds, for example, with `beta = 1` and a forward pre-activation that BF16
represents exactly.

The primal does not depend on the down-projection gradient or `alpha`; it
remains defined when either the gradient or probability is zero. It can feed
the down-projection weight-gradient GEMM when the forward activation was
discarded. The epilogue reuses its existing clamp, sigmoid and SiLU
calculation and writes the output directly; it introduces no separate activation kernel.
It writes all addressed padded rows. Capacity after the final expert offset
is unspecified and must not be consumed.

The output must not overlap any input, gradient, metadata, or pointed expert
weight allocation. The API rejects overlapping byte spans of visible tensor
arguments, including views, using host metadata only. With discrete weights,
the caller must also ensure that the allocations behind `b_ptrs` do not
overlap the output. Output storage must remain alive until the launch stream
finishes. This option currently rejects JAX, block-scaled operands, and
non-BF16 `C` or `D_row`; their existing default paths are unchanged. It
accepts both `glu_layout` values; `gate_then_up` keeps its
BF16 GPU limit below.

```python
activation = torch.empty((M, N, 1), device=a.device, dtype=torch.bfloat16)
dprob.zero_()
out = cudnn.ops.grouped_gemm_dglu_backward(
    a, c, None, padded_offsets, alpha, beta, prob, dprob,
    b_tensor=b, act_func="dgeglu", geglu_alpha=1.0,
    glu_clamp_min=-10.0, glu_clamp_max=10.0, linear_offset=0.0,
    round_dgrad_to_input_dtype=True, activation_tensor=activation,
)
assert out["activation_tensor"] is activation
```

## SM90 (Hopper)

On SM90 GPUs `cudnn.ops.grouped_gemm_dglu_backward` runs a Hopper kernel for the
BF16 contract (WGMMA and TMA, accumulator in registers, a C-load warp) with the
same arguments and outputs. `GroupedGemmDgluSm100` and
`grouped_gemm_dglu_wrapper_sm100` require an SM100-class GPU and do not run on SM90. Each
argument the SM90 kernel does not implement raises `ValueError` naming the
parameter:

- `act_func` is `"dswiglu"` or `"dgeglu"`, with `glu_layout="interleaved_32"` or
  `glu_layout="gate_then_up"`; `geglu_alpha`, the clamps, `linear_offset` and
  `round_dgrad_to_input_dtype` behave as on SM100.
- CUDA torch tensors only (no JAX), with BF16 A and B: `sfa_tensor`, `sfb_tensor`,
  `sfb_ptrs`, `norm_const_tensor`, `sf_vec_size`, `sf_fp8_dtype_override`,
  `discrete_col_sfd`, `epilogue_op`, `generate_h=True` and `generate_d_col=False`
  (block-scaled inputs and outputs) are not supported.
- Dense `B` (`b_major="k"` or `"n"`) only; discrete `b_ptrs`,
  `generate_dbias=True` and `activation_tensor` are not supported.
- `C` and `D` are BF16 or FP16; an FP32 `c_tensor` or `d_dtype` is not supported.
- `vector_f32=True` and `use_single_group_runtime_offsets=True` are not supported.
- `dprob` is an atomic per-row sum over N tiles, as on SM100; zero it before each
  call. `deterministic=True` makes it bit-exact with one slot per SM90 N tile (see
  [Deterministic dprob](#deterministic-dprob)).
- SM90 runs the dynamic scheduler (atomic counter) only; `use_dynamic_sched` is
  not read there.
- `mma_tiler_mn=(256, 256)` (the default, an SM100 tile) or `None` selects the SM90
  default tile `(128, 256)`. An explicit SM90 tile is `(128, 128)` or `(128, 256)`.
  `cluster_shape_mn=None` selects `(2, 1)`; an explicit cluster has power-of-two
  sides, at most 8 CTAs, and `128 * cluster_m` dividing 256.
- `padded_offsets` may be int32 or int64; int64 values must fit in int32.
- The SM90 kernel takes `glu_layout` `"interleaved_32"` or `"gate_then_up"` and
  BF16 operands only for `gate_then_up` (`supports_gate_then_up_precisions` on
  the function lists the SM100 precisions).

### Streaming input on SM90

`cudnn.ops.grouped_gemm_dglu_backward` also runs the SM90 kernel as the consumer of a concurrent producer
that writes dY (`a_tensor`) one 256-row M tile at a time (for example an expert-parallel dispatch).
On SM90 it takes `streaming_signal_capacity`, `use_pdl` and
`launch_pdl_dependents_at_entry`; `compact_sfa_sf_warp=True` raises `ValueError`. With `use_pdl`,
`deterministic=True` with a `dprob_tensor` raises `ValueError` and dprob is atomic, as on SM100.
It takes them with the caller-owned `streaming_signal_workspace`
(`streaming_signal_workspace_offsets(streaming_signal_capacity=, num_experts=)["total_bytes"]`
bytes, reset by the caller before every call), on a CTA tile with M 128 and a `(2, 1)`
cluster; see [the streaming signal contract](../moe/streaming_signal_contract.md),
section 4d. The defaults leave the call and its compiled kernel unchanged.

### gate_then_up on SM90

With `glu_layout="gate_then_up"`, the saved C and D hold the gate branch in
columns `[0, N)` and the up branch in `[N, 2N)` (N is the FC2 weight's N); B does
not change. N must be divisible by 128 (`ValueError` otherwise; padding is not
implicit), as on SM100. Both activations, every SM90 dGLU tile and cluster, BF16
or FP16 C/D, the atomic and the deterministic `dprob` are supported.

Only the C loads and D stores move: accumulator column `j` of a tile pairs C and D
columns `j` and `N + j`. In a partial last N tile, the gate blocks past `N` are
moved out of bounds, so their C loads fill zeros (as `interleaved_32` reads past
`2N`) and their D stores are dropped. D equals the `interleaved_32` D bitwise after
the column permutation, and the deterministic `dprob` is bitwise equal, for C
permuted between the two layouts.

## Block-scaled contract

### Gate/up storage order (BF16 and block-scaled)

Set `glu_layout="gate_then_up"` on the Torch wrapper or class when saved C
uses conventional `[gate | up]` channel order. D_row and any D_col, packed
scale factors, or dbias outputs use that same order, so FC1 dgrad/wgrad GEMMs
need no gradient permutation. B is the FC2 weight;
its layout does not change. The default `glu_layout="interleaved_32"`
preserves the existing contract below.

This option requires Torch tensors, BF16 saved C, and N divisible by 128
(SM90: see [gate_then_up on SM90](#gate_then_up-on-sm90)).
On SM100/SM103, it supports `dswiglu`, `dgeglu` (including clamped SwiGLU),
and `dsituglu`. On SM107, `gate_then_up` currently supports `dswiglu` only.
It supports BF16 inputs with BF16 outputs on SM100, SM103 and SM107;
NVFP4 E2M1 inputs with E4M3 block-16 scales and BF16 outputs on SM100, SM103
and SM107; and MXFP8 E4M3 inputs with E8M0 block-32 scales and E4M3 row/column
outputs on SM100, SM103 and SM107. Both packed and
discrete FC2 weights are supported, subject to the existing weight-major
restrictions, as is global/per-expert MXFP8 column-scale storage.
`supports_gate_then_up_precisions` advertises the supported precision names
(`"bf16"`, `"nvfp4"`, `"mxfp8"`). JAX does not acquire canonical branch
support from this option. The existing 256-row token-padding
requirement remains. `supports_glu_layouts` advertises branch-order support;
`supports_canonical_layouts` describes only tensor ranks and strides.
On SM107, NVFP4 also accepts UE5M3 block-16 input scales with
`sf_fp8_dtype_override="e5m3"`, advertised by
`supports_gate_then_up_sf_fp8_dtype_overrides=("e5m3",)`. Scale tensors must
contain UE5M3 bytes in E4M3 carrier storage, not E4M3-encoded values.
On SM107, block-scaled canonical dGLU requires tile N=256 without M512/B-reuse.
The optional block-scaled `h` output still requires `dswiglu` (independent of `glu_layout`).
SM107 also supports `deterministic=True` for block-scaled dprob without dbias,
including `glu_layout="gate_then_up"`; deterministic dbias remains unsupported.

The existing epilogue reads C and stores gradient payloads through nested
TMA views, then maps scale and bias stores to their canonical addresses.
No global intermediate repacking pass is inserted. Forward and backward
must use the same `glu_layout` value. The option does not change the existing
deterministic-dprob or atomic-dbias reduction guarantees.

The remaining block-scaled examples use the default interleaved layout unless
they explicitly select `gate_then_up`.

The block-scaled backend performs:
1. **Block-scaled grouped GEMM**: Low-precision GEMM (FP4, FP8) with per-block scale factors across multiple expert groups
2. **dGLU backward epilogue**: Fused backward computation using the forward `C` tensor (input/gate interleaved)
3. **Optional quantized output**: Produces row and column scale factors for downstream quantization

### Shapes

#### Canonical layouts

The block-scaled wrapper and API class also accept contiguous A `(M, K)`, C `(M, 2N)`,
prob and dprob `(M,)`, dense B `(L, N, K)` (or N-major `(L, K, N)` with `b_major="n"`,
FP8 only), and scale buffers of any rank whose bytes are already MMA-packed. With 2-D A,
the wrapper returns D_row/D_col `(M, 2N)` and contiguous physical SFD buffers. Legacy
layouts are unchanged. The wrapper advertises `supports_canonical_layouts`.

### Equations

For dSiTU-GLU, define

$$
T_g=\beta_1\tanh(G/\beta_1)\sigma(G),\qquad
T_u=\beta_2\tanh(U/\beta_2).
$$

The fused backward computes

$$
\frac{\partial T_g}{\partial G}=
(1-\tanh^2(G/\beta_1))\sigma(G)+
\beta_1\tanh(G/\beta_1)\sigma(G)(1-\sigma(G)),
$$

$$
\frac{\partial T_u}{\partial U}=1-\tanh^2(U/\beta_2),
$$

and returns `ref * prob * T_u * dT_g/dG` and
`ref * prob * T_g * dT_u/dU`. `dprob` accumulates the reduction of
`ref * T_g * T_u` across the output columns in 32-column chunks, producing
shape `(valid_m, 1, 1)`.
Both `situ_beta1` and `situ_beta2` are compile-time specialization values on
the BF16 and block-scaled backends and belong to the dGLU compiled-kernel cache
key. Forward GLU (both precisions) passes `situ_beta2` at runtime. The per-expert
`beta_tensor` that scales saved C remains a runtime operand.

- **Inputs**
  - `A`: contiguous activation tensor across all groups, shape `(valid_m, K, 1)`
  - `B` (dense): weight tensor across all groups, shape `(N, K, L)`
  - `B` (discrete): per-expert weight pointers, `b_ptrs` shape `(num_experts,)` of int64
  - `C`: forward intermediate tensor with interleaved input/gate blocks, shape `(valid_m, 2N, 1)`
  - `SFA`: scale factor tensor for A, shape `(32, 4, ceil(valid_m/128), 4, ceil(ceil(K/sf_vec_size)/4), 1)`
  - `SFB` (dense): scale factor tensor for B, shape `(32, 4, ceil(N/128), 4, ceil(ceil(K/sf_vec_size)/4), L)`
  - `SFB` (discrete): per-expert SFB pointers, `sfb_ptrs` shape `(num_experts,)` of int64
  - `padded_offsets`: cumulative sum of aligned group M sizes, shape `(L,)`. `valid_m = padded_offsets[-1]`
  - `alpha`: per-group scaling factors for GEMM, shape `(L,)`
  - `beta`: per-group scaling factors for `C` in dSwiGLU and dSiTU-GLU, shape `(L,)`; block-scaled dGeGLU consumes the saved `C` directly and ignores `beta`
  - `prob`: per-row gating probabilities, shape `(valid_m, 1, 1)`
  - `norm_const`: normalization constant for FP8 quantization, shape `(1,)`
- **Outputs**
  - `D_row`: row-quantized dGLU output, shape `(valid_m, 2N, 1)`
  - `D_col`: column-quantized dGLU output, shape `(valid_m, 2N, 1)`
  - `dprob`: gradient of `prob`, shape `(valid_m, 1, 1)`. Must be zero-initialized.
  - `dbias` (optional): per-expert bias gradient tensor, shape `(L, 2N, 1)`
  - `SFD_row`: row scale factors (when `d_dtype` is FP8), shape `(32, 4, ceil(valid_m/128), 4, ceil(ceil((2N)/sf_vec_size)/4), 1)`
  - `SFD_col`: column scale factors (when `d_dtype` is FP8), shape `(32, 4, ceil((2N)/128), 4, ceil(ceil(valid_m/sf_vec_size)/4), 1)`
  - `amax`: per-group amax (when `d_dtype` is bf16/float16), shape `(L, 2, 1)`

**Step 1: Block-scaled grouped GEMM** (per group `g` with rows `m` in `[padded_offsets[g-1], padded_offsets[g])`):

$$
\text{ref}[m, n] = \alpha_g^2 \sum_{k} \text{dequantize}(A[m, k], \text{SFA}) \cdot \text{dequantize}(B[n, k, g], \text{SFB})
$$

**Step 2: dGLU backward epilogue** (performed with 32-column interleaving along `2N`):

- Deinterleave `C` into alternating 32-column gate and up blocks. dSwiGLU
  applies `beta_g` to `C`; dGeGLU uses the saved forward values directly.

For **dSwiGLU** (`act_func="dswiglu"`):
- `swish = gate * sigmoid(gate)`
- `dprob += sum(swish * input * ref)` over 32-column chunks
- `ab = ref * prob * swish`
- `dswiglu = ref * prob * input * sigmoid(gate) * (1 + gate * (1 - sigmoid(gate)))`
- Interleave `[ab, dswiglu]` back into `D_row`/`D_col` with 32-column blocks.

For **dGeGLU** (`act_func="dgeglu"`), let `gate` and `up` be the original
saved `C` values and `ref` the GEMM result from Step 1:

```python
gate_clamped = min(gate, glu_clamp_max)
up_clamped = clamp(up, glu_clamp_min, glu_clamp_max)
s = sigmoid(geglu_alpha * gate_clamped)
gate_mask = gate <= glu_clamp_max
up_mask = (glu_clamp_min <= up) & (up <= glu_clamp_max)
dgate = ref * prob * (up_clamped + linear_offset) * s
dgate *= (1 + geglu_alpha * gate_clamped * (1 - s)) * gate_mask
dup = ref * prob * gate_clamped * s * up_mask
dprob += sum(ref * gate_clamped * s * (up_clamped + linear_offset), axis=columns)
```

The gate has only an upper clamp; the up branch has both bounds. Clamp masks
use the original values before clamping, and gradients are retained at equality
with either bound. The offset is added after clamping the up branch. The
probability gradient does not include a factor of `prob`, so it can be nonzero
when the routing probability is zero. `[dgate, dup]` is stored in alternating
32-column blocks.

The upstream `ref` includes `alpha_tensor[g] ** 2` on both architectures; this
per-group GEMM scale is separate from `geglu_alpha`. dGeGLU reads `C` in its
stored precision, so a BF16 saved intermediate is the input to this derivative,
not the original FP32 forward accumulator. `C` is not modified.

The defaults are `geglu_alpha=1.702`, `glu_clamp_max=7.0`,
`glu_clamp_min=-7.0`, and `linear_offset=1.0`. For DeepSeek V4 clamped SwiGLU,
use `act_func="dgeglu"`, `geglu_alpha=1.0`, `linear_offset=0.0`,
`glu_clamp_max=L`, and `glu_clamp_min=-L`, matching the forward configuration
(`L=10` for the Flash recipe).

Set these parameters when constructing `GroupedGemmDgluSm100` or calling
`grouped_gemm_dglu_wrapper_sm100`. The backward API specializes the activation
configuration; changing it selects another compiled-kernel cache entry, while
repeating a configuration reuses that entry. It does not expose the forward
API's per-execution activation controls. With BF16 `C`, the packed derivative
represents clamp bounds in BF16; limits such as `7` and `10` are exact, while
nonrepresentable limits can differ from the scalar FP32 clamp path.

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
  Dequantize → Grouped GEMM (per group ranges) → ref
                    |
                    | × alpha[group_idx]^2
                    v
               ref (valid_m×N×1)
                    |
 C (valid_m×2N×1) --> activation-specific preparation and 32-col split
                    |                    |
                    |                swish, sigmoid
                    |                    |
                    +--> dprob (sum over blocks)
                    |
                    +--> dgate, dup → interleave → D (valid_m×2N×1)
                                      |
                         +-----------+-----------+
                         |                       |
                         v                       v
                    Row Quantize            Col Quantize
                         |                       |
                         v                       v
                    D_row, SFD_row         D_col, SFD_col
```

### Optional h output (MXFP8 dGLU)

The dGLU epilogue recomputes the forward activation from the saved C to
form D. On request it also writes that activation, column-quantized for the
FC2 weight gradient, which removes a separate requantization pass before
that GEMM:

```text
h = prob * activation(gate, up)
h = activation(gate, up)          # prob omitted
```

- `h`: FP8 codes in D's dtype (E4M3 for MXFP8), shape `(valid_m, N, 1)`
  (or `(valid_m, N)` with canonical layouts), N-major, with a 32-byte aligned
  data pointer. Each 32-row block of a column is scaled by one E8M0 scale.
- `sfh_col`: the column scales, a contiguous 1-D E8M0 buffer of
  `valid_m * N / 32` bytes, per expert in the block-scaled MMA scale-factor
  layout of an `N x rows` operand (the layout the FC2 weight gradient reads).
  For an expert covering rows `s .. s + n` (`n` a multiple of 128, which the
  256-row padding guarantees), the scale of expert-local row `r` and column
  `c` is at byte
  `N*s/32 + (c//128)*4*n + (r//128)*512 + (c%32)*16 + ((c//32)%4)*4 + (r//32)%4`.

The activation uses the selected parameters, including GeGLU clamping and
SiTU scales. Multiplication by the optional routing probability occurs
in FP32 before column quantization and independently of the dprob reduction.
SM100/SM103 support all three activations. SM107 requires dSwiGLU.
All paths require FP8 A/B with E8M0
scales and an FP8 D with E8M0 scales (MXFP8), and N divisible by 128;
anything else raises `ValueError`. h does not depend on `glu_layout`. D_row,
D_col and both SFD planes are byte-equal with and without h. With
deterministic dprob, dprob agrees with the run without h to FP32 rounding.

- Class API: pass `sample_h` and `sample_sfh_col` (both or neither) at
  construction and the matching `h_tensor` and `sfh_col_tensor` at every
  `execute()`. Without them the compiled kernel and its cache key are
  unchanged.
- Wrapper: `generate_h=True` allocates both and returns them as
  `h_tensor` and `sfh_col_tensor` after the seven default results.
  The default `generate_h=False` returns the original seven results.

```python
outputs = cudnn.ops.grouped_gemm_dglu_backward(
    a_tensor=a, c_tensor=c, sfa_tensor=sfa, padded_offsets=padded_offsets,
    alpha_tensor=alpha, beta_tensor=beta, prob_tensor=prob, dprob_tensor=dprob,
    b_tensor=b, sfb_tensor=sfb, norm_const_tensor=norm_const,
    d_dtype=torch.float8_e4m3fn, sf_vec_size=32, act_func="dswiglu",
    generate_h=True,
)
h, sfh_col = outputs["h_tensor"], outputs["sfh_col_tensor"]
```

### Optional column-quantized D (MXFP8)

The MXFP8 dGLU kernels (SM100/SM103 and SM107) take `d_col=None` and
`sfd_col_tensor=None`: D_col and SFD_col are not written, and the other outputs
are unchanged. Giving only one of the two raises `ValueError`.

- Class API: pass `sample_d_col=None` and `sample_sfd_col=None` at
  construction and `d_col_tensor=None`, `sfd_col_tensor=None` at every
  `execute()`. Other configurations raise `ValueError`.
- `cudnn.ops.grouped_gemm_dglu_backward` and the wrapper: `generate_d_col=False`
  returns `d_col_tensor` and `sfd_col_tensor` as None. The default
  `generate_d_col=True` writes both.

`cudnn.gemm.cutedsl.grouped.DGLU_OPTIONAL_SFD_COL` is `True` where the kernels
support this; read it with `getattr(module, "DGLU_OPTIONAL_SFD_COL", False)`.

---

## API usage

### BF16

The class API and `grouped_gemm_dglu_wrapper_sm100` accept the optional
`round_dgrad_to_input_dtype=False` compile-time flag. With `True`, the FP32
GEMM accumulator, after the existing `alpha[group]**2` scaling, is rounded to
A's BF16 dtype and converted back to FP32 before activation derivatives and
`dprob` reduction. This preserves a materialized BF16 down-projection input
gradient boundary in training. Both scalar and packed dSwiGLU, dGeGLU and
dSiTU-GLU paths support it with dense or discrete weights. The default retains
FP32 accumulator precision; `C`, output casts and accumulator reset requirements
are unchanged.
The block-scaled paths reject `True`. The jitted JAX entry point currently
retains the default and does not expose this flag.

#### High-level wrapper

```python
import cudnn
import torch

dprob.zero_()
out = cudnn.ops.grouped_gemm_dglu_backward(
    a_tensor=a,
    c_tensor=c,
    sfa_tensor=None,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    beta_tensor=beta,
    prob_tensor=prob,
    dprob_tensor=dprob,
    b_tensor=b,
    sfb_tensor=None,
    act_func="dswiglu",
    generate_dbias=True,
    use_dynamic_sched=True,
)
d_row, d_col, dprob, dbias, amax, sfd_row, sfd_col = out

# Discrete mode replaces the dense weight arguments.
out = cudnn.ops.grouped_gemm_dglu_backward(
    a_tensor=a, c_tensor=c, sfa_tensor=None,
    padded_offsets=padded_offsets, alpha_tensor=alpha, beta_tensor=beta,
    prob_tensor=prob, dprob_tensor=dprob,
    b_ptrs=b_ptrs, sfb_ptrs=None, n=N, b_dtype=torch.bfloat16,
    act_func="dgeglu",
)
```

#### Class API

```python
op = cudnn.GroupedGemmDgluSm100(
    sample_a=a, sample_c=c, sample_d_row=d_row, sample_d_col=None,
    sample_sfa=None, sample_padded_offsets=padded_offsets,
    sample_alpha=alpha, sample_beta=beta, sample_prob=prob,
    sample_dprob=dprob, sample_dbias=dbias,
    sample_b=b, sample_sfb=None, act_func="dswiglu",
)
assert op.check_support()
op.compile()
workspace = torch.empty(op.scratch_workspace_bytes(), dtype=torch.uint8, device=a.device)
dprob.zero_()
dbias.zero_()
op.execute(
    a_tensor=a, c_tensor=c, d_row_tensor=d_row, d_col_tensor=None,
    sfa_tensor=None, padded_offsets=padded_offsets, alpha_tensor=alpha,
    beta_tensor=beta, prob_tensor=prob, dprob_tensor=dprob,
    dbias_tensor=dbias, b_tensor=b, sfb_tensor=None,
    workspace=workspace,
)
```

`use_dynamic_sched=False` selects static scheduling; `True` caches a dynamic-M
callable for compatible shapes. Cache keys retain compile-sensitive layouts,
dtypes, activation, dbias policy, scheduler, tiles/clusters, features, and
overlap margin.

### Block-scaled

#### High-level wrapper

**Dense mode:**

```python
import cudnn
from cuda.bindings import driver as cuda

stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

outputs = cudnn.ops.grouped_gemm_dglu_backward(
    a_tensor=a,
    c_tensor=c,
    sfa_tensor=sfa,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    beta_tensor=beta,
    prob_tensor=prob,
    dprob_tensor=dprob,
    generate_dbias=True,
    # Dense mode weights:
    b_tensor=b,
    sfb_tensor=sfb,
    # Common:
    norm_const_tensor=norm_const,
    acc_dtype=torch.float32,
    d_dtype=torch.bfloat16,
    cd_major="n",
    mma_tiler_mn=(256, 256),
    cluster_shape_mn=(2, 1),
    sf_vec_size=32,
    act_func="dswiglu",
    epilogue_op=None,
    current_stream=stream,
)

# dictionary access:
d_row = outputs["d_row_tensor"]
d_col = outputs["d_col_tensor"]
dprob = outputs["dprob_tensor"]
dbias = outputs["dbias_tensor"]
amax = outputs["amax_tensor"]
sfd_row = outputs["sfd_row_tensor"]
sfd_col = outputs["sfd_col_tensor"]

# or tuple unpacking:
d_row, d_col, dprob, dbias, amax, sfd_row, sfd_col = outputs
```

**Discrete mode:**

```python
outputs = cudnn.ops.grouped_gemm_dglu_backward(
    a_tensor=a,
    c_tensor=c,
    sfa_tensor=sfa,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    beta_tensor=beta,
    prob_tensor=prob,
    dprob_tensor=dprob,
    # Discrete mode weights:
    b_ptrs=b_ptrs,
    sfb_ptrs=sfb_ptrs,
    n=n_dim,
    b_dtype=torch.uint8,
    b_major="k",
    # Common:
    act_func="dgeglu",
    current_stream=stream,
)
```

#### Class API

**Dense mode:**

```python
from cudnn import GroupedGemmDgluSm100
from cuda.bindings import driver as cuda

stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

api = GroupedGemmDgluSm100(
    sample_a=a,
    sample_c=c,
    sample_d_row=d_row,
    sample_d_col=d_col,
    sample_sfa=sfa,
    sample_padded_offsets=padded_offsets,
    sample_alpha=alpha,
    sample_beta=beta,
    sample_prob=prob,
    sample_dprob=dprob,
    sample_dbias=dbias,
    # Dense mode:
    sample_b=b,
    sample_sfb=sfb,
    # Optional quantization outputs
    sample_sfd_row=sfd_row,
    sample_sfd_col=sfd_col,
    sample_amax=amax,
    sample_norm_const=norm_const,
    # Configuration
    acc_dtype=torch.float32,
    mma_tiler_mn=(256, 256),
    act_func="dswiglu",
    epilogue_op=None,
)
assert api.check_support()
api.compile()
workspace = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device=a.device)
api.execute(
    a_tensor=a, c_tensor=c, d_row_tensor=d_row, d_col_tensor=d_col,
    sfa_tensor=sfa, padded_offsets=padded_offsets, alpha_tensor=alpha,
    beta_tensor=beta, prob_tensor=prob, dprob_tensor=dprob, dbias_tensor=dbias,
    b_tensor=b, sfb_tensor=sfb,
    sfd_row_tensor=sfd_row, sfd_col_tensor=sfd_col,
    amax_tensor=amax, norm_const_tensor=norm_const,
    current_stream=stream,
    workspace=workspace,
)
```

In the class API, dbias generation is specialized at compile time: if `sample_dbias` is omitted, `dbias_tensor` must also be omitted at `execute()`.

**Discrete mode:**

```python
api = GroupedGemmDgluSm100(
    sample_a=a,
    sample_c=c,
    sample_d_row=d_row,
    sample_d_col=d_col,
    sample_sfa=sfa,
    sample_padded_offsets=padded_offsets,
    sample_alpha=alpha,
    sample_beta=beta,
    sample_prob=prob,
    sample_dprob=dprob,
    # Discrete mode:
    num_experts=num_experts,
    b_shape=(n, k),
    b_dtype=torch.uint8,
    # Configuration
    act_func="dgeglu",
    b_major="k",
    epilogue_op="relu",
)
assert api.check_support()
api.compile()
workspace = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device=a.device)
api.execute(
    a_tensor=a, c_tensor=c, d_row_tensor=d_row, d_col_tensor=d_col,
    sfa_tensor=sfa, padded_offsets=padded_offsets, alpha_tensor=alpha,
    beta_tensor=beta, prob_tensor=prob, dprob_tensor=dprob,
    b_ptrs=b_ptrs, sfb_ptrs=sfb_ptrs,
    current_stream=stream,
    workspace=workspace,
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
  - Stride: K-major or N-major. Must be K-major for FP4.
  - Dtype: Must match A

- **Input B pointers** (discrete mode): `b_ptrs`
  - Shape: `(num_experts,)` -- 1-D int64 device tensor of per-expert B data pointers

- **Input tensor C**: `c_tensor` / `sample_c`
  - Shape: `(valid_m, 2N, 1)` -- forward activation with interleaved input/gate
  - Stride: `(2N, 1, valid_m·2N)` -- **must be N-major**
  - Dtype: `{float32, float16, bfloat16, float8_e4m3fn, float8_e5m2}`

- **Output tensor D_row**: `d_row_tensor` / `sample_d_row`
  - Shape: `(valid_m, 2N, 1)`
  - Stride: `(2N, 1, valid_m·2N)` -- **must be N-major**
  - Dtype (`d_dtype`): `{bfloat16, float32}` for FP4; `{float8_e4m3fn, float8_e5m2}` for FP8

- **Output tensor D_col**: `d_col_tensor` / `sample_d_col`
  - Shape: `(valid_m, 2N, 1)` -- must match D_row dtype and stride

- **Input tensor prob**: `prob_tensor` / `sample_prob`
  - Shape: `(valid_m, 1, 1)`, dtype: `float32`

- **Output tensor dprob**: `dprob_tensor` / `sample_dprob`
  - Shape: `(valid_m, 1, 1)`, dtype: `float32`
  - Must be zero-initialized

- **Scaling tensors**: `alpha` shape `(L,)`, `beta` shape `(L,)`, `amax` shape `(L, 2, 1)`, `norm_const` shape `(1,)`

- **Optional output h**: `h_tensor` / `sample_h`, with its column scales `sfh_col_tensor` / `sample_sfh_col`
  - h: shape `(valid_m, N, 1)`, stride `(N, 1, valid_m·N)`, dtype must match D_row
  - sfh_col: shape `(valid_m·N/32,)`, contiguous, dtype `float8_e8m0fnu`
  - See [Optional h output](#optional-h-output-mxfp8-dglu)

### Common Parameters

- `acc_dtype`: Must be `torch.float32`
- `mma_tiler_mn`: Kernel tile size. Default: `(256, 256)`
  - `TILE_M ∈ {128, 256}`
  - `TILE_N = 256`
- `cluster_shape_mn`: Thread Block cluster shape. Default: `(2, 1)` when `TILE_M=256`, `(1, 1)` otherwise
- `sf_vec_size`: Scale factor vector size. `{16, 32}`. Default: `16`
- `vector_f32`: Enable packed f32 operations for dSwiGLU and dGeGLU. Default:
  `False`. K3-default dSiTU-GLU (`situ_beta1=4.0`) always uses its packed FP32x2
  specialization; non-default dSiTU-GLU uses scalar FP32.
- `m_aligned`: Must be `256`. Default: `256`
- `discrete_col_sfd`: Generate discrete col-major scale factors. Default: `False`
- `act_func`: Backward activation function. `"dswiglu"` (default), `"dgeglu"`, or `"dsituglu"` (Torch BF16 and block-scaled on SM100/SM103)
- `linear_offset`: Offset added to the clamped dGeGLU up branch. Default: `1.0` for dGeGLU
- `geglu_alpha`: dGeGLU sigmoid input scale. Default: `1.702`
- `glu_clamp_max`: dGeGLU upper bound for gate and up. Default: `7.0`
- `glu_clamp_min`: dGeGLU lower bound for up only. Default: `-7.0`
- These activation parameters must match forward; on block-scaled Blackwell and Rubin, they specialize the backward cache. BF16 accepts finite positive `geglu_alpha` and finite ordered `glu_clamp_min < glu_clamp_max`.
- `situ_beta1`: Positive finite gate tanh scale for dSiTU-GLU. Default: `4.0`
- `situ_beta2`: Positive finite up-branch tanh scale for dSiTU-GLU. Default: `25.0`
- `b_major` (discrete only): B tensor major dimension. `"k"` (default) or `"n"`. Must be `"k"` for FP4.
- `epilogue_op`: Optional post-processing. `None` (default), `"identity"`, `"relu"`, or `"srelu"`

### Wrapper-specific Parameters

- `d_dtype`: Output D tensor data type. Default: `torch.bfloat16`
- `cd_major`: Must be `"n"`. Default: `"n"`
- `n` (discrete only): B weight N dimension
- `b_dtype` (discrete only): B weight data type
- `deterministic`: Makes `dprob` bit-exact run to run — see [Deterministic dprob](#deterministic-dprob).
  Default: `False`
- `generate_h`: Also return the column-quantized activation h and its scales — see
  [Optional h output](#optional-h-output-mxfp8-dglu). Default: `False`
- `generate_d_col`: Write the column-quantized D and its scales; `False` returns them as None — see
  [Optional column-quantized D](#optional-column-quantized-d-mxfp8). Default: `True`

### Deterministic dprob

By default the N-tiles combine their `dprob[token]` partials with an fp32 atomic, so `dprob` can
differ in the last bits between identical runs. With `deterministic=True` each `(token, N-tile)`
partial goes to its own fp32 slot, and the slots are summed in a fixed order into `dprob` on the
launch stream; `use_dynamic_sched` stays supported and the other outputs are unchanged.

Cost per call: a zeroed `valid_m x ceil(N / 256)` fp32 workspace (default tile and cluster) and a
two-op reduction. The block-scaled and BF16 kernels support it with dSwiGLU and dGeGLU
on SM100/SM103 and SM107, and with dSiTU-GLU on SM100/SM103 only. Both `glu_layout`
values are supported on SM100/SM103 (`gate_then_up` on SM107 currently supports dSwiGLU
only) with dense or discrete weights, Torch tensors and no dbias;
other configurations raise when the flag is set. The SM90 BF16 kernel (`cudnn.ops.grouped_gemm_dglu_backward` on SM90) is supported with
the same limits as its other SM90 options; its workspace is `valid_m x ceil(N / tile_n)` with tile N
128 or 256, rounded up to whole clusters along N. The BF16 kernels sum a tile's subtiles
in a fixed order already, so only the slots change. On SM100, at the DeepSeek-V3, Qwen3.5-397B and
Qwen3-2.4T FC2 shapes (EP4 and EP8, 8192 tokens), the flag adds 8-10 us (0.4-1.6%) of GPU time and
10-19 us (0.6-2.0%) back to back.

### Streaming input (SM100 and SM107)

The wrapper can run as the consumer of a concurrent backward dispatch that writes dY (`a_tensor`) and, for MXFP8, its
scales while the GEMM already runs. Keywords, appended at the end of the signature (defaults leave the call and its
compiled kernel unchanged):

- `streaming_signal_capacity=None`: the producer releases dY one 256-row M tile at a time through `signal[]` in
  `streaming_signal_workspace`.
- `streaming_signal_workspace=None`: the caller-owned contiguous CUDA uint8 workspace, 128-byte aligned, of at least
  `streaming_signal_workspace_offsets(streaming_signal_capacity=, num_experts=)["total_bytes"]` bytes
  (`cudnn.gemm.cutedsl.grouped.moe_kernel_helpers`). Reset it before every call with
  `reset_streaming_signal_workspace(workspace, streaming_signal_capacity=, num_experts=)`; the wrapper never allocates or
  resets it, and a missing, wrong or unexpected workspace raises `ValueError`.
- `use_pdl=False`: launch the GEMM as the programmatic dependent of the kernel before it on the stream. The wrapper then
  enqueues nothing ahead of the GEMM: no amax is allocated, and `generate_dbias` and `deterministic=True` with a
  `dprob_tensor` raise `ValueError` (their zero fills would run right before the GEMM). dprob is accumulated with
  atomics into the caller's zeroed `dprob_tensor`.
- `launch_pdl_dependents_at_entry=False`: let the GEMM's own dependent launch at its entry.
- `compact_sfa_sf_warp=False` (MXFP8 only): take `sfa_tensor` as compact E8M0 rows `[M, K / 32]` (`K % 512 == 0`).

They apply to the SM100 BF16 and MXFP8 kernels and the SM107 (Rubin) block-scaled kernel with dense weights and
`use_dynamic_sched=True`, join the compile-cache and memo keys, and raise `NotImplementedError` with JAX arrays. Without
`use_pdl`, `deterministic=True` keeps dprob bitwise independent of the producer's release order. They combine with
`generate_d_col=False`, which leaves out the column-quantized D and its scales as without them. The contract is in the
[streaming signal contract](../moe/streaming_signal_contract.md) (sections 1, 4a and 4c). Tests:
`test/python/gemm/cutedsl/test_grouped_gemm_blockscaled_streaming_signal.py` and
`test_grouped_gemm_blockscaled_streaming_signal_determinism.py`.

### Wrapper Return Values

Returns a `TupleDict` (dictionary + tuple unpacking):
- `d_row_tensor`: Row-quantized dGLU output
- `d_col_tensor`: Column-quantized dGLU output (None with `generate_d_col=False`)
- `dprob_tensor`: Gradient of prob
- `amax_tensor`: Per-group amax (when `d_dtype` is bf16/fp16)
- `sfd_row_tensor`: Row scale factors (when SFD enabled)
- `sfd_col_tensor`: Column scale factors (when SFD enabled; None with `generate_d_col=False`)
- `h_tensor`, `sfh_col_tensor`: The activation h and its column scales (only with `generate_h=True`)

---

## Support Surface and Constraints

### Layouts and Strides

- `A` must be **K-major**
- `B` must be **K-major** (dense; canonical `(L, K, N)` with `b_major="n"` is also accepted) or K/N-major (discrete). Must be K-major for FP4.
- `C`, `D_row`, `D_col` must be **N-major**
- All tensors must be **16-byte aligned** along the contiguous dimension

### Data Types

| Format | ab_dtype | sf_dtype | sf_vec_size | d_dtype |
|--------|----------|----------|-------------|---------|
| **MXFP8** | `float8_e4m3fn` or `float8_e5m2` | `{float8_e8m0fnu, float8_e4m3fn}` | 32 | `{float8_e4m3fn, float8_e5m2}` |
| **NVF4** | `float4_e2m1fn_x2` or `uint8` | \{`float8_e4m3fn`, `float8_e8m0fnu`\} | \{16, 32\} | `{bfloat16, float32}` |

### Additional Type Constraints

- `A` and `B` must have the same dtype
- Scale factor tensors must have the same dtype
- `D_row` and `D_col` must have the same dtype
- `dbias` must be `bfloat16`
- `sf_dtype=float8_e4m3fn` is incompatible with `sf_vec_size=32`
- FP8 `c_dtype` with `vector_f32=True` is not supported
- FP4 `ab_dtype` only supports `d_dtype` in `{bfloat16, float32}`
- For non-dbias paths, FP4 `ab_dtype` with `sf_vec_size=16` and `d_dtype=float32` is not supported
- FP8 `ab_dtype` only supports `d_dtype` in `{float8_e4m3fn, float8_e5m2}`

### Shapes and Divisibility

- `N` must be divisible by 32 (32-column blocks for input/gate interleaving)
- Expert count must be `<= 1024`
- Each group's M dimension is aligned to `m_aligned` (256)
- In the class API, `dbias` is compiled in only when `sample_dbias` is provided; passing a runtime `dbias_tensor` without `sample_dbias` raises `ValueError`
- `use_single_group_runtime_offsets=True` is supported only by the block-scaled
  kernel with exactly one expert. In this mode the kernel derives
  `padded_offsets[0]` from runtime `A.shape[0]` and does not load its value from
  device memory; the argument must still be an int32 tensor with shape `(1,)`.

### Environment

- Requires CUDA with **SM100/SM103** (Blackwell), or **SM107** (Rubin) for the block-scaled backend
- Rubin MXFP8 uses matching FP8 A/B operands, E8M0 scale factors, and `sf_vec_size=32`; the dGLU API requires FP8 D outputs with row/column scale factors for these inputs

---

## Usage Examples

For usage examples, see test cases in `test/python/gemm/cutedsl/test_grouped_gemm_dglu.py` (dense mode, unified API) and `test/python/gemm/cutedsl/test_discrete_grouped_gemm_dswiglu.py` (discrete mode).
Rubin MXFP8 activation-parameter coverage is in
`test/python/gemm/cutedsl/test_grouped_gemm_dglu.py`
(`test_rubin_mxfp8_clamped_dgeglu_*`).

The eager JAX wrapper allocates its internal scratch with the CUDA stream-ordered
allocator and enqueues its release after the consumer on the same stream. This
covers overlapping wrapper calls without storing mutable scratch on a cached
plan. Input, pointer-table, weight, and output ownership still follows the eager
JAX synchronization contract above. Direct API callers must pass a CUDA workspace
on the same device as the operands and keep it alive through completion.
