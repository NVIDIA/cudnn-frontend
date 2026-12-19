# Grouped GEMM (SM100 and SM90 BF16)

**This is an experimental API and subject to change.** `cudnn.ops.grouped_gemm_forward`
runs on SM90 (Hopper) and on SM100-class GPUs with tcgen05 (compute capability 10.0 and
up, except 12.x); on SM90 it covers the subset in [SM90 (Hopper)](#sm90-hopper).
`GroupedGemmSm100` and `grouped_gemm_wrapper_sm100` require an NVIDIA SM100-class GPU
with tcgen05. The CuTe DSL dependencies ship with the package:

```bash
pip install nvidia-cudnn-frontend
```

`GroupedGemmSm100` and `grouped_gemm_wrapper_sm100` implement the neutral,
unfused BF16 MoE grouped GEMM. They support dense stacked expert weights or a
device pointer per expert, optional bias, optional materialization of the
intermediate `C`, and static or dynamic tile scheduling.

## Operation

Let `padded_offsets[g]` be the exclusive end of expert `g`'s contiguous row
range and let `begin_g` be zero for the first expert or
`padded_offsets[g - 1]` otherwise. For rows in `[begin_g, padded_offsets[g])`:

```text
G_g = alpha[g] * A_g @ B_g.T
C_g = G_g + prob_g * bias[:, g]     # when bias is present
D_g = C_g
```

Without bias, `C_g = G_g` and `D_g = prob_g * G_g`. Accumulation is FP32;
`C` and `D` may independently use BF16, FP16, or FP32.

## Tensors and layouts

For total padded rows `M`, inner dimension `K`, output dimension `N`, and `L`
experts:

| Tensor | Shape | Required stride / dtype |
| --- | --- | --- |
| `A` | `(M, K, 1)` | `(K, 1, M*K)`, BF16 |
| dense `B` | `(N, K, L)` | `(K, 1, N*K)`, BF16 |
| discrete `b_ptrs` | `(L,)` | contiguous CUDA int64 pointers to `(N, K)` BF16 matrices |
| `padded_offsets` | `(L,)` | `(1,)`, CUDA int32 or int64 cumulative ends (values fit in int32) |
| `alpha` | `(L,)` | `(1,)`, CUDA FP32 |
| `prob` | `(M, 1, 1)` | `(1, 1, 1)`, CUDA FP32 |
| optional `bias` | `(N, L)` | `(1, N)`, BF16/FP16/FP32 |
| `C`, `D` | `(M, N, 1)` | `(N, 1, M*N)`, BF16/FP16/FP32 |

`cudnn.gemm.cutedsl.grouped.INT64_OFFSETS` is `True` where the grouped GEMM class APIs and
wrapper functions take int64 `padded_offsets` as well as int32 with torch tensors; read it with
`getattr(module, "INT64_OFFSETS", False)`. It does not cover JAX arrays: through the
`*_jax_sm100` and `*_jax_forward` entry points or a wrapper function, they take int32 offsets
only, so JAX callers keep casting, e.g. `padded_offsets.astype(jnp.int32)`.
The kernels read int64 offsets as int32, so every value must fit in int32. Valid offsets
do (they lie in `(0, M]`); the host does not read them to check, as that would sync.
`CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES=1` turns on the blocking debug check of
the values. The wrapper functions compile one kernel per offsets dtype.

`M` and every cumulative offset must be 256-aligned. Dense weights are
K-major. Discrete mode accepts `b_major="k"` (physical stride `(K,1)`)
or `b_major="n"` (physical stride `(1,N)`), with `n=N` and
`b_dtype=torch.bfloat16`. N-major reads an original contiguous `(K,N)`
allocation as the logical `(N,K)` matrix, avoiding a separate weight
transpose for input gradients. Layout participates in wrapper/plan cache keys.

Torch callers may instead pass the canonical layouts: contiguous `A` `(M, K)`,
`prob` `(M,)`, and dense `B` `(L, N, K)`, or the N-major `(L, K, N)` buffer with
`b_major="n"`. With 2-D `A`, `C` and `D` are `(M, N)`, including a caller-provided
`d_tensor`. The wrapper advertises `supports_bf16_canonical_layouts`.

`padded_offsets` values and `b_ptrs` entries are a **device-data contract**: the kernel
reads them on device and `execute()` does not copy them to the host. Set
`CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES=1` (read once at import) to turn on
blocking debug checks of those values at `execute()`.

The pointer-array tensor must be contiguous, non-null, eight-byte aligned, and
on the same device as `A`; each target pointer must satisfy the kernel's
alignment contract. The API records the pointer-array tensor on the launch
stream. The caller must keep every pointed-to expert allocation alive and must
not modify or free it until that stream completes.

## Using JAX arrays

The tensor parameters are type-erased: torch tensors and JAX arrays are both accepted (torch is imported only when torch tensors are passed, jax only when JAX arrays are passed). Because JAX arrays are always row-major, the JAX contract is narrower than torch's:

- **Discrete weight mode only** (`b_ptrs`): dense mode's `b_tensor` uses an expert-outermost strided layout with no row-major equivalent, and `bias_tensor`'s `(n, experts)` column-major layout is likewise not expressible — both raise clear errors for JAX inputs. Each per-expert weight is a plain k-major `(n, k)` C-contiguous JAX array.
- **`b_ptrs` from JAX**: build the pointer array from `weight.unsafe_buffer_pointer()` per expert. JAX truncates int64 without x64 mode, so pass the pointers either as an int64 array (with `jax_enable_x64`) or as a **packed uint8 array** (8 little-endian bytes per pointer): `jnp.asarray(np.array(ptrs, dtype=np.int64).view(np.uint8))`. The weight arrays (and `b_ptrs`) must stay alive and un-donated until the kernel completes.
- A/offsets/alpha/prob are plain C-contiguous JAX arrays of the documented shapes; outputs are allocated as n-major C-contiguous `jnp` arrays. Dtype parameters accept torch dtypes, numpy/ml_dtypes dtypes, dtype name strings, or `cutlass` types.
- The eager path launches on the **CUDA legacy default stream** (XLA does not track it): `jax.block_until_ready(...)` your inputs before calling, and synchronize the device (or the stream you passed) before reading the outputs.
- For jitted JAX programs use the `jax.jit`-compatible XLA custom-call entry point `grouped_gemm_jax_sm100(a_tensor, padded_offsets, alpha_tensor, b_ptrs, n, prob_tensor, ...)` (built on `cutlass.jax.cutlass_call`; discrete mode, no bias): outputs are fresh XLA-managed arrays with rows at/past `padded_offsets[-1]` zero-filled, and no manual synchronization is needed. Under tracing the `padded_offsets` *values* cannot be host-validated (shapes/dtypes still are), and the per-expert weight buffers behind `b_ptrs` must stay alive and unmoved across every execution of the traced computation.

Internal workspaces are allocated in the caller's framework allocator (torch caching allocator or XLA's pool) and written through raw pointers; they are never surfaced as arrays.

## Function API

`cudnn.ops.grouped_gemm_forward` takes the arguments of `grouped_gemm_wrapper_sm100`
below, in the same order, and returns the same `TupleDict`. It runs on the GPU that
holds `a_tensor` and accepts torch tensors only (other inputs raise `ValueError`):

- On SM100-class GPUs (tcgen05) it calls `grouped_gemm_wrapper_sm100`, so the outputs are
  the wrapper's bytes for the same call.
- On SM90 GPUs it runs the Hopper kernel; see [SM90 (Hopper)](#sm90-hopper).
- Any other GPU raises `RuntimeError`.

`use_dynamic_sched` defaults to `None`, the architecture's default scheduler: static
on SM100-class GPUs, dynamic on SM90.

```python
import cudnn

d, c = cudnn.ops.grouped_gemm_forward(
    a_tensor=a,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    b_tensor=b,
    prob_tensor=prob,
    generate_c=True,
)
```

## Wrapper API

Dense mode:

```python
import cudnn
import torch

result = cudnn.grouped_gemm_wrapper_sm100(
    a_tensor=a,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    b_tensor=b,
    bias_tensor=bias,
    prob_tensor=prob,
    c_dtype=torch.float32,
    d_dtype=torch.bfloat16,
    generate_c=True,
    use_dynamic_sched=True,
)
d, c = result
assert d is result["d_tensor"]
assert c is result["c_tensor"]
```

Discrete mode changes only the weight arguments:

```python
result = cudnn.grouped_gemm_wrapper_sm100(
    a_tensor=a,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    b_ptrs=b_ptrs,
    n=N,
    b_dtype=torch.bfloat16,
    b_major="k",
    bias_tensor=bias,
    prob_tensor=prob,
)
```

The `TupleDict` order is exactly `d_tensor`, then `c_tensor`. `c_tensor` is
`None` unless `generate_c=True`; the kernel still uses an internal C buffer
when it is needed for execution.

## Class API

The class API takes representative sample tensors, then follows
`check_support()` -> `compile()` -> `execute()`:

```python
op = cudnn.GroupedGemmSm100(
    sample_a=a,
    sample_c=c,
    sample_d=d,
    sample_padded_offsets=padded_offsets,
    sample_alpha=alpha,
    sample_b=b,
    sample_bias=bias,
    sample_prob=prob,
    acc_dtype=torch.float32,
    generate_c=True,
    use_dynamic_sched=False,
)
assert op.check_support()
op.compile()
op.execute(
    a_tensor=a,
    c_tensor=c,
    d_tensor=d,
    padded_offsets=padded_offsets,
    alpha_tensor=alpha,
    b_tensor=b,
    bias_tensor=bias,
    prob_tensor=prob,
)
```

For a discrete class instance, replace `sample_b` with
`num_experts=L`, `b_shape=(N, K)`, `b_dtype=torch.bfloat16`, and pass
`b_ptrs` to `execute()`.

## SM90 (Hopper)

On SM90 GPUs `cudnn.ops.grouped_gemm_forward` runs a Hopper kernel (WGMMA and TMA,
accumulator in registers). `GroupedGemmSm100` and `grouped_gemm_wrapper_sm100`
require an SM100-class GPU and do not run on SM90. On SM90 the function covers the forward GEMM
(`b_major="k"`) and the input-gradient GEMM over the forward weights
(`b_major="n"`), with these limits; each unsupported argument raises `ValueError`
naming the parameter:

- Dense `B` only (`b_tensor`); discrete `b_ptrs` are not supported.
- No `bias_tensor`.
- `C` and `D` are BF16 or FP16; `c_dtype` / `d_dtype` FP32 is not supported.
- `vector_f32=True` is not supported.
- SM90 runs the dynamic scheduler (atomic counter) only: `use_dynamic_sched=None`
  (the default) or `True` selects it, and `False` is not supported.
- `padded_offsets` may be int32 or int64; int64 values must fit in int32.
- The SM90 kernel picks its warp-group schedule from the problem shape, and
  `mma_tiler_mn=None` (the default) takes that schedule's tile: `(128, 256)`,
  or `(128, 192)` for short K (`K <= 3072`, `N >= 2048`). SM100 uses
  `(256, 256)`. The short-K schedule runs only on a `(128, 192)` tile with a
  `(2, 1)` cluster (given or defaulted); any other tile or cluster runs the
  default schedule.
  An explicit SM90 tile has M in `{64, 128}` and N a multiple of 32 up to 256.
  `cluster_shape_mn=None` selects `(2, 1)`; an
  explicit cluster has power-of-two sides, at most 8 CTAs, and a cluster M tile
  (`tile_m * cluster_m`) that divides 256.

`GroupedGemmSm90` and `grouped_gemm_wrapper_sm90`, the SM90 names of earlier
releases, remain exported. They take exactly the arguments of `GroupedGemmSm100`
and `grouped_gemm_wrapper_sm100`, run the same Hopper kernel as the function, and
keep their earlier behavior: `b_ptrs`, `bias` and FP32 `C`/`D` raise
`NotImplementedError`, while `use_dynamic_sched=False` and `vector_f32` are
accepted and ignored. Use `GroupedGemmSm90` to compile once and execute many
times; new code calls `cudnn.ops.grouped_gemm_forward`.

### Streaming input on SM90

`cudnn.ops.grouped_gemm_forward` also runs the SM90 kernel as the consumer of a concurrent producer
that writes A one 256-row M tile at a time (for example an expert-parallel dispatch).
On SM90 it takes `streaming_signal_capacity`, `device_layout`, `use_pdl` and
`launch_pdl_dependents_at_entry`, appended to its signature; on SM100-class GPUs, where
`grouped_gemm_wrapper_sm100` runs, each raises `ValueError`.
It takes them with the caller-owned `streaming_signal_workspace`
(`streaming_signal_workspace_offsets(streaming_signal_capacity=, num_experts=)["total_bytes"]`
bytes, reset by the caller before every call), on a CTA tile with M 128 and a `(2, 1)`
cluster; see [the streaming signal contract](../moe/streaming_signal_contract.md),
section 4d. The defaults leave the call and its compiled kernel unchanged.

## Scheduling, caching, and errors

- `use_dynamic_sched=False` uses the static scheduler. On SM90,
  `cudnn.ops.grouped_gemm_forward` always uses the dynamic scheduler (atomic
  counter); the static scheduler is not available there.
- `use_dynamic_sched=True` compiles a dynamic-M callable and reuses it for
  compatible M values; discrete mode also allocates the per-expert tensor-map
  workspace. Wrapper cache keys retain dtype, layout, expert count, optional
  features, scheduler choice, output policy, tile/cluster shape, and overlap
  margin.
- Wrapper calls allocate their scheduler counter and tensor maps per call, so
  same-signature wrapper calls may overlap on different streams.
- Dense and discrete weight arguments are mutually exclusive. Invalid shapes,
  strides, dtypes, devices, alignment, offsets, pointer entries, output
  descriptors, tiles/clusters, or a target other than an SM100-class GPU (SM90 or
  SM100-class for `cudnn.ops.grouped_gemm_forward`) raise `ValueError` or
  `RuntimeError` before launch.
- Fused GLU, dGLU, and WGrad APIs select BF16 from BF16 operands while keeping
  their existing FP4/FP8 block-scaled backends. For BF16 on those fused APIs,
  scale-factor controls are `None`; see their operation pages for the exact
  dispatch and return contracts.

## C++ launcher

`grouped_gemm_wrapper_sm100` and the GLU, dGLU, quant and WGrad wrappers run through
the [C++ launcher](../../utilities/cpp_launcher.md): once a call with the same
arguments (tensor dtypes, shapes and strides, other argument values) has run 16
times, a call allocates its outputs and launches its kernels from C++ without
running the wrapper's Python. Outputs match the wrapper's own. Calls that pass
per-expert pointers (`b_ptrs`, `wgrad_ptrs`) keep running the wrapper.
`CUDNN_FRONTEND_CPP_LAUNCHER=0` turns this off.
