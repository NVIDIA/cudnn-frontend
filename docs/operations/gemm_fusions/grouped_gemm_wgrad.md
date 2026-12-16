# Grouped GEMM + WGrad (Unified)

`GroupedGemmWgradSm100` and `grouped_gemm_wgrad_wrapper_sm100` are experimental
SM100+ APIs for grouped MoE weight gradients. The same public surface dispatches BF16 inputs
to the BF16 kernel and preserves the legacy FP4/FP8 block-scaled backend.
`cudnn.ops.grouped_gemm_wgrad_backward` runs on SM100-class GPUs with tcgen05 (compute
capability 10.0 and up, except 12.x) and, for a BF16 subset, on SM90 (Hopper); see [Function API](#function-api) and [SM90 (Hopper)](#sm90-hopper).

`cudnn.ops.grouped_gemm_wgrad_backward` is the public entry, used in the
examples below. On an SM100-family GPU (tcgen05) it runs
`grouped_gemm_wgrad_wrapper_sm100`, the existing SM100-only name with the same
arguments and outputs; on SM90 it runs a BF16 Hopper kernel for CUDA torch tensors; other
GPUs raise `RuntimeError`.

The CuTe DSL dependencies both APIs need ship with the package:

```bash
pip install nvidia-cudnn-frontend
```

## JAX support

**Canonical MXFP8 (block-scaled):** the `jax.jit`-compatible entry point `grouped_gemm_wgrad_jax_sm100` takes row-major A `(m, tokens)` and B `(tokens, n)` with the same FP8 dtype, int32 `offsets_tensor` `(experts,)`, and keyword `sfa_tensor`/`sfb_tensor` holding already MMA-packed E8M0 bytes (any dense rank; uint8 accepted) in the Torch layout: for each expert in order, its `(round_up(m or n, 128), tokens_e / 32)` scales in 128x4 atoms. Offsets are nondecreasing cumulative token ends that are multiples of 128. It returns a `TupleDict` with `wgrad_tensor` `(experts, m, n)` in `wgrad_dtype` (BF16 by default); experts without tokens come back zero. It runs the Rubin wgrad kernel on SM107 and the SM100 kernel otherwise. `grouped_gemm_wgrad_wrapper_sm100` dispatches JAX inputs with `sfa_tensor` to it; set `sf_vec_size=32`. Discrete output, caller-provided `wgrad_tensor`, `accumulate_on_output`, `TensorRagged` input order, global scales (NVFP4), FP4, and `sf_fp8_dtype_override` raise `ValueError`. The `GroupedGemmWgradSm100` class stays torch-only for block-scaled inputs.

**Canonical FP4:** the same entry takes packed FP4 as `uint8` A `(m, tokens/2)` and B `(n, tokens/2)` with two values per byte; B is token-innermost because 4-bit operands must be K-major. Pass `sf_vec_size`; scales are E4M3 with `sf_vec_size=16` for NVFP4, which also requires fp32 `global_scale_a`/`global_scale_b` `(experts,)`, or E8M0. It needs `nvidia-cutlass-dsl >= 4.8`.

**BF16 dense output under jit:** with BF16 A/B and neither scale tensors nor `wgrad_ptrs`, the entry returns the dense `(experts, m, n)` `wgrad_tensor` in a `TupleDict`.

**BF16 backend:** supports **JAX arrays**: A k-major and B n-major C-contiguous arrays, dense `(experts, m, n)` C-contiguous output or discrete output pointers (packed uint8 / int64 with jax x64 mode). The wrapper is eager, on the CUDA legacy default stream: `block_until_ready` inputs, synchronize before reading outputs.

For jitted BF16 JAX programs use the `jax.jit`-compatible XLA custom-call entry point `grouped_gemm_wgrad_jax_sm100` (built on `cutlass.jax.cutlass_call`; BF16, discrete output pointers): the per-expert weight-gradient buffers behind `wgrad_ptrs` are caller-owned external memory the kernel writes through, so the entry returns a completion **token** — `jax.block_until_ready(token)` before reading them (and zero them yourself between runs unless accumulating). Under tracing the per-group offsets *values* cannot be host-validated; the external buffers must stay alive and unmoved across every execution of the traced computation.

## Operation

For expert `e`, let `begin = 0` for the first expert and
`begin = offsets_tensor[e - 1]` otherwise, and let
`end = offsets_tensor[e]`. The API computes

```text
Wgrad[e] = A[:, begin:end] @ B[begin:end, :]
```

When `accumulate_on_output=True`, that result is accumulated into the existing
output. The caller must therefore initialize every output allocation. When it
is false, the kernel overwrites the output; an empty expert produces zero.

## BF16 contract

The BF16 backend accepts:

| Argument | Shape | Supported stride/major | Dtype |
| --- | --- | --- | --- |
| `a_tensor` | `(hidden, tokens_sum)` | `(tokens_sum, 1)` K-major or `(1, hidden)` M-major | `torch.bfloat16` |
| `b_tensor` | `(tokens_sum, intermediate)` | `(1, tokens_sum)` K-major or `(intermediate, 1)` N-major | `torch.bfloat16` |
| `offsets_tensor` | `(num_experts,)` | contiguous `(1,)` | `torch.int32` or `torch.int64` (values fit in int32) |
| dense `wgrad_tensor` | `(num_experts, hidden, intermediate)` | `(hidden * intermediate, intermediate, 1)` | BF16, FP16, or FP32 |
| one discrete output | `(hidden, intermediate)` | `(intermediate, 1)` | BF16, FP16, or FP32 |
| `wgrad_ptrs` | `(num_experts,)` | contiguous `(1,)` | `torch.int64` |

`offsets_tensor` is a non-decreasing cumulative sum. Every expert token count
(`offsets[e] - offsets[e - 1]`) must be a multiple of 256, and the final offset
must equal `tokens_sum`. Inputs, metadata, and outputs must reside on the same
CUDA device and satisfy the API's alignment checks.

BF16 uses FP32 accumulation and requires `sf_vec_size=16`. Pass `None` for
`sfa_tensor`, `sfb_tensor`, `global_scale_a`, and `global_scale_b`. BF16 rejects
every non-`None` scale or global-scale control with `ValueError`; it never falls
through to another backend. Only a supported FP4/FP8 operand pair selects the
legacy block-scaled backend, which continues to support its existing scale
tensors and global scales.

`input_order` describes how the token dimension is stored:

- `"tensor2d"` (default) uses one global 2-D tensor and its declared strides.
- `"tensor_ragged"` uses per-expert K-contiguous blocks concatenated in memory.
  In this mode only each input's unit-stride axis is meaningful; non-unit host
  strides are ignored when per-expert TMA descriptors are built.

### Output modes

With `output_mode="dense"`, provide or let the wrapper allocate the contiguous
stacked `wgrad_tensor`. `wgrad_ptrs` is forbidden.

With `output_mode="discrete"`, either:

- omit both output arguments and let the wrapper allocate a stacked tensor and
  construct an internal pointer array; or
- provide a CUDA `torch.int64` `wgrad_ptrs` array containing one non-null,
  16-byte-aligned output address per expert.

For explicit pointer-only output, `result["wgrad_tensor"]` is `None`. The caller
owns all pointed-to output allocations and must keep both those allocations and
the pointer tensor alive until work on `current_stream` completes. The API
records the pointer tensor on the launch stream, but it cannot manage the
lifetime of allocations represented only by integer addresses.

`offsets_tensor` values and `wgrad_ptrs` entries are a **device-data contract**: the
kernel reads them on device and `execute()` does not copy them to the host. Set
`CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES=1` (read once at import) to turn on
blocking debug checks of those values at `execute()`.

The wrapper always returns `TupleDict(wgrad_tensor=...)`; it contains exactly
one item and supports either keyed access or tuple unpacking.

## Block-scaled contract

The legacy block-scaled backend is selected only by a supported matching FP4/FP8
operand pair. It preserves the pre-existing scale-factor contract: provide
`sfa_tensor` and `sfb_tensor`, and provide `global_scale_a` and
`global_scale_b` where the selected low-precision format requires them. BF16
does not reinterpret these controls; it rejects them instead. `sfa_tensor` and
`sfb_tensor` may also be contiguous flat 1-D buffers holding exactly the packed bytes of the
`(round_up(rows, 128), round_up(ceil(tokens / sf_vec_size), 4))` view, which is checked on
every call; the wrapper advertises `supports_canonical_layouts`.

The scale factors are laid out per expert, as for the JAX entry: for each expert in
order, its `(round_up(rows, 128), ceil(tokens_e / sf_vec_size))` scales in 128x4 atoms,
starting at element `round_up(rows, 128) * begin / sf_vec_size` of the view above. One
atom spans `4 * sf_vec_size` tokens, so every expert with tokens must begin at a multiple
of `4 * sf_vec_size` tokens: 128 for MXFP8 and MXFP4, 64 for NVFP4. Pad the tokens of
every expert but the last to that multiple (zero A/B values, finite scales); the last
expert with tokens may end anywhere, and tokens after the final offset are allowed. The
sample offsets are checked when the operation is built (`ValueError`). Later
`offsets_tensor` values follow the device-data contract above and are checked only
under `CUDNN_FE_GROUPED_GEMM_VALIDATE_DEVICE_VALUES=1`.

Torch block-scaled callers in dense or discrete output mode that retain
operations for CUDA Graph replay may provide a caller-owned
`descriptor_workspace`; pass this extension by keyword. Allocate its size with
`get_grouped_gemm_wgrad_workspace_size_sm100`, keep it alive for as long as the
captured call site may replay, and do not share it between call sites that may
overlap. This lets multiple same-signature calls share one compiled kernel
without sharing mutable runtime TMA descriptors. Callers that omit this
argument use the compiled operation's internal workspace, which is shared by
every same-signature call; such calls must not run concurrently on different
streams.

```python
workspace = torch.empty(
    cudnn.get_grouped_gemm_wgrad_workspace_size_sm100(num_experts),
    dtype=torch.uint8,
    device=a_tensor.device,
)
result = cudnn.ops.grouped_gemm_wgrad_backward(
    a_tensor=a_tensor,
    b_tensor=b_tensor,
    sfa_tensor=sfa_tensor,
    sfb_tensor=sfb_tensor,
    offsets_tensor=offsets_tensor,
    wgrad_tensor=wgrad_tensor,
    descriptor_workspace=workspace,
    output_mode="dense",
)
```

## API usage

### BF16

#### Wrapper

Dense BF16 output:

```python
import cudnn
import torch

result = cudnn.ops.grouped_gemm_wgrad_backward(
    a_tensor=a_tensor,
    b_tensor=b_tensor,
    sfa_tensor=None,
    sfb_tensor=None,
    offsets_tensor=offsets_tensor,
    output_mode="dense",
    wgrad_dtype=torch.bfloat16,
    input_order="tensor2d",
)
wgrad_tensor = result["wgrad_tensor"]
```

Discrete BF16 outputs owned by the caller:

```python
expert_outputs = [
    torch.empty(
        (hidden, intermediate), dtype=torch.bfloat16, device="cuda"
    )
    for _ in range(offsets_tensor.numel())
]
wgrad_ptrs = torch.tensor(
    [output.data_ptr() for output in expert_outputs],
    dtype=torch.int64,
    device="cuda",
)

result = cudnn.ops.grouped_gemm_wgrad_backward(
    a_tensor=a_tensor,
    b_tensor=b_tensor,
    sfa_tensor=None,
    sfb_tensor=None,
    offsets_tensor=offsets_tensor,
    output_mode="discrete",
    wgrad_ptrs=wgrad_ptrs,
    wgrad_dtype=torch.bfloat16,
    input_order="tensor_ragged",
)
assert result["wgrad_tensor"] is None
```

#### Reusable class lifecycle

The class API requires output descriptors at construction and output storage at
execution. This dense BF16 example compiles once and accepts later calls with a
different `tokens_sum` when static dimensions, dtypes, majors, and configuration
remain compatible:

```python
op = cudnn.GroupedGemmWgradSm100(
    sample_a=a_tensor,
    sample_b=b_tensor,
    sample_sfa=None,
    sample_sfb=None,
    sample_offsets=offsets_tensor,
    sample_wgrad=wgrad_tensor,
    acc_dtype=torch.float32,
    input_order="tensor2d",
)
op.check_support()
op.compile()
op.execute(
    a_tensor=a_tensor,
    b_tensor=b_tensor,
    sfa_tensor=None,
    sfb_tensor=None,
    offsets_tensor=offsets_tensor,
    wgrad_tensor=wgrad_tensor,
)
```

For a discrete class instance, replace `sample_wgrad` with
`sample_wgrad_expert=expert_outputs[0]`, `num_experts`, `wgrad_shape`, and
`wgrad_dtype`, then pass `wgrad_ptrs` to `execute`.

### Block-scaled

#### Wrapper

```python
result = cudnn.ops.grouped_gemm_wgrad_backward(
    a_tensor=a_tensor,
    b_tensor=b_tensor,
    sfa_tensor=sfa_tensor,
    sfb_tensor=sfb_tensor,
    offsets_tensor=offsets_tensor,
    output_mode="dense",
    wgrad_dtype=torch.bfloat16,
    input_order="tensor_ragged",
)
```

#### Reusable class lifecycle

```python
op = cudnn.GroupedGemmWgradSm100(
    sample_a=a_tensor,
    sample_b=b_tensor,
    sample_sfa=sfa_tensor,
    sample_sfb=sfb_tensor,
    sample_offsets=offsets_tensor,
    sample_wgrad=sample_wgrad_tensor,
    acc_dtype=torch.float32,
)
assert op.check_support()
op.compile()
op.execute(
    a_tensor=a_tensor,
    b_tensor=b_tensor,
    sfa_tensor=sfa_tensor,
    sfb_tensor=sfb_tensor,
    offsets_tensor=offsets_tensor,
    wgrad_tensor=wgrad_tensor,
)
```

## Scheduling, cache, and errors

### Atomic-counter tile claim

By default the SM100 wgrad kernels (BF16, and block-scaled on SM100 and SM107)
launch a grid of every output tile and rebalance uneven expert token counts with
cluster launch control (CLC). `atomic_counter_claim=True` (a keyword of
`cudnn.ops.grouped_gemm_wgrad_backward`, the wrapper and
`GroupedGemmWgradSm100`) launches persistent clusters instead, which claim output
tiles from a 4-byte int32 counter in the kernel workspace; a helper kernel resets
it on the launch stream before every launch. Each output tile is still computed
by one CTA (pair) over its expert's whole token range, so the result is the same
bytes as the CLC path. The default, `False`, generates the same code as before.

- The counter follows the TMA descriptors in the workspace.
  `get_grouped_gemm_wgrad_workspace_size_sm100(..., atomic_counter_claim=True)`
  includes its 4 bytes; size a block-scaled `descriptor_workspace` with it.
- The wrapper allocates that workspace per call on the launch stream (BF16
  always, block-scaled with this option), so same-signature wrapper calls may
  overlap on different streams. A class-API object without a
  `descriptor_workspace` uses its own workspace; its calls must not overlap.
- Dense and discrete output, both input orders, and `accumulate_on_output` are
  supported. The JAX MXFP8 path does not take the option: the wrapper raises
  `ValueError` there.

### Programmatic dependent launch (PDL)

Keywords of `GroupedGemmWgradSm100`, both `False` by default (the default
generates the same code as without them):

| Option | Effect | Use |
|---|---|---|
| `use_pdl=True` | The main kernel launches as the programmatic dependent of the kernel before it on the stream, so its setup (shared memory, barriers, scheduler state) overlaps that kernel's tail; every thread waits for that grid (`griddepcontrol.wait`) before its first global memory access. When the call launches the helper kernel (every block-scaled call; BF16 with TensorRagged inputs, discrete output or `atomic_counter_claim`), the helper launches the same way and waits for its predecessor at its start, and the main kernel waits for the helper: previous kernel, helper, main kernel. | Every configuration, BF16 and block-scaled. |
| `launch_pdl_dependents_at_entry=True` | The main kernel lets its own programmatic dependent launch at its entry. The dependent must wait (`griddepcontrol.wait`) before it reads the wgrad output. With `streaming_signal_rows` (BF16), each CTA lets it launch once its TMA warp has passed its last signal wait instead, unless `producer_is_pdl_primary=True` (below). | Every configuration, BF16 and block-scaled. |

### Split launches on a caller-owned counter (experimental)

One wgrad can run as several launches that share one tile list, for
example a weight gradient split across two launches that overlap other work:
a first launch on the SMs another kernel leaves free and a second on the rest,
each with its own persistent grid. Two options do this, for MXFP8 and BF16.

- **A caller-owned claim counter.** `GroupedGemmWgradSm100(...,
  atomic_counter_claim=True, sample_scheduler_counter=counter)` compiles for a
  contiguous 1-D CUDA int32 tensor, passed to every call as
  `execute(..., scheduler_counter_tensor=counter)` (the wrapper takes
  `scheduler_counter_tensor=` directly). The kernel classes take it as the
  `scheduler_counter` argument of `__call__`.
  - The clusters claim from `counter[0]`, and no launch resets it. The caller
    zeroes it on the stream once before the first launch of a group. Launches
    that share it split one tile list, and each tile runs once.
  - The global-descriptor and A-reuse kernels then launch nothing in front of
    the GEMM. For MXFP8, the stock kernel still launches its descriptor helper,
    so concurrent launches of it need their own workspaces.
- **`pdl_mode`** (constructor; default `"wait_at_start"`). `use_pdl` turns PDL
  on and `pdl_mode` only moves the wait and the trigger, so the other two values
  require `use_pdl=True`. They place the trigger themselves, so they exclude
  `launch_pdl_dependents_at_entry`:
  - `"wait_at_start"`: the placement in the table above.
  - `"wait_then_trigger"`: the same wait, then every thread lets the dependent
    launch. The dependent starts only once this kernel's predecessor has ended.
  - `"trigger_then_wait_at_exit"`: the dependent may launch at entry. There is
    no wait in front; every thread waits for the predecessor as its last
    instruction, so the grid still ends after it.
    - **The caller guarantees that no input of this GEMM (A, B, scale factors,
      offsets, counter) is written by the grid right before it on the stream.**
      Each input must come from a grid that had ended before that grid let this
      one launch, for example a predecessor in `"wait_then_trigger"` mode
      behind the producer. The kernel cannot check this; an input the
      predecessor writes is read stale.
    - For MXFP8 it needs the global-descriptor or A-reuse kernel (E8M0 scale
      factors, dense output, float32 accumulation, no `accumulate_on_output`).
      It raises `ValueError` where a helper kernel would be that predecessor:
      when the stock kernel is selected, and with `atomic_counter_claim` but no
      caller counter.

A split as one chain on one stream, with the counter zeroed before the
producers: the producers of A and B, then the first launch
(`pdl_mode="wait_then_trigger"`), then the second
(`pdl_mode="trigger_then_wait_at_exit"`). The wrapper and the class API size
the grid from the device; the kernel classes take `max_active_clusters` per
launch.

On BF16, `GroupedGemmWgradSm100` and the kernel classes
`MoEGroupedGemmWgradBF16Kernel` and the wide-tile
`MoEGroupedGemmWgradWideBF16Kernel` also take `pdl_mode` and the caller counter,
which must have one element. The default, `"wait_at_start"`, is the `use_pdl`
wait above.
`"wait_then_trigger"` (with `use_pdl`, without
`launch_pdl_dependents_at_entry`) waits the same way, then lets the kernel's own
dependent launch, as for MXFP8; with `streaming_signal_rows`, only once each
CTA's TMA warp has also passed its last signal wait. `"trigger_then_wait_at_exit"`
(with `use_pdl`, without `launch_pdl_dependents_at_entry`) lets the kernel's own
dependent launch at entry and moves the wait to the kernel's end, so the GEMM
runs beside the grid before it. That grid must write no input of the GEMM other
than the rows a `streaming_signal` covers. The call must launch no helper kernel:
Tensor2D input, dense output, and with `atomic_counter_claim` a caller's
`scheduler_counter`; otherwise the class API and the kernel raise `ValueError`.
As for MXFP8, the class API also refuses it with `accumulate_on_output`.
With a caller's `scheduler_counter`, Tensor2D input and dense output, the BF16
call launches no helper kernel in any mode.

### Streaming readiness signal (BF16)

`streaming_signal_rows=R` (a keyword of `cudnn.ops.grouped_gemm_wgrad_backward`,
the wrapper, `GroupedGemmWgradSm100` and the BF16 kernel; 0 by default, which generates the
same code as without it; else a multiple of the K tile, 64 rows for 16-bit
inputs) makes the BF16 kernel wait for a producer of the token
rows, such as an expert-parallel dispatch, instead of for the producer's grid to
end. The call then takes `streaming_signal`, a contiguous int32 vector of at
least `ceil(tokens_sum / R)` entries:

- Entry `i` covers token rows `[i * R, (i + 1) * R)` of A and B. The producer
  writes those rows, then stores a value `>= 0` with a gpu-scope release. The
  caller resets every entry to -1 before the producer starts.
- Before its first load of a tile, the TMA warp acquires every entry covering
  the tile's expert rows, so a tile starts once its expert's rows are in memory.
- The producer must be able to run while the GEMM waits: give the GEMM fewer
  clusters than the device holds (`atomic_counter_claim`), or launch it as the
  producer's programmatic dependent with `pdl_mode="trigger_then_wait_at_exit"`.
- `launch_pdl_dependents_at_entry=True` lets the GEMM's dependent launch only
  after each CTA's last signal wait: a dependent that launched earlier could
  take the SMs the producer still needs. `producer_is_pdl_primary=True`
  (`GroupedGemmWgradSm100` and the BF16 kernel; it requires `streaming_signal_rows`
  and `launch_pdl_dependents_at_entry`) keeps the release at entry. Set it only
  when the producer is the GEMM's programmatic primary on the same stream, so
  every producer CTA is resident or done before the GEMM launches.
- The wait does not change the result: the output is the same bytes as without
  the signal. It is available on the SM100-class BF16 kernel (SM100, SM103,
  SM107) only; `cudnn.gemm.cutedsl.grouped.BF16_WGRAD_STREAMING_SIGNAL` reports
  it. The block-scaled backend raises `ValueError`.

The BF16 kernel uses dynamic persistent scheduling. The token dimension is
compiled dynamically, and the wrapper cache abstracts the token-sized axes of A
and B while retaining static dimensions, layouts, dtypes, output descriptors,
tiling, cluster shape, input order, and accumulation mode in its key. A changed
static contract creates a different cached operator or fails validation.
BF16 wrapper calls allocate their tensor maps per call, so same-signature
wrapper calls may overlap on different streams.

## Function API

`cudnn.ops.grouped_gemm_wgrad_backward` takes the arguments of
`grouped_gemm_wgrad_wrapper_sm100`, in the same order and with the same defaults, and
returns the same `TupleDict`. A call on torch tensors runs on the GPU that holds
`a_tensor` and restores the caller's current device; a JAX array is checked on its own
GPU (the current GPU when traced):

- On SM100-class GPUs (tcgen05) it calls `grouped_gemm_wgrad_wrapper_sm100`, so the outputs
  are the wrapper's bytes for the same call.
- On SM90 GPUs it runs the Hopper BF16 kernel on CUDA torch tensors; see
  [SM90 (Hopper)](#sm90-hopper).
- Any other GPU, and JAX arrays on SM90, raise `RuntimeError`.

```python
import cudnn

wgrad = cudnn.ops.grouped_gemm_wgrad_backward(
    a_tensor=a,
    b_tensor=b,
    sfa_tensor=None,
    sfb_tensor=None,
    offsets_tensor=offsets,
    wgrad_tensor=wgrad,
    acc_dtype=torch.float32,
    wgrad_dtype=torch.bfloat16,
)["wgrad_tensor"]
```

## SM90 (Hopper)

On SM90 GPUs `cudnn.ops.grouped_gemm_wgrad_backward` runs a Hopper BF16 kernel (WGMMA
and TMA, accumulator in registers). `GroupedGemmWgradSm100` and
`grouped_gemm_wgrad_wrapper_sm100` require an SM100-class GPU and do not run on SM90. The kernel
claims output tiles from a global atomic counter on persistent clusters, as SM90 has no
cluster launch control. It covers the BF16 contract above with these limits; each
unsupported argument raises `ValueError` naming the parameter:

- BF16 `a_tensor` / `b_tensor` only: `sfa_tensor`, `sfb_tensor`, `global_scale_a`,
  `global_scale_b`, `sf_fp8_dtype_override` and an `sf_vec_size` other than 16 are not
  supported.
- Dense `wgrad_tensor` output only (BF16, FP16 or FP32): `output_mode="discrete"` and
  `wgrad_ptrs` are not supported.
- `input_order="tensor2d"` only; `"tensor_ragged"` is not supported.
- `accumulate_on_output=True` is not supported.
- `descriptor_workspace` and `scheduler_counter_tensor` are not supported. The kernel
  always claims tiles from its own per-call counter, so `atomic_counter_claim` is
  accepted with either value.
- `streaming_signal` and `streaming_signal_rows` are not supported: the SM90 kernel
  has no readiness wait.
- `offsets_tensor` may be int32 or int64; int64 values must fit in int32.
- The SM90 kernel picks its warp-group schedule from the problem shape, and
  `mma_tiler_mn=None` or `(256, 256)` (the default, an SM100 tile) takes that
  schedule's tile: `(128, 192)` for output `N >= 2048`, else `(128, 256)`. The
  `N >= 2048` schedule runs only on a `(128, 192)` tile with a `(2, 1)` cluster
  (given or defaulted); any other tile or cluster runs the default schedule.
  Any other SM90 tile has M in `{64, 128}` (other 256-row 2-CTA and wide tiles are not
  supported) and N a multiple of 32 up to 256.
  `cluster_shape_mn=None` selects `(2, 1)`; an
  explicit cluster has power-of-two sides and at most 8 CTAs.

Each output tile is computed by one CTA over the expert's whole token range
(no split-K), so the result does not depend on the claim order.

The APIs reject unsupported dtypes or layouts, malformed/unaligned offsets or
pointers, mixed devices, forbidden BF16 scale controls, unsupported tiling, use
before `compile()`, unavailable CUDA, and devices other than an SM100-class GPU (SM90 or
SM100-class for `cudnn.ops.grouped_gemm_wgrad_backward`). Support and
validation errors are reported as `ValueError` or `RuntimeError`; callers should
not rely on this experimental API remaining source-compatible across releases.
