# Mixture of Experts with Expert Parallelism

The MoeEP operation fuses token routing, expert SwiGLU computation, and
expert-parallel communication. Global experts are sharded contiguously across
the ranks of an expert-parallel process group.

Use the same `cudnn.MoeEp` API for ordinary and batch-invariant execution.
Set `MoeEpConfig(batch_invariant=True, ...)` to enable batch invariance.
Call `op(...)` for rollout. For training, call `op.prepare_training(...)`
once and use `op.training_forward(...)` to also save auxiliary outputs.
The call selects the role internally. See [batch-invariant formats](#batch-invariant-formats)
for the supported combinations.

MXFP8 training is stateless with respect to caller tensors. The operator retains
compiled kernels, runtime state, and one instance-owned NVSHMEM workspace, but it does not
retain weights, saved forward state, or fallback weight staging. The symmetric
input and final-output views it does own are handed to the caller explicitly
by `training_symmetric_buffers`.

MoeEP is distinct from the cuDNN graph
[MoE Grouped Matmul](/operations/MoeGroupedMatmul) operation.

## Installation

```bash
pip install "nvidia-cudnn-frontend[cutedsl,comm]" torch torch-c-dlpack-ext
```

The `comm` extra supplies NVSHMEM and is only needed for EP2+. See
[Execution support](#execution-support) for the hardware and DSL floor, and
[Expert-parallel communication](#expert-parallel-communication) for what EP2+
requires at runtime.

## Operation

Let $x_t \in \mathbb{R}^{H}$ be token $t$, $e_{t,k}$ its $k$-th
selected global expert, and $p_{t,k}$ the corresponding routing weight. For
each valid route, split the FC1 result into gate and up projections:

$$
\left[g_{t,k}, u_{t,k}\right]
    = x_t W^{\mathrm{fc1}}_{e_{t,k}},
\qquad
h_{t,k}
    = p_{t,k}\left(\mathrm{SiLU}(g_{t,k}) \odot u_{t,k}\right),
\qquad
z_{t,k}
    = h_{t,k} W^{\mathrm{fc2}}_{e_{t,k}}.
$$

The final token output is the sum over its selected experts:

$$
y_t = \sum_{0 \le k < K} z_{t,k}.
$$

When `gate_up_clamp=C`, the operation uses
$\min(g_{t,k}, C)$ for the gate and
$\mathrm{clip}(u_{t,k}, -C, C)$ for the up projection. Every route must name a
global expert in `[0, E)`; negative IDs and dropped-route sentinels are not
supported. With `apply_topk_in_fc1=True`, the backend applies $p_{t,k}$ to
the SwiGLU result before FC2. Where supported, `False` applies it after FC2.
Quantization of inputs and intermediates and the placement of this multiply
can affect rounding.

With $E$ global experts and an expert-parallel group of size $P$, each rank
stores $E_{\mathrm{local}}=E/P$ consecutive experts. Global expert $e$ is
owned by group-relative rank

$$
\mathrm{owner}(e)
    = \left\lfloor \frac{e}{E_{\mathrm{local}}} \right\rfloor.
$$

## Python API

### Constructing the operator

The operation is exposed by the frontend-only `cudnn.MoeEp` object API. It
accepts one immutable, nested configuration:

```python
from cudnn import (
    MoeEp,
    MoeEpConfig,
    MoeEpDataPathConfig,
    MoeEpFc1WeightLayout,
    MoeEpModelConfig,
    MoeEpNativeWeightStorageMode,
    MoeEpParallelConfig,
    MoeEpTuningConfig,
    MoeFormat,
)

config = MoeEpConfig(
    model=MoeEpModelConfig(
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=K,
    ),
    parallel=MoeEpParallelConfig(
        ep_group=ep_group,
        max_tokens_per_rank=max_tokens,
        physical_recv_pool_rows=None,
        drop_on_overflow=False,
        token_padding_size=128,
        sf_padding_size=128,
    ),
    data_path=MoeEpDataPathConfig(
        output_format=MoeFormat.BF16,
        combine_format=MoeFormat.BF16,
        apply_topk_in_fc1=True,
        fc1_weight_layout=MoeEpFc1WeightLayout.GATE_THEN_UP,
        gate_up_clamp=None,
    ),
    inference_tuning=MoeEpTuningConfig(),
    training_forward_tuning=MoeEpTuningConfig(),
    training_backward_tuning=MoeEpTuningConfig(),
    training_weight_storage_mode=MoeEpNativeWeightStorageMode.CONTIGUOUS,
    validation_mode="strict",
)
op = MoeEp(config)
```

The component configs and tuning configs are frozen. Corresponding `MoeEp`
properties are read-only; construct a new config/operator for manual
reconfiguration. There is no scalar-kwargs constructor, `from_config`,
property setter, or general `reconfigure` method. `dataclasses.replace` can
build a modified config value before constructing a new operator.

For migration from the experimental scalar constructor:

- model geometry moves to `MoeEpModelConfig`;
- `ep_group`, capacity, overflow policy, and padding move to
  `MoeEpParallelConfig`;
- output/combine formats, top-k placement, FC1 layout, and clamp move to
  `MoeEpDataPathConfig`;
- the old `forward_tuning` is split into `inference_tuning` and
  `training_forward_tuning`, while `backward_tuning` becomes
  `training_backward_tuning`;
- `weight_interleave_size=None` maps to `GATE_THEN_UP`, and
  `weight_interleave_size=32` maps to `GATE_UP_INTERLEAVED_32`.

The old constructor accepted negative `gate_up_clamp` values and used their
absolute magnitude. The config-only API rejects negatives; callers must pass
the intended non-negative magnitude explicitly.

The three phase tuning fields are independent. `dgrad_optimization` and rank
input deduplication apply to training backward. Inference and training forward
require `dgrad_optimization="baseline"` and deduplication disabled.
`scheduling`, `fc2_bulk_store`, and `mixed_cga` select implementations for
inference and training forward. Training backward requires their defaults.

### Dgrad optimization profiles

`training_backward_tuning.dgrad_optimization` selects one of three upstream
dgrad configurations:

- `"baseline"` preserves the grouped schedule and all existing defaults;
- `"rolling"` selects the upstream phase-interleaved schedule with its tuned
  defaults;
- `"ds3_ep4_pattern"` selects the upstream preset named for its original DS3
  EP4 workload. It adds rank input deduplication and asynchronous token-in
  flags to the `"rolling"` schedule.

The tuned defaults of `"rolling"` and `"ds3_ep4_pattern"` depend on the
architecture:

- On Rubin SM107 both use M16 traversal and scaled FP8 conversion and require
  compiling for `sm_107a`, which is the default when `CUTE_DSL_ARCH` is unset.
- On Blackwell SM100 both keep the portable FP8 conversion and `"rolling"`
  keeps M1 traversal. `"ds3_ep4_pattern"` requires the qualified DS3 EP4
  workload with `combine_format="mxfp8"`. For other workloads,
  `prepare_training()` raises `NotImplementedError` for this preset.
- SM103 always requires BF16 combine, so it cannot use `"ds3_ep4_pattern"`.

For example:

```python
from dataclasses import replace

from cudnn import MoeEpTuningConfig

config = replace(
    config,
    training_backward_tuning=MoeEpTuningConfig(
        dgrad_optimization="rolling",
    ),
)
```

On Rubin SM107 the name identifies the preset's origin, not an EP4-only runtime
restriction. Additional topologies and problem shapes are supported, subject
to the generic kernel resource, layout, output, full-route-capacity, and MXFP8
constraints.
Both contiguous and discrete native backward weights are supported.

`"rolling"` and `"ds3_ep4_pattern"` both publish dFC2 progress through a ready
mask of at most 30 bits, two for each 256-column tile of the intermediate
dimension, so both profiles require `intermediate_size <= 3840`. This limit is
the same on Rubin SM107 and Blackwell SM100. For a larger `intermediate_size`,
`prepare_training()` raises `ValueError` on every rank, because the check
depends only on the configuration that all ranks share. Use `"baseline"` for
such models.

DS3 owns its scheduling and transport preset fields. It requires
`token_back_mode="epi_warps"`, rank input deduplication,
`token_in_flag_batch=1`, and `group_hint=None`.
The default `epi_flag_batch=(1, 1)` is treated
as handing that field to the preset and is canonicalized to `(4, 2)`;
explicit `(4, 2)` is equivalent. Other values are rejected instead of
creating a custom DS3 variant.

### Backward combine and dispatch

Training backward defaults to `token_back_mode="epi_warps"`. On Rubin SM107,
`"standalone_warps"` uses dedicated warps to return the per-route input
gradients for combine. Both combine modes support the `"baseline"` and
`"rolling"` profiles.

`input_dedup_mode="rank"` allows backward dispatch to fetch one input per
source token and destination rank when several experts on that rank use it.
Use `"off"` to disable deduplication. Omitting the field or passing `None`
selects the profile default, which is `"rank"` for `"ds3_ep4_pattern"` and
`"off"` for the other profiles. The DS3 preset requires `"rank"`.

For example, set `training_backward_tuning` to the following on Rubin:

```python
MoeEpTuningConfig(
    dgrad_optimization="rolling",
    token_back_mode="standalone_warps",
    input_dedup_mode="rank",
)
```

Rank deduplication requires a receive pool large enough for all routes in the
EP topology. Use `physical_recv_pool_rows=None` to size it automatically, or
set an explicit capacity that meets the same bound. Training preparation
raises `NotImplementedError` if the required padded capacity reaches
`2**22` rows.

### Forward kernel scheduling and transport

`inference_tuning` and `training_forward_tuning` select three implementation
choices of the forward kernel. The defaults keep the original behavior. The
fields map to upstream kernel parameters, which the kernel's own error
messages name:

| Field | Value | Upstream kernel parameters |
|---|---|---|
| `scheduling` | `"static"` (default) | `load_balance_mode="static"`, `schedule_mode="grouped"` |
| | `"atomic"` | `load_balance_mode="atomic_counter"`, `schedule_mode="grouped"` |
| | `"phase_interleave"` | `load_balance_mode="atomic_counter"`, `schedule_mode="phase_interleave"` |
| `fc2_bulk_store` | `"off"` (default) | `fc2_use_bulk=False` |
| | `"auto"` | `fc2_use_bulk=True`, kernel-chosen `fc2_tma_stages` |
| | `1`, `2`, `4`, or `8` | `fc2_use_bulk=True`, `fc2_tma_stages=<value>` |
| `mixed_cga` | `False` (default) | `cluster_shape_mnk=(2, 1, 1)` |
| | `True` | `cluster_shape_mnk=(4, 1, 1)`, `fallback_cluster_shape_mn=(2, 1)` |

- `"phase_interleave"` interleaves FC1 and FC2 work claims. An explicit
  `group_hint` must cover one FC2 claim wave; the kernel rejects a smaller
  hint when the operator is prepared.
- FC2 bulk stores stage FC2 output in shared memory and issue bulk copies:
  128-byte peer copies under `token_back_mode="epi_warps"`, and TMA stores
  into the local FC2 buffer under the dispatch token-back modes, whose
  token-back warps then send the rows to the source ranks. They require
  `hidden_size` divisible by 256. An
  explicit depth is limited to 4 stages (BF16 combine) or 2 stages (MXFP8
  combine) under `epi_warps`, and to 8 stages under the dispatch modes.
  `"auto"` uses one stage for peer copies and up to four stages, bounded by
  the free FC1 scratch memory, for TMA stores.
  For dispatch token-back, the communication component completes pending
  writes to peer ranks before the kernel reaches its tail barrier.
- `mixed_cga=True` launches preferred (4, 1, 1) clusters and fills the SMs
  they leave idle with fallback (2, 1, 1) clusters, the only combination that
  upstream validates. With `P` resident 4-CTA clusters and `F` resident 2-CTA
  clusters, the backend launches `P` preferred clusters and
  `floor((2F - 4P) / 4) * 2` fallback clusters, `P + fallback / 2`
  preferred-cluster slots in total. When no fallback cluster fits, the launch
  is a uniform (4, 1, 1) launch. Training backward keeps (2, 1, 1) clusters.
  Upstream covers this geometry at EP1; MoeEp's tests also compare
  mixed-CGA outputs with the reference for inference at EP4, EP8, EP12 and
  EP16 and for training at EP4, EP8, EP16 and EP32, and replay training
  CUDA Graphs with mixed CGA at EP2, EP4, EP8, EP16 and EP32.
- The Blackwell SM100 training forward kernel has neither the interleaved
  schedule nor mixed-CGA launches, and stages FC2 bulk stores only for an
  MXFP8 combine. `prepare_training()` raises `NotImplementedError` there for
  `scheduling="phase_interleave"`, `mixed_cga=True`, and an `fc2_bulk_store`
  other than `"off"` with `combine_format="bf16"`.

The forward kernel is persistent: every launched CTA must be co-resident.
The backend sizes the launch from the device's occupancy, so MoeEp requires
exclusive use of the GPU. MPS, green contexts, or kernels running
concurrently on other streams can leave fewer clusters resident than the
launch assumes, and the kernel then deadlocks instead of reporting an error.
This holds for every launch and matters more with `mixed_cga=True`, whose
fallback clusters fill the last idle SMs.

These fields change only how work is scheduled and transported. The forward
output bytes match the default tuning for the same inputs.

`MoeEpFc1WeightLayout.GATE_THEN_UP` denotes conventional source ordering.
`GATE_UP_INTERLEAVED_32` denotes alternating 32-row gate/up strips. MXFP8 inference
supports both layouts and normalizes them to the same kernel-native layout.
MXFP8 training preparation, instance packing, native weights, and standalone pack
functions support only `GATE_UP_INTERLEAVED_32`.

### Batch-invariant formats

`data_path.operand_format` selects the expert weight format. Activations use
that same compute format unless you set `data_path.activation_format`.
Passing a plain BF16 input to a quantized operator requests internal input
quantization. Select `activation_format=MoeFormat.BF16` to keep it in BF16.
For example, the following uses NVFP4 weights with BF16 activations (W4A16).

```python
from dataclasses import replace

w4a16 = replace(
    config,
    batch_invariant=True,
    data_path=MoeEpDataPathConfig(
        operand_format=MoeFormat.NVFP4,
        activation_format=MoeFormat.BF16,
    ),
)
with MoeEp(w4a16) as op:
    output = op(x_bf16, fc1_nvfp4, fc2_nvfp4, topk_idx, topk_weights)
```

All rows use BF16 combine and output. The size columns give the required
multiples of `hidden_size` and `intermediate_size`. Unless indicated, these
formats run on SM100, SM103 and SM107. Use equal contiguous expert shards,
`1 <= top_k <= min(32, num_experts)` and `1 <= max_tokens_per_rank <= 65536`.
The routing metadata supports at most 256 ranks.

| `operand_format` | `activation_format` | Hidden | Intermediate | Supported calls |
| --- | --- | --- | --- | --- |
| `MXFP8` or `MXFP8_E5M2` | default | 128 | 256 | Rollout, training forward and backward |
| `BF16` | default | 32 | 64 | Rollout and training forward |
| `NVFP4` | default | 64 | 64 | Rollout |
| `MXFP4` | default | 128 | 128 | Rollout on SM107 |
| `MXFP4` | `MXFP8` | 128 | 128 | Rollout |
| `NVFP4` | `BF16` | 32 | 64 | Rollout (W4A16) |
| `MXFP8` or `MXFP8_E5M2` | `BF16` | 32 | 64 | Rollout (W8A16) |

For BF16, FP4 and mixed formats, use `GATE_THEN_UP`, default tuning and
padding, and `physical_recv_pool_rows=None`. W4A16 and W8A16 support up to
32 ranks in one NVLink domain and require a CuTe DSL CUDA compiler of at
least 13.2 and 13.0, respectively. Their route table requires
`4 * max_tokens_per_rank * top_k * num_experts <= 2**31`.
Matching MXFP8 and W8A16 require `apply_topk_in_fc1=True`.

Use plain BF16 tensors for BF16 operands. Supply quantized weights and
already quantized activations as `BlockScaledTensor` with `axis=1` and
the logical shapes listed in [tensor contracts](#tensor-contracts).
FP4 data packs two E2M1 values per `torch.uint8` along that axis, low
nibble first. NVFP4 uses one `torch.float8_e4m3fn` scale per 16 values.
MXFP4 and MXFP8 use one `torch.float8_e8m0fnu` scale per 32 values.
NVFP4 block scales must include the full dequantization factor. The
kernel uses unit global multipliers.

Rollout and BF16 training forward cache packed weights separately.
[MXFP8 training](#mxfp8-training-ownership-and-lifetime) borrows native
weights from the caller for each call.
Eager calls repack weights when their PyTorch versions change. Update
the original tensors with `copy_()`. Writes through a byte view in
`torch.inference_mode()` can leave the original version unchanged.
If an external writer bypasses version tracking, call
`torch.autograd.graph.increment_version` on each modified tensor.

Before CUDA Graph capture, warm up with the same versioned weights
and keep them unchanged through replay. Eager calls can use other
weights between replays. Each distinct pack used during capture stays
allocated until `MoeEp.close()`, even after the graph is destroyed.
Finish all replays before closing the instance.

### Bitwise-matched MXFP8 rollout and training forward

Set `batch_invariant=True` on each participating `MoeEpConfig`. The mode uses
the Blackwell MXFP8 kernel on SM100 and SM103 and the Rubin MXFP8 kernel on
SM107. Set the same `data_path.operand_format` on both instances.
The default `MoeFormat.MXFP8` selects E4M3. Select
`MoeFormat.MXFP8_E5M2` for E5M2 activations and expert weights with E8M0
scales. Both formats use BF16 combine and BF16 output.
On a fixed GPU architecture and EP topology, the BF16 output row for
a token matches bit for bit across rollout decode, rollout prefill and
training forward. The token's activation, ordered expert IDs, routing weights,
expert weights (including MXFP8 scales), and `gate_up_clamp` must agree.
Batch size, token order, neighboring tokens and `max_tokens_per_rank` may
differ. The contract covers the primary forward
output. Training also produces the auxiliary tensors used by backward.

```python
from dataclasses import replace

rollout_config = replace(
    config,
    batch_invariant=True,
    data_path=replace(config.data_path, operand_format=MoeFormat.MXFP8_E5M2),
)
training_config = replace(
    rollout_config,
    data_path=replace(rollout_config.data_path, fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32),
)
rollout = MoeEp(rollout_config)
train = MoeEp(training_config)
```

Call `rollout(...)` for both decode and prefill. For training, pack the same
logical MXFP8 weight bank with `train.pack_forward_weights(...)` and use the
usual `prepare_training` and `training_forward` calls. Both phases stage
ordinary BF16 or FP32 activations with the same row-wise MXFP8 quantizer.
The batch-invariant input quantizer floors scales at the smallest normal
FP32 value. An all-zero block now has E8M0 scale byte 1 instead of 0, and
very small inputs can produce different payload bytes from earlier releases.
This change applies only when staging ordinary activations in this mode.
An axis-1 MXFP8 activation supplies its payload and scales directly. For
E5M2, use `BlockScaledTensor(format=MoeFormat.MXFP8_E5M2, ...)` with
`torch.float8_e5m2` data and `torch.float8_e8m0fnu` scales. This also
applies to prequantized FC1 and FC2 weights.

The default forward tuning, BF16 combine, 128-row token and scale padding,
and `physical_recv_pool_rows=None` satisfy this mode. An explicit pool must
hold all routes at maximum capacity including expert padding. The two forward
tunings may each select `epi_flag_batch=(1, 1)` or `(4, 2)`. Keep the other
forward knobs at their defaults, or set `group_hint` to the resident cluster
count. Incompatible forward configurations raise an error.

### BF16 rollout and training forward

Use the same BF16 weights for both calls. The main output matches bit for
bit for fixed token inputs, routing, weights, clamp, top-k placement,
architecture and EP topology. Save the auxiliary outputs in caller-owned
buffers sized by `prepare_training`.

```python
from dataclasses import replace

import torch
from cudnn import MoeEpForwardWeights, MoeEpTrainingForwardOutputs

bf16_config = replace(
    config, batch_invariant=True,
    data_path=MoeEpDataPathConfig(operand_format=MoeFormat.BF16),
)
with MoeEp(bf16_config) as op:
    rollout = op(x, fc1, fc2, topk_idx, topk_weights)
    requirements = op.prepare_training(device=x.device)

    def allocate(name):
        shape, stride, dtype, _ = requirements[name]
        return torch.empty_strided(shape, stride, dtype=dtype, device=x.device)

    out = MoeEpTrainingForwardOutputs(
        output=op.training_symmetric_buffers()["output"],
        fc1_preact=allocate("fc1_preact"),
        fc1_a=allocate("fc1_a"),
    )
    training = op.training_forward(
        x, topk_idx, topk_weights, weights=MoeEpForwardWeights(fc1, fc2), out=out,
    )
    assert torch.equal(rollout.view(torch.uint8), training.view(torch.uint8))
```

`fc1_a` stores dispatched BF16 activations. `fc1_preact` stores the raw
FC1 outputs in alternating 16-column gate and up strips. Both use padded
local expert segments. Leave all other auxiliary fields unset. BF16
supports forward only. Backward, WGrad, native packing, discrete weights
and explicit autotuning require MXFP8.

### Routing contract

Inference and training require dense routing: `topk_idx` has shape `(T, K)`
and every value must be a global expert ID in `[0, num_experts)`. Negative
IDs, including the conventional `-1` dropped-route sentinel, are not
supported. Private fixed-capacity staging may use `-1` after row `T`; callers
never pass or consume that tail.

`validation_mode="strict"` checks expert-ID values during eager execution and
warmup. `"trusted"` skips that device-value check and relies on the caller.
Structural shape, dtype, device, capacity, aliasing, and output checks stay
enabled in both modes. CUDA Graph capture and replay perform no semantic
routing validation, so routing contents updated at captured addresses must
continue to satisfy the same dense contract. A tensor first seen during
capture still needs its first strict eager check.

### First distributed forward

For EP groups larger than one, warm up rollout and BF16 training forward
separately. For each role, ranks exchange request validation errors before
preparing the first launch. They also exchange packing and staging errors
before the kernel can write to peers. If the group rejects a request or
weight pack during this preparation, correct the inputs and retry the
same role on every rank. The retry checks the request across ranks again.

After that role is ready, calls skip these host exchanges. Keep inputs
valid on every rank and launch in the same order. The retry guarantee
does not cover failed collectives, cleanup failures or failures after
distributed execution starts.

### Inference

`topk_idx` contains one valid global expert ID for every `(token, top-k slot)`.
Each rank passes its local tokens and its contiguous shard of both
expert-weight tensors:

```python
output = op(
    activation,       # (T, H)
    fc1_weight,       # (E_local, H, 2I)
    fc2_weight,       # (E_local, I, H)
    topk_idx,         # (T, K), global expert IDs in [0, E)
    topk_weights,     # (T, K)
)                     # (T, H), BF16
```

For inference CUDA Graph capture, call `op.warmup(...)` with the exact
bindings before capture. `MoeEp` supports `close()` and context-manager use.

### Explicit sweep autotuning for MXFP8

Explicit sweep autotuning is available before capture:

```python
from cudnn import MoeEpTuningConfig

result = op.autotune_inference(
    activation, fc1_weight, fc2_weight, topk_idx, topk_weights,
    candidates=[
        MoeEpTuningConfig(token_in_flag_batch=2),
        MoeEpTuningConfig(group_hint=256),
    ],
)
```

Training forward and backward are tuned independently:

```python
forward_result = op.autotune_training_forward(
    activation, topk_idx, topk_weights,
    forward_weights=native_fw,
    candidates=candidates,
)
backward_result = op.autotune_training_backward(
    activation, grad_output, topk_idx, topk_weights,
    forward_weights=native_fw,
    backward_weights=native_bw,
    candidates=candidates,
)
```

All three methods are collective over `ep_group`, require the same ordered
candidate list on every rank, and run outside CUDA Graph capture. Training
autotune must run before `prepare_training` and accepts only native weights.
Forward autotune times only training forward. Backward autotune runs the
matching forward outside timing to create saved tensors, then times only
backward.

The current `MoeEpTuningConfig` is prepended as a baseline, duplicate values
are removed, and the normalized list is limited to 32 candidates. Each timed iteration is reduced with rank MAX and the
candidate score is the median of those slow-rank samples. Equal scores select
the earlier candidate. `MoeEpAutotuneResult` reports `winner`, per-candidate
`latency_ms` and `samples_ms` as `MoeEpAutotuneCandidateResult` entries, and
`evaluated_candidates`.

Backward candidates may select different dgrad profiles. Candidate failure
remains fail-fast: if a selected profile violates a generic kernel resource,
layout, or capacity constraint, the sweep aborts instead of silently skipping
that candidate. The reported winner contains the canonical public tuning;
`group_hint=None` still resolves to the resident cluster count of the runtime
device, or to the preferred-cluster slot count when `mixed_cga=True`.
Inference and training-forward candidates may vary `scheduling`,
`fc2_bulk_store`, and `mixed_cga`; a candidate that violates a forward-kernel
constraint ends the sweep like any other candidate failure.

The sweep is fail-fast. Any validation, allocation, compile, launch, timing,
synchronization, or teardown error ends the whole sweep. An existing active
backend remains live while temporary candidates are searched, so candidate or
winner-validation failure leaves the operator's config/backend state
unchanged. This can temporarily require memory for the active backend and one
candidate backend. Failure while replacing/closing the active backend after a
winner has passed final validation is unrecoverable and poisons the operator.
Compiled candidate kernels remain in the process JIT cache. The production
sweep does not compare candidate outputs at runtime; supported candidates are
covered by the separate correctness suite.

Each method applies its own winner before returning and leaves the other two
tuning fields unchanged. Inference retains its warmed winner backend. Training
autotune closes candidate backends and leaves normal training preparation to
the caller. The compilation cache can avoid recompilation of the winner, but
does not remove prepare, workspace allocation, first launch, or warmup costs.
Both training methods and `prepare_training` use the immutable
`config.training_weight_storage_mode`; they do not accept a per-call storage
mode. Existing CUDA Graph executables are invalid after any winner change.

### Stateless MXFP8 training preparation

Preparation allocates one set of private instance resources. It is collective over
`ep_group` and must run outside CUDA Graph capture:

```python
requirements = op.prepare_training(
    device=None,  # current CUDA device; pass an explicit device for multi-GPU hosts
)
symmetric = op.training_symmetric_buffers()
```

`prepare_training` does not accept or bind weights. It returns a plain mapping
whose values are:

```text
(shape, stride, dtype, alignment_bytes)
```

The requirements mapping contains `output`, `fc1_preact`, `fc1_a`, `fc1_sfa`,
`valid_route_counts`, `expert_offsets`, `grad_activation`, `dprob`, `fc1_b`,
`fc1_sfb`, `fc2_a`, `fc2_sfa`, `fc2_b`, and `fc2_sfb`.

Buffers come from two places. `training_symmetric_buffers()` returns the
cuDNN-allocated `forward_input`, `forward_input_scale`, `backward_input`,
`backward_input_scale`, `output`, `grad_activation`, and `dprob` tensors for
the instance; quantize directly into the input pairs and bind the returned output
tensors in the public output bundles. The caller allocates the remaining
entries of the requirements mapping (or calls `op.alloc_training_forward_outputs()`
and `op.alloc_training_backward_outputs()` to construct properly bound and
strided bundles directly). For MXFP8 the symmetric output and gradients are
shared between bundles. Copy any results needed after the next call. BF16
training binds only the symmetric forward output and does not support
backward allocation. cuDNN validates exact shape, stride,
dtype, alignment, device, and non-aliasing before launch.

`device=None` binds the current CUDA device. An explicit CUDA device takes
precedence. Every later training tensor must use the bound device.

### MXFP8 native weight ABI

Forward and backward receive independent packs:

```python
from cudnn import (
    MoeEpNativeForwardWeights,
    MoeEpNativeBackwardWeights,
    MoeEpNativeWeight,
    MoeEpNativeWeightLayout,
)
```

Each `MoeEpNativeWeight` contains:

- `payload`: kernel-native FP8 data in the configured operand format;
- `scale`: contiguous Rubin-blocked E8M0 scales;
- `layout_id`: the exact versioned payload-and-scale layout.

Execution validates the `layout_id` and passes payload and scale pointers to
the kernel without transformation or retention. Eager calls may use different
weight addresses. CUDA Graph capture pins every referenced address until the
graph executable is destroyed.

Let `B(R, C) = round_up(R, 128) * round_up(C, 4)`. The native V1 contracts
are:

- forward FC1: payload `(E_local, H, 2I)`, stride `(2HI, 1, H)`, with
  gate/up 32-column strips; scale `(E_local, B(2I, H/32))`;
- forward FC2: payload `(E_local, I, H)`, stride `(IH, 1, I)`; scale
  `(E_local, B(H, I/32))`;
- backward W2-transpose: contiguous payload `(E_local, H, I)`; scale
  `(E_local, B(I, H/32))`;
- backward W1-transpose: contiguous payload `(E_local, 2I, H)`, with
  gate/up 32-row strips; scale `(E_local, B(H, 2I/32))`.

Every native scale tensor is contiguous E8M0. The corresponding
`MoeEpNativeWeightLayout` enum value is required; a compact or differently
swizzled scale tensor is rejected even when its element count matches.

When upstream does not already produce native weights, use caller-owned
staging:

```python
native_fw = op.pack_forward_weights(source_fw, out=forward_staging)
native_bw = op.pack_backward_weights(source_bw, out=backward_staging)
```

The equivalent standalone `pack_forward_weights` and `pack_backward_weights`
functions are also exported. Packing allocates nothing: every transformed
payload or scale is written to the supplied `MoeEpForwardWeightStaging` /
`MoeEpBackwardWeightStaging` bundle. These fallback packers consume logical
gate-then-up `MoeEpForwardWeights` / `MoeEpBackwardWeights` with compact
axis-1 scales; already interleaved, blocked producers should construct the
native packs directly instead of packing them again.

#### Discrete expert allocations

Training also accepts weights whose experts live in independent allocations.
Bind this compile-time ABI explicitly:

```python
from cudnn import (
    MoeEpNativeDiscreteBackwardWeights,
    MoeEpNativeDiscreteForwardWeights,
    MoeEpNativeDiscreteWeight,
    MoeEpNativeWeightStorageMode,
)

# Construct this op with
# training_weight_storage_mode=MoeEpNativeWeightStorageMode.DISCRETE.
requirements = op.prepare_training(device=device)

native_fw = MoeEpNativeDiscreteForwardWeights(
    fc1=MoeEpNativeDiscreteWeight(
        fc1_payload_ptrs, fc1_scale_ptrs,
        MoeEpNativeWeightLayout.FORWARD_FC1_GATE_UP_INTERLEAVED_32_V1,
    ),
    fc2=MoeEpNativeDiscreteWeight(
        fc2_payload_ptrs, fc2_scale_ptrs,
        MoeEpNativeWeightLayout.FORWARD_FC2_K_MAJOR_V1,
    ),
)
```

For E5M2, pass `operand_format=MoeFormat.MXFP8_E5M2` on each
`MoeEpNativeDiscreteWeight`. The pointer tables themselves contain only
addresses. The default format for discrete weights is E4M3.

Build the backward bundle analogously with
`MoeEpNativeDiscreteBackwardWeights` and the discrete-only
`BACKWARD_W2_DGRAD_NK_ROW_MAJOR_V1` and
`BACKWARD_W1_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1` layout IDs. These
IDs are intentionally distinct from the contiguous transpose IDs: the
upstream pointer-table kernel has no stride argument and interprets each
payload physically as row-major GEMM `(N, K)`.

The per-expert discrete payload contracts are:

- forward FC1: physical `(2I, H)` row-major, equivalent to the V1
  `(H, 2I)` K-major view; gate/up uses 32-column strips;
- forward FC2: physical `(H, I)` row-major, equivalent to the V1
  `(I, H)` K-major view;
- backward W2 dgrad: physical `(I, H)` row-major;
- backward W1 dgrad: physical `(H, 2I)` row-major, with gate/up 32-column
  strips along GEMM K.

The scale pointee contracts remain the matching atom-blocked V1 layouts
listed above. Each `payload_ptrs` and `scale_ptrs` value must be a contiguous CUDA
`torch.int64[E_local]` table. The table address must be 8-byte aligned; every
non-null pointee must be 256-byte aligned. MoeEP passes all four tables
directly to the kernel and never allocates, copies, or refreshes them.

Each pointee must describe one expert with the corresponding physical layout,
dtype, and complete storage extent. Pointer tables
cannot encode or prove those properties or pointee non-aliasing, so they are a
caller contract.
`validation_mode="strict"` checks non-null/alignment values eagerly and
requires the same live table object, address, and PyTorch version to be
validated before capture. Inference-mode tables without version counters are
revalidated on every eager call and rejected during strict capture.
`"trusted"` performs only structural table checks.

The caller owns the tables and all pointees through kernel completion. For CUDA Graph,
their addresses and allocations must remain live until the graph executable is
destroyed. In-place optimizer updates are allowed. Any weight reallocation
requires updating the table outside capture and warming up/capturing again;
do not modify a table concurrently with a launch on another stream.

Set `MoeEpConfig.training_weight_storage_mode` before constructing the
operator. Both training autotune methods and `prepare_training` consume that
single value, and every EP rank must configure the same mode.

### MXFP8 training forward

```python
from cudnn import MoeEpTrainingForwardOutputs

y = op.training_forward(
    activation,
    topk_idx,
    topk_weights,
    weights=native_fw,
    out=MoeEpTrainingForwardOutputs(
        output=y_out,
        fc1_preact=fc1_preact,
        fc1_a=fc1_a,
        fc1_sfa=fc1_sfa,
        valid_route_counts=valid_route_counts,
        expert_offsets=expert_offsets,
    ),
)
```

`activation` may be contiguous BF16/FP32 or an axis-1 MXFP8
`BlockScaledTensor`. To avoid input staging entirely, quantize directly into
the instance's `forward_input` and `forward_input_scale` views and build the MXFP8
input from `forward_input[:T]` and
`forward_input_scale[:T, :ceil_div(hidden_size, 32)]`. That logical scale view
has unit column stride and may keep the instance buffer's padded row stride;
training accepts it without copying. Routing metadata is still staged
privately.

The training forward always emits the FC1 preactivation, so `fc1_preact` is
required: the caller provides its destination and retains it through the
matching backward. `fc1_a`, `fc1_sfa`, `valid_route_counts`, and
`expert_offsets` are also required caller-owned destinations after
`prepare_training()`.

`output` is required and must be the instance's symmetric `output` buffer, which
the forward kernel writes directly. The return is a logical `(T, H)` view of
it.

### Backward and WGrad

```python
from cudnn import MoeEpTrainingBackwardOutputs

dx, dprob, operands = op.training_backward(
    grad_output,
    topk_idx,
    topk_weights,
    weights=native_bw,
    fc1_preact=fc1_preact,
    fc1_a=fc1_a,
    fc1_sfa=fc1_sfa,
    valid_route_counts=valid_route_counts,
    expert_offsets=expert_offsets,
    out=MoeEpTrainingBackwardOutputs(
        grad_activation=dx_out,
        dprob=dprob_out,
        fc1_b=fc1_b,
        fc1_sfb=fc1_sfb,
        fc2_a=fc2_a,
        fc2_sfa=fc2_sfa,
        fc2_b=fc2_b,
        fc2_sfb=fc2_sfb,
    ),
)
```

`grad_output` has the same BF16/FP32/MXFP8 input choices as forward. To avoid
staging, quantize it directly into the instance's `backward_input` and
`backward_input_scale` buffers and build the same logical prefix views
described for `forward_input`. `fc1_preact` and the four forward WGrad values
are required and passed explicitly because cuDNN does not retain the forward
output bundle.

`grad_activation` and `dprob` are required destinations, and both must be the
corresponding buffers from `training_symmetric_buffers()`; the backward
kernel writes them directly. `grad_activation` is BF16 and `dprob` is FP32.

All six backward WGrad fields are required. `operands` is always a
`MoeEpTrainingWgradOperands` containing non-owning views of the exact caller
buffers. The WGrad result is a fixed-capacity operand bundle, not dense
optimizer-ready weight gradients. Here `K_pool` is the fixed routed-token pool
capacity, not the model's top-k value:

- `fc1_b` remains gate/up-interleaved with shape `(K_pool, 2I)` and stride
  `(2I, 1)`;
- `fc1_a` is contiguous `(K_pool, H)` and `fc2_a` is contiguous
  `(K_pool, I)`, so both activations are directly usable in `dY.T @ X`;
- all four scale tensors are written in the final grouped-WGrad 128x4
  interleaved layout;
- no public compact scale, deinterleave copy, physical transpose, slot export,
  or scale-expansion kernel is used.

The fixed tensor extent is storage capacity, not a promise that every row is
defined. For local expert `e`, let `begin` be zero when `e == 0` and
`expert_offsets[e - 1]` otherwise; the expert's padded segment is
`[begin, expert_offsets[e])`, a multiple of 128 rows.

- The first `valid_route_counts[e]` rows of the segment carry routed data.
- The remaining rows of the segment are zero-contribution padding: their FP8
  payload is zero and every scale byte of the segment is finite (never the
  E8M0 NaN encoding `0xFF`). A consumer may therefore reduce over the whole
  padded segment.
- The capacity tail after `expert_offsets[-1]` holds unspecified data and
  scale values and must not be read.

`MoeEp.training_wgrad` (below) and the grouped WGrad API both derive each
expert's K extent from adjacent `expert_offsets`, so both consume these
operands directly.

### Rubin fused backward and WGrad

Set `enable_combine_wgrad=True` in `op.prepare_training(device=device)` on
every EP rank. Use `training_backward_with_wgrad` with the same forward
state and backward output buffers shown above, plus `wgrad_out` with dense,
row-major BF16 buffers of shapes `(E_local, H, 2I)` and `(E_local, I, H)`.
The method returns the active grad-activation and dprob views and overwrites
both weight gradients. Use the same CUDA stream for the forward and backward.
Warm the requested input geometry before CUDA Graph capture and keep the same
buffer addresses and token count during replay.

Fused training requires Rubin SM107, MXFP8 E4M3 operands, a CuTe DSL CUDA compiler version 13.4 or
later with Rubin TMA overrides, contiguous native weights, and
`drop_on_overflow=False`. Use up to eight EP ranks within one NVLink domain.
Hidden and intermediate sizes must be multiples of 512. Use `baseline + off`
or `rolling + rank` backward tuning with the default `token_back_mode`.
Prepare a separate instance for the standalone training path.

### Training WGrad

```python
from cudnn import MoeEpTrainingWgradOutputs

op.training_wgrad(
    operands,
    out=MoeEpTrainingWgradOutputs(
        fc1=grad_w1.transpose(1, 2),  # grad_w1: contiguous (E_local, 2I, H)
        fc2=grad_w2.transpose(1, 2),  # grad_w2: contiguous (E_local, H, I)
    ),
    accumulate=False,
)
```

`training_wgrad` computes `dW1[e] = fc1_a[e]^T @ fc1_b[e]` and
`dW2[e] = fc2_a[e]^T @ fc2_b[e]` for every local expert with the Rubin MXFP8
WGrad kernel, one launch per GEMM on the current stream. It reads the
`operands` returned by `training_backward` in place: no operand is copied,
transposed, re-padded, or rescaled, and no other kernel runs.

- `operands` must be the caller-owned buffers in the exact shapes, strides,
  dtypes, and alignments that `prepare_training()` returned; any other layout
  is rejected.
- `out` is a `MoeEpTrainingWgradOutputs` of BF16 or FP32 tensors in GEMM
  orientation: `fc1` is `(E_local, H, 2I)` and `fc2` is `(E_local, I, H)`.
  Each is either row-major in that shape (`MoeEpWgradLayout.GEMM_ROW_MAJOR`)
  or the transpose of a contiguous weight-oriented buffer
  (`WEIGHT_ROW_MAJOR`), as in the example. dW1 columns keep `fc1_b`'s
  32-column gate/up interleave, which matches the `GATE_UP_INTERLEAVED_32`
  source weights that training requires.
- `out` may instead be a `MoeEpTrainingDiscreteWgradOutputs` with CUDA
  `int64[E_local]` pointer tables `fc1_ptrs` and `fc2_ptrs`, one `dtype`, and
  one `layout`. Each pointer addresses one expert's dense `(H, 2I)` / `(I, H)`
  buffer (`GEMM_ROW_MAJOR`) or `(2I, H)` / `(H, I)` buffer
  (`WEIGHT_ROW_MAJOR`, the default), 16-byte aligned. Strict validation reads
  the tables once eagerly, like discrete weights, before graph capture.
- `accumulate=False` overwrites `out`; an expert without routed tokens gets
  zeros. `accumulate=True` adds the gradient to `out` (gradient accumulation
  across micro-batches); an expert without routed tokens is left unchanged.
- Each `(dtype, layout, storage, accumulate)` combination compiles once per
  process, at its first eager call. Run every combination eagerly before CUDA
  Graph capture; a first use during capture raises.
- Results are bitwise identical to the grouped WGrad API on the same
  operands, are bitwise reproducible across replays, and an expert's bytes do
  not depend on the other experts' routes.

The kernel issues Rubin TMA descriptor overrides with a residue tensor. Every
supported CUTLASS DSL, public `nvidia-cutlass-dsl` 4.8.0 and later, provides
them. If an installed DSL lacks them, `prepare_training()` still succeeds for
forward and backward, and `training_wgrad` raises `RuntimeError` naming the
missing capability; the grouped WGrad API remains available as the consumer
of `operands`. Blackwell has no vendored WGrad kernel, so
`training_wgrad` raises `RuntimeError` there in the same way.

The K tile equals the 128-row token padding, so no expert's reduction reads
past its segment, and every M and N tile is complete, so no TMA box is
clipped.

### MXFP8 training ownership and lifetime

- The caller owns all native weights, saved forward state, WGrad operands, and
  optional pack staging.
- cuDNN borrows caller-allocated tensors for one call and does not cache their
  Python objects or pointers. Buffers from `training_symmetric_buffers` stay
  cuDNN-owned for the `MoeEp` instance's lifetime.
- The caller must provide `fc1_preact` to forward and keep it live through the
  matching backward; cuDNN has no private preactivation fallback or workspace
  alias.
- Forward WGrad outputs, segment metadata, and backward WGrad outputs remain
  live until their WGrad consumer (`training_wgrad` or the grouped WGrad API)
  completes. `training_wgrad` destinations are caller-owned.
- cuDNN owns one set of local and NVSHMEM symmetric instance storage; only the documented
  input and final-output views are exposed to the caller.
- One `MoeEp` instance does not support overlapping GPU work. Prepare, warmup,
  eager calls, graph capture, and graph replay for that instance must use one
  CUDA stream and execute sequentially.
- The implementation does not bind or validate the stream. Python locking
  serializes host submission only, and graph replay bypasses Python; violating
  this contract may silently corrupt shared state or deadlock.
- Stable addresses do not imply result retention. A later call may overwrite
  the instance-owned symmetric output, grad-activation, dprob, routing, and
  finalizer storage. Consume or copy results before the next call.
- Applications requiring parallel resource isolation must create multiple
  `MoeEp` instances. The caller must still establish the same instance/graph
  launch order and required CUDA-event dependencies on every EP rank.
- All EP ranks must submit distributed forward/backward calls in identical
  order.
- Use the same wheel build on every rank in an EP group. For NCCL groups, bind
  each rank to its CUDA device before calling training preparation or training
  autotuning. This lets ranks exchange preparation errors before entering the
  NVSHMEM runtime.
- Concurrent replay of multiple graphs from one instance is unsupported,
  including replay on independent CUDA streams. For multiple instances on
  different streams, the caller must establish the same total device-execution
  order on every EP rank with explicit CUDA event dependencies; matching host
  submission order alone is insufficient.
- The caller owns forward/backward weight-version consistency.
- `MoeEp.close()` releases only private runtime resources and never clears or
  frees caller memory.

### Overflow

Overflow is private per-launch state. Each forward and backward applies the
`drop_on_overflow` policy before returning; there is no public overflow tensor
and no separate finalize step.

The transport kernel always discards routes beyond the receiving rank's pool
capacity and completes its ready/tail protocol. Each rank derives the same
group-wide overflow bit from the per-expert route totals already exchanged by
the router; no additional scalar collective is launched for this policy.

`drop_on_overflow=True` returns after that safe truncation. The default
`False` instead applies `torch._assert_async` after the communication protocol
has completed, so every EP rank reaches the same fatal decision without
leaving peers in a ready-counter wait. A real error-mode overflow can leave
every rank's CUDA context in a sticky error state; restart the whole EP worker
group rather than continuing or restarting only the receiving rank.

Results are numerically usable only when no overflow occurs. A launch that
overflows may raise or drop work according to `drop_on_overflow`, but its
returned values fall outside the supported correctness contract.

Private pre-reduction data and scale planes persist across launches and are
not cleared. Under dense, non-overflow routing every active
`(token, top-k slot)` is completely overwritten before reduction. Rows in
`[T, max_tokens_per_rank)` stay unspecified and must not be returned or
consumed.

### CUDA Graph capture

1. Collectively call `prepare_training()`. Bind `output` and, where
   applicable, `grad_activation` and `dprob` to the corresponding views in
   `training_symmetric_buffers()`. Allocate caller-owned destinations
   according to the returned requirements.
2. For [BF16 forward](#bf16-rollout-and-training-forward), provide versioned
   logical weights and allocate `fc1_preact` and `fc1_a`. Keep the weights
   unchanged through replay. For MXFP8, provide native weights.
3. Warm up each captured specialization eagerly. For MXFP8, include each
   captured backward and WGrad output combination.
4. Capture calls with the prepared bindings on the training stream.
5. Keep all captured input, output, saved-state, staging, and native-pack
   addresses stable until every referencing graph executable is destroyed.

If one instance is used to capture multiple training graphs, capture them
sequentially on the same CUDA stream and replay them sequentially on that same
stream. Concurrent replay is unsupported. All graphs share the instance-owned
symmetric buffers, so replaying a later graph may overwrite the earlier
graph's output, grad-activation, and dprob values.

The local token count `T` is fixed by the input shapes used during capture.
Every replay of that graph must use the same `T`, shapes, and addresses.
Tensor contents, routing, `valid_route_counts`, and `expert_offsets` may
change at those fixed addresses on each replay, but all routing IDs must stay
valid and dense because replay performs no value check. Eager invocations may
use a different `T` and replace addresses between calls, subject to the
configured capacity.

Private instance resources cannot grow during replay. Capacity changes require a
new operator preparation; caller-address changes require recapture.

## Execution support

The following limits describe MXFP8 execution. For BF16, FP4 and mixed
formats, use the [batch-invariant formats](#batch-invariant-formats) table
for the supported calls, dimensions and top-k placement.

- NVIDIA Rubin SM107 GPUs (compute capability 10.7): inference and training,
  including `training_wgrad`, backward standalone combine, and backward rank
  deduplication with `"baseline"` and `"rolling"`.
- For MXFP8, Blackwell SM100 supports ordinary training. Set
  `batch_invariant=True` for MXFP8 inference on SM100 and for both MXFP8
  inference and training on SM103.
  Both targets use the Blackwell training kernels. Backward requires
  epilogue combine and defaults to no rank deduplication. Enabling rank
  deduplication on Blackwell requires the DS3 preset on SM100 with the
  qualified EP4 workload, MXFP8 combine and `batch_invariant=False`.
  Unsupported backward transport modes raise `NotImplementedError`.
  Neither target has a vendored WGrad kernel.
- Other compute capabilities raise `NotImplementedError`.
- `CUTE_DSL_ARCH` must name the device's target (`sm_107a`, `sm_100a` or
  `sm_103a`, with or without the `a` suffix). When it is unset, MoeEp sets
  it from the device. A mismatched value raises `RuntimeError`.
- CUDA and PyTorch execution.
- `nvidia-cutlass-dsl[cu13]>=4.8.0`, provided by the package-wide required
  dependency except on Windows ARM64. The CuTe DSL and TVM-FFI runtime dependencies
  are excluded from the base installation on Windows ARM64, so the base install
  does not enable these kernels there. The kernels also check target support
  at runtime.
- Fused SwiGLU with contiguous expert sharding.
- `apply_topk_in_fc1=True`.
- `hidden_size` divisible by 128.
- `intermediate_size` divisible by 256.
- `top_k <= min(32, num_experts)`.
- `num_experts` divisible by the expert-parallel group size.
- An explicit positive `max_tokens_per_rank` no greater than 65536. The
  routing metadata stores the source token index in 16 bits.
- An expert-parallel group size no greater than 256. The routing metadata
  stores the source rank in 8 bits.
- `training_wgrad` is currently available on Rubin. It uses TMA descriptor overrides, which public
  `nvidia-cutlass-dsl` 4.8.0 and later provide. On a DSL without them the
  method raises and the rest of training remains available.

On Rubin the stateless training CUDA Graph path has hardware acceptance through EP32 when
all ranks are in one direct-P2P MNNVL peer-access domain. Beyond the 256-rank
routing-metadata bound, the Python capability layer does not impose an EP-size
ceiling; cross-MNNVL execution is not part of the validated support surface. This acceptance requires one identical total
device-execution order across all EP ranks. Unordered concurrent replay of
graphs from one instance is unsupported and must not be used. When separate
instances use separate streams, establish identical CUDA-event ordering on all
EP ranks; identical host submission order does not establish device order.

## MXFP8 data formats

`output_format` and `combine_format` take a `MoeFormat` enum value.
`operand_format` selects `MoeFormat.MXFP8` (E4M3) or, with
`batch_invariant=True`, `MoeFormat.MXFP8_E5M2`. Anywhere this page says a
tensor may be plain or block-scaled, the accepted Python type is
`MoeTensor`, which is `Union[torch.Tensor, BlockScaledTensor]`.

Inference activation and expert weights accept:

- BF16, FP16, or FP32 plain tensors, staged internally to MXFP8; or
- MXFP8 `BlockScaledTensor` values with logical block axis 1.

The current executable output format is BF16. The expert-combine path accepts
BF16 or MXFP8. Batch-invariant execution requires BF16 combine. For `compute_format=MoeFormat.NVFP4`,
`MoeEp(...)` and ungrouped `autotune_inference(...)` raise `NotImplementedError`.
With an explicit `ep_group`, `autotune_inference(...)` raises a collective
`RuntimeError` that includes the failing rank’s `NotImplementedError`.

MXFP8 training accepts contiguous BF16/FP32 or MXFP8 block-scaled activation and
gradient inputs. Execution weights use the configured E4M3 or E5M2
payload and blocked E8M0 scale layouts. The Rubin `training_wgrad` and
`training_backward_with_wgrad` operations require E4M3. With E5M2, use
`training_backward` to produce the gradients and WGrad operands.

### NVFP4 MegaMoE training contract (SM100 family)

When `MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, fc1_weight_layout=MoeEpFc1WeightLayout.GATE_THEN_UP, ...)`
is prepared via `prepare_training(device=...)` on an SM100-family GPU (compute
capability `10.x`, with CuTe DSL compiler ≥ CUDA 13.4 on SM107), the following
requirements apply.

- Keep `MoeEpConfig.batch_invariant=False` (the default), including on SM103.
  NVFP4 training rejects `batch_invariant=True` during setup.

- **Forward paths, stability tiers & geometry**:
  - `nvfp4_fused_forward=False` (**default**): uses the stateless
    exact current-scaling unfused NVFP4 path requiring `H` and `I` divisible by 32
    and logical `MoeEpNvfp4ForwardWeights` (allocating full routed-capacity
    `fc1_a`/`fc1_sfa`). With automatic norms, the GPU computes
    current scales for `X` and `dY` across ranks, `A` per local expert, and `dGU`
    across local experts. With `dgu_norm=None` and `I % 256 == 0`, backward packs
    FP32 `A` directly from `fc1_preact` for FC2 WGrad in one quantization. No `MoeEpNvfp4ScaleState` is needed (passing `scale_state`
    raises `ValueError`).
  - `nvfp4_fused_forward=True` (**experimental**): uses the fused TRT-derived Blackwell
    MegaMoE forward requiring `H` and `I` divisible by 128, `top_k <= 16`, and
    `experts_per_rank <= 256`; accepts either experimental `MoeEpNvfp4FusedForwardWeights`
    (TRT-native 16-row gate/up interleaved payload with `F8_128x4` scales via
    `from_master_2d`, `from_logical`, or `from_trtllm`) or logical K-packed
    `MoeEpNvfp4ForwardWeights`. Both `from_master_2d` constructors accept either
    3D `[E, 2I, H]` / `[E, H, I]` CUDA tensors or per-expert sequences (including
    `torch.nn.ParameterList`) of `E` 2D CUDA tensors `(2I, H)` / `(H, I)`. Each
    sequence must use one dtype and device. Adjacent, contiguous expert slices
    in order share a 16-byte-aligned slab without copying. Separate allocations,
    reordered, misaligned or lazy-negative slices and non-contiguous views
    use a temporary stack. The factories stage one projection at a time.
- **Workspace per prepared instance and rank**. Let `P` be the resolved
  `physical_recv_pool_rows`, including tile padding. Unfused training with
  `dgu_norm=None` retains BF16 `dGU[P, 2I]` (`4 * P * I` bytes) and FP32
  `dprob[P]` (`4 * P` bytes) between backward passes. For 32,768 tokens per
  rank, top-8 routing, EP8 and `I=3072`, the unpadded 2,097,152 rows alone
  need **24 GiB per rank for dGU**. Budget separately for padding, the forward
  record, outputs, weights and other scratch. Grouped automatic FC1 scaling
  also stores `P` FP32 routing weights. Direct packing avoids a separate full
  FP32 `A` buffer. Windowing bounds grouped WGrad operands only. Neither a
  minimal inline output bundle nor record compaction shrinks the plan's
  full-capacity buffers.
- **Host synchronization**. Scale reductions, delayed history updates and the
  automatic RNG counter run on the GPU without a host readback. The default
  `validation_mode="strict"` reads back the validity check for nonempty
  expert IDs in both eager forward and backward. Each read synchronizes the
  host. Use `validation_mode="trusted"` only when the caller guarantees valid
  routes. During CUDA Graph capture the ID check is
  skipped, so every replay must also receive valid IDs. Prepare and warm up
  the intended paths before capture. The synchronization claim excludes
  setup, warmup and explicit record compaction.
- **Inputs**: `activation` and `grad_output` must be BF16 `torch.Tensor` of shape
  `(T, H)` (misaligned contiguous views are safely staged); `topk_idx` is
  contiguous `int32` `(T, K)` and `topk_weights` is contiguous `float32` `(T, K)`.
- **Forward output bundle & compaction**: `prepare_training()` returns contracts
  for `output`, `fc1_a`, `fc1_sfa`, `route_slots`, `valid_route_counts`,
  `expert_offsets`, and `activation_norms`, plus `fc1_preact`, `saved_a`, and
  `saved_sfa` when `recompute_fc1=False`. Call `op.alloc_training_forward_outputs()`
  and `op.alloc_training_backward_outputs(inline_wgrad=...)` to allocate matching
  bundles without inspecting requirements manually. `compact_training_record(record)` trims
  a live NVFP4 forward record to its active routed tiles (at least 1 tile / 256
  rows); it performs a D2H sync on `expert_offsets[-1]`, raises `RuntimeError`
  during CUDA Graph capture, and raises `ValueError` on MXFP8 instances.
- **FC1 ring & recomputation**: `fc1_ring_slots=None` (the default) automatically
  enables the bounded FC1 ring (`max(32, min_ring + 8)` token blocks) whenever
  `nvfp4_fused_forward=True`, `fc1_ring_overlap=True`, and the ring shrinks the
  worst-case intermediate pools; pass `fc1_ring_slots=0` to explicitly disable
  the ring or a positive integer to request a minimum ring size. Setting
  `fc1_ring_overlap=False` disables the ring when `fc1_ring_slots=None` and
  rejects `fc1_ring_slots > 0` or non-zero `CUDNN_NVFP4_FUSED_RING_BLOCKS`.
  `recompute_fc1=True` requires `nvfp4_fused_forward=True`; when enabled,
  `prepare_training()` omits `fc1_preact`, `saved_a`, and `saved_sfa` from the
  required forward bundle (supplying non-`None` tensors raises `ValueError`),
  and `training_backward()` requires `forward_weights` to recompute FC1
  preactivations on the fly, packing the recomputed FP32 gated activations
  directly into token-axis NVFP4 for FC2 WGrad (single quantization without a
  feature-axis NVFP4 round-trip).
- **Training autotuning** is unavailable for NVFP4. Both `autotune_training_forward`
  and `autotune_training_backward` raise `NotImplementedError` locally or a
  collective `RuntimeError` with an explicit `ep_group`.
- **Backward, inline WGrad, & autograd (`training_backward` / `nvfp4_moe_ep_apply`)**:
  `weights` is a `MoeEpNvfp4BackwardWeights` pack containing K-packed transposed
  weights `w1_transpose` `[E_local, H, 2I]` and `w2_transpose` `[E_local, I, H]`
  plus positive FP32 scalar or 1-element CUDA tensor norms `w1_norm` / `w2_norm`
  (disjoint from writable outputs). Each transpose carries its scale layout.
  `BlockScaledTensor.dequantize()` restores F8_128x4 scales to logical order
  when the fused factory produces a swizzled pack. Under
  `compute_format=MoeFormat.NVFP4`, all six quantization scales (`input_norm`,
  `fc1_norm`, `dy_norm`, `dgu_norm`, `x_wgrad_norm`, `a_wgrad_norm`) default to
  `None` (automatic GPU-side scaling). Use
  `MoeEpDataPathConfig.nvfp4_training()` for the default stateless exact
  current-scaling preset (`nvfp4_fused_forward=False`, stochastic rounding,
  16-point WGrad RHT, and exact current scaling on `X`, `A`, `dY`, and `dGU`).
  Pass `nvfp4_fused_forward=True` together with experimental `MoeEpNvfp4ScaleState`
  to opt into the experimental fused MegaMoE + delayed-scaling path.
  Explicit positive floats override any scale; `input_norm="weights"` /
  `fc1_norm="weights"` keep the static checkpoint scales stored on the weight
  pack.

  ```python
  from cudnn.moe_ep import MoeEpDataPathConfig, MoeEpNvfp4ScaleState

  # Default production-ready stateless exact current scaling (no ScaleState needed):
  data_path = MoeEpDataPathConfig.nvfp4_training()

  # Experimental fused MegaMoE + delayed scaling:
  fused_data_path = MoeEpDataPathConfig.nvfp4_training(nvfp4_fused_forward=True)
  scale_state = MoeEpNvfp4ScaleState.create(experts_per_rank, device="cuda")
  ```

  Automatic `input_norm` targets `672 / max(abs(X))` across EP ranks via
  symmetric memory (with runtime decoupling of `fc31_alpha`; scalar-fallback
  unfused shapes with `H % 128 != 0` or `I % 128 != 0` gather `X` via
  `all_gather`). Automatic
  `fc1_norm` uses exact two-pass per-expert current-scaling on unfused forward
  (`nvfp4_fused_forward=False`) and experimental Level-1 current-scaling plus
  Level-2 per-expert delayed scaling (`MoeEpNvfp4ScaleState`, recorded via
  warp-reduced NaN/Inf-guarded epilogue `atomicMax`, skipping cold 0-token
  experts, with analytic cold-start when `scale_state` is omitted or
  uninitialized) on fused forward (`nvfp4_fused_forward=True`).

  Automatic `dy_norm` targets `672 / max(abs(dY))` and uses `1.0` for a zero
  maximum. On EP8 each rank publishes one FP32 maximum alongside its
  gradients using the existing input barrier. Ranks with no tokens publish
  zero. Each expert rank reads all eight values from symmetric memory, so
  automatic scaling needs no additional barrier or NCCL collective.

  On the default unfused path (`nvfp4_fused_forward=False`), automatic `dgu_norm`
  runs exact two-pass current scaling (`672 / max(abs(dGU))` computed in FP32
  from SwiGLU backward and finalized on GPU before packing
  BF16 `dGU` for FC1 dgrad and WGrad, while packing single-quantized FP32 `A`
  directly for FC2 WGrad when `I % 256 == 0`). On EP8, exact `dgu_norm` is
  computed rank-locally over each rank's local experts without requiring any
  cross-rank barrier or collective (each rank unscales `dX` before returning it
  to peers, and `dW1` is rank-local). On the experimental fused path
  (`nvfp4_fused_forward=True`), automatic `dgu_norm` uses single-pass delayed
  scaling when a per-layer `MoeEpNvfp4ScaleState` is supplied to
  `training_backward()` (or `nvfp4_moe_ep_apply()`), recording the observed
  layer-wide finite `max(abs(dGU))` in `scale_state.dgu_amax_history` and
  updating `scale_state.dgu_norm_const` asynchronously on GPU
  (`672 / (headroom * max)`), falling back on cold start to `dy_norm` (or
  `dy_norm * w2_norm / (672 * sqrt(H))` for tensor `w2_norm`, scaled by
  `sqrt(min(fc1_norm) / 672)` when `fc1_norm=None`) before clamping to
  `[2**-30, 2**30]`.
  Each delayed history keeps the last `history_len` positive finite maxima
  independently, oldest first. A cold expert or zero maximum leaves its
  history and norm unchanged. The two cursors count update calls, including
  skipped observations.

  Automatic `x_wgrad_norm` and `a_wgrad_norm` use the recorded input norm
  and minimum FC1 norm among routed experts respectively, each divided by
  four when `rht_wgrad=True`. On the unfused path automatic FC1 scaling
  assigns `2**30` to zero weighted activations so these experts cannot
  reduce the shared WGrad norm. A route with zero probability still
  contributes to the probability gradient. Automatic scales are clamped to
  `[2**-30, 2**30]`. A fixed scale can still underflow on small gradients.

  `stochastic_rounding=True` accepts integer `rng_seed` in `[0, 2**31 - 1]` and
  optional `rng_offset` (`None` by default, auto-advancing a GPU counter on each
  call and CUDA Graph replay), and `rht_wgrad=True` applies the 16-point Random
  Hadamard Transform (`rht_sign_mask`, default `0xB4D2`) on WGrad operands.
  `dw1` and `dw2` (and `w1_main_grad`/`w2_main_grad` in `nvfp4_moe_ep_apply`)
  accept either contiguous 3D FP32 tensors or per-expert `Sequence[Tensor]`
  slices. Each slice must be contiguous, 16-byte aligned and free of a lazy
  negative view. Ordered slices of one contiguous slab need no sequence
  staging. Other sequences lazily allocate a reusable FP32 pair on the plan
  (`12 * E_local * H * I` bytes). Warm up this path before graph capture.
  Autograd binds the tensors at forward time. Keep their storage valid
  through backward. Passing
  `out=None` to NVFP4 `training_backward()` auto-allocates a fresh bundle via
  `op.alloc_training_backward_outputs(inline_wgrad=(dw1 is not None))` (a minimal
  `grad_activation`/`dprob` bundle when `dw1` and `dw2` are supplied, or the full
  deferred-WGrad bundle when omitted). When WGrad runs inline (`dw1` and `dw2`
  supplied), `out` may also explicitly omit all eight WGrad operand buffers
  (`MoeEpTrainingBackwardOutputs(grad_activation=..., dprob=...)`),
  writing K-grouped operands directly into the plan workspace and returning
  `operands=None` (used automatically by `nvfp4_moe_ep_apply` when
  `backward_out=None`; on scalar-fallback shapes where `fused_grouped_out=False`,
  warm up minimal inline backward once before CUDA Graph capture). In
  `nvfp4_moe_ep_apply`, either supply both `forward_weights` and
  `backward_weights` together or omit both to auto-quantize master weights via
  2D 16x16 block scaling; `grad_output` is cast to contiguous BF16 and returned
  gradients are cast back to input dtypes; passing `w1_main_grad`/`w2_main_grad`
  writes gradients directly into FP32 main-grad buffers (returning `None` for
  weight grads) and is required for `accumulate_wgrad=True`; reusable
  `forward_record` storage is lease-checked against overlapping unfinished
  microbatches (including shallow dataclass copies) and post-overwrite
  retained-graph replay. NVFP4 `training_backward()` validates arguments and
  buffers rank-locally before EP8 communication and provides no coordinated
  cross-rank retry guarantee; callers must ensure every rank passes valid
  matching buffers before entry.
- **Deferred / scheduled WGrad (`training_wgrad`)**: accepts either
  `out=MoeEpTrainingWgradOutputs(fc1, fc2)` (returning `out`; each contiguous in
  `GEMM_ROW_MAJOR` `(E_local, H, 2I)` / `(E_local, I, H)` or zero-copy transposed
  `WEIGHT_ROW_MAJOR` views) OR direct contiguous 16-byte-aligned non-negative-view
  FP32 master-layout buffers `dw1` `(E_local, 2I, H)` and `dw2` `(E_local, H, I)`
  or the equivalent per-expert sequences described above (returning `None`). In-place TMA accumulation is controlled via
  `accumulate=True` (or NVFP4 alias `accumulate_wgrad=True`; passing
  `accumulate=True` with `accumulate_wgrad=False` raises `ValueError`, and
  accumulation must be warmed up once before CUDA Graph capture). NVFP4-only
  arguments (`dw1`, `dw2`, `accumulate_wgrad`) are rejected on MXFP8 instances.
  Keep the returned NVFP4 operands and their `encoding_norms` together until
  WGrad completes. Each automatic scale is a snapshot from that backward
  call, so a later backward with separate output buffers can use different scales.
  Windowed deferred and inline WGrad use the same FP32 accumulation boundaries,
  including partial groups at the end of a skewed routing window.
- **EP1 / EP8 collectives**: EP1 or a single EP8 NVLink domain is supported;
  environment overrides (`CUDNN_NVFP4_FUSED_GATHER_CLUSTERS`,
  `CUDNN_NVFP4_FUSED_COMBINE_DEDUP`, `CUDNN_NVFP4_FUSED_HINT`,
  `CUDNN_NVFP4_FUSED_RING_BLOCKS`) are validated and exchanged during
  `prepare_training()` preflight so mismatched or malformed overrides fail
  symmetrically across ranks.

## Tensor contracts

Let:

- $T$ be the local token count;
- $H$ be `hidden_size`;
- $I$ be `intermediate_size`;
- $K$ be `top_k`;
- $E_{\mathrm{local}}$ be the local expert count.

Inference uses:

- `activation`: `(T, H)`;
- `topk_idx`: `(T, K)`, Int32 or Int64, with every value in `[0, E)`;
- `topk_weights`: `(T, K)`, floating point;
- FC1 weights: `(E_local, H, 2I)`;
- FC2 weights: `(E_local, I, H)`;
- output: `(T, H)`, BF16.

All inference tensors must reside on one device, and the local token count must
satisfy `T <= max_tokens_per_rank`.

Stateless MXFP8 training uses:

- `activation` and `grad_output`: contiguous `(T, H)`, BF16, FP32, or MXFP8;
- `topk_idx`: contiguous `(T, K)`, Int32;
- `topk_weights`: contiguous `(T, K)`, FP32;
- independent forward and backward native weight packs with exact versioned
  `layout_id` values;
- required forward `output`, the instance's symmetric buffer: `(T, H)`, BF16;
- required caller-owned `fc1_preact`, written by training forward and retained
  through the matching backward;
- required `grad_activation`, the instance's symmetric buffer: `(T, H)` view of a
  capacity buffer, BF16;
- required `dprob`, the instance's symmetric buffer: source-order `(T, K)`, FP32;
- required caller-owned WGrad saved state and a fixed-capacity
  `MoeEpTrainingWgradOperands` bundle.

All dynamic training tensors must reside on one device and satisfy
`T <= max_tokens_per_rank`.

The backend may use `-1` internally to mask private capacity rows after `T`;
that sentinel is not part of the public input. Persistent pre-reduction data
and scale planes are not cleared between launches. Correctness relies on every
non-overflow active `(token, k)` route completely overwriting its plane before
top-k reduction. Physical rows in `[T, max_tokens_per_rank)` are unspecified
and must not be returned or consumed.

## Expert-parallel communication

EP2+ execution requires:

- an initialized NCCL process group;
- `nvshmem4py` and usable NVSHMEM libraries;
- direct peer access among every pair of participating ranks; and
- consistent rank ordering, buffer schemas, tuning, instance selection, and launch
  ordering across the group.

`physical_recv_pool_rows` is the exact physical receive-pool capacity in token rows,
including per-expert padding.

When omitted it resolves once to a 128-row-aligned canonical capacity covering
the worst-case inference and training padding policies. For one padding block,
the required rows are:

```text
raw      = ep_size * max_tokens_per_rank * top_k
active   = min(experts_per_rank, raw)
capacity = (active + (raw - active) // token_padding_size) * token_padding_size
```

`raw` above is the unbounded raw-route limit; the padded capacity is
deliberately not the same as rounding that route count once.

An explicit capacity `P` must satisfy `P % 128 == 0`. For each operation
padding policy, the frontend resolves the largest logical route limit `L`
bounded by `raw` whose worst-case padded requirement is at most `P`. The
kernel receives `L` and exact `P` independently, so overprovisioned tail rows
remain part of the strict tensor/workspace ABI without becoming work items.
Because `L` is conservative, a favorable expert distribution that would in
fact fit in `P` can still be refused. On
overflow the launch may raise or drop work according to `drop_on_overflow`,
and its numerical outputs are not guaranteed usable.

For the qualified DS3 workload, the backward kernel requires the exact
logical route limit

```text
logical = ep_size * max_tokens_per_rank * top_k
        = 4 * 4096 * 8
        = 131072
```

Per-expert padding expands that limit to a physical receive pool of `131968`
rows. Therefore public `physical_recv_pool_rows` must be omitted (automatic)
or set to a 128-row-aligned value of at least `131968`; `131072` is the
kernel's logical limit and is not a valid public physical-pool spelling for
DS3. Larger physical pools are accepted as exact ABI capacity. Training
forward and backward both use logical `L=131072`.
