# Mixture of Experts with Expert Parallelism

The MoeEP operation fuses token routing, expert computation, and
expert-parallel communication. Global experts are sharded contiguously across
the ranks of an expert-parallel process group.

Use the same `cudnn.MoeEp` API for ordinary and batch-invariant execution.
Set `MoeEpConfig(batch_invariant=True, ...)` to enable batch invariance.
Call `op(...)` for rollout. For training, call `op.prepare_training(...)`
once and use `op.training_forward(...)` to also save auxiliary outputs.
The call selects the role internally. See [batch-invariant formats](#batch-invariant-formats)
for the supported combinations.

- `MoeEp.__call__` and `warmup` for inference;
- `prepare_training`, `training_forward`, `training_backward`, and
  `training_backward_with_wgrad` (Blackwell W4A8 inline WGrad and Rubin fused
  combine-WGrad) for training.

MXFP8 and W4A8 training are stateless with respect to caller tensors. The operator retains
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

The `comm` extra supplies the default NVSHMEM backend for EP2+. See
[Execution support](#execution-support) for the hardware and DSL floor, and
[Expert-parallel communication](#expert-parallel-communication) for what EP2+
requires at runtime.

## Operation

Let $x_t \in \mathbb{R}^{H}$ be token $t$, $e_{t,k}$ its $k$-th
selected global expert, and $p_{t,k}$ the corresponding routing weight.
By default, each expert splits the FC1 result into gate and up projections.
For a single projection, see [BF16 pointwise experts](#bf16-pointwise-experts).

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
- `"rank_dedup"` adds rank input deduplication and asynchronous token-in
  flags to the `"rolling"` schedule. The original `"ds3_ep4_pattern"` spelling
  remains a compatible alias and shares its kernel cache entry.

The tuned defaults of `"rolling"` and `"rank_dedup"` depend on the
architecture:

- On Rubin SM107 both use M16 traversal for supported shapes. Compile for
  `sm_107a`, the default when `CUTE_DSL_ARCH` is unset. On this target all
  three profiles use scaled FP8 conversion with E8M0 scales, including
  `"baseline"`. This can change rounding relative to earlier releases.
- On Blackwell SM100 and SM103 both keep the portable FP8 conversion and
  `"rolling"` keeps M1 traversal. `"rank_dedup"` (alias `"ds3_ep4_pattern"`)
  supports both BF16 and MXFP8 combine for MXFP8 E4M3 and W4A8
  (`MoeFormat.MXFP4_MXFP8`) on SM100 and SM103 when `intermediate_size <= 3840`
  and full receive capacity fits within the 22-bit route fields. For
  unsupported workloads, `prepare_training()` raises `NotImplementedError`.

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

The EP process group determines the rank count for all profiles. The
kernel checks resource, layout, routing capacity and format constraints.
Both contiguous and discrete native backward weights are supported.

`"rolling"` and `"rank_dedup"` both publish dFC2 progress through a ready
mask of at most 30 bits, two for each 256-column tile of the intermediate
dimension, so both profiles require `intermediate_size <= 3840`. This limit is
the same on Rubin SM107 and Blackwell SM100. For a larger `intermediate_size`,
`prepare_training()` raises `ValueError` on every rank, because the check
depends only on the configuration that all ranks share. Use `"baseline"` for
such models.

`"rank_dedup"` owns its scheduling and transport preset fields. It requires
`token_back_mode="epi_warps"`, rank input deduplication,
`token_in_flag_batch=1`, and `group_hint=None`.
The default `epi_flag_batch=(1, 1)` is treated
as handing that field to the preset and is canonicalized to `(4, 2)`;
explicit `(4, 2)` is equivalent. Other values are rejected instead of
creating a custom preset.

### Backward combine and dispatch

Training backward defaults to `token_back_mode="epi_warps"`. On Rubin SM107,
`"standalone_warps"` uses dedicated warps to return the per-route input
gradients for combine. Both combine modes support the `"baseline"` and
`"rolling"` profiles.

`input_dedup_mode="rank"` allows backward dispatch to fetch one input per
source token and destination rank when several experts on that rank use it.
Use `"off"` to disable deduplication. Omitting the field or passing `None`
selects the profile default, which is `"rank"` for `"rank_dedup"` and
`"off"` for the other profiles. The `"rank_dedup"` preset requires `"rank"`.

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
- On Blackwell SM100 and SM103, `scheduling="phase_interleave"` requires
  `token_back_mode="epi_warps"`. Uncapped W4A8 training with the default
  flag batch uses rank deduplication when the padded routes fit the
  kernel's 22-bit field. Mixed-CGA launches are unavailable and FC2 bulk
  stores require MXFP8 combine.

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

All rows use BF16 combine. Output defaults to BF16. Only
[BF16 pointwise experts](#bf16-pointwise-experts) also support FP32 output.
The size columns give the required
multiples of `hidden_size` and `intermediate_size`. Unless indicated, these
formats run on SM100, SM103 and SM107. SM107 requires a CuTe DSL CUDA
compiler of at least 13.4. Use equal contiguous expert shards,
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
bit for fixed token inputs, ordered routes, weights, activation function,
clamp, top-k placement, output format,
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
FC1 outputs, with alternating 16-column gate and up strips for gated experts. Both use padded
local expert segments. Leave all other auxiliary fields unset. BF16
supports forward only. Backward, WGrad, native packing, discrete weights
and explicit autotuning require MXFP8.

#### BF16 pointwise experts

For a single FC1 projection, replace the data path in the BF16 example
above and supply `fc1` of shape `(E_local, H, I)`. Keep `fc2` of shape
`(E_local, I, H)`. Use the default `fc1_weight_layout` and leave
`gate_up_clamp` unset. The kernel reads the projection without interleaving.

```python
pointwise_config = replace(
    bf16_config,
    data_path=MoeEpDataPathConfig(
        operand_format=MoeFormat.BF16,
        act_func="tanh_clamp_srelu_act",
        tanh_clamp_scale=16.0,
        output_format=MoeFormat.FP32,
    ),
)
```

The kernel rounds the FC1 result to BF16. Training saves that value in
`fc1_preact` with one column per intermediate feature. Choose `act_func`
to control how the kernel transforms this value before scoring.

| `act_func` | Transform |
| --- | --- |
| `"identity"` | Pass the FC1 result through unchanged. |
| `"srelu"` | Square the positive part in FP32 and round to BF16. |
| `"tanh_clamp_srelu_act"` | Compute `s * tanh(x / s)` in FP32, round to BF16, then apply squared ReLU as above. Only this option takes `tanh_clamp_scale=s`, a required positive finite FP32 value. |

All three require `apply_topk_in_fc1=True`. The kernel multiplies the
activation by the FP32 routing weight and rounds to BF16 before FC2.
It sums the BF16 route results in FP32 in the original top-k slot order.
`output_format=MoeFormat.FP32` keeps that sum. The default rounds it to BF16.

### Routing contract

Inference and training require dense routing: `topk_idx` has shape `(T, K)`
and every value must be a global expert ID in `[0, num_experts)`. Negative
IDs, including the conventional `-1` dropped-route sentinel, are not
supported. Private fixed-capacity staging may use `-1` after row `T`; callers
never pass or consume that tail.

`validation_mode="strict"` (the default) checks expert-ID values during eager
execution and warmup. `"trusted"` skips that device-value check and relies on
the caller. `"async"` checks CUDA expert IDs on device during both eager
execution and graph replay; an invalid ID in async mode triggers a device
assertion on the submitting rank before transport, so use a launcher that
restarts the entire EP worker group on failure and debug malformed routing
with `"strict"` first. Structural shape, dtype, device, capacity, aliasing,
and output checks stay enabled in all modes. Under `"strict"` and `"trusted"`,
CUDA Graph capture and replay perform no semantic routing validation, so
routing contents updated at captured addresses must continue to satisfy the
same dense contract. A tensor first seen during capture still needs its first
strict eager check.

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
    fc1_weight,       # (E_local, H, 2I) gated or (E_local, H, I) pointwise
    fc2_weight,       # (E_local, I, H)
    topk_idx,         # (T, K), global expert IDs in [0, E)
    topk_weights,     # (T, K)
)                     # (T, H), BF16 by default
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
entries of the requirements mapping. cuDNN validates exact shape, stride,
dtype, alignment, device, and non-aliasing before launch.

Reserve both symmetric input buffers for the corresponding phase. For
in-place MXFP8 input, use the data and scale views together, starting at
their original addresses and preserving the padded scale row stride.
Otherwise supply both from external storage. Even with external inputs,
the operation stages data into these buffers. Do not reuse either region
for routing tensors, weight data or scales, saved tensors, or destinations.
This restriction applies to ordinary and shared forward, backward, and
Combine–WGrad in both strict and trusted mode.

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

- `payload`: kernel-native FP8 data or packed MXFP4 bytes for W4A8;
- `scale`: contiguous Rubin-blocked E8M0 scales;
- `layout_id`: the exact versioned payload-and-scale layout.

Execution validates the `layout_id` and passes payload and scale pointers to
the kernel without transformation or retention. Eager calls may use different
weight addresses. CUDA Graph capture pins every referenced address until the
graph executable is destroyed.

Let `B(R, C) = round_up(R, 128) * round_up(C, 4)`. The native MXFP8 V1 contracts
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

#### W4A8 training on Blackwell

##### PyTorch training

`cudnn.MoeEpW4A8` wraps the existing MegaMoE training kernels in a
`torch.nn.Module`. Configure contiguous expert storage and
`operand_format=MoeFormat.MXFP4_MXFP8`. The example assumes initialized
NCCL and one process per GPU. Every rank must use the same collective order.

```python
import torch
import torch.distributed as dist
import cudnn

model = cudnn.MoeEpModelConfig(num_experts=256, hidden_size=7168, intermediate_size=2048, top_k=8)
with cudnn.MoeEpW4A8.from_model(
    model, max_tokens_per_rank=4096, ep_group=dist.group.WORLD, device="cuda"
) as experts:
    # Load the local shard before the first forward if resuming.
    experts.prepare()
    optimizer = torch.optim.SGD(experts.parameters(), lr=0.00005)
    for microbatches in steps:
        optimizer.zero_grad(set_to_none=True)
        with experts.accumulate_gradients():
            for x, ids, probabilities, dy in microbatches:
                experts(x, ids, probabilities).backward(dy)
        optimizer.step()
```

`from_model` selects BF16 masters by default, interleaved FC1 storage,
BF16 combine, async ID checks and a phase-interleaved forward. It uses
`rank_dedup` DGrad if the actual padded pool can cover every route and
the route metadata fits. Otherwise it uses rolling DGrad. Above I = 3840
the ready mask requires baseline DGrad. The explicit `MoeEpW4A8(config, device=..., dtype=...)` constructor
keeps the supplied validation and layout. Windowing uses rolling DGrad when the physical pool is too small for rank deduplication.

- `capacity_factor=None` supports every route from every rank. A finite factor of at least 1 requests a guarantee of
  `ceil(factor * max_tokens_per_rank * top_k)` incoming routes per rank,
  capped at the full topology. Rounding for 128-row expert padding may
  increase that guarantee. Check `experts.receive_capacity` for the effective
  limit and `experts.physical_recv_pool_rows` for allocated rows. Use the same
  factor on every rank. Choose a bound only if the router can meet it. A real
  [overflow](#overflow) is fatal with this preset.
- Pass contiguous BF16 or FP32 `x`, int32 expert IDs and FP32 routing
  probabilities. The adapter produces an owned BF16 output. It copies
  activation and routing gradients out of shared symmetric buffers and
  materializes noncontiguous upstream gradients as needed. Gradients reach
  the master weights directly through the MXFP8 WGrad path. Double backward
  is unsupported.
- The first eager call prepares collectively if needed. A pair of native
  weights stays allocated until `close()`. By default PyTorch version counters,
  storage addresses and parameter identity detect optimizer updates and
  checkpoint loads. Call `invalidate_weights()` after external writes that
  bypass those counters. `refresh_weights()` regenerates both orientations
  immediately. `is_first_microbatch=True` forces refresh, and `False` checks
  for valid cached weights before reuse. Use the same policy on every rank.
- Multiple pending forwards may share one unchanged cache. They each own
  the saved activations and routing metadata. Finish their backwards before
  refreshing or updating weights. Serialize on one stream, keep the same
  device after preparation, and close collectively after completing all work.

##### Scaling the EP group

Pass any compatible EP process group to `from_model`. Group-relative ranks
determine the local expert shard, peer table and routing. A subgroup can use
non-contiguous global ranks. The group size must divide the
global expert count evenly. The kernel specializes for group size and shape and receives the
rank and peer addresses at launch. Rebuild the config and prepare a new
instance for a different group. Reshard weights and optimizer state when
changing the partition.

The current transport requires one peer-addressable NVLink domain. On a
multi-host NVLink fabric, configure NVSHMEM and peer mappings across the
whole group. Separate NVLink islands connected only by a network require a
different transport. A missing peer mapping on one rank fails preparation
across the group before the first device barrier.

To validate the live group, launch the distributed W4A8 tests from
`test/python` on every node. Use one process per GPU and a common
rendezvous address. The product of node count and processes per node
is the EP size. Set the node rank separately on each host.

```bash
python -m torch.distributed.run --nnodes="$NNODES" --node-rank="$NODE_RANK" \
    --nproc-per-node="$GPUS_PER_NODE" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    -m pytest -q -s -m L1 moe_ep/test_moe_ep_multinode.py -k w4a8
```

The all-peer test sends a distinct 32-token block to each expert owner
and checks outputs and gradients against an independent NCCL exchange
with local expert execution. Confirm that the tests ran on every rank.
A skipped test or a successful kernel compilation cannot verify peer access.

For lower-level execution or an exact row budget, use the same selector
without allocating parameters. The following reads the planned sizes before
allocating device buffers.

```python
config = cudnn.MoeEpConfig.for_w4a8_training(
    model, ep_group=ep_group, max_tokens_per_rank=4096, capacity_factor=2.0
)
with cudnn.MoeEp(config) as plan:
    print(plan.experts_per_rank, plan.training_route_capacity, plan.physical_recv_pool_rows)
```

Choose either `capacity_factor` or `physical_recv_pool_rows`. The latter
accepts a positive multiple of 128. The table gives illustrative sizes for
256 experts, top-8 routing and 4,096 tokens per rank.

| EP ranks | Experts per rank | Full rows | Factor 2 rows | Guaranteed routes at factor 2 |
|---:|---:|---:|---:|---:|
| 8 | 32 | 266,112 | 69,504 | 65,567 |
| 16 | 16 | 526,208 | 67,456 | 65,551 |
| 32 | 8 | 1,049,472 | 66,432 | 65,543 |
| 64 | 4 | 2,097,536 | 65,920 | 65,539 |

Full capacity scales with the global token count and can exceed available
memory. A bounded pool saves memory when the router can guarantee its limit.
The table describes storage geometry. Test every deployment on its target
fabric before relying on its throughput or available memory.

##### SwiGLU precision

`swiglu_io_precision="fp32"` preserves the fused W4A8 behavior. Forward
uses FP32 FC1 accumulators and quantizes weighted SwiGLU directly to
MXFP8. Backward reads saved BF16 preactivations and uses the unrounded
FC2 input gradient. For compatibility with BF16 module boundaries, set
`swiglu_io_precision="bf16"` on the W4A8 factory or data-path config.
Both kernels round SwiGLU inputs and outputs in registers, including
the recomputed WGrad operand and the two dGLU gradient orientations.
SwiGLU arithmetic and the routing score remain FP32. The option changes
numerics, uses separate compile keys, and must agree across EP ranks.
Record the same setting in the model config when resuming training.

##### Gradient ownership

Omit the accumulation scope for ordinary PyTorch autograd, parameter hooks,
DDP reducers or `torch.autograd.grad`. The optional scope requires two trainable
masters and interleaved FC1. The first backward overwrites both buffers and
later backwards add to them directly in WGrad. Enclose the forwards and
backwards of one optimizer step in the same scope. On normal exit with at
least one backward, the module assigns the buffers to the parameters’ `.grad`.
The input and probability gradients always use ordinary autograd. The scope
bypasses the usual weight gradient return path. A fused BF16 accumulation
can round differently from adding two BF16 tensors after GEMM.

For framework-owned buffers, pass `out=(g1, g2)` in the same orientation as
the masters. Both must be disjoint, contiguous, detached, 16-byte aligned
and on the same device as the masters, both BF16 or both FP32. The framework
owns zeroing, reduction and consumption. Explicit outputs are never assigned
to `.grad`. Use `accumulate=True` to start from initialized values. Discard
partial results if an exception interrupts the scope.

For ordinary parameter hooks with several microbatches, group the calls
into one autograd operation. Backpropagate the tuple together. Each rank
must use the same order and number of batches. This keeps all input
records live until backward, but returns a single pair of weight gradients.

```python
optimizer.zero_grad(set_to_none=True)
outputs = experts.forward_microbatches([(x0, ids0, p0), (x1, ids1, p1)])
torch.autograd.backward(outputs, (dy0, dy1))
optimizer.step()
```

For direct accumulation across replicas of **the same expert shard**,
construct a reducer collectively before the first training step. It
checks the partition, model, layout, master dtype and averaging policy.
Use the data-parallel replica group for this EP rank. All participants
must enter a nonempty step together and agree on the buffer dtype.

```python
reduce_grads = experts.make_replica_reducer(replica_group)  # mean, or average=False for sum
for batches in steps:
    optimizer.zero_grad(set_to_none=True)
    with experts.accumulate_gradients(reducer=reduce_grads):
        for x, ids, p, dy in batches:
            experts(x, ids, p).backward(dy)
    optimizer.step()
```

A custom `reducer(buffers)` may operate on framework-owned `out` as well.
It runs once on successful nonempty exit, in place on the bound stream,
before any gradients are published. Avoid a second DDP reduction. During
graph capture the Python callback runs at capture time. Its recorded
collectives run on replay. Warm the same collective sequence first.

##### Checkpoints

The version 2 PyTorch state dictionary contains two local expert parameters,
`fc1_weight` of shape `(E_local, 2I, H)` in gate-then-up order and
`fc2_weight` of shape `(E_local, H, I)`. Both follow PyTorch linear orientation.
Loading converts FC1 to the configured master order and invalidates cached
weights. Keep the state dictionary metadata with `torch.save` and
`torch.load(..., weights_only=True)`. Layout conversion can temporarily
allocate one FC1 tensor. The EP partition is unchanged.

Version 1 saved the in-memory order. A plain tensor dictionary also lacks
layout metadata. Because the shapes coincide, loading either requires
declaring the source order, even with `strict=False`. For stripped v2 data
use `GATE_THEN_UP`. For a nested layer pass its full prefix including the
trailing dot and upgrade each layer before loading the parent.

```python
layout = cudnn.MoeEpFc1WeightLayout
state = cudnn.MoeEpW4A8.upgrade_legacy_state_dict(
    state, fc1_layout=layout.GATE_UP_INTERLEAVED_32, prefix="blocks.0.experts."
)
model.load_state_dict(state)
```

For optimizer resume across FC1 layouts or EP sizes, save one versioned
training shard per source EP rank at a step boundary. Use one replica per
shard. Restore into a fresh layer with the target group and an optimizer
of the same type. Keep the optimizer hyperparameters, scheduler, RNG state
and other layers in the surrounding training checkpoint.

```python
shard = experts.training_state_dict(optimizer)
torch.save(shard, directory / f"experts-{shard['ep_rank']}.pt")

# At restore, source_ep is the checkpoint partition size.
shards = (torch.load(directory / f"experts-{r}.pt", map_location="cpu", weights_only=True)
          for r in range(source_ep))
new_experts.load_training_state_dict(new_optimizer, shards)
```

The snapshot copies both masters and their dense optimizer slots to CPU
in canonical order. Scalar counters must agree across overlapping shards.
The loader also accepts a single shard or just the source ranks covering
the target's contiguous global expert range. It validates coverage and
stages the local slice before publishing it, preserving parameter objects,
clearing stale gradients and invalidating native weights. Restore before
capturing graphs, since optimizer state addresses may change.

When using plain PyTorch optimizer checkpoints, record the original in-memory layout
alongside optimizer state. When changing it, convert every same-shaped FC1
slot, such as an Adam moment, with
`experts.convert_fc1_layout(slot, source=old_layout, target=experts.config.data_path.fc1_weight_layout)`.
Leave scalar counters and FC2 state unchanged. Sharded or flattened slots
require the owning framework to reconstruct the FC1 shape first.

##### CUDA Graph lifecycle

The module binds the CUDA device and stream at preparation. Warm the entire
step including each WGrad variant on a non-default stream. Keep the callable,
static inputs and optimizer state alive at fixed addresses on each rank.
A graph captures one refresh on the first implicit call and reuses weights
for unchanged microbatches. Capturing a step records it without executing it.
Replay executes the recorded device work and returns the same output objects.
Clone any result that must survive the next replay.

```python
# Enter this stream before the first prepare() or forward.
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream), cudnn.MoeEpW4A8.from_model(
    model, max_tokens_per_rank=4096, ep_group=dist.group.WORLD, device="cuda"
) as experts:
    experts.prepare()
    step()  # eager warmup, including any optimizer update
    replay = experts.capture_step(step)
    for batch in batches:
        copy_into_static_inputs(batch)
        result = replay()
    del replay
```

`step` must accept no arguments and perform all work needed on each replay
using graph-compatible operations. Python assignments such as attaching
`.grad` occur once during capture. Include the optimizer update in the
graph or explicitly consume the returned gradient buffers. The helper checks
master storage identity and invalidates the eager cache after capture and
on replay. Finish pending backwards first. Raw `torch.cuda.graph` users
must manage replay ordering and invalidate cached weights after any updates
that bypass version counters. Destroy graphs before releasing their resources.
`close()` waits for the bound stream and closes the runtime collectively.
Repeated close calls are safe. A closed module cannot be prepared again.

##### Native weight and saved-state APIs

For explicit buffer ownership, configure `MoeEp` with the native
`GATE_UP_INTERLEAVED_32` layout. Both H and I must be multiples of 128.
`quantize_weights` consumes contiguous, 16-byte aligned CUDA masters in
the shapes above and accepts a separate `fc1_layout` for the input order
(default `GATE_THEN_UP`). It quantizes both axes independently from the
original 32-by-32 tile. Warm it once per device, dtype and layout. The
explicit `out` form preserves every destination address across refreshes.

```python
weights = op.quantize_weights(w1, w2)
y = op.training_forward(x, ids, probabilities, weights=weights.forward, out=fwd)
state = fwd.saved_state()
dx, dp, operands = op.training_backward(dy, ids, probabilities, weights=weights.backward,
                                        saved_state=state, out=bwd)
op.training_wgrad(operands, out=dw, accumulate=False)
# After the optimizer has updated w1 and w2
op.quantize_weights(w1, w2, out=weights)
```

`MoeEpTrainingSavedState` borrows five tensors from `fwd`. Keep their storage
intact through WGrad. The original individual keyword arguments to backward
remain supported and cannot be mixed with `saved_state`. Final symmetric
results still have the lifetimes described below.

For a training comparison with identical starting shards, weight refresh,
dispatch, combine, autograd and SGD, use
[`bench_w4a8_megamoe_vs_te.py`](../../benchmark/bench_w4a8_megamoe_vs_te.py).
The torchrun world is the EP group. Use separate launches for `--backend compare`,
`--backend mega` and `--backend te`. Memory sampling uses each rank's local
CUDA device and takes the maximum over the group. The default FC1 order
is interleaved in memory. `--standard` selects gate-then-up. Numerical checks
convert dW1 to gate-then-up. For a known load bound use `--capacity-factor`
or `--recv-rows` on the MegaMoE and comparison runs.

For TE NCCL EP with BF16 payloads, pass `--swiglu-io-precision bf16
--combine-reduction rank_bf16` to MegaMoE and comparison launches.
Use `--compact --wgrad-ring-slots 2` to benchmark overlapping windows.
Select `--symmetric-backend torch` on supported direct peer groups. For the memory-saving module path add `--recompute-fc1` to the MegaMoE
and comparison runs. `--route-window-size` and `--fc1-ring-slots` use the
same units as the Python options. Select the same `--te-routing` in the
TE and comparison commands. `torch` uses a stable sort, `te` uses TE
permutation and unpermutation with PyTorch all-to-all, and `nccl-ep`
uses TE dispatch and combine in a build with NCCL EP enabled. All three
use the same quantization recipe and grouped linears. NCCL EP normally
transfers BF16. To isolate rounding of rank-local partial sums, set
`--te-ep-payload fp32` on TE and comparison launches with `--te-routing nccl-ep`.
This diagnostic uses wider transport buffers and casts back to BF16 at
the grouped MLP. Report it separately from the BF16 baseline. `--skew 0.5`
directs half the tokens to rank zero. Use `--microbatches 4 --grouped`
to measure a joint backward and `--layers 2` to time or compare two distinct layers.
For one ordinary microbatch use `--profile-phases` in a separate launch.
CUDA events split forward including weight refresh, backward and SGD.
The profiling pass follows wall timing and is included in device sampling.

##### W4A8 activation memory

Use `memory_policy="balanced"` for automatic lossless windows and FC1
recomputation, `"compact"` to also bound DGrad and recycle WGrad storage,
`"pipelined"` for compact storage with two WGrad slots, or `"full"` for full saves. Omitting the policy preserves the existing defaults. For explicit control, pass a frozen policy instead
of the individual factory options. With a fixed receive cap, set
`route_window_size=0` to acknowledge the bound when recomputing.

```python
# Equivalent to memory_policy="compact"
policy = cudnn.MoeEpW4A8MemoryPolicy(
    recompute_fc1=True, fc1_ring_slots=None, dgrad_ring_slots=None, recycle_wgrad=True
)
with cudnn.MoeEpW4A8.from_model(
    model, max_tokens_per_rank=4096, ep_group=ep_group, device="meta",
    memory_policy=policy,
) as probe:
    plan = probe.memory_plan(device=device)
    print(plan.route_window_size, plan.physical_recv_pool_rows, plan.max_windows)
    print(plan.overflow_policy, plan.fc1_ring_slots, plan.dgrad_optimization)
    print(plan.resident_bytes, plan.saved_per_forward_bytes, plan.gradient_bytes)
    print(plan.dgrad_ring_slots, plan.recycled_wgrad_bytes)
    print(plan.workspace_bytes, plan.shared_resident_bytes(layers=2))
    print(dict(plan.buffers))
```

Planning uses the target CUDA device and the backend's actual layouts
before allocating the training workspace. Resident bytes cover masters,
both packed orientations, reusable scratch and replay storage. Add saved
bytes per outstanding forward and one gradient pair at master precision.
Account separately for caller inputs retained by autograd, outputs, dX,
routing gradients, optimizer slots, graph pools, allocator rounding and
transport heaps. The estimate describes tensor storage. Measure device
peak on the deployment fabric.

For a BF16 NCCL EP comparison on a directly connected group, use

```python
experts = cudnn.MoeEpW4A8.from_model(
    model, max_tokens_per_rank=4096, ep_group=ep_group, device=device,
    memory_policy="pipelined", swiglu_io_precision="bf16",
    combine_reduction="rank_bf16", symmetric_backend="torch",
)
```

The default `combine_reduction="flat"` accumulates all choices in FP32.
With `"rank_bf16"`, each source groups its terms by expert owner, sums
each group in FP32 and rounds it once to BF16 before the final FP32 sum
and BF16 store. This models the BF16 wire boundary for both output and
input gradient, even when choices from a rank are nonadjacent. It requires
W4A8 with BF16 combine. Rounding can propagate through later layers.

The default `symmetric_backend="nvshmem"` uses the process runtime.
`"torch"` uses PyTorch CUDA symmetric memory for the same slab and peer
addresses. It skips NVSHMEM initialization for this layer. It requires
`torch.distributed._symmetric_memory` with CUDA `empty`, `rendezvous`
and direct mappings to **every** EP peer. Verify group support on the
deployment fabric. It never changes the process backend or frees a heap
owned by another application component. All ranks must select the same
provider. Plan bytes exclude provider overhead. For NVSHMEM, benchmark
allocator granularity, team count and reduction scratch at process launch.
Size those settings for all users of the runtime.

The following individual options select the balanced policy.

```python
experts = cudnn.MoeEpW4A8.from_model(
    model, max_tokens_per_rank=4096, ep_group=ep_group, device=device,
    recompute_fc1=True, route_window_size=None, fc1_ring_slots=None,
)
```

The factory derives allocation sizes from the EP group, expert partition,
fan-out and maximum local tokens. Changing the group requires a new plan
and repartitioned weights. Use the same settings on every rank.

- **FC1 ring.** `fc1_ring_slots=None` in the W4A8 factory selects a bounded
  post-SwiGLU data and scale pool when it saves space. The phase-interleaved
  schedule bounds how far FC1 can advance while preserving deferred consumer
  admission. A slot holds a cluster token tile. The producer waits until all
  FC2 readers of the previous block have retired. A positive setting is a floor
  subject to the safe scheduler minimum. Zero selects the unbounded pool.
  `MoeEpDataPathConfig.fc1_ring_slots` defaults to `None` (automatic for W4A8
  and NVFP4; disabled/`0` for ordinary MXFP8; pass `0` explicitly to disable
  the W4A8 ring).
  The ring shrinks forward scratch. Backward can still determine peak
  allocation because the two phases share scratch.
- **DGrad ring.** On Blackwell, `dgrad_ring_slots=None` uses a bounded
  pool for the rowwise MXFP8 intermediate and its scales when rolling
  DGrad can reduce storage. Each dFC2 producer waits for the preceding
  generation's dFC1 readers before reusing its slot. A positive floor
  requires rolling DGrad and respects the scheduler minimum. Zero disables
  the ring. The plan reports zero if the full pool is smaller or equal.
- **WGrad reuse.** `recycle_wgrad=True` requires FC1 recomputation.
  One slot holds a route window. After dGLU consumes the BF16 preactivation,
  the column quantizer writes the FC2 output gradient and scales into that
  space. Column data, scales and expert offsets stay private to the slot
  until both grouped WGrads retire.
- **WGrad pipeline.** `wgrad_ring_slots=1` serializes WGrad and the next
  producer. Positive depths above one require recomputation and windows.
  The plan caps depth at the maximum number of windows. The device plans
  a group of successors and forks the next FC1 replay and DGrad from the
  current WGrad. A single ordered consumer updates the gradient pair.
  Concurrent WGrad uses persistent tile claims and half the resident
  cluster budget. Concurrent replay and DGrad also halve their resident
  cluster counts when router residency and workspace layouts permit.
  The first producer and final WGrad use full grids. Wrapping a slot
  waits for its last reader. A partial group drains only
  the valid windows. Actual overlap depends on kernel occupancy. Each extra
  slot costs `plan.wgrad_slot_bytes` plus a small GPU schedule. Lowering
  the route budget reduces per-slot storage and can require extra passes.
  Prefer `"compact"` if most steps fit one window.
- **Checkpointing.** `recompute_fc1=True` retains the source activation,
  IDs, probabilities and a small load table when using windows. The first
  forward skips the preactivation and column-quantized WGrad saves.
  Backward redispatches the inputs and runs only FC1 to regenerate those
  tensors in reusable storage. It then runs dGLU and both grouped WGrads.
  The additional dispatch and GEMM cost time. The default is full save.
- **Lossless windows.** With checkpointing and no explicit receive cap,
  `route_window_size=None` targets 1.25 times the mean route count at
  maximum input length, with room for at least one whole token from each
  source. A positive value sets a per-receiver budget in routes before
  padding. It must be at least `ep_size * top_k`. Zero selects one pass.
  Expert padding can increase the actual per-pass limit. Inspect
  `route_window_size`, `physical_recv_pool_rows` and `receive_capacity`
  on the module for the effective per-pass limit, storage rows and total
  guaranteed capacity, respectively. A fixed receive cap disables automatic
  windowing and retains its overflow policy.

One EP all-reduce of counts produces the same schedule on every GPU.
Each window contains whole source tokens with all of their routes.
A CUDA Graph conditional loop handles additional windows without reading
route counts on the host. Forward and backward reuse the same partition.
The first WGrad respects the caller's accumulation mode and later windows
add to its destinations. Splitting the reduction can change rounding,
especially for BF16 gradients. A heavily skewed router takes more passes.
Use NCCL and a CUDA runtime supporting conditional graph nodes. Warm the
layer and each requested gradient dtype before capturing a step.

##### Sharing training workspace across layers

Prepare unprepared layers together on every EP rank after placing weights
on the target device. Each layer keeps its own master weights, quantization
cache, gradient destinations, saved forward state and captured weight pointers.
The layers reuse one set of temporary buffers and communication resources.

```python
layers = [
    cudnn.MoeEpW4A8.from_model(
        model, max_tokens_per_rank=4096, ep_group=ep_group, device=device,
        memory_policy="compact", swiglu_io_precision="bf16",
    )
    for _ in range(2)
]
try:
    # Initialize or restore the weights before the first forward.
    cudnn.MoeEpW4A8.prepare_shared(layers)
    y = x
    for layer in layers:
        y = layer(y, ids, probabilities)
    y.backward(grad_output)
finally:
    for layer in reversed(layers):
        layer.close()
```

Use matching configurations, group, dtype, device and memory policy.
Run the same sequence on all ranks and serialize work on the preparation
stream. Independent streams or overlapping executions need separate
workspaces. Finish backward before closing a layer. Closing any member
invalidates replays captured for that group. The last close releases the
workspace. For a stack, add per-layer gradients and outstanding forward
saves to `plan.shared_resident_bytes(layers=depth)`. Benchmark this path
with `--backend mega --layers 2 --compact --share-workspace`.

##### Already quantized inputs

Set `operand_format=MoeFormat.MXFP4_MXFP8` in `MoeEpDataPathConfig`. The
activations and gradients use MXFP8 E4M3. For each matrix, pass an axis-1
`BlockScaledTensor` in `MoeFormat.MXFP4` with two E2M1 values per byte and one
E8M0 scale per 32 logical values. Quantize the transposed weights separately.
Packing preserves the input codes and rearranges their scales.

| Matrix | Logical source per expert | Contiguous native uint8 payload per expert | Native scale elements per expert |
|---|---|---|---|
| Forward FC1 | `(H, 2I)` | `(2I, H/2)` | `B(2I, H/32)` |
| Forward FC2 | `(I, H)` | `(H, I/2)` | `B(H, I/32)` |
| Backward W2 transpose | `(H, I)` | `(I, H/2)` | `B(I, H/32)` |
| Backward W1 transpose | `(2I, H)` | `(H, I)` | `B(H, 2I/32)` |

Gate and up alternate in strips of 32 logical values. Warm both packers
before capture to use the fused CUDA payload and scale kernel. Its three
layouts reuse compiled code across expert counts and matrix sizes. A cold
capture, a misaligned source, or a partial 128-by-128 byte tile uses PyTorch
copies. When weights are unchanged, reuse the native packs across steps.

For a training benchmark with WGrad, see
[`bench_w4a8_megamoe_training.py`](../../benchmark/bench_w4a8_megamoe_training.py).
Use `--repack` to include layout conversion from pre-quantized weights.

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
`MoeEpNativeDiscreteWeight`. For Blackwell W4A8, pass
`operand_format=MoeFormat.MXFP4_MXFP8` with the W4A8 layout IDs
(`FORWARD_FC1_W4A8_GATE_UP_INTERLEAVED_32_V1`, `FORWARD_FC2_W4A8_K_MAJOR_V1`,
`BACKWARD_W2_W4A8_DGRAD_NK_ROW_MAJOR_V1`, and
`BACKWARD_W1_W4A8_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1`). The pointer
tables themselves contain only addresses. The default format for discrete
weights is E4M3.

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

For deferred `training_backward`, all six backward WGrad fields are required. `operands` is always a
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

### W4A8 inline WGrad

Prepare contiguous W4A8 with `op.prepare_training(device=device, enable_inline_wgrad=True)`.
This reserves one reusable set of six backward operands in the plan. The
PyTorch module uses this path automatically. At the low level, keep the
forward state live and pass only the two symmetric destinations.

```python
sym = op.training_symmetric_buffers()
out = cudnn.MoeEpTrainingBackwardOutputs(grad_activation=sym["grad_activation"], dprob=sym["dprob"])
dx, dp = op.training_backward_with_wgrad(
    dy, ids, probabilities, weights=weights.backward,
    fc1_preact=fwd.fc1_preact, fc1_a=fwd.fc1_a, fc1_sfa=fwd.fc1_sfa,
    valid_route_counts=fwd.valid_route_counts, expert_offsets=fwd.expert_offsets,
    out=out, wgrad_out=dw, accumulate=False,
)
```

The dGLU kernel writes directly into grouped WGrad inputs. The two
existing grouped kernels consume them on the same stream before reuse.
Dense BF16 and FP32 gradient destinations support both layouts described
below. Use `accumulate=True` for initialized gradients. Deferred execution
remains available with caller-owned operands. The Rubin combine mode is
a separate preparation option.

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
`drop_on_overflow=False`. All EP ranks must have direct peer access within
one NVLink domain, which can span multiple hosts. The fused path uses
the EP group's actual size and shares the backend's routing and capacity limits.
Hidden and intermediate sizes must be multiples of 512. Use `baseline + off`
or `rolling + rank`, or the experimental Rubin SM preset with off or rank and the default `token_back_mode`.
Tests with CuTe DSL 4.8.1 covered BF16 and MXFP8 combine at EP16
(four hosts) and EP32 (eight hosts), with four GPUs per host.
The EP32 tests used rank deduplication with either rolling or SM dispatch.
Larger groups remain unverified for fused training.
Prepare a separate instance for the standalone training path.

### Experimental Rubin SM dispatch

Rubin tests covered ordinary and fused SM dispatch at EP1, EP2, EP4, EP8,
EP16 and EP32. The EP32 tests used rank deduplication.
Warp dispatch remains the default.
To request SM dispatch explicitly, set the backward tuning on every EP rank.

```python
from dataclasses import replace
from cudnn import MoeEp, MoeEpTuningConfig

tuning = MoeEpTuningConfig(dgrad_optimization="sm_specialized", input_dedup_mode="rank")
op = MoeEp(replace(config, training_backward_tuning=tuning))
contracts = op.prepare_training()
```

Ordinary backward uses two extra launches to push rows and reduce them into
dx. It still returns dx, router gradients and operands for optional independent
WGrad. Use a separate instance with `prepare_training(enable_combine_wgrad=True)`
for the fused consumer.

Both SM paths require a full padded training receive pool, even with input
deduplication off. Ordinary backward still requires the full pool when
`drop_on_overflow=True`. Fused Combine–WGrad requires `drop_on_overflow=False`
regardless of pool size. Leave `physical_recv_pool_rows=None` for automatic
sizing. An undersized explicit pool raises `ValueError`. Ordinary SM also reserves a
symmetric landing buffer of max tokens per rank times top-k times packed row bytes.

Leave token-back and flag batches at their defaults. For N resident dgrad
clusters (N >= 2), optional `dfc2_role_clusters` defaults to N // 2. Explicit
values outside ceil(N / 3) through N - 1 are rejected. Leave `group_hint`
unset or select an allowed value equal to N. Backward autotuning rejects
SM baselines and candidates. Blackwell does not offer this preset.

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
`dW2[e] = fc2_a[e]^T @ fc2_b[e]` for every local expert on the current stream.
Blackwell uses the grouped WGrad API and Rubin uses its MXFP8 WGrad kernel.
Both read the operands returned by `training_backward` in place.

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

The Rubin kernel issues TMA descriptor overrides with a residue tensor. Every
supported CUTLASS DSL, public `nvidia-cutlass-dsl` 4.8.0 and later, provides
them. If an installed DSL lacks them, `prepare_training()` still succeeds for
forward and backward, and `training_wgrad` raises `RuntimeError` naming the
missing capability; the grouped WGrad API remains available as the consumer
of `operands`.

The K tile equals the 128-row token padding, so no expert's reduction reads
past its segment, and every M and N tile is complete, so no TMA box is
clipped.

### MXFP8 training ownership and lifetime

- In the low-level API, the caller owns native weights, saved forward state,
  deferred WGrad operands and optional pack staging. Inline WGrad uses
  plan-owned backward operands.
- cuDNN borrows caller-allocated tensors for one call and does not cache their
  Python objects or pointers. Buffers from `training_symmetric_buffers` stay
  cuDNN-owned for the `MoeEp` instance's lifetime.
- The low-level caller provides `fc1_preact` to forward and keeps it live
  through the matching backward. The checkpointing module builds its
  preactivation internally during backward.
- Forward WGrad outputs, segment metadata, and backward WGrad outputs remain
  live until their WGrad consumer (`training_wgrad` or the grouped WGrad API)
  completes. `training_wgrad` destinations are caller-owned.
- cuDNN owns one set of local and symmetric instance storage; only the documented
  input and final-output views are exposed to the caller.
- W4A8 forward and backward reuse one local scratch allocation. Each phase
  keeps its own counters. Saved activations, gradients and peer-visible
  buffers have separate storage.
- One `MoeEp` instance does not support overlapping GPU work. Prepare, warmup,
  eager calls, graph capture, and graph replay for that instance must use one
  CUDA stream and execute sequentially.
- The low-level `MoeEp` implementation does not bind or validate the stream. Python locking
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

### Training preparation failures

For a multi-rank group, training preparation uses the EP process group's
host store to confirm that each rank has finished initializing its
symmetric memory. The store must support atomic `compare_set`. Keep the
group's rendezvous service available during preparation and rollback.
A rank that times out requests a group abort. If the abort wins, even
late participants reject the attempt. A commit can win the race only
after all ranks reported success for the same stage. The first decision
applies to the entire group while the store is healthy. Forward, backward and graph replay do not use
this exchange.

After a coordinated local preparation error, correct the input and retry
on every rank only if rollback succeeded and the group is healthy.
This includes local errors rebuilding the agreed workspace layout before
the training ABI check. If a training preparation collective itself fails,
close the affected instance and recover the process group before preparing
a new instance. A successful local release alone cannot establish that
the group is usable. If stream synchronization, final status exchange or
rollback fails, stop using the instance. Call `close()` in the same order on all participating
ranks once teardown is safe. A failed close retains the resources still
awaiting release. A later explicit close can retry that cleanup.

If the store becomes unreachable, ranks may be unable to learn the same
decision. Stop work across the group even if one rank returned successfully.
Store, device or process-group failures may require application-level recovery.
MoeEp does not destroy a caller-owned group or reset the device.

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

### Shared-expert forward

All ranks in a Rubin SM107 group call `prepare_training(enable_shared_expert=True)`
with the same configuration. EP4 and EP32 require direct NVLink peer
access across the entire group. EP4 ranks may span hosts. The default
token-back configuration passed dual-output tests at EP4 on one host
with four GPUs and on two hosts with two workers each, using both public
CuTe DSL 4.8.1 and 4.9.0. EP32 was tested on eight hosts with four GPUs
each using 4.8.1 only. These are tested placements.

Use public CuTe DSL 4.8.1 or 4.9.0 with the CUDA 13 compiler and a
mixed-CGA launch with fallback clusters. Give the persistent launch
exclusive GPU access.
Run one eager forward on every rank before CUDA Graph capture. This
path requires MXFP8 E4M3 operands, BF16
combine, contiguous native weights, `batch_invariant=False` and a hidden
size divisible by 256. Do not enable Combine–WGrad on this instance.
Each rank provides one shared expert with the same hidden
and intermediate dimensions as its routed experts. Shared forward can be
prepared independently of training backward. Backward and WGrad are
unavailable on a shared-forward instance.

The default uses eight token-back warps per communication CTA.
Set `training_forward_tuning=MoeEpTuningConfig(shared_expert_token_back_warps=2)`
or use `4` or `8` to select the count explicitly. All EP ranks must
request the same warp setting, including whether it was specified. For
forward, `input_dedup_mode="off"` and `None` are equivalent across ranks.
Keep all other forward fields at their defaults.

Pass raw output buffers, blocked scales and native weight tensors without
the PyTorch negative view bit. The kernel binds their underlying storage.

Pack the shared expert with the module-level `cudnn.moe_ep.pack_forward_weights`
using single-expert source weights and staging. Use the regular per-instance
packer for routed weights. Allocate the saved tensors and local BF16 output from the specifications
returned by `prepare_training`. This example takes a prequantized MXFP8
activation. Use the logical E8M0 scale columns only, excluding any transport
padding. The rank-two blocked input uses 128-row tiles with groups of four
scale columns. Its storage shape is `[round_up(T_max, 128), H / 32]`.
The query returns shape, stride, dtype and byte alignment. The example
explicitly packs the scales on the GPU. A producer that already writes
these blocked bytes can supply its buffer directly.

```python
requirements = op.prepare_training(enable_shared_expert=True)
buffers = op.training_symmetric_buffers()
shape, stride, dtype, alignment = op.training_shared_activation_scale_spec()
rows, cols = shape
device = buffers["output"].device
blocked = torch.empty_strided(shape, stride, dtype=dtype, device=device)
assert blocked.data_ptr() % alignment == 0
plain = torch.zeros(shape, dtype=torch.uint8, device=device)
plain[:activation.scale.shape[0]].copy_(activation.scale.view(torch.uint8))
tiles = blocked.view(torch.uint8).view(rows // 128, cols // 4, 32, 4, 4)
tiles.permute(0, 3, 2, 1, 4).copy_(plain.view(rows // 128, 4, 32, cols // 4, 4))
saved = {
    name: torch.empty_strided(shape, stride, dtype=dtype, device=device)
    for name, (shape, stride, dtype, _) in requirements.items()
    if name != "output"
}
out = MoeEpTrainingForwardOutputs(output=buffers["output"], **saved)
y = op.training_forward(
    activation, topk_idx, topk_weights, weights=routed_weights,
    shared_weights=shared_weights, shared_activation_scale=blocked, out=out,
)
shared = out.shared_output[:y.shape[0]]
```

The returned view `y` contains only the routed BF16 rows. The next call
can overwrite it. The caller owns `out.shared_output`, which contains the
unweighted local shared FC2 result. Its address must be 32-byte aligned
for the shared FC2 stores. Only the first T rows are valid.
To combine the branches explicitly, `torch.add(y, shared, out=y)` launches
an extra GPU operation and overwrites the routed result.

Supply matching blocked scales on every call, including zero-token ranks.
For BF16 or FP32 inputs, the producer must match the MXFP8 quantization of
the staged input. Prefer prequantized input when both layouts come from
the same producer. Shape checks cannot verify the scale values or byte order.
Update scales at the captured address whenever inputs change. Include any
per-step scale packing and addition in end-to-end timings. Normal routed
staging, routing, reduction and metadata operations still run.

`shared_fc1_preact` stores BF16 preactivation.
`shared_fc1_a` stores the E4M3 column-requantized input with unit token stride,
and `shared_fc1_sfa` stores the associated E8M0 scales in blocked order.
The caller owns these destinations and can use a separate bundle per
microbatch. If routes are dropped on overflow, they contribute zero and the
shared expert still processes each active local token. Warm each input shape
before Graph capture and keep the capture's shapes and buffer addresses stable.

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
valid and dense. Only `validation_mode="async"` checks IDs at replay. Eager invocations may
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
- For MXFP8, Blackwell SM100 and SM103 support ordinary training. Set
  `batch_invariant=True` for MXFP8 inference on SM100 and SM103.
  Both targets use the Blackwell training kernels. Backward requires
  epilogue combine and defaults to no rank deduplication; enabling rank
  deduplication on Blackwell uses the `"rank_dedup"` preset (alias
  `"ds3_ep4_pattern"`), which supports BF16 and MXFP8 combine when
  `intermediate_size <= 3840` and full receive capacity fits within the
  22-bit route fields. Unsupported backward transport modes raise
  `NotImplementedError`. Both targets support `training_wgrad` for MXFP8
  E4M3 operands via the Blackwell grouped WGrad kernel.
- For W4A8 (`MoeFormat.MXFP4_MXFP8`), Blackwell SM100 and SM103 support
  training, including `training_wgrad` and `enable_inline_wgrad`. Backward
  uses epilogue combine, and rank deduplication in backward requires the
  `"rank_dedup"` preset.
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
- On Rubin, `training_wgrad` uses TMA descriptor overrides, which public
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
`operand_format` defaults to `MoeFormat.MXFP8` (E4M3). Blackwell W4A8
training uses `MoeFormat.MXFP4_MXFP8`. With `batch_invariant=True`, you
can also select `MoeFormat.MXFP8_E5M2`. Anywhere this page says a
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
payload and blocked E8M0 scale layouts, or the packed MXFP4 layouts for
[W4A8 training](#w4a8-training-on-blackwell). The Rubin `training_wgrad` and
`training_backward_with_wgrad` operations require E4M3. With E5M2, use
`training_backward` to produce the gradients and WGrad operands.

### NVFP4 MegaMoE training contract (SM100 family)

Select training by `compute_format`. NVFP4 weight storage in a rollout
configuration does not select this training implementation. Do not combine
NVFP4 training with Shared Expert inputs, SM-specialized dispatch or
`enable_combine_wgrad`. Use inline WGrad in `training_backward` instead.
All ranks must agree on the format and training switches before preparation.
The physical pool must cover the padded routes in multiples of 256 rows.

Pass format-specific `MoeEpTrainingForwardOutputs` fields by keyword.
The first six fields are common. Positions 7–10 hold `saved_a`, `saved_sfa`,
`route_slots` and `activation_norms`. Shared Expert callers must use the
`shared_*` names for their additional outputs. Leave fields for other paths
unset. Import the NVFP4 weight classes and `nvfp4_moe_ep_apply` from
`cudnn.moe_ep` or through the lazy `cudnn` exports.

When `MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, fc1_weight_layout=MoeEpFc1WeightLayout.GATE_THEN_UP, ...)`
is prepared via `prepare_training(device=...)` on an SM100-family GPU (compute
capability `10.x`, with CuTe DSL compiler ≥ CUDA 13.4 on SM107), the following
requirements apply.

- Keep `MoeEpConfig.batch_invariant=False` (the default), including on SM103.
  NVFP4 training rejects `batch_invariant=True` during setup.

- **Forward paths & geometry**:
  - `nvfp4_fused_forward=True` (recommended): uses the fused TRT-derived Blackwell
    MegaMoE forward requiring `H` and `I` divisible by 128, `top_k <= 16`, and
    `experts_per_rank <= 256`; accepts either `MoeEpNvfp4FusedForwardWeights`
    (TRT-native 16-row gate/up interleaved payload with `F8_128x4` scales via
    `from_master_2d`, `from_logical`, or `from_trtllm`) or logical K-packed
    `MoeEpNvfp4ForwardWeights`.
  - `nvfp4_fused_forward=False`: uses the unfused NVFP4 forward requiring `H` and
    `I` divisible by 32 and logical `MoeEpNvfp4ForwardWeights` (allocating full
    routed-capacity `fc1_a`/`fc1_sfa`).
- **Inputs**: `activation` and `grad_output` must be BF16 `torch.Tensor` of shape
  `(T, H)` (misaligned contiguous views are safely staged); `topk_idx` is
  contiguous `int32` `(T, K)` and `topk_weights` is contiguous `float32` `(T, K)`.
- **Forward output bundle & compaction**: `prepare_training()` returns contracts
  for `output`, `fc1_a`, `fc1_sfa`, `route_slots`, `valid_route_counts`,
  `expert_offsets`, and `activation_norms`, plus `fc1_preact`, `saved_a`, and
  `saved_sfa` when `recompute_fc1=False`. `compact_training_record(record)` trims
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
  preactivations on the fly.
- **Training autotuning** is unavailable for NVFP4. Both `autotune_training_forward`
  and `autotune_training_backward` raise `NotImplementedError` locally or a
  collective `RuntimeError` with an explicit `ep_group`.
- **Backward, inline WGrad, & autograd (`training_backward` / `nvfp4_moe_ep_apply`)**:
  `weights` is a `MoeEpNvfp4BackwardWeights` pack containing K-packed transposed
  weights `w1_transpose` `[E_local, H, 2I]` and `w2_transpose` `[E_local, I, H]`
  plus positive FP32 scalar or 1-element CUDA tensor norms `w1_norm` / `w2_norm`
  (disjoint from writable outputs). Each transpose carries its scale layout.
  `BlockScaledTensor.dequantize()` restores F8_128x4 scales to logical order
  when the fused factory produces a swizzled pack. Global backward quantization scales are
  configured via `dy_norm`, `dgu_norm`, `x_wgrad_norm`, and `a_wgrad_norm`;
  `stochastic_rounding=True` accepts integer `rng_seed` and `rng_offset` in
  `[0, 2**31 - 1]`, and `rht_wgrad=True` applies the 16-point Random Hadamard
  Transform (`rht_sign_mask`, default `0xB4D2`) on WGrad operands. When WGrad runs
  inline (`dw1` and `dw2` supplied), `out` may omit all eight WGrad operand
  buffers (`MoeEpTrainingBackwardOutputs(grad_activation=..., dprob=...)`),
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
  buffers rank-locally before EP8 peer barriers and provides no coordinated
  cross-rank retry guarantee; callers must ensure every rank passes valid
  matching buffers before entry.
- **Deferred / scheduled WGrad (`training_wgrad`)**: accepts either
  `out=MoeEpTrainingWgradOutputs(fc1, fc2)` (returning `out`; each contiguous in
  `GEMM_ROW_MAJOR` `(E_local, H, 2I)` / `(E_local, I, H)` or zero-copy transposed
  `WEIGHT_ROW_MAJOR` views) OR direct contiguous 16-byte-aligned non-negative-view
  FP32 master-layout buffers `dw1` `(E_local, 2I, H)` and `dw2` `(E_local, H, I)`
  (returning `None`) — never both. In-place TMA accumulation is controlled via
  `accumulate=True` (or NVFP4 alias `accumulate_wgrad=True`; passing
  `accumulate=True` with `accumulate_wgrad=False` raises `ValueError`, and
  accumulation must be warmed up once before CUDA Graph capture). NVFP4-only
  arguments (`dw1`, `dw2`, `accumulate_wgrad`) are rejected on MXFP8 instances.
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
- FC1 weights: `(E_local, H, 2I)` for gated experts or `(E_local, H, I)` for BF16 pointwise experts;
- FC2 weights: `(E_local, I, H)`;
- output: `(T, H)`, BF16 by default or FP32 for BF16 pointwise experts.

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
- `nvshmem4py` and usable NVSHMEM libraries for the default provider, or direct PyTorch CUDA symmetric mappings for W4A8 training,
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

An explicit capacity `P` must satisfy `P % 128 == 0`. The pool retains
exactly `P` rows. Each operation can use `C = (P // block) * block` rows,
where `block` is 128 for training and `token_padding_size` for inference.
The pool must hold at least one such block. Token and scale-factor padding
sizes must divide one another.

For each destination rank, round each expert's actual route count up to
`block` and sum the results. A sum above `C` causes overflow. Earlier
versions could reject a distribution that fits because they applied a
conservative logical limit. For example, four experts with 128 routes each
fit in 512 rows at block size 128. Counts of 129, 127, 128 and 128 require
640 rows. The existing `drop_on_overflow` policy applies to the whole group.
Batch invariance and rank input deduplication still require a pool that can
hold the worst-case distribution.

Rank deduplication requires `L = raw`. The quantized routing record
stores the token row plus one and the zero-based scale row in separate
22-bit fields. The required token rows must therefore be below `2**22`
and scale rows at most `2**22`. The W4A8 preset checks these limits after
per-expert padding. If they fail it disables deduplication while preserving
the selected pool size and all routes. An explicitly requested incompatible
rank-deduplicated profile is rejected.
