# Normalization in JAX

`cudnn.ops` provides LayerNorm, RMSNorm, GroupNorm, InstanceNorm and BatchNorm
through the existing CuTeDSL normalization kernels. All five families support
eager calls, `jax.jit`, and first-order reverse-mode differentiation through
`jax.grad` and `jax.vjp`, without requiring PyTorch.

LayerNorm, RMSNorm, GroupNorm and InstanceNorm return `(y,)`. BatchNorm returns
`(y, new_running_mean, new_running_var)` and preserves the supplied running state.

These APIs are experimental.

## Signatures and semantics

```python
layer_norm_forward_jax(x, weight=None, bias=None, *, normalized_shape=None, eps=1e-5,
                       adaptive=False, zero_centered_gamma=False)
rms_norm_forward_jax(x, weight=None, *, normalized_shape=None, eps=1e-5,
                     adaptive=False, zero_centered_gamma=False, batch_invariant=False)
group_norm_forward_jax(x, num_groups, weight=None, bias=None, *, eps=1e-5)
instance_norm_forward_jax(x, weight=None, bias=None, *, eps=1e-5,
                          adaptive=False, zero_centered_gamma=False)
batch_norm_forward_jax(x, weight=None, bias=None, *, running_mean=None,
                       running_var=None, training=True, momentum=0.1, eps=1e-5)
```

Both functions normalize over the trailing dimensions specified by
`normalized_shape`. The default is `(x.shape[-1],)`. Explicit dimensions must
be positive, static, and match the corresponding dimensions of `x` exactly.
Leading dimensions identify independent normalization rows.

LayerNorm computes
`y = (x - mean(x)) / sqrt(mean((x - mean(x))**2) + eps)`, then applies
`y * weight + bias` when those parameters are present. RMSNorm computes
`y = x / sqrt(mean(x**2) + eps)` and optionally multiplies by `weight`.
The means in these formulas are over the normalized dimensions.

`x` has dtype `bfloat16`, `float16`, or `float32`. Each supplied affine
parameter must have shape `normalized_shape` and the same dtype as `x`.
LayerNorm accepts weight and bias independently; omitted weight means one and
omitted bias means zero. RMSNorm has no bias argument.

The returned array `y` has the same shape and dtype as `x`. Statistics and
scratch remain internal; LayerNorm/RMSNorm do not return or mutate them. The native backward
accumulates parameter gradients in FP32; the VJP casts each gradient to its
primal parameter's dtype. Input gradients also match the input dtype.
The backward implementation is private and is invoked by JAX's reverse-mode
transformations; these APIs do not expose a separate backward function.

Weight and bias gradients are not guaranteed to be bitwise repeatable, even
with identical inputs and random seeds. Their FP32 atomic additions combine
contributions across rows or reduction chunks in an order that can vary
between launches.

`normalized_shape` and `eps` are static configuration: close over them in a
jitted function, or mark them as static arguments. Arrays remain runtime
inputs. Use a finite positive `eps` within the FP32 representable range.

## Usage

Install the frontend and a CUDA-enabled JAX build (>=0.9.1). The frontend already depends
on CuTeDSL; these kernels require a build at least version 4.7.1 that provides
`cutlass.experimental.primitives`. No additional frontend dependency is introduced.

Place inputs on one SM90, SM100, SM103, or SM107 GPU per invocation. Independent local calls are allowed
in multi-process JAX programs; process count and other visible devices do not
restrict eligibility. Compilation targets the matching `sm_90a`, `sm_100a`, `sm_103a`, or `sm_107a` according to the input
device or, during tracing, JAX's default device; launch tuning uses the same device.
Use `jax.default_device` to select the intended GPU for tracing and new arrays
when the system default is another architecture. Existing committed arrays retain their placement and must already
be on the intended GPU; the context does not move them. Automatic partitioning
of globally sharded arrays remains outside the qualified scope.

```python
import jax
import jax.numpy as jnp
from cudnn.ops import layer_norm_forward_jax, rms_norm_forward_jax

target = next(
    device for device in jax.local_devices()
    if device.platform == "gpu"
    and str(getattr(device, "compute_capability", "")) in ("10.0", "10.3")
)

def loss(x, weight, bias):
    y, = layer_norm_forward_jax(x, weight, bias, eps=1e-5)
    return jnp.square(y.astype(jnp.float32)).mean()

with jax.default_device(target):
    x = jnp.arange(8192, dtype=jnp.float32).reshape(8, 1024) / 8192
    weight = jnp.ones((1024,), dtype=x.dtype)
    bias = jnp.zeros_like(weight)

    y, = jax.jit(layer_norm_forward_jax)(x, weight, bias)
    rms_y, = jax.jit(rms_norm_forward_jax)(x, weight)
    dx, dweight, dbias = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(
        x, weight, bias
    )
    jax.block_until_ready((y, rms_y, dx, dweight, dbias))
```

For multidimensional normalization, pass the complete trailing shape:

```python
normalize = jax.jit(
    lambda x, weight: rms_norm_forward_jax(
        x, weight, normalized_shape=(16, 64)
    )
)
with jax.default_device(target):
    y, = normalize(x.reshape(8, 16, 64), weight.reshape(16, 64))
```

## Support matrix

| Feature | Supported contract |
|---|---|
| GPU | One SM90, SM100, SM103, or SM107 GPU per invocation; no frontend restriction on process count or other visible devices |
| Operations | LayerNorm, RMSNorm, GroupNorm, InstanceNorm, BatchNorm training/inference |
| Input and affine dtypes | BF16, FP16, FP32; matching dtypes, or FP32 affine in adaptive/zero-centered modes |
| Normalization axes | LayerNorm/RMSNorm: static trailing dimensions; spatial norms: compact `[N,C,*spatial]` |
| Tensor size | Fewer than 2^31 elements (native signed 32-bit indexing) |
| Affine parameters | Optional weight/bias; RMSNorm has weight only; adaptive modes require weight |
| Outputs | `(y,)`, or `(y, running_mean, running_var)` for BatchNorm; `y` matches the input shape/dtype |
| Execution | Eager and `jax.jit`; XLA-managed outputs and execution stream |
| Differentiation | First-order reverse mode for `x` and supplied affine parameters |

Fused normalization operations, JVP, higher derivatives, `vmap`, and distributed sharding remain outside this API's qualified scope. The functions do not expose a cuDNN graph-planning interface.

## Spatial normalization and functional state

GroupNorm and InstanceNorm take compact `[N, C, *spatial]` arrays. GroupNorm
reduces each sample over `C / num_groups` channels and their spatial elements;
InstanceNorm reduces each sample/channel over its spatial elements. Optional
weight and bias have shape `[C]` and match the input dtype. Both return `(y,)`
and support first-order gradients of all supplied operands.

`adaptive=True` on LayerNorm, RMSNorm, or InstanceNorm uses separate affine
parameters per sample. LayerNorm/RMSNorm parameters have shape
`[N, *normalized_shape]`; InstanceNorm parameters have shape `[N, C]`.
Adaptive normalization requires a weight. `zero_centered_gamma=True` uses
`1 + weight`, rounded to the weight dtype before normalization's affine
multiply. It requires a weight and can be combined with adaptive affine.
These extended affine modes also accept FP32 affine operands for FP16/BF16 input.

`batch_invariant=True` on RMSNorm selects the native batch-invariant forward
kernel on SM100/SM103/SM107. It requires ordinary shared affine parameters.
The guarantee applies to forward outputs; backward retains the existing
normalization derivative and parameter-reduction behavior.

BatchNorm returns `(y, new_running_mean, new_running_var)`. Its optional affine
vectors have shape `[C]` and match the input dtype. Running statistics are
FP32 `[C]` arrays, supplied together, and are never mutated. Pass returned state
to the next training call, including inside `jax.lax.scan`.

Training normalizes using population variance over the batch and spatial axes.
When running statistics are provided, the update is
`new_mean = (1 - momentum) * running_mean + momentum * batch_mean`; the variance
update uses the unbiased sample variance. Training requires more than one value
per channel. Without running state, the two state outputs are `None`.
Inference (`training=False`) requires running state and returns it unchanged.
State is stop-gradient; first-order gradients are defined for input, weight,
and bias in both modes. Epsilon, momentum, training, group counts and affine
options are static under `jax.jit`.

Native GroupNorm/InstanceNorm backward uses its atomic-free implementation
where eligible and the native atomic fallback otherwise. Shared affine
gradients, including adaptive affine reused across multiple rows, are not
promised to be bitwise repeatable or batch invariant. BatchNorm training is
inherently batch dependent.

## Validation

The focused suite is
[`test/python/norm/jax/test_norm_jax.py`](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/norm/jax/test_norm_jax.py).
It exercises the public entry points against numerical references and checks
the documented input contract. Passing collection or an environment skip does
not establish GPU support; qualify the suite on the target architecture with CUDA-enabled JAX
and the required CuTeDSL runtime.

The earlier single-GPU implementation was qualified on B200 with Python 3.12,
JAX/jaxlib 0.9.1, CUDA 13, and the internal CuTeDSL build
`4.9.0a0.dev0+internal.master.20261002010000.3617316`. Multiple-GPU execution
requires a separate run of the placement and compilation-reuse tests with at
least two GPUs of the target architecture visible. Mixed-architecture visibility also requires
validation with the installed CuTeDSL JAX runtime; mocked device properties
exercise frontend selection but do not qualify the runtime's binary loading.
Run the focused suite without the parent Torch
test fixtures:

```bash
python -m pytest test/python/norm/jax/ --confcutdir=test/python/norm/jax -q
```

The spatial/adaptive and BatchNorm paths have focused numerical, gradient,
state-preservation and byte-replay coverage on B200 with JAX/jaxlib 0.10.2 and
CuTeDSL 4.8.1 (CUDA 13.4 compiler). SM90, SM103, SM107, the CUDA 12 compiler
flavor, and the 4.8.0 dependency floor remain unverified for the new paths.
See the exact commands and results in the
[qualification report](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md#jax-normalization-family-extension).
