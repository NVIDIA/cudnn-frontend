
# Convolutions

## Convolution Fprop

Convolution fprop computes:

$$ response = image * filter $$

### C++ API


```
std::shared_ptr<Tensor_attributes> conv_fprop(std::shared_ptr<Tensor_attributes> image,
                                                  std::shared_ptr<Tensor_attributes> filter,
                                                  Conv_fprop_attributes);
```

Conv_fprop_attributes is a lightweight structure with setters:  
```
Conv_fprop_attributes&
set_padding(std::vector<int64_t>)

Conv_fprop_attributes&
set_stride(std::vector<int64_t>)

Conv_fprop_attributes&
set_dilation(std::vector<int64_t>)

Conv_fprop_attributes&
set_name(std::string const&)

Conv_fprop_attributes&
set_compute_data_type(DataType_t value)

Conv_fprop_attributes&
set_convolution_mode(ConvolutionMode_t mode_)
```

### Python API

- conv_fprop
    - image
    - weight
    - pre_padding
    - post_padding
    - stride
    - dilation
    - convolution_mode
    - compute_data_type
    - name

The symmetric-padding overload accepts `padding` in place of `pre_padding` and `post_padding`.

### Experimental FROST forward convolution (dense scaling and residual fusion)

`frost_conv_fprop` executes rank-5 dense 3D cross-correlation through the
standard `cudnn.pygraph` planning and execution API (enable experimental
engines with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`). In addition to plain
convolution and single unary epilogues, the dense engine fuses optional FP32
accumulator scaling and residual addition expressed with standard pointwise
nodes:

```python
g = cudnn.pygraph(
    io_data_type=cudnn.data_type.BFLOAT16,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
)
X = g.tensor_like(x_gpu, name="X")
W = g.tensor_like(w_gpu, name="W")
C = g.tensor_like(c_gpu, name="C")
alpha = g.tensor_scalar(1.0, cudnn.scalar_type.RUNTIME_PARAM, name="alpha").set_data_type(cudnn.data_type.FLOAT)
beta = g.tensor_scalar(1.0, cudnn.scalar_type.RUNTIME_PARAM, name="beta").set_data_type(cudnn.data_type.FLOAT)

acc = g.conv_fprop(X, W, padding=(1, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
blended = g.add(a=g.mul(a=acc, b=alpha), b=g.mul(a=C, b=beta))
Y = g.relu(input=blended)
Y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(y_gpu.shape).set_stride(y_gpu.stride())

g.build([cudnn.heur_mode.A])
g.execute({X: x_gpu, W: w_gpu, C: c_gpu, alpha: alpha_cpu, beta: beta_cpu, Y: y_gpu}, workspace)
```

Supported dense graph expressions (with either `mul` or `scale`, either binary
operand order, and an optional trailing unary epilogue):

| Graph expression | Runtime `alpha` | Runtime `beta` |
| --- | --- | --- |
| `conv(X, W)` | Absent | Absent |
| `alpha * conv(X, W)` | Bound/declared value | Absent |
| `conv(X, W) + C` | Absent | `1.0` |
| `conv(X, W) + beta * C` | Absent | Bound/declared value |
| `alpha * conv(X, W) + C` | Bound/declared value | `1.0` |
| `alpha * conv(X, W) + beta * C` | Bound/declared value | Bound/declared value |

Contract details:

- **FP32 host scalars**: `alpha` and `beta` must be materialized,
  pass-by-value, singleton rank 1–5 tensors with effective `FLOAT` descriptor
  dtype and no ragged offset or reordering. Supported forms are explicit
  `tensor(..., is_pass_by_value=True)` (binding required at execute),
  `tensor_scalar(float_value, RUNTIME_PARAM)` (reads the bound host FP32 buffer
  or its declared default when omitted; passing an empty buffer raises
  `ValueError`), and `tensor_scalar(float_value, COMPILE_TIME_CONST)` (uses the
  declared float value and ignores caller overrides). Set
  `.set_data_type(cudnn.data_type.FLOAT)` on `tensor_scalar` when graph I/O is
  BF16, FP16, or FP8. Integer embedded values and device-resident scalars
  decline.
- **Layouts and precision**: `X`, `W`, `Y`, and `C` must be materialized rank-5
  compact channels-last device tensors with 16-byte address and channel-row
  alignment and no ragged offsets or reordering. `C` must match `Y`'s declared
  shape, dtype, and compact channels-last layout. All convolution, pointwise,
  and epilogue compute and virtual intermediates must be FP32.
- **Zero-beta pointwise semantics**: Explicit `beta * C` always loads and
  multiplies `C`, including when runtime `beta == 0.0`, preserving `0 * NaN`
  and `0 * Inf` propagation before the unary epilogue. Graphs without a
  residual omit the source-load path completely and do not read `Y`.
- **Exact aliasing and separate source**: Separate `C`/`Y` buffers and exact
  in-place aliasing (identical address and layout through distinct graph tensor
  descriptors) share the same compiled artifact. Partial `C`/`Y` overlap, any
  `Y` overlap with `X` or `W`, and any overlap between used workspace and
  device operands are rejected with `ValueError` before launch. Read-only
  operands (`X`, `W`, `C`) may share storage, and disjoint views of one
  allocation are allowed.
- **CUDA Graph capture**: Host scalars are read on the host at enqueue/capture
  time without copies or synchronization and passed by value to the kernel.
  Captured CUDA Graphs replay with the scalar values observed during capture,
  while eager execution reads updated host scalar bindings on each call without
  recompilation.
- **Architecture and unsupported variants**: Requires SM100 or SM103 and
  `nvidia-cutlass-dsl >= 4.9`. BF16 C96/K96 and C96/K192 causal 3x3x3
  convolutions remain SM100-only and permit scaling and residual addition,
  while continuing to decline unary epilogues. Block-scale (NVFP4) scaling and
  residual fusion, terminal block-scale quantization with scaling/residual,
  activation before residual addition, materialized or multi-consumer
  intermediates, broadcast residuals, and execute-time shape/stride overrides
  decline so cuDNN backend plans remain eligible.

## CuTe DSL Fused Conv3D + Post-Operations

The experimental direct Python APIs `Conv3dRmsNormSiluSm100` and
`Conv3dRmsNormSiluPadSm100` fuse Conv3D with bias, optional residual addition,
channel RMS normalization, affine scale, and SiLU. Related variants provide
raw Conv3D, bias/residual/spatial padding, and causal input packing plus Conv3D.
These APIs are not selected automatically by `cudnn.pygraph`.

### Current Limitations

- SM100 or SM103 GPUs, `nvidia-cutlass-dsl >= 4.9`, and BF16 or FP32/TF32 inference;
  no backward implementation.
- Fixed `3x3x3` convolution, unit stride and dilation, and one group. The
  valid-convolution APIs consume already-padded input when padding is needed.
- Selected Wan 2.1 and Wan 2.2 encoder/decoder channel pairs. Integrated normalization
  supports Co=96/160/192/256/320; wider outputs compose raw convolution with standalone
  normalization. The causal variant supports `12->160`. See the per-variant table below.
- FP32 convolution requires explicit TF32 permission and input-rounding workspace.
  Strict FP32 convolution stays with the caller, composed with FP32 standalone post-ops.
- Contiguous NTHWC activations, except `CausalConv3dWithCacheSm100`, which accepts
  strided NCTHW input. Weights require variant-specific packing before execution.
- Normalization uses an L2-norm clamp followed by `sqrt(C)` scaling, with fixed
  storage-dtype rounding points; it is not arbitrary-epsilon RMSNorm.
- Padding/cache layouts are fixed for streaming convolution. The fused
  normalization-and-padding variant writes current frames and zeros but leaves
  existing-history interiors for the caller to fill.

See the [fused Conv3D + post-operations API reference](/operations/Convolutions/conv3d_postops)
for the complete per-variant channel table, tensor shapes, normalization math,
weight formats, and history/stream contracts.

## Convolution Dgrad

Convolution dgrad computes data gradient during backpropagation.

### C++ API

```
std::shared_ptr<Tensor_attributes> conv_dgrad(std::shared_ptr<Tensor_attributes> dy,
                                                  std::shared_ptr<Tensor_attributes> w,
                                                  Conv_dgrad_attributes);
```

Conv_dgrad_attributes is a lightweight structure with setters:  
```
Conv_dgrad_attributes&
set_padding(std::vector<int64_t>)

Conv_dgrad_attributes&
set_stride(std::vector<int64_t>)

Conv_dgrad_attributes&
set_dilation(std::vector<int64_t>)

Conv_dgrad_attributes&
set_name(std::string const&)

Conv_dgrad_attributes&
set_compute_data_type(DataType_t value)

Conv_dgrad_attributes&
set_convolution_mode(ConvolutionMode_t mode_)
```

### Python API

- conv_dgrad
    - loss
    - filter
    - pre_padding
    - post_padding
    - stride
    - dilation
    - convolution_mode
    - compute_data_type
    - name

`conv_dgrad` infers the dims of the returned dX from `loss`, `filter` and the padding/stride/dilation
attributes; per spatial axis the inferred extent is
`(S_loss - 1) * stride + (R - 1) * dilation + 1 - (pre_padding + post_padding)` (minus `2 * padding` for
the symmetric-padding overload). With `stride > 1` the forward extent division loses the remainder, so
the inferred dX can be smaller than the forward input even without padding: a 32x32 input with a 3x3
filter infers a 31x31 dX at stride 2 and padding 0, while stride 1 with padding 1 infers 32x32. Set the
dims and strides explicitly to get a dX shaped like the forward input:

```python
dX = graph.conv_dgrad(loss=dY, filter=W, padding=[1, 1], stride=[2, 2], dilation=[1, 1])
dX.set_output(True).set_dim(list(X.get_dim())).set_stride(list(X.get_stride()))
```

The symmetric-padding overload accepts `padding` in place of `pre_padding` and `post_padding`.

### Experimental FROST data gradient

`frost_conv_dgrad` executes a single unit-stride `graph.conv_dgrad(loss=dY, filter=W, ...)`
through the existing graph planning and execution API. Enable experimental
engines with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`; this engine remains behind
backend plans in automatic ranking. Select its plan explicitly when qualifying
it. Forward convolution, data gradients, and weight gradients have separate
engine families; `frost_conv_dgrad` owns slot 0 of the data-gradient family
(engine ID 21300). Public engine/knob records can be replayed with
`create_execution_plan`.

The functional implementation accepts:

- SM100 or SM103 and CuTeDSL 4.9 or newer. SM100 has execution evidence;
  SM103 and other compiler versions/flavors remain unverified.
- Matching dY/W storage from FP16, BF16, FP32 (TF32 MMA), FP8 E4M3, or
  FP8 E5M2, independently combined with any of those five dX storage types.
  Accumulation is FP32. FP8 is unscaled; scale tensors are not accepted.
- Positive rank-5 compact channels-last tensors: logical NKZPQ for dY,
  KCTRS for W, and NCDHW for dX. Ungrouped cross-correlation only.
- Independent pre/post padding, unit spatial stride `(1, 1, 1)`, and positive
  dilation. Each axis must satisfy `(filter_extent - 1) * dilation <= 31`.
  The rank-5 im2col corners over dY are
  `lower = padding_before - (filter_extent - 1) * dilation` and
  `upper = -padding_after`, both in `[-16, 15]`.
  Padding is nonnegative and output dimensions must match `loss`.
- Partial channel and reduction tiles. Every tensor address and channel-row
  pitch must be 16-byte aligned: K must be a multiple of `16 / input_bytes`,
  and C a multiple of both `16 / input_bytes` and `16 / output_bytes`.
  Descriptor and signed 32-bit scheduler bounds are checked before compilation.
- One optional unary epilogue from the existing FROST convolution vocabulary
  (including ReLU slope/clips, leaky-ReLU slope, and swish beta) or one binary
  activation-backward epilogue (`relu_backward`, `leaky_relu_backward`,
  `gelu_backward`, `gelu_approx_tanh_backward`, `swish_backward`,
  `sigmoid_backward`, `tanh_backward`, `elu_backward`, `softplus_backward`).
  Its virtual `conv_dgrad` intermediate (passed on `loss` / `IN_0`) and
  computation must be FP32. For binary `*_backward` epilogues, the saved
  pre-activation tensor (`input` / `IN_1`) must be a materialized rank-5
  compact channels-last tensor matching `dX`'s dimensions, using any of the
  five supported storage dtypes with 16-byte address and channel-row alignment.
  The epilogue runs once in FP32 registers after the entire reduction, before
  conversion to dX storage. Extra graph nodes and materialized intermediates
  are declined.

The conservative default is `TILE_M=128`, `TILE_N=128`, `TILEK=128`
(bytes), `CTA_GROUP=1`, and `STAGES=6`. Public knob replay permits M=64/128,
N=32 through 256 in steps of 32, reduction stages of 64/128 bytes,
one-/two-CTA MMA groups, and `STAGES` from 2 through 6 (clamped to the
device's per-block opt-in shared-memory capacity). Two inter-tile accumulator
stages in TMEM and two output-store stages overlap consecutive work items, with
the same epilogue `TILE_N` alignment rules as `frost_conv_wgrad`.

Every work item completes the unsplit reduction over `(T, R, S, K)` for one
`(N*D*H*W, C)` output tile. The persistent kernel uses reversed-filter im2col
dY TMA loads (K-major operand A), tiled W TMA loads (MN-major operand B), and
2D tiled dX TMA stores. Execution launches one kernel on the caller's stream,
needs zero workspace bytes, and supports CUDA-graph capture.

## Convolution Wgrad

Convolution wgrad computes weight gradient during backpropagation.

### C++ API

```
std::shared_ptr<Tensor_attributes> conv_wgrad(std::shared_ptr<Tensor_attributes> dy,
                                                  std::shared_ptr<Tensor_attributes> x,
                                                  Conv_wgrad_attributes);
```

Conv_wgrad_attributes is a lightweight structure with setters:  
```
Conv_wgrad_attributes&
set_padding(std::vector<int64_t>)

Conv_wgrad_attributes&
set_stride(std::vector<int64_t>)

Conv_wgrad_attributes&
set_dilation(std::vector<int64_t>)

Conv_wgrad_attributes&
set_name(std::string const&)

Conv_wgrad_attributes&
set_compute_data_type(DataType_t value)

Conv_wgrad_attributes&
set_convolution_mode(ConvolutionMode_t mode_)
```

### Python API

- conv_wgrad
    - image
    - loss
    - pre_padding
    - post_padding
    - stride
    - dilation
    - convolution_mode
    - compute_data_type
    - name

`conv_wgrad` cannot infer the dims of the returned dW from the graph inputs; set them explicitly
(the filter dims/strides) before marking it an output, otherwise graph construction fails with `dims not set`:

```python
dW = graph.conv_wgrad(image=X, loss=dY, padding=[1, 1], stride=[2, 2], dilation=[1, 1])
dW.set_output(True).set_dim(list(W.get_dim())).set_stride(list(W.get_stride()))
```

The symmetric-padding overload accepts `padding` in place of `pre_padding` and `post_padding`.

### Experimental FROST weight gradient

`frost_conv_wgrad` executes a single `graph.conv_wgrad(image=X, loss=dY, ...)`
through the existing graph planning and execution API. Enable experimental
engines with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`; this engine remains behind
backend plans in automatic ranking. Select its plan explicitly when qualifying
it. Forward convolution and weight gradients have separate engine families;
`frost_conv_wgrad` owns slot 0 of the weight-gradient family (engine ID 21200).
Public engine/knob records can be replayed with `create_execution_plan`.

The functional implementation accepts:

- SM100 or SM103 and CuTeDSL 4.9 or newer. SM100 has execution evidence;
  SM103 and other compiler versions/flavors remain unverified.
- Matching X/dY storage from FP16, BF16, FP32 (TF32 MMA), FP8 E4M3, or
  FP8 E5M2, independently combined with any of those five dW storage types.
  Accumulation is FP32. FP8 is unscaled; scale tensors are not accepted.
- Positive rank-5 compact channels-last tensors: logical NCDHW for X,
  NKZPQ for dY, and KCTRS for dW. Declare dW dimensions and strides explicitly.
  Ungrouped cross-correlation only.
- Independent pre/post padding, spatial strides from 1 through 8, and positive
  dilation. Each axis must satisfy `(filter_extent - 1) * dilation <= 31`.
  The rank-5 im2col corners are
  `lower = -padding_before` and
  `upper = padding_after - (filter_extent - 1) * dilation`, both in `[-16, 15]`.
  Padding is nonnegative and output dimensions must be positive.
- Partial channel and reduction tiles. Every tensor address and channel-row
  pitch must be 16-byte aligned: K must be a multiple of `16 / input_bytes`,
  and C a multiple of both `16 / input_bytes` and `16 / output_bytes`.
  `L = N * Z * P * Q` is the reduction length, distinct from output-channel K;
  `L` must be less than `262144` and need not fill a reduction stage. Descriptor
  and signed 32-bit scheduler bounds are checked before compilation.
- One optional unary epilogue from the existing FROST convolution vocabulary,
  including ReLU slope/clips, leaky-ReLU slope, and swish beta. Its virtual
  intermediate and computation must be FP32. The epilogue runs once after
  the entire reduction, before conversion to dW storage. Extra graph nodes
  and materialized intermediates are declined.

The conservative default remains `TILE_M=128`, `TILE_N=128`, `TILEK=128`
(bytes), `CTA_GROUP=1`, and `STAGES=6`. Public knob replay permits M=64/128,
N=32 through 256 in steps of 32, reduction stages of 64/128/256 bytes,
one-/two-CTA MMA groups, and `STAGES` from 2 through 6 (clamped to the
device's per-block opt-in shared-memory capacity). M is per CTA; N is the
output width of the MMA (the paired CTAs stage half of operand X's N
channels each). Two inter-tile accumulator stages in TMEM and two
output-store stages overlap consecutive work items.

The implemented TMEM load/store paths impose these epilogue restrictions:

| Per-CTA M | CTA group | dW dtype | Legal TILE_N |
| --- | --- | --- | --- |
| 64 | 1 | FP8 E4M3/E5M2 | Multiples of 64 |
| 64 | 1 | FP16/BF16/FP32 | Multiples of 32 |
| 64 | 2 | All five | Multiples of 64 |
| 128 | 1 or 2 | All five | Multiples of 32 |

Every work item completes the unsplit reduction for one `(K, C)` output tile
and one filter position. The persistent kernel uses tiled dY TMA loads,
im2col X TMA loads, MN-major MMA operands, and tiled dW TMA stores. TF32 uses
128-byte swizzling with 32-byte atomicity. Rank-5 im2col filter offsets are
five bits; the engine rejects larger offsets before kernel compilation. Execution
launches one kernel on the caller's stream, needs zero workspace bytes, and
supports CUDA-graph capture.

Tensor dimensions and convolution geometry are runtime values. Supported shapes
share one compiled artifact per device/target, input/output dtype, pipeline
configuration, and epilogue (including scalar attributes). Unsupported
configurations decline before JIT compilation. There is no performance-based
configuration selector in this milestone.

Replay determinism and batch-reduction invariance are separate: dW reduces the
batch axis, so splitting or reordering that reduction can change FP32 rounding.
See the [determinism support page](/operations/determinism) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md))
and [qualification report](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md#frost-convolution-weight-gradient).
