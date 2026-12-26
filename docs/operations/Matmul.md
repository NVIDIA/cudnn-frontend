# Matmul

The Matmul operation computes:

$$ C[M, N] = A[M, K] * B[K, N] $$

Last two dimensions of input dimensions are interpreted as M, N, K. All other preceding dimensions are interpreted as batch dimensions. The operation also has broadcasting capabilities which are described in [cudnn backend's matmul operation](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-matmul-descriptor).

### Tensor rank

Which ranks build depends on the engine that serves the graph:

- **cuDNN backend engines** take exactly rank-3 tensors: A `[B, M, K]`, B `[B, K, N]` and C `[B, M, N]`. A batch extent of 1 on A or B broadcasts across the other operand's batch. Rank-2 and rank-4 or higher graphs are declined when the plans are built with `cudnnGraphNotSupportedError`. Write the plain product `C[M, N] = A[M, K] * B[K, N]` as `[1, M, K] x [1, K, N] -> [1, M, N]`, and fold several batch dimensions into one before building the graph. C must be rank 3 as well: on SM90, rank-3 inputs with a rank-2 C were declined.
- **The FROST GEMM engine** (opt-in with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1` on the GPUs it serves) supports rank-2 graphs and folds leading batch dimensions for rank-4 or higher graphs when they can be represented by one affine batch stride. After padding shorter batch prefixes with leading ones, each input's batch prefix must either match the output batch prefix or consist entirely of ones. Partial or crossed broadcasting, such as A `[2, 1, M, K]` and B `[1, 3, K, N]`, is not supported. Non-affine batch layouts are also declined rather than copied.

Measured with cuDNN 9.27 and fp16 inputs. On SM90 and SM103 the backend engines served only rank 3. On SM103 with FROST enabled, ranks 2 through 5 were served.

## C++ API

```
std::shared_ptr<Tensor_attributes>
Matmul(std::shared_ptr<Tensor_attributes> a, std::shared_ptr<Tensor_attributes> b, Matmul_attributes);
```

Matmul attributes is a lightweight structure with setters:  
```
Matmul_attributes&
set_name(std::string const&)

Matmul_attributes&
set_compute_data_type(DataType_t value)
```
## Python API

- matmul
    - A
    - B
    - name
    - compute_data_type

### Batch-invariant BF16 forward

The Python graph API offers the `batch_invariant_gemm` engine on SM90, SM100, SM103, SM107 and SM120 (cc 12.0, NVFP4 forward only). Request it with the `BATCH_INVARIANT` numerical note on both the rollout and training forward graphs.

```python
g = cudnn.pygraph(
    io_data_type=cudnn.data_type.BFLOAT16,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
)
a = g.tensor(dim=[1, m, k], stride=[m * k, k, 1], data_type=cudnn.data_type.BFLOAT16)
b = g.tensor(dim=[1, k, n], stride=[n * k, 1, k], data_type=cudnn.data_type.BFLOAT16)
y = g.matmul(A=a, B=b)
y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
g.build()
```

On the same architecture and software stack, a row with identical inputs, weights
and bias follows the same K16 FP32 accumulation order at any batch size or row
position. The weight shape fixes the number and order of K chunks. The engine
can change the tile shape, cluster layout and number of resident clusters to
suit the GPU and the number of rows. It adds the K chunks in the same order
whether it folds them through scratch, within a CTA or across the CTAs of a
cluster. To include
a BF16 column bias, keep the matmul intermediate in FP32 and use `g.add` with
FP32 compute before the output conversion.

The output can be `BFLOAT16` or `FLOAT`. An FP32 output, for example router
logits, stores the FP32 sum without rounding to BF16. It uses the same
accumulation order as the BF16 output, so the BF16 output equals the FP32
output rounded to nearest even.

On SM90 the engine runs the same class contract (chunk count from the weight shape, K16 steps ascending within a chunk,
chunks added in order) on wgmma, with BF16 inputs only. Its bits are not specified to equal those of SM100, SM103 or
SM107, so run rollout and training on the same architecture family.

The engine accepts rank-2 matrices or rank-3 matrices with a singleton batch
dimension, positive M, and positive K and N divisible by eight. A has row-major
layout with a leading dimension divisible by eight. B is compact row-major or
column-major. Output is contiguous row-major and the operand pointers require
16-byte alignment. Build a graph for each distinct shape. Allocate
`g.get_workspace_size()` bytes of scratch for execution, with separate scratch
for concurrent launches. Requesting the note on an unsupported graph raises
`cudnnGraphNotSupportedError`. For a linear layer `Y = X @ W.T + bias`, training
can use native cuDNN matmul plans to compute `dX = dY @ W` and `dW = dY.T @ X`,
and an FP32 sum over the rows of `dY` for the bias gradient. The backward graphs
use the saved input and weight and do not require the `BATCH_INVARIANT` note.
See the [determinism support matrix](https://docs.nvidia.com/cudnn/operations/determinism).

### Batch-invariant FP32-weight (TF32) forward

The same engine takes an FP32 weight, for example an lm_head or router weight, against a
BF16 or FP32 activation, with FP32 accumulation and a `FLOAT` or `BFLOAT16` output.
The tensor cores read both operands as TF32: each FP32 value is rounded to 10 mantissa
bits, to nearest even. A BF16 activation is exactly representable in TF32. Depending on
the GPU and shape, the engine stores the widened FP32 values in shared memory, tensor
memory (TMEM), or a workspace buffer. All three paths produce the same bits as an
FP32 copy of the activation. These plans carry the `DOWN_CONVERT_INPUTS` numerical
note, so `g.deselect_numeric_notes([cudnn.numerical_note.DOWN_CONVERT_INPUTS])` declines
them.

```python
a = g.tensor(dim=[m, k], stride=[k, 1], data_type=cudnn.data_type.BFLOAT16)
w = g.tensor(dim=[k, n], stride=[1, k], data_type=cudnn.data_type.FLOAT)  # an (N, K) weight
y = g.matmul(A=a, B=w)
y.set_output(True).set_data_type(cudnn.data_type.FLOAT)
g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
```

The batch-invariance contract is the BF16 one, with K8 TF32 steps. The weight must be
K-major (the `(N, K)` layout of a linear layer) and the graph takes no bias. Weights of at
most 2048 columns split K into chunks of at most 1024 elements; the split depends only on
the weight shape.

### Batch-invariant FP8 and FP4 forward

Select `cudnn.numerical_note.BATCH_INVARIANT` on the training graph and pass
`batch_invariant=True` to the corresponding FlashInfer rollout operation.
Use FP32 compute and intermediate tensors, then set the final output to
`BFLOAT16` or `HALF`. The input dtype, scale format and graph operations
identify the numerical recipe.

| FlashInfer operation | Inputs | Scale operations in the training graph |
| --- | --- | --- |
| `bmm_fp8` | E4M3 × E4M3 or E5M2 × E5M2 | Multiply two FP32 device scalars, then multiply the FP32 matmul result by their product. Supports multiple independent batch elements. |
| `gemm_fp8_nt_groupwise` | E4M3 × E4M3 | Dequantize A in [1, 128] blocks and B in [128, 128] blocks with FP32 scales. The engine scales each K-block product before adding it to the running sum. |
| `mm_mxfp8` | E4M3 × E4M3 | E8M0 block scales along K, 32 elements per scale. |
| `mm_fp4` (NVFP4) | E2M1 × E2M1 | E4M3 block scales along K, 16 elements per scale. Optional FP32 output multiplier. |
| `mm_fp4` (MXFP4) | E2M1 × E2M1 | E8M0 block scales along K, 32 elements per scale. Optional FP32 output multiplier. |
| `mm_mxfp8_mxfp4` | E4M3 × E2M1 | E8M0 block scales along K, 32 elements per scale. Optional FP32 output multiplier. |

On SM90 the engine runs per-tensor E4M3 and E5M2 only, with a K-major (`(N, K)`) weight, since wgmma reads 8-bit
operands K-major. FP8 wgmma accumulates in reduced precision, so each 128-element K block's product starts from zero
and is added to the FP32 accumulator with round-to-nearest; the scale product then multiplies the sum. As with BF16,
the SM90 bits are not specified to equal those of SM100, SM103 or SM107. No FlashInfer rollout operation reaches the
SM90 class: build the same scaled graph for rollout.

On SM120 (cc 12.0), the engine serves NVFP4 (`FP4_E2M1` x `FP4_E2M1` with `FP8_E4M3` 16-element `F8_128x4` scales, optional FP32 `alpha`, `BF16` or `HALF` output, K-major weight, `N % 8 == 0`, `K % 32 == 0` and `lda % 32 == 0`). It uses warp-scoped `mma.sync` (`m16n8k64`) with the shared weight-dependent chunk rule (`chunks_for`), and a workspace-split ordered fixup when `chunks > 1`. Repeatability, batch invariance, independent references, and goldens are verified on RTX PRO 6000 (cc 12.0) for the tested forward configurations; warm stress of the refilled stage is not qualified on the 1-CTA/SM production schedule. The SM120 bits are not specified to match SM100, SM103 or SM107. SM121 (GB10) is unsupported pending native hardware qualification. No FlashInfer rollout operation reaches the SM120 class yet: build the same scaled graph for rollout.

All these paths require N divisible by 8. Per-tensor FP8 requires K divisible
by 16 (and N divisible by 16 for row-major B). Groupwise FP8 requires a whole
number of 128-element K blocks. MX/NV paths take K-contiguous operands and K
divisible by 32. Mixed MXFP8 × MXFP4 additionally requires K divisible by
128 on SM100/103 and a 32-byte-aligned weight pointer because TMA unpacks
the FP4 weights. On SM107 the packed weight pointer needs 16-byte alignment.
Weight views must retain this alignment; execution rejects misaligned pointers
before launching a kernel. To request programmatic dependent launch for that mixed
projection, pass `enable_pdl=True` to `g.matmul`.

For example, given descriptors for MXFP4 A, B and their two scale buffers,
build the training forward as follows.

```python
x = g.block_scale_dequantize(input=a, descale=sa, block_size=[1, 32])
w = g.block_scale_dequantize(input=b, descale=sb, block_size=[32, 1])
p = g.matmul(A=x, B=w)
y = g.mul(a=p, b=alpha)  # Omit the multiply when alpha is absent.
y.set_output(True).set_data_type(cudnn.data_type.HALF)
g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
g.build()
```

Describe A and B with logical dimensions `[M, K]` and `[K, N]`. For FP4,
each byte stores two adjacent K elements. For MX and NV block scales, use
`tensor_reordering.F8_128x4`. Round the number of rows up to 128 and the
number of K blocks up to 4. For A, describe this padded scale buffer as
`[padded_M, padded_blocks]` with strides `[padded_blocks, 1]`. For B, use
`[padded_blocks, padded_N]` with strides `[1, padded_blocks]`.
When extracting or permuting rows for rollout, move their logical activation
scales together with the quantized payload and repack the scale buffer.

The bitwise forward contract applies on the same GPU architecture and software stack with fixed weights, scales, output dtype and logical input rows (verified on SM120 cc 12.0 for NVFP4; see the [determinism support matrix](https://docs.nvidia.com/cudnn/operations/determinism)). Training can compute gradients for the effective floating-point operands using native cuDNN matmuls. A scalar output multiplier also multiplies the upstream gradient. The SM120 NVFP4 batch-invariant path is forward-only; backward batch invariance is not covered.
A Lean model in `test/python/gemm/batch_invariant/lean/` proves that every modelled plan satisfying its `PlanOK` hypotheses (instruction format and chunk count of the shape's class, the same padded K-step count) computes the class's reduction: the K-step fold, the chunk fold (workspace fixup, in-CTA running sum or in-cluster fold), the block-scale promotion and the epilogue chain. It does not cover every record the engine could admit: a test checks those hypotheses on the records the Python schedule admits for a finite grid of shapes and batch sizes. Tile, cluster and raster choices are not modelled, and the model proves invariance, not that the product is correct. The SM120 NVFP4 additions prove the named opaque `mma64bs_sm120` model terms and finite generated records; hardware correctness and bit exactness are established separately by the GPU tests.
See the [batch-invariant tests](../../test/python/gemm/batch_invariant/README.md) for executable graphs.
The [forward benchmark](../../benchmark/gemm/benchmark_batch_invariant.py) measures the selected
engine and the native cuDNN plan for the same graph. Pass `--flashinfer-legacy` to include
the original FlashInfer kernels.
