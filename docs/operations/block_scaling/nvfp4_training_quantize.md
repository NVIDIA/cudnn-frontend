# NVFP4 Training Quantization

**Experimental.** `cudnn.ops.nvfp4_training_quantize_forward` and
`cudnn.ops.nvfp4_weight_2d_quantize_forward` provide SM100+ CuTeDSL NVFP4
quantizers tailored for NVFP4 training recipes:

- **Activation quantization (`nvfp4_training_quantize_forward`)**:
  - 1D rowwise (`[M, K]` or `[B, M, K]`, arbitrary `M > 0`, `K % 16 == 0`) or
    single-pass `128x128` XOR-swizzled SMEM dual output (rowwise `[M, K/2]`
    plus transposed colwise `[K, ceil(M/16)*8]`).
  - Optional fused single-kernel auto-amax (`encode_scale=None`, CUDA-graph
    capturable via a self-resetting atomic arrival counter).
  - Optional hardware stochastic rounding (`cvt.rs.satfinite.e2m1x4.f32`
    driven by Philox4x32-7) on SM100, SM103 and SM107 only.
  - Optional orthogonal 16-point Random Hadamard Transform (`rht_row`, `rht_col`).
- **2D weight quantization (`nvfp4_weight_2d_quantize_forward`)**:
  - Single-pass `128x128` 2D `16x16` block-scaled quantization for dense
    `[N, K]` or MoE `[E, N, K]` weights (`N % 16 == 0`, `K % 16 == 0`).
  - Every `16x16` block shares one E4M3 scale factor, guaranteeing bitwise
    transpose identity: `dequant(W).transpose(-1, -2) == dequant(W^T)`.
  - Optional 16-row gate/up interleaving (`gate_up_interleave=True`,
    `N % 32 == 0`) on forward `W` while keeping `W^T` in logical order.

## Tensor contract

All inputs must be C-contiguous CUDA tensors (`bf16`, `fp16`, or `fp32`) with a
16-byte aligned base pointer on SM100 or newer. When `encode_scale` is supplied,
it must be a contiguous 1-element `float32` tensor on the same CUDA device.

### `nvfp4_training_quantize_forward`

| Output key | Shape | Dtype / layout |
|---|---|---|
| `packed_tensor` | `[..., K / 2]` | `torch.float4_e2m1fn_x2` (or `uint8` carrier) |
| `scale_tensor` | `[ceil_128(M), ceil_4(K / 16)]` (`F8_128x4`) or `[..., K / 16]` | `torch.float8_e4m3fn` |
| `colwise_packed_tensor` *(if `return_colwise=True`)* | `[K, ceil_16(M) / 2]` | `torch.float4_e2m1fn_x2` |
| `colwise_scale_tensor` *(if `return_colwise=True`)* | `[ceil_128(K), ceil_4(ceil_16(M) / 16)]` or `[K, ceil_16(M) / 16]` | `torch.float8_e4m3fn` |
| `encode_scale` | `[1]` | `torch.float32` (`2688.0 / amax` when auto-derived) |
| `decode_scale` | `[1]` | `torch.float32` (`1.0 / encode_scale`) |

### `nvfp4_weight_2d_quantize_forward`

| Output key | Shape (2D / 3D) | Dtype / layout |
|---|---|---|
| `packed_tensor` | `[N, K / 2]` / `[E, N, K / 2]` | `torch.float4_e2m1fn_x2` |
| `scale_tensor` | `[ceil_128(N), ceil_4(K / 16)]` / `[E, ceil_128(N), ceil_4(K / 16)]` | `torch.float8_e4m3fn` |
| `transposed_packed_tensor` *(if `return_transpose=True`)* | `[K, N / 2]` / `[E, K, N / 2]` | `torch.float4_e2m1fn_x2` |
| `transposed_scale_tensor` *(if `return_transpose=True`)* | `[ceil_128(K), ceil_4(N / 16)]` / `[E, ceil_128(K), ceil_4(N / 16)]` | `torch.float8_e4m3fn` |
| `encode_scale`, `decode_scale` | `[1]` | `torch.float32` |

## Usage

```python
import torch
import cudnn

# Dual rowwise + colwise activation quantization with RHT on the colwise (wgrad) operand
x = torch.randn((8192, 7168), device="cuda", dtype=torch.bfloat16)
act = cudnn.ops.nvfp4_training_quantize_forward(
    x,
    return_colwise=True,
    rht_row=False,
    rht_col=True,
    stochastic_rounding=False,
)

# 2D 16x16 weight quantization emitting bitwise-consistent W and W^T (dense or MoE [E, N, K])
w = torch.randn((32, 4096, 7168), device="cuda", dtype=torch.bfloat16)
w_q = cudnn.ops.nvfp4_weight_2d_quantize_forward(w, return_transpose=True)
```

Requires CuTeDSL (`nvidia-cutlass-dsl >= 4.8.0`) and an SM100+ GPU. SM107 requires
a DSL build with the `sm_107a` target and a CUDA 13.4 or newer DSL compiler.

> **Scaling semantics note**: When `encode_scale=None`, `nvfp4_training_quantize_forward`
> computes a single shared pre-RHT global amax across the input tensor (shared by both
> rowwise and colwise outputs when `return_colwise=True`), and
> `nvfp4_weight_2d_quantize_forward` computes a single global amax across the entire 2D
> or 3D weight tensor. For nonzero inputs, `encode_scale = 2688.0 / amax` is preserved
> down to FP32 representability (`amax >= 8e-36`, avoiding `Inf`); all-zero inputs emit
> `encode_scale = decode_scale = 1.0`. Callers needing a separate post-RHT amax or
> per-expert global scale can supply an explicit 1-element `encode_scale`.
>
> **Stochastic rounding RNG semantics**: When `stochastic_rounding=True`, Philox4x32-7
> draws are deterministic functions of `(group_index, rng_offset, rng_seed)` (with
> distinct substreams for rowwise and colwise outputs). Keeping `(rng_seed, rng_offset)`
> fixed guarantees bitwise-reproducible draws across repeated calls and CUDA Graph
> replays. This repeatability assumes fixed coordinates. Moving examples within
> a batch can change the group index and the draws. Advance `rng_offset` or
> change `rng_seed` on a new launch or capture for fresh draws. Replaying an
> existing CUDA Graph uses the captured values.
