# Fused NVFP4 Quantize-Dequantize (QDQ)

**Experimental.** `cudnn.ops.nvfp4_qdq_forward` and `cudnn.ops.nvfp4_qdq_grouped_forward`
provide register-resident 1x16 NVFP4 quantize-dequantize (QDQ) for fake
quantization-aware training (fake QAT) and W4A16 reinforcement learning recipes.

The QDQ kernels keep the E4M3 block scale and packed E2M1 values in registers and write
only the dequantized BF16 or FP16 tensor, avoiding intermediate FP4 and block-scale
global memory traffic. Their numerical contract matches Transformer Engine's 1D, 1x16,
per-tensor NVFP4 implementation (https://github.com/NVIDIA/TransformerEngine/pull/2972
and https://github.com/NVIDIA/TransformerEngine/pull/3068) bit-for-bit across standard
NVFP4 and the full Four Over Six matrix (MAE/MSE, E4M3-max 256/448, exact and FP16
candidate-error evaluation).

These kernels originate from the W4A16 RL fake-QAT recipe described in
["Faster-than-light NVFP4 decode—with precision"](https://humansand.ai/blog/faster-than-light-nvfp4-decode)
and were developed in https://github.com/radixark/miles/pull/2864 and
https://github.com/radixark/miles/pull/5206, with vectorized I/O, FP4 conversion, and
Four Over Six structure adapted from FlashInfer's CuTe DSL NVFP4 quantizer
(https://github.com/flashinfer-ai/flashinfer/pull/3448).

## Requirements

- CuTe DSL ≥ 4.8.0 (`nvidia-cutlass-dsl[cu13]>=4.8.0`). Older versions are rejected with
  an `ImportError` naming the version before the kernel module is imported.
- Datacenter Blackwell / Rubin compute capability: SM100, SM103, or SM107 (SM107 requires
  a CuTe DSL bound to CUDA ≥ 13.4).

## Recipes

### Standard NVFP4 (`use_4over6=False`, `e4m3_max=448`)

Given per-tensor FP32 `amax` and 16-element contiguous blocks along the last dimension:

```text
S_enc       = min( (448 * 6) / amax, FLT_MAX ), or 1.0 when amax == 0 or S_enc == 0
S_dec       = rcp_rn( S_enc )
block_amax  = max_j |x_j|                                          (in BF16/FP16, widened to FP32)
sf          = cvt_rn_satfinite_e4m3( 0 if block_amax == 0 else block_amax * (S_enc * fp32(1/6)) )
inv_scale   = min( rcp_rn( sf * S_dec ), FLT_MAX )
q_j         = cvt_rn_satfinite_e2m1( x_j * inv_scale )             (signed zero preserved)
final_scale = (sf * amax) * fp32(1 / (448 * 6))
y_j         = cvt_rn_bf16_or_fp16( q_j * final_scale )
```

### Four Over Six (`use_4over6=True`, `e4m3_max in {256, 448}`, `error_mode in {"MAE", "MSE"}`)

For each 16-element block, two E4M3 block scales are evaluated:

```text
S_enc       = min( (e4m3_max * 6) / amax, FLT_MAX ), or 1.0 when amax == 0 or S_enc == 0
scale6_hp   = (block_amax / 6.0) * S_enc
scale4_hp   = scale6_hp * 1.5
sf4, sf6    = cvt_rn_satfinite_e4m3( min(scale4_hp, 448.0), min(scale6_hp, 448.0) )
```

Both candidates are quantized to E2M1 and scored by sequential FP32 accumulation of
elementwise `|dq_j - x_j|` (`MAE`) or `(dq_j - x_j)^2` (`MSE`), either in exact FP32
(`error_use_fast_math=False`) or with FP16-rounded candidate dequantization
(`error_use_fast_math=True`, matching Transformer Engine's
`NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH=1` contract). Candidate 4 is selected strictly when
`err4 < err6` (ties select candidate 6).

## Tensor contract

- `input`: contiguous, non-negative-view (`not input.is_neg()`) CUDA tensor of dtype
  `torch.bfloat16` or `torch.float16`, `rank >= 1`, shape `(..., K)` with `K` a positive
  multiple of 16, `0 < numel <= 2^31 - 1` per tensor, and 16-byte aligned base pointer
  (32-byte alignment selects the 256-bit vectorized `v8.u32` load/store specialization;
  16-byte alignment falls back to 128-bit `v4.u32`). Lazy negative views (`is_neg()`) are
  rejected across `input`, `amax`/`amaxes`, `out`, and `ptr_table` because kernels read and
  write raw storage pointers.
- `amax` / `amaxes`: optional 1-element FP32 CUDA tensor(s) on `input.device`. When
  omitted (and `ptr_table` is not provided), per-tensor FP32 amax is computed internally
  via a fast NaN-propagating, bitwise-deterministic CuTe DSL reduction kernel (zero H2D
  copies; CUDA-graph capture safe once warmed up). **Precedence with `ptr_table`:**
  whenever `ptr_table` is passed to `nvfp4_qdq_grouped_forward` (whether `amaxes` is
  supplied or `None`), omitted amaxes are **not** computed automatically and the kernel
  always reads amax device addresses from `ptr_table[E:2E]`. Passing `amaxes` alongside
  `ptr_table` validates dtype/shape/device and `out` overlap and helps keep those buffers
  alive, but does not override `ptr_table[E:2E]` — callers must keep `ptr_table[E:2E]`
  synchronized with `amaxes` (or update the referenced amax buffers in place).
- `out`: optional preallocated contiguous output buffer on `input.device` (exact in-place
  `out is input` / `out[i]` matching `inputs[i]` is supported when amax and pointer-table
  storage are disjoint; partial/cross-expert overlap and overlap with supplied `amax`,
  `amaxes`, or `ptr_table` are rejected).
- **Return contract (`TupleDict`):** both operations return a `TupleDict`:
  `nvfp4_qdq_forward` returns `TupleDict(out=...)` (unpacks as `(w_qdq,) = ...` or accesses
  `result["out"]`), and `nvfp4_qdq_grouped_forward` returns `TupleDict(outputs=...)` where
  `outputs` is a tuple of dequantized tensors matching `inputs` (unpacks as
  `(experts_qdq,) = ...` or accesses `result["outputs"]`).
- `ptr_table` (`nvfp4_qdq_grouped_forward`): optional caller-owned 1-D contiguous
  `torch.int64` CUDA tensor of length `2 * E` laid out as
  `[in_0, ..., in_{E-1}, amax_0, ..., amax_{E-1}]` (must not overlap `out`). When provided
  for homogeneous groups, all `E` tensors (`1 <= E <= 65535`) execute in a single 2D-grid
  launch with zero host-to-device copies. When omitted, `2 <= E <= 8` executes in a single
  inline-argument launch and `E > 8` executes in `ceil(E / 8)` inline-argument chunks (also
  zero H2D copies).
  - **Matching precondition:** `ptr_table[0:E]` must hold the exact device addresses of
    `inputs[0:E]`, and `ptr_table[E:2E]` must hold the exact device addresses of the
    corresponding 1-element FP32 amax buffers (`amaxes[0:E]` when `amaxes` is supplied).
    Because `ptr_table` is never read back to the host, `16`-byte vs `32`-byte alignment
    specialization selection and `out`-overlap checks are derived from `inputs` (and
    `amaxes` when provided).
  - **Buffer lifetime through execution and CUDA graph replay:** callers must keep
    `ptr_table`, every input buffer referenced by `ptr_table[0:E]`, every amax buffer
    referenced by `ptr_table[E:2E]`, and the output buffer (`out` or returned `outputs`)
    alive and disjoint (aside from exact in-place `out[i]` matching `inputs[i]`) through
    kernel completion and every CUDA graph replay, and update the referenced amax buffers
    in place whenever inputs change.
- **CUDA graph capture warmup:** all paths are CUDA-graph capture safe once warmed up.
  Callers must warm up each required operation path (single, inline grouped, pointer-table
  grouped, and internal amax when `amax`/`amaxes` is omitted), dtype (`bfloat16`/`float16`),
  QDQ configuration, and pointer-alignment specialization (`16`-byte vs `32`-byte) outside
  capture; uncached specializations are rejected with `RuntimeError` during capture.

## Use

```python
import torch
import cudnn

# Single tensor with automatic internal amax (4over6 MSE, E4M3 max 256, FP16 candidate-error math)
w = torch.randn(2048, 7168, device="cuda", dtype=torch.bfloat16)
(w_qdq,) = cudnn.ops.nvfp4_qdq_forward(
    w,
    use_4over6=True,
    e4m3_max=256,
    error_mode="MSE",
    error_use_fast_math=True,
)  # or result["out"]

# MoE expert group with precomputed amaxes and caller-owned pointer table (single launch, CUDA-graph safe)
experts = [torch.randn(2048, 7168, device="cuda", dtype=torch.bfloat16) for _ in range(32)]
amaxes = [torch.linalg.vector_norm(t, ord=float("inf"), dtype=torch.float32) for t in experts]
ptr_table = torch.tensor(
    [t.data_ptr() for t in experts] + [a.data_ptr() for a in amaxes],
    dtype=torch.int64,
    device="cuda",
)
(experts_qdq,) = cudnn.ops.nvfp4_qdq_grouped_forward(
    experts,
    amaxes,
    ptr_table=ptr_table,
    use_4over6=True,
    e4m3_max=256,
    error_mode="MSE",
    error_use_fast_math=True,
)  # or result["outputs"]
```

## Guarantees

- Both operations execute on PyTorch's current CUDA stream for `input.device` and restore
  the caller's active CUDA device when operating on a non-current GPU.
- Bitwise repeatable across launches and scheduling pressure; QDQ output for a tensor (and
  for each 1x16 block at fixed `amax`) is invariant to group size, ordering, and neighbor
  values.
- See the [determinism support matrix](/operations/determinism)
  ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md))
  for per-GPU verification status.
