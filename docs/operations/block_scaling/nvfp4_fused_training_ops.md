# Fused NVFP4 Training Operations (SM100+)

Four CuTeDSL fused training operations that eliminate intermediate BF16/FP16 HBM round-trips by producing NVFP4 (`float4_e2m1fn_x2`) tensors and `F8_128x4` swizzled (or linear) `float8_e4m3fn` block scales directly from RMSNorm, SwiGLU forward/backward, and FP32 AdamW optimizer steps.

## Entry Points

- `cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward` — fused RMSNorm (+ optional residual add and `rstd` save) + optional 16-point Random Hadamard Transform (`rht_row`, `rht_col`) + optional hardware stochastic rounding + rowwise or dual (rowwise + colwise transposed) NVFP4 quantization.
- `cudnn.ops.swiglu_nvfp4_quantize_forward` — fused SwiGLU forward (`[M, 2I] -> [M, I]`, optional `clamp_limit` capping gate at `+L` and clamping up to `[-L, +L]`) + optional RHT + rowwise (or dual rowwise + colwise) NVFP4 quantization.
- `cudnn.ops.swiglu_nvfp4_quantize_backward` — fused SwiGLU backward (`([M, 2I], [M, I]) -> dGU [M, 2I]`, optional `clamp_limit`) + optional hardware stochastic rounding & RHT + rowwise (or dual rowwise + colwise) NVFP4 quantization.
- `cudnn.ops.nvfp4_adamw_step_forward` — single-pass fused FP32 decoupled AdamW update + 2D `16x16` block-scaled NVFP4 weight quantization emitting bitwise-consistent `W` and `W^T` (with optional `gate_up_interleave`, pre-allocated `out_*` CUDA-graph buffers, and `next_amax` collection for delayed scaling).

## Requirements & Scaling Semantics

- **GPU**: NVIDIA Blackwell (`SM 10.0+`).
- **Dependencies**: `nvidia-cutlass-dsl >= 4.8.0` and PyTorch with CUDA support.
- **Inputs**: C-contiguous, 16-byte-aligned CUDA tensors (`bf16`, `fp16`, or `fp32`; `weight`/`exp_avg`/`exp_avg_sq` are `fp32` for `nvfp4_adamw_step_forward`, while `grad` may be `fp32`, `bf16`, or `fp16`).
- **Global scale**: Because fused ops do not materialize an intermediate unquantized output buffer, `rmsnorm_rht_nvfp4_quantize_forward`, `swiglu_nvfp4_quantize_forward`, and `swiglu_nvfp4_quantize_backward` accept a caller-supplied 1-element FP32 `encode_scale` (for delayed scaling) or default to `1.0` when `encode_scale=None`. `nvfp4_adamw_step_forward` takes `encode_scale` explicitly, returns `next_amax` for the next optimizer step, and accepts `step` as either a Python `int` or a 1-element CUDA `torch.Tensor` for dynamic bias correction across CUDA Graph replays.
