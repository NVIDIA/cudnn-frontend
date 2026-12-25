# Fused NVFP4 Training Operations (SM100+)

Four CuTeDSL fused training operations that eliminate intermediate BF16/FP16 HBM round-trips by producing NVFP4 (`float4_e2m1fn_x2`) tensors and `F8_128x4` swizzled (or linear) `float8_e4m3fn` block scales directly from RMSNorm, SwiGLU forward/backward, and FP32 AdamW optimizer steps.

## Entry Points

- `cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward` — fused RMSNorm (+ optional pre-norm residual add and `rstd` save) + optional 16-point Random Hadamard Transform (`rht=True` by default; `rht_row`/`rht_col` overrides) + optional hardware stochastic rounding + rowwise (`return_colwise=False`) or dual rowwise + colwise NVFP4 quantization.
- `cudnn.ops.swiglu_nvfp4_quantize_forward` — fused SwiGLU forward (`[M, 2I] -> [M, I]`, optional positive finite `clamp_limit` capping `gate <= L` and clamping `up` to `[-L, +L]`) + optional RHT (`rht=False` by default) + rowwise (`return_colwise=False`) or dual NVFP4 quantization.
- `cudnn.ops.swiglu_nvfp4_quantize_backward` — fused SwiGLU backward (`([M, 2I], [M, I]) -> dGU [M, 2I]`, optional `clamp_limit` with endpoint-inclusive derivatives) + optional hardware stochastic rounding (`stochastic_rounding=False` by default) & RHT (`rht=False` by default) + dual (`return_colwise=True` by default) or rowwise NVFP4 quantization.
- `cudnn.ops.nvfp4_adamw_step_forward` — single-pass fused FP32 decoupled AdamW update + 2D `16x16` block-scaled NVFP4 weight quantization emitting bitwise-consistent `W` and optional `W^T` (with optional `gate_up_interleave`, caller-owned `out_*` CUDA-graph buffers, and `next_amax` collection when `collect_amax=True`).

## Output Contracts

All four functions return a `TupleDict` (preserving key order):

| Function | Return keys | Shapes & dtypes (`swizzle_scales=True` pads scales to `128x4`) |
| --- | --- | --- |
| `rmsnorm_rht_nvfp4_quantize_forward` | `packed_tensor`, `scale_tensor`, `encode_scale`, `decode_scale` (+ `colwise_packed_tensor`, `colwise_scale_tensor` if `return_colwise`; `rstd` if `return_rstd`; `residual_output` if `residual` is passed) | `packed_tensor`: `[M, K // 2]` (`float4_e2m1fn_x2`/`uint8`), `scale_tensor`: `[round_up(M, 128), round_up(K // 16, 4)]` or `[M, K // 16]` (`float8_e4m3fn`), `colwise_packed_tensor`: `[K, ceil(M / 16) * 8]`, `colwise_scale_tensor`: `[round_up(K, 128), round_up(ceil(M / 16), 4)]` or `[K, ceil(M / 16)]`, `rstd`: `[M]` (`float32`), `residual_output`: `[M, K]` (input dtype) |
| `swiglu_nvfp4_quantize_forward` | `packed_tensor`, `scale_tensor`, `encode_scale`, `decode_scale` (+ `colwise_packed_tensor`, `colwise_scale_tensor` if `return_colwise`) | `packed_tensor`: `[M, I // 2]`, `scale_tensor`: `[round_up(M, 128), round_up(I // 16, 4)]` or `[M, I // 16]`, `colwise_packed_tensor`: `[I, ceil(M / 16) * 8]`, `colwise_scale_tensor`: `[round_up(I, 128), round_up(ceil(M / 16), 4)]` or `[I, ceil(M / 16)]` |
| `swiglu_nvfp4_quantize_backward` | `packed_tensor`, `scale_tensor`, `encode_scale`, `decode_scale` (+ `colwise_packed_tensor`, `colwise_scale_tensor` if `return_colwise`, default `True`) | `packed_tensor`: `[M, I]` (packed `[M, 2I]`), `scale_tensor`: `[round_up(M, 128), round_up(2I // 16, 4)]` or `[M, 2I // 16]`, `colwise_packed_tensor`: `[2I, ceil(M / 16) * 8]`, `colwise_scale_tensor`: `[round_up(2I, 128), round_up(ceil(M / 16), 4)]` or `[2I, ceil(M / 16)]` |
| `nvfp4_adamw_step_forward` | `packed_tensor`, `scale_tensor`, `encode_scale`, `decode_scale` (+ `transposed_packed_tensor`, `transposed_scale_tensor` if `return_transpose`; `next_amax` if `collect_amax`, default `True`) | `packed_tensor`: `[N, K // 2]` or `[E, N, K // 2]`, `scale_tensor`: `[N_pad, K_groups_pad]` or `[E, ...]`, `transposed_packed_tensor`: `[K, N // 2]` or `[E, K, N // 2]`, `transposed_scale_tensor`: `[K_pad, N_groups_pad]` or `[E, ...]`, `next_amax`: `[1]` (`float32`) |

## Requirements, Scaling, & Buffer Contracts

- **GPU & Dependencies**: NVIDIA Blackwell (`SM 10.0+`; SM107 requires CuTe DSL compiler ≥ CUDA 13.4), `nvidia-cutlass-dsl >= 4.8.0`, and PyTorch with CUDA support.
- **Input dtypes & alignment**:
  - `rmsnorm_rht_nvfp4_quantize_forward`, `swiglu_nvfp4_quantize_forward`, and `swiglu_nvfp4_quantize_backward` require C-contiguous, 16-byte-aligned CUDA tensors (`bf16`, `fp16`, or `fp32`). Lazy-negative read-only inputs are materialized on the launch stream.
  - `nvfp4_adamw_step_forward` requires C-contiguous, 16-byte-aligned non-negative-view FP32 CUDA tensors for `weight`, `exp_avg`, and `exp_avg_sq`; `grad` may be `fp32` (16-byte aligned) or `bf16`/`fp16` (8-byte aligned).
- **Caller-owned AdamW outputs (`out_*`)**:
  - `out_w_packed` / `out_wt_packed` must be C-contiguous, 8-byte-aligned non-negative-view `uint8`/`float4_e2m1fn_x2` buffers of exact expected shape; `out_w_scales` / `out_wt_scales` must be C-contiguous non-negative-view `float8_e4m3fn`/`uint8` buffers of exact shape (swizzle padding is zeroed before launch); `out_amax` must be a 1-element non-negative-view FP32 CUDA tensor (zeroed before launch).
  - All writable buffers (`weight`, `exp_avg`, `exp_avg_sq`, and active `out_*`) must be pairwise disjoint and must not overlap read-only inputs (`grad`, `encode_scale`, `step`). Inactive `out_wt_*` (when `return_transpose=False`) and `out_amax` (when `collect_amax=False`) are ignored without mutation or autograd version bump.
- **Global scale & stochastic rounding**:
  - `rmsnorm_rht_nvfp4_quantize_forward`, `swiglu_nvfp4_quantize_forward`, and `swiglu_nvfp4_quantize_backward` accept an optional 1-element FP32 CUDA `encode_scale` (for delayed scaling) or default to `1.0`.
  - `nvfp4_adamw_step_forward` requires `encode_scale` explicitly, returns `next_amax` when `collect_amax=True`, and accepts `step` as a finite Python `int`/`float >= 1` (non-`bool`) or a 1-element real numeric CUDA tensor for CUDA Graph replay. The kernel checks `int32` and `int64` steps for `step >= 1`. Other real tensor steps use `torch._assert_async` to check finiteness and the lower bound.
  - Integer CUDA steps use repeated squaring in FP64 for bias correction. Scalar and floating-point tensor steps use a power function. Cancellation can amplify rounding differences enough to change packed bytes. The parity tests compare updated FP32 weights with `atol=rtol=1e-5` across representations. Keep the step representation fixed for bytewise replay.
  - Hardware stochastic rounding requires SM100, SM103 or SM107. It uses deterministic Philox4x32-7 draws keyed by element coordinates and `(rng_seed, rng_offset)`. Because `rng_seed` and `rng_offset` are passed by value as scalar kernel arguments, replaying a captured CUDA Graph reuses the captured draws; advancing a Python counter takes effect only on a new launch or a new graph capture.
- **Streams & CUDA Graphs**: All four ops accept an optional `stream` argument, issue zero host-blocking D2H syncs on execute paths, record caller CUDA tensors on the launch stream, and are CUDA-Graph capturable once compiled.
