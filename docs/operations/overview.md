# Operations Overview

The API reference groups graph operations and experimental Python kernels by
operation. Use the sidebar to find an operation and its related APIs.

- [Attention](/operations/Attention)
- [JAX SDPA Python frontend (experimental)](sdpa_jax.md)
- [Sparse Attention](/operations/sparse_attention)
- [Linear Attention](/operations/LinearAttention)
- [Matmul and GEMM Fusions](/operations/Matmul)
- [Convolutions](/operations/Convolutions) and [Causal Conv1d](/operations/CausalConv1d)
- [Normalizations](/operations/Normalizations)
- [Block Scaling](/operations/BlockScaling)
- [RoPE](/operations/RoPE)
- [Pointwise and Reduction](/operations/Pointwise)

## Experimental Python APIs

**FE-OSS APIs are experimental and subject to change.**

The GEMM CuTeDSL APIs are type-erased and torch-lazy: torch is imported only when torch tensors are passed. JAX arrays are additionally accepted wherever the kernel's tensor layouts are expressible as row-major arrays (each API's page has a "JAX support" section with its exact contract):

- **Dense fusions** (amax, swiglu, srelu, dsrelu): full JAX eager support, plus `jax.jit`-compatible XLA custom-call entry points for all four (built on `cutlass.jax.cutlass_call` / CuTeDSL's native `cutlass.jax` bridge; see `gemm_amax.md` "Using JAX arrays").
- **Grouped / discrete-grouped**: JAX eager support in discrete (pointer-array) weight modes — unfused grouped GEMM, glu/dglu (BF16), dsrelu (FP8), wgrad (BF16), and discrete-grouped swiglu/dswiglu (FP8) — plus a `jax.jit`-compatible `*_jax_sm100` entry point for each of those same families (built on `cutlass.jax.cutlass_call`; each API page documents its exact jit contract). Contiguous grouped MXFP8 SwiGLU/dSwiGLU wrappers accept Torch tensors and canonical JAX arrays, including under `jax.jit`, with explicit FP8 output dtype and `sf_vec_size=32` for JAX. The unified GLU wrapper likewise dispatches canonical MXFP8 JAX inputs to `grouped_gemm_glu_jax_sm100` (SwiGLU/GeGLU), which runs the Rubin GLU kernel on SM107. The unified dGLU, wgrad and quant wrappers likewise dispatch canonical JAX inputs to `grouped_gemm_dglu_jax_sm100` (dSwiGLU/dGeGLU), `grouped_gemm_wgrad_jax_sm100` and `grouped_gemm_quant_jax_forward`, which run the Rubin kernels on SM107. The grouped SReLU, dSReLU, GLU+Hadamard and GLU+Hadamard+quant wrappers dispatch to `grouped_gemm_srelu_jax_forward`, `grouped_gemm_dsrelu_jax_sm100`, `grouped_gemm_glu_hadamard_jax_forward` and `grouped_gemm_glu_hadamard_quant_jax_forward` (SM100+, as in Torch; GLU+Hadamard+quant runs its Rubin kernel on SM107). These canonical entries take dense weights in MXFP8 or packed FP4 (as `uint8`, with E4M3 scales per 16 for NVFP4), and GLU, dGLU and wgrad also take BF16; each page lists its formats. Existing Torch behavior and wrapper defaults are unchanged. Discrete block-scaled weights, column-major bias layouts and the op classes reject JAX with clear errors.
- **proj_rope_mxfp8**: JAX eager support on both input paths with `w_out_in=True` (the transposed [in, out] weight view is torch-only), plus the `jax.jit`-compatible `gemm_proj_rope_mxfp8_jax_sm100` entry point.

New APIs follow the [Python API Naming Conventions](/operations/api_conventions).
The experimental API catalog includes:
- [Causal Conv1d](/operations/CausalConv1d/causal_conv1d) and [Decode Update](/operations/CausalConv1d/causal_conv1d_update)
- [FLA Integration Shims](/operations/LinearAttention/fla)
- [packed KDA context parallelism](/operations/LinearAttention/kda_cp) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/linear_attention/kda_cp.md)) — explicit forward and backward on equal contiguous NCCL shards.
- [Linear Attention in JAX](/operations/LinearAttention/linear_attention_jax) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/linear_attention/linear_attention_jax.md)) — Gated DeltaNet, Kimi Delta Attention, Gated DeltaNet v2, Gated DeltaProduct, and Mamba-2, and the context-parallel summaries of all five families
- [Fused GDN Decode / Verify Steps as a FlashInfer Backend (SM100 / SM120)](/operations/LinearAttention/gdn_decode_flashinfer_backend) — the fused Gated DeltaNet decode step and MTP verify step of a Qwen 3.5-architecture dense model's GDN sub-layer as one FROST launch each, registered as the `frost_fe` backend of FlashInfer's experimental Qwen 3.5 GDN block (bf16 operands, fp32 state, FP8 output)
- [Batch-invariant recurrent KDA forward](/operations/LinearAttention/batch_invariant_recurrent_kda) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/linear_attention/batch_invariant_recurrent_kda.md)) — class `kda.bf16.c16` prefill, chunked prefill, decode, multi-token extend, speculative verify/accept, and stateless 16-token state checkpointing on SM100, SM103, and SM107
- [Batch-invariant Gated Delta Net forward](/operations/LinearAttention/batch_invariant_gated_delta_net) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/linear_attention/batch_invariant_gated_delta_net.md)) — the chunk-64 Gated Delta Net forward class `gdn.bf16.c64` (BF16 packed Q/K/V, FP32 log gates and beta, FP32 boundary state pool or stateless `train_states` series) across prefill, chunked prefill, multi-token spans and single-token decode on SM100, SM103 and SM107
- [Expert-parallel MoE (MoeEp)](/operations/MoeGroupedMatmul/moe_ep) — fused expert dispatch, SwiGLU and combine, with batch-invariant rollout and training forward
- [Batch-invariant routed MoE forward](/operations/MoeGroupedMatmul/batch_invariant_moe) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/moe/batch_invariant_moe.md)) — BF16, calibrated per-tensor FP8 and block-scaled FP4 expert FFNs with logits or precomputed routing, including MXFP4 weights with BF16 activations (`mxfp4_bf16`, W4A16)
- [Shared-Expert Decode Pair (SM100-class)](/operations/MoeGroupedMatmul/shared_expert_decode) — the bf16 shared expert next to a routed MoE at decode-time token counts (1 .. 24) as two FROST launches (gate_up + SiLU-mul with the gate logit, down + sigmoid gate), bitwise repeatable and batch-invariant
- [CuTe MoK (SM100 / SM103)](/operations/MoeGroupedMatmul/cutemok) — one expert-parallel MoE layer (token dispatch across ranks, the routed and shared experts' SwiGLU MLPs, combine) as one persistent CuTe DSL megakernel per direction, BF16 or MXFP8 routed weights, derived from Mixture-of-Kittens
- [Attention Gate + Quantize Decode Step (SM100-class)](/operations/Attention/gate_quant_decode) — the sigmoid output gate of an attention block fused with the static FP8 (E4M3) quantization of the following projection's input, at decode-time and prompt row counts (1 .. 8192 per call), as one FROST launch (bf16 in, E4M3 out), bitwise repeatable and batch-invariant
- [Attention Gate + Row Quantize Decode Step (SM100-class)](/operations/Attention/gate_row_quant_decode) — the sigmoid output gate of an attention block fused with the dynamic FP8 (E4M3) quantization of the gated rows, each under its own scale (the row maximum over 448 with a floor; E4M3 codes and one fp32 scale per row), at decode-time row counts (1 .. 160), as one FROST launch (bf16 in); no numerics knob
- [FP8 Projection for Decode Rows (SM100-class)](/operations/Matmul/gemm_fusions/fp8_projection_decode) — an FP8 E4M3 weight times FP8 E4M3 activations to bf16 at decode-time row counts (1 .. 32 as one token tile; up to 8,192 as a grid of token tiles, a functional form) as one FROST launch with split-K clusters (or one K slice per weight tile, without a cluster) and the weight stream ahead of the dependent-launch wait, with one scale per call or one per weight row and one per activation row; the split and the scale form are numerics attributes fixed per entry, bitwise repeatable and batch-invariant
- [Add + RMSNorm + Quantize Decode Step (SM100-class)](/operations/Normalizations/add_norm_quant_decode) — the residual add, the RMSNorm and the quantization of the next projection's input at decode-time and prompt row counts (1 .. 8192 per call) as one FROST launch (bf16 in; bf16, FP8 E4M3 with a static or a per-row scale, or NVFP4 out), bitwise repeatable and batch-invariant
- [Norm Pair + Quantize Decode Step (SM100-class)](/operations/Normalizations/norm_pair_quant_decode) — two RMSNorms, each half under its own weight, and the dynamic FP8 (E4M3) quantization of the two normalized halves side by side under one scale per row (E4M3 codes of both halves and one fp32 scale per row) at decode-time row counts (1 .. 1024) as one FROST launch (bf16 in); no numerics knob, a row's bytes are a function of the row, the two weights and `eps` alone
- [Gated RMSNorm + Quantize Prefill Step (SM100-class)](/operations/Normalizations/gated_norm_quant_prefill) — the gated norm of a linear-attention layer (the RMSNorm of the attention output per head of 128 under the norm weight, times SiLU(z)) with the static FP8 (E4M3) quantization of its output at prompt row counts (1 .. 16384) as one FROST launch (bf16 in; E4M3 codes, optionally the bf16 output beside them); the bytes of the fused decode step, no numerics knob, bitwise repeatable and batch-invariant
- [SwiGLU FP4 Gate / Up Product for Decode Rows (SM100-class)](/operations/Matmul/gemm_fusions/swiglu_fp4_decode) — the gate / up product of a block-scaled FP4 (NVFP4) MLP with SiLU(gate) x up and the FP4 re-quantization of the result at decode-time row counts (1 .. 64 as one token tile; up to 8,192 as several, a functional form) as one FROST launch, with the weight stream ahead of the dependent-launch wait; no numerics knob, bitwise repeatable and batch-invariant
- [Attention Preparation Decode Step (SM100-class)](/operations/Attention/attention_prepare_decode) — per token of a decode step the RMSNorm of every query and key head row, the rotation of its rotary part by the token's position (one or three position rows), the gate rows copied beside the queries and the keys and values written into paged pools at the token's slot, at decode-time token counts (1 .. 1024), as one FROST launch (bf16 in and out), bitwise repeatable and batch-invariant
- [FP4 Row Quantization Decode Step (SM100-class)](/operations/BlockScaling/row_quantize_fp4_decode) — the block-scaled FP4 (NVFP4) quantization of bf16 rows under a global scale (E2M1 codes, one E4M3 block scale per sixteen elements in the 128 x 4 scale layout) at decode-time and prompt row counts (1 .. 8192 per call) as one FROST launch; no numerics knob, bitwise repeatable and batch-invariant
- [FP8 Row Quantization Decode Step (SM100-class)](/operations/Pointwise/row_quantize_fp8_decode) — the dynamic FP8 (E4M3) quantization of bf16 rows, each under its own scale (the row maximum over 448 with a floor; E4M3 codes and one fp32 scale per row), at decode-time row counts (1 .. 1024) as one FROST launch; every step exactly specified, no numerics knob, bitwise repeatable and batch-invariant
- [Row Argmax Decode Step (SM100-class)](/operations/Pointwise/row_argmax_decode) — per row of a bf16 slab the lowest column of the row maximum, or the entry of an int32 / int64 id table at that column (ties to the lowest column, a NaN never chosen), at decode-time row counts (1 .. 1024) as one FROST launch; exact, bitwise repeatable and batch-invariant
- [Oblivious Uniform Initialization](/operations/Pointwise/oblivious_uniform) — hardware-oblivious, topology-independent Philox4x32-10 in-place uniform weight initialization (`cudnn.utils.oblivious_uniform`) for FP32, BF16, FP16, and FP64; bitwise identical across SM counts, GPU architectures, launch grids, shapes, and sharded offsets
- [LayerNorm and RMSNorm in JAX](/operations/Normalizations/norm_jax) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/normalizations/norm_jax.md))
- [GEMM + Amax](/operations/Matmul/gemm_fusions/gemm_amax)
- [GEMM + RoPE + MXFP8 Projection](/operations/Matmul/gemm_fusions/gemm_proj_rope_mxfp8)
- [Gated Attention Block (SM107)](/operations/Attention/gated_attention_block) — projection, QK-norm + RoPE, SDPA, sigmoid gate, out projection as one FROST block (bf16 / FP8 / MXFP8, optional MXFP4 weights and NVFP4 / MXFP4 output); index-list sparse attention (`QsaSpec`) with the in-block indexer's decode and extend steps over the paged side caches, and write-through into a paged KV cache
- [Tail RoPE + Microscaled QDQ](/operations/RoPE/rope-qdq)
- [Prepared BF16 Tail RoPE](/operations/RoPE/rope-tail)
- [GEMM + SwiGLU](/operations/Matmul/gemm_fusions/gemm_swiglu)
- [GEMM + sReLU](/operations/Matmul/gemm_fusions/gemm_srelu)
- [GEMM + dsReLU](/operations/Matmul/gemm_fusions/gemm_dsrelu)
- [Grouped GEMM (BF16)](/operations/Matmul/gemm_fusions/grouped_gemm)
- [Grouped GEMM + GLU (Unified)](/operations/Matmul/gemm_fusions/grouped_gemm_glu)
- [Grouped GEMM + GLU + Hadamard](/operations/Matmul/gemm_fusions/grouped_gemm_glu_hadamard)
- [Grouped GEMM + GLU + Hadamard + Quant](/operations/Matmul/gemm_fusions/grouped_gemm_glu_hadamard_quant)
- [Grouped GEMM + dGLU (Unified)](/operations/Matmul/gemm_fusions/grouped_gemm_dglu)
- [Grouped GEMM + SwiGLU (Legacy, Contiguous-only)](/operations/Matmul/gemm_fusions/grouped_gemm_swiglu)
- [Grouped GEMM + dSwiGLU (Legacy, Contiguous-only)](/operations/Matmul/gemm_fusions/grouped_gemm_dswiglu)
- [Grouped GEMM + sReLU (Unified)](/operations/Matmul/gemm_fusions/grouped_gemm_srelu) — optionally tanh
  soft-clamped via `tanh_clamp_scale`
- [Grouped GEMM + dsReLU (Unified)](/operations/Matmul/gemm_fusions/grouped_gemm_dsrelu)
- [Discrete Grouped GEMM + SwiGLU](/operations/Matmul/gemm_fusions/discrete_grouped_gemm_swiglu)
- [Discrete Grouped GEMM + dSwiGLU](/operations/Matmul/gemm_fusions/discrete_grouped_gemm_dswiglu)
- [Grouped GEMM + Quant (Legacy, Dense-only)](/operations/Matmul/gemm_fusions/grouped_gemm_quant)
- [Grouped GEMM + Quant (Unified)](/operations/Matmul/gemm_fusions/grouped_gemm_quant_unified)
- [Grouped GEMM + Wgrad](/operations/Matmul/gemm_fusions/grouped_gemm_wgrad)
- [Block Sparse Attention (BSA)](/operations/sparse_attention/bsa)
- [Simplified Sparse Attention: attention and trainable indexer](/operations/sparse_attention/simplified_sparse_attention)
- [Query Sparse Attention (QSA): attention and indexer entry points](/operations/sparse_attention/qsa)
- [QSA training from existing token indices](/operations/sparse_attention/qsa/qsa_indexed)
- [Batch-invariant sparse MLA forward](/operations/sparse_attention/sparse_mla) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/sparse_attention/sparse_mla.md))
- [DeepSeek Sparse Attention (DSA)](/operations/sparse_attention/dsa)
- [Pooled DSA](/operations/sparse_attention/pooled_dsa): full indexer, selection from logits, cache update, and index expansion
- [Fused DSA indexer and exact top-k (Cake)](/operations/dsa_indexer_topk)
- [Cake sparse-attention training](/operations/dsa_sparse_training)
- [Cake deterministic DSA and Lightning indexer](/operations/dsa_deterministic)
- [Flex Attention](/operations/sparse_attention/flex_attention) and [mask plan design](/operations/sparse_attention/flex_attention/flex_attention_design)
- [HSTU Attention (Blackwell SM100/SM103)](/operations/sparse_attention/hstu_attention)
- [HSTU LayerNorm-Multiply-SiLU-Dropout (LMSD)](/operations/sparse_attention/hstu_lmsd)
- [Native Sparse Attention (NSA)](/operations/sparse_attention/nsa)
- [CSA Fused Compressor](/operations/sparse_attention/csa)
- [Aligned HCA Backward](/operations/sparse_attention/csa/aligned_hca_backward)
- [DSv4.1 Vision RoPE Backward](/operations/RoPE/vision_rope_backward)
- [Engram Saved-State Gate](/operations/Pointwise/engram_saved_gate)
- [Row Argmax Decode Step (SM100-class)](/operations/Pointwise/row_argmax_decode)
- [RMSNorm + RHT + Amax](/operations/Normalizations/rmsnorm_rht_amax)
- [Ahead-of-time attention (C/C++ API)](/operations/Attention/aot_attention)
- [SDPA Backward, d = 128, dense and THD MHA/GQA/MQA (SM100 / SM103)](/operations/Attention/sdpa_bwd_sm100_d128)
- [SDPA Backward (SM120)](/operations/Attention/sdpa_bwd_sm120)
- [SDPA Backward, d = 256 and d in (256, 512] (SM107 / Rubin; SM100 / SM103 via the 2x2-datapath body)](/operations/Attention/sdpa_bwd_sm107)
- [Compact GQA Backward (SM107)](/operations/Attention/compact_gqa_backward)
- [Packed GQA training (Cake)](/operations/gqa_training)
- [NVFP4 Attention QAT Backward](/operations/Attention/nvfp4_attention_qat_backward)
- [DeCo Attention, NVFP4 QK with compensation channels and FP8 PV (SM100 / SM103, experimental)](/operations/Attention/deco_attention) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/attention/deco_attention.md))
- [RMSNorm + SiLU](/operations/Normalizations/rmsnorm_silu)
- [Fused Conv3D + Bias + Residual + RMSNorm + SiLU](/operations/Convolutions/conv3d_postops)
- [NVFP4 Block-Scale Conversion](/operations/BlockScaling/nvfp4_block_scale_conversion)
- [Fused NVFP4 Quantize-Dequantize (QDQ)](/operations/BlockScaling/nvfp4_qdq) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/block_scaling/nvfp4_qdq.md))
- [NVFP4 Training Quantization (Rowwise, Dual Row+Col, 2D Weights)](/operations/BlockScaling/nvfp4_training_quantize) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/block_scaling/nvfp4_training_quantize.md))
- [Fused NVFP4 Training Ops (RMSNorm, SwiGLU, AdamW)](/operations/BlockScaling/nvfp4_fused_training_ops) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/block_scaling/nvfp4_fused_training_ops.md))
- [Batch-invariant MXFP8, MXFP4 and NVFP4 quantization](/operations/BlockScaling/batch_invariant_mx_quantize)
- [FP4 Row Quantization Decode Step (SM100-class)](/operations/BlockScaling/row_quantize_fp4_decode)
- [FP8 Row Quantization Decode Step (SM100-class)](/operations/Pointwise/row_quantize_fp8_decode)
- [DSv4.1 mHC projection/RMS backward](/operations/Matmul/gemm_fusions/mhc_projection_bwd)

- [Ragged grouped GEMM training](/operations/gemm_fusions/ragged_grouped_gemm)

- [Cake dense GEMM training](/operations/gemm_fusions/cake_dense_gemm)

- [SwiGLU + MXFP8 quantization](/operations/gemm_fusions/gated_act_mxfp8)
- [SiLU-gated RMSNorm training](/operations/gated_rmsnorm)

- [Zero-centered RMSNorm training](/operations/zero_centered_rmsnorm): deterministic Cake forward and backward.
- [Cake LM-head log-probabilities](/operations/cake_lm_head): prepared execution and JAX JIT/gradients.

- [Cake MoK training](/operations/cake_mok)

- [Cake mHC training](/operations/mhc_training): explicit stages and JAX branch composition/gradients.

## Installation and setup

All Frontend OSS APIs come installed with the `nvidia-cudnn-frontend` package. Except on Windows ARM64, `nvidia-cutlass-dsl[cu13]>=4.8.0` and `apache-tvm-ffi` are required dependencies, so the CuTeDSL runtime comes with the base install (and the DSL pulls `cuda-python` in transitively):
```bash
pip install nvidia-cudnn-frontend
```
On Windows ARM64, these two runtime dependencies are excluded from the base installation, so the base install does not enable the CuTeDSL APIs there.

(`pip install nvidia-cudnn-frontend[cutedsl]` still works; the `cutedsl` extra now names only `cuda-python`. A few APIs still want extras of their own — the cuTile linear-attention engines need `[cutile]`.)

The Triton NVFP4 attention QAT backward API additionally requires the
`triton` extra. Its API page documents the framework and GPU requirements.

Those required dependencies are framework-neutral. Install your tensor framework separately — from a checkout, the PEP 735 dependency groups pin the right companion packages:
```bash
pip install --group torch   # torch + torch-c-dlpack-ext
pip install --group jax     # JAX entry points via cutlass.jax, shipped with nvidia-cutlass-dsl
```
For the published wheel, install PyTorch with `pip install torch torch-c-dlpack-ext`.

All CuTeDSL JAX entry points require **JAX >=0.9.1**. Install GPU-enabled JAX separately;
for CUDA 13:

```bash
pip install 'jax[cuda13]>=0.9.1'
```

After installation, you can import the APIs directly from the `cudnn` package, i.e. `from cudnn import {your_operation}`

## API Usage

The causal-convolution family exposes semantic PyTorch operations only through
`cudnn.ops.causal_conv1d` and `cudnn.ops.causal_conv1d_update`; they return
ordinary tensors and keep prepared kernel objects private. The wrapper and
class conventions below apply to prepared frontend-only kernel APIs.

Most compiler-style operations expose the following two APIs. Functional
autograd integrations such as BSA and Flex Attention instead document their
own wrapper and reusable-plan lifecycle on their operation pages.

### 1. High-level wrapper

- Single pythonic function call
- Allocates and returns output tensors
- Returns outputs as a `TupleDict` (supports both dictionary-style key access and tuple unpacking)
- No explicit compilation step – internally caches compiled kernels via a simple dictionary lookup
- When to use:
  - Fast prototyping and common cases
  - You want automatic allocation and minimal boilerplate
  - You are okay with the library managing the compiled-kernel cache

```python
from cudnn import {your_operation}_wrapper
result = {your_operation}_wrapper(
    inputs,
    ...,
    config_options,
    ...,
    stream=None,
)

# Dictionary-style access (recommended)
primary_output = result["output_tensor_name"]

# Tuple unpacking (order follows documented wrapper output keys)
out0, out1 = result
```

### 2. Class API

- Explicit lifecycle with compile and execute steps
- Reusable object with underlying compiled kernel for multiple executions
- Requires preallocated output tensors
- When to use:
  - You need to reuse a compiled kernel across many calls
  - You want explicit control over compilation and lifecycle management
  
```python
from cudnn import {your_operation}

op = {your_operation}(
    sample_inputs,
    ...,
    sample_outputs,
    ...,
    config_options,
    ...
)
op.compile()
op.execute(
    inputs,
    ...
    outputs,
    ...
    current_stream=None,
)
```
Methods:
- `check_support()` – validates target problem configuration (i.e. tensor shapes, tensor strides, dtypes, tiling/cluster/kernel configurations, environment, etc.)
- `compile()` – compiles the kernel with the provided sample tensors and parameters.
- `execute(inputs, ..., outputs, ..., current_stream)` – runs the kernel with the provided inputs and outputs.
  
## Common Parameters and Conventions

- CUDA stream (`current_stream` in class API, `stream` in wrapper)
  - The cuda stream to use for operation kernel execution.
  - Default: None (uses default stream)

- Determinism
  - Several kernels reduce with cross-CTA atomics, so those outputs are not bit-exact run to
    run. Kernels react to `torch.use_deterministic_algorithms(True)`: they switch to a
    deterministic path where one exists, and otherwise raise (or warn, under
    `warn_only`) rather than silently return a non-reproducible result.
  - Where a deterministic path exists it can also be selected per call with
    `deterministic=True`, independent of the torch setting. See
    [Grouped GEMM + dsReLU](/operations/Matmul/gemm_fusions/grouped_gemm_dsrelu#deterministic-dprob).


## File structure and examples

- All FE OSS APIs are implemented in the `python/cudnn` directory.
- Correctness tests/samples are implemented under `test/python/<operation>/cutedsl` (JAX bindings under `test/python/<operation>/jax`).

- [Cake GDN training](cake_gdn.md): opt-in packed BF16 forward and backward.
- [Cake chunk-64 KDA training](cake_kda.md): opt-in serial forward and backward.
