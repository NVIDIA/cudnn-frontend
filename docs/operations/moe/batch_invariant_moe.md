# Batch-invariant routed MoE forward

These experimental `cudnn.ops` entry points accept PyTorch tensors and execute two expert GEMMs, the activation between them, and the weighted sum over the selected experts. For fixed weights, routing and numerical recipe, a token produces the same output bytes when other tokens are added, removed or reordered. Each forward runs on the current CUDA stream for the input device and returns BF16 output of shape `[T, H]`. Run one eager warmup call outside capture before recording a `torch.cuda.graph` so kernel compilation and device occupancy queries complete ahead of stream capture. The three forward entry points cover inference.

| `cudnn.ops` function | Prepared weight recipe | Activation input |
| --- | --- | --- |
| `batch_invariant_moe_bf16_forward` | `bf16` | BF16 rows |
| `batch_invariant_moe_fp8_per_tensor_forward` | `fp8_per_tensor` | E4M3 rows encoded with the calibrated input multiplier |
| `batch_invariant_moe_fp4_forward` | `nvfp4`, `mxfp4`, `mxfp4_mxfp8` | BF16 rows or quantized codes and block scales for that recipe |

## Prepare weights once

The first weight has shape `[E, 2*I, H]` with the up rows followed by the gate rows. The second weight has shape `[E, H, I]`. Gated projections (`gated=True`, the default) support `activation` in `"silu"` (default SwiGLU), `"gelu_tanh"`, `"gelu"`, `"swiglu_oai"` (`activation_params=(alpha, beta, limit)`), `"swiglu_step"` (`(limit,)`), `"situ"` (`(gate_scale, linear_scale, clamp_limit)`) and `"powlu"` (`(m, limit)`). Ungated projections (`gated=False`, `[E, I, H]` first weight) support `"relu2"` (default), `"identity"`, `"relu"`, `"silu"` and `"gelu"`. The returned object holds the layout, activation and scales used on every forward. Reuse it while the weights and calibration remain fixed.

```python
import cudnn
import torch

E, H, I = 4, 128, 256
fc1 = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16)
fc2 = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16)
weights = cudnn.ops.prepare_batch_invariant_moe_weights(fc1, fc2, recipe="bf16")

x = torch.randn(17, H, device="cuda", dtype=torch.bfloat16)
logits = torch.randn(17, E, device="cuda")
result = cudnn.ops.batch_invariant_moe_bf16_forward(x, weights, routing_logits=logits, top_k=2)
y = result["output"]
```

- **Per-tensor FP8.** Pass `hidden_states_scale_global` and `intermediate_scale_global` when preparing BF16 weights. Both are positive, finite FP32 encoding multipliers. Encode the input as `(x.float() * hidden_states_scale_global).clamp(-448, 448).to(torch.float8_e4m3fn)`. Each expert matrix receives a separate weight scale.
- **NVFP4.** The default intermediate quantization is per token. To use calibrated intermediate scales pass `intermediate="static"` and `intermediate_scales` of shape `[E]`. Supply `global_scales=(fc1_scales, fc2_scales)` to set the weight multipliers. Each member of the pair can contain one multiplier shared by all experts or a vector of `E` per-expert multipliers. The prequantized activation form is `(codes, block_scales, per_token_scale)`, or `(codes, block_scales)` for unit per-token factors.
- **MXFP4 and mixed MX.** The recipe names put the weight first. `mxfp4` takes packed E2M1 activation bytes and UE8M0 block scales. `mxfp4_mxfp8` takes E4M3 activations and linear `[T, H/32]` UE8M0 scales. Pass the two tensors as a tuple. For packed NVFP4 or MXFP4 activations use `sf_layout="linear"` or `"128x4"` when the shape admits both interpretations. FP4 weight preparation also accepts `device=` to pack CPU-resident or foreign-device floating weights onto the target CUDA device one expert at a time.

## Routing and expert shards

All three functions accept either FP32/BF16 `routing_logits[T, E]` and `top_k`, or `topk_ids[T, k]` (int32) and `topk_weights[T, k]` (FP32/BF16). For precomputed routing, `packed=True` rounds slot weights to BF16 before the sum, matching FlashInfer's packed routing convention. Both conventions take separate ID and weight tensors. Slots are reduced in their supplied order.

The default logits method is `"softmax_renorm"`. Other methods include `"softmax"`, `"sigmoid"`, `"sigmoid_renorm"`, `"topk"` and `"topk_sigmoid"`. A bias/scaled sigmoid method takes `routing_bias[E]` and/or `routing_scale` as required by its name. For example, `"sigmoid_renorm_bias_scaled_g8x4"` selects four of eight groups, uses bias to select experts and scales the renormalized weights. The router accepts up to 1024 experts and up to 16 selected experts per token.

BF16 can run a contiguous expert shard. Prepare its local weights, pass `num_experts` for the global expert count and `local_expert_offset` for the first local expert ID. Nonlocal slots contribute zero. For deferred combination set `finalize=False`. The returned `TupleDict` contains, in order:

| Field | Shape and interpretation |
| --- | --- |
| `gemm2_output` | BF16 `[T*k, H]` expert rows. The map identifies the valid rows. Unused trailing rows are zero. |
| `expert_weights` | `[T, k]` slot weights, rounded to BF16 for packed routing. |
| `expanded_idx_to_permuted_idx` | Flat int32 `[T*k]` map from token-slot order to expert-row order. A dropped slot has index -1. |

FP8 and FP4 return finalized results for a full expert set. Empty batches return zero output rows.

## Device and shape requirements

The kernels target SM100, SM103 and SM107 with CuTe DSL 4.8.0 or newer. SM107 also needs a DSL compiler for CUDA 13.4 or newer. BF16 requires positive hidden and intermediate widths divisible by 8. Per-tensor FP8 requires multiples of 16. FP4 requires multiples of 32, and the mixed recipe requires multiples of 128 on SM100 and SM103. FP4 additionally checks that each expert weight fits one fold of its dense GEMM class. Device qualification is recorded in the [determinism support table](/operations/determinism) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md)).
