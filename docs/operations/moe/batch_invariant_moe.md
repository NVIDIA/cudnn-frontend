# Batch-invariant routed MoE forward

These experimental `cudnn.ops` entry points accept PyTorch tensors and execute two expert GEMMs, the activation between them, and the weighted sum over the selected experts. For fixed weights, routing and numerical recipe, a token produces the same output bytes when other tokens are added, removed or reordered. Each forward runs on the current CUDA stream for the input device and by default returns BF16 output of shape `[T, H]`.

Pass `batch_invariant=True` to both `moe_prepare_weights` and `moe_forward`. The prepared weights select the inference recipe. Run one eager warmup call outside capture before recording a `torch.cuda.graph` so kernel compilation and device occupancy queries complete ahead of stream capture.

| Prepared weight recipe | Activation input |
| --- | --- |
| `bf16` | BF16 rows |
| `fp8_per_tensor` | E4M3 rows encoded with the calibrated input multiplier |
| `nvfp4`, `mxfp4`, `mxfp4_mxfp8` | BF16 rows or quantized codes and block scales for that recipe |
| `mxfp4_bf16` (W4A16) | BF16 rows, with BF16 intermediate activations |

## Prepare weights once

The first weight has shape `[E, 2*I, H]` with the up rows followed by the gate rows. The second weight has shape `[E, H, I]`. Gated projections (`gated=True`, the default) support `activation` in `"silu"` (default SwiGLU), `"gelu_tanh"`, `"gelu"`, `"swiglu_oai"` (`activation_params=(alpha, beta, limit)`), `"swiglu_step"` (`(limit,)`), `"situ"` (`(gate_scale, linear_scale, clamp_limit)`) and `"powlu"` (`(m, limit)`). Ungated projections (`gated=False`, `[E, I, H]` first weight) support `"relu2"` (default), `"identity"`, `"relu"`, `"silu"` and `"gelu"`. The returned object holds the layout, activation and scales used on every forward. Reuse it while the weights and calibration remain fixed.

```python
import cudnn
import torch

E, H, I = 4, 128, 256
fc1 = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16)
fc2 = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16)
weights = cudnn.ops.moe_prepare_weights(fc1, fc2, recipe="bf16", batch_invariant=True)

x = torch.randn(17, H, device="cuda", dtype=torch.bfloat16)
logits = torch.randn(17, E, device="cuda")
result = cudnn.ops.moe_forward(x, weights, routing_logits=logits, top_k=2, batch_invariant=True)
y = result["output"]
```

- **Per-tensor FP8.** Pass `hidden_states_scale_global` and `intermediate_scale_global` when preparing BF16 weights. Both are positive, finite FP32 encoding multipliers. Encode the input as `(x.float() * hidden_states_scale_global).clamp(-448, 448).to(torch.float8_e4m3fn)`. Each expert matrix receives a separate weight scale.
- **NVFP4.** The default intermediate quantization is per token. To use calibrated intermediate scales pass `intermediate="static"` and `intermediate_scales` of shape `[E]`. Supply `global_scales=(fc1_scales, fc2_scales)` to set the weight multipliers. Each member of the pair can contain one multiplier shared by all experts or a vector of `E` per-expert multipliers. The prequantized activation form is `(codes, block_scales, per_token_scale)`, or `(codes, block_scales)` for unit per-token factors.
- **MXFP4 and mixed MX.** The recipe names put the weight first. `mxfp4` takes packed E2M1 activation bytes and UE8M0 block scales. `mxfp4_mxfp8` takes E4M3 activations and linear `[T, H/32]` UE8M0 scales. Pass the two tensors as a tuple. For packed NVFP4 or MXFP4 activations use `sf_layout="linear"` or `"128x4"` when the shape admits both interpretations. FP4 weight preparation also accepts `device=` to pack CPU-resident or foreign-device floating weights onto the target CUDA device one expert at a time.

### Load prequantized FP8 or FP4 experts

Pass `checkpoint_layout="linear"` to load checkpoint codes without dequantizing or requantizing them. FC1 contains up rows followed by gate rows by default. Use `gate_first=True` when both the codes and the corresponding scale rows store the gate first. For ungated layers, pass `gated=False` and use `I` FC1 rows. FC2 always has `H` rows. You can prepare a CPU checkpoint on the host or pass `device="cuda"` to load it onto the current CUDA device.

| Recipe | FC1 and FC2 data | Scale arguments |
| --- | --- | --- |
| `fp8_per_tensor` | `torch.float8_e4m3fn` with the same shapes as the floating weights | `weight_scales=(s_w1, s_w2)`, `input_scales=(s_x, s_inter)` |
| `nvfp4` | Packed E2M1 in `uint8`, two values per byte, even index in the low nibble | `weight_scales=(alpha1, alpha2)` and `block_scales=(sf1, sf2)` with one E4M3 byte per 16 values |
| `mxfp4`, `mxfp4_mxfp8` | The same packed E2M1 format | Only `block_scales=(sf1, sf2)` with one UE8M0 byte per 32 values |

For FP4, halve the final dimension of each weight. The corresponding linear block scales have shape `[E, rows, K / block_size]`, where `K` is the unpacked width. Supply raw `uint8` bytes or the matching float8 dtype. Loading interleaves the FC1 codes and scales together and packs both scale matrices in the 128x4 layout.

`weight_scales` contains **dequantization factors** used directly by each GEMM. Each member is a scalar or an FP32 vector of length `E`. The gate and up projections share a factor per expert. The separate `global_scales` argument applies to quantizing floating NVFP4 weights.

For FP8, `s_x` and `s_inter` are scalar dequantization factors. The loader computes their FP32 reciprocals unless you supply the exact encoding multipliers as `hidden_states_scale_global` and `intermediate_scale_global`. For static NVFP4, pass `intermediate="static"` with the intermediate encoding multipliers in `intermediate_scales` and optionally their precomputed reciprocals in `intermediate_scales_inv`. Use finite positive normal FP32 factors.

The following example uses the floating weights from the first example to produce checkpoint tensors.

```python
c1, sf1 = cudnn.ops.mxfp4_quantize_forward(fc1, sf_layout="linear")
c2, sf2 = cudnn.ops.mxfp4_quantize_forward(fc2, sf_layout="linear")
weights = cudnn.ops.moe_prepare_weights(
    c1, c2, recipe="mxfp4", batch_invariant=True, checkpoint_layout="linear",
    block_scales=(sf1.reshape(E, 2 * I, H // 32), sf2.reshape(E, H, I // 32)),
)
linear = weights.restore_weights()
assert torch.equal(linear["fc1"], c1)
```

- **Share a prepared layout.** Use `checkpoint_layout="prepared"` with trusted, contiguous, device-local buffers. Supply FC1 in groups of eight up and eight gate rows and each FP4 scale matrix as `[E, padded_rows * padded_blocks]` with rows rounded up to 128 and blocks to four. Use contiguous FP32 vectors of length `E` and one-element FP32 tensors for FP8 input scales. The loader checks metadata and trusts the contents. Supply the encoding multipliers or reciprocals as well to avoid allocating them. Omit `gate_first` and `inplace`.
- **Reuse storage.** For linear inputs, `inplace=True` permutes contiguous FC1 on its device, one expert at a time. FC2 and ungated FC1 may share the supplied storage even with default options. Pass `out=previous_weights` to overwrite matching scale buffers. The returned object uses the new weight tensors. For CUDA graph replay, refill the original FC1 and FC2 addresses as well and finish all outstanding reads before writing any shared buffer.
- **Restore a checkpoint.** `weights.restore_weights(gate_first=False)` returns a `TupleDict` with linear `fc1`, shared `fc2` and, for FP4, a pair of linear `uint8` tensors in `block_scales`. Retain the per-expert and activation factors separately. Use `gate_first=True` to recover gate-first rows. With `inplace=True` the pack is consumed. Prepare it again before inference.

### MXFP4 weights with BF16 activations (W4A16)

Use `recipe="mxfp4_bf16"` to keep both expert matrices in MXFP4. Each grouped GEMM decodes its weight tiles to BF16 as it consumes them. With the same routing and activation, the numerical reference is the `bf16` recipe on the **decoded** weights. Quantizing an original BF16 checkpoint can change its values.

For BF16 or other floating-point weights, omit `block_scales`. Preparation converts each expert's weights to BF16 before quantizing them to MXFP4 on the target CUDA device. The quantizer accepts at most 65,536 BF16 elements per row, so both `H` and `I` must fit this limit when preparing floating-point weights. Using the tensors from the example above, run the forward pass with a row-major, 16-byte-aligned BF16 input on the prepared weights' device.

```python
weights = cudnn.ops.moe_prepare_weights(
    fc1, fc2, recipe="mxfp4_bf16", batch_invariant=True
)
y = cudnn.ops.moe_forward(
    x, weights, routing_logits=logits, top_k=2, batch_invariant=True
)["output"]
```

For a prequantized checkpoint, supply `uint8` codes and `block_scales=(s1, s2)`. Each byte packs two E2M1 values along the last axis, with the even index in the low nibble. Each linear `uint8` scale tensor holds one UE8M0 byte per 32 values along that axis. Keep FC1 in up-then-gate order for both codes and scales. For an ungated activation, pass `gated=False` and replace `2*I` with `I` in both FC1 shapes.

| Matrix | Packed codes | Block scales |
| --- | --- | --- |
| FC1 | `[E, 2*I, H/2]` | `[E, 2*I, H/32]` |
| FC2 | `[E, H, I/2]` | `[E, H, I/32]` |

The following example constructs checkpoint tensors with the public quantizer. Its linear scales have two axes, so restore the expert dimension before preparation.

```python
c1, s1 = cudnn.ops.mxfp4_quantize_forward(fc1, sf_layout="linear")
c2, s2 = cudnn.ops.mxfp4_quantize_forward(fc2, sf_layout="linear")
s1 = s1.reshape(E, 2 * I, H // 32)
s2 = s2.reshape(E, H, I // 32)
weights = cudnn.ops.moe_prepare_weights(
    c1, c2, recipe="mxfp4_bf16", block_scales=(s1, s2), batch_invariant=True
)
```

Pass the returned weights directly to `moe_forward` and reuse them across batches. Preparation can reuse the storage of contiguous packed FC2 codes and ungated FC1 codes. These buffers must be 16-byte aligned. Keep their contents unchanged while using the prepared weights.

The codes and scales must share a device. A prequantized checkpoint can be repacked on the CPU. To run inference from CPU tensors, pass `device="cuda"` to `moe_prepare_weights`. Pass only BF16 activations to `moe_forward` and omit `sf_layout`. Resolve negative views with `resolve_neg()` before passing packed tensors, activations or routing inputs. This recipe provides forward inference only.

## Routing and expert shards

Every recipe accepts either FP32/BF16 `routing_logits[T, E]` and `top_k`, or `topk_ids[T, k]` (int32) and `topk_weights[T, k]` (FP32/BF16). For precomputed routing, `packed=True` rounds slot weights to BF16 before the sum, matching FlashInfer's packed routing convention. Both conventions take separate ID and weight tensors. Slots are reduced in their supplied order.

The default logits method is `"softmax_renorm"`. Other methods include `"softmax"`, `"sigmoid"`, `"sigmoid_renorm"`, `"topk"` and `"topk_sigmoid"`. A bias/scaled sigmoid method takes `routing_bias[E]` and/or `routing_scale` as required by its name. For example, `"sigmoid_renorm_bias_scaled_g8x4"` selects four of eight groups, uses bias to select experts and scales the renormalized weights. The router accepts up to 1024 experts and up to 16 selected experts per token.

The `bf16` and `mxfp4_bf16` recipes can run a contiguous expert shard. Prepare its local weights, pass `num_experts` for the global expert count and `local_expert_offset` for the first local expert ID. Nonlocal slots contribute zero. For deferred combination set `finalize=False`. The returned `TupleDict` contains the following fields in order.

| Field | Shape and interpretation |
| --- | --- |
| `gemm2_output` | BF16 `[T*k, H]` expert rows. The map identifies the valid rows. Unused trailing rows are zero. |
| `expert_weights` | `[T, k]` slot weights, rounded to BF16 for packed routing. |
| `expanded_idx_to_permuted_idx` | Flat int32 `[T*k]` map from token-slot order to expert-row order. A dropped slot has index -1. |

The remaining recipes return finalized results for a full expert set. Empty batches return zero output rows.

## Device and shape requirements

The kernels target SM100, SM103 and SM107 with CuTe DSL 4.8.0 or newer. SM107 also needs a DSL compiler for CUDA 13.4 or newer. Device qualification is recorded in the [determinism support table](/operations/determinism) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md)).

Both hidden width `H` and intermediate width `I` must be positive multiples of the alignment for the recipe.

| Recipe | SM100 and SM103 | SM107 |
| --- | --- | --- |
| `bf16` | 8 | 8 |
| `fp8_per_tensor` | 16 | 16 |
| `nvfp4`, `mxfp4` | 32 | 32 |
| `mxfp4_mxfp8` | 128 | 32 |
| `mxfp4_bf16` | 128 | 128 |

The `nvfp4`, `mxfp4` and `mxfp4_mxfp8` recipes additionally check that each expert weight fits one fold of its dense GEMM class.
