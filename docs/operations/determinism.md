# Determinism support

This page tracks bitwise determinism and batch invariance by API, datatype,
and GPU. Status applies to the documented configurations on a fixed GPU and
software runtime. It does not imply equal bytes across GPU architectures or
software versions.

## Status key

| Status | Bitwise repeatability | Batch invariance |
| --- | --- | --- |
| Supported | Supported | Supported |
| Replay only | Supported | Not guaranteed |
| Not guaranteed | Not guaranteed | Not guaranteed |
| Unverified | Not verified on this GPU | Not verified on this GPU |
| Unsupported | This API precision path is unavailable | This API precision path is unavailable |

In the graph API, a graph that does not request determinism places no
constraint on the plan: deterministic and non-deterministic plans are both
candidates, ranked by performance. Only `use_deterministic_algorithm=True`
narrows the candidates to deterministic plans.

Repeatability means identical result bytes for repeated calls with fixed
inputs and shapes. Batch invariance means a sequence's results stay identical
when its batch size, order, or neighbors change, with its inputs and upstream
gradients held fixed. Support is limited to the documented configurations;
unverified status does not imply an unavailable API.

Forward SDPA standalone loaders and fixed-body engines share the isolated
main implementations. SM120 padded head envelopes now use their covering
body's explicit engine identity; this ownership change does not extend the
repeatability or batch-invariance claims below. Replayed records still fix
split count, packing and tile choices. See the [retirement validation
record](../../test/python/determinism_goldens/README.md#forward-sdpa-body-retirement-2026-11-15)
for current-runtime checks and retained verification gaps.

## API support by GPU

The shared SDPA backward delta preprocess retains per-row arithmetic when
batch or head counts require a flat launch grid. Direct-helper replay,
batch-isolation and changed-input capture checks cover FP16/BF16 on SM80 and
FP16/BF16/E4M3 on SM89 and SM100, including half THD with independent physical origins.
This helper evidence does not upgrade any full SDPA API status below, establish
SDPA support on SM89, or qualify the new grid boundary on SM103, SM107 or
SM120. SM100 also retains the tested D512 THD graph/standalone integration;
full attention chains at the new boundary remain unverified. See the
[delta grid qualification record](../../test/python/determinism_goldens/README.md#shared-backward-delta-grid-boundaries-2026-11-16).

The four linear-attention APIs are in `cudnn.linear_attention.ops`; bprop uses
PyTorch autograd through the same API. The two fused GDN step entries
(`GdnDecodeFused`, `GdnVerifyFused`) are imported from `cudnn` (lazily; also
under `cudnn.linear_attention.frost`): inference-only direct-call step kernels
with no backward. `SharedExpertDecode` (the shared-expert decode pair, also
under `cudnn.moe.frost`), `AttentionGateQuantDecode` (the attention gate +
quantize decode step, also under `cudnn.attention_gate.frost`) and
`Fp8ProjectionDecode` (the FP8 projection for decode rows, also under
`cudnn.gemm`) are the same kind of entry. QSA APIs are in `cudnn.ops`. `DSA` is imported from `cudnn`.
`AddNormQuantDecode` (the add + RMSNorm + quantize decode step, also under
`cudnn.norm.frost`) is a direct-call step entry of the same kind.
`NormPairQuantDecode` (the norm pair + quantize decode step, also under
`cudnn.norm.frost`) is a direct-call step entry of the same kind.
`GdpBlockFused` (the fused GDP block, also under `cudnn.linear_attention.frost`)
is a direct-call entry of the same kind that serves prefill and decode.
`GatedNormQuantPrefill` (the gated RMSNorm + quantize prefill step, also under
`cudnn.norm.frost`) is a direct-call step entry of the same kind.
`SwigluFp4Decode` (the FP4 gate / up product with SwiGLU for decode rows, also
under `cudnn.gemm`) is a direct-call step entry of the same kind.
`AttentionPrepareDecode` (the attention preparation decode step, also under
`cudnn.attention_prepare.frost`) is a direct-call step entry of the same kind.
`RowQuantizeFp4Decode` (the FP4 row quantization decode step, also under
`cudnn.row_quantize.frost`) is a direct-call step entry of the same kind.
`RowQuantizeFp8Decode` (the FP8 row quantization decode step, also under
`cudnn.row_quantize.frost`) is a direct-call step entry of the same kind.
`RowArgmaxDecode` (the row argmax decode step, also under
`cudnn.row_argmax.frost`) is a direct-call step entry of the same kind.
`AttentionGateRowQuantDecode` (the attention gate + row quantize decode step,
also under `cudnn.attention_gate.frost`) is a direct-call step entry of the
same kind.
The block-sparse attention (BSA) APIs `block_sparse_attention_forward`,
`block_sparse_attention_backward` and `block_sparse_attention_backward_metadata`
are in `cudnn.ops`; their rows cover the blk64 kernels (`sparse_block_size=64`).
On SM120 (cc 12.0), the BF16 blk64 forward with `kv_splits=4` supports
bitwise replay and batch invariance of O and LSE at a fixed split count
for the tested configurations. Different split counts can round differently.
SM120 BSA backward is unsupported.

`MoeEp` (expert-parallel MoE, `cudnn.MoeEp`) has an inference entry (`__call__`)
and training entries (`training_forward`, `training_backward`,
`training_wgrad`, `training_backward_with_wgrad`).
The required settings below apply to this table. The `pygraph.custom_reduction`
rows describe only the named reducer bodies and consumed graph outputs, not
arbitrary user callbacks.

| API | Direction | Datatype | SM90 (Hopper) | SM100/103 | SM107 (Rubin) |
| --- | --- | --- | --- | --- | --- |
| `flex_attn_func` with `deterministic=True`, THD, shared mask, 4/1 heads, Dqk = Dv = 48 | fprop and bprop | BF16, FP16 | Unverified | Supported on SM100 and SM103 for the tested configurations | Unsupported |
| `pygraph.matmul` with numerical note `BATCH_INVARIANT`, optional column bias | fprop | BF16 inputs, BF16 or FP32 output, FP32 accumulation | Supported on H100 for the tested configurations; bits not specified to match SM100+ | Supported on SM100 and SM103 for the tested configurations, including [SM103 decode](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md#bf16-batch-invariant-matmul-sm103-decode-2026-12-21) | Supported for the tested configurations |
| `pygraph.matmul` with numerical note `BATCH_INVARIANT`, FP32 weight (TF32 tensor-core read) | fprop | BF16 or FP32 activation, K-major FP32 weight, FP32 or BF16 output, FP32 accumulation | Unsupported | Supported on SM100 and SM103 for the tested configurations. The ordered workspace reduction with PDL is verified on both, including SM103 router decode with BF16 activations | Unverified |
| Scaled `pygraph.matmul` with numerical note `BATCH_INVARIANT` | fprop | Per-tensor E4M3/E5M2, groupwise E4M3, MXFP8, NVFP4, MXFP4, MXFP8 × MXFP4. FP16/BF16 output. [MXFP8 split-K coverage](../../test/python/determinism_goldens/README.md#mxfp8-batch-invariant-split-k-2026-12-01) | Per-tensor E4M3/E5M2 with a K-major weight: supported on H100 for the tested configurations; bits not specified to match SM100+. Other formats unsupported | Supported on SM100 for the tested configurations. SM103 unverified | Supported for the tested configurations |
| `pygraph.rmsnorm` with numerical note `BATCH_INVARIANT`, over packed or strided rows, QK-norm head views included, optionally with `enable_pdl` ([layouts](/operations/Normalizations#batch-invariant-forward), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/Normalizations.md#batch-invariant-forward)) | fprop | FP32, FP16 or BF16 input, scale and output; FP32 arithmetic and inverse RMS | Unsupported | Supported on SM100 and SM103 for the tested configurations; with `enable_pdl`, SM100 only (SM103 unverified) | Supported for the tested configurations; with `enable_pdl` unverified |
| `pygraph.add` into `pygraph.rmsnorm` with numerical note `BATCH_INVARIANT` (residual add + RMSNorm, in place included; the sum stored and normalized rounded, or normalized in FP32 and stored by a `pygraph.identity`; [usage](/operations/Normalizations#residual-add--rmsnorm), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/Normalizations.md#residual-add--rmsnorm)) | fprop | FP32, FP16 or BF16 addends, sum, scale and output; sum written rounded to the input dtype, normalized rounded or in FP32; FP32 arithmetic and inverse RMS | Unsupported | Supported on SM100 for the tested configurations. SM103 unverified | Unverified |
| `pygraph.add` of the weight and a one-element scalar 1 as the scale of `pygraph.rmsnorm` with numerical note `BATCH_INVARIANT` (zero-centered scale `1 + w`, on every graph of the `pygraph.rmsnorm` rows: QK-norm views, the residual add, the quantizations; [usage](/operations/Normalizations#zero-centered-scale), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/Normalizations.md#zero-centered-scale)) | fprop | FP32, FP16 or BF16 weight; `1 + w` rounded to the add's FP32, FP16 or BF16 output; otherwise as the row of the graph it scales | Unsupported | Supported on SM100 for the tested configurations. SM103 unverified | Unverified |
| `pygraph.rmsnorm`, with or without the residual add, then `pygraph.mul` or `pygraph.div` by a one-element FP32 scale (or `pygraph.mul` by its `pygraph.reciprocal`) into an FP8 output, optionally beside a `pygraph.identity` copy of the virtual Y, with numerical note `BATCH_INVARIANT` (RMSNorm + FP8 quantization; [usage](/operations/Normalizations#rmsnorm--fp8-quantization), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/Normalizations.md#rmsnorm--fp8-quantization)) | fprop | FP32, FP16 or BF16 input and scale; Y rounded to its declared dtype (FP32 when virtual under an FP32 intermediate type); E4M3 or E5M2 codes; an FP32, FP16 or BF16 copy of Y | Unsupported | Supported on SM100 for the tested configurations. SM103 unverified | Unverified |
| `pygraph.rmsnorm`, with or without the residual add, then `pygraph.block_scale_quantize` of Y along its last axis (NVFP4 over blocks of 16 or 32 with an optional `global_scale` input; two quantizes, one per scale layout, writing the codes once), optionally beside a `pygraph.identity` copy of the virtual Y, with numerical note `BATCH_INVARIANT` ([usage](/operations/Normalizations#rmsnorm--block-scaled-quantization-nvfp4-mxfp4-mxfp8), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/Normalizations.md#rmsnorm--block-scaled-quantization-nvfp4-mxfp4-mxfp8)) | fprop | FP32, FP16 or BF16 input and scale; NVFP4 (E2M1 codes, E4M3 scales of 16 or 32), MXFP4 and MXFP8 (E2M1 or E4M3 codes, UE8M0 scales of 32), the bytes of `ops.nvfp4_quantize_forward` / `ops.mxfp4_quantize_forward` / `ops.mxfp8_quantize_forward` over Y (over blocks of 32: the NVFP4 chain per 32 elements); linear, 128x4 or both scale layouts; an FP32, FP16 or BF16 copy of Y | Unsupported | Supported on SM100 for the tested configurations. SM103 unverified | Unverified |
| `pygraph.rmsnorm`, with or without the residual add (the FP32 sum included), then `pygraph.block_scale_quantize` of Y with `block_size=128` to FP8_E4M3 codes and FLOAT scales, with numerical note `BATCH_INVARIANT` (1x128 FP8; [usage](/operations/Normalizations#rmsnorm--1x128-fp8-quantization), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/Normalizations.md#rmsnorm--1x128-fp8-quantization)) | fprop | FP32, FP16 or BF16 input and scale; Y rounded to its declared dtype, also an output or a `pygraph.identity` copy of the virtual Y; E4M3 codes, one FP32 scale per 128 elements, by row or by column (columns padded to 4 rows) | Unsupported | Supported on SM100 for the tested configurations. SM103 unverified | Unverified |
| `pygraph.sdpa` with numerical note `BATCH_INVARIANT` | fprop | FP16 or BF16 Q/K/V/O; FP32 Stats. On SM100 / SM103 also E4M3 or E5M2 K/V with FP16 or BF16 Q/O at D64 and D128, optionally with per-tensor or per-(token, KV head) `descale_k` / `descale_v`, and at D256 with optional per-tensor or per-(token, KV head) descales, and FP4_E2M1 K/V with E4M3 block scales at D64, D128 and D256 (per-key and block scales: dense K/V, paged K/V under dense or THD Q, or ragged K/V under THD Q, sharing K/V's ragged offsets). On SM90 also E4M3 or E5M2 K/V with FP16 or BF16 Q/O at D64 and D128, optionally with per-tensor or per-(token, KV head) `descale_k` / `descale_v`, and FP4_E2M1 K/V with E4M3 block scales (per-key and block scales: dense K/V, or paged K/V; per-key scales also ragged K/V under THD Q, sharing K/V's ragged offsets). On SM107 the same as on SM100 / SM103, except per-(token, KV head) descales and FP4_E2M1 K/V at D256 |  Supported for the tested configurations ([SM90 batch-invariant SDPA forward](#sm90-batch-invariant-sdpa-forward)) | Supported on SM100 and SM103 for the tested configurations, D64, D128 and D256; the `prefill_optimized` class at D64 and D128 ([SM100 / SM103 batch-invariant SDPA forward](#sm100--sm103-batch-invariant-sdpa-forward)) | Supported for the tested configurations, D64, D128 and D256, the SM100 class's bits; no `prefill_optimized` class ([SM100 / SM103 batch-invariant SDPA forward](#sm100--sm103-batch-invariant-sdpa-forward)) |
| `ops.mxfp8_quantize_forward`, `ops.mxfp4_quantize_forward`, `ops.nvfp4_quantize_forward` (per tensor and per token, standard NVFP4 and exact 4over6 MAE/MSE with E4M3 max 448/256) | fprop | BF16, FP16 and FP32 inputs. E4M3 or E2M1 codes with UE8M0 or E4M3 scales in the 128x4, 8x4 and linear layouts | Unsupported | Supported on SM100 for the tested configurations. SM103 unverified | Unverified |
| `ops.nvfp4_training_quantize_forward` (stochastic rounding on SM100, SM103 and SM107 only, fixed Philox seed, offset and group indices, no batch invariance guarantee) | fprop | BF16, FP16 or FP32 to E2M1 with E4M3 scales | Unsupported | Unverified | Unverified |
| `ops.nvfp4_qdq_forward`, `ops.nvfp4_qdq_grouped_forward` | fprop | BF16 and FP16 inputs/outputs (1x16 standard NVFP4 and Four Over Six MAE/MSE, E4M3 max 256/448, exact and FP16 error; optional FP32 amax) | Unsupported | Supported on SM100 and SM103 for the tested configurations | Unverified at runtime (compiles for `sm_107a`) |
| `ops.rmsnorm_rht_nvfp4_quantize_forward`, `ops.swiglu_nvfp4_quantize_forward`, `ops.swiglu_nvfp4_quantize_backward`, `ops.nvfp4_adamw_step_forward` | fprop / bprop / step | BF16, FP16, FP32 inputs -> NVFP4 (`E2M1` codes, `E4M3` 128x4/linear scales; deterministic counter-based Philox4x32-7 SR with fixed `(rng_seed, rng_offset)`) | Unsupported | Unverified (replay-repeatable on tested SM100/SM103 shapes; batch invariance not claimed for `collect_amax` / multi-block reductions) | Unverified at runtime (compiles for `sm_107a` with CUDA >= 13.4) |
| `ops.moe_forward` with `batch_invariant=True` (weights from `ops.moe_prepare_weights`) | fprop | BF16, per-tensor E4M3, NVFP4 (per-token and static intermediate), MXFP4 and MXFP4 weights with MXFP8 or BF16 activations. BF16 output. | Unsupported | Replay and batch invariance supported for tested SM100 configurations, including slot-order combine at `top_k=3` and prequantized E4M3, NVFP4, MXFP4 and MXFP4 × MXFP8 experts. SM103 unverified | Unverified |
| `ops.kimi_delta_attention_forward`, `ops.kimi_delta_attention_extend_forward` and `ops.kimi_delta_attention_verify_forward` with `batch_invariant=True`, `ops.kimi_delta_attention_accept_tokens`, `ops.kimi_delta_attention_reset_state` ([usage](/operations/LinearAttention/batch_invariant_recurrent_kda), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/linear_attention/batch_invariant_recurrent_kda.md)) | fprop | BF16 Q/K/V/G/beta, FP32 `A_log` and `dt_bias` (fused L2-norm, bounded sigmoid gate and beta sigmoid, head dim 128), BF16 output, FP32 boundary state pool `[slots, H, 128, 128]`, optional stateless BF16/FP32 16-token `state_checkpoints` | Unsupported | Supported on SM100 for the tested configurations (prefill and decode with host or device metadata, chunked prefill, open-chunk extend, speculative verify/accept, and stateless checkpoints). SM103 unverified | Unverified |
| `ops.sparse_mla_forward` with `batch_invariant=True` ([usage](/operations/sparse_attention/sparse_mla), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/sparse_attention/sparse_mla.md)) | fprop only | BF16 or FP8 E4M3 query and KV, BF16 output and FP32 LSE, D512 and D576 | Unsupported | SM100 replay and batch invariance supported with CuTe DSL 4.8 and 4.9, SM103 unverified | Unverified |
| `ops.gated_delta_net_forward` with `batch_invariant=True` (`gdn.bf16.c64`, pooled prefill / span / decode and stateless `train_states`; [usage](/operations/LinearAttention/batch_invariant_gated_delta_net), [GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/linear_attention/batch_invariant_gated_delta_net.md)) | fprop; bprop unsupported | BF16 Q/K/V (`head_dim=128`, `HV % HQ == 0`, in-kernel Q/K L2-norm), FP32 log-domain `g` and `beta`, BF16 output, FP32 64-token boundary state pool and `train_states` | Unsupported | Supported on SM100 for the tested configurations (replay, batch/slot invariance including reused checkpoint indices, prefill/span/decode equivalence, and stage hand-back warm stress). SM103 unverified | Unverified |
| `Conv3dRawSm100`, `Conv3dRmsNormSiluSm100`, `Conv3dRmsNormSiluPadSm100`, `Conv3dBiasResidualPadSm100`, `CausalConv3dWithCacheSm100` and their wrappers | fprop | BF16; FP32 with `allow_tf32=True` | Unsupported | Supported on SM100 | Unsupported |
| `RmsNormSiluPadSm100` and its wrapper | fprop | BF16, FP32 | Unsupported | Supported on SM100 | Unsupported |
| `graph.conv_wgrad` pinned to `frost_conv_wgrad` | wgrad | Matching FP16/BF16/FP32 (TF32)/FP8 E4M3/E5M2 inputs; independently any of those five dW types; FP32 accumulation | Unsupported | SM100: Replay only (fixed configuration); SM103: Unverified | Unsupported |
| Cake `dsa_det_forward` / `dsa_det_backward` | fprop, bprop | BF16 | Unsupported | Unverified (SM100 repeatability and isolated-row bounds cases tested; general batch invariance and SM103 unverified) | Unverified |
| `HSTUFwdSm100` with `func_tensor` and `max_seqlen_q == 1`, including zero-length query sequences | fprop | FP16, BF16 | Unsupported | Unverified (SM100: replay and removal of an empty query sequence are byte-identical for the tested custom-mask decode cases, D32/64/128/256; other batch changes, backward and SM103 unverified; [coverage](../../test/python/determinism_goldens/README.md#hstu-forward-empty-query-sequence-with-func_tensor--2026-12-24)) | Unverified |
| `grouped_gemm_glu_wrapper_sm100`, `act_func="swiglu"`, `glu_layout="gate_then_up"` | fprop | BF16, NVFP4 E2M1/E4M3, MXFP8 E4M3/E8M0; additionally NVFP4/UE5M3 on SM107; BF16 saved C | Unsupported | Supported (SM100, tested configurations); SM103 unverified | Numerical and replay checks passed; general batch invariance unverified |
| `cudnn.ops.grouped_gemm_forward`, dense `B` (`b_major="k"` forward, `b_major="n"` input gradient) | fprop, bprop (dgrad) | BF16 A/B; BF16/FP16 C/D | Supported (H100, tested configurations, measured before the rename from `grouped_gemm_wrapper_sm90`; rerun under the new name pending), including the internal pingpong schedule (128x192 tile, (2, 1) cluster) | Runs `grouped_gemm_wrapper_sm100`: byte equality with it verified on SM100 (two tested configurations); its own replay and batch invariance unverified | Unverified |
| `grouped_gemm_glu_wrapper_sm100`, `act_func="swiglu"`, `glu_layout="gate_then_up"` | fprop | BF16, NVFP4 E2M1/E4M3, MXFP8 E4M3/E8M0; BF16 saved C | Unsupported | Supported (SM100, tested configurations); SM103 unverified | BF16 unverified; NVFP4 and MXFP8 unsupported |
| `grouped_gemm_glu_wrapper_sm100`, `act_func="geglu"` (including clamped SwiGLU) or `"situglu"`, `glu_layout="gate_then_up"` | fprop | Torch BF16, MXFP8 E4M3/E8M0, NVFP4 E2M1/E4M3; BF16 saved C | Unsupported | SM100: Unverified. SM103: Unverified for batch invariance; replay and `interleaved_32` parity verified for tested configurations. | Unsupported |
| `cudnn.ops.gemm_glu_forward`, `act_func="swiglu"` / `"geglu"` | fprop | BF16, FP8 E4M3; block-scaled MXFP8 E4M3/E8M0 and NVFP4 E2M1/E4M3; FP32 or BF16 AB12, BF16 C | Unsupported | Supported (SM100, tested configurations; FP4-input amax reduces over the whole launch, so it is repeatable but not per-batch-element); SM103 unverified | Unverified |
| `grouped_gemm_wgrad_wrapper_sm100`, empty-expert output contract | wgrad | NVFP4 E2M1/E4M3, MXFP8 E4M3/E8M0; BF16 or FP32 dW | Unsupported | Supported for empty experts (SM100); general nonempty determinism and SM103 unverified | Unverified |
| `cudnn.ops.grouped_gemm_glu_forward`, `glu_layout="interleaved_32"` or `"gate_then_up"` | fprop | BF16 A/B; BF16/FP16 C/D | Supported (H100, tested configurations, measured before the rename from `grouped_gemm_glu_wrapper_sm90`; rerun under the new name pending), including the internal pingpong schedule (128x192 tile, (2, 1) cluster; with or without C) | Runs `grouped_gemm_glu_wrapper_sm100`: byte equality with it checked on SM100 (tested configurations); its own replay and batch invariance unverified | Unverified |
| `cudnn.ops.grouped_gemm_dglu_backward` on SM90, `glu_layout="interleaved_32"` or `"gate_then_up"`; D only (atomic `dprob` is not guaranteed) | bprop | BF16 A/B; BF16/FP16 C/D | Supported for D (H100, tested configurations, measured before the rename from `grouped_gemm_dglu_wrapper_sm90`; rerun under the new name pending); atomic `dprob` not guaranteed | Runs `grouped_gemm_dglu_wrapper_sm100` (see its rows) | Runs `grouped_gemm_dglu_wrapper_sm100` (see its rows) |
| `cudnn.ops.grouped_gemm_dglu_backward` on SM90 with `deterministic=True` (`dswiglu`, `dgeglu`; `interleaved_32` or `gate_then_up`; Torch; no dbias) | bprop | BF16 A/B; BF16/FP16 C/D; FP32 dprob | Supported for dprob and D (H100, tested configurations, measured before the rename from `grouped_gemm_dglu_wrapper_sm90`; rerun under the new name pending) | Runs `grouped_gemm_dglu_wrapper_sm100` (see its rows) | Runs `grouped_gemm_dglu_wrapper_sm100` (see its rows) |
| `grouped_gemm_dglu_wrapper_sm100`, `act_func="dswiglu"`, `glu_layout="gate_then_up"` | bprop | BF16, NVFP4 E2M1/E4M3, MXFP8 E4M3/E8M0; additionally NVFP4/UE5M3 on SM107; BF16 saved C | Unsupported | Supported with reduction limits below (SM100); SM103 unverified | Numerical and replay checks passed, including block-scaled dprob with `deterministic=True` and no dbias; atomic dprob/dbias not deterministic; general batch invariance unverified |
| `grouped_gemm_dglu_wrapper_sm100`, `generate_h=True`, `dgeglu` or `dsituglu` | bprop | MXFP8 E4M3/E8M0, BF16 saved C | Unsupported | SM100 repeatability verified for h, column scales, row and column gradients and deterministic dprob. General batch invariance and SM103 unverified. | Unsupported |
| `grouped_gemm_dglu_wrapper_sm100`, `act_func="dgeglu"` (including clamped SwiGLU) or `"dsituglu"`, `glu_layout="gate_then_up"` | bprop | Torch BF16, MXFP8 E4M3/E8M0, NVFP4 E2M1/E4M3 | Unsupported | SM103: Supported for BF16 D and dprob with `deterministic=True` (tested dGeGLU and default/custom SiTU β configurations). Clamped SwiGLU batch invariance: Unverified. Block-scaled: Unverified for batch invariance (single-N-tile replay only). Atomic dbias: Not guaranteed. SM100: Unverified. | Unsupported |
| `grouped_gemm_dglu_wrapper_sm100` and `GroupedGemmDgluSm100`, `activation_tensor` (`dgeglu`, `dswiglu`; `dsituglu` tested on SM103 only) | bprop | BF16 C/D_row and activation | Unsupported | Supported for `activation_tensor` and `D_row` with `dgeglu` and `dswiglu` (SM100/SM103, tested configurations). For `dsituglu`, Unverified for `activation_tensor` repeatability and batch invariance (SM103 numerical parity only; SM100 unverified). Atomic dprob/dbias: Not guaranteed. | Unverified for `dgeglu` and `dswiglu`; Unsupported for `dsituglu` |
| `grouped_gemm_glu_hadamard_wrapper_sm100`, `glu_layout="gate_then_up"` | fprop | NVFP4 E2M1/E4M3; BF16 C/D | Unsupported | Supported (SM100, tested configurations, including FP32 bias replay and expert-order checks on SM100); SM103 unverified | Numerical, replay and stage-reuse stress passed; general batch invariance unverified |
| `grouped_gemm_glu_hadamard_quant_wrapper_sm100`, `glu_layout="gate_then_up"` | fprop | NVFP4 E2M1/E4M3, or UE5M3 on SM107; BF16 saved C; BF16/NVFP4 D; no RHT, rowwise BF16/NVFP4 or columnwise NVFP4 RHT | Unsupported | Supported (SM100, tested configurations); SM103 unverified | Numerical and replay checks passed at 256x256, cluster 2x1; general batch invariance unverified |
| `grouped_gemm_glu_hadamard_quant_wrapper_sm100` (Torch); colwise RHT | fprop | NVFP4 E2M1 / E4M3; standard GEMM-blocked column scales; both GLU input layouts | Unsupported | Supported (SM100, tested configurations); SM103 unverified | Independent decoded-scale checks and replay passed at 256x256, cluster 2x1; general batch invariance unverified |
| `grouped_gemm_glu_hadamard_quant_jax_forward`, JAX shared wrapper; colwise RHT | fprop | NVFP4 E2M1 / E4M3; standard GEMM-blocked column scales | Unsupported | SM100 replay verified; batch invariance and SM103 unverified; gate/up unsupported | Unverified for interleaved input; gate/up unsupported |
| FROST `layernorm` / `rmsnorm` with `adaptive=True` | fprop (Y and statistics), bprop DX | FP16, BF16, FP32 I/O; FP32 statistics | Unverified | SM100: Supported (tested row-kernel configurations); SM103: Unverified | Unverified |
| FROST `instancenorm` with `adaptive=True` | fprop; bprop DX, DScale, DBias | FP16, BF16, FP32 I/O; FP32 statistics and parameter gradients | Unverified | SM100: Supported (tested row-kernel configurations); SM103: Unverified | Unverified |
| FROST adaptive LN/RMSNorm parameter gradients | bprop DScale, DBias | FP32 | Not guaranteed | Not guaranteed | Not guaranteed |
| FROST adaptive LN/RMSNorm followed by `block_scale_quantize` | MXFP8 fprop/bprop; NVFP4 fprop inference | BF16 input; FP32 staging; E4M3/E5M2 + E8M0, or E2M1 + E4M3 | Unsupported | SM100: Supported (tested configurations); SM103: Unverified | Unverified |
| `kimi_delta_attention` (KDA) | fprop, bprop | FP16 | Unverified | SM103: Supported (re-verified after FP16 FP32-residual update); SM100: Unverified on updated FP16 residual path (retained from earlier run) | Unverified on updated FP16 residual path (retained from earlier run) |
| `kimi_delta_attention` (KDA) | fprop, bprop | BF16 | Supported for the CUDA K=V=128 path below | Supported | Supported |
| `kimi_delta_attention`, `plan_name="kda_hopper_cuda"` | fprop, bprop | BF16 Q/K/V; FP32 gates and state | Supported for the qualified configurations below | Unsupported | Unsupported |
| `kimi_delta_attention_summary` | state / transition summary | BF16 inputs, FP32 outputs | Supported | H and M repeatability and batch invariance verified on SM100 and SM103 with `batch_invariant=True`, K=128, V=64 | Unverified |
| `kimi_delta_attention_summary` | state / transition summary | FP16 inputs, FP32 outputs | Unsupported | SM103: H and M repeatability and batch invariance verified with `batch_invariant=True`, K=128, V=64. SM100 unverified | Unverified |
| `kimi_delta_attention_summary_bwd` | state-gradient / transition summary | BF16 inputs, FP32 outputs | Supported | Unverified | Unverified |
| `kda_cp_forward` | fprop | BF16 inputs and FP16 impulse case, FP32 gates and beta, cadence 16 | Unsupported | SM100: four- and eight-rank fixed-layout BF16 log-gate replay, exact FP16 impulse and replay. CP4 and CP8 safe-gate output replay with grouped KV. SM103 execution unverified | Unverified |
| `kda_cp_backward` | bprop | BF16 inputs and FP16 impulse case, FP32 gates and beta, cadence 16 | Unsupported | SM100: four- and eight-rank fixed-layout BF16 log-gate replay, exact FP16 impulse and replay. CP4 and CP8 safe-gate token and optional rank-local parameter gradients replay with grouped KV. SM103 execution unverified | Unverified |
| KDA reverse summary, G-only request on SM90 | reverse state G only | BF16 ordinary-backward scan, FP32 output | Supported | Unsupported | Unsupported |
| `conv_depthwise` graph engine | fprop | FP16, BF16 | Unsupported | SM100: Supported; SM103: qualified on an earlier backend only, current-backend requalification pending | Supported |
| `conv_depthwise` graph engine | dgrad, wgrad | FP16, BF16 | Unsupported | Unsupported | Unsupported |
| `conv_small_dense` graph engine | fprop | FP16, BF16 | Supported (tested MMA configurations) | SM100: Supported (tested configurations); SM103: Unverified | Supported (tested configurations) |
| `conv_small_dense` graph engine | dgrad, wgrad | FP16, BF16 | Unsupported | Unsupported | Unsupported |
| `conv_low_channel` graph engine | fprop | FP16, BF16 | Unsupported | SM100: Supported for fixed configurations; SM103: Unverified | Supported for fixed configurations |
| `conv_low_channel` graph engine | dgrad, wgrad | FP16, BF16 | Unsupported | Unsupported | Unsupported |
| `gated_delta_product` (GDP) | fprop, bprop | FP16, BF16 | Unverified | Supported | Supported |
| `gated_delta_product` (GDP) with `use_qk_l2norm_in_kernel`, at the default `qk_l2norm_eps` and at a custom one | fprop, bprop | BF16 | Unverified | Supported | Supported |
| `gated_delta_product` (GDP) with `call_invariant=True` (`gdp_step_frost`: `batch_invariant=True`, three Householder steps, K=128, V=64) | fprop; bprop is declined | BF16 | Unsupported | Supported; a prefix of a sequence also returns the whole sequence's bytes for its tokens. A sequence past 8192 tokens is cut at fixed positions of its own (8192, then every 2048 tokens up to 32768, then every 8192), with the same statement | Unverified |
| `gated_delta_product` (GDP) with `call_invariant=True` and `open_chunk` slots (`gdp_step_frost`, fp32 state pool) | fprop; bprop is declined | BF16 | Unsupported | Supported; a sequence cut into calls at any tokens, one token per call included, also returns the one call's bytes, and so do the kept tokens of window calls (`num_accepted_tokens`), whatever drafts were dropped. Past 8192 tokens (rows of the long size) the same holds across the schedule's boundaries, window calls included | Unverified |
| `gated_delta_product` (GDP) with `call_invariant=True` and `train_states` (`gdp_step_frost`, stateless call from the zero state) | fprop; bprop is declined | BF16; FP32 state rows | Unsupported | Supported for sequences of at most 10239 tokens (a longer one is refused on the device: NaN in its `O`, final state and rows); `O` keeps the bytes of the call without the buffer, a sequence's stored rows are the same for any packing and are the state-pool rows of the `open_chunk` form at the same positions | Unverified |
| `gated_delta_net` (GDN) | fprop, bprop | FP16, BF16 | BF16 (`gdn_hopper_cuda`): Supported; FP16: Unverified | Supported | Supported |
| `gated_delta_net_v2` (GDN-2) | fprop, bprop | FP16, BF16 | Unverified | Supported for BF16; FP16 re-verified on SM103, SM100 unverified on updated FP16 residual path (retained from earlier run) | Supported for BF16; FP16 unverified on updated FP16 residual path (retained from earlier run) |
| `gated_delta_net_forward_jax`, `gated_delta_net_backward_jax` | fprop, bprop | FP16, BF16 | Unsupported | Replay only | Unverified |
| `gated_delta_net_v2_forward_jax`, `gated_delta_net_v2_backward_jax` | fprop, bprop | FP16, BF16 | Unsupported | Replay only | Unverified |
| `gated_delta_product_forward_jax`, `gated_delta_product_backward_jax` | fprop, bprop | FP16, BF16 | Unsupported | Replay only | Unverified |
| `mamba2_forward_jax`, `mamba2_backward_jax` | fprop, bprop | FP16, BF16 | Unsupported | Replay only | Unverified |
| `<op>_summary_forward_jax`, `<op>_summary_backward_jax` of KDA, GDN, GDN-2, GDP and Mamba-2 | fprop (state and state-gradient summaries) | BF16; FP32 states and transitions | Unsupported | SM100: Supported with `batch_invariant=True`; SM103: Unverified | Unverified |
| `GdnDecodeFused` (fused GDN decode step) | fprop (inference step) | BF16 in; FP8 E4M3 and BF16 out; FP32 state | Unsupported | Supported | Supported |
| `GdnVerifyFused` (fused GDN MTP-verify step) | fprop (inference step) | BF16 in; FP8 E4M3 and BF16 out; FP32 state | Unsupported | Replay only | Replay only |
| `cudnn.ops.causal_conv1d(..., backend="se")`, packed | fprop, dgrad, history gradients | matching FP16/BF16/FP32 | Unverified | SM100/SM103: Supported (tested configurations) | Unsupported |
| `cudnn.ops.causal_conv1d(..., backend="se")`, packed | wgrad, bgrad | matching FP16/BF16/FP32 parameters | Unverified | SM100/SM103: Replay only | Unsupported |
| `cudnn.ops.causal_conv1d(..., backend="se")`, dense persistent SM103 route | fprop, dgrad, wgrad, bgrad | BF16 | Unsupported for this route | SM100: Unsupported for this route; SM103: Replay only | Unsupported for this route |
| `cudnn.ops.causal_conv1d(..., backend="se")`, dense tiled route | fprop, dgrad | matching FP16/BF16/FP32/FP64 | Unverified | SM100: Supported (tested configurations); SM103: Unverified | Unverified (BF16 width-four SiLU only) |
| `cudnn.ops.causal_conv1d(..., backend="se")`, dense tiled route | wgrad, bgrad | matching FP16/BF16/FP32/FP64 parameters | Not guaranteed (atomic parameter reduction) | Not guaranteed (atomic parameter reduction) | Not guaranteed (atomic parameter reduction) |
| `cudnn.ops.b2b_causal_conv1d(..., backend="se")` | fprop, dgrad | matching FP16/BF16/FP32/FP64 | Unverified | SM100: Supported (tested configurations); SM103: Unverified | Unsupported |
| `cudnn.ops.b2b_causal_conv1d(..., backend="se")` | projection, mixer and skip gradients | matching FP16/BF16/FP32/FP64 parameters | Not guaranteed (atomic parameter reduction) | Not guaranteed (atomic parameter reduction) | Unsupported |
| `GdpBlockFused` (fused GDP block: convolution, gates, the `call_invariant` recurrence on `open_chunk` slots, output norm) | fprop (inference: prefill and decode on slots; the stateless call of whole sequences returns the same bytes, and writes a sequence's `saved` rows the same for any packing) | BF16 in / out; FP32 gate parameters and state | Unsupported | Supported; a sequence cut into calls at any tokens, one token per call included, also returns the one call's bytes, and so do the kept tokens of window calls (`num_accepted_tokens`), whatever drafts were dropped | Supported; same statement |
| `cudnn.ops.causal_conv1d_update`, width four | fprop (inference step) | FP16 inputs, output, and state with FP32 accumulation | Supported (GH200, tested configurations; H100 NVL including `null_slot_index` rows and paged slot strides) | SM100: Supported (B200, `null_slot_index` rows and paged slot strides); SM103: Unverified | Unverified |
| `cudnn.ops.causal_conv1d`, `cu_seqlens`-packed width-four SiLU on the native route, including zero-length sequences | fprop (output, `W - 1` final state); bprop under `torch.use_deterministic_algorithms(True)`, bias-free (dX, dInitialState; dWeight reduces over all sequences: replay only) | BF16 with FP32 accumulation | Supported (H100 NVL, tested configurations) | SM100: Supported (B200, tested configurations); SM103: Unverified | Unverified |
| `SharedExpertDecode` (shared-expert decode pair) | fprop (inference step) | BF16 in / out; FP32 accumulate | Unsupported | Supported | Supported |
| `MoeEp.__call__` and `MoeEp.training_forward`, `batch_invariant=True` | fprop | MXFP8 E4M3 or E5M2 operands, BF16 combine and main output | Unsupported | SM100 supported at EP1, SM103 unverified on the current snapshot | Supported at EP1, EP2 and EP4 for the tested configurations |
| `MoeEp.__call__` and `MoeEp.training_forward`, `batch_invariant=True` | fprop | SwiGLU with BF16 operands, combine and main output | Unsupported | SM100 supported at EP1, SM103 unverified | Supported at EP1 and EP2 |
| `MoeEp.__call__` and `MoeEp.training_forward`, `batch_invariant=True` | fprop | Single projection with BF16 operands and combine. BF16 or FP32 output for identity, squared ReLU and tanh-clamped squared ReLU | Unsupported | SM100 supported at EP1, SM103 unverified | Supported at EP1 and, for tanh-clamped squared ReLU with FP32 output, EP2 |
| `MoeEp.__call__`, `batch_invariant=True` | fprop | NVFP4, MXFP4 weights with MXFP8 E4M3 activations, NVFP4 or MXFP8 E4M3/E5M2 weights with BF16 activations | Unsupported | SM100 supported at EP1, SM103 unverified | Supported at EP1 and EP2 |
| `MoeEp.__call__`, `batch_invariant=True` | fprop | MXFP4 weights and activations | Unsupported | Unsupported | Supported at EP1 and EP2 |
| `MoeEp.__call__` (expert-parallel MoE inference), default mode | fprop | MXFP8 activation and weights; BF16 or MXFP8 combine; BF16 out | Unsupported | Unsupported | Unverified |
| `MoeEp.training_forward` with `enable_shared_expert=True` | fprop | MXFP8 E4M3, BF16 combine and dual outputs | Unsupported | Unsupported | Rubin EP4 (1×4 and 2×2) on CuTe DSL 4.8.1 and 4.9.0 passed fixed-input byte replay and [drop and recovery checks on active rows and scale groups](../../test/python/determinism_goldens/README.md#rubin-shared-expert-forward). EP32 (8×4) on 4.8.1 passed fixed-input replay with default token-back tuning before the clear-index change. No batch invariance or shared backward. |
| `MoeEp.training_forward`, default mode | fprop | MXFP8 compute; BF16 or MXFP8 combine; BF16 out | Unsupported | SM100: Unverified; SM103: Unsupported | Unverified |
| `MoeEp.training_backward` | bprop | MXFP8 compute, FP32 dprob | Unsupported | Unverified (SM103 requires batch-invariant forward) | Unverified for the full backward pass. [SM-specialized standalone combine](../../test/python/determinism_goldens/README.md#moeep-sm-specialized-backward-with-standalone-combine) passed BF16 `dx` byte replay for matching inputs at EP1, EP4 and EP8. FP32 `dprob` was checked by tolerance. |
| `MoeEp.training_wgrad` | wgrad | MXFP8 E4M3 operands, BF16 or FP32 dW | Unsupported | Unsupported | Supported for the tested configurations. Replay, expert invariance and warm stress passed. |
| `MoeEp.training_backward` with inline WGrad and `MoeEp.training_wgrad` (fixed routes, seed and offset) | wgrad | NVFP4 operands, FP32 weight gradients | Unsupported | Unverified | Unverified |
| `MoeEp.training_backward_with_wgrad` | bprop and wgrad | MXFP8 E4M3 compute, BF16 or MXFP8 combine, BF16 dW, FP32 dprob | Unsupported | Unsupported | Graph replay repeatability verified for the tested EP1/EP2/EP4 and two-node EP8 cases on DSL 4.8.0 and 4.8.1, and four-node EP16 cases on DSL 4.8.1. FP32 dprob uses a numerical tolerance. Batch invariance is unverified. |
| `AttentionGateQuantDecode` (attention gate + quantize decode step) | fprop (inference step) | BF16 in; FP8 E4M3 out | Unsupported | SM103: Supported; SM100: Unverified | Supported |
| `AttentionGateRowQuantDecode` (attention gate + per-row FP8 quantization of decode rows) | fprop (inference step) | BF16 in; FP8 E4M3 codes with one FP32 scale per row out | Unsupported | SM100: Supported; SM103: Supported | Supported |
| `Fp8ProjectionDecode` (FP8 split-K projection for decode rows) | fprop (inference step) | FP8 E4M3 in, one FP32 scale; BF16 out; FP32 accumulate | Unsupported | SM100: Supported; SM103: Supported at `ProjectionGeometry(4608, 8192)`, `(8192, 2048)`, `(16384, 5120)` and `(14336, 5120)`, Unverified at `(5120, 6144)` | Supported at `ProjectionGeometry(4608, 8192)`, `(8192, 2048)`, `(16384, 5120)` and `(14336, 5120)`; Unverified at `(5120, 6144)` |
| `Fp8ProjectionDecode` with `scale_form="per_channel_row"` (the same projection with one scale per weight row and one per activation row) | fprop (inference step) | FP8 E4M3 in, one FP32 scale per weight row and one per activation row; BF16 out; FP32 accumulate | Unsupported | SM100: Supported; SM103: Supported | Supported |
| `AddNormQuantDecode` (add + RMSNorm + quantize decode step) | fprop (inference step) | BF16 in; BF16, FP8 E4M3 (a static scale, or one scale per row) or NVFP4 out; FP32 accumulate | Unsupported | SM100: Supported; SM103: Supported at the per-row FP8 forms (`quant="e4m3_row"`), Unverified at the other forms | Supported at the per-row FP8 forms (`quant="e4m3_row"`); Unverified at the other forms |
| `NormPairQuantDecode` (two RMSNorms + per-row FP8 quantization of both halves for decode rows) | fprop (inference step) | BF16 in; FP8 E4M3 codes with one FP32 scale per row out; FP32 accumulate | Unsupported | SM100: Supported; SM103: Supported | Supported |
| `GatedNormQuantPrefill` (gated RMSNorm per head of 128 + static FP8 quantization for prompt rows) | fprop (inference step) | BF16 in; FP8 E4M3 codes under one static FP32 scale, optionally the BF16 output; FP32 accumulate | Unsupported | SM100: Supported; SM103: Unverified | Unverified |
| `SwigluFp4Decode` (block-scaled FP4 gate / up product with SwiGLU for decode rows) | fprop (inference step) | FP4 E2M1 in / out with E4M3 block scales; FP32 accumulate; BF16 intermediate | Unsupported | SM100: Supported; SM103: Unverified | Unverified |
| `AttentionPrepareDecode` (attention preparation decode step) | fprop (inference step) | BF16 in and out; FP32 accumulate | Unsupported | SM100: Supported; SM103: Unverified | Unverified |
| `RowQuantizeFp4Decode` (4-bit block-scaled quantization of decode rows; width 5120 or 17408) | fprop (inference step) | BF16 in; FP4 E2M1 codes with E4M3 block scales out | Unsupported | SM100: Supported at width 5120; Unverified at width 17408 (no golden at that width; its replay, batch invariance and locality cases passed on an aarch64 host with the CUDA 13.4 compiler, and the CUDA 12.9 compiler and an x86 host have not run that width, see the [report](../../test/python/determinism_goldens/README.md#fp4-row-quantization-decode-step-replay-batch-invariance-locality-and-goldens)); SM103: Unverified (width 17408 is declined there; the decline has not run on a device) | Unverified (no golden; at width 17408 the replay, batch invariance and locality cases passed on an aarch64 host with the CUDA 13.4 compiler, and an x86 host has not run that width) |
| `RowQuantizeFp8Decode` (per-row FP8 quantization of decode rows) | fprop (inference step) | BF16 in; FP8 E4M3 codes with one FP32 scale per row out | Unsupported | SM100: Supported; SM103: Unverified | Unverified |
| `RowArgmaxDecode` (row argmax with an id-table lookup for decode rows) | fprop (inference step) | BF16 in; INT32 or INT64 out (the column, or the id table's element) | Unsupported | SM100: Supported; SM103: Unverified | Unverified |
| `simplified_sparse_attention_forward` | fprop | BF16 output; FP32 indexer loss | Unsupported | SM100: Replay only; SM103: Replay only | Replay only |
| `simplified_sparse_attention_forward` | bprop | BF16 Q/K/V and indexer gradients | Unsupported | SM100: Not guaranteed; SM103: Not guaranteed | Not guaranteed |
| `simplified_sparse_attention_forward_jax` | fprop | BF16 output; FP32 indexer loss | Unsupported | SM100: Replay only; SM103: Replay only | Unsupported |
| `simplified_sparse_attention_forward_jax` | bprop | BF16 Q/K/V and indexer gradients | Unsupported | SM100: Not guaranteed; SM103: Not guaranteed | Unsupported |
| `simplified_sparse_attention_selected_forward` | fprop | BF16 output; FP32 LSE | Unsupported | SM100: Supported; SM103: Unverified | Supported (tested configurations; no golden for this runtime) |
| `dense_indexer_kl_forward`, `use_kf=False` | fprop / bprop | BF16 inputs/gradients; FP32 loss and saved gradients | Unverified | SM100: Replay only; SM103: Replay only | Replay only |
| `dense_indexer_kl_forward`, `use_kf=True` | fprop / bprop | BF16 inputs/gradients; FP32 loss and saved gradients | Unsupported | SM100: Not guaranteed; SM103: Not guaranteed | Not guaranteed |
| `qsa_select_forward` with `deterministic=True` | fprop only | BF16, FP16, E4M3, MXFP8, MXFP4, NVFP4 | Not guaranteed for slot order. Selected (block ID, score) pairs matched bitwise on the tested WGMMA chunks and on E4M3 graph replay with FP32 descales. | BF16 and plain E4M3 unverified. FP16 unsupported. MXFP8, MXFP4 and NVFP4 selected (block ID, score) pairs matched bitwise on tested graph replay on SM100 and SM103. | BF16 and plain E4M3 unverified. FP16 unsupported. MXFP8, MXFP4 and NVFP4 selected (block ID, score) pairs matched bitwise on tested graph replay. |
| `qsa_forward`, `qsa_indexed_forward` | fprop | BF16, FP16 | Replay only | SM100: Replay only, SM103: Unverified | Unverified |
| `qsa_backward`, `qsa_indexed_backward` | bprop | BF16, FP16 | Replay only | SM100: Replay only, SM103: Unverified | Unverified |
| `qsa_indexed_forward`, `qsa_indexed_backward` with K/V longer than Q | fprop, bprop | BF16, FP16 | Replay only | SM100: Replay only, SM103: Unverified | Unsupported |
| `deco_attention_forward` (experimental) | fprop | NVFP4 Q'/K' (E4M3 scale per 16), E4M3 V, BF16 O; `deco_attention_prepare_forward` not covered | Unsupported | Supported on SM100 and SM103 for the tested configurations ([DeCo attention forward](../../test/python/determinism_goldens/README.md#deco-attention-forward-2026-12-09-pt)) | Unsupported |
| `CSA.csa_compressor_forward_wrapper` | fprop | BF16 output; FP32 APE | Unverified | Replay only | Unverified |
| `CSA.csa_compressor_backward_wrapper` (`deterministic=True`) | bprop | BF16 dKV/dScore; FP32 dAPE | Unverified | Supported | Unverified |
| `CSA.csa_compressor_backward_wrapper` (default atomic dAPE) | bprop | BF16 dKV/dScore; FP32 dAPE | Not guaranteed | Not guaranteed | Not guaranteed |
| `DSA.sparse_attention_backward_wrapper(return_cli_target=True)` teacher output | bprop auxiliary | FP32 target; FP16/BF16 inputs | Unverified (tests added) | Unsupported | Unsupported |
| `DSA.sparse_attention_forward_wrapper` H64, H96 and H128 | fprop | FP16, BF16 | Unverified | Supported | Supported |
| `DSA.sparse_attention_backward_wrapper` | bprop | FP16 dKV | Unverified | Replay only | Supported except H96 D576 (Replay only) |
| `DSA.sparse_attention_backward_wrapper` | bprop | BF16 dKV | Replay only (tested configurations below) | Replay only | Replay only |
| `DSA.sparse_attention_backward_wrapper` | bprop | FP16/BF16 inputs, FP32 dKV | Replay only (`records` and `shards`, H64 BF16 D512 and FP16 D576) | SM100: Replay only; SM103: Unverified | Unverified |
| `DSA.indexer_forward_wrapper` | fprop | BF16 Q/K; BF16 or FP32 weights | Unverified | Supported | Supported |
| `DSA.indexer_forward_wrapper` | fprop | MXFP8 E4M3 Q/K; E8M0 scales; BF16 weights | Unsupported | Supported | Supported |
| `DSA.indexer_forward_wrapper` | fprop | NVFP4 packed E2M1 Q/K; E4M3 scales; BF16 weights | Unsupported | Supported | Supported |
| `DSA.indexer_forward_wrapper` | fprop | FP8 E4M3 Q/K; FP32 token/head scales; BF16 weights | Supported | Unsupported | Unsupported |
| `DSA.indexer_top_k_wrapper` with `starts`, `num_cols > top_k` and `deterministic=True` | fprop | FP32, FP16, BF16 | Supported | Supported | Unverified |
| `DSA.IndexerTopK` / `DSA.indexer_top_k_wrapper` (zero workspace, `num_cols <= top_k`, `deterministic=True`, with or without `starts`) | fprop | FP32, FP16, BF16 | Unverified | Supported on SM100 and SM103 with cu13 DSL | Unverified |
| `DSA.IndexerTopK` / `DSA.indexer_top_k_wrapper` (`deterministic=True`, `tie_break=0/1/2`, single-CTA fast-path selector) | fprop | FP32, FP16, BF16 | Unverified | SM103 (cu13 DSL): Supported (tested FP32/FP16/BF16 configurations); SM100, SM120, SM121, and cu12 DSL flavor unverified | Unverified |
| `cudnn.ops.dsa.selection_cp_forward` (`deterministic=True`) | fprop | BF16 Q/K, BF16 or FP32 weights | Unverified | SM103: byte-identical document-local ID/score pairs after sorting by ID for the tested zigzag CP1/CP4 cases. Slot order is unspecified. SM100 unverified. [Coverage](../../test/python/determinism_goldens/README.md#packed-csa-context-parallel-selection) | Unverified |
| `DSA.indexer_forward_top_k_wrapper` (`deterministic=True`) | fprop | BF16 Q/K; BF16 or FP32 weights | Supported | Supported (cc 10.0 verified; cc 10.3 unverified) | Unverified |
| `DSA.indexer_forward_top_k_wrapper` (`deterministic=True`) | fprop | FP8 E4M3 Q/K; FP32 token/head scales; BF16 weights | Supported | Unsupported | Unsupported |
| `DSA.prepare_indexer_forward_top_k` / `IndexerForwardTopKPlan.execute` (`deterministic=True`) | fprop | BF16 Q/K; BF16 or FP32 weights | Supported | Unsupported | Unsupported |
| `DSA.prepare_indexer_forward_top_k` / `IndexerForwardTopKPlan.execute` (`deterministic=True`) | fprop | FP8 E4M3 Q/K; FP32 token/head scales; BF16 weights | Supported | Unsupported | Unsupported |
| `DSA.indexer_backward_wrapper` | bprop | BF16 Q/K/weights; BF16 dK | Replay only (H32); H64 unverified | Supported | Supported |
| `DSA.indexer_backward_wrapper` | bprop | BF16 Q/K/weights; FP32 dK | Replay only (H32); H64 unverified | Replay only | Replay only |
| `cudnn.ops.dsa.indexer_backward_jax(clip_log=False)` | bprop | BF16 Q/K/weights; FP32 dK | Unverified | Small-case replay verified; general replay and batch invariance unverified | Unverified |
| `indexer_backward_jax` (packed THD) | bprop | BF16 Q/K/weights and dQ/dWeights; FP32 dK | Unsupported | Small-case dQ/dWeights byte replay verified; general replay/batch invariance unverified; atomic dK has no bitwise guarantee | Unsupported |
| `DSA.dense_indexer_backward_wrapper` | bprop | BF16 Q/K/weights; BF16 or FP32 dK | Unverified | Not guaranteed | Not guaranteed |
| `block_sparse_attention_forward` (blk64, `sparse_block_size=64`) | fprop | BF16 | Supported | Supported (cc 10.3 verified; cc 10.0 unverified) | Unverified |
| `block_sparse_attention_forward` (blk64, `sparse_block_size=64`) | fprop | FP16 | Supported | Unsupported (the SM100/SM103 blk64 forward serves BF16 only) | Unverified |
| `block_sparse_attention_backward` (blk64, `sparse_block_size=64`; the default route and, on SM90, the `metadata=` route of `block_sparse_attention_backward_metadata`) | bprop | BF16 | Not guaranteed | Not guaranteed (cc 10.3 measured; cc 10.0 unverified; the prepared route is SM90-only) | Unverified |
| `pygraph.custom_reduction` with `reduction_modifiers.argmax/argmin` (Torch finite-value rule; index output) | fprop | FP16, BF16, FP32 values; INT32 indices | Unverified | Supported (SM100, tested configurations); SM103 unverified | Unverified |
| `pygraph.custom_reduction` with a direct FLOAT ADD body (sum output) | fprop | FP32 | Unverified | Supported (SM100, tested configurations); SM103 unverified | Unverified |
| `pygraph.sdpa`, FROST SM90 paged MLA decode (D576/V512, page 64, fixed packing and split count; V separate or aliasing K) | fprop | matching FP16/BF16 Q/K/V/O, FP32 Stats | Supported (tested H100 configurations) | Unsupported for this owner | Unsupported for this owner |
| FROST SM90 three-WG D512 dense-Q split forward (standalone and fixed-body qualification; fixed split count and packing) | fprop | matching FP16/BF16 Q/K/V/O | Supported (tested configurations) | Unsupported for this owner | Unsupported for this owner |
| FROST SM90 three-WG THD-Q paged forward (D64/D128/D256; standalone qualification, fixed split count and packing) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Supported (tested configurations) | Unsupported for this owner | Unsupported for this owner |
| `pygraph.sdpa`, FROST SM90 three-WG paged forward with FP8 K/V outside the batch-invariant class (engine 20540; D64/D128, dense or THD Q; fixed split count and packing) | fprop | FP16/BF16 Q/O over E4M3/E5M2 K/V, per-tensor `descale_k` / `descale_v`; FP32 Stats | Supported (tested H100 NVL configurations; [coverage](../../test/python/determinism_goldens/README.md#sm90-paged-forward-with-fp8-kv-under-fp16--bf16-q-2026-12-23-pt)) | Unsupported for this owner | Unsupported for this owner |
| FROST native D128/D256 dense-Q forward on the D512 body (64 x 64 tile; standalone qualification, fixed split count and packing) | fprop | matching FP16/BF16 Q/K/V/O | Supported (tested configurations) | Unverified | Unverified |
| FROST SM90 dense D192/V128 forward with `score_max` (20540) | fprop only | matching FP16/BF16 Q/K/V/O and FP32 maximum | Replay and batch invariance for tested inputs. | Unsupported for this owner | Unsupported for this owner |
| FROST SM90 three-WG THD forward with `score_max` / `score_sum_exp` outputs (engine 20540, nonpaged, unsplit, unpacked) | fprop only | matching FP16/BF16 Q/K/V/O and FP32 row outputs | Replay and batch invariance at D512. D192/V128 covers replay with independent offsets and NATURAL/LPT parity for tested score outputs. | Unsupported for this owner | Unsupported for this owner |
| `pygraph.sdpa`, SM90 nonpaged THD multi-Q forward with `score_max` and `score_sum_exp` (20541, D64, D128, D192/V128 and D256) | fprop only | matching FP16/BF16 Q/K/V/O and FP32 Stats and scores | Replay and batch invariance supported for tested causal configurations, including D192/V128 with 128 keys per tile | Unsupported for this owner | Unsupported for this owner |
| FROST SM90 D512 body with additive bias (engine 20540; dense, unsplit, unpacked; 64 x 64 tile) | fprop | matching FP16/BF16 Q/K/V/O; bias in FP32 or the Q/K/V dtype; FP32 Stats | Supported (tested D128 and D256 configurations; D512 unverified) | Unsupported for this owner | Unsupported for this owner |
| FROST SM107 D256 swap-AB decode, 64-column tile (fixed packing and split count) | fprop only | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this tile | Unsupported for this tile | Unverified after output-store register fix; replay and batch checks added |
| FROST SM107 D64/D128 swap-AB decode (engine 20588; dense queries; dense or paged K/V; fixed packing and split count) | fprop only | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this owner | Unsupported for this owner | Supported (tested configurations, 208 SMs; no golden: [report](../../test/python/determinism_goldens/README.md#sm107-d64d128-swap-ab-decode-engine-20588-2026-12-26-pt)) |
| FROST SM107 D192/V128 half single-token decode on the D256 swap-AB tile (dense queries; dense or paged K/V; fixed packing and split count) | fprop only | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this tile | Unsupported for this tile | Supported (tested configurations, 208 SMs; no golden: [report](../../test/python/determinism_goldens/README.md#sm107-d192v128-half-decode-on-the-d256-swap-ab-tile-2026-12-26-pt)) |
| FROST SM100 / SM103 D192/V128 half paged MTP on the D256 swap-AB tile (dense queries, 2 <= S_Q <= 8, or S_Q = 1 from B x H_KV x S_KV = 131072; MHA or a GQA group of 2-32 dividing 128; at most 64 packed query rows; fixed packing and split count) | fprop only | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this tile | SM100: Supported (tested configurations; no golden: [report](../../test/python/determinism_goldens/README.md#sm100--sm103-d192v128-half-paged-mtp-on-the-d256-swap-ab-tile-2026-12-26-pt)); SM103 unverified | Unsupported for this tile (multi-token D192/V128 stays on the multi-Q bodies) |
| `pygraph.sdpa`, FROST SM90 native D64 owner (dense, unpadded, unsplit, unpacked; fixed scheduler; O and FP32 Stats) | fprop | matching FP16/BF16 Q/K/V/O | Supported (tested noncausal and top-left causal configurations) | Unsupported for this owner | Unsupported for this owner |
| FROST SM90 dedicated D128 owner (exact dense D128, 128 x 128 tile; unpadded, unsplit, unpacked, no sink or window) | fprop | matching FP16/BF16 Q/K/V/O | Supported (tested configurations) | Unsupported | Unsupported |
| FROST SM90 dedicated D128 owner with additive bias (engine 20541; exact dense D128, 128 x 128 tile; unsplit, unpacked) | fprop | matching FP16/BF16 Q/K/V/O; bias in the Q/K/V dtype; FP32 Stats | Supported (tested noncausal and top-left causal configurations) | Unsupported for this owner | Unsupported for this owner |
| FROST SM90 dedicated D192/V128 owner (engine 20579; exact dense (192,128), 128 x 96 tile; unpacked, no bias; at a fixed `SPLIT_KV`) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Supported (tested noncausal and top-left causal, GQA 4, with and without per-request Q/KV lengths, unsplit and `SPLIT_KV=3`) | Unsupported for this owner | Unsupported for this owner |
| FROST SM90 multi-Q owner at exact D192 and D256 (engine 20541 with `TILE_M=128`; dense, 128 x 64 tile; unsplit, unpacked, no bias) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Supported (tested noncausal and top-left causal, GQA 4, with and without per-request Q/KV lengths) | Unsupported for this owner | Unsupported for this owner |
| FROST SM100/SM103 D128 multi-Q, D192/V128 multi-Q and D256 lookahead with additive bias and/or boolean per-key KV mask (engines 20535, 20531, 20519; dense, unsplit, unpacked) | fprop | matching FP16/BF16 Q/K/V/O; bias in the Q/K/V dtype or FP32; FP32 Stats | Unsupported for these owners | SM100: Supported (tested unmasked and top-left causal configurations; FP32 bias tested in BF16); SM103 unverified | Unsupported for these owners |
| FROST SM100/SM103 D128 multi-Q packing an odd GQA group whole (engine 20535 with `PACK_GQA=1`, G 3, 5, 7, ...; nonpaged, unsplit THD, natural and LPT schedulers) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this owner | SM100: Supported (tested ragged THD with empty and one-token sequences); SM103 unverified | Unsupported for this owner |
| FROST SM100/SM103 D128 multi-Q with a device-resident FP32 `attn_scale` (engine 20535; nonpaged THD, `PACK_GQA=1`) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this owner | SM100: Supported (tested a negative and a zero scale, ragged THD with empty and one-token sequences); SM103 unverified | Unsupported for this owner |
| FROST SM100/SM103 D128 single-Q with a device-resident FP32 `attn_scale` (engine 20532 at D128; paged THD, `PACK_GQA=1`, the first ranked `SPLIT_KV` > 1 plan) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this owner | SM100: Supported (tested a negative scale at decode and a zero scale at four-token MTP, pages of 16 and 64); SM103 unverified | Unsupported for this owner |
| FROST SM100/SM103 D256 lookahead with a device-resident FP32 `attn_scale` (engine 20519 at D256; paged THD, the first ranked `SPLIT_KV` > 1 plan, else the first plan) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this owner | SM100: Supported (tested a zero scale at four-token MTP and a negative scale at ragged prefill, pages of 16 and 64); SM103 unverified | Unsupported for this owner |
| FROST SM90 three-warpgroup with a device-resident FP32 `attn_scale` (engine 20540 at D64 and D128; paged THD, the first ranked `SPLIT_KV` > 1 plan, else the first plan) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | H100: Supported (tested a negative scale at D128 decode and a zero scale at D64 prefill, pages of 16); other Hopper parts unverified | Unsupported for this owner | Unsupported for this owner |
| FROST SM107 D128 multi-Q and shared single-Q with a device-resident FP32 `attn_scale` (engines 20559 and 20569 at D128; paged THD, the first ranked `SPLIT_KV` > 1 plan, else the first plan) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this owner | Unsupported for this owner | Supported (tested a negative scale at four-token MTP on both rows and a zero scale at multi-Q ragged prefill) |
| FROST SM107 D256 lookahead with a device-resident FP32 `attn_scale` (engine 20557 at D256; nonpaged ragged THD causal prefill, the row's ranked plan) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this owner | Unsupported for this owner | Supported (tested a negative and a zero scale) |
| FROST SM107 shared D256 lookahead with a device-resident FP32 `attn_scale` (engine 20570 at D256; paged THD, the first ranked `SPLIT_KV` > 1 plan, else the first plan) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this owner | Unsupported for this owner | Supported (tested a negative scale at four-token MTP and a zero scale at ragged prefill, pages of 64 and 16) |
| FROST SM100/SM103 paged THD packing a GQA group the 128-row tile does not divide whole (engine 20532 at D64 / D128 with `SPLIT_KV` > 1, engine 20535 at D128 unsplit, engine 20519 at D256; `PACK_GQA=1`, G 3, 5, 6, 7 tested) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for these owners | SM100: Supported (tested ragged paged THD with empty and one-token sequences, a window, fixed split counts 1-9); SM103 unverified | Unsupported for these owners |
| FROST grid / lean-walk split-combine component (fixed reducer form and split count) | fprop combine only | FP32 partial O/LSE, FP16/BF16 O | Unverified | Supported (tested configurations) | Supported (tested configurations) |
| FROST dedicated D192/V128 two-CTA packed, dense-Q paged forward (fixed split, standalone) | fprop | matching FP16/BF16 Q/K/V/O, FP32 Stats | Unverified | Unverified | Supported (tested configurations) |
| FROST native D576/V512 dense-Q paged forward (standalone qualification) | fprop | matching FP16/BF16 Q/K/V/O | Unsupported | Unverified | Supported (tested configurations) |
| FROST native D512 dense-Q paged forward (standalone qualification) | fprop | matching FP16/BF16 Q/K/V/O | Unsupported | Unverified | Supported (tested configurations) |
| FROST SM107 THD-Q paged forward: D512 2x2 and the shared lookahead at D256 envelopes (unsplit, unpacked) | fprop | matching FP16/BF16 Q/K/V/O | Unsupported | Unsupported for these owners | Supported (tested configurations) |
| FROST native D512 dense-Q mixed-KV forward (CGA2, dense/paged KV) | fprop | FP16/BF16 Q/O, E4M3/E5M2 KV | Unsupported | Unsupported | Supported (tested configurations) |
| FROST native D256 dense-Q mixed-KV forward (CGA2, unpacked, dense/paged KV) | fprop | FP16/BF16 Q/O, E4M3/E5M2 KV | Unsupported | SM100: Supported for the tested lookahead-pair configuration (BF16 over E4M3, split 1); SM103 unverified | Supported (tested configurations) |
| FROST native D64 dense/THD paged forward (standalone qualification; fixed split count and packing) | fprop | FP16/BF16 Q/O; matching half or E4M3/E5M2 KV | Unsupported | SM100: Supported for the tested multi-Q FP8 K/V configurations (BF16 over E4M3 at CGA1, FP16 over E5M2 at CGA2; split 1); matching half and SM103 unverified | Supported (tested configurations, including matching-half THD splits) |
| FROST native D128 dense-Q paged forward (standalone qualification, including PackGQA groups that do not divide the 128-row tile) | fprop | FP16/BF16 Q/O; matching half or E4M3/E5M2 KV | Unsupported | SM100: Supported for the tested multi-Q CGA2 configurations (BF16, E4M3 and E5M2 K/V; split 1 and 3); SM103 unverified | Supported (tested configurations) |
| FROST shared single-Q dense-Q paged forward on SM107 (D64/D128, CGA1, N128; fixed packing and split count) | fprop | FP16/BF16 Q/O; matching half KV, or E4M3 KV at D128 | Unverified by this suite | Unverified by this suite | Supported (tested configurations) |
| FROST D128 paged forward with at most eight live query rows per packed unit (fixed split count and packing) | fprop | matching FP16/BF16 Q/K/V/O | Unsupported for this lowering | Supported (tested configurations) | Unsupported for this lowering |
| FROST SM100 D128 single-Q paged decode packing a whole GQA group that does not divide the 128-row tile (fixed split count and packing; a windowed launch below one wave compiles the divisor form) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this lowering | Supported (SM100, tested configurations, including batches across the one-wave boundary); SM103 unverified | Unverified for this lowering |
| FROST SM100 D256 swap-AB paged decode with 2 to 16 KV chunks, reduced by the separate pass or inside the launch (`CLUSTER_K_REDUCE=1`; fixed packing and split count) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this engine | Supported (SM100, tested configurations); SM103 unverified, and `CLUSTER_K_REDUCE=1` is declined there | Unsupported for this engine |
| FROST SM100 D512 paged decode on the swap-AB tile (at most 16 packed query rows, pages of at least 8 keys; fixed packing and split count) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this lowering | SM100: Supported (tested configurations; no golden for the B200 runtime, see the [report](../../test/python/determinism_goldens/README.md#sm100-d512-paged-decode-on-the-swap-ab-tile-2026-12-23-pt)); SM103 not routed | Unsupported for this lowering |
| FROST SM100 D128 single-Q paged decode with 2 to 8 KV chunks reduced inside the launch (`CLUSTER_K_REDUCE=1`, graph API; fixed packing and split count) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this engine | Supported (SM100 148 and 152 SMs; SM103 148 and 152 SMs; tested configurations); other SM counts unverified | Unsupported for this engine |
| FROST SM100 D128 half swap-AB paged decode with 2 to 16 KV chunks reduced inside the launch (`CLUSTER_K_REDUCE=1`, default on 148- and 152-SM SM100 parts and 152-SM SM103 parts within a unit bound, else an explicit knob record; fixed packing and split count) | fprop | matching FP16/BF16 Q/K/V/O; FP32 Stats | Unsupported for this engine | Supported (SM100 148 SMs; SM103 152 SMs; tested configurations); other SM counts unverified | Unsupported for this engine |
| FROST SM100 / SM103 / SM107 D128 and D256 per-tensor FP8 swap-AB paged decode with 2 to 16 KV chunks reduced inside the launch (`CLUSTER_K_REDUCE=1`; default for packed plans: the D128 flavor's 16- and 32-column units within a unit bound on 148-, 152- and 212-SM parts, the 64-row body and the D256 flavor up to one wave of their clusters on any part; else an explicit knob record; fixed packing and split count) | fprop | E4M3 or E5M2 Q/K/V; FP16/BF16 O; FP32 Stats; no Amax | Unsupported for this engine | Supported (SM100 68 and 152 SMs, the 64-row body and the D256 flavor on 152 SMs; SM103 152 SMs; tested configurations); other SM counts unverified | Supported (SM107 212 SMs, tested configurations); other SM counts unverified |
| `pygraph.sdpa_fp8`, FROST SM90 forward (`sdpa_fwd_sm90_d128_fp8`, D64, D128 and D256; KV tile 64 or 128 at D256; THD, per-sequence lengths and dense-Q paged K/V at D128) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or FP8 O | Supported (tested configurations: replay of O, Stats and Amax_O bytes, including D64 and D256 replays over 4173 keys at every D256 KV tile, paged replays at pages of 8 to 512 tokens, and batch invariance at D256) | Unsupported for this engine | Unsupported for this engine |
| `pygraph.sdpa_fp8`, FROST SM90 decode body (`sdpa_fwd_sm90_decode_fp8`, engine 20587; D128, at most 128 query rows per KV head, dense or paged K/V) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or FP8 O | Supported (tested H100 NVL configurations: replay of O, Stats and Amax_O bytes unsplit and split, and batch invariance at a fixed split count, dense and paged, a sliding window on the causal diagonal and the two-consumer body at 32 or more rows per CTA included; [coverage](../../test/python/determinism_goldens/README.md#sm90-fp8-decode-body-engine-20587-2026-12-23-pt)) | Unsupported for this engine | Unsupported for this engine |
| `pygraph.sdpa_fp8`, FROST D512 paged KV with dense Q | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or FP8 O | Unsupported | Supported (SM100, tested configurations); SM103 unverified | Supported (tested configurations) |
| `pygraph.sdpa_fp8`, FROST D128 paged decode with at most eight live query rows per packed unit, or sixteen of any group on SM100, SM103 and SM107 (cc 10.0, 10.3, 10.7) (fixed packing and split count) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or FP8 O | Unsupported for this lowering | SM100: Supported (tested configurations; sixteen-column units: [report](../../test/python/determinism_goldens/README.md#sm100-paged-d128-fp8-swap-ab-with-sixteen-live-columns-2026-12-09-pt)); SM103: Supported (tested configurations; sixteen-column units: [report](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d128-fp8-swap-ab-past-sixteen-rows-2026-12-21-pt)) | Supported (tested configurations; sixteen-column units: [report](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d128-fp8-swap-ab-past-sixteen-rows-2026-12-21-pt)) |
| `pygraph.sdpa_fp8`, FROST SM100 / SM103 / SM107 (cc 10.0, 10.3, 10.7) D256 paged swap-AB decode (G <= 16, at most 32 packed rows; the tile follows the packed row count, `d256_tile`; fixed packing and split count) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or FP8 O | Unsupported for this lowering | Supported on SM100 and SM103 (152 SMs; tested configurations, including the one- and two-CTA-per-SM builds and both reduction forms; no golden; [report](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d256-fp8-swap-ab-decode-2026-12-29-pt)) | Supported (212 SMs; tested configurations, as SM100; no golden; [report](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d256-fp8-swap-ab-decode-2026-12-29-pt)) |
| `pygraph.sdpa_fp8`, FROST SM100 / SM103 / SM107 (cc 10.0, 10.3, 10.7) D128 paged swap-AB decode past sixteen packed rows (G <= 16; the tile follows the packed row count, `d128_tile`; fixed packing and split count) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or FP8 O | Unsupported for this lowering | Supported on SM100 and SM103 (tested configurations, including the 32-column unit's one- and two-CTA-per-SM builds; [report](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d128-fp8-swap-ab-past-sixteen-rows-2026-12-21-pt)) | Supported (tested configurations, including the 32-column unit's one- and two-CTA-per-SM builds; [report](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d128-fp8-swap-ab-past-sixteen-rows-2026-12-21-pt)) |
| `pygraph.sdpa_fp8`, FROST D64 paged swap-AB decode (default when S_Q * G <= 8 on SM100 and SM103, and up to 32 rows on SM100 when G divides 8; at most four eight-column token units, or one unit of 16 or 32 columns on SM100; fixed packing and split count) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or FP8 O | Unsupported for this lowering | Supported (tested configurations, SM100 and SM103; no golden for the B200 / B300 runtimes, see the [report](../../test/python/determinism_goldens/README.md#sm100--sm103-paged-d64-fp8-swap-ab-decode-route-2026-12-01)) | Unsupported for this lowering |
| `pygraph.sdpa_fp8`, FROST D64/D128 paged KV with dense Q (fixed CTA width, packing and split count) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or matching FP8 O | Unsupported | Supported (tested configurations) | Unverified by this suite |
| `pygraph.sdpa_fp8`, FROST D64/D128/D192xD128/D256 paged KV with dense Q on SM107 (engines 20563/20561/20562) and SM120 (FP8 general tile, 20542; THD Q too, unsplit and unpacked); fixed packing and split count | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or matching FP8 O | Unsupported | Supported (SM100, the same portable cases) | Supported (tested configurations); SM120: Supported (tested configurations, RTX PRO 6000) |
| `pygraph.sdpa_fp8_backward`, packed THD on the FROST FP8 pair (`sdpa_bwd_sm100_d128_fp8_pair`; D64/D128, MHA/GQA, causal, unmasked or D64 causal window) | bprop | E4M3 Q/K/V/O/dO, FP32 tensor scales and Stats; BF16/FP16 dQ/dK/dV, E4M3 at D128; FP32 amax | Unsupported | SM100 and SM103: Supported with `use_deterministic_algorithm` (tested configurations, [packed FP8 pair backward](../../test/python/determinism_goldens/README.md#sm100-packed-thd-fp8-pair-backward-2026-12-02-pt)) | Supported for unwindowed D128 (tested configurations; D64 / windowed THD not served) |
| `pygraph.sdpa_fp8_backward` / `sdpa_mxfp8_backward`, `use_deterministic_algorithm` (backend FP8 backward, STAGES 2 config only; tested at D128 GQA causal) | bprop | E4M3 Q/K/V/O/dO with FP32 tensor scales or E8M0 block scales; E4M3 (FP8) or BF16 (MXFP8) dQ/dK/dV | Unsupported (declines: only the atomic dQ path exists) | Supported (tested configurations, SM100 and SM103, cuDNN 9.30; [record](../../test/python/determinism_goldens/README.md#backend-fp8-backward-under-use_deterministic_algorithm--2026-12-17-pt)) | Supported (tested configurations, cuDNN 9.29) |
| `pygraph.sdpa_fp8_backward` with a custom dropout mask, `use_deterministic_algorithm` (backend FP8 backward) | bprop | E4M3 Q/K/V/O/dO; FP32 tensor scales, Stats, mask and dropout scales; E4M3 dQ/dK/dV; FP32 amax | Unsupported (custom-mask dropout declines) | Unsupported (declines: the deterministic config does not build with a custom mask on cuDNN 9.29 / 9.30, and the other configs carry no determinism guarantee) | Unsupported (declines) |
| `pygraph.sdpa_fp8`, FROST D128 nonpaged THD with independent physical origins (CGA2, split1, unpacked) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; BF16 O | Unsupported | Supported (SM100, tested configurations); SM103 execution unverified | Supported (tested configurations) |
| `pygraph.sdpa_fp8`, FROST native D128 dense single-CTA splits (fixed split count and packing) | fprop | E4M3 to BF16; E5M2 to FP16; FP32 tensor scales | Unsupported | Unverified by this suite | Supported (tested configurations) |
| `pygraph.sdpa_fp8`, FROST D64/D128 dense-Q swap-AB decode (at most eight live query rows per packed unit; fixed packing and split count; default for D64 on SM100 and for D64/D128 on SM107; on SM107 also paged K/V at D128 with the GQA group packed, up to eight packed rows; more rows take the paged D128 tiles above) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; FP16/BF16 or FP8 O | Unsupported for this lowering | Supported (tested configurations); SM103 D64 unverified; D64 has no golden | Supported (tested configurations); D64 and paged D128 have no golden |
| `pygraph.sdpa` / `sdpa_fp8`, FROST D512 nonpaged THD with independent physical origins (unsplit, unpacked) | fprop | FP16/BF16; E4M3/E5M2 with FP32 tensor scales and BF16 O | Unverified by this suite | Supported (SM100, tested configurations); full SM103 suite unverified | Supported (tested configurations) |
| `pygraph.sdpa_fp8`, FROST native D192/V128 and D256 nonpaged THD with independent physical origins (unsplit, unpacked) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; BF16 O | Unsupported | Supported (SM100, tested configurations); SM103 execution unverified | Supported (tested configurations) |
| Standalone `SdpaFwdDslSm100`, FROST SM107 D256 per-tensor FP8 two-warpgroup body (explicit `cga=2`, `softmax_precision=HALF`; dense or masked: causal, bottom-right, window, per-batch lengths, sink; unsplit, unpacked, ungated) | fprop | E4M3/E5M2 Q/K/V, FP32 tensor scales; BF16 O; FP32 Stats | Unsupported for this body | Unsupported for this body | Supported (tested configurations: fixed-input replay under concurrent work, batch isolation (alone, reordered, changed neighbors), fp64 reference, warm stress of the refilled shared-memory slots) |
| `pygraph.sdpa_mxfp8`, explicit SM100 D64/D128, D192/V128 and D256 implementation records | fprop | E4M3/E5M2 Q/K/V, E8M0 block scales; BF16 or FP8 O | Unsupported for these engines | Unverified for general batch invariance; fixed-plan replay verified on SM100 and SM103 in the tested configurations | Unsupported for these engines |
| `pygraph.sdpa_mxfp8`, FROST SM107 D64 (engine 20565's D64 flavor; dense, unsplit, unpacked, two CTAs) | fprop | E4M3/E5M2 Q/K/V, E8M0 block scales; BF16 O; FP32 Stats | Unsupported | Unsupported for this engine | Supported (tested configurations: top-left window 128, MHA, plan rebuilds with fresh buffers and batch isolation (alone, reordered, duplicated, changed neighbors), with a float reference); concurrent-load replay and warm stress unverified |
| `pygraph.sdpa_mxfp8`, FROST D128/D512 nonpaged THD with independent physical origins (unsplit, unpacked) | fprop | E4M3/E5M2 Q/K/V, E8M0 block scales; BF16 O | Unsupported | Supported (SM100, tested configurations); SM103 execution unverified | Unverified |
| `pygraph.sdpa_mxfp8`, FROST D256 nonpaged THD with independent physical origins (CGA1, unsplit, unpacked) | fprop | E4M3/E5M2 Q/K/V, E8M0 block scales; BF16 O | Unsupported | Supported (SM100, tested configurations); SM103 execution unverified | Supported (tested configurations) |
| `pygraph.sdpa` / standalone FROST D256 paged THD (CGA2, fixed PackGQA and split count, independent physical origins) | fprop | matching FP16/BF16 Q/K/V/O | Unsupported | Supported (SM100, tested configurations); SM103 execution unverified | Unsupported for this combined path |
| `pygraph.sdpa`, FROST D256 nonpaged THD split with independent physical origins (CGA2, unpacked, fixed splits 2/5, B=1/4) | fprop | matching FP16/BF16 Q/K/V/O | Unsupported for this lowering | Supported (tested configurations on both SM100 and SM103) | Supported (tested configurations) |
| `pygraph.sdpa`, FROST single-sequence THD setup (dense D128 or paged D64/D128, unsplit) | fprop | matching FP16/BF16 Q/K/V/O | Unverified | Supported (SM100, tested configurations); SM103 execution unverified | See native single-sequence limits below |
| `pygraph.sdpa`, FROST D64/D128 split THD setup (CGA1, fixed packing; fixed split count, or on SM100/SM103 paged D128 with `SPLIT_KV_RUNTIME` a count the kernel chooses from the step's live lengths, so the same request can round differently in a different batch while identical inputs repeat) | fprop | matching FP16/BF16 Q/K/V/O | Unverified | Supported (SM100, tested configurations); SM103 execution unverified | Unverified by this suite |
| `pygraph.sdpa` / standalone FROST D64 packed THD prefill (CGA1/2, N128, unsplit, independent origins) | fprop | matching FP16/BF16 Q/K/V/O | Unsupported | Supported (tested configurations) | Unverified by this suite |
| `pygraph.sdpa_backward`, explicit FROST SM100 D512 role-split and 2x2 owners (batch <= 65535; each GEMM head chunk respects the same batch/head product limit) | bprop | matching FP16/BF16 inputs and gradients | Unsupported for these engines | Unverified for general batch invariance; fixed-plan repeatability verified on SM100 in tested configurations; SM103 unverified | Unsupported for these engines |

| `pygraph.sdpa_backward`, explicit FROST SM100 D512 role-split and 2x2 owners | bprop | matching FP16/BF16 inputs and gradients | Unsupported for these engines | Unverified for general batch invariance; fixed-plan repeatability verified on SM100 in tested configurations; SM103 unverified | Unsupported for these engines |
| `pygraph.sdpa_backward`, fixed D256 and D192/V128 half implementations (20607, 20610, 20632, 20633), within final GEMM chunk-grid bounds | bprop | matching FP16/BF16 inputs and gradients | Unsupported for these engines | SM100: repeatability and batch isolation verified at causal S=257, MHA/GQA; general batch invariance and SM103 unverified | Supported with `use_deterministic_algorithm` on dense graphs (20632, 20633; a deterministic THD graph is declined) and on 20610; repeatability and batch isolation verified at causal S=257, MHA/GQA; 20632 THD graphs read every port's bound ragged offsets (padded layouts included): a sequence's gradient bytes are unchanged when its origins move or a neighbor's dO changes, and rebinding new origins replays under CUDA Graphs (tested configurations); general batch invariance unverified |
| `pygraph.sdpa_backward`, fixed D256-geometry implementations 20607 (SM100/103) and 20638 (SM107) on head pairs below their native geometries and with a dense additive bias | bprop | matching FP16/BF16 inputs and gradients; bias in the input dtype or FP32 | Unsupported for these engines | SM100 (20607): repeatability and batch isolation verified at causal S=257 for D96 GQA, D200/V192 MHA and D64/V128 MHA without bias, D256 GQA with a per-cell bias and D160 MHA with a per-key FP32 bias; general batch invariance, packed THD envelope pairs and SM103 unverified | 20638: repeatability and batch isolation verified at causal S=257 for D96 GQA and D64/V128 MHA without bias, D128 GQA with a per-cell bias and D160 MHA with a per-key FP32 bias; general batch invariance and packed THD envelope pairs unverified |
| `pygraph.sdpa_backward` with bias and dBias, FROST two-subgroup row (`sdpa_bwd_sm100_f16_two_subgroup`, 20640; dense, both widths up to 256, contiguous `(1\|B, H_Q, S_q, S_kv)` bias) | bprop | matching FP16/BF16 inputs and gradients; bias and dBias in the input dtype or FP32 | Unsupported for this engine | SM100: Supported with `use_deterministic_algorithm` for a per-batch bias (tested on a cc 10.0 DRIVE part, B200 unverified: D64 causal and D128 GQA at S=257: repeatability, a sequence alone, reordered and duplicated batches and a changed neighbour); a broadcast bias repeats at B = 1 and is declined in deterministic mode at B > 1; SM103 unverified | Unverified |
| `pygraph.sdpa_backward`, FROST D64/D128 deterministic pair (`sdpa_bwd_sm100_d128_pair`, 20629; dense compact BSHD, MHA/GQA/MQA) | bprop | matching FP16/BF16 inputs and gradients; FP32 Stats | Unsupported | Supported with `use_deterministic_algorithm`; also a ranked candidate, with the same bytes, for the same graphs when they do not request determinism (D64, FP16 and windowed GQA/MQA included); repeatability and batch isolation verified at causal S=257, MHA/GQA, on SM100 and SM103, and at a fixed causal query-head split (MQA 8/1, S 1024 / 1153) on SM100; the dK / dV split (by query range unmasked, by query-head group causal or windowed) follows the device, batch and lengths, so general batch invariance is unverified | Same contract as SM100/103; deterministic request: repeatability and batch isolation verified at causal S=257, MHA/GQA; general batch invariance unverified. Ranked candidate without a deterministic request: unverified on SM107 |
| `pygraph.sdpa` with `BATCH_INVARIANT` (O, FP32 Stats) feeding `pygraph.sdpa_backward(use_deterministic_algorithm=True)`, every plan the backward offers; dense BSHD and packed THD, causal, GQA, D64 / D128 / D256 ([pairing](#batch-invariant-forward-with-the-deterministic-backward)) | fprop, bprop | FP16/BF16; FP32 Stats; FP32 dSink | Replay only for dQ/dK/dV: repeatability and batch isolation verified on H200 (packed THD runs on the backend only); with a sink, dSink repeats on the FROST plan (dense) and is Not guaranteed on the backend plans | Replay only for dQ/dK/dV: repeatability and batch isolation verified on B200 and B300; with a sink, dSink repeats on the FROST plans and is Not guaranteed on the backend plans; backend packed THD with a sink needs cuDNN 9.26 or newer | Replay only for dQ/dK/dV at D64 / D128: repeatability and batch isolation verified on GR100 (cuDNN 9.27.0) and on VR NVL72 in CI (cuDNN 9.29); with a sink, dSink repeats on the FROST plans (dense) and is Not guaranteed on backend engines 17 and 7 |
| `pygraph.sdpa_backward` with `sink_token` / `dSink_token` on a FROST row: SM80 / SM89 bodies, 20634, 20607, 20629, 20632, 20633, 20610, 20638, 20621 (THD `D <= 256`) ([dSink](#attention-sinks-in-the-frost-backward)) | bprop | FP16/BF16; FP32 sink and dSink | dSink repeats bitwise on every launch (H100, dense; `sdpa_bwd_sm90` serves dense only); not batch invariant | dSink repeats bitwise on every launch (B200, B300; dense and packed THD); not batch invariant | dSink repeats bitwise on every launch (GR100, dense D128 / D256; the D128 / D256 rows serve no deterministic packed THD; 20638 on cc 10.7, dense and packed THD at D64 / D128); 20610's D192/V128 sink cells, dense and packed THD, are unverified; not batch invariant |
| `pygraph.sdpa_backward`, FROST SM107 D512 fixed implementation (20608) | bprop | matching FP16/BF16 inputs and gradients | Unsupported for this engine | Unsupported for this engine | Repeatability and batch isolation verified for dense causal D384 GQA / D512 MHA and for THD D512 GQA bottom-right causal at independent ragged offsets, in FP16/BF16; general batch invariance unverified; the graph does not advertise deterministic mode |
| `pygraph.sdpa_fp8_backward` / `sdpa_mxfp8_backward`, fixed SM107 implementations (20605, 20606), within full-batch/whole-group GEMM grid bounds | bprop | E4M3 inputs with tensor/block scales; BF16 gradients in these checks | Unsupported for these engines | Unsupported for these engines | Fixed-plan repeatability, record rebuild and changed-input capture verified at causal D256, S=257, MHA/GQA; 20605 and 20606 (block-scaled P-b chain) THD graphs read every port's bound ragged offsets: padded layouts give each sequence the packed run's gradient bytes (and, on 20605, the same amax values), and rebinding new offsets takes effect on a built plan (tested configurations); general batch invariance unverified; deterministic-mode declarations unchanged |
| `pygraph.sdpa_fp8_backward`, FROST D64 / D128 dK/dV + dQ pair (`sdpa_bwd_sm100_d128_fp8_pair`, 20622) | bprop | E4M3 payloads and FP32 tensor scales; E4M3/FP16/BF16 gradients | Unsupported | Supported with `use_deterministic_algorithm` (unwindowed D128, and D64 with or without a sliding window; the row sends every deterministic request to the pair): replay of dQ / dK / dV / amax bytes and batch isolation verified on SM100 and SM103 at causal GQA 2/1, S_q 17, S_kv 33 (D64 with a left window of 9); general batch invariance unverified. Dense unwindowed D64 graphs split each KV head's query heads over up to 16 dK / dV CTAs (knob `SPLIT_K_SLC`) and fold the fp32 partials in a fixed order: every split replays its bytes, and batch isolation at a pinned split 2 is verified at causal GQA 2/1, S_q 17, S_kv 33 on SM100. The default split follows batch x H_kv x S_kv, so its bytes may change with the batch; a graph that requests batch invariance (the BATCH_INVARIANT numerical note) gets the batch-1 split for every batch (no SDPA backward plan serves that note yet), and any caller can pin `SPLIT_K_SLC`. Also a ranked candidate for the same D64 graphs without a deterministic request, with the deterministic bytes (verified on SM100 for D64 E4M3, MQA with FP16 gradients and windowed GQA) | Deterministic request: same contract and checks, verified on SM107. Ranked candidate without a deterministic request: unverified on SM107 |
| `pygraph.sdpa_mxfp8_backward`, FROST MXFP8 kernel pair (`sdpa_bwd_sm100_mxfp8_pair`, 20624; D64, D128, D192/V128) | bprop | E4M3 payloads and E8M0 block scales; FP16/BF16 gradients | Unsupported | Served with `use_deterministic_algorithm` (each kernel owns its output tiles); the deterministic graph passes the reference on SM100 and SM103; byte replay and batch invariance unverified by these tests | Same contract and check on SM107 |
| `pygraph.sdpa_mxfp8_backward`, FROST D256 on SM100/103 (`sdpa_bwd_sm100_d256_mxfp8`, 20625), static or runtime (pass-by-value) `attn_scale` | bprop | E4M3 payloads and E8M0 block scales; FP16/BF16 gradients | Unsupported | Fixed-plan byte replay (eager and CUDA Graph, over stale NaN and finite outputs) verified at D256, S_q=257, S_kv=320, MHA and GQA 2/4/8, causal and unmasked, positive and negative scale; a runtime scale gives the static plan's bytes (SM100 and SM103, [record](../../test/python/determinism_goldens/README.md#sm100sm103-d256-mxfp8-backward-runtime-attn_scale--2026-12-10-pt)); batch invariance unverified | Served by `sdpa_bwd_sm107_mxfp8` (20606, row above); a runtime scale gives the static plan's bytes, dense and THD |
| `pygraph.sdpa_fp8_backward`, FROST D256 chain in per-tensor mode on SM100/103 (`sdpa_bwd_sm100_d256_fp8`, 20641) | bprop | uniform E4M3 or E5M2 payloads, or HYBRID (E4M3 Q/K/V/O, E5M2 dO), with FP32 tensor scales; E4M3/E5M2/FP16/BF16 gradients | Unsupported | Supported with `use_deterministic_algorithm` (each kernel owns its output tiles): byte replay of dQ / dK / dV / amax and batch isolation verified at causal GQA 2/1, S_q 17, S_kv 33 for each payload mix, an unmasked off-tile golden at GQA 4/2, S_q 128, S_kv 200, and warm stress at GQA 8/4, S_q 257, S_kv 385 ([record](../../test/python/determinism_goldens/README.md#sm100sm103-per-tensor-fp8-d256-chain-backward--2026-12-17-pt), [E5M2 and HYBRID](../../test/python/determinism_goldens/README.md#sm100sm103-per-tensor-fp8-d256-chain-backward-with-e5m2-and-hybrid-payloads--2026-12-28-pt)); general batch invariance unverified | Unsupported for this engine |
| `pygraph.sdpa_fp8_backward`, FROST D256 on SM100/103 (20614) | bprop | E4M3/E5M2 payloads and per-tensor scales, E4M3/E5M2/FP16/BF16 gradients | Unsupported | Supported (tested compact BSHD configurations on both GPUs) | Unsupported for this engine at D256 |
| `pygraph.sdpa_fp8_backward`, FROST exact D512 dense pair | bprop | E4M3 payloads and FP32 tensor scales; E4M3/FP16/BF16 gradients | Unsupported | Supported (SM100, tested configurations); SM103 unverified | Supported (tested configurations) |
| `pygraph.sdpa_mxfp8_backward`, FROST exact D512 dense pair | bprop | E4M3 payloads and canonical E8M0 block scales; FP16/BF16 gradients | Unsupported | Supported (SM100, tested configurations); SM103 unverified | Supported (tested configurations) |
| `pygraph.sdpa_mxfp8_backward`, FROST `sdpa_bwd_sm100_d128_mxfp8` (opt-in; D128, BHSD-compact, S_q == S_kv, unmasked or causal, either anchor), static or runtime (pass-by-value) `attn_scale` | bprop | E4M3 payloads and E8M0 block scales; BF16 `o_f16` / `dO_f16` / gradients; optional FP32 amax | Unsupported | Supported with `use_deterministic_algorithm`, Replay only without it (SM100 and SM103, tested configurations) | Unsupported |
| `pygraph.sdpa_mxfp8` with `causal_exclude_own_block=32` | fprop | MXFP8 E4M3 or E5M2 Q/K/V; E8M0 scales; BF16 O, FP32 Stats | Unsupported | Supported (cc 10.0 verified; cc 10.3 unverified) | Unsupported |
| `grouped_gemm_glu_jax_sm100`, `situglu` | fprop | MXFP8 | Unsupported | Unverified | Unsupported |
| `grouped_gemm_dglu_jax_sm100`, `dsituglu` | bprop | MXFP8 | Unsupported | Unverified; atomic dprob is not guaranteed | Unsupported |
| `grouped_gemm_glu_jax_sm100` (also the JAX dispatch of `grouped_gemm_glu_wrapper_sm100` with `use_dynamic_sched=True`), dense weights, dynamic tile scheduler (the JAX entry point's default, `use_dynamic_sched=True`; `False` selects the static one) | fprop | MXFP8 E4M3/E8M0 A/B with BF16 C, E4M3 D_row/D_col and E8M0 SFD; or BF16 A/B with BF16 C/D | Unsupported | SM103: Repeatability: bytes of every output equal the static schedule's over fresh allocations, eager and under `jax.jit` with command buffers (MXFP8 and BF16 dense, up to 256 output tiles; tested configurations); batch invariance unverified. SM100: Unverified | Repeatability as on SM103 for MXFP8 up to 8 output tiles (tested configurations); BF16 dense and the 256-tile case not run; batch invariance unverified |
| `grouped_gemm_dglu_jax_sm100` (also the JAX dispatch of `grouped_gemm_dglu_wrapper_sm100` with `use_dynamic_sched=True`), dense weights, dynamic tile scheduler (the JAX default) | bprop | MXFP8 E4M3/E8M0 A/B with BF16 C, E4M3 D_row/D_col and E8M0 SFD; or BF16 A/B/C with BF16 D_row; FP32 dprob | Unsupported | SM103: Repeatability as the forward row for every output except dprob (MXFP8 and BF16 dense, up to 256 output tiles; tested configurations); atomic dprob is not guaranteed under either schedule; batch invariance unverified. SM100: Unverified | Repeatability as on SM103 for MXFP8 up to 8 output tiles, every output except dprob (tested configurations); atomic dprob is not guaranteed; BF16 dense and the 256-tile case not run; batch invariance unverified |
| `grouped_gemm_dglu_wrapper_sm100` with `deterministic=True`, BF16 kernel (`dswiglu`, `dgeglu`; `dsituglu` tested on SM103 only; Torch; no dbias) | bprop | BF16 A/B/C/D_row; FP32 dprob | Unsupported | Supported for dprob and D_row with `dswiglu` and `dgeglu` (SM100/SM103, tested configurations). `dsituglu`: SM103 Supported (default and custom β tested); SM100 Unverified. | Unverified for `dswiglu` and `dgeglu`; Unsupported for `dsituglu` |
| `grouped_gemm_dglu_wrapper_sm100` with `deterministic=True`, block-scaled kernel (`dswiglu`; Torch; no dbias) | bprop | MXFP8 E4M3/E8M0 A/B, BF16 C, E4M3 D_row; FP32 dprob | Unsupported | dprob replay verified on SM103 (tested configurations); SM100 and batch invariance unverified | dprob replay verified (tested configurations); batch invariance unverified |
| MXFP8 dGLU kernels (`BlockScaledMoEGroupedGemmDgluDbiasKernel` with `deterministic=True`, `BlockScaledMoEGroupedGemmDgluKernel`) with `d_col` and `sfd_col_tensor` None | bprop | MXFP8 E4M3/E8M0 D_row, SFD_row and h; FP32 dprob | Unsupported | As the full launch: replay and byte equality of D_row, SFD_row, dprob and h with it verified on SM103 (tested configurations); SM100 unverified | Unverified |
| MXFP8 GLU kernel on SM107 (`BlockScaledMoEGroupedGemmGluKernel`, Rubin) with `d_col` and `sfd_col_tensor` None | fprop | MXFP8 E4M3/E8M0 D_row and SFD_row; BF16 C; FP32 amax | Unsupported for this kernel | Unsupported for this kernel | As the full launch: byte equality of C, D_row and SFD_row with it, and of C, D_row, SFD_row and amax between an N cluster of 2 over one N tile and an N cluster of 1 over three launches (tested configurations); batch invariance unverified |
| `grouped_gemm_glu_hadamard_wrapper_sm100`, `srelu` with `tanh_clamp_scale` and `rht_sign_mask` | fprop | FP4 inputs with E8M0 block scales; BF16 C/D; FP32 Amax and PostRhtAmax | Unsupported | Replay only (tested configurations) | Unverified |
| `grouped_gemm_glu_hadamard_wrapper_sm100`, packed TMEM post-RHT amax | fprop | FP4 inputs; BF16 or FP16 C/D; FP32 Amax and PostRhtAmax | Unsupported | Unverified | Unverified |
| `cutemok_forward` / `cutemok_backward` with saved context | fprop, bprop | BF16 and MXFP8 routed and shared weights | Unsupported | Unverified (SM100 MXFP8 replay checked. SM103 BF16 and MXFP8 replay checked at EP1 and EP4, BF16 and MXFP8 graph replay at EP8. Batch invariance unverified) | Unsupported |
| `cutemok_backward` with `recompute_forward_context=True` | bprop, routed replay with optional shared FC1 recomputation | BF16 and MXFP8 routed and shared weights | Unsupported | Unverified (SM103 EP8 replay checked against saved context, including BF16 and MXFP8 graph replay. SM100 and batch invariance unverified) | Unsupported |
| `cutemok_quantize_input` | quantization | BF16 to MXFP8 | Unsupported | Unverified (SM103 replay and whole 128-token tile moves checked. SM100 and general batch invariance unverified) | Unsupported |
| BF16 grouped GEMM kernels (`MoEGroupedGemmBf16Kernel`, `MoEGroupedGemmGluBiasBf16Kernel`), `use_dynamic_sched=True` with `streaming_signal_capacity` (host or `device_layout` expert layout, optional PDL triggers), dense weights, (2, 1) cluster | fprop | BF16 A/B/C/D; FP32 accumulate | Unsupported | SM100: Supported (tested configurations; bytes equal the stock dynamic scheduler's for every producer release order); SM103: Unverified | Supported (tested configurations; bytes equal the stock dynamic scheduler's for every producer release order) |
| `MoEGroupedGemmBf16Kernel`, `use_dynamic_sched=True` with `streaming_output_notify` (`N_CHUNK`), dense weights | fprop | BF16 A/B/C/D; FP32 accumulate | Unsupported | SM100: Supported (tested configurations, early-stopping and non-stopping extra clusters); SM103: Unverified | Supported (tested configurations, early-stopping and non-stopping extra clusters) |
| `BlockScaledMoEGroupedGemmQuantKernel` (SM100, `quant/grouped_gemm_quant.py`; Rubin twin `quant/moe_blockscaled_grouped_gemm_quant_rubin.py` on SM107; both also through `grouped_gemm_quant_wrapper_sm100`), `use_dynamic_sched=True` with `streaming_output_notify` (`N_CHUNK`), dense weights, BF16 D | fprop | MXFP8 A/B (E4M3, E8M0 block scales); BF16 D; FP32 accumulate | Unsupported | SM100: Supported (tested configurations: cluster (2, 1) and (1, 1), early-stopping and non-stopping extra clusters, chunk sizes); SM103: Unverified | Supported (tested configurations as on SM100; bytes equal the stock dynamic scheduler's; the claim-slot warm stress is a coverage gap) |
| `BlockScaledMoEGroupedGemmGluBiasKernel` (SM100; Rubin twin `BlockScaledMoEGroupedGemmGluKernel` on SM107; both also through `grouped_gemm_glu_wrapper_sm100`), SwiGLU, `use_dynamic_sched=True` with `streaming_signal_capacity` (host or `device_layout` expert layout, optional PDL trigger; stock or `compact_sfa_sf_warp` SFA), dense weights, (2, 1) cluster | fprop | MXFP8 A/B (E4M3, E8M0 block scales), on SM107 also NVFP4 A/B (E2M1, E4M3 block scales); BF16 C/D; FP32 accumulate | Unsupported | SM100: Supported (tested configurations; bytes equal the stock dynamic scheduler's for every producer release order); SM103: Unverified | Unverified |
| dGLU kernels `MoEGroupedGemmDgluDbiasBf16Kernel` and `BlockScaledMoEGroupedGemmDgluDbiasKernel` (`deterministic=True`; Rubin twin `BlockScaledMoEGroupedGemmDgluKernel` on SM107; all also through `grouped_gemm_dglu_wrapper_sm100`), dSwiGLU, `use_dynamic_sched=True` with `streaming_signal_capacity` (optional PDL entry trigger; MXFP8: stock or `compact_sfa_sf_warp` SFA), dense weights, (2, 1) cluster | bprop | BF16 A/B/C/D, or MXFP8 A/B (E4M3, E8M0 block scales) with BF16 C and BF16 or E4M3 D; FP32 dprob | Unsupported | SM100: Supported for D and the dprob slots (tested configurations; bytes equal the stock dynamic scheduler's for every producer release order); with `use_pdl` through the wrapper dprob is atomic (`deterministic=True` is rejected there): D is still byte-equal, dprob Unsupported; SM103: Unverified | Unverified pending a Rubin run (D and, with `deterministic=True`, the dprob slots bitwise against stock in the tests) |
| `cutemok_forward` / `cutemok_backward` with two expert-parallel ranks | fprop, bprop | BF16 and MXFP8 routed weights | Unsupported | Unverified (replay checked on SM103. SM100 and batch invariance unverified) | Unsupported |
| Grouped GEMM wrappers (unfused, GLU, dGLU, quant, wgrad) with int64 `padded_offsets` / `offsets_tensor`; `cudnn.ops.grouped_gemm_forward`, `cudnn.ops.grouped_gemm_glu_forward` and `cudnn.ops.grouped_gemm_dglu_backward` with int64 `padded_offsets` | fprop, bprop | BF16; MXFP8 E4M3/E8M0 | Unverified (`cudnn.ops.grouped_gemm_forward` forward and dgrad, and SM90 GLU and dGLU int64 cases added; H100 run pending) | As with int32 offsets: replay and byte equality with the int32 call verified on SM103 (tested configurations); SM100 unverified | Unverified |
| SM90 BF16 grouped GEMM kernels `MoEGroupedGemmBf16KernelSm90` and `MoEGroupedGemmGluBf16KernelSm90` (cooperative and pingpong; host or `device_layout` expert layout, optional PDL options) and `MoEGroupedGemmDgluBf16KernelSm90` (`deterministic=True`, cooperative), through `cudnn.ops.grouped_gemm_forward`, `cudnn.ops.grouped_gemm_glu_forward` and `cudnn.ops.grouped_gemm_dglu_backward` with `streaming_signal_capacity`, dense weights, (2, 1) cluster | fprop, bprop | BF16 A/B/C/D; FP32 accumulate; FP32 dprob | Supported (H100, tested configurations, measured with the kernels launched directly; bytes equal the stock dynamic scheduler's for every producer release order, across replays and target-expert packings; `gemm/cutedsl/test_grouped_gemm_sm90_streaming_signal_determinism.py`; the rerun through the `cudnn.ops` functions is pending); with `use_pdl` the dGLU's dprob is atomic (`deterministic=True` is rejected there): D is still byte-equal, dprob Unsupported | n/a (SM90 kernels) | n/a (SM90 kernels) |

On SM100 and SM103, the BF16 D128 multi-Q THD forward path isolates the
last partial value tile from the next sequence. For noncausal two-CTA LPT
plans with packed or unpacked queries, the standalone output for the first
sequence was byte-identical after poisoning the next sequence's values.
Graph replay also matched the O and Stats reference with NaNs in the values
of a neighbor with no queries. The graph check covers both noncausal
and top-left causal masks. Delayed MMA reads and delayed stores also
preserved agreement with the O and Stats reference on the two-CTA
noncausal path. This [fixed-plan check](../../test/python/determinism_goldens/README.md#d128-thd-value-isolation)
does not extend the batch invariance guarantee.

SM120 / SM121: `pygraph.sdpa` with numerical note `BATCH_INVARIANT` is supported on the RTX PRO 6000 (cc 12.0) for the tested configurations, FP16 or BF16 at D64 and D128 ([SM120 batch-invariant SDPA forward](#sm120-batch-invariant-sdpa-forward)); cc 12.1 (GB10) is unverified. `pygraph.sdpa_backward` with `use_deterministic_algorithm` on the FROST SM120 FP16/BF16 fused body repeats bitwise on the RTX PRO 6000 for the tested configurations, a negative `attn_scale` included, with batch isolation verified at the negative scale ([SM120 fused backward with a negative attn_scale](../../test/python/determinism_goldens/README.md#sm120-fp16bf16-fused-backward-with-a-negative-attn_scale-2026-12-14-pt)). On engine 20621 (`sdpa_bwd_sm120_f16_two_subgroup`), packed THD with `sink_token` / `dSink_token` (`D_QK, D_V <= 256`) uses the shared fixed-order `dsink_pass`; repeatability and batch isolation of dQ/dK/dV and bitwise dSink replay were verified on RTX 5070 Laptop GPU (cc 12.0; [SM120 packed THD backward with attention sinks](../../test/python/determinism_goldens/README.md#sm120-packed-thd-backward-with-attention-sinks-2026-12-26-pt)), with cc 12.1 unverified. The deterministic BF16 backward split also passed [shared-memory refill checks](../../test/python/determinism_goldens/README.md#sm120-backward-stage-refill) at D128 and D256 on cc 12.0. These kernel checks do not establish batch invariance. The other rows were not run on SM120 / SM121.

On SM89 (GeForce RTX 4090), the FP16 width-four `cudnn.ops.causal_conv1d_update`
passed replay, batch-isolation, and golden checks for both output and state.
On SM90 (GH200) the same checks pass, and the golden records equal the SM89
ones byte for byte.

Exact D256 FP16/BF16 on SM100/SM103 has separate lookahead and swap-AB
engine entries. The public engine/knob record fixes the main body and Q tile;
this alone does not guarantee batch invariance across all legal configurations.
The refactor retains the existing arithmetic and support conclusions above.
Its fresh-graph replay and parent-output comparisons are bounded correctness
checks, not a new general determinism qualification. Backward is unchanged.
See the [coverage record](../../test/python/determinism_goldens/README.md#sm100sm103-d256-engine-isolation-pilot--2026-11-14).
| `pygraph.sdpa_backward` with `use_deterministic_algorithm=True`, FROST dense D64 / D128 / D192-V128 / D256 key-owner kernel with the ordered dQ relay (`sdpa_bwd_sm90`, ranked after the backend), including bottom-right causal when `S_q <= S_kv` | bprop | FP16/BF16 Q/K/V/O/dO and gradients; FP32 Stats | Supported (tested configurations) | Unsupported | Unsupported |

The SM100 D256 swap-AB split decode tile reduces its per-chunk partial results
in the separate reduction pass or, with `CLUSTER_K_REDUCE=1`, inside its own
launch. Both forms add the partials in split order with the same operations.
In the tested configurations (2 to 8 chunks; FP16/BF16; head ratios 24/4, 8/1,
16/4, 32/8 and 32/2; head widths 256, 224 and 192; packed units of one to four
tokens and unpacked units of one to eight; pages of 16, 32 and 64 with
per-batch lengths and a dense cache without them; padding, bottom-right and
top-left causal masks and a sliding window) they store identical O and Stats
bytes, so
the knob does not change a plan's result at a fixed split count. The result
still follows the split count, which the heuristics choose from the declared
cache length and the batch: a caller that needs a sequence's bytes to stay
equal across batch sizes fixes `SPLIT_KV`. At a fixed split count the tested
sequences keep their bytes alone, among 8 and among 64, reordered, duplicated
and with changed neighbours, in both forms. Bytes are not equal across split
counts, to the unsplit plan, or to another engine. The configurations were
run on a 148-SM and on a 152-SM compute capability 10.0 device (x86-64 and
aarch64 hosts). On the 152-SM device the heuristics' default plan was also run
in each form -- inside the cluster counts recorded for that part and, at 4 and
8 chunks, one cluster past them -- and rebuilt from public records with equal
bytes. At 76 and 77 clusters of 2 chunks it ran in the form the count gives
and matched the reference, and explicit records of both forms stored equal
bytes there. The two golden cases are recorded for one runtime of each device.
SM103 execution is unverified.
See the coverage records of the
[suite](../../test/python/determinism_goldens/README.md#sm100-d256-swap-ab-in-launch-reduction-2026-11-18),
of its
[152-SM run](../../test/python/determinism_goldens/README.md#sm100-d256-swap-ab-in-launch-reduction-on-a-152-sm-part-2026-11-19)
and of that part's
[goldens](../../test/python/determinism_goldens/README.md#sm100-d256-swap-ab-in-launch-reduction-goldens-for-a-152-sm-part-2026-11-20).

The SM100 D128 single-Q split decode tile has the same in-launch form behind
the graph API. In the tested configurations (2, 3, 4 and 8 chunks; FP16/BF16;
head ratios 32/2, 32/4, 64/4 and 128/8; 1 to 4 query tokens; pages of 16 and
32; causal and non-causal) both forms store identical O and Stats bytes, and
at a fixed split count a sequence keeps its bytes alone, among 8 and among 64,
reordered and duplicated. The heuristics apply the form only to split plans
they already choose, so the result still follows the split count. Verified on
a 148-SM compute capability 10.0 device and on 148- and 152-SM compute
capability 10.3 devices (the 152-SM one with the D128 half swap-AB tile's form). Other compute capabilities
decline the form; on other SM counts the heuristics do not apply it and an
explicit record is unverified. See the
[coverage record](../../test/python/determinism_goldens/README.md#sm100-d128-single-q-in-launch-reduction-2026-12-11-pt)
and the [SM103 record](../../test/python/determinism_goldens/README.md#sm103-d128-half-in-launch-reduction-single-q-and-swap-ab-2026-12-31-pt).

The per-tensor FP8 swap-AB decode tile (the SM100 and SM107 engines) has the
same in-launch form, for FP16/BF16 O without Amax, at 2 to 16 chunks on every
tile of its D128 flavor (the 16- and 32-column units, their token units and the
64-row body) and on the D256 flavor's 16- and 32-column units over paged caches.
The default plan takes it for packed plans at the split it chose: for the D128
flavor's 16- and 32-column units up to a unit bound per part, split and tile
width on 148-, 152- and 212-SM parts, and for the 64-row body and the D256
flavor up to one wave of their clusters; elsewhere it is an explicit knob
record. In the tested configurations (2, 4, 8 and 16 chunks; head ratios
8/1, 8/8, 16/1, 16/2, 32/4 and 48/4; pages of 16 and 64 and a dense cache; a
bottom-right window on the 64-row body; live lengths including 0 and 1) both
forms store identical O and Stats bytes, and at a fixed split count a sequence
keeps its bytes alone, among 8 and among 64, reordered and duplicated.
Verified on compute capability 10.0 (68 and 152 SMs), 10.3 and 10.7, the 64-row
body and the D256 flavor on the 152- and 212-SM parts; other compute
capabilities decline the form.
See the
[coverage record](../../test/python/determinism_goldens/README.md#sm100-d128-fp8-swap-ab-in-launch-reduction-2026-12-11-pt),
the [paged D128 record](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d128-fp8-swap-ab-past-sixteen-rows-2026-12-21-pt),
the [64-row body record](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d128-fp8-64-row-in-launch-reduction-2026-12-26-pt)
and the [D256 record](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d256-fp8-swap-ab-decode-2026-12-29-pt).

When a plan's grid runs more than two waves of short units (at most 16 KV
tiles) outside the in-launch reduction, the 64-row body's CTAs are persistent
and take further units from cluster launch control. A unit's bytes do not
depend on the CTA that runs it: in the tested configurations (one KV head
unsplit, two KV heads at two chunks) every row of a persistent batch of
ragged, empty and one-tile units stores the O and Stats bytes of its sequence
in a launch of one CTA per unit, and relaunches of a fixed batch store the
same bytes. With a negative K descale whose logits take the exact exponent
form, only O is compared. Verified on compute capability 10.0 and 10.3 (152 SMs)
and 10.7 (212 SMs); see the
[persistent-CTA record](../../test/python/determinism_goldens/README.md#sm100--sm103--sm107-paged-d128-fp8-64-row-body-persistent-ctas-2026-12-28-pt).

The paged D128 rendering of the SM100 half swap-AB decode tile has the same
in-launch form. The default plan takes it on 148-SM parts for 2, 4, 8 and 16
chunks up to 256, 128, 64 and 8 units (batch x KV heads), at the split it chose;
elsewhere it is an explicit knob record. Past 8 chunks the cluster is
non-portable (up to 16 blocks) and the fold is the separate pass's 16-split
group. In the tested configurations (2, 3, 4, 8, 9, 12 and 16 chunks; FP16/BF16; head ratios 16/2, 32/8, 16/1 and 8/2; 1 or 2 query
tokens; pages of 16 and 32; live lengths including 0 and 1) both forms store
identical O and Stats bytes, and at a fixed split count a sequence keeps its
bytes alone, among 8 and among 64, reordered and duplicated. Verified on a
148-SM compute capability 10.0 device; other compute capabilities decline the
form. See the
[coverage record](../../test/python/determinism_goldens/README.md#sm100-d128-half-swap-ab-in-launch-reduction-2026-12-23-pt).

The D64/D128 per-tensor FP8 paging checks preserve quantized payloads and
scales across reordered, duplicated and changed-neighbor batches. O and Stats
are batch invariant for the tested fixed plans; Amax is a whole-batch reduction,
checked numerically after rebatching and bitwise during repeated execution.
The coalesced page-table loader preserves strict parent-output goldens on
SM100 and SM103. The interleaved SM100 two-KV-stream schedule retains these
checks, including refilled-ring stress and delayed-MMA odd tails; SM103 keeps
its existing TMEM-P schedule. This adds no paged-KV backward path.
The separate SM100 paged D128 Q/K and V producers preserve the tested fixed-plan
O/Stats batch invariance and parent output bytes. HND/NHD capture checks use
independent K/V page tables and restore exact O/Amax bytes after switching live
KV lengths through shorter, empty and original batches. SM103 retains its
existing producer path and passes the same contract checks.

The SM100 eight-live-row FP8 decode lowering preserves quantized payloads and
per-tensor scales during batch changes. Its fixed-plan checks cover E4M3/E5M2,
FP8 and half outputs, optional Amax/Stats, natural-log and log2 final Stats,
and padded/strided storage. O and Stats are batch invariant; Amax is compared
bitwise for a repeated batch and numerically after rebatching. Split partial
Stats always use natural logarithms. This lowering changes the reduction order
and FP8 probability conversion relative to the older implementation, so it does
not preserve that implementation's output bytes. SM103 retains its existing
FP8 lowering. No backward entry point is added.

Dense D128 FP8 graphs can explicitly select the eight-live-row body with
`SWAP_AB=1` on SM100, SM103 and SM107. The CI-selected
`TestDenseFp8SwapAB` checks preserve quantized input payloads and per-tensor
scales under reordering, duplication and changed neighboring sequences.
O and Stats are compared across batches; whole-batch Amax is compared across
replays and checked numerically after rebatching. The existing D128 admission
rules still apply, including the decline for padded dense splits. Unsplit
checks cover empty actual Q/KV lengths; split partial Stats use natural logs
regardless of the final Stats base. `SWAP_AB=0` and an unset knob keep the
prefill body, whose output bytes need not equal this body's. This is forward
only and adds no backward implementation.
The SM100/SM103 dense body also preserves O, Stats and Amax bytes under
retained replay with output batch strides or address products beyond 32 bits.
These wide-address checks cover both FP8 input types and all four scalar
output types; batch invariance retains the fixed-plan scope described above.

SM100 D64 per-tensor FP8 paging also offers an explicit `SWAP_AB=1`
implementation. Each token unit computes eight packed query columns using a
D128 physical tile with TMA zero fill; up to four units serve a short query.
`SWAP_AB=0` and an unset knob retain the existing D64 prefill implementation.
The new implementation has the same fixed-plan replay and O/Stats batch
invariance contract, including E4M3/E5M2 inputs, mixed logical QK/V widths
inside the D64 envelope, split KV and retained capture. Amax remains a
whole-batch reduction. Equality is not promised between the two implementations.
The knob's candidate selection belongs to the graph heuristics; these results
qualify the implementation on a local SM100 development GPU, not a new default
ranking or an SM103 path.

The native D128 paging row fixes the CTA width, tile width and split count per
plan. Its standalone suite checks O/Stats bytes across repeated launches,
reordered/duplicated batches and fresh buffers, including mixed FP8 KV storage.
Graph qualification separately checks numerical outputs and changed-input replay.
The D64 mixed-storage checks also cover fixed-plan dense splits and unsplit
THD, preserving each quantized KV payload across batch changes. D64 THD
split with FP8 KV remains unsupported. These paging changes add no backward path.
Matching-half D64 THD split checks fix CGA1/N128 and the split count; they
cover fresh allocations, concurrent GPU work, ragged/empty sequences,
reordered and duplicated batches, and exact O/Stats bytes. This does not
guarantee identical bytes between split counts or between split and unsplit plans.

The SM107 D512/D576 split partial-store optimization preserves the existing
O/Stats golden bytes for matching half storage and D512 mixed FP8 KV storage.
Its checks retain a fixed split count and packing, and include partial value
widths and empty rows. Vector stores do not change the reduction order or
extend determinism across different plans or runtimes.

The D512 FP8 paged row covers the native role-split forward path with whole-group
PackGQA and a fixed split count (1 or 4 in its determinism suite). Its batch
checks preserve quantized payloads and scalar scales, and compare per-sequence
O and Stats. Amax is a whole-batch reduction: repeated calls compare its bytes,
while changed batches check its numerical value against the full batch reference.
The paging addition does not add an FP8 paged backward path.
The SM107 exact D512 public record names `sdpa_fwd_sm107_d512_fp8_role_split`
(engine 20549). Its fixed-plan checks include independent THD origins, fresh
bindings and retained CUDA Graph execution. Packing and split count remain
fixed during byte comparisons; the implementation identity does not extend
the numerical or cross-runtime guarantees of the table.

Exact SM107 D192/V128 and D256 per-tensor FP8 use engines 20561 and 20562.
Their fixed-record checks cover fresh bindings, retained captures, independent
THD origins and dense packing/splits, including the bounded D192 single-CTA
causal case and D256 sigmoid gate. Dense-Q page pools at exact D192/V128 run
20561's D128-family body at its D192 flavor (two CTAs): replay, batch
isolation (page 16, split 2, whole-group packing, an fp64 reference) and a warm
stress of the refilled K/V ring pass on cc 10.7. 20562 packs a GQA group that does not divide its 128-row tile
whole (dead tail rows): dense-Q page pools at G6 pass replay and batch isolation (page 16, split 2, an fp64 reference)
on cc 10.7. Reference checks and replay/batch-byte
checks pass on the qualified runtime; strict historical THD goldens are
unavailable for that runtime. These identities preserve the existing math
and do not promise equal bytes across split counts or softmax precisions.

The SM107 D256 per-tensor FP8 two-warpgroup body (standalone adapter, explicit
`cga=2`, `softmax_precision=HALF`) preserves O/Stats bytes across repeat
execution under concurrent GPU work for the tested dense, causal,
bottom-right, window, per-batch length and sink shapes, including a run that
never rescales O and keyless Q tiles handed over under the cluster launch
control, and a sequence keeps its bytes alone, reordered within the batch and
next to changed neighbors (dense, causal, and bottom-right with a window,
per-batch lengths and a sink). Its
refilled shared-memory slots (alpha, running max, final statistics) are
released through `tile_dsl.consume`; the PTX pin and the warm stress pass on
cc 10.7. The public record keeps the single-CTA body; SM100/SM103 do not run
this body.

Exact SM107 D64/D128 per-tensor FP8 uses native multi-Q engine 20563;
explicit dense D128 swap-AB uses 20564 with the existing shared device body.
Fixed-record checks preserve rebuild, fresh bindings and retained capture
across supported splits, while independent D128 THD origins and dense batch
transformations keep their existing byte guarantees. Rebinding block-scaled
D128 output includes its caller-owned scale-factor storage. Historical
goldens remain unverified where the runtime has no matching baseline.

The native D128 FP8 single-CTA split checks fix the plan's split count and
packing, preserve quantized payloads, and compare O/Stats across fresh
buffers, reordered and duplicated sequences, and changed neighbors. Amax_O
is compared bitwise on replay and numerically for each changed batch.
The dense forward addition does not extend the THD or backward contract.

`GdnVerifyFused` is batch-invariant under one gated-norm association only: the
one-request pick takes the two-CTAs-per-head association (`ctas2`, 4-row
chains), two and more requests one CTA per head (`ctas1`, 8-row chains), so a
request's normed BF16 output alone differs in its last bits from the same
request inside a batch by design (`norm_form_for(requests)`); under one
association its bytes are identical. `GdnDecodeFused` writes the same bytes for
a row alone and inside a batch under the entry's own picks.

## Required settings and precision limits

The SM90 CUDA KDA qualification uses `batch_invariant=True`, which retains the full history
even when `enable_gate_decay_split=True`. It uses K=V=128, equal
head counts, FP32 log gates/beta/state, and fixed upstream gradients. It covers
full and partial 64-token chunks, empty documents inside nonempty packs,
sequence isolation/reordering/duplication, changed neighbors, fresh-buffer
replay, and concurrent work. This row applies only to the pinned CUDA provider;
FP16 and grouped-head backward are outside its contract. BF16 P was replaced
by FP32 P in the backward state-gradient addition, so its output hashes change.
Packing P into MMA tiles and prefetching it asynchronously preserve those
FP32-P hashes. The other BF16 intermediates retain their existing precision. See the
[H20 precision and cost report](https://github.com/NVIDIA/cudnn-frontend/blob/develop/benchmark/linear_attention/sm90_kda_fp32_p_results.md)
for the tested shapes and limitations.

The Conv3D/post-op APIs provide deterministic inference by default. FP32
convolution requires `allow_tf32=True`; standalone RMSNorm/SiLU preparation
supports strict FP32. Callers populate the history interiors of fused prepared
outputs. See the [Conv3D coverage report](../../test/python/determinism_goldens/README.md#conv3d-post-operations)
for replay, batch-invariance, and stress-test results.

- `grouped_gemm_glu_hadamard_wrapper_sm100` with `act_func="srelu"`: no deterministic
  mode is needed for replay. The qualified case sets `tanh_clamp_scale` and
  `rht_sign_mask`, covers both `use_tmem_post_rht_amax` paths, and uses unequal
  expert sizes with one empty expert; C, D, Amax and PostRhtAmax keep identical
  bytes across repeated calls under concurrent work on another stream. Batch
  invariance is not established: Amax and PostRhtAmax are whole-expert
  reductions and PostRhtAmax depends on 16-token block membership. Unclamped
  SReLU D is additionally bit-identical to the activation recomputed from the
  saved C for BF16 and FP16 C/D. The clamped path's approximate `tanh` is not
  bitwise equal to a host `tanh`. Other activations and SM107 are not covered
  by this row.
- FROST adaptive norms: the graph selects `norm_fprop_sm100` or
  `norm_bprop_sm100`. The row-kernel checks cover zero-centered gamma on/off,
  tail widths and multiple scheduling waves, with fixed upstream gradients
  and loss scale during batch changes. LN/RMSNorm parameter gradients use
  floating-point atomics and have no bitwise guarantee. AdaIN checks all
  parameter gradients. Block-scale checks compare both payload and scale
  bytes; MXFP8 covers paired row/column output, while NVFP4 covers row-only
  inference. Ordinary warp, pipelined and cluster norms, GroupNorm, and
  BatchNorm are not qualified for determinism by this suite. SM107 execution
  requires a DSL with `sm_107a` and its CUDA 13.4+ compiler. Its expanded
  determinism qualification remains unverified.

- SM90 KDA summaries: pin `kda_summary_hopper_cuda`; K=V=128, equal head
  counts, caller-normalized Q/K, FP32 log gates and activated FP32 beta/state.
  The direct FP32 recurrence has no cross-sequence reduction and supports
  `batch_invariant=True`, including empty spans and changed THD packing.
  Its 16-token shared-memory staging preserves recurrence order; measured
  outputs retain the original FP32 goldens without regeneration. There is
  no global scratch buffer or data-dependent compilation. Physical wide
  token strides, near-zero/strong/mixed gates and changed-gate replay are covered.
  For unseeded full summaries, packed token inputs select a specialized
  kernel at execution. Rebinding any token input to padded rows selects the
  generic kernel; both paths produce byte-identical state and transition
  outputs in the SM90 rebind test, including strided output buffers.
  Packed unseeded forward and reverse summaries also reproduce each sequence's
  standalone bytes when it is reordered or duplicated among changed and empty neighbors.
  Both H/G and transition are covered. These non-differentiable summary APIs
  do not provide dQ/dK/dV/dG/dBeta or a backward context; this qualification
  does not establish determinism of the ordinary SM90 KDA apply kernels.

- A KDA backward summary that requests G without transition automatically
  prefers the state-only SM90 plan for packed K=V=128 BF16 inputs, equal head
  counts, int32 offsets, `batch_invariant=True`, and no seed/context output.
  Its output bytes match the ordinary Hopper KDA backward's
  `d_initial_state`; this is intentionally the ordinary mixed-precision scan
  rather than the direct FP32 summary recurrence. The unseeded specialization
  initializes its seed in registers, so the public graph workspace is exactly
  the reverse-scan scratch and contains no caller-owned final-state row. Four fixed-input replays,
  changed-neighbor packing,
  duplicated/empty sequences, poisoned caller workspace, changed-input CUDA
  Graph replay, and fresh-address rebinding retain identical bytes. The plan
  does not provide a forward summary, a transition, a seeded state gradient,
  cu64 offsets, or token gradients. Those forms fall through to another
  summary provider rather than changing the public G-only contract.
- Phase 1 dense indexer KL: no deterministic mode. The chunked PyTorch path
  repeats on SM100 but changes loss or saved FP32 gradient bytes when packed
  rows move. The fused CuTe path also changes scalar loss and saved gradient
  bytes across runs through atomic reductions, including forward loss replay
  on SM103. Only indexer Q/K receive gradients; the teacher stays frozen.
  Tiny single-row goldens do not qualify
  larger reductions. CPU and other GPUs are not qualified for determinism.

- Simplified sparse attention (PyTorch and JAX): no deterministic mode. The SM100 forward
  result covers short packed sequences with Hq 16/32/96 and top-k
  512/1024/2048, plus an Hq16 scheduling-boundary case. Long filtered-indexer
  batch invariance and saved internal statistics are unverified. PyTorch host-thread
  isolation is checked for dense and filtered repair calls on shared and separate streams.
  Triangular two-tile forward replay is checked at all three head counts.
  Moving packed rows changes the scalar loss bytes for Hq32/top-k1024 and
  Hq96/top-k2048. CI also found this for PyTorch Hq16/top-k512.
  Its approved exception covers only the observed one-byte packed forward loss mismatch on SM100.
  Backward uses atomic reductions; dK/dV fail raw-byte replay and batch invariance.
  Numerical agreement does not establish bitwise determinism.
  SM103 also has backward replay and forward batch-invariance failures in both
  PyTorch and JAX. Dense KL indexer batch invariance fails with both providers;
  replay also fails with `use_kf=True`. The temporary skips on SM100/SM103 cover only measured
  failing case IDs and do not establish determinism. See the
  [test report](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md#simplified-sparse-attention-ci-failures--2026-11-20).

- `grouped_gemm_dglu_wrapper_sm100`, BF16 kernel: by default dprob combines its
  N-tiles with an fp32 atomic, so it changes between runs once N spans more
  than one tile (256 columns at the default tile). With `deterministic=True`,
  dprob and D_row repeat byte for byte. They are also unchanged when experts
  are reordered or duplicated, or their neighbors change. D_row does not
  depend on the flag. dbias and JAX inputs raise under the flag. See the
  [test report](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md#grouped-bf16-dglu-deterministic-dprob--sm100-2026-11-23-utc).

- `cudnn.ops.grouped_gemm_dglu_backward` on SM90 (BF16 Hopper kernel): `deterministic=True`
  uses the same slots and fixed-order sum, one slot per SM90 N tile (128 or 256 columns,
  rounded up to whole clusters along N). `gemm/cutedsl/test_grouped_gemm_dglu_bf16_sm90_determinism.py`
  covers it; until it has run on H100 the row stays unverified. dbias and JAX inputs raise.

- Canonical grouped GLU: the new branch-order option is distinct from the
  APIs' natural-rank tensor support. The forward suite checks C, both D
  orientations and their scale factors; backward checks both D orientations,
  scales, dprob and optional dbias. Deterministic dprob uses the existing
  deterministic reduction for MXFP8/NVFP4 and BF16 (`deterministic=True`).
  With the flag, BF16 dprob is byte-qualified at four N-tiles (F=1024). Without
  it, BF16 dprob byte qualification is limited to the tested single-N-tile F=128 case.
  Atomic dbias and legacy-alias atomic dprob are separate numerical checks
  and carry no new bitwise guarantee. SM100 passed independent references,
  replay and batch invariance; SM103 is unverified.
  The Blackwell block-scaled forward kernels pair intact 128-row gate/up
  weight and scale atoms internally. They retain the existing F8_128x4 scale
  swizzle and use the AB pipeline for TMA completion before collective S2T;
  there is no SFB permutation warp. Tests cover both explicit 1CTA and 2CTA
  ordinary GLU, dense/discrete SMEM RHT and dense TMEM RHT, stage wraps,
  asymmetric CTA arrival, and bounded warm/poisoned replay. Canonical
  GLU+Hadamard+quant supports the default 256x256 tile / (2,1) cluster and
  the explicit 128x256 / (1,1) configuration. SM103 remains unverified;
  canonical discrete-weight TMEM RHT remains unsupported.
  On SM107, canonical BF16, MXFP8/E8M0 and NVFP4/E4M3 forward paths are
  qualified by the branch-layout suites, including saved C, output payloads,
  scales and retained changed-input graphs. The block-scaled GLU path uses
  N=256 tiles without M512 B-reuse. Hadamard+quant uses a 256x256 tile and
  a 2x1 cluster on SM107 (128x256, 1x1 on SM100/103). NVFP4/UE5M3 on
  SM107 is covered by the same GLU, dGLU and Hadamard+quant suites, with
  independently decoded UE5M3 scale references and unchanged byte comparisons.
  Ordinary block-scaled GLU also checks discrete weights with a singleton
  N-tile axis and excess cluster-N CTAs. Both branch layouts pass independent
  C/D references and changed-input graph replay for MXFP8, NVFP4/E4M3 and
  NVFP4/UE5M3, with static and dynamic scheduling. Out-of-range N tiles do not
  store C/D/D_col or contribute to amax, but still participate in every pipeline.
  The SM107 dGLU suite checks payload/scale bytes and independent references;
  MXFP8 also checks `generate_d_col=False` with both branch layouts and
  dense/discrete weights: row payloads/scales match the full-output launch,
  including empty experts, column-output toggling and changed-input graph replay.
  Atomic dprob/dbias receive numerical checks only. With `deterministic=True`
  and no dbias, the SM107 block-scaled suite checks dprob bytes across layouts,
  repeated launches and changed-input graph replay for MXFP8 and NVFP4 with
  E4M3/UE5M3 scales. It covers dense/discrete weights, static/dynamic scheduling,
  empty experts and single/multiple N tiles, including a partial last tile.
  Deterministic dbias remains unsupported. These tests do not
  establish distributed-training or untested-shape guarantees.
  The GLU+Hadamard+quant natural-rank adapter additionally checks exact
  equality with legacy tensor ranks for both GLU branch orders, dense/discrete
  NVFP4 weights, BF16/NVFP4 rowwise outputs, and standard GEMM-blocked colwise scales.
  Its replay and expert batch-invariance tests include payload and scale bytes,
  empty experts, reordered/duplicated/changed neighbors, and changed-input
  CUDA graph replay. These claims cover the tested SM100 shapes; natural-rank
  execution on SM103/SM107 is unverified.
- Custom reduction: these rows have no determinism switch and pin the native
  cuDNN backend. SM100 support applies only to the suite's dense, 257-element
  row reductions and consumed outputs. Argmax/argmin use bounded finite values
  with ties and row-local INT32 indices; NaN/infinity behavior is unverified.
  The direct FLOAT ADD body uses the suite's bounded multiples of one eighth,
  whose partial sums are all exactly representable. Arbitrary floating-point
  sum inputs, other reducer bodies, and unused tuple outputs are unverified.
  No custom-reduction backward entry point exists. SM103, SM90, SM107, and
  other unmeasured GPU paths remain unverified.
- Depthwise convolution: select `conv_depthwise` (FROST convolution slot 1)
  through the graph plan API with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`.
  There is no separate determinism switch. Plain 2D cross-correlation only,
  multiplier one, channels-last FP16/BF16, 3x3/5x5 filters and stride 1/2;
  the engine's size, padding, alignment and runtime requirements still apply.
  Bias, residual addition, ReLU, dgrad and wgrad are unsupported by this engine.
  SM103 is qualified on an earlier backend only. Requalification on the
  current backend and with stable Torch remains pending.
  L0 checks compare all four variants on identical input bytes; L1 replays
  every legal configuration. Golden and batch-invariance checks remain L0.
  These statuses concern the selected depthwise engine, not fallback plans.
- Small-spatial dense convolution: select `conv_small_dense` (FROST convolution
  slot 2) with complete kernel and tuning-knob records and opt-in enabled. There is no separate
  determinism switch. FP16/BF16 forward supports the ordered optional bias,
  residual and ReLU suffix with FP32 intermediates. ReLU propagates NaN from
  bias or residual inputs. Nonfinite numerical checks verify NaN locations and
  infinity signs without asserting NaN payload bytes. Direct and vectorized-direct
  recipes skip weights at out-of-image taps, so a NaN or Inf weight can leave
  padded-edge outputs finite where other recipes and the reference produce NaN;
  finite inputs are unaffected. Finite-input replay and batch comparisons
  pin the same configuration; different reduction configurations need not return
  identical bytes. Recipe selection and placement use per-sample geometry and
  are independent of N within the supported batch range. Retuning may change
  FP32 reduction association, as with ordinary graph GEMM split-K; retain the
  complete engine/knob record when comparing bytes across plan rebuilds.
  On SM90 and SM103, default placement leaves cuDNN first. SM90's MMA
  configurations remain available explicitly or through autotune; SM103 has
  no native local qualification. SM103 native compile/execute evidence is
  supplied by the PR's FE GPU CI SM103 convolution lane; it remains unverified
  until that lane passes.
  The engine's geometry, compiler, alignment and workspace requirements apply.
  Backward/dgrad/wgrad are unsupported; fallback plans are outside this contract.


- Low-channel convolution: pin `conv_low_channel` (FROST convolution slot 3)
  through the graph plan API. There is no separate determinism switch.
  Channels-last FP16/BF16 forward cross-correlation supports optional channel
  bias followed by optional ReLU, with FP32 accumulation and intermediates.
  The engine's geometry, alignment and runtime requirements still apply.
  Replay is checked for every admitted configuration; batch invariance and
  changed-neighbor isolation cover every kernel module. Refilled tcgen05
  stages also pass warm stress on SM100 and SM107. These statuses apply to
  fixed configurations, not byte equality between different reduction paths
  or whole-graph backend/FROST routing. L0 tests cover all four fitted
  configurations and default knobs of the pinned engine, including row-local
  partial tiles and both tcgen05 refill paths; broader sweeps remain L1.
  Automatic ranking uses per-sample geometry. The expanded leading/default batch
  matrix passes on SM100 and SM107 for the tested configurations.
  SM103 is unverified locally and always trails automatic backend routing;
  residual addition, dgrad and wgrad are unsupported by this engine.
- Linear attention: select the FROST plan with `batch_invariant=True`.
  Initial/final state and state gradients use FP32.
  KDA's packed workspace uses a shape-only bound on the number of piece slots;
  it preserves the per-sequence split rule and arithmetic. Compact-workspace
  output, gradient and CP-summary byte parity is additionally checked on SM103
  for BF16/FP16, including changed-length CUDA Graph replay. Large KDA backward
  plans can also reuse checkpoint and owned-state storage across independent
  head waves. This preserves each head's recurrence, FP32 state and reduction
  order; BF16/FP16 grouped heads, rectangular states and external contexts have
  additional SM103 byte-parity coverage. Runtime-head reuse of compiled code
  and independent CUDA Graph replays on two streams with separate workspaces
  are also checked against the unsplit backward path on SM103, including H96
  with BF16/log gates and FP32 states (two/four-wave backward). Forward state
  waves and eight-wave backward have additional SM103 byte-parity coverage
  for grouped heads, rectangular forward states, public checkpoints and
  changed-prefix graph replay. Exact FP32 forward H/X storage reuse has
  additional SM100 byte-parity coverage, including rectangular states,
  forward/reverse chains, changed-input graph replay and public checkpoints.
  Four/eight-wave forward and sixteen-wave backward also have SM100 coverage
  for grouped heads, log/safe gates and runtime-head reuse through H96.
  Their automatic policy may retain more storage to protect parallelism;
  it is not a hard workspace cap. The new H/X alias and sixteen-wave paths
  have not been requalified on SM103 or SM107; earlier architecture coverage
  remains recorded separately in the test report.
- `gated_delta_net` on SM90: `gdn_hopper_cuda` is the default engine, for BF16
  Q/K/V with K=V=128 and an FP32 gate, beta and state; a forward with grouped
  value heads writes the same bytes as the same call with `q` / `k` repeated per
  value head. It accepts
  `batch_invariant=True`, and its bytes are the same with or without it: the
  forward runs one unsplit chain per (sequence, head), and the backward's
  per-(sequence, head) arithmetic does not depend on the batch. Other SM90 GDN
  configurations that `gdn_cutile` accepts run there and are unverified; the
  rest (for example `output_context`, `state_checkpoints`, `state_indices`)
  have no SM90 engine.
- Linear attention cuTile engine (GDN, KDA): the launch autotune times
  occupancy and worker-warp candidates, and the worker-warp count changes the
  cross-warp summation trees of the kernels that reduce with `ct.sum`, so two
  processes that time their own candidates can write different bytes. Every
  candidate replays its own bytes, and a run whose tuning fails or times out
  launches the first candidate's hints rather than the unhinted kernel. A host
  that needs the same bytes on every rank and in every run pins the pick
  through the hooks in `cutile/kernels/common.py`: `record_hint` is told each
  timed winner, `select_hints` returns the candidate to run and skips the
  timing (Megatron-LM's `megatron.core.tuning` records a table and pins from
  it). The hooks are read only when a launch misses the in-process hint
  cache, so a host installs them before the first launch or clears
  `launch_hint_cache` when its policy changes; a failed or timed-out search
  launches the first candidate and records nothing. The cuTile engine is not on this page's table: per-candidate replay and
  the hooks are verified on cc 10.3 by `test_la.py`'s determinism tests, batch
  invariance is not claimed.
- JAX linear attention: shared parameter gradients reduce across the batch,
  so their bytes may change with batch shape or order. The
  [JAX linear-attention guide](/operations/LinearAttention/linear_attention_jax)
  documents the API and qualification.
- SM90 KDA: select `plan_name="kda_hopper_cuda"` with `batch_invariant=True`.
  The qualified path uses packed THD, K=V=128, BF16 Q/K/V and their gradients,
  and FP32 activated log gates, beta, states and their gradients. Repeatability
  and batch invariance include ragged/empty sequences and partial chunks,
  with initial and final states enabled. Optional input normalization and
  gate-activation modes, other head dimensions, and other SM90 providers
  remain unverified. This does not promise equal bytes across architectures.
- Fused GDN step entries (`GdnDecodeFused`, `GdnVerifyFused`): no determinism
  switch; every form the entry picks or a knob selects writes the one-CTA
  form's bytes, so the status holds under any knob and at every served
  geometry (`Geometry(K_HEADS, V_HEADS, HIDDEN)`; verified at the default
  27B-class geometry and five per-rank shards). SM100/103 is verified on
  cc 10.0 and cc 10.3, SM107 on cc 10.7 (a VR200-class part, 212 SMs);
  SM90 is declined by type. The entries also serve
  SM120-class parts (compute capability 12.x; verified on cc 12.0 with the
  forms a 99 KB per-CTA opt-in holds, at the default geometry and five
  per-rank shards) with the same statuses; this page has no SM120 column.
  The [symbol naming validation](../../test/python/determinism_goldens/README.md#symbol-naming-validation-2026-12-02-utc)
  adds RTX 5080/cc 12.0 forward replay, batch-invariance and independent
  reference evidence for all five shards, including `Geometry(2, 8, 4096)`.
  Backward is unsupported for these inference-only entries. That validation
  does not extend coverage to other cc 12.x devices or rerun SM100/103/107.
- Fused GDP block (`GdpBlockFused`): no determinism switch; the entry has one
  form, and its `batch_invariant` and `call_invariant` constructor keywords
  accept `True` only. A token's bytes are those of its sequence run alone in
  one call from position 0, in a packed call, in a chunked prefill and in
  one-token decode calls, at every run length of the prep kernel, and for the
  tokens a window call of speculative decoding keeps (`num_accepted_tokens`),
  whatever drafts the calls around it dropped. Verified on
  cc 10.0, cc 10.3 and cc 10.7 (a 208-SM part) at 6 and 24 heads; SM90 and
  SM120 are declined by type. The stateless call (no slot operands, whole
  sequences) returns those bytes as well. Its backward takes its gradients
  through fp32 torch and the default `gated_delta_product`, which carry no
  batch-invariance or replay statement; a call on slots has no backward.
  See the [fused GDP block page](linear_attention/gdp_block_fused.md) and the
  [qualification record](../../test/python/determinism_goldens/README.md#fused-gdp-block-2026-12-14).
- Shared-expert decode pair (`SharedExpertDecode`): no determinism switch; the
  accumulation order of every output element is a function of the geometry
  alone (`K_SPLIT` pinned per geometry -- never per part: a GPU too small for
  the pinned form is declined by type -- the gate tree's shape by
  `GATE_CLUSTER_FOLD`), so a token's bytes alone equal its bytes inside a batch
  of up to 24 tokens, across the one- and two-m-tile forms and the one- and
  two-group forms; every other knob writes the default's bytes, and the first
  release's form (`v1_cfg`) keeps its own goldens as an A/B arm. SM100/103 is
  verified on cc 10.0 (a GB200, 152 SMs) and cc 10.3 (a GB300, 152 SMs),
  SM107 on cc 10.7 (a VR200-class part, 212 SMs). The committed goldens
  belong to one cc 10.3 runtime and one cc 10.7 runtime: on cc 10.0 the
  status rests on the replay and batch-invariance cells, and the golden
  comparison is not covered there. SM90 and SM120 are declined by type.
- [Expert-parallel MoE](/operations/MoeGroupedMatmul/moe_ep) matches each token's main output
  across rollout and training forward when both instances set
  `MoeEpConfig(batch_invariant=True)`. Keep the GPU architecture, EP topology,
  operand format (BF16, MXFP8 E4M3 or E5M2), activation, expert weights, ordered
  expert IDs, routing scores, top-k placement, clamp and output format fixed. Use BF16 combine, static
  scheduling and enough receive capacity for every route. Single-projection BF16
  experts require `apply_topk_in_fc1=True`. Each FC2 result is rounded to BF16
  before the ordered FP32 sum. Set `output_format=MoeFormat.FP32` to keep that
  sum in FP32. These experts support forward only. FP4 and mixed formats
  support rollout only. For MXFP8 execution with plain BF16 and
  FP32 inputs, rollout and training quantize the logical activation values,
  including the sign of a PyTorch negative view. The contract
  excludes saved training tensors, which depend on the routed rows.
  SM100 inference and all SM103 execution require this mode.

  Default-mode forward and training backward remain unverified.
  Training backward uses FP32 atomics to reduce per-tile dprob partials,
  so their summation order can vary.
  In `training_wgrad`, each output tile is reduced by one CTA
  over its expert's whole padded segment, with no split-K and no atomics.
  `test_moe_ep_wgrad.py` checks the following on raw bytes, also on a shape
  that spans more than one wave of clusters and up to 16 K tiles per expert:
  - replay with fresh outputs under concurrent work, for dense and discrete
    destinations and for `accumulate=True` from the same starting value;
  - that an expert's bytes survive new neighbors, reordering and duplication;
  - that every output layout and storage form stores the same FP32
    accumulator;
  - a warm and poisoned stress against the grouped WGrad API's bytes.

  `accumulate=True` adds to the destination once per element, so its bytes
  also depend on the destination's prior contents.
  The forward routing-tail replay cells in `test_moe_ep_determinism.py` cover
  fresh outputs under concurrent work and preservation of the quantized
  inputs. They do not establish batch invariance or backward determinism.
  The routing-tail replay and WGrad determinism tests passed on SM107.
  The forward goldens cover only batch-invariant mode.
- Attention gate + quantize decode step (`AttentionGateQuantDecode`): no
  determinism switch and no numerics knob. The kernel has no reduction, so a
  row's bytes are a function of its own operand values and of the scale: a
  row alone equals the same row inside a call of up to 8192 rows, at any
  position and among any neighbours. Both knobs (`THREADS`, `PDL_RELEASE`)
  and the thread-count pick write the default's bytes; the release is
  checked with no dependent grid on the stream. SM103 is verified on cc 10.3
  (a GB300, 152 SMs) and SM107 on cc 10.7 (a VR200-class part, 212 SMs),
  each with its own committed goldens (calls of 3 and 19 rows). The calls
  above 160 rows are covered by the suite's row-ceiling cells, which ran on
  cc 10.0, cc 10.3 and cc 10.7 under runtimes that have no committed set:
  their bytes are held to the reference, to their replays and to the row
  alone, not to a golden. cc 10.0 has no golden set, so SM100 is
  unverified (the entry admits compute capability 10.x, and the kernel's
  rendering is pinned for the `sm_100a`, `sm_103a` and `sm_107a` targets).
  SM90 and SM120 are declined by type. The bytes follow the
  installed CuTe DSL's lowering of the exponential: the status holds on a
  fixed runtime, and a golden recorded on one runtime does not qualify
  another.
- Attention gate + row quantize decode step (`AttentionGateRowQuantDecode`):
  no determinism switch and no numerics knob. By construction a row's bytes
  -- its codes and its one scale -- are a function of its own `(attn, gate)`
  values on one runtime: a thread block reads its own row of each input, the
  one reduction, the row maximum of magnitudes of the gated values, never
  leaves the row's thread block and is exact in any order, and the launch
  knobs (`pdl`, `pdl_release`), the row strides of the inputs and the owner
  of an output enter no value. The gated value goes through two approximate
  instructions (`ex2.approx.f32`, `div.full.f32`), so the bytes follow the
  build's assembler and the part: the status is one of a fixed runtime, equal
  bytes across DSL versions or GPU architectures are not claimed, and a
  golden recorded on one runtime does not qualify another. The status covers
  rows without a NaN or an infinity in `attn` and without a NaN in `gate`:
  such a row has unspecified bytes and leaves every other row as it is.
  SM100 is verified on cc 10.0 (148 SMs) with the committed goldens of that
  one runtime, recorded under CuTe DSL 4.8.0 and checked under both of its
  compiler flavours. SM103 and SM107 are verified on cc 10.3 (a GB300, 152
  SMs) and cc 10.7 (a VR200-class part, 212 SMs): replay, batch invariance
  and locality, and two goldens committed for one runtime of each class,
  recorded on an aarch64 host under CuTe DSL 4.8.0 compiling with CUDA 13.4.
  The entry admits compute capability 10.x, the
  kernel compiles for the `sm_100a`, `sm_103a` and `sm_107a` targets, and
  cc 10.7 needs the DSL's CUDA 13 compiler flavour. SM90 and SM120 are
  declined by type. A thread block is 768 threads and the kernel as compiled
  by CuTe DSL 4.8.0 uses 25 registers per thread, so by the thread limit two
  thread blocks share an SM: a part of 148 SMs holds 296 rows per scheduling
  wave, and no served row count (at most 160) crosses a wave there. The suite
  therefore claims no crossed wave boundary; its cells under side-stream
  contention are the coverage of thread blocks that run beside other work,
  and the kernel holds no state between thread blocks. That occupancy is
  computed from the compiled kernel and is unverified on a device. No
  backward entry point exists.
- FP8 projection for decode rows (`Fp8ProjectionDecode`): no determinism
  switch. The result bytes are a function of
  `(geometry, split_k, scale_form)` on one
  runtime: the number of K slices is fixed when the entry is built (given, or
  a function of the geometry alone -- never of the row count or of the part),
  and every other knob, including the pick per row count and part and the
  order in which the epilogue releases the tensor memory, is a performance
  form that writes the same bytes. A row's bytes alone equal its bytes among
  up to 32 rows at any position, across the 8- / 16- / 32-row token tiles; the
  kernel is specialised on the row count, so replay and batch invariance are
  verified at every row count 1 .. 32 of each served class
  (`ProjectionGeometry(4608, 8192)` at split 4 and at split 2,
  `ProjectionGeometry(8192, 2048)` at split 2, `ProjectionGeometry(5120, 6144)`
  at split 4 and at split 2, `ProjectionGeometry(16384, 5120)` and
  `ProjectionGeometry(14336, 5120)` at split 1). Another split is another byte
  class and another entry; the status holds per entry. The evidence differs by
  class. `ProjectionGeometry(4608, 8192)`, `ProjectionGeometry(8192, 2048)`,
  `ProjectionGeometry(16384, 5120)` and `ProjectionGeometry(14336, 5120)` are
  verified on cc 10.0 (148 SMs), cc 10.3 (a GB300, 152 SMs) and cc 10.7 (a
  VR200-class part, 212 SMs). `ProjectionGeometry(5120, 6144)` is verified on
  cc 10.0 only: the entry admits it on cc 10.3 and cc 10.7, where its replay
  and batch-invariance cells have passed inside one session of the whole
  suite and no golden of it is committed; its status there is left
  Unverified until that class has a record of its own. Goldens are committed
  for one cc 10.0 runtime (all seven classes),
  for two cc 10.3 runtimes (the first three classes on one, the classes of
  `ProjectionGeometry(16384, 5120)` and `ProjectionGeometry(14336, 5120)` on
  the other) and for one cc 10.7 runtime (those two classes); where a runtime
  has no file of a class the status rests on the replay and batch-invariance
  cells and the golden comparison is not covered. The per-channel-row scale form
  (`scale_form="per_channel_row"`: one fp32 scale per weight row times one per
  activation row, the product formed first in fp32, then the sum times it) is
  another numerics attribute fixed when the entry is built, and five more
  classes: `ProjectionGeometry(5120, 10240)` at split 2,
  `ProjectionGeometry(14336, 5120)` at split 1, `ProjectionGeometry(5120, 6144)`
  at split 2, `ProjectionGeometry(34816, 5120)` at split 4 and
  `ProjectionGeometry(5120, 17408)` at split 2. A row brings its own scale
  wherever it is placed, so the batch-invariance statement is the same one.
  The replay, batch-invariance and golden cells of these five classes are in
  the suite. The five classes are verified on cc 10.0 (148 SMs, one
  visible device), with CuTe DSL 4.8.0 compiling with CUDA 13.4 and with its
  CUDA 12.9 compiler flavor: replay and batch invariance at every row count
  1 .. 32, and fifteen goldens (five classes at three token tiles) committed
  for that one cc 10.0 runtime and compared strictly under both flavors. They
  are verified on cc 10.3 (a GB300, 152 SMs) and cc 10.7 (a VR200-class
  part, 212 SMs) too, on aarch64 hosts with CuTe DSL 4.8.0 compiling with
  CUDA 13.4: the same cells, and fifteen goldens committed for one runtime
  of each of the two, whose operand and result hashes equal those of the
  cc 10.0 files. Another DSL version was not run with the form, its CUDA 12.9
  compiler flavor was run on cc 10.0 alone, and on a runtime other
  than the recorded ones the golden comparison is not covered. More than 32
  rows, up to 8,192, run a grid of 32-row token tiles in one further
  rendering whose row count is a launch argument. Every thread block of the
  grid computes one token tile of one K slice as in a call of 32 rows and
  nothing is reduced across token tiles, so a row's bytes in a grid are its
  bytes in a call of one token tile. The suites replay such grids and
  compare every row with a call of one token tile at sampled row counts
  33 .. 8,192; no golden is recorded for a grid. That comparison and the
  replay were run at all twelve classes on cc 10.0, cc 10.3 and cc 10.7. No
  backward entry point exists. SM90 and SM120 are declined by type.
- Add + RMSNorm + quantize decode step (`AddNormQuantDecode`): no
  determinism switch and no numerics knob. A row's sum of squares is one
  fixed tree whose shape is a function of `hidden` alone (a fused chain over
  a thread's eight elements, a butterfly over a warp's lanes, a butterfly
  over the warps) -- never of the row count, of the part or of a knob -- and
  nothing of another row enters a row's thread block. A row alone writes the
  bytes it writes inside a call of up to 8192 rows, at any position and among
  any neighbours: the residual update, the bf16 output, the codes and the
  row's NVFP4 block scales (a block scale's position in the 128 x 4 scale
  layout follows the row index; its value does not). The per-row FP8 form
  (`quant="e4m3_row"`) adds the row's largest magnitude -- a maximum, exact
  in any order -- and writes one FP32 scale per row at the row's index. The
  output set (`bf16`, `store_residual`), the launch knobs (`pdl`,
  `pdl_release`) and the owner of an output write the same bytes. SM100 is
  verified on cc 10.0 (148 SMs)
  with the committed goldens of that one runtime, under both compiler
  flavours of CuTe DSL 4.8.0; the per-row FP8 forms ran there with the
  others, and two of the eight goldens are theirs. On cc 10.3 (a GB300, 152
  SMs) and cc 10.7 (a VR200-class part, 212 SMs) the per-row FP8 forms are
  verified: replay and batch invariance with the suite, and their two
  goldens committed for one runtime of each class, recorded on an aarch64
  host under CuTe DSL 4.8.0 compiling with CUDA 13.4. The other forms have
  no committed golden on those two runtimes (their replay and
  batch-invariance cases ran there), so SM103 and SM107 are unverified at
  them. The entry admits compute capability 10.x,
  the kernel's rendering is pinned for the `sm_100a`, `sm_103a` and
  `sm_107a` targets, and cc 10.7 needs the DSL's CUDA 13 compiler flavour.
  SM90 and SM120 are declined by type. The bytes follow the part's
  approximate reciprocal square root and approximate reciprocal: the status
  holds on a fixed runtime, equal bytes across GPU architectures are not
  claimed (an NVFP4 code at an exact rounding tie under a block scale that is
  not a power of two follows the approximate reciprocal), and a golden
  recorded on one runtime does not qualify another. No backward entry point
  exists.
- Norm pair + quantize decode step (`NormPairQuantDecode`): no determinism
  switch and no numerics knob. Per half, a row's sum of squares is the fixed
  tree of the add + RMSNorm + quantize decode step (a fused chain over a
  thread's eight elements, a butterfly over a warp's lanes, a butterfly over
  the warps: a function of `hidden` alone); the row maximum of magnitudes
  over both normalized halves is exact in any order; every step behind it
  (two correctly rounded divisions, one maximum, one multiplication and one
  nearest-even conversion per element) is exactly specified; and nothing of
  another row enters a row's thread block. So a row's codes and its one scale
  are a function of the row's values, the two weights and `eps`: by
  construction a row alone writes the bytes it writes inside a call of up to
  1024 rows, at any position and among any neighbours, and the launch knobs
  (`pdl`, `pdl_release`), the row stride of `a` / `b` and the owner of an
  output write the same bytes. SM100 is verified on cc 10.0 (148 SMs) with
  the committed goldens of that one runtime, under both compiler flavours of
  CuTe DSL 4.8.0. SM103 and SM107 are verified on cc 10.3 (a GB300, 152
  SMs) and cc 10.7 (a VR200-class part, 212 SMs): replay, batch invariance
  and locality with the suite, and two goldens committed for one runtime of
  each class, recorded on an aarch64 host under CuTe DSL 4.8.0 compiling
  with CUDA 13.4. The entry admits compute capability 10.x, the kernel's
  rendering is pinned for the `sm_100a`, `sm_103a` and `sm_107a` targets, and
  cc 10.7 needs the DSL's CUDA 13 compiler flavour. SM90 and SM120 are
  declined by type. The status covers
  finite rows: a row whose normalized values hold a NaN or an infinity has
  unspecified bytes and leaves every other row as it is. The bytes follow the
  part's approximate reciprocal square root: equal bytes across GPU
  architectures are not claimed, and a golden recorded on one runtime does
  not qualify another. No backward entry point exists.
- Gated RMSNorm + quantize prefill step (`GatedNormQuantPrefill`): no
  determinism switch and no numerics knob. A head's sum of squares is one
  fixed tree of 128 leaves inside the row's thread block (explicitly rounded
  squares, a balanced tree over a thread's eight elements, a butterfly over
  the sixteen lanes of the head); every step behind it is one fixed chain
  (the mean and `eps` in one fused step, the approximate reciprocal root,
  three multiplications, the gate's approximate exponential and correctly
  rounded division, one rounding to bf16, one correctly rounded reciprocal of
  the static scale, one multiplication and one nearest-even conversion per
  element); and nothing of another head or row enters a head's lanes. So an
  element's bytes are a function of its head's values of `o`, its own `z` and
  weight, `eps` and the scale: by construction a row alone writes the bytes it
  writes inside a call of up to 16384 rows, at any position and among any
  neighbours, and the row stride of `o` / `z` and the output set (`bf16`)
  write the same codes. The bytes are those of the fused decode step
  (`GdnDecodeFused`) on the same operands, which the suite compares on the
  device. SM100 is verified on cc 10.0 (148 SMs) with the committed goldens
  of that one runtime, under the CUDA 13 compiler flavour of CuTe DSL 4.8.0.
  cc 10.3 and cc 10.7 have not been run, so SM103 and SM107 are unverified:
  the entry admits compute capability 10.x, the kernel's rendering is checked
  for the `sm_100a`, `sm_103a` and `sm_107a` targets, and cc 10.7 needs the
  DSL's CUDA 13 compiler flavour. SM90 and SM120 are declined by type. The
  status covers finite values: a head of `o` that holds a NaN or an infinity
  is outside the arithmetic (NaN outputs, or a NaN at the infinity and signed
  zeros beside it) and leaves every other head and row as it is. The bytes
  follow the part's approximate reciprocal square
  root and approximate exponential: equal bytes across GPU architectures are
  not claimed, and a golden recorded on one runtime does not qualify another.
  No backward entry point exists.
- SwiGLU FP4 gate / up product for decode rows (`SwigluFp4Decode`): no
  determinism switch and no numerics knob. The kernel has no split and no
  reduction across rows: an output element is one fp32 chain in ascending K,
  and a block scale is a function of its own row's 16 channels (the two lanes
  that own a block exchange under a mask of one token's lanes). A row's packed
  codes and block scales alone equal its bytes among up to 64 rows at any
  position, across the 8- / 16- / 32- / 64-token tiles; one compiled kernel
  per token tile serves every row count the tile holds, and replay and batch
  invariance are verified at every row count 1 .. 64 of both served
  geometries (`SwigluGeometry(5120, 17408)`, `SwigluGeometry(5120, 128)`).
  More than 64 rows, up to 8,192, run several 64-token tiles of the same
  compiled kernel; a row's bytes there are its bytes in a call of one token
  tile, which the suites compare at sampled row counts 65 .. 8,192 together
  with a replay; no golden is recorded for such a call. That comparison and
  the replay were run at both geometries on cc 10.0, cc 10.3 and cc 10.7.
  Every config field (the token tile, the pre-wait stages, the L2 policy, the
  grid cap, the launch attribute) writes the same bytes. SM100 is verified on
  cc 10.0 (148 SMs) with the committed goldens of that one runtime, under the
  CUDA 13.4 compiler of CuTe DSL 4.8.0; an older DSL compiler is declined by
  name. cc 10.3 and cc 10.7 have not been run, so SM103 and SM107 are
  unverified: the entry admits compute capability 10.x and the kernel's
  rendering is pinned for the `sm_100a`, `sm_103a` and `sm_107a` targets.
  SM90 and SM120 are declined by type. The bytes follow the part's
  approximate exponential, division and reciprocal: the status holds on a
  fixed runtime, equal bytes across GPU architectures are not claimed, and a
  golden recorded on one runtime does not qualify another. No backward entry
  point exists.
- Attention preparation decode step (`AttentionPrepareDecode`): no
  determinism switch and no numerics knob. A head row's sum of squares is one
  fixed tree whose shape is a function of the head width alone (a fused step
  over a thread's two elements, a butterfly over a warp's lanes with the
  offsets 16, 8, 4, 2, 1, a butterfly over the four warp sums) -- never of
  the token count, of the part or of a knob -- and nothing of another token
  or head enters a head row's thread block. A token alone writes the bytes it
  writes inside a call of up to 1024 tokens, at any place and among any
  neighbours: its `q_out` and `gate_out` rows and the K and V pool rows of its
  slot. Which pool rows a call writes follows the slot vector (a negative
  slot, a slot at or past the pools' capacity and a token past the vector's
  length write none) and never changes `q_out` or `gate_out`. The page size,
  the integer dtypes of the positions and the slots, the launch knobs (`pdl`,
  `pdl_release`) and the owner of an output write the same bytes. By the
  caller's contract two tokens of one call do not share a non-negative slot;
  a call that breaks it has two thread blocks writing one pool row, and the
  status does not cover it. SM100 is verified on cc 10.0 (148 SMs) with the
  committed goldens of that one runtime, under both compiler flavours of
  CuTe DSL 4.8.0. cc 10.3 and cc 10.7 have not been run, so SM103 and SM107
  are unverified: the entry admits compute capability 10.x, the kernel's
  rendering is pinned for the `sm_100a`, `sm_103a` and `sm_107a` targets,
  and cc 10.7 needs the DSL's CUDA 13 compiler flavour. SM90 and SM120 are
  declined by type. The bytes follow the part's approximate division and
  approximate reciprocal square root: the status holds on a fixed runtime,
  equal bytes across GPU architectures are not claimed, and a golden recorded
  on one runtime does not qualify another. No backward entry point exists.
- FP4 row quantization decode step (`RowQuantizeFp4Decode`): no
  determinism switch and no numerics knob. A block's bytes -- its eight code
  bytes and its one scale byte -- are a function of its sixteen values and of
  the global scale: one thread owns the whole block, and the kernel has no
  reduction across threads, no barrier and no shared memory. A row alone
  writes the bytes it writes inside a call of up to 8192 rows, at any position
  and among any neighbours: its codes and its block scales (a block scale's
  position in the 128 x 4 scale layout follows the row index; its value does
  not). The launch knobs (`pdl`, `pdl_release`) and the owner of an output
  write the same bytes. SM100 is verified on cc 10.0 (148 SMs) with the
  committed goldens of that one runtime, recorded under CuTe DSL 4.8.0 and
  checked under both of its compiler flavours; the suites also ran under both
  compiler flavours of CuTe DSL 4.8.1 with the same bytes. cc 10.3 and cc 10.7
  have no golden set (the suite ran there without the golden comparison), so
  SM103 and SM107 are unverified: the entry admits
  compute capability 10.x, the kernel's rendering is pinned for the
  `sm_100a`, `sm_103a` and `sm_107a` targets, and cc 10.7 needs the DSL's CUDA
  13 compiler flavour. SM90 and SM120 are declined by type. The 1024-row call
  crosses a scheduling wave on a part of at most 170 SMs and the 8192-row
  call crosses six to nine on every served part; the kernel holds no state
  between thread blocks. The
  codes follow the part's approximate reciprocal: the status holds on a fixed
  runtime, equal bytes across GPU architectures are not claimed (a code at an
  exact rounding tie under a block scale that is not a power of two follows
  the approximate reciprocal), and a golden recorded on one runtime does not
  qualify another. No backward entry point exists.
- FP8 row quantization decode step (`RowQuantizeFp8Decode`): no
  determinism switch and no numerics knob. The entry serves the widths 5120,
  10240 and 17408, each with its own thread plan (one, two and three passes of
  a row's thread block). A row's bytes -- its codes and its
  one scale -- are a function of its values: the one reduction, the row
  maximum of magnitudes, never leaves the row's thread block and is exact in
  any order, and every step behind it (two correctly rounded divisions, one
  maximum, one multiplication and one nearest-even conversion per element) is
  exactly specified. A row alone writes the bytes it writes inside a call of
  up to 1024 rows, at any position and among any neighbours. The launch knobs
  (`pdl`, `pdl_release`), the row stride of `x` and the owner of an output
  write the same bytes. The status covers finite rows: a row that holds a NaN
  or an infinity has unspecified bytes and leaves every other row as it is.
  SM100 is verified on cc 10.0 (148 SMs) at every served width with the
  committed goldens of that one runtime (two cases per width): the replay,
  batch-invariance, locality and golden cases ran there at widths 5120, 10240
  and 17408. The goldens were recorded under CuTe DSL 4.8.0, and both of its
  compiler flavours (CUDA 12.9 and CUDA 13.4) wrote their bytes at every
  served width. cc 10.3 and cc 10.7 have not been
  run, so SM103 and SM107
  are unverified: the entry admits compute capability 10.x, the kernel
  compiles for the `sm_100a`, `sm_103a` and `sm_107a` targets, and cc 10.7
  needs the DSL's CUDA 13 compiler flavour. SM90 and SM120 are declined by
  type. The 1024-row call crosses scheduling waves on every served part at
  every width (at width 17408 seven waves on 148 SMs, where one thread block
  occupies an SM); the kernel holds no state between thread blocks. No
  instruction of the chain is approximate, so the bytes are not expected to
  differ between GPU architectures; that is unverified until a second
  architecture has run, and a golden recorded on one runtime does not qualify
  another. No backward entry point exists.
- Row argmax decode step (`RowArgmaxDecode`): no determinism switch and no
  numerics knob. A row's result -- the lowest column of the row maximum, or
  the id table's element at that column -- is a function of the row's values
  and of the table. The op is exact (compares and bit copies, no arithmetic),
  so no association and no rounding can differ: the one reduction of the
  kernel, over the thread block of the row, returns the maximum and the lowest
  index that holds it in any order. A row alone gives the result it gives
  inside a call of up to 1024 rows, at any position and among any neighbours.
  The table kind (none, int32, int64) and the owner of the output change
  nothing but the result's dtype. SM100 is verified on cc 10.0 (148 SMs) with
  the committed goldens of that one runtime, recorded under CuTe DSL 4.8.0 and
  checked under both of its compiler flavours; the suites also ran under CuTe
  DSL 4.8.1 with the same results. cc 10.3 and cc 10.7 have not been
  run, so SM103 and SM107 are unverified: the entry admits compute capability
  10.x, the kernel's rendering is checked for the `sm_100a`, `sm_103a` and
  `sm_107a` targets, and cc 10.7 needs the DSL's CUDA 13 compiler flavour.
  SM90 and SM120 are declined by type. On cc 10.0 the driver reports two
  thread blocks of the kernel per SM, so a call of more than 296 rows crosses
  a scheduling wave on a 148-SM part (no other part was asked); the kernel
  holds no state between thread blocks. No backward entry point exists.
- DSA sparse attention backward and sparse indexer backward: set
  `deterministic=True`. Sparse attention backward requires unique active
  indices per query, except in SM90 plans without `cli_target` and in
  SM100/SM103 plans that store dKV in conflict-rank storage, which accept
  duplicate indices: BF16 H128 two-CTA plans and generic plans for which
  `deterministic_dkv_mode` selects records or the chain relay.
  With 32 heads on SM90, sparse indexer backward reproduces BF16 and FP32 dK
  for a fixed batch layout. Reordering query rows can change which dK plane
  accumulates each row. See the [Hopper replay tests](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md#hopper-compact-h32-sparse-indexer-backward).
- On SM90, the default `deterministic_dkv_mode='records'` uses four
  conflict-rank planes: the queries that select a KV row are ranked in query
  order, rank `r` adds to plane `r % 4` after rank `r - 4` publishes a
  column-phase ticket, and a query's head tiles follow each other on its
  plane. One launch claims `(query, head tile)` items in order, so it needs
  no co-resident wave or cooperative launch. An explicit
  `deterministic_relay_cluster_size` selects the shard relay instead. H100 SXM
  BF16 H64/D512 and D576 high-conflict replay/reference and changed-input CUDA
  Graph replay are verified for this schedule. The row-wise reduction adds
  only the planes reached by each KV row, in ascending plane order. Plane
  assignment follows query order, so dKV stays batch dependent and the
  SM90 BF16 status stays **Replay only**.
  Duplicate active indices within one query are supported except with
  `cli_target`. With the default dKV dtype, FP16 and other SM90 head-count
  and dimension combinations remain unverified for this records path.
- With FP32 dKV on SM90, both `records` and `shards` repeat for a fixed layout
  at H64 with BF16 D512 or FP16 D576. The output dtype preserves the selected
  accumulation order. Moving a sequence can change which planes receive its
  dKV contributions and which lanes reduce its shared dSink.
  Only ordinary backward can accumulate directly into the FP32 output.
  Its atomic updates have no guaranteed order.
- On SM100/SM103, `deterministic_dkv_mode` selects the sparse attention
  backward dKV storage: `'records'` (default; conflict-rank storage where it
  fits the shard, relay or private-plane layout, that layout elsewhere),
  `'chain'`, or `'shards'`. Each mode is repeatable. The modes round dKV
  differently; generic M64 plans give the same dSink bytes under every mode.
  With any mode, as with the shard layouts alone, dKV is not batch invariant
  once a batch spans several waves: the layout, its waves and its plane or
  shard count follow the batch's query and KV extents. Forward results, dQ
  and, for generic M64 plans, dSink keep their bytes while the batch keeps the
  plan's layout. H128 two-CTA plans sum dSink in an order that follows query
  positions, and H128 D576 plans with top-k 1024 or wider sort each query's
  rows by ranges of the batch's KV extent, which also changes dQ. SM107 plans
  keep the shard and relay layouts: `'records'` runs as `'shards'` and
  `'chain'` is rejected.
  For H96 and H128 D576 on SM100/SM103, use `deterministic=True` for
  repeatable gradients. The default backward path uses unordered atomic
  additions for dKV.
  SM100-family D512 and D576 plans can also write FP32 dKV.
  The output dtype preserves the selected accumulation order.
- QSA backward (`qsa_backward`, `qsa_indexed_backward`): set
  `deterministic=True` and reuse the forward `out` and `lse`. `dq`, `dk` and `dv` then repeat for fixed inputs and a
  fixed packed layout: every FP32 accumulation adds in an order the layout
  fixes. The bytes change with the packed layout (key tiles, query groups,
  query ranges and KV passes are positions in the packed buffer), with
  `max_seq_len` and with the GPU's SM count. Every
  document must use one four-token block grid, and a row must not repeat a
  block. With K/V longer than Q the bytes also follow the first query's key
  position. Qwen4's 8Q/1KV and 16Q/2KV geometries have fixed-layout replay
  coverage on SM90 and SM100, including packed sparse backward and queries
  behind longer K/V. Replay on SM103 and SM107 is unverified for these
  geometries.
- Dense indexer backward exposes no determinism switch. On SM90, synchronizing
  the partial K tile makes its rows visible to the consumers. It does not
  impose an order on dK contributions from different queries.
- CSA compressor forward and dKV/dScore use fixed orders. Complete backward
  determinism requires `deterministic=True`, caller-owned workspace on the class API,
  and a prepared plan before CUDA Graph capture; the default dAPE path uses FP32
  atomics. On SM100 and SM103, deterministic backward fixed-sequence batch comparisons
  cover ratios 2, 4, and 128, both overlap forms, scalar and wide generic layouts, both
  ratio-128 head dimensions, reordered and duplicated sequences, changed neighbors,
  and a ratio-128 schedule-boundary crossing. Forward passes the same comparisons except
  for the ratio-128 `coff=2`, head-dimension-512 small/default schedule boundary: SM100 CI
  observed a one-byte output difference when the fixed sequence moved from the small
  batch schedule to the default schedule. Forward is therefore Replay only. Replay and
  committed goldens cover the generic ratio-2, generic ratio-4 overlap, and dedicated
  ratio-128 numerical paths. SM90 and SM107 remain unverified for batch invariance.
  Ratio-128 backward plans compile only the schedule selected for their declared
  compressed-row capacity. Each batch layout must fit the device's shared-memory
  limit; an unsupported layout is a coverage gap, not a determinism failure.
- `sdpa_mxfp8(causal_exclude_own_block=32)`: no determinism switch. Every plan is repeatable. PackGQA does not change a row's bytes. A split-KV plan adds its per-split partials in a fixed order, so its bytes follow the split count; the heuristics choose that count from the launch grid (on B200 only a single sequence at one or two KV heads splits), so a row keeps its bytes across batches while the plan keeps its split count. The option is forward-only: `sdpa_mxfp8_backward` refuses it, so there is no bprop row. It is served by the SM100/SM103 MXFP8 D128 kernel only; SM90 and SM107 decline it. Rows 0-31 keep no key and return O = 0 and Stats = -inf, which the tests accept as the declared sentinel.
- MXFP8 indexer forward uses E8M0 block scales, one scale per 32 values.
  NVFP4 indexer forward reads packed E2M1 Q/K with non-negative E4M3 block
  scales, one per 16 values; the per-tensor global decode scales are folded
  into `sm_scale`, a launch argument, so they do not change the plan.
  The Hopper FP8 path uses FP32 token/head scales. Indexer forward returns
  FP32 scores; the Hopper FP8 path also returns FP32 LSE.
- SM90 combined Indexer Forward + Top-K requires packed THD, ratio 4, head
  dimension 128, 64 query heads per single KV head, and `deterministic=True`
  for the documented tie policy. Its indices, logits, optional selected-logit
  softmax, and optional LSE passed SM90 replay, batch reorder/duplication,
  changed-neighbor isolation, and exact-tie tests.
- The prepared SM90 Indexer Forward + Top-K plan has the same numerical and
  shape limits as that combined path and also requires caller-owned outputs
  and candidate workspace. Its retained scorer and radix Top-K artifacts pass
  direct fixed-input replay, packed batch reorder/duplication, changed-neighbor
  isolation, independent reference checks, and changed-metadata CUDA Graph
  replay. It is a forward-only execution surface; there is no corresponding
  prepared backward API. Other architectures are rejected by contract.
- DSA sparse attention forward/backward accepts FP16/BF16 inputs. FP8/MXFP8
  inputs are unsupported on all listed GPUs.
- DSA sparse/dense indexer backward requires BF16 Q/K/weights and supports
  BF16 or FP32 dK. FP8/MXFP8 inputs are unsupported on all listed GPUs.
- Block-sparse attention blk64: no determinism switch. The rows cover
  `sparse_block_size=64` with head dimension 128, MHA and BHSD tensors: fixed
  and variable block counts (`q2k_block_nums`; empty query blocks with
  `allow_empty_block_nums=True` give O = 0 and LSE = -inf), partial KV blocks
  (`block_sizes`), a KV length that is not a multiple of 64 (`block_sizes`
  marking the final block, as the API requires) and `kv_splits=2`; every
  forward configuration is measured for repeatability and for batch
  invariance in each datatype its row supports. SM90 requires `S_q` to be a
  multiple of 64. The forward computes each query tile in one CTA with no
  cross-CTA reduction (split KV combines FP32 partials in a fixed order). The
  backward (BF16 only) reduce-adds dQ in FP32 across the CTAs of a query
  block's KV blocks; dK/dV are reduce-added the same way through the FP32
  workspace (several query groups or a KV tail) and by the
  paired-KV kernel's later arrivers; and the K-to-Q CSR build orders each KV
  block's query list with an atomic cursor, so even the direct dK/dV stores of
  the single-group route accumulate in a call-dependent order. dQ, dK and dV
  are therefore not repeatable on any route, as `bsa.md` documents for its FP32
  atomics; an empty query block's dQ is zero. One narrow, verified exception on
  SM90: with prepared metadata (`block_sparse_attention_backward_metadata`,
  SM90 only) the single-group, whole-block route builds its CSR once and its dK
  and dV replay bitwise while dQ still differs; this does not raise the row's
  status. GQA/MQA, head dimensions 64 and 96, BSHD, the blk128 paths, KPage and
  FP8 are outside these rows.
- Use a compatible CuTe DSL runtime, including `sm_107a` support for SM107.

Linear-attention backends other than FROST and SM90 `gdn_hopper_cuda`, FP16 indexer inputs, MXFP4, paged indexer,
separate Top-K generation, THD dense indexer backward, score recompute,
pooled DSA, distributed execution, and the block-sparse attention blk128,
KPage and FP8 paths are outside this status page's scope.

See the [test report](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md)
for the covered configurations, validation runtimes, and supporting measurements.


The D512 per-tensor FP8 backward pair uses fixed query/key owners and reduces
GQA heads in ascending order. Its bounded dense BSHD suite preserves all FP8
payloads, scalar scales, O, Stats and upstream gradients across batch changes;
it compares dQ/dK/dV bytes and whole-batch Amax reductions. Cases include
left windows, repeated/reordered/duplicated batches through 129 requests and
changed-input CUDA Graph replay. The deterministic flag selects the same
arithmetic. For non-reciprocal S scales, dS uses unscaled probabilities;
the S scale pair applies to the dV path. This qualification does not add
MXFP8 or packed backward support.

The D512 MXFP8 backward pair uses the same fixed owner order, consuming
canonical E8M0 scale bytes and independently quantized columnwise payloads.
Its FP16/BF16 checks preserve these exact bytes across singleton, reordered,
duplicated and129-request batches, then mutate dO and a canonical scale
atom after CUDA Graph capture. Four runtime goldens cover SM100 and SM107;
SM103 execution remains unverified. The deterministic flag does not select
a different reduction. THD and other unsupported graph forms are unchanged.

The SM90 D64 / D128 / D192-V128 / D256 half-precision backward chain (`sdpa_bwd_sm90`) owns dK and
dV per key tile and reduces every query tile's dQ over its key tiles in index
order through per-tile turn counters when `use_deterministic_algorithm=True`. The
default request adds dQ as staged, so its dQ bytes may vary between runs while dK
and dV still repeat (each key tile owns its rows). Repeatability (deterministic request): dQ / dK / dV bytes are compared
across repeated executions with a poisoned workspace on causal and unmasked MHA
and GQA graphs at D64, D128, D192-V128 and D256, including grids beyond one CTA wave, and across
CUDA Graph replays for causal GQA at D128 and D256. At D256 each 128-column head-dim half keeps its own turn
counters, so the order holds per half. Batch invariance: the same bytes are
compared across reordered and duplicated batches and against the sequence
declared alone, in eight cells: BF16 D128 causal GQA, FP16 D64 unmasked MHA,
BF16 D64 causal MHA, FP16 D128 unmasked GQA, BF16 D192-V128 causal GQA,
FP16 D192-V128 unmasked MHA, BF16 D256 causal GQA and FP16 D256 unmasked MHA. Rectangular bottom-right causal
GQA also preserves all three gradients across the same batch changes at FP16 D64
and BF16 D128. The D128 case passes changed-gradient CUDA Graph replay under
the deterministic request.

## Split-combine zero-weight qualification

The grid and lean-walk split-combine components preserve repeatability and
batch invariance for the tested FP32 partials with FP16/BF16 outputs on
SM100, SM103 and SM107, at fixed reducer form and split count. Coverage
includes discarded NaN/infinite payloads whose finite partial LSE produces
a zero weight, empty rows, cross-chain/round rescaling, multiple CTA waves
and changed-input CUDA Graph replay. Runtime-specific goldens check O and
LSE. This component qualification does not establish an attention producer's
or backward kernel's determinism, or identity across forms or split counts.

## SM80 forward bodies on later parts

Engine `sdpa_fwd_prefill_sm80_later_parts` runs the SM80 half forward bodies
compiled for cc 9.0, 10.0, 10.3, 10.7, 12.0 and 12.1. The packed THD graph
suite of the SM80 row runs through it on cc 9.0, 10.0, 10.3, 10.7 and 12.0.
Its replay cases run one plan again after the inputs change, at positive,
zero and negative `attn_scale` and with independent port pitches, and compare
each result with a reference within numerical tolerances; they do not compare
the raw bytes of same-input runs, so repeatability is unverified for this row.
cc 12.1 is a target of the row; its execution is unverified. Batch invariance
is not claimed for this row.

## SM80 SDPA sink qualification

Native FP16/BF16 THD forward with FP32 attention sinks supports repeatability
and batch invariance on SM80 for the tested D64 causal/window configurations,
with dense and paged K/V, unpacked, with PackGQA, and with PackGQA at a fixed
split3. This qualification uses a fixed GPU and runtime;
it does not imply identical bytes across GPU or software versions. Detailed
coverage is recorded in the determinism test report.

Native SM80 dense-query split-KV forward is also repeatable and batch invariant
for the tested D128 and D512 FP16/BF16 configurations with fixed split counts.
The checks include padded lengths, sinks, causal windows, reordered/duplicated
batches and changed neighbors under CUDA Graph replay. O and FP32 Stats are
compared byte for byte. This is forward-only qualification of this fixed
GPU/runtime; THD split-KV is covered by the sink qualification above, and
cross-runtime identity is not claimed. A sink-free plan past 16 splits reduces its partials with the
decode-grid combine on a small grid and with the chain walk on a larger one.
The two store the same bytes, so the batch size may choose between them; the
tested sink-free D64 configurations at split 32 (16 x 16 tiles, no window,
S_q 17 and S_q 4, the latter taking different forms at batch 1 and batch 129)
pass the same checks.

The measured dense split coverage also includes small native tiles:
D64 at M16/N16, D128 at M16/N32 and M32/N16, and D256 at M16/N16,
in FP16/BF16 with fixed split3. These configurations preserve O/Stats bytes
under replay, batch reordering/duplication and changed neighbors. This
extends the tested forward configuration set; it does not require equality
between different tile sizes or split counts.

Dense-query native PackGQA forward is repeatable and batch invariant in the
tested FP16/BF16 D64, D128, D256 and D512 configurations, including head groups
that cross tile boundaries, unsplit and fixed-split plans. O and FP32 Stats
retain bytewise identity under replay, reordered/duplicated batches and changed
neighbors on the qualified A100 runtime. THD PackGQA is covered by the sink
qualification above; this forward result does not establish a backward or cross-runtime guarantee.

SM80 dense cumulative-length forward is repeatable and batch invariant for
FP16/BF16 D64, D256 and D576/V512, plus D128 with fixed split3, PackGQA and
sinks. This qualification covers O and FP32 Stats on A100 (cc 8.0), RTX A6000
(cc 8.6) and L40S (cc 8.9), including empty sequences, reordered and duplicated
batches, changed neighbors, and device-length changes under replay. Ordinary
and cumulative length forms produce identical bytes for the same plan settings.
Other architectures and dense paged cumulative lengths are
unsupported by this addition; the backward graph API does not expose these
cumulative-length attributes.

SM80 forward over E4M3 or E5M2 K/V under FP16/BF16 Q/O (`f16_k_prefetch`, D64
and D128, dense or paged BSHD Q, per-tensor `descale_k` / `descale_v`) is
repeatable and batch invariant for the tested configurations on A100 (cc 8.0)
and L40S (cc 8.9):
O and FP32 Stats keep their bytes under replay, reordered and duplicated
batches and changed neighbors, and equal the bytes of the same plan over K/V
widened to the Q dtype. The warm stress of its refilled raw FP8 ring
found no mismatch but is unverified, because its positive control needs SM90
or newer. cc 8.6 runs the same body and is unverified by this suite
([report](../../test/python/determinism_goldens/README.md#sm80-forward-over-fp8-kv-under-fp16--bf16-q--2026-12-24-pt)).

## SM90 batch-invariant SDPA forward

`pygraph.sdpa` with the `BATCH_INVARIANT` numerical note runs engine 20571 (`sdpa_fwd_sm90_bi`). A row's O and Stats
keep their bytes across the dense padded, THD ragged, dense-Q paged and THD-Q paged layouts, full prefill, chunked
prefill, decode and multi-token decode of the same token, permuted, isolated and duplicated batches, every plan the note
offers (PackGQA, scheduler order, the fused fold, the `KV_CHUNK_SPLIT` split placement with its ordered fixup, or the
dedicated D128 body's 128 x 128 placement for dense, uniform-length D128 prefill), repeated
launches and CUDA Graph replay, on H100 SXM and H200 (cc 9.0), for FP16 and BF16 at
D64, D128, (192, 128), D256 and D512, with request lengths that cross the class's 512-key chunks, sinks and a left window. Paged decode and multi-token decode
over pages of 1, 2 and 4 keys store the bytes page 16 stores, at D64, D128 and D256, under every plan and CUDA Graph
replay. Unused paged-pool rows hold NaN in these checks. Outputs stay within the usual tolerance of an FP64 reference.
E4M3 and E5M2 K/V under FP16 and BF16 Q/O at D64 and D128 (pages of at least 8 keys), with optional per-tensor
`descale_k` / `descale_v`, keep the same invariances on the H100 NVL (cc 9.0), and the D128 placement stores the same
bits for them. So do per-(token, KV head) `descale_k` /
`descale_v` over dense K/V and over paged K/V under dense or THD Q, and FP4_E2M1 K/V with E4M3 block scales and per-tensor
descales (D64 and D128, dense or paged K/V, plain or 4-token-swizzled V scales).

The class is defined per GPU architecture and software stack: bytes are not promised across other architectures or
across a change of the class. Positive `attn_scale` only; score-scale overflow is outside the class. Additive bias is
unsupported, and the split placement serves dense queries, and THD queries over paged K/V, up to D256. Backward graphs do not take the note.

## SM100 / SM103 batch-invariant SDPA forward

`pygraph.sdpa` with the `BATCH_INVARIANT` numerical note runs engine 20572 (`sdpa_fwd_sm100_bi`) on SM100 and SM103, and
engine 20573 (`sdpa_fwd_sm100_bi_swap`, the same class's swap-AB decode placement) for decode steps of at most 16 live
query rows over paged KV (32 with FP8 or NVFP4 K/V at D256, on its 32-row tile), engine 20578 (`sdpa_fwd_sm100_bi_quad`, its quadrant placement) for D64 steps of at most 32 live
query rows, and engine 20574 (`sdpa_fwd_sm100_bi_lookahead`) for D256 graphs the swap-AB placement does not take, and engines
20577 (`sdpa_fwd_sm107_bi`), 20584 (`sdpa_fwd_sm107_bi_lookahead`), 20585 (`sdpa_fwd_sm107_bi_swap`) and 20586
(`sdpa_fwd_sm107_bi_quad`), the same class and placements on the same kernels, on SM107. A row's O and Stats keep their bytes across the dense padded, THD ragged, dense-Q paged and THD-Q paged layouts, full
prefill, chunked prefill, decode and multi-token decode of the same token, permuted, isolated and duplicated batches,
every plan the note offers (PackGQA, scheduler order, the fused fold or the `KV_CHUNK_SPLIT` split placement with its
ordered fixup; on the swap-AB placement over 2 to 8 chunks and pages of at least 8 keys, also the split folded inside
one cluster launch, `CLUSTER_K_REDUCE=1`, on SM100 and SM107, declined on SM103), any SM count the planner reads, repeated launches and CUDA Graph replay, for FP16 and BF16 at D64 and
D128 and D256 (512-key chunks), with request lengths that cross the chunks, sinks and a left window;
D64 and D256 paged decode rows also keep their bytes across every plan, batch order, sub-batches and duplicates. Paged decode and multi-token decode over pages of 1, 2 and 4 keys, on SM100 / SM103 and SM107, store the bytes page 16 stores, at D64, D128 and D256, under every plan and CUDA Graph replay, with low-bit K/V as well on SM100 / SM103 (E4M3 with per-tensor or per-(token, KV head) descales, and NVFP4, at D64, D128 and D256; NVFP4 at D256 measured on SM100 only, SM103 admitted on the same kernel); so do D128 and D256 verify-width steps (up to 64 tokens) and chunked prefill, and low-bit K/V's verify-width steps and chunked prefill at D64 and D128, and at D256 their chunked prefill (under a left window too where the load warp copies the pages: FP8 at 1 key, NVFP4 at 1 and 2). Four-token steps at a group of 8 (32 live rows) with FP8 K/V (both descale forms) or NVFP4 K/V at D256, at page 16 and page 2, store the dense prefill's rows on the 32-row tile under every plan. Units of 9 to 16 live rows (multi-token decode unpacked, or packed GQA groups) run the swap-AB placement's 16-column tile and store the bytes every other plan stores, at pages 16 and 1. On SM100, NVFP4 K/V at D64, D128 and D256 and per-(token, KV head) FP8 descales at D256 over ragged K/V under THD Q (independent K, V and Q origins, poisoned gaps between sequences) store the dense prefill's rows in full prefill, chunked prefill and decode under every plan; SM103 is admitted on the same kernels. Unused paged-pool rows hold
NaN in these checks. A B200 (cc 10.0), a B300 (cc 10.3) and a Rubin part (cc 10.7) store the same bytes. Outputs stay within the usual
tolerance of an FP64 reference.

The class differs from the SM90 one and from FlashInfer's batch-invariant attention: bytes are not promised across
architecture families or across a change of the class. Positive `attn_scale` only; score-scale overflow is outside the
class. Additive bias, score side outputs, FP8 Q/O and D above 256 are unsupported; the per-row `key_mask` needs FP16 / BF16
K/V and runs on the engines and query layouts listed below; FP4_E2M1 K/V runs at D64, D128 and D256 (D256 on SM100 / SM103), and FP8 K/V at D64, D128 and D256 (per-(token, KV head) descales at D256 on SM100 / SM103); THD queries run the fused fold. Backward graphs do not take the note.

`batch_invariant="prefill_optimized"` on `pygraph.sdpa` selects a second class for prefill-only deployments (diffusion
LMs, scoring): each row folds its absolute 128-key tiles in ascending order in one CTA, with no 512-key chunk boundary
and no KV split. Engine 20583 (`sdpa_fwd_sm100_bi_multi_q`, the 2-Q prefill body) serves it at D64 and D128, and engine 20572
at D64 and D128; the swap-AB, quadrant and D256 lookahead placements decline it, as do `key_mask` and FP8 or FP4_E2M1 K/V. Within the class, O keeps its bytes across
dense and THD queries, paged and unpaged K/V, every plan, batch order, isolation, duplication and CUDA Graph replay.
The two classes are not bitwise compatible: rows of at most 512 keys store the same bytes in both, longer rows differ.
Pick one class per deployment. `batch_invariant=True` or the note alone is `"decode_optimized"`, the class above.

The per-row `key_mask` input (D64 and D128 on engines 20572 and 20573, D64 on 20578, D256 on 20573 and 20574, dense or padded
queries; D64 and D128 on 20572 and D256 on 20574 over THD queries; on SM107 D64 and D128 on 20577 over dense, padded or THD
queries, and on 20585 and 20586) keeps the same promise: a row walks the tiles its causal and padding bounds give it whatever its bits,
so a row's bytes depend only on its own key set, and a mask equal to the causal pattern stores the causal graph's bytes. THD
rows store the dense padded rows' bytes. Tested on cc 10.0 across every plan, phases, layouts, CUDA Graph replay and a keyless
row (`O = +0`, `Stats = -inf`), and with a left band bound and a sink (D64 / D128 / D256), where a row's
bytes depend on its key set ANDed with its window. The same holds for a key set with no causal edge and a window, spelled
as a bottom-right band whose right bound lies past every key (D64 / D128; D256 decode and verify rows). D256 prefill runs
`key_mask` on the lookahead pair (20574, the fused fold), whose rows store the swap-AB decode's bytes; the SM107 lookahead
(20584) declines it.

## SM120 batch-invariant SDPA forward

`pygraph.sdpa` with the `BATCH_INVARIANT` numerical note runs engine 20580 (`sdpa_fwd_sm120_bi`) on cc 12.0 and 12.1:
the general half body with its KV tile fixed at 128 keys and no KV split. A row's O and Stats keep their bytes across the
dense padded, THD ragged, dense-Q paged and THD-Q paged layouts, full prefill, chunked prefill, decode and multi-token
decode of the same token, permuted, isolated and duplicated batches, every plan the note offers (TILE_M 64 or 128,
PackGQA on dense queries, scheduler order), any SM count the planner reads, repeated launches and CUDA Graph replay, for
FP16 and BF16 at D64 and D128, bottom-right causal and unmasked (bidirectional), with request lengths that cross many
128-key tiles, sinks and a left window. Unused paged-pool rows hold NaN in these checks. Outputs stay within the usual
tolerance of an FP64 reference. Tested on an RTX PRO 6000 Blackwell Server Edition (cc 12.0, 188 SMs); SM121 (GB10) is
unverified.

The class differs from the SM90 and SM100 classes: bytes are not promised across architecture families or across a change
of the class. Positive `attn_scale` only. Additive bias, FP8 or mixed FP8 K/V, padded head envelopes, D other than 64 and
128, and split-KV are unsupported; with no split, a decode step over a long cache runs one CTA per (request, head) row
block. Backward graphs do not take the note.

## Batch-invariant forward with the deterministic backward

An RL trainer runs `pygraph.sdpa` with the `BATCH_INVARIANT` note (so its forward matches rollout) and feeds that
forward's O and FP32 Stats to `pygraph.sdpa_backward(use_deterministic_algorithm=True)`. No backward row takes the note,
so the pair's gradients are repeatable, not batch invariant.
[`test_sdpa_bi_fwd_det_bwd.py`](../../test/python/sdpa/frost/test_sdpa_bi_fwd_det_bwd.py) runs every plan the
deterministic backward offers on that forward's bytes. Each plan stores the same dQ / dK / dV bytes on every launch and
keeps one sequence's dQ / dK / dV bytes when the other sequences are redrawn. Its gradients match FP64. Cells: dense BSHD
(three sequences of 640 tokens) and packed THD (700, 257, 1 and 130 tokens), causal, 8 query and 2 KV heads, FP16 and
BF16, D64 / D128 / D256, with and without a sink. Tested on H200, B200, B300, GB300, VR NVL72 and GB10
([record](../../test/python/determinism_goldens/README.md#batch-invariant-forward-paired-with-the-deterministic-backward-2026-12-15-pt)).

Which plans serve the pair (cuDNN 9.30.0.26):

| Part | Dense, no sink | Packed THD, no sink | With a sink |
| --- | --- | --- | --- |
| SM90 | `sdpa_bwd_sm90`, backend engines 6 and 7 | backend engine 6 only | `sdpa_bwd_sm90` and backend engines 6 and 7 (dense), backend engine 6 (THD) |
| SM107 (cuDNN 9.29) | served (plans not logged in CI) | served (plans not logged in CI) | the FROST rows as without a sink, and backend engines 17 and 7 (dense), 17 (THD) |
| SM100 / SM103 | `sdpa_bwd_sm100_d128_pair` (D64 / D128), `sdpa_bwd_sm100_d256` (all three widths), backend engines 5 and 7 | `sdpa_bwd_sm100_d256` (all three widths), backend engine 5 | the same FROST rows as without a sink, and backend engines 5 and 7 (dense), 5 (THD) |

Gaps:

- **Sinks on the backend.** On engines 5, 6 and 7 (cuDNN 9.24.0.43 and 9.30.0.26) and on SM107's engines 17 and 7
  (cuDNN 9.27.0) dQ / dK / dV repeat but dSink changed between launches in every sink cell. A 20-launch probe on SM100
  (cuDNN 9.30.0.26) gave 20 different dSink byte patterns, within a relative 1e-6 of its magnitude. The backend's dSink
  repeats from cuDNN 9.30.0 (one byte pattern in 20 launches on engines 5 and 7 on SM100 and 6 and 7 on SM90, nightly
  builds 9.30.0.27 and 9.30.0.31). Below cuDNN 9.30.0 the frontend declines a deterministic backward with `dSink_token`
  on the backend, so only the FROST plans serve it; on cuDNN 9.30.0 and newer, the backend sink cells assert bitwise
  dSink replay alongside dQ / dK / dV. Backend packed THD with a sink has no plan below cuDNN 9.26. The FROST plans
  serve every sink cell their no-sink twin serves and repeat dSink ([dSink](#attention-sinks-in-the-frost-backward)).
- **SM90 packed THD.** `sdpa_bwd_sm90` serves dense graphs only, so packed THD runs on backend engine 6, which passes.
  With a sink this cell has no plan below cuDNN 9.30.0.
- **SM120 / SM121 packed THD.** FROST engine 20621 (`sdpa_bwd_sm120_f16_two_subgroup`) serves packed THD deterministic
  backward for `D_QK, D_V <= 256` with and without `sink_token` / `dSink_token` (using `dsink_pass`; wide `D > 256` and
  bias remain declined). Verified on cc 12.0 (RTX 5070 Laptop); cc 12.1 (GB10) is unverified. The backend has no
  deterministic THD backward on SM8x / SM12x. Dense cells pass on GB10 (cc 12.1, cuDNN 9.29); the backend sink cells
  skip below cuDNN 9.30.0 and assert bitwise dSink replay on 9.30.0 and newer.
- **SM107** passes at D64 and D128; D256 pairing is unverified. No deterministic FROST row serves packed THD at those
  widths, so THD runs on backend engine 17. The backend sink cells skip below cuDNN 9.30.0 and assert bitwise dSink
  replay on 9.30.0 and newer; the FROST sink cells repeat it.

## Attention sinks in the FROST backward

Every FROST backward row that takes `sink_token` / `dSink_token` (the SM80 and SM89 bodies, 20634, 20607, 20629,
20632, 20633, 20610, 20638 and 20621 for THD `D <= 256`) computes dSink under `use_deterministic_algorithm` in one fixed-order pass after its main kernels
([support](../../python/cudnn/sdpa/frost/support/README.md#attention-sinks-in-the-backward)). dQ / dK / dV keep the
row's own guarantees. dSink then stores the same bytes on every launch with the same inputs. It sums over every
sequence, so it is not batch invariant. Without the flag the SM90 / SM100 / SM107 / SM120 (THD 20621) rows still use the pass, and the SM80
and SM89 chains add dSink with one atomic per batch and head, which does not repeat: an A100 probe (B=8, cuDNN 9.30.0.26) gave 16 different dSink
byte patterns in 20 launches of `sdpa_bwd_sm80_f16_two_subgroup` with the deterministic flag set.
[`test_sdpa_bwd_dsink_repeat.py`](../../test/python/sdpa/frost/test_sdpa_bwd_dsink_repeat.py) runs every FROST plan on
dense BSHD and on packed THD with gaps of garbage between sequences, at D128 and D256: dSink within a relative 1e-2 of
FP64 and the same dQ / dK / dV / dSink bytes on four replays
([record](../../test/python/determinism_goldens/README.md#dsink-of-the-frost-backward-2026-12-15-pt)).

## SM90 D512-body additive-bias forward

FP16/BF16 dense forward on the SM90 three-WG D512 body (engine 20540) with an
FP32 or matching-input bias is repeatable and batch invariant for the tested
D128 and D256 configurations, unmasked and top-left causal. O and FP32 Stats
keep their bytes across fresh outputs, isolated, reordered and duplicated
batches, changed neighbors and CUDA Graph replay on H200 (cc 9.0), with partial
query and key tiles, a bias row pitch wider than S_kv and an empty row. The
per-KV-tile bias refill passes sustained warm stress.

This covers dense, unpaged, unsplit, unpacked forward. D512 with a bias, other
runtimes and cross-GPU byte identity are unverified; bias backward is
unsupported. The bias-free specializations of this body compile to identical
PTX, so their earlier results are unchanged.

## SM90 dedicated D192/V128 forward

FP16/BF16 dense forward on the SM90 dedicated D192/V128 template (engine 20579) is
repeatable and batch invariant for the tested configurations, unmasked and
top-left causal, with GQA 4. O and FP32 Stats keep their bytes across fresh
outputs under concurrent GPU work, isolated, reordered and duplicated batches,
changed neighbors and CUDA Graph replay on H200 (cc 9.0), with partial query and
key tiles of the 128 x 96 tile. With per-request Q/KV lengths over NaN padding the
same properties hold on H100 NVL (cc 9.0). The record is one work tile per CTA. No golden is
recorded, and other runtimes and cross-GPU byte identity are not claimed.

## SM90 dedicated D128 additive-bias forward

FP16/BF16 dense forward on the SM90 dedicated D128 template (engine 20541) with a
bias in the Q/K/V dtype is repeatable and batch invariant for the tested
configurations, unmasked and top-left causal, on the persistent record the
adapter ships. O and FP32 Stats keep their bytes across fresh outputs,
isolated, reordered and duplicated batches, changed neighbors and CUDA Graph
replay on H200 (cc 9.0), with partial query and key tiles, a bias row pitch
wider than S_kv and an empty row. The per-KV-tile TMA refill of each compute
warpgroup's bias slot passes sustained warm stress.

This covers dense, unpaged, unsplit, unpacked forward. An FP32 bias is served
by the D512 body, not this owner. Other runtimes and cross-GPU byte identity
are unverified; the forward checks do not cover backward. The bias-free specializations of
this template compile to identical PTX, so their earlier results are unchanged.

## SM100 additive-bias and KV-mask forward

FP16/BF16 dense forward on the SM100 D128 multi-Q, D192/V128 multi-Q and D256
lookahead bodies (engines 20535, 20531, 20519) with a bias in the Q/K/V dtype is
repeatable and batch invariant for the tested unmasked configurations; BF16
with a boolean per-key KV mask, alone and under a bias, for the tested top-left
causal configurations; BF16 with an FP32 bias for the tested unmasked
configurations at D128, D192/V128 and D256. O and FP32 Stats keep their bytes across fresh outputs,
isolated, reordered and duplicated batches, changed neighbors and CUDA Graph
replay on SM100 (cc 10.0), with partial query and key tiles, a bias row pitch
wider than S_kv and an empty row. Each softmax lane reads its bias row from
global memory, and the mask stages nothing in shared memory, so these operands
add no refilled stage to the bodies.

This covers dense, unpaged, unsplit, unpacked forward. FP16 under an FP32 bias, SM103, an additive
KV-mask vector, the one-CTA D192/V128 plan with a bias, other runtimes and
cross-GPU byte identity are unverified. The backward of a graph with a bias is
described under the SM100 D256 backward section below.

## SM120 D64/D72/D80/D128 additive-bias forward

FP16/BF16 dense D128 forward with FP32 or matching-input bias is repeatable
and batch invariant for the tested fixed M64 dense and M128 causal plans.
The same holds for D64 (M128 causal) and D80 (M64 dense); D72 is
unverified for repeatability and checked for numerics only.
O and FP32 Stats preserve their bytes across fresh allocations, concurrent
work, isolated/reordered/duplicated batches, changed neighbors and CUDA Graph
replay on SM120 (cc 12.0). The M128 path also passes sustained K/V stage-refill
stress with its result-dependent stores before stage reuse.

This covers unpaged, unpacked, unsplit forward with no physical origins;
the forward checks do not cover backward. SM121 execution and cross-GPU, cross-plan or
cross-runtime bitwise identity remain unverified. The coverage report records
both tested DSL compiler flavors and the original stress failure.

## SM120 per-batch bias backward

With `use_deterministic_algorithm=True`, `sdpa_bwd_sm120_f16_fused`
reproduces dQ, dK, dV and per-batch dBias bytes for dense FP16 D64,
dense FP16/BF16 D128, causal BF16 D128, and dense BF16 D128 with FP32
dBias on SM120. A shared bias with multiple batches requires a reduction
and is rejected in deterministic mode when dBias is requested. The same
row also keeps those bytes for a per-batch bias when a sequence runs alone,
in a reordered or duplicated batch, or beside a changed neighbour (FP16/BF16
D64 causal and D128 GQA at S=257 on the RTX PRO 6000), and repeats them for
a shared bias at B = 1. SM121 execution remains unverified.

## SM120 paged SDPA

Native FP16/BF16 dense-query forward over paged K/V is repeatable and batch
invariant for the tested D64 and D120/V88 causal-window configurations, with
and without packed GQA. RTX5080 checks compare O and Stats bytes across
replays, reordered/duplicated batches and changed neighbors under capture.
This is a fixed-GPU/runtime result; SM121 execution and cross-GPU bitwise
identity are unverified. The determinism report records the exact coverage.

The D128 M128/N128 paged prefill path also preserves O and Stats bytes on
RTX PRO 6000 for FP16/BF16 with fixed packed or unpacked plans. The rolled
page-copy loop passes replay, fresh-buffer, reordered/duplicated/changed-neighbor
batch and captured-replay checks, plus sustained stage-refill stress. This
extends the tested forward configurations; SM121 and cross-runtime identity
remain unverified, and no paged backward path is qualified by these checks.

The warp-cached page-table loader also preserves strict parent O/Stats goldens
for D128 M128/N128 with eight-token pages, including half and FP8 K/V,
sixteen-page full tiles, a one-row final tile and empty sequences. These
RTX PRO 6000 checks retain fixed packing and split choices across batch
changes and CUDA Graph replay. SM121 remains unverified.

Using all four service warps for the paged prefill loader preserves those
fixed-plan O/Stats bytes for half and FP8 K/V on RTX PRO 6000. The producer
warps retain their copy completion waits, and publication/reuse barriers
count every participating thread. The coverage report records refill stress
and sanitizer results; backward and SM121 remain unverified by these checks.

THD (ragged) queries over paged K/V on the FP16/BF16 general tile (engine
20544, D64 through D256/V128, unsplit and unpacked) and the D256 tile (engine
20537, D256, page-box TMA loads) preserve O and Stats bytes across replay,
reordered/duplicated batches, a sequence alone and changed neighbors on
RTX PRO 6000, with M64 and M128 query tiles held fixed. A float64 reference
checks the values independently. Split THD-paged plans on the general tile
(FP16 D128 unpacked at split 3, BF16 D64 packed at split 2, sinks folded by
the combine) and on the D256 tile (FP16 unpacked at split 3, BF16 packed at
split 2) keep the same properties with the split count held fixed; this
does not claim equality across split counts, which the default plan picks by
launch size. Packed THD plans that hold a GQA group the 128-row tile does not
divide (dead tail rows: BF16 D128 and D256 at group 5, FP16 D256 at group 6,
the D256 tile included) keep the same properties. SM121 and cross-runtime
identity remain unverified.

The general tile (engine 20544) also reads a device-resident FP32 `attn_scale`.
THD-paged plans at a bound negative scale (BF16 D128 unpacked, FP16 D128
unpacked at split 3) and at scale zero (FP16 D64 packed) keep the same
properties on RTX PRO 6000, with the FP64 reference taken at the bound scale.
SM121 remains unverified.
The D256 all-compute tile (engine 20537) reads it too: paged THD plans with
BF16 Q/K/V at a bound negative scale (four-token MTP, the first ranked split
plan) and at scale zero (ragged prefill) replay bitwise on RTX PRO 6000, with
the FP64 reference taken at the bound scale. Batch invariance is not claimed
for this owner. SM121 remains unverified.

Dense-query paged plans on the general tile also split the KV walk (FP16/BF16
D64 unpacked M64, D64 packed M64 at group 4, D120/V88 packed M128 and D128
packed M64 at group 5, all at split 3, sinks folded once by the combine). With
the split count held fixed they keep O and Stats bytes across replay,
reordered/duplicated/changed-neighbor batches and captured replay on RTX PRO
6000. The default plan leads with such a split for small paged D64 and D128 MTP
launches, those whose packed rows fit the 32-row decode tile included, and
picks its count by launch size, so a batch change can change the reduction
order. This does not claim equality
across split counts or with the unsplit plan. SM121 remains unverified.

The SM120 paged16/32-row decode tiles additionally have eight fixed-runtime
replay/batch goldens for FP16/BF16 D64/V64 and D120/V88 with split1/3.
The split count is held fixed across batch changes; the common fixed-order
combine folds the sink once. This does not claim equality across different
split counts or between the prefill and decode arithmetic orders.

The native SM120 paged decode contract also covers independent eight-aligned
QK/V widths through256 on M16/M32 tiles. The D256 and D192/V128 cases retain
CPU-seeded inputs, eager/captured byte comparisons, batch invariance and
runtime-keyed golden outputs in `test_sm120_frost_paged_wide_decode_determinism`.

The D512 native paged envelope additionally has fixed-runtime FP16/BF16
replay and batch-invariance checks on RTX5080, with and without PackGQA,
and with split counts one and three held fixed. The M64/N32 path preserves
O and Stats bytes through fresh buffers, batch reordering/duplication and
changed-neighbor CUDA Graph replay. The independent numerical checks include
empty Q/KV, causal windows and attention sinks. SM121 and other runtimes
remain unverified; this is forward-only qualification.

SM120 wide-half packing also preserves O and Stats bytes for the tested
D512/V512 and D576/V512 groups of 96 and 128 query heads per KV head on
RTX PRO 6000. Dense and paged FP16/BF16 queries cover split counts 1 and 3;
paged E4M3/E5M2 KV storage covers split count 3. These explicit-plan checks
include repeat, reordered/duplicated/changed-neighbor batches and CUDA Graph
replay. SM121 and other runtimes remain unverified; this is forward-only
qualification and does not establish automatic candidate selection.

The native paged path with half Q/O and FP8 E4M3/E5M2 K/V also preserves
O and Stats bytes in the tested D64/D128/D256/D512 configurations on RTX5080.
Quantized cache payloads and split/packing choices stay fixed across batch
reordering, duplication and changed-neighbor capture replay. Eight new
runtime goldens accompany the independent numerical checks. This is
forward-only evidence; SM121 and other runtimes remain unverified.

On SM90, exact D64 FP16/BF16 forward with dense queries, G8, PackGQA and a fixed
split count preserves O and FP32 Stats byte for byte across replay and batch
reordering. This covers dense and paged K/V with a sink, bottom-right window
and per-sequence lengths. Backward uses a separate engine.

SM90 D512 dense split forward preserves per-sequence O/Stats bytes across replay, fresh storage, duplicated/reordered batches and changed neighbors under a fixed split count and PackGQA choice. The qualification covers FP16 and BF16 with masked, padded inputs and sinks, including partial PackGQA groups G12 and G128. Different split counts or packing configurations may round differently. THD split and backward are outside this addition.

SM90 native D128/D256 forward on the D512 body (its head_tile 128/256 path at the
64 x 64 tile) also preserves O/Stats bytes under those batch changes for FP16/BF16,
with unsplit unpacked and split3 PackGQA plans. The tested declarations include
padding, a bottom-right causal window and sinks. This is fixed-plan, fixed-runtime
forward qualification; THD batch invariance and backward remain outside this
addition. An exact dense (128, 128) declaration with no tile pinned runs the
dedicated D128 template instead (next paragraph); these results describe the
64 x 64 tile only.

The dedicated SM90 D128 implementation (its fixed owner uses a 128 x 128 tile) has its own
forward suite: replay with fresh storage under concurrent work; a sequence alone
against first, reordered, duplicated and changed-neighbor batches whose plans run
different records of the template (the persistent loop, the paired causal walk,
the NATURAL stride and the claim counter); an FP64 reference; goldens; and warm
stress on the K/V stages (the claim counter's ring has its own in the main suite). Its H100 run (2026-11-13) passed replay and batch invariance
on every arrangement, so its status is supported for the tested configurations. It serves only uniform-length dense declarations
(no THD, paged KV, split-KV, PackGQA, sinks, windows or per-batch lengths) and
has no backward.


The fixed SM90 D128 owner and three-WG D512 owner retain these observed byte
properties in FP16 and BF16 on H100. The owned-body checks assert the loaded
implementation and its local parameter type before comparing replay, fresh
storage, reordered/duplicated batches and changed neighbors. D128 covers the
persistent, causal-walk, stride and claim configurations; three-WG covers
split3 unpacked and split17 packed plans with masking, sinks and empty rows.
Explicit graph-record checks also retain the standalone parameter values and
O/Stats bytes, including changed-input capture replay. The current runtime's
strict golden baselines are missing; none were generated for this migration.
These results do not extend THD batch invariance or backward support. Detailed
counts, runtime and stress limits are in the
[coverage report](../../test/python/determinism_goldens/README.md).

## SM100/SM107 forward register redistribution

The native half, FP8 and MXFP8 forward templates release the service
warpgroup's register budget at one common instruction before the MMA, load,
store and scheduler roles diverge. This preserves their arithmetic and
register budgets. On SM100, the existing D64/D128/D512 paged FP8 cases retain
their documented repeatability and batch invariance against unchanged-parent
goldens; dense half, FP8 and MXFP8 D128/D192/D256/D512 also retain numerical
and changed-buffer replay coverage. Dense replay alone does not establish
batch invariance. Native SM107 also retains strict parent goldens and
repeatability/batch invariance for paged D512 FP8 and D576/V512 half,
alongside dense half/FP8/MXFP8 numerical and changed-buffer replay coverage.
Qualification of this update on SM103 remains unverified; compiling an
architecture's instructions is not an execution result.
Backward kernels and their support statuses are unchanged. See the
[coverage report](../../test/python/determinism_goldens/README.md).

## SM120 general forward stage reuse

The native half, per-tensor FP8 and MXFP8 general kernels order K/V
shared-memory reads before the stage is released for TMA refill. On the
RTX 5070 Laptop (cc 12.0), dense D128 split1 checks cover repeated and
poisoned stage reuse for all three paths. Half THD and quantized dense
tests also check the tested replay and batch-reordering cases. SM121
execution remains unverified by these checks. See the
[coverage report](../../test/python/determinism_goldens/README.md#sm120-general-forward-stage-reuse).

## SM120 FP8 and MXFP8 forward tails

Native per-tensor FP8 and block-scaled MXFP8 forward preserve per-sequence
O/Stats bytes across repeated execution, retained CUDA Graph replay,
reordered/duplicated batches and changed neighbors in the tested SM120
D128/D512 configurations. The checks use E4M3/E5M2 inputs, BF16 output,
runtime KV lengths with poisoned padding, and fixed split1/unpacked plans.
Quantized payloads and logical scale bytes remain fixed across batch changes;
columnwise MXFP8 scales are repacked into each batch's required swizzle.
The global output Amax is repeatable for identical inputs and checked against
the whole-batch reference when batch membership changes.

Eight unchanged-parent runtime goldens accompany the independent numerical
checks. SM120 RTX PRO 6000 execution passed functional, memcheck, racecheck
and synccheck coverage, including separate multi-tile THD cases. This evidence
does not establish SM121 or cross-runtime bit identity, independent physical
THD origins for quantized inputs, or backward behavior.

## Shared THD backward fold

The shared physical-origin dK/dV fold preserves fixed-order FP32 group sums
when a large batch or KV-head count requires a flat launch grid. Direct
helper checks cover FP16/BF16 outputs from FP32 or matching half partials on
SM80, SM89, SM90 and SM100, including empty sequences, unequal dK/dV widths,
independent output origins, fresh bindings and changed-input capture replay.
Bounded physical grids and Int64 live-work iteration also cover logical work
above the CUDA grid.x limit and 2^32, including the final live sequence/head.
These checks exercise runtime maximum sequence lengths and retain fixed-order
FP32 accumulation.
SM100 also has ordinary-shape D128 single/two-CTA and D512 THD caller checks.
This evidence does not upgrade the full SDPA API rows, establish an SM89
attention API, or qualify complete attention chains at the new boundary.
Native SM103, SM107 and SM120 execution remains unverified for these
new helper cases. See the [qualification record](../../test/python/determinism_goldens/README.md#shared-thd-backward-fold-grid-boundaries-2026-11-16).
## SM89 half backward

On cc 8.9 (Ada) and cc 8.6, `sdpa_bwd_sm89` runs the SM80 FP16/BF16 backward chain and
accepts `use_deterministic_algorithm=True` with the same scope as the SM80 row:
eight-aligned `D_V <= D_QK <= 256`, dense and THD layouts, MHA/GQA,
causal/bottom-right/window masks, padding, sinks and bias/dBias (a bias
broadcast over B > 1 is declined, since its dBias reduces through unordered
atomics). On an L40S (cc 8.9) and an RTX A6000 (cc 8.6),
repeat execution preserves dQ/dK/dV raw bytes for dense and THD-with-origins
graphs, and CUDA Graph replay after changing the input payload in place matches
the reference. Batch reordering/duplication and cross-GPU identity are not
covered by these checks.

## SM100 D256 backward envelope and additive bias

The fixed SM100 D256 backward implementation (engine 20607) is repeatable and
isolates a sequence from its batch on head pairs it serves through its 256/256
geometry (D96 GQA, D200/V192 MHA, D64/V128 MHA) and with a dense additive bias (D256 GQA with
one value per cell in the input dtype, D160 MHA with one FP32 value per key
row), for FP16 and BF16 at causal S=257. dQ, dK and dV keep their bytes across
replays, reordered and duplicated batches and a changed neighbor gradient on
SM100 (cc 10.0); inputs, the bias included, are not modified.

General batch invariance, packed THD pairs of the envelope, dense stride
orders other than BSHD-physical storage, SM103 and other runtimes are
unverified. There is no dBias. The graph's deterministic-mode declarations are
unchanged.

On SM107 (cc 10.7) the same chain is engine 20638, which serves the head pairs
below 256/256 other than 192/128. The same checks pass there at causal S=257
for D96 GQA and D64/V128 MHA without bias, D128 GQA with one value per cell
and D160 MHA with one FP32 value per key row, in FP16 and BF16. The limits of
the SM100 evidence apply.

## SM100 / SM103 D128 MXFP8 backward

The opt-in `sdpa_bwd_sm100_d128_mxfp8` row runs three CuTeDSL kernels: prep,
a key-stationary dK/dV kernel and a persistent dQ kernel. Every output tile has
one writer, and there are no gradient atomics. When two CTAs split a key
block's query walk, their FP32 partials are added in a fixed order through
cluster shared memory. The optional `amax_dQ`, `amax_dK` and `amax_dV` are
order-free maxima of the FP32 values before the BF16 cast. Every plan is
bitwise repeatable. The walk split is the plan's only rounding-relevant choice.
Under `use_deterministic_algorithm` it is decided per batch element, so results
are batch invariant. Without the request it is decided over the whole batch,
which is faster at large B but is Replay only.

`test_sdpa_bwd_mxfp8_sm100_d128.py` compares raw bytes across:

- eager calls and CUDA-graph replays into poisoned outputs, for aligned,
  tail and causal shapes, including the amax outputs;
- fresh allocations under concurrent GPU work;
- outputs written into pinned host memory against outputs in device memory;
- a B = 2 problem against two B = 1 problems;
- a B = 8 problem (4/2 heads, S = 1024) against eight B = 1 problems, where
  the default plan would differ.

Payloads and scale bytes are fixed across batch comparisons. amax is a
whole-batch maximum, so it is compared bitwise across replays, not across batch
changes. Measured on B200 (cc 10.0) and B300 (cc 10.3). The four golden cases write the same
bytes on both; other cross-runtime bit identity is unverified. Other GPUs are not served.

A pass-by-value `attn_scale` is a launch argument of all three kernels. One plan
serves every scale in [2^-64, 2^12], and for each value it writes the bytes the plan
built with that constant writes, amax included
([record](../../test/python/determinism_goldens/README.md#sm100sm103-d128-mxfp8-backward-runtime-attn_scale-2026-12-15-pt)).

## SM120 causal two-kernel backward

With `use_deterministic_algorithm=True`, the dense FP16 D128 split on
`sdpa_bwd_sm120_f16_fused` preserves dQ, dK and dV bytes across replays
and changes to another batch member's dO, including partial causal tiles
on SM120. Causal dQ launches `(H_q, B, num_q_tiles)` with reversed
`q_block` (when `num_q_tiles <= 65535`); each dQ tile still accumulates
keys in ascending order. On the RTX 5070 Laptop (cc 12.0), FP16 D192/V128
and D256/V256 also match the reference and replay bitwise with full tiles
and tails. D256 preserves dQ/dK/dV bytes across reordered and duplicated
batches and changed-neighbor inputs in the tested dense causal configuration.
This does not establish invariance across plans or SM121 hardware.

## SM120 packed backward

The native FP16/BF16 THD backward path through D256/GQA accumulates dQ with
unordered FP32 atomics by default. A deterministic-mode graph takes the ordered
dQ route of the shared SM80 body instead, the route the cc 8.6 / 8.9 rows run
with the same template settings; dK/dV are fixed-order in both modes.
`sdpa/frost/test_sdpa_bwd_sm120_wide.py::test_packed_up_to_d256_deterministic_replay_batch_and_capture`
compares dQ/dK/dV bytes at D64 and D256, FP16 and BF16, across three replays,
batches of 1, 3 and 129 sequences in changed order, and a changed-neighbor
CUDA Graph replay. Verified on SM120 (cc 12.0); SM121 is unverified. The
bounded single-KV-tile test of the default route still compares bytes across
replays, fresh storage, duplicated/reordered batches and changed-neighbor
capture; that route makes no multi-tile promise. This change adds no forward
kernel.

## SM120 per-tensor FP8 backward

The native E4M3 backward engine assigns each gradient row and column partition
to one fixed query/key owner. Key owners visit GQA heads in ascending order;
there are no gradient atomic reductions. The bounded SM121 (GB10) suite
preserves dQ/dK/dV and all four amax outputs across repeated execution, fresh
storage, duplicated/reordered batches of 1, 3, 4 and 129 members, and changed
input capture replay. Six runtime-keyed goldens cover D192 and D512 with
E4M3, FP16 and BF16 gradients. Scalar scales and input payloads remain fixed
for batch comparisons. On the RTX 5070 Laptop (cc 12.0), the same dense
D192/D512 cases preserve dQ/dK/dV and amax bytes across those comparisons.
The SM120 kernel also matches the numerical reference with nonreciprocal
`scale_s` and `descale_s`; changing `descale_s` affects dV and amax_dV
without changing dQ/dK. MXFP8, THD and cross-runtime bit identity remain
unverified by these checks.


## SM120 MXFP8 backward

The native block-scaled backward engine uses fixed query/key owners and
fixed-order GQA accumulation. Canonical rowwise and columnwise scale atoms
are read from current device storage, without a global scale repack.
The bounded GB10 SM121 checks preserve dQ/dK/dV bytes across replays,
fresh storage, duplicated/reordered batches of 1, 3, 4 and 129 members,
and changed-payload capture. Captured execution also observes changed
scale bytes. Four runtime goldens cover D128/D512 with FP16/BF16 gradients.
The graph may independently request FP32 `amax_dQ`, `amax_dK` and `amax_dV`.
Each is the global maximum absolute FP32 gradient accumulator before conversion
to FP16/BF16. Initialization shares the delta launch; the gradient epilogue
reduces only requested outputs. This adds no gradient atomic reduction.
For fixed inputs, optional amax outputs preserve gradient bytes. Across batch
reordering and duplication, global amax equals the maximum of the corresponding
singleton values; adding different sequences can change that global value.
This evidence keeps quantized payloads and scale bytes fixed across batch
comparisons; it does not qualify cross-runtime identity, SM120 execution,
THD or unsupported masks.

## SM120 wide half backward

For eight-aligned head pairs with `D_QK` or `D_V` above 256, `D_QK <= 576` and `D_V <= 512`, the native
FP16/BF16 backward path supports `use_deterministic_algorithm=True` on the
FE graph (`deterministic=True` on the standalone adapter). A fixed-order
relay orders dQ accumulation independently for each gradient-column partition;
dK/dV have fixed output owners. Dense and THD layouts, MHA/GQA/MQA,
padding, top-left/bottom-right causal masks and left/right windows are
supported; bias and sink are outside this wide path.

The measured D512 configurations preserve dQ/dK/dV raw bytes across repeat
execution, fresh pointers, batch reordering/duplication and changed-neighbor
CUDA Graph replay on SM121 (GB10). Independent native SM120 (RTX 5080)
validation also covers the wide deterministic path. These are runtime-specific
results; they do not guarantee bitwise identity across GPUs or software
versions, or extend the generally unordered through-D256 THD path above.

The same body serves these head pairs on cc 8.0 through the SM80 backward
row and on cc 8.6 and cc 8.9 through the SM89 rows, with the same deterministic contract. The D512 GQA
bottom-right causal THD configuration with a left window preserves dQ/dK/dV
raw bytes across repeat execution, batch reordering/duplication and
changed-neighbor CUDA Graph replay on an A100 (cc 8.0), an RTX A6000 (cc 8.6)
and an L40S (cc 8.9), in FP16 and BF16. On cc 9.0 the body is
engine `sdpa_bwd_sm90_f16_two_subgroup`, and the same configuration passes the same checks
on an H100.

The body has a second geometry, 576/512, for `512 < D_QK <= 576` with
`D_V <= 512`: on the SM120 line and on cc 8.0, 8.6, 8.9 and 9.0 through the engines
above, and on cc 10.0, 10.3 and 10.7 through `sdpa_bwd_sm100_f16_two_subgroup`. The
D576/V512 form of the same THD configuration passes the same replay, batch and
capture checks on cc 8.0, 8.6, 8.9, 9.0, 10.0, 10.3, 10.7 and 12.0 (RTX 5090), in
FP16 and BF16.

A value head wider than the query head (`D_V > D_QK` with `D_V` above 256)
computes on the 512/512 geometry through the same engines. The D256/V512 form
of the same THD configuration passes the same replay, batch and capture checks
on cc 8.0, 8.6, 8.9, 9.0, 10.0, 10.3, 10.7 and 12.0 (RTX 5090), in FP16 and BF16.

Up to D_QK 256 the rows of cc 9.0 (`sdpa_bwd_sm90_f16_two_subgroup`) and of
cc 10.0, 10.3 and 10.7 (`sdpa_bwd_sm100_f16_two_subgroup`) run the SM80
two-subgroup body on its flavor tiles, with the deterministic contract of the
SM80 row. The D64 and D256 forms of the same THD configuration pass the same
replay, batch and capture checks on those four parts, in FP16 and BF16.

## SM120 D576 forward

D576/V512 dense, compact THD and paged forward preserves O/Stats bytes in
the tested FP16/BF16 configurations on GB10 (SM121), including half-Q with
FP8 E4M3/E5M2 paged KV. Split count and packing stay fixed across batch
reordering, duplication and changed-neighbor capture replay. Compact THD
repacking follows changed lengths; this earlier qualification covered compact
origins only. Independent physical gaps on SM120 are covered below; their
execution on SM121 and other runtimes remains unverified.
This qualification adds no backward support.

SM100 half single-sequence THD setup retains O/Stats replay and batch
invariance in the tested unsplit dense D128 and paged D64/D128 configurations.
One capacity-4096 plan alternates between runtime B1 and multiple sequences;
the fast setup applies only to runtime B1. Independent physical origins,
changed bindings, empty/keyless replay and fixed-plan packing are covered.
SM103 compiles but has no execution evidence from this change. The optimization
adds no backward or cross-runtime byte guarantee.

SM100 split THD setup also retains O/Stats bytes when one plan alternates
between runtime B1 and B3/B5/B129, then returns to B1. The tested split5
plans use packed paged D64/D128 or unpacked nonpaged D128, matching
FP16/BF16 storage and independent Q/O/Stats origins. Each plan retains its
split count and packing. Mixed FP8 KV has separate numerical and replay
coverage, without a new batch-invariance claim. SM103 execution remains
unverified. This setup optimization adds no backward or cross-plan guarantee.

Native SM107 half D64/D128 single-sequence THD origin setup retains forward
O/Stats byte and batch invariance on the qualified runtime. Independent
physical origins, changed strides/addresses, empty and keyless replay and the
runtime multi-sequence fallback, including one capacity-4096 plan alternating
between single and multiple sequences through shape overrides, are covered by
`test_sdpa_single_sequence_setup_sm107.py`. The setup optimization is limited
to nonpaged, unsplit uniform FP16/BF16; other supported paths retain their
existing setup. Measurement details and runtime goldens are in the coverage
report. This adds no backward or cross-runtime byte guarantee.


Native SM107 D512 split forward also retains exact O/Stats bytes with the
coalesced partial-store path for packing groups32/64. FP16/BF16 tests hold the
split count fixed while comparing replay, standalone requests, reordered and
duplicated batches, changed neighbors, and changed-input CUDA Graph replay.
Sixteen unchanged-parent runtime goldens cover the new cases and existing
D512/D576 half/mixed controls; other runtimes remain unverified by this check.

## SM120 half THD physical origins

Native FP16/BF16 THD forward preserves O/Stats bytes across repeat execution,
batch reordering, duplicated sequences, a sequence alone, changed neighbors,
fresh pointers and retained CUDA Graph replay in the tested RTX PRO 6000
configurations. Q/K/V/O/Stats each retain their own physical offset, pitch
and capacity; token-major and head-major Stats are both covered. Tested
head shapes are D64, D128, D192/V128, D256, D512 and D576/V512.

These are fixed-runtime forward results with the selected plan held fixed.
SM121 physical-gap execution, FP8/MXFP8 origins and backward are not qualified
by this suite. See the coverage report for numerical, golden and sanitizer
results; passing byte comparisons alone do not establish race freedom.

## SM120 per-tensor FP8 THD physical origins

Native E4M3/E5M2 THD forward preserves per-sequence O/Stats bytes across
repeat execution, fresh storage, batch reordering/duplication, a sequence
alone, changed neighbors and retained CUDA Graph replay in the tested
RTX 5090 configurations. Q/K/V/O/Stats have independent physical origins
and pitches; logical lengths continue to determine attention work. Coverage
includes BF16 output, token/head-major Stats, D64, D128, D192/V128, D256,
D512 and D384/V512 with fixed split1/unpacked plans. Quantized payloads and
scalar scales stay fixed across batch comparisons; replay also checks changed
lengths, origins and scalar scales against an independent reference.

This is fixed-runtime forward evidence. SM121 physical-gap execution,
MXFP8 physical origins and backward are not qualified by this suite. The
coverage report records the numerical, strict-golden and sanitizer results.

## SM120 MXFP8 THD physical origins

Native E4M3/E5M2 MXFP8 THD forward preserves per-sequence O/Stats bytes
across repeat execution, batch reordering/duplication, a sequence alone,
changed neighbors, fresh storage and retained CUDA Graph replay in the
tested RTX 5090 configurations. Q/K/V/O/Stats retain independent physical
origins, pitches and capacities; scale tiles remain packed by logical
sequence lengths. Coverage includes BF16 output, token/head-major Stats,
D64, D128, D192/V128, D256, D512 and D384/V512 with fixed split1/unpacked
plans. Batch comparisons preserve quantized payloads and logical scale
bytes. Replay checks changed lengths and origins; doubling V scale factors
also doubles live O exactly while leaving Stats and padding unchanged.

This is fixed-runtime forward evidence. SM121 physical-gap execution,
other runtime combinations and backward are unverified by this suite.
See the coverage report for numerical, golden and sanitizer results.

## SM100 per-tensor FP8 THD physical origins

Native D128 E4M3/E5M2 forward preserves O/Stats bytes across repeated
execution, batch reordering/duplication, an isolated sequence, changed
neighbors and retained CUDA Graph replay on the tested SM100 runtime.
The unsplit, unpacked CGA2 cases bind independent Q/K/V/O/Stats origins,
including mixed offset widths and multipliers, physical padding, changed
strides, and empty/keyless transitions. Token/head-major Stats and BF16
output are covered. The prepared and standalone graph routes agree.

SM103 lowering compiles, but its GPU execution remains unverified. This
suite does not qualify wider heads, MXFP8, SM107 or backward. See the
coverage report for exact configurations and validation receipts.

## SM100 D512 THD physical origins

D512 forward preserves O/Stats bytes across repeat execution, batch
reordering/duplication, an isolated sequence, changed neighbors and retained
CUDA Graph replay on the tested SM100 runtime. Coverage pins both the
role-split and 2x2 half kernels with FP16/BF16, and the per-tensor FP8
kernel with E4M3/E5M2 and BF16 output. Each tested plan is unsplit and
unpacked, with token/head-major Stats. The prepared and standalone graph
routes agree; origins and strides can change between invocations while
logical lengths independently determine live work. Both half implementations
also cover the already-admitted D384/V448 and D264/V504 head envelopes.

The role-split half and FP8 kernels join all output-reader warps in both CTAs
before either MMA warp releases TMEM. Symmetric and single-CTA delayed-reader
lifetime checks complement numerical and
byte comparisons: readable bytes after deallocation do not establish safe
ownership. This check is measured on SM100 and does not extend the GPU
qualification below.

All six dtype/implementation lowerings compile for SM103. The explicit-engine
migration additionally checks FP16/BF16 role-split and 2x2 plans on SM103 with
token/head-major Stats, raw-byte replay, batch reordering/duplication, an
isolated sequence and changed neighbors. The full SM103 suite, including FP8
execution and runtime goldens, remains unverified. These results do not
qualify MXFP8, SM107 or backward.

Exact SM100/SM103 half D512 graph plans now name the role-split or 2x2 main
implementation explicitly. Their public cluster width is four; D576/V512 uses
the 2x2 implementation with width two. Replaying an engine/knob record fixes
that implementation. This identity contract does not make results invariant
across different engines, packing choices or split counts, and does not add a
general determinism or batch-invariance note to these engines.
See the coverage report for the exact cases and validation receipts.

## SM100 MXFP8 THD physical origins

Native D128 (CGA2) and D512 (CGA1) E4M3/E5M2 forward preserve O/Stats
bytes across repeat execution, batch reorder/duplication, an isolated sequence,
changed neighbors and retained CUDA Graph replay on the tested SM100 runtime.
The unsplit, unpacked cases use BF16 output and token/head-major Stats.
Q/K/V/O/Stats origins are independent; quantized payloads and logical scale
bytes are retained across batch changes. Physical data gaps do not move the
packed scale-tile prefixes. Prepared and standalone graph execution agree.

All four admitted SM103 dtype/width lowerings compile offline; GPU execution
there remains unverified. D192/D256 evidence is documented below; SM107 and
backward remain unverified by these suites. See the coverage report for exact
cases and validation receipts.


## SM100 D192/D256 quantized THD physical origins

Native D192/V128 (CGA1 and CGA2) and D256 (CGA1) per-tensor FP8 and
MXFP8 forward preserve O/Stats bytes across repeat execution, concurrent
GPU work, reordered/duplicated batches, an isolated sequence, changed neighbors
and retained CUDA Graph replay on the tested SM100 runtime. The unsplit,
unpacked cases cover E4M3/E5M2 inputs, BF16 output and token/head-major Stats.
Independent physical Q/K/V/O/Stats origins and changed pitches retain the
logical length and MXFP8 scale-tile coordinate systems. Prepared and standalone
graph routes agree. A two-cluster grid exercises persistent sequence changes.

SM103 execution, native SM107 and backward are not qualified by this suite.
See the coverage report for exact configurations and measured validation.

## Native SM107 D128 FP8 THD physical origins

The native D128 per-tensor FP8 origin suite covers E4M3/E5M2 inputs, BF16 O
and independent token/head-major Stats in unsplit, unpacked CGA2 plans.
It checks independent references, fresh bindings, retained capture, concurrent
work and exact-byte batch transformations. Native SM107 execution preserves
O/Stats bytes for the tested configurations, including changed physical
origins and persistent sequence transitions. The qualification uses CUDA 13.4;
backward and other native SM107 quantized widths remain outside this suite.
These O/Stats guarantees also hold after moving the output-scale fold into
the correction role: the existing origin tests retain their parent output
bytes. Dense D64/D128 mask and output-dtype checks provide numerical coverage;
they do not extend the THD suite's batch-invariance claim to dense plans.

## Native SM107 wider FP8 THD physical origins

The D192/V128, D256 and D512 per-tensor FP8 suites exercise independent
Q/K/V/O/Stats origins under unsplit, unpacked, nonpaged plans. They preserve
logical mask lengths while changing physical addresses, and test numerical
references separately from raw-byte replay and batch transformations.
Native SM107 preserves O/Stats bytes for the tested configurations with
CGA2 D192/V128, CGA1 D256 and the D512 role-split body. The qualification
uses CUDA13.4. Backward and MXFP8 are outside these cases; see the test
coverage report for exact validation scope.

## Native SM107 D256 MXFP8 THD physical origins

Native D256 nonpaged, unsplit, unpacked CGA1 preserves O/Stats bytes across
replay, concurrent work and fixed-input batch transformations for the tested
E4M3/E5M2, E8M0-scale and BF16-output cases. Independent data origins do
not move the logical scale-tile prefixes. The CUDA13.4 qualification also
covers fresh strides and retained live/empty captures. Other native MXFP8
THD widths and backward are not qualified by this suite.

## SM100/SM103 D64 packed THD prefill

The direct-output D64 route supports whole-group PackGQA with dense or paged
K/V, N128 and fixed CGA1/2. Its O and FP32 Stats are final outputs; it uses
neither split partials nor a combine launch. The L0 suite exercises independent
origins, current strides, retained captures, changed lengths and tables, fixed
sequence payloads across batch changes, and a KV-ring refill workload. B200 and
B300 preserve O/Stats bytes for the tested configurations under CUDA13.4.
The refill checks cover the native one-CTA-per-SM persistent grid; their
stress bound is limited to that geometry.
Backward uses separate kernels and is outside this forward-path change.


## SM107 half explicit implementation records

The small and medium half forward engines name their main implementation
before compilation. Their public engine/knob records retain that implementation
on replay; this is an identity contract, not a numerical determinism guarantee.
The explicit-record tests cover native output, rebuilding, fresh bindings and
retained CUDA Graph replay on SM107 with FP16 and BF16. They retain two strict
expected failures for the existing shared D256 nonpaged split independent-origin
gap; compact nonpaged split is covered positively. General batch invariance of
the newly registered owners remains **Unverified** by this qualification.
Existing SDPA status rows retain their documented scopes. In particular, neither
registration nor host-only configuration equality establishes a general
Stats-stride-override or batch-invariance claim.

See the [SM107 support reference](../../python/cudnn/sdpa/frost/support/sm107.md)
for the implementation boundaries and the
[coverage report](../../test/python/determinism_goldens/README.md) for measured scope.

### Experimental JAX SDPA route

`cudnn.ops.sdpa_backward_jax(..., deterministic=True)` selects deterministic
backend backward plans. The BF16 `(B=2, S=128, H=4, D=64)` case checks output,
FP32 stats and dQ/dK/dV replay and isolated-batch equality for the explicit
forward/backward calls on SM90 and SM100. This case has no bias. General batch
invariance, dBias determinism, FP16 byte determinism, concurrency, golden hashes,
and other GPUs (including SM103) remain unverified.
This does not establish determinism for frontend kernel plans.

### UINT8 workspace split-K epilogue qualification

The fixed FROST `pygraph.matmul` + add path uses the same typed tap binding for
ordinary and workspace split-K stores in the SM100 and SM120 compiler families.
The qualification below is limited to the byte-200 regression, not arbitrary
fusion graphs or the `BATCH_INVARIANT` API contract.

| Path | Direction | Datatype | SM100/103 | SM107 | SM120 |
| --- | --- | --- | --- | --- | --- |
| Fixed STG epilogue, ordinary and workspace split-K with two slices and cluster reduction disabled | fprop | BF16 operands, FP32 accumulation and auxiliary, UINT8 output | Unverified | Independent exact-byte reference and four fresh-output replays with concurrent work for the tested configurations | Pointer/store source generation checked; GPU execution unverified |

Backward, general row/batch invariance, strict golden hashes, CUDA 12 and the
DSL minimum version remain unverified by this regression. The backward scale
guard detector samples an engine only after a configuration executes; normal
ranking explicitly skips an all-refused graph rather than counting it as a
gradient comparison. This does not fix the backend's refusal or establish
SDPA numerical determinism. See the
[test report](../../test/python/determinism_goldens/README.md) for the measured
runtime and RED/GREEN evidence.

### Signed-byte compatibility regressions (#3819–#3821)

These qualifications are limited to the fixed paths below; they do not expand
the full-API support claims in the table above. See the
[regression report](../../test/python/determinism_goldens/README.md#signed-byte-compatibility-regressions-38193821--2026-12-21)
for the measured runtime, commands and baseline comparison.

| API / path | Direction | Datatype | SM90 | SM100/103 | SM107 |
| --- | --- | --- | --- | --- | --- |
| FROST `pygraph.matmul` + add, fixed STG epilogue | fprop | BF16 operands, FP32 auxiliary, UINT8 output | Unverified | Unverified | Exact-byte replay and row/batch split, reorder, insertion and neighbor-isolation checks for the tested configuration |
| Dense / THD MXFP8 scale-factor padding helpers | bprop preprocessing | E8M0 raw bytes through UINT8 / INT8 views | Unverified | Unverified | Exact-byte replay against independent padding masks; all four source/destination view combinations, rowwise and columnwise |
| Nonpositive-scale backend guard test harness | fprop / bprop | BF16 numerical checks; exact runtime refusal | Unverified on GPU | Unverified on GPU | Narrow refusal handling checked; this is not a numerical determinism qualification |

The UINT8 epilogue has no backward qualification. Padding replay does not
establish full SDPA forward/backward or packed batch invariance, nor the
determinism of dQ/dK/dV or saved Stats. The nonpositive-scale change accepts the
backend's specific runtime refusal without treating an unexecuted plan as a
numerical pass; it does not fix the backend's unsupported scale domain.
These tests do not qualify SM120, the supported DSL floor, CUDA 12, arbitrary
GEMM configurations, or strict golden hashes.

### Packed distributed KDA on SM100

The explicit [packed KDA context parallelism](/operations/LinearAttention/kda_cp) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/linear_attention/kda_cp.md)) prepares its communication routes from CPU document boundaries. Each forward selects its prepared route using the output head count shared by all ranks. The four- and eight-rank L0 replay covers BF16 activations, FP32 log gates (`safe_gate=False`) and beta, K=V=128 and checkpoint interval 16. It compares output and all five gradients byte-for-byte between automatic and explicit selection of the same strategy. A closed-form impulse also checks the output and five gradients in BF16 and FP16, including repeated execution with misaligned inputs. Adjacent crossing documents exercise separate and batched P2P with the same KDA calls. An aligned 16-token target also replays alone, reordered and duplicated with different neighbors under all three explicit routes. The separate correctness harness checks against FP64. Changing the partition or the selected grouping can change floating-point association. Fixed reference schedules are available in the benchmark and accuracy harnesses. General batch invariance, cross-device replay and CUDA Graph capture with distributed communication are unverified.

The grouped-KV L0 test also checks the public default with raw logits, both with and without replicated gate parameters. On CP4 and CP8 configurations it replays a fixed crossing layout with independent GPU work queued on another stream and compares the output, five token gradients, and any rank-local parameter gradients byte-for-byte. An aligned 16-token document is also checked alone, reordered and duplicated with different neighbors. That comparison covers the output and token gradients of each target occurrence. Parameter gradients aggregate the loss over the entire pack. The [CP4 and CP8 safe-gate replay record](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md#packed-kda-safe-gate-replay-on-sm100) gives the runtime, command and per-rank results.

Splitting an interior shard changes the order of FP32 state composition. Fixed-layout
checks on CP4 and CP8 cover two local pieces, BF16 activations, FP32 log gates and beta,
and cadence 16. Two forwards followed by backwards in reverse order on a second
CUDA stream reproduced the corresponding output and five gradients byte-for-byte.
The split and uncut routes were also compared with an independent FP64 recurrence.
For fixed-layout replay, use the same global offsets, CP group size, head geometry,
device configuration and software version. These determine the automatic schedule and local cuts. The [distributed replay report](https://github.com/NVIDIA/cudnn-frontend/blob/develop/test/python/determinism_goldens/README.md#packed-kda-context-parallelism-on-b200) records the layouts, runtime and commands.

## SE causal convolution

The explicit `cudnn.ops.causal_conv1d(..., backend="se")` route has SM100/SM103/SM107
repeatability coverage for packed FP16/BF16/FP32 forward, final history, and
all gradients. Sequence batch-invariance checks cover width-eight SiLU with
history in all three dtypes, plus the width-four BF16 persistent route's
forward and dX. Repacking uses fixed inputs and upstream gradients, including
empty and repeated sequences. Parameter gradients have a fixed reduction
order for a fixed pack, but their bytes can change when packing or split
count changes. They are replay-only.

Dense SM103/SM107 BF16 K4 SiLU persistent calls have forward/backward replay
coverage under strict deterministic mode. Dense tiled parameter reductions
use atomics and reject strict mode (or warn under `warn_only=True`). Dense
initial/final history is unsupported by this route. Packed SM80/86/89/90/120
execution remains unverified for this integration. SM107 requires the DSL
CUDA compiler version 13.4 or newer.
See the operation guide for dispatch restrictions and the golden coverage
report for commands, runtime versions, and measured stress coverage.

On SM107, two green-context locality partitions retain packed output, dX,
and history bytes against ordinary execution in the covered cases. The
partition-specific split count can change parameter-gradient reduction
grouping; those gradients are checked against independent numerical references.
Their bytes can differ across partitions. Fixed-partition graph replay with
changed offsets retains output and all gradient bytes against a direct call.
