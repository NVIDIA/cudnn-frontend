# Attention

## Scaled Dot Product Attention

This operation computes the scaled dot product attention (SDPA), as

$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V$

using the FlashAttention-2 algorithm as described in the paper [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691). It is applicable for both training and inference phases, with an option to generate a stats tensor to be used for backwards training computation.


## Accumulation type for unified forward SDPA

The existing C++ `SDPA_attributes::set_compute_data_type()` and Python
`compute_data_type` argument specify the requested accumulation type. An unset
operation inherits the graph's compute type; if both are unset, unified SDPA
defaults to `FLOAT`. This is independent of Q/K/V/O storage types: `HALF` or
`BFLOAT16` tensors do not themselves request reduced-precision accumulation.

```cpp
auto options = cudnn_frontend::graph::SDPA_attributes()
    .set_implementation(cudnn_frontend::AttentionImplementation_t::UNIFIED)
    .set_generate_stats(false)
    .set_compute_data_type(cudnn_frontend::DataType_t::FLOAT);
```

cuDNN 9.29.0 and newer expose
`CUDNN_ATTR_OPERATION_SDPA_FWD_COMP_TYPE`. The frontend forwards non-default
requests through that attribute, gated on the header version and, for dynamic
loading, the runtime backend version. `FLOAT` retains compatibility with older
headers and backends; a `HALF` request requires 9.29.0 or newer.
The matching backend currently rejects `HALF` at descriptor finalization:
this change adds precision plumbing, not an FP16-accumulator kernel.
Other accumulation types are rejected. Softmax reductions and statistics
remain FP32. Composite SDPA and backward SDPA are unchanged.

## Support Matrix

cudnn SDPA operation requires SM80 (Ampere) or newer architectures and cuda toolkit 12.x or newer.

The support matrix is based on cuDNN backend version 9.18.1. Later sections note support changes introduced in newer cuDNN versions.


| Arch <br /> | Datatype  <br />  | Layout  <br />                      | Paged  <br />  Attn| Masking     | Deterministic | Head dim |  
|-----------|-------------|-------------------------------|----------|-------------------------------------------| ------------- | ---- | 
| Ampere/Ada <br /> (Prefill) |  fp16, bf16 | BHSD, BSHD, Interleaved¹, <br /> Padded², Ragged³ | Yes | Yes⁴ | Yes | d &lt;= 256 | 
| Ampere/Ada <br /> (Decode)  |  fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | Yes | Yes | Yes | d &lt;= 128  |
| Ampere/Ada <br /> (Bprop)   |  fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | NA | Yes | Yes | d &lt;= 128 |
||
| Hopper <br /> (Prefill)      |  fp8, fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | Yes | Yes | Yes | d &lt;= 256⁵ <br /> (d_qk = 192, d_vo = 128)|
| Hopper <br /> (Decode)       |  fp8, fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | Yes | Yes | Yes | d &lt;= 256 <br /> (d_qk = 192, d_vo = 128)|
| Hopper <br /> (Bprop)        |  fp8, fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | NA | Yes | Yes | d &lt;= 256 <br /> (d_qk = 192, d_vo = 128)|
||
| Blackwell (B200/B300) <br /> (Prefill)     |  fp8, fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | Yes | Yes  | Yes | d &lt;= 256 <br /> (d_qk = 192, d_vo = 128) |
| Blackwell (B200/B300) <br /> (Decode)      |  fp8, fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | Yes | Yes | Yes | d &lt;= 128 <br /> (d_qk = 192, d_vo = 128) |
| Blackwell (B200/B300) <br /> (Bprop)       |  fp8, fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | NA | Yes | Yes  | d &lt;= 128 <br /> (d_qk = 192, d_vo = 128) <br /> (d_qk = 256, d_vo = 256)|
||
| Blackwell (Consumer) <br /> (Prefill) |  fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | Yes | Yes | Yes | d &lt;= 256  |
| Blackwell (Consumer) <br /> (Decode)  |  fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | Yes | Yes | Yes | d &lt;= 128 <br /> (d_qk = 192, d_vo = 128)|
| Blackwell (Consumer) <br /> (Bprop)   |  fp16, bf16 | BHSD, BSHD, Interleaved, <br /> Padded, Ragged | NA | Yes | Yes | d &lt;= 128 |


### FROST support matrix (python engines, FP16 / BF16)

FROST serves `sdpa` / `sdpa_backward` through python engines (`sdpa_fwd_prefill_*`, `sdpa_bwd_*`) that the frontend ranks beside the cuDNN backend plans; a graph every FROST row declines runs on the backend. The table covers the FP16 / BF16 rows for dense, padded (dense inputs with `use_padding_mask`) and ragged (THD) graphs; the FP8 / MXFP8 rows are documented with their kernels under `docs/operations/attention/`. Head dims are the native tiles; smaller multiples of 8 ride the next envelope. The per-architecture eligibility record is the [FROST support index](https://github.com/NVIDIA/cudnn-frontend/blob/develop/python/cudnn/sdpa/frost/support/README.md) and its pages.

| Arch | Fprop | Bprop | Deterministic bprop⁶ | Padded | Ragged (THD) | Head dim |
|-----------|-------------|-------------|-------------|-------------|-------------|------|
| Ampere A100 (cc 8.0) | Yes | Yes | Yes | Fprop, bprop | Fprop, bprop | Fprop d &lt;= 512 (d_qk = 576, d_vo = 512); bprop d &lt;= 512 (d_qk = 576, d_vo = 512) |
| Ampere GA10x (cc 8.6)⁷ | Yes | Yes | Yes | Fprop, bprop | Fprop, bprop | Fprop as cc 8.0; bprop as cc 8.0 (`sdpa_bwd_sm89`) |
| Ada AD10x (cc 8.9)⁷ | Yes | Yes | Yes | Fprop, bprop | Fprop, bprop | Fprop as cc 8.0; bprop as cc 8.0 (`sdpa_bwd_sm89`) |
| Hopper (cc 9.0) | Yes¹¹ | Yes¹⁰ | Yes | Fprop, bprop | Fprop, bprop | Fprop d &lt;= 512 (d_qk = 576, d_vo = 512); bprop d &lt;= 512 (d_qk = 576, d_vo = 512) |
| Blackwell B200 / B300 (cc 10.0, 10.3)⁸ | Yes¹¹ | Yes | Yes | Fprop; bprop | Fprop; bprop | Fprop d &lt;= 512 (d_qk = 576, d_vo = 512); bprop d &lt;= 512 (d_qk = 192, d_vo = 128; d_qk = 576, d_vo = 512) |
| Thor (SM110, cc 11.0)⁹ | Yes | Yes | Yes | Fprop | As cc 10.0 / 10.3 | As cc 10.0 / 10.3 |
| SM107 (cc 10.7)⁸ | Yes¹¹ | Yes | Yes | Fprop; bprop | Fprop; bprop | Fprop d &lt;= 512 (d_qk = 576, d_vo = 512); bprop d &lt;= 512 (d_qk = 192, d_vo = 128; d_qk = 576, d_vo = 512) |
| Blackwell consumer (cc 12.0) | Yes¹¹ | Yes | Yes | Fprop, bprop | Fprop, bprop | Fprop d &lt;= 512 (d_qk = 576, d_vo = 512); bprop d &lt;= 512 (d_qk = 576, d_vo = 512) |

⁶ `use_deterministic_algorithm=True`: the rows listed produce bitwise identical gradients across runs. FROST fprop plans are bitwise repeatable; FROST bprop plans without the flag are not (atomic dQ accumulation).

⁷ cc 8.6 / 8.9 run the SM80 kernels under their smaller per-CTA shared-memory budget: the d = 256 prefill runs its 32-key tile, and backward is served by the `sdpa_bwd_sm89` rows (32x32 tiles above d = 128). The rows rank after the backend plans.

⁸ The FROST bprop rows written for cc 10.x take BSHD-physical Q / K / V / O / dO / dQ / dK / dV (BHSD-physical only through the d = 512 row) and do not serve `use_padding_mask` with dense inputs; `sdpa_bwd_sm100_f16_two_subgroup` lists after them on cc 10.0 / 10.3 / 10.7 and serves the other layouts, dense padding, eight-aligned head pairs (any pair with D_QK <= 576 and D_V <= 512) and deterministic requests. The ragged (192, 128) row `sdpa_bwd_sm100_d192` is opt-in (`CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`); `sdpa_bwd_sm107_d192` ranks after the backend plans.

⁹ Thor is served by the SM100-line rows (the kernels compile for `sm_110a`); they rank after the backend plans.

¹⁰ `sdpa_bwd_sm90` ranks after the backend plans (`CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1` ranks it first): exact (64, 64), (128, 128), (192, 128) and (256, 256), FP16 / BF16, dense strided storage with the head dimension contiguous, no padding mask or THD. The deterministic request orders the dQ adds and returns identical bytes; the default request's dQ may differ in its last bits between runs. `sdpa_bwd_sm90_f16_two_subgroup` lists after it and serves the other eight-aligned pairs (any pair with D_QK <= 576 and D_V <= 512), dense, padded and THD.

¹¹ On cc 9.0, 10.0, 10.3, 10.7 and 12.x the SM80 forward bodies compiled for the part (`sdpa_fwd_prefill_sm80_later_parts`) list after the part's own fprop rows and serve the graphs those decline within the cc 8.0 row's domain, `attn_scale = 0` included.

### Glossary
¹ Interleaved q,k,v tensors. Generally they have layouts as BS3HD, B3SHD.

² Padded, variable length sequences (requires padding mask). When sequences in a batch have different lengths, use `use_padding_mask=True` with sequence length tensors.

&nbsp;&nbsp; *Setup:* <br />
    &nbsp;&nbsp; - Set `use_padding_mask=True`  
    &nbsp;&nbsp; -  Provide `seq_len_q` tensor of shape `(B, 1, 1, 1)` with actual query sequence lengths  
    &nbsp;&nbsp; -  Provide `seq_len_kv` tensor of shape `(B, 1, 1, 1)` with actual key/value sequence lengths  

&nbsp;&nbsp; *Example:*<br />
&nbsp;&nbsp; Batch with sequences "aa" (length 2) and "bbb" (length 3), max length `S=8`:
  - `seq_len_q = [2, 3]`
  - `seq_len_kv = [2, 3]`
    ```
    Q[b=0] = aa000000  (6 padding tokens)
    Q[b=1] = bbb00000  (5 padding tokens)
    ```
  - Dimensions: $[B=2, H=1, S=8, D=64]$
  - Strides: $[512, 64, 64, 1]$ (standard BHSD)

&nbsp;&nbsp; cuDNN automatically masks out padding tokens during attention computation.

³ Ragged Layout.

&nbsp;&nbsp; For memory efficiency, variable-length sequences can be **packed** together without padding. This is called THD layout where $T = \sum(\text{seq\_len})$ is the total number of valid tokens.

&nbsp;&nbsp; **Requirements:**
- Must set ragged offset tensor via `tensor.set_ragged_offset(ragged_offset_tensor)`

&nbsp;&nbsp; **Ragged Offset Tensor:**
- Shape: $(B + 1, 1, 1, 1)$
- Contains cumulative token offsets in **elements** (not bytes)
- Last element is the total number of tokens

&nbsp;&nbsp; **Ragged Offset Multiplier (cuDNN 9.24+, UNIFIED forward only):**
- `tensor.set_ragged_offset_multiplier(value)` lets the ragged offsets be stored in coarser units; the engine multiplies each offset by `value` to recover element offsets.
- `max_total_seq_len_q` / `max_total_seq_len_kv` declare the **packed token totals** of the ragged Q and K/V. A ragged tensor's dims stay `(B, H, S_max, D)` and the per-sequence starts live in a device-side offset tensor, so the packed total is not otherwise expressible in the graph. Supplying it lets the implementation bound the token axis exactly rather than inferring an upper bound from the bound buffers' extents — which matters when a buffer is allocated larger than the tokens it holds, since rows past the real total are masked but still take part in `P @ V` and so must be finite. The values only ever tighten the inferred bound, never widen it, and are accepted only on a ragged layout. `sdpa_backward` has taken the same two arguments since cuDNN 9.6.
- Example: with a multiplier of $H \times D$, a token-unit cumulative-sequence-length tensor (e.g. `cu_seq_len_q`) can be bound directly as the ragged offset, avoiding a conversion pass.

- **Known issue (cuDNN 9.25 and later until a fix is recorded; f16/bf16, cc 10.0 / 10.3)**: the backend's native engines (forward engine 10, 3 with `implementation=COMPOSITE`, backward engine 5) build a plan for a ragged graph with more than 4096 sequences (a forward with one query token per sequence and `H_q == H_kv` runs) and fail in execute with `b > REMAP_MAX_BATCH`. The frontend keeps these engines off such a Python graph, and off a forward with one query token and grouped KV heads, until a cuDNN release with the fix is recorded in `THD_REMAP_BATCH_FIXED_IN` (`python/cudnn/sdpa/fwd/backend_guard.py` and `python/cudnn/sdpa/bwd/backend_guard.py`). In the backward only FROST can take over: declare `max_total_seq_len_q` and `max_total_seq_len_kv`, for at most 65535 sequences; otherwise the graph is declined. Not guarded: Python graphs with other operations than the SDPA and its epilogue gate, with shape overrides or with paged K/V, C++ graphs, and restored serialized plans.

&nbsp;&nbsp; **Memory Layout visualization:**

  &nbsp;&nbsp;&nbsp;&nbsp; *Example:*

  &nbsp;&nbsp;&nbsp;&nbsp; Same sequences "aa" and "bbb" packed together:<br />
  - `seq_len_q = [2, 3]`<br />
  - `seq_len_kv = [2, 3]`<br />

      ```
      Q = aabbb  (no padding, T=5 total tokens)
      ```

  - Dimensions: $[B=2, H=1, S=8, D=64]$ (S is still max sequence length)
  - Strides: $[512, 64, 64, 1]$ (the batch stride is ignored for ragged; head, sequence and feature strides still address storage)
  - **Ragged offset:** $[0, 2 \times H \times D, 5 \times H \times D] = [0, 128, 320]$

  &nbsp;&nbsp;&nbsp;&nbsp; *Partially Packed Layout:*<br />
  
  &nbsp;&nbsp;&nbsp;&nbsp; Tokens within each batch can be contiguous without being globally packed.<br />

  - Ragged offset: $[0, 4 \times H \times D, 7 \times H \times D] = [0, 256, 448]$
      ```
      Q = aa00bbb0  (batch 0 at offset 0, batch 1 at offset 4)
      ```

  &nbsp;&nbsp;&nbsp;&nbsp; *Not Supported:*<br />

  &nbsp;&nbsp;&nbsp;&nbsp; Tokens that are not contiguous within a batch cannot be represented.

  - `seq_len_q = [2, 3]`
      ```
      Q = a0abbb00bb000000  (tokens interleaved - NOT SUPPORTED)
      ```
&nbsp;&nbsp; **Note that Q,K,V and their gradients can be individually ragged or not.**<br /> 

&nbsp;&nbsp; **Backward Pass with THD:**

&nbsp;&nbsp; When using THD layout with cudnn,  maximum total tokens are needed  for efficient workspace allocation. If not set, defaults to $B \times S$ which may overallocate memory.

⁴ None, Causal, Sliding window, Additive Bias, Softcap, Arbitrary masking.

⁵ d_qo should be equal to d_kv. (Except when d_qk == 192 and d_vo = 128, which is also supported.)

### Important Notes on Support Surface
1. All attention flavors MHA, MQA, GQA are supported.
2. The head dim (d) should be a multiple of 8 for fp16/bf16 and multiple of 16 for fp8 data-types.
3. The seqlens s_q, and s_kv can have arbitrary value.
4. The layout of q,k,v,o and dq, dk, dv, do can be independent of each other.
5. **Dropout**: Randomly zeros some of the attention weights after the softmax as a form of regularization.
    You can configure dropout in two ways:
    - **Philox RNG dropout** (more performant): Provide:
      - An RNG seed tensor (INT32 or INT64)
      - An RNG offset tensor (INT32 or INT64)
      - A float representing the dropout probability (probability that any weight is set to zero)
      - (Debug only) Output RNG dump tensor to capture the generated dropout mask
    - **Custom dropout mask**: Provide:
      - A `dropout mask` tensor matching the attention weights' dimensions. Dimensions set to 1 will broadcast.
      - A `dropout scale` tensor to adjust remaining weights, typically $1 / (1 - \text{dropout probability})$.
6. Stats from fprop is supported (Max, Sum). In addition QKClip required for KimiK2, Qwen are also supported optionally.

## API
### SDPA FP16/BF16 Forward 

#### C++ API

```cpp
// returns [output, softmax_stats]
std::array<std::shared_ptr<Tensor_attributes>, 2> 
sdpa(std::shared_ptr<Tensor_attributes> q,
     std::shared_ptr<Tensor_attributes> k,
     std::shared_ptr<Tensor_attributes> v,
     SDPA_attributes options);
```

The `options` parameter of type `SDPA_attributes` is used to control the attributes of the forward operation, as detailed below:

```cpp
// Indicates that softmax_stats should be generated (useful during training).
// If false, the softmax_stats output will be nullptr.
SDPA_attributes& set_generate_stats(bool const value);

// Return softmax_stats in base 2, i.e. (max + ln(sum_exp)) * log2(e), instead of the
// default natural-log form max + ln(sum_exp). Matches flash-attention-style
// kernels that fold log2(e) into the softmax scale. Only affects softmax_stats.
SDPA_attributes& set_stats_use_log2(bool const value);

// Indicates whether the kernel should output max of attention score
// and numerically stable sum of exponents using normalized values wrt max score
SDPA_attributes& set_logit_max(std::shared_ptr<Tensor_attributes> value);
SDPA_attributes& set_score_sum_exp(std::shared_ptr<Tensor_attributes> value);

SDPA_attributes& set_attn_scale(std::shared_ptr<Tensor_attributes> value);
SDPA_attributes& set_attn_scale(float const value);

// DEPRECATED
// Calls set_generate_stats(!value) (note the negation of `value`).
SDPA_attributes& set_is_inference(bool const value);

// ========================== BEGIN paged attn options =====================
SDPA_attributes& set_paged_attention_k_table(std::shared_ptr<Tensor_attributes> value);
SDPA_attributes& set_paged_attention_v_table(std::shared_ptr<Tensor_attributes> value);
SDPA_attributes& set_paged_attention_max_seq_len_kv(int const value);
// ==========================  END  paged attn options =====================

// ========================== BEGIN    var len options =====================
SDPA_attributes& set_padding_mask(bool const value);

// integer tensor that specifies the sequence length of each batch
SDPA_attributes& set_seq_len_q(std::shared_ptr<Tensor_attributes> value);
SDPA_attributes& set_seq_len_kv(std::shared_ptr<Tensor_attributes> value);

// integer tensor of shape (B+1, 1, 1, 1) that specifies the cumulative sequence
// lengths (prefix sums, leading 0) of each batch. Mutually exclusive with
// set_seq_len_q/set_seq_len_kv; both tensors must be set together.
// Requires cuDNN 9.24+ and the UNIFIED implementation.
SDPA_attributes& set_cu_seq_len_q(std::shared_ptr<Tensor_attributes> value);
SDPA_attributes& set_cu_seq_len_kv(std::shared_ptr<Tensor_attributes> value);
// ==========================  END     var len options =====================

// ========================== BEGIN score mod options =====================
SDPA_attributes& set_score_mod(std::function<Tensor_t(Graph_t, Tensor_t)>);

// Use in combination to set diagonal masking
SDPA_attributes& set_diagonal_alignment(DiagonalAlignment_t const alignment);
SDPA_attributes& set_diagonal_band_left_bound(int const value);
SDPA_attributes& set_diagonal_band_right_bound(int const value);

// DEPRECATED
// Sets the diagonal position to TOP_LEFT
// calls set_diagonal_band_right_bound(0) if no right_bound was specified
SDPA_attributes& set_causal_mask(bool const value);

// DEPRECATED
// Sets the diagonal position to BOTTOM_RIGHT
// and calls set_diagonal_band_right_bound(0) if no right_bound was specified
SDPA_attributes& set_causal_mask_bottom_right(bool const value);

// DEPRECATED
// calls set_diagonal_band_left_bound(value)
SDPA_attributes& set_sliding_window_length(int const value);

SDPA_attributes& set_bias(std::shared_ptr<Tensor_attributes> value);

SDPA_attributes& set_block_mask(std::shared_ptr<Tensor_attributes> value);

SDPA_attributes& set_alibi_mask(bool const value);
// ==========================  END  score mod options =====================

// ========================== BEGIN   dropout options =====================
SDPA_attributes& set_dropout(float const probability,
                             std::shared_ptr<Tensor_attributes> seed,
                             std::shared_ptr<Tensor_attributes> offset);

SDPA_attributes& set_dropout(std::shared_ptr<Tensor_attributes> mask,
                             std::shared_ptr<Tensor_attributes> scale);

// for debugging dropout mask with seed and offset
SDPA_attributes& set_rng_dump(std::shared_ptr<Tensor_attributes> value);
// ==========================  END    dropout options =====================

// ========================== BEGIN   experimental options ================
// Sets the underlying SDPA implementation to use (default is AUTO).
SDPA_attributes& set_implementation(AttentionImplementation_t value);

// Use unfused mul/add in the softmax computation.
SDPA_attributes& set_unfuse_fma(bool const value);
// ==========================  END    experimental options ================

SDPA_attributes& set_compute_data_type(DataType_t value);
```

#### Python API

```python
graph.sdpa(
    q,                                    # Query tensor
    k,                                    # Key tensor (or container for paged attention)
    v,                                    # Value tensor (or container for paged attention)
    attn_scale=None,                      # Attention scale factor (float or tensor)
    bias=None,                            # Additive bias mask tensor
    block_mask=None,                      # Block mask tensor (128x128 tiles, UNIFIED only)
    use_alibi_mask=False,                 # Enable ALiBi positional encoding
    use_padding_mask=False,               # Enable variable sequence length masking
    seq_len_q=None,                       # Per-batch query sequence lengths
    seq_len_kv=None,                      # Per-batch key/value sequence lengths
    cu_seq_len_q=None,                    # Cumulative query sequence lengths (UNIFIED only)
    cu_seq_len_kv=None,                   # Cumulative key/value sequence lengths (UNIFIED only)
    diagonal_alignment=TOP_LEFT,          # Diagonal alignment: TOP_LEFT or BOTTOM_RIGHT
    diagonal_band_left_bound=None,        # Left bound for sliding window (None = no bound)
    diagonal_band_right_bound=None,       # Right bound for causal mask (0 = causal, None = no bound)
    dropout=None,                         # Dropout config: (prob, seed, offset) or (mask, scale)
    rng_dump=None,                        # Debug: output tensor for RNG dropout mask
    score_max=None,                       # Side output: per-row softmax max (natural units), fp32 (B, H_q, S_q, 1)
    score_sum_exp=None,                   # Side output: per-row sum of exp(s - max), fp32 (B, H_q, S_q, 1)
    paged_attention_k_table=None,         # Page table for K container
    paged_attention_v_table=None,         # Page table for V container
    paged_attention_max_seq_len_kv=None,  # Max KV sequence length for paged attention
    max_total_seq_len_q=None,             # Packed token total for Q (ragged tensors)
    max_total_seq_len_kv=None,            # Packed token total for KV (ragged tensors)
    generate_stats=None,                  # Output softmax stats for training (True/False)
    stats_use_log2=False,                 # Return stats as (max + ln(sum_exp)) * log2(e) instead of max + ln(sum_exp)
    implementation=AUTO,                  # SDPA implementation: AUTO, COMPOSITE, UNIFIED
    unfuse_fma=False,                     # Use unfused mul/add in the softmax computation
    softmax_precision=None,               # Softmax exponent precision: FLOAT (default) or HALF (FROST FP8 / MXFP8 engines, cc 10.7)
    attn_scale_prefolded=False,           # Q already carries attn_scale * log2(e); the engine applies no scale (FROST engines, cc 10.7)
    compute_data_type=NOT_SET,            # Computation data type
    name=None,                            # Operation name
)
```

**Args:**
- `q` (cudnn_tensor): The query data with shape $(B, H_q, S_q, D_{qk})$.
- `k` (cudnn_tensor): The key data. When `paged_attention_k_table` is provided, this is a container of non-contiguous key blocks.
- `v` (cudnn_tensor): The value data. When `paged_attention_v_table` is provided, this is a container of non-contiguous value blocks.
- `attn_scale` (Optional[Union[float, cudnn_tensor]]): Scale factor for attention scores. Typically $\frac{1}{\sqrt{d}}$. Default is None, which lowers to no scaling (1.0).
- `bias` (Optional[cudnn_tensor]): Additive bias mask for attention scores. Supports broadcasting.
- `sink_token` (Optional[cudnn_tensor]): Per-head attention-sink logit, fp32 with shape $(1, H_q, 1, 1)$ and broadcast over batch and query rows. It contributes one extra column to the softmax denominator: $p_j = e^{s_j} / (\sum_k e^{s_k} + e^{\text{sink}})$, so `stats`, `score_max` and `score_sum_exp` include the sink column (the sink logit participates in the max). For training, pass the same tensor as `sdpa_backward`'s `sink_token`, and a `dSink_token` tensor of the same shape to receive the sink gradient.
- `block_mask` (Optional[cudnn_tensor]): Block-level mask for 128x128 tiles. Only supported with UNIFIED implementation. On SM10x, the native backend requires cuDNN 9.26.0 or newer: older kernels can return NaNs when the first KV tile is masked out. This restriction is checked during native validation/planning; ordinary attention and FROST admission are unaffected. Because mask contents may change between executions, the requirement applies to every graph with a block-mask tensor, including one initially containing an all-visible mask.
- `use_alibi_mask` (Optional[bool]): Enable ALiBi (Attention with Linear Biases) positional encoding. Requires `diagonal_band_right_bound=0`.
- `use_padding_mask` (Optional[bool]): Enable variable sequence length masking. Must also provide a Q-side and a KV-side length tensor, each in per-batch (`seq_len_q`/`seq_len_kv`) or cumulative (`cu_seq_len_q`/`cu_seq_len_kv`) form.
- `seq_len_q` (Optional[cudnn_tensor]): Per-batch query sequence lengths with shape $(B, 1, 1, 1)$.
- `seq_len_kv` (Optional[cudnn_tensor]): Per-batch key/value sequence lengths with shape $(B, 1, 1, 1)$.
- `cu_seq_len_q` (Optional[cudnn_tensor]): Cumulative query sequence lengths (prefix sums with a leading 0) with shape $(B+1, 1, 1, 1)$ or 1-D $(B+1,)$ (promoted automatically), int32 or int64. Mutually exclusive with `seq_len_q` (a side cannot use both forms); a KV-side length tensor (`seq_len_kv` or `cu_seq_len_kv`) must also be provided, and `use_padding_mask=True` is required. The two sides may use different forms (e.g. `cu_seq_len_q` with `seq_len_kv`), which requires cuDNN 9.25+. Supplying `cu_seq_len_q` requires cuDNN 9.24+ and the UNIFIED implementation.
- `cu_seq_len_kv` (Optional[cudnn_tensor]): Cumulative key/value sequence lengths; same shape, type, and constraints as `cu_seq_len_q`.
- `diagonal_alignment` (Optional[cudnn.diagonal_alignment]): Alignment for diagonal masking. `TOP_LEFT` for standard causal, `BOTTOM_RIGHT` for prefix-LM style. It only composes with the diagonal-band bounds (`diagonal_band_left_bound`/`diagonal_band_right_bound`); `use_causal_mask` always applies a top-left mask and ignores this alignment. For a bottom-right causal mask use `use_causal_mask_bottom_right`.
- `diagonal_band_left_bound` (Optional[int]): Left bound for sliding window attention. Masks columns at or before `row_idx - left_bound`.
- `diagonal_band_right_bound` (Optional[int]): Right bound for causal masking. Set to 0 for causal mask. Masks columns beyond `row_idx + right_bound`.
- `dropout` (Optional[tuple]): Dropout configuration. Either `(probability, seed, offset)` for Philox RNG or `(mask, scale)` for custom mask.
- `rng_dump` (Optional[cudnn_tensor]): Debug tensor with shape $(B, H_q, S_q, S_{kv})$ and fp32 data that captures the Philox dropout mask. Its entries are the binary keep mask (0.0 or 1.0); the graph multiplies kept probabilities by $1/(1-p)$ before $P @ V$, so applying the mask to the softmax probabilities needs that same scale to reproduce `o`.
- `score_max` (Optional[cudnn_tensor]): Side output, fp32 $(B, H_q, S_q, 1)$: per query row the maximum of the (scaled) attention scores the softmax normalizes against, in natural units; with an attention sink the sink logit counts as one more column. See [Score side outputs](#score-side-outputs-score_max-score_sum_exp).
- `score_sum_exp` (Optional[cudnn_tensor]): Side output, fp32 $(B, H_q, S_q, 1)$: per query row $\sum_j e^{s_j - \max}$, the fp32 sum of exponentials normalized by `score_max` (the softmax denominator). `stats` $= $ `score_max` $+ \ln$ `score_sum_exp`.
- `paged_attention_k_table` (Optional[cudnn_tensor]): Page table with block offsets into the K container. It is int32 with shape `(B, 1, ceil(S_kv / page_size), 1)`; `page_size` is the third dimension of the K container, which is laid out `[num_pages, H_kv, page_size, D]`.
- `paged_attention_v_table` (Optional[cudnn_tensor]): Page table with block offsets into the V container. Same shape and dtype as `paged_attention_k_table`; the V container follows the K container's layout.
- `paged_attention_max_seq_len_kv` (Optional[int]): Logical maximum KV sequence length `S_kv`, used as given. It need not be a multiple of `page_size`: it is bounded by the capacity the page table addresses (table entries per request times `page_size`), so a 61-token maximum with `page_size=16` uses four table entries and stays 61. A `bias` or `rng_dump` must use this length as its last dimension. When it is omitted and both caches are paged, it is taken from `bias` or `rng_dump` if present, and otherwise inferred as that page capacity. Recommended when using paged attention.
- `generate_stats` (Optional[bool]): If True, output softmax statistics for backward pass. Required for training.
- `stats_use_log2` (Optional[bool]): If True, `stats` is returned in base 2, $\log_2(e)\,[\max + \ln(\sum e^{s - \max})]$, instead of the default natural-log form $\max + \ln(\sum e^{s - \max})$. This is the convention of flash-attention-style kernels (FA2/FA3, TRT-LLM) that fold $\log_2 e$ into the softmax scale, so consumers that mix LSE tensors from several backends (cascade/split-KV merges, speculative decoding) get one convention without an extra elementwise pass. Only affects `stats`; `score_max` and `score_sum_exp` are unchanged, and `sdpa_backward` still expects natural-log stats. Served by the FROST SDPA engines and, on cuDNN 9.27.0+, by both the `UNIFIED` and `COMPOSITE` implementations (`CUDNN_ATTR_OPERATION_SOFTMAX_STATS_LOG2` on the softmax operation descriptor used by both implementations); on older backends both decline it at validation, so only a FROST engine can serve it there.
- `implementation` (Optional[cudnn.attention_implementation]): SDPA implementation to use. `AUTO` (default), `COMPOSITE`, or `UNIFIED`.
- `unfuse_fma` (Optional[bool]): Use unfused mul/add in the softmax computation.
- `softmax_precision` (Optional[cudnn.data_type]): Precision of the softmax exponent and probability path. `None` (the default) is the f32 pipeline every engine runs and leaves the engine choice open. `HALF` asks for the f16x2 exponent arm of the FROST FP8 and MXFP8 forward engines on cc 10.7 (head-dim flavors 128, 192x128, 256 and 512): the exponent runs on packed f16 pairs and P is cast from f16 straight to the FP8 pair format, halving the transcendental work of the softmax warps. Numerics-changing (P moves by about one f16 ulp of the exponent), so it is an op attribute rather than a tuning knob: the cuDNN backend has no field for it, a set value keeps the graph on the python engines (`serialize()` and `key()` refuse it), and an engine without the arm declines instead of degrading. An explicit `FLOAT` is also a set value: it selects the f32 pipeline on the python engines only, so omit the attribute unless that is intended. `stats`, when requested, always come from the exact f32 row sum; on the d256 and d512 FP8 / MXFP8 kernels (which normalize O with a register row sum) a HALF forward without `stats` normalizes O with an f16 pair sum of the stored probabilities instead, so on those flavors O under HALF is not bit-identical with and without `generate_stats` (both within the family bound; d128, d192x128 and the FLOAT pipeline are unaffected). Forward only: `sdpa_backward` declines it. The f16 arm rounds the exponent argument to f16 before the FP8 cast of P, so a probability within one f16 rounding step of an FP8 code midpoint can land one code away from the f32 pipeline's (one E5M2 code is a 25 % step, one E4M3 code 12.5 %); on O that is at most one code step of that key's weight times its V -- rare, bounded, and budgeted by the FP8 test harnesses like the f32 pipeline's own midpoint flips.
- `attn_scale_prefolded` (Optional[bool]): Declares that Q was already multiplied by `attn_scale * log2(e)` (before quantization for FP8 / MXFP8 inputs), so the engine applies no softmax scale; `attn_scale` must stay unset. Served by the FROST MXFP8 and f16/bf16 forward engines on cc 10.7 (head-dim flavors 128, 192x128, 256 and 512; not over paged KV; not on per-tensor FP8, whose kernels fold the descale factors into the softmax scale). `stats` keep their usual form. On a graph without `stats`, `attn_scale_prefolded=True` together with `softmax_precision=HALF` fuses the per-score shift and the f32-to-f16 convert into one instruction per pair (measured 6-7 % faster on the d128 MXFP8 kernel at 32k context). `False` (or `0`) is the default and counts as unset. Forward only: `sdpa_backward` declines it.
- `causal_exclude_own_block` (Optional[int], `sdpa_mxfp8` only; `None` or `0` = plain causal): Tightens the causal mask so that query `i` reads only keys `j < B * floor(i / B)`, i.e. it also drops the query's own aligned block of `B` keys; rows `0 .. B-1` read no key (`O = 0`, `stats = -inf`). With `B = 32`, the MXFP8 V scale block, every columnwise V scale the kernel reads covers fully visible tokens only, so no later token can change how an earlier visible value is rounded ([TransformerEngine#3248](https://github.com/NVIDIA/TransformerEngine/issues/3248)). This is the completed-block half of causal MXFP8 attention whose P·V stays MXFP8: the caller computes the query's own block separately (for example with token-local V scales) and merges the two partials through their `stats`. Requires a causal mask (`use_causal_mask=True` or `diagonal_band_right_bound=0`, top-left or square bottom-right) without a sliding window. Served by the FROST SM100 MXFP8 forward engine on cc 10.0 / 10.3 at `B = 32` and D = 128, dense, unpadded and unpaged, including its split-KV and PackGQA plans; a top-left graph with `S_q > S_kv` and `S_kv` not a multiple of 128 declines it, as does every other engine. That engine is otherwise opt-in (`CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`), but a graph that sets this attribute is offered it without the flag, since nothing else can serve the graph. Numerics-changing, so it is an op attribute: the cuDNN backend has no field for it and a set value keeps the graph on the python engines. Forward only: `sdpa_mxfp8_backward` declines it.
- `compute_data_type` (Optional[cudnn.data_type]): Data type for internal computation.
- `name` (Optional[str]): Name for the operation.

**Returns:**
- `o` (cudnn_tensor): The output attention data with shape $(B, H_q, S_q, D_v)$.
- `stats` (Optional[cudnn_tensor]): Softmax statistics with shape $(B, H_q, S_q, 1)$ when `generate_stats=True`. Natural log by default ($\max + \ln \sum e^{s - \max}$); base 2 when `stats_use_log2=True`.

#### Configurable Options

- **Attention scale** (`attn_scale`): Applies a scaling factor to attention scores before the softmax, such as $\frac{1}{\sqrt{\text{d}}}$. Default is None, which lowers to no scaling (1.0). Can be passed as a float or as a tensor.
  - **Known issue (forward, f16/bf16, cc 9.0 / 10.0 / 10.3 / 10.7)**: the backend's native engine of these parts (engine 9 on cc 9.0, engine 10 on cc 10.x, and 18 on cc 10.7) returns a non-finite O and Stats for a float `attn_scale <= 0` wherever a score is masked (a causal band, or a sequence that ends inside a key tile). With a device-resident `attn_scale <= 0` on cc 10.3 (engine 10) and cc 10.7 (engine 18), ragged prefill without a causal mask also returns a finite but wrong O, and with one a non-finite O (cuDNN 9.30.0; NVBug 7360541). The frontend keeps these engines off graphs with a float `attn_scale <= 0` and off every graph with a device-resident `attn_scale`, whose sign is unknown while planning (the backend's engine 8 and FROST serve them), until a cuDNN release with the fix is recorded in `NONPOSITIVE_SCALE_NAN_FIXED_IN` (`python/cudnn/sdpa/fwd/backend_guard.py`). A pass-by-value `attn_scale` is not covered: execute checks its value. A device-resident FP32 `(1, 1, 1, 1)` `attn_scale` is served at any sign by FROST `sdpa_fwd_sm100_d128_multi_q` (engine 20535; cc 10.0 and 10.3, head dims up to 128, no bias or `kv_mask`), `sdpa_fwd_sm100_d128_single_q` (engine 20532; cc 10.0 and 10.3, FP16/BF16 K/V, dense, THD or paged, split-KV included), `sdpa_fwd_sm100_d256_lookahead` (engine 20519; cc 10.0 and 10.3, D256, FP16/BF16 K/V, dense, THD or paged, no bias or `kv_mask`), `sdpa_fwd_sm90_f16_three_wg` (engine 20540; cc 9.0, FP16/BF16 Q/K/V, dense, THD or paged, no bias or score outputs), `sdpa_fwd_sm107_d128_multi_q` (engine 20559; cc 10.7, FP16/BF16 K/V, dense, THD or paged, no bias or `kv_mask`), `sdpa_fwd_sm107_d256_lookahead` (engine 20557; cc 10.7, D256, FP16/BF16 THD Q/K/V, no bias or `kv_mask`), `sdpa_fwd_sm107_shared_single_q` (engine 20569; cc 10.7, paged MTP), `sdpa_fwd_sm107_shared_d256_lookahead` (engine 20570; cc 10.7, D256, FP16/BF16 paged K/V with THD queries, no bias or `kv_mask`) and `sdpa_fwd_sm120_f16_general` (engine 20544) and `sdpa_fwd_sm120_d256_all_compute` (engine 20537; both cc 12.0 and 12.1, FP16/BF16 Q, dense, THD or paged K/V, no bias), which load it at every launch. While the native engines are kept off, placement ranks those rows ahead of the backend's remaining plans for a device-resident `attn_scale` (NVBug 7360541).

- **Bias mask**: Applies an additive bias mask to attention scores. You must pass a bias tensor as specified in the tensors section below. The dimensions that are passed as 1 will apply a broadcasted mask over attention scores.

- **Block mask**: Masks out tiles of attention scores at a 128x128 block granularity. The block mask is a uint8 tensor where each bit represents whether a 128x128 tile should be computed (1) or masked out (0). This is supported with the UNIFIED implementation.

- **ALiBi mask**: Attention with Linear Biases (ALiBi) is an additive mask applied to the attention scores as described in the paper [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409). When using ALiBi, `diagonal_band_right_bound` must be set to exactly 0 (causal masking).

- **Padding mask** (Variable Sequence Length): Masks out padded time steps to ignore them in computation. You must pass per-batch sequence length tensors as specified in the tensors section below. In padded or ragged layout (discussed below) where the actual seqlen can be less than the max seqlens of a graph, certain batches can be skipped by setting the actual seqlen of the corresponding batch to 0.

- **Diagonal masking options**: These options control causal and sliding window masking:

- **Diagonal Alignment** (`diagonal_alignment`): Specifies where the diagonal starts. Options are:
  - `TOP_LEFT`: The diagonal starts at the top-left of the attention matrix. Used for standard causal masking.
  - `BOTTOM_RIGHT`: The diagonal starts at the bottom-right of the attention matrix, aligned with the actual sequence length. Useful for prefix-LM or when $S_q \neq S_{kv}$.

- **Diagonal Band Right Bound** (`diagonal_band_right_bound`): Specifies that attention scores beyond column `row_idx + right_bound` are masked with negative infinity. Setting this to 0 enables causal masking.

- **Diagonal Band Left Bound** (`diagonal_band_left_bound`): Specifies that attention scores at or before column `row_idx - left_bound` are masked with negative infinity. This enables sliding window attention. Note that `0` is not "no left bound": it masks every key at or before the diagonal, so with `diagonal_band_right_bound=0` every key is masked and the rows follow the empty-row convention (`O = 0`, see the `kv_mask` section). Omit the attribute to disable left masking.

- **Band bound limit (FROST forward engines)**: the FROST forward engines add band bounds to 32-bit token coordinates, so they decline `diagonal_band_right_bound >= 2**30` and `diagonal_band_left_bound > 2**30` at admission, on every architecture ([support](https://github.com/NVIDIA/cudnn-frontend/blob/develop/python/cudnn/sdpa/frost/support/README.md#forward-band-bound-limit)). The cuDNN backend engines and the FROST backward engines are not affected.

- **Common masking patterns**:
  - Causal mask (top-left): `diagonal_alignment=TOP_LEFT`, `right_bound=0`
  - Causal mask (bottom-right): `diagonal_alignment=BOTTOM_RIGHT`, `right_bound=0`
  - Sliding window: Set `left_bound` to window size
  - Band attention: Set both `left_bound` and `right_bound`

The legacy `use_causal_mask=True` flag selects top-left causal masking. Combining
it with `diagonal_alignment=BOTTOM_RIGHT` raises an error in every SDPA forward
and backward API, including FP8 and MXFP8. For bottom-right causal masking, use
`use_causal_mask_bottom_right=True`, or set the right band bound to zero with
`diagonal_alignment=BOTTOM_RIGHT`. The bound is named `diagonal_band_right_bound`
on `sdpa`, `sdpa_backward`, and `sdpa_mxfp8`, and `right_bound` on `sdpa_fp8`,
`sdpa_fp8_backward`, and `sdpa_mxfp8_backward`. An alignment alone, without a band
or causal flag, does not enable masking.

- **Paged attention**: Enables non-contiguous K/V caches to reduce memory fragmentation. See the [PagedAttention paper](https://arxiv.org/abs/2309.06180).
  - **Requirements**:
    - Pass the `paged_attention_k_table` tensor with block offsets into the K container (optional if K is not paged)
    - Pass the `paged_attention_v_table` tensor with block offsets into the V container (optional if V is not paged)
    - Enable `use_padding_mask=True` and pass sequence length tensors (`seq_len_q`, `seq_len_kv`, or the `cu_seq_len_*` forms) for both sides; paged caches are declined without them
    - Optionally pass `paged_attention_max_seq_len_kv` for the maximum KV sequence length (recommended)
  - **FROST engines** (opt-in, f16/bf16): paged decode and MTP graphs run a dedicated decode tile instead of the prefill pipeline. On the SM100 line: `S_q * pack_g <= 128` on the d128 flavor (`pack_g` = the packed head group for a PackGQA plan — `H_q/H_kv`, or its largest divisor of 128 — and 1 otherwise; `TILE_CGA_M=1`). On cc 10.7 (Rubin): the d256 flavor's swap-AB decode tile over a dense or a paged cache — PackGQA packs the whole group into the tile's Q rows (24/2 = 12 rows), the KV range splits (dense or paged) through the shared combine, which also applies the fused epilogue gate when the plan splits, and an MTP step rides it in token units (`S_q * G <= 16` packed rows in one unit of the 16-column tile, rows in (16, 32] on the 32-column tile, a packed group in up to two token units). Other shapes run the prefill pipeline. See `python/cudnn/sdpa/frost/SUPPORT_MATRIX_TRACKER.md`. On cc 10.7 (SM107) the f16/bf16 row serves paged KV for packed (THD / ragged-Q) queries on the d128 and d256 flavors, with or without `sink_token` -- prefill- and decode-shaped packed batches (per-request Q of 1 / 4 / 8), GQA with PackGQA, HND and NHD pools -- through the paged prefill pipeline; dense (BSHD) paged queries are declined there except the decode-shaped d256 graphs the decode tile serves (above), and a sink graph is never split on any row.
  - **MXFP8 page pools** (`sdpa_mxfp8` with `paged_attention_*`): the descales are page pools too (`descale_k [num_pages, H_kv, page_size, ceil4(D/32)]`, `descale_v [num_pages, H_kv, page_size/32, D]`, F8_128x4, so `page_size` is a multiple of 128; for D > 128 the `descale_v` planes are D-plane-major across the whole pool); the cuDNN backend has no engine for them -- the FROST MXFP8 engines serve them on the SM100 line (every native flavor, dense queries) and on cc 10.7 (d128 / d256, dense queries, sinks compose); THD (ragged-Q) queries over MXFP8 pools decline on every arch today. See `python/cudnn/sdpa/frost/SUPPORT_MATRIX_TRACKER.md`.
  - **FROST engines** (cc 10.7, f16/bf16): dense d128 graphs whose `S_q * pack_g <= 128` ride the same decode tile (`TILE_CGA_M=1`, the shared body compiled for sm_107a; issue #1472) and dense d128 GQA packs on the shared prefill body under a diagonal band (a mask-free graph whose rows fit the decode tile unpacked rides it unpacked); paged THD queries keep the prefill pipeline there. With `sink_token`, dense d128 decode / verify graphs inside the measured band (bottom-right causal `S_q <= 16` or mask-free `S_q == 1`, GQA 4 / 8 / 16, at least 32 (batch, KV-head) units, caches 1k-16k, no window) are served by these plans by default, without the opt-in flag. Paged THD queries with GQA 4 / 8 / 16 pack by default there, with or without `sink_token`, and a sink no longer changes the scheduling or tile-width choice of a paged THD plan. See `python/cudnn/sdpa/frost/SUPPORT_MATRIX_TRACKER.md`.
  - **Known issue (cuDNN 9.28.1 and later, before the applicable device fix is recorded; forward, f16/bf16, cc 10.0 / 10.3 / 10.7)**: the backend's native SM100 / SM107 engine (engine 10, and 18 on cc 10.7) returns a wrong O, without raising, for paged decode with one query token per sequence when (a) the queries are THD (ragged) at d128, or (b) the queries are dense and `H_q / H_kv >= 17` at head dim 65..128 with more than 256 KV rows declared. The frontend keeps these engines off such graphs (the backend's engine 8 and FROST serve them) until the applicable cuDNN fix is recorded in `PAGED_THD_SQ1_WRONG_O_FIXED_IN` or `PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE` (`python/cudnn/sdpa/fwd/backend_guard.py`). The same engines also return a wrong O for dense-Q paged decode with **page size 1** at any GQA ratio (measured on cuDNN 9.26.0.51 through 9.30.0.26 and a 9.31 development build, cc 10.0 and 10.7, d64 / d128). Fixed in cuDNN 9.30.0.38: the frontend keeps them off those graphs below 9.30.0 (`PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN`); 9.30.0 development builds, earlier or later, also report 9.30.0, so use the 9.30.0.38 release or a later release. The THD / GQA >= 17 cutoffs do not lift it.
  - **Known issue (cuDNN 9.30.0.38 and earlier, forward, per-tensor FP8, cc 10.0 / 10.3 / 10.7)**: the backend ignores keys, without raising, for E4M3 graphs with THD (ragged) queries of one token per sequence at `d_qk <= 64` without GQA (`H_q == H_kv`), paged or not: the even-numbered keys among the first 128 of every sequence are left out of O and Stats (measured on cuDNN 9.29.0.40 and 9.30.0.38 on B200, and on 9.30.0.38 on cc 10.7, in engine 10, and 18 on cc 10.7). cuDNN 9.30.0.39 fixes it, but every 9.30.0 build reports version 9.30.0, so the frontend keeps the backend off such graphs on every build up to 9.30.0 (`FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN` in `python/cudnn/sdpa/fwd/backend_guard.py`). FROST has no plan for them, so the graph raises a typed decline: use a later cuDNN, `d_qk >= 96`, or grouped KV heads.
  - **Known issue (cuDNN 9.24.0 and 9.25.0, forward, per-tensor FP8, cc 10.0 / 10.3)**: the backend's paged decode plan (engine 3 on 9.24.0, engine 10 on 9.25.0) returns a wrong O, without raising, for E4M3 Q / K / V at d128 with one query per sequence over a paged cache when O is BF16 (FP16 and E4M3 O are right; [#3303](https://github.com/NVIDIA/cudnn-frontend/issues/3303)). The frontend keeps both engines off such graphs below cuDNN 9.25.1 (`FP8_PAGED_SQ1_BF16_O_FIXED_IN` in `python/cudnn/sdpa/fwd/backend_guard.py`), and FROST serves them.
  - **Known issue (cuDNN 9.30.0.38 and earlier, forward, per-tensor FP8, cc 10.0 / 10.3 / 10.7)**: the backend hangs the GPU on packed (THD: ragged Q, K and V, no page table) graphs at `d_qk = 192`, `d_v = 128`, in its unified engines (10, and 18 on cc 10.7) and their composite counterparts (3, and 16 on cc 10.7). cuDNN 9.30.0.39 fixes it, but every 9.30.0 build reports version 9.30.0, so the frontend keeps these engines off such graphs on every build up to 9.30.0 (`FP8_THD_D192_HANG_FIXED_IN` in `python/cudnn/sdpa/fwd/backend_guard.py`). FROST serves the graphs it accepts; one it declines (for example a graph that requests Amax_S) raises a typed decline instead of hanging.
  - **Offset calculation**:
    - $K_{cache}[b,h,s,d] = K_{container}[page\_table\_k[b,1,s / bs_k, 1], h, s \mod bs_k, d]$
    - $V_{cache}[b,h,s,d] = V_{container}[page\_table\_v[b,1,s / bs_v, 1], h, s \mod bs_v, d]$
  - **Packed page tables**: Page tables can also use ragged offsets to pack only the necessary block indices, useful for frameworks that prefer packed representations.
  - **Pages a request cannot see**: every table entry must still name a valid page, but the contents of a whole page that no query row of the request can attend to do not affect `O` or `stats`, so they may hold anything, NaN included. Those are the slots past `ceil(seq_len_kv / page_size)` and, under a left window (`diagonal_band_left_bound`), the pages wholly before the first key the request's first query row sees: serving engines recycle both. The FROST engines (FP16/BF16, FP8 and MXFP8) zero-fill these loads. Keys inside a live page that a row masks still enter `P @ V` with weight 0 and must be finite. That includes the unwritten rows past `seq_len_kv` in the last live page, so a pool allocated uninitialized (`torch.empty`) or recycled must have those rows zeroed or written; only the batch-invariant engines zero them themselves. The cuDNN backend engines do not yet honor this for pages before the window ([#3194](https://github.com/NVIDIA/cudnn-frontend/issues/3194)) or, with FP8 caches, for the slots past the live pages ([#1416](https://github.com/NVIDIA/cudnn-frontend/issues/1416)).

- **Implementation**: Select the underlying SDPA implementation:
  - `AUTO` (default): Auto-selects the best implementation. Recommended for most users.
  - `COMPOSITE`: Standard cuDNN graph representing SDPA as distinct operations.
  - `UNIFIED`: Optimized fused SDPA operation: the forward from cuDNN 9.13.1 (supports a subset of features including block masking), the FP16 / BF16, FP8 and MXFP8 backward from cuDNN 9.30 (see `sdpa_backward` and `sdpa_fp8_backward`).

- **Unfuse FMA** (`unfuse_fma`): Uses unfused mul/add in the softmax computation.

- **Generate stats** (`generate_stats`): When `True`, outputs softmax statistics needed for backward pass during training. Set to `True` for training, `False` for inference.

- **Stats in base 2** (`stats_use_log2`): Returns `stats` as $\log_2(e)\,[\max + \ln(\sum e^{s - \max})]$ rather than the natural-log default. The value is exactly the natural-log stats times $\log_2 e$, so it is a convention switch, not a different quantity; the backward pass is unaffected and continues to take natural-log stats.

#### Per-key mask (`kv_mask`, python engines only)

`kv_mask` is an optional input tensor of shape $(1 \mid B, 1, 1, S_{kv})$ (one entry per key, contiguous along $S_{kv}$; a
batch extent of 1 broadcasts one row over the batch) in one of two forms:

- **BOOLEAN** (the bit-word form): a key whose entry is `False` is excluded from every query's softmax, exactly like a key
  at or past `seq_len_kv`. A query whose every key is masked follows this frontend's empty-row convention (`O = 0`,
  `stats = −inf`), not the uniform average an eager finite `−1e9` bias produces — see the conventions paragraph below.
- **An additive vector** in the Q/K/V dtype or FLOAT: its values are added to the scaled scores of every query row
  (`s·scale + v`, the eager models' finite `−1e9` fold applied as a VALUE), so a key at `−1e9` contributes `exp(−1e9) = 0`
  while a row whose every key is `−1e9` is the uniform average of V, exactly as in eager math; a `−inf` entry reproduces the
  BOOLEAN form. The vector is read as 16-byte granules: $S_{kv}$ must be a multiple of 8 and a batch stride a 16-byte
  multiple (a 16-bit vector must be the Q/K/V dtype; cast an fp16 vector for a bf16 graph). An fp32 vector together with the
  additive `bias` runs the 64-wide KV tile only: the heuristics pick `TILE_N = 64` for that pair (its 128-wide rendering spills on
  the softmax role), an explicit `TILE_N = 128` request is declined typed rather than degraded, and casting the fp32 mask to the
  Q/K/V dtype is the fast path.

Both forms compose with the padding mask, every diagonal band (bottom-right causal included) and the additive `bias` (the
graph contract does not admit bottom-right causal together with `bias`). The cuDNN backend has no field for `kv_mask`, so a
graph that binds it is served by the python engines that fold it (today the SM107 f16/bf16 32- and 64-wide tiles at any
$S_{kv}$ -- neither form stages anything in shared memory; the same tiles take the additive `bias` as a resident SMEM block up
to the sequence lengths listed in the support matrix, and the heuristics then pick the narrowest cluster width whose block
holds the sequence); binding it on any other configuration makes the graph unsupported rather than silently unmasked.

#### Low-bit K/V storage (`descale_k`, `descale_v`, `block_descale_k`, `block_descale_v`, python engines only)

**Which SDPA node.** Choose by MMA precision. `sdpa` runs a 16-bit MMA: FP16 or BF16 Q and O, with K/V in Q's dtype or
stored in a low-bit format that the kernel widens exactly into the 16-bit MMA. `sdpa_fp8` runs an FP8 MMA (per-tensor
FP8 Q, K and V), and `sdpa_mxfp8` an MXFP8 one. A graph whose Q is FP8 belongs on `sdpa_fp8`.

On `sdpa`, the K/V dtype is read from the K and V tensors, and a scale's granularity is read from its shape. There is no
mode flag. The two scales multiply the stored values: the graph computes attention over `K * descale_k` and
`V * descale_v`.

| K / V dtype (both the same) | `descale_k` / `descale_v` | Granularity (from the scale's shape) |
|---|---|---|
| Q's dtype (FP16 / BF16) | must be unset | -- |
| FP8 E4M3 / E5M2 | optional, each independently; unset means 1 | per tensor: a (1, 1, 1, 1) pass-by-value FLOAT, positive and finite at execute. Or per (token, KV head), both set: FLOAT device tensors with the K / V dims and D replaced by 1, addressed like K / V (the same page tables when paged) |
| FP4 E2M1 | required (1.0 allowed), plus `block_descale_k` / `block_descale_v`, both required | `descale_*`: per tensor, as above. `block_descale_*`: FP8 E4M3 block scales, one per 16 elements along D, with the K / V dims and D replaced by D / 16, addressed like K / V (the same page tables when paged) |

FP4 K / V are declared with logical element dims `(..., D)` and element strides. `block_descale_v_layout` names the V
scales' layout inside a page: `"linear"` (the default) or `"token_swizzle_4"`, the 4-token swizzle FlashInfer's NVFP4 KV
cache uses (`v_sf_swizzled`). The scale bytes cannot tell the two apart, so the layout is declared. The swizzle is valid
only for a paged cache whose page size is a multiple of 4. An FP4 value times its E4M3 block scale has at most 6
significant bits, so the widening into the 16-bit MMA is exact.

Per-(token, KV head) scales follow FlashInfer's `e4m3kv_th` term. The score of key k is multiplied by its K scale
before the mask and the maximum. Its probability is multiplied by its V scale before the cast to the PV operand. The
row sum uses the unscaled probabilities. Block scales and per-key scales serve dense K / V under dense or padded Q, and
paged K / V under dense, padded or THD Q. On SM90, SM100, SM103 and (batch-invariant class) SM107, per-key scales at D64 and D128 also serve ragged (non-paged THD) K / V under
THD Q: each scale tensor carries its K / V tensor's ragged offset tensor (the same tensor, addressing the same token rows),
so a sequence's scales start at its K / V token origin. The K / V buffers must bind at their declared token stride. Block
scales over ragged K / V are refused.

`descale_k` multiplies the softmax scale. `descale_v` multiplies O inside the kernel before its one output rounding, so
there is no separate scaling pass. Descales need a static `attn_scale` (not a tensor, not `attn_scale_prefolded`) and are
forward only. Every rule in the table is checked in one place, at `validate()`, and a violation is refused with an error
that names the operand. The cuDNN backend does not take descales on this path. Today the FROST SM100 / SM103 single-Q
row and the batch-invariant class (engine 20572; at D256 engines 20573 for decode, also over pages of 1, 2 or 4 keys, and 20574, FP8 K/V with per-tensor
or per-(token, KV head) descales and NVFP4 K/V with block scales; on SM107 engines 20577 and 20584
with the same limits, except per-(token, KV head) descales and NVFP4 K/V at D256) serve them; see the
[SM100 support page](https://github.com/NVIDIA/cudnn-frontend/blob/develop/python/cudnn/sdpa/frost/support/sm100.md) and the
[SM107 support page](https://github.com/NVIDIA/cudnn-frontend/blob/develop/python/cudnn/sdpa/frost/support/sm107.md).
On cc 8.0, 8.6 and 8.9 the SM80 forward row serves FP8 K/V with per-tensor descales at D64 and D128, dense or paged
K/V under dense Q; see the
[SM80 support page](https://github.com/NVIDIA/cudnn-frontend/blob/develop/python/cudnn/sdpa/frost/support/sm80.md).

#### Per-row key mask (`key_mask`, batch-invariant class only)

`key_mask` is an optional int32 input of shape $(B, 1, S_q, W)$, one row of keep bits per query token shared by every head,
contiguous along $W$: row $(b, s)$ sees key $k$ iff bit $k \bmod 32$ of word $\lfloor k / 32 \rfloor$ is set. The bits are
ANDed with the padding mask, the diagonal band and causal masking, so a bit past `seq_len_kv` or past the causal edge is
ignored. $W$ covers the KV walk in whole 128-key tiles: $W \ge 4 \lceil S_{kv} / 128 \rceil$, where paged K/V count the
block table's capacity (`max_pages * page_size`). One mask expresses a speculative-decoding tree, an explicit key set or a set
of key ranges. A query with no visible key follows the empty-row convention (`O = 0`, `stats = −inf`, or the sink logit).

The mask never narrows the KV walk: a row walks the tiles its causal and padding bounds give it, so a mask equal to the
causal pattern stores the causal graph's bits. The cuDNN backend has no field for `key_mask`; the SM100 / SM103
batch-invariant class (numerical note `BATCH_INVARIANT`, engines 20572, 20573, 20574 and 20578) serves it over dense or padded
queries with FP16 / BF16 K/V, engines 20572 (D64 / D128) and 20574 (D256, the fused fold) also over THD (ragged) queries;
on SM107 engine 20577 serves it at D64 / D128 over dense, padded or THD queries and engines 20585 and 20586 serve it as
20573 and 20578 do, and any other graph that binds it is unsupported rather than
silently unmasked. Under THD queries the mask keeps its padded $(B, 1, S_q, W)$ form, with $S_q$ the declared maximum query
length: row $(b, s)$ is request $b$'s query token $s$, and the rows past a request's length are never read.

A key set that reaches keys after its query (no causal edge) together with a sliding window is the band with
`diagonal_alignment=BOTTOM_RIGHT`, the window as `diagonal_band_left_bound` and a `diagonal_band_right_bound` past every key:
the bottom-right anchor puts the window at each query's own position, a bottom-right anchor needs a right bound, and one past
every key masks nothing; it must stay below $2^{30}$ (see the band bound limit above).

#### Score side outputs (`score_max`, `score_sum_exp`)

The two optional ports expose the operands the softmax statistics are built from, per query row and in natural units:
`score_max` $= \max_j s_j$ over the row's unmasked (scaled, biased) scores and `score_sum_exp` $= \sum_j e^{s_j - \max}$ as the
fp32 sum of exponentials, so `stats` $=$ `score_max` $+ \ln$ `score_sum_exp` to fp32 rounding. `score_max` is the raw row
maximum of the scaled scores themselves (the value a reference computes as `scores.amax(-1)`), not the $\log_2 e$-scaled
maximum a flash-attention-style kernel carries internally, so it compares directly with a reference's row maximum. With an attention sink the
sink logit is one more softmax column: it enters the max and contributes $e^{\text{sink} - \max}$ to the sum. `stats_use_log2`
scales `stats` alone; the two side outputs keep their natural units. Both tensors are fp32 $(B, H_q, S_q, 1)$ in any
non-overlapping B/H/S stride order, and either may be requested without the other and without `generate_stats`.

**Rows without a single valid key** — a batch with `seq_len_kv = 0`, a bottom-right row above the diagonal, a query row at or
past `seq_len_q` — follow the same convention as `O` and `stats` on this frontend's engines (`O = 0`, `stats = −inf`):
`score_max = −inf` and `score_sum_exp = 0`; with a sink the row holds the sink's mass alone, `score_max = sink_logit`,
`score_sum_exp = 1` (`stats = sink_logit`). Two other conventions are in circulation and matter when results are compared
across libraries: some kernels zero such rows (`o = lse = max = 0`) when the mask is given as per-row key lengths, while a
dense finite mask value leaves them un-zeroed (`lse = max = −1e9`, `o` = the uniform average of `V`); eager PyTorch with a finite
additive mask likewise returns the uniform average. Compare rows that have at least one key, and assert the degenerate rows against the convention of the implementation
under test.

Under `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1` the FROST f16/bf16 forward engines serve both ports on their d128 prefill flavor
(SM100 / SM103 and SM107: dense, unsplit, unpaged plans of the 2-CTA tile; the outputs are stored by the kernel's epilogue
next to `stats`, with `O` bitwise unchanged and `stats` within one fp32 rounding of the plan without them).

On SM90, FROST FP16/BF16 forward supports unsplit, unpaged plans without the `BATCH_INVARIANT` note.
Dense plans can write `score_max` with or without `stats`, using independent strides. A live row with no visible keys
includes the sink if present. Rows beyond `seq_len_q` receive `-inf` even with a sink.
Packed THD plans can return either or both score outputs alongside optional `stats`. All requested row statistics
share one packed layout and ragged-offset tensor, independent of Q and O. Only live rows are written.
Packed score outputs exclude sinks, bias and PackGQA. See `python/cudnn/sdpa/frost/support/sm90.md` for engine limits.

#### Limitations

- Head dimension must be a multiple of 8.
- Q, K, V and O (and dO, dQ, dK, dV in backward) must meet the tensor's declared alignment, 16 bytes by default. If an addressed non-unit stride is not a whole number of alignments in bytes, the native lowering declines the graph. For an operand with a ragged-offset tensor, offsets replace the batch stride, so that unused stride is exempt at build time and in runtime shape overrides; its head and sequence strides remain checked. The caller must still provide aligned sequence starts through the ragged offsets. If a device pointer is misaligned, `execute` refuses it before launching. Without these checks, the native kernels returned wrong output on SM90/SM100 and faulted on SM80/SM89 ([#1571](https://github.com/NVIDIA/cudnn-frontend/issues/1571)).
- ALiBi requires causal masking (`diagonal_band_right_bound=0`).
- Block masking is only supported with the UNIFIED implementation.
- On Ampere/Ada architectures the backend is limited to head dimensions up to 256 for prefill, 128 for decode and backward. When the backend declines the graph, the FROST backward rows (`sdpa_bwd_sm80` on cc 8.0, `sdpa_bwd_sm89` on cc 8.6 and cc 8.9) serve FP16/BF16 head pairs with `D_QK <= 576` and `D_V <= 512`; see the [SM80](https://github.com/NVIDIA/cudnn-frontend/blob/develop/python/cudnn/sdpa/frost/support/sm80.md) and [SM89](https://github.com/NVIDIA/cudnn-frontend/blob/develop/python/cudnn/sdpa/frost/support/sm89.md) support pages.

#### Fused epilogue gate (FROST, SM107)

A gated attention tail -- the SDPA output multiplied by the sigmoid of a per-element gate tensor `G` of O's shape,
`O_gated = O * sigmoid(G)` -- is built as three graph nodes, an `sdpa` (or `sdpa_fp8` / `sdpa_mxfp8`) node followed by
`sigmoid` and `mul` pointwise nodes on `O`. The Rubin d256 FROST forward engines serve the whole tail fused when they
serve the graph: the MXFP8 row (`sdpa_fwd_prefill_sm107_mxfp8`) is offered by default and leads on cc 10.7, so the fused
tail is its default execution; the half row (`sdpa_fwd_prefill_sm107`) is offered by default but its placement keeps the
backend first for dense d256 graphs, which then run the tail unfused as the three nodes -- it serves the tail fused when it
leads the plan list, when the backend declines, or under `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`; the FP8 row
(`sdpa_fwd_prefill_sm107_fp8`) serves it under that flag. On the fused path the gate tile is TMA-staged by the kernel's load
warp and applied in the epilogue after the
dead-row select, so the gated `O` (and the quantized `O` on the FP8 / MXFP8 rows) is written once. Served today at
`d_qk = d_v = 256` with a bf16 `G`, dense / unsplit / non-PackGQA / non-paged layouts; any other combination
falls back to the unfused three-node execution -- with one exception on the f16/bf16 engine: a decode-shaped
graph (`S_q` times the packed GQA group within the decode tile's routed rows: 16 in one unit of the 16-column
tile, (16, 32] on the 32-column tile, a packed group in up to two token units) whose plan splits the KV range
runs on the d256 decode tile, and there the gate is applied by the split **combine** on the fp32 merged value
before the single cast (the
same `h * tanh(g / 2) + h` arithmetic as the fused epilogue: one rounding, so the split and the unsplit gated
plans differ only by the attention's summation order), over a dense or a paged cache, packed or not -- not when the graph enables
execute-time shape overrides (the combine binds `G` to the declared shape; such a graph keeps the unsplit fused kernel). Two
contracts hold on the fused path: `Stats` (LSE) is
independent of `G`, and `Amax_O` -- an output of the `sdpa` node, which precedes the gate on the graph -- is the
amax of the **un-gated** normalised `O` (in `scale_o` units on FP8, unscaled on MXFP8), while the stored `O` is
the gated value. The per-engine claims are tracked in
[`python/cudnn/sdpa/frost/SUPPORT_MATRIX_TRACKER.md`](../../python/cudnn/sdpa/frost/SUPPORT_MATRIX_TRACKER.md).

```python
o, stats = graph.sdpa(name="sdpa", q=q, k=k, v=v, generate_stats=True, attn_scale=scale, use_causal_mask=True)
o.set_dim(o_dims).set_stride(o_strides)          # the sdpa output stays VIRTUAL but declared; the mul output is the real O
gate = graph.tensor(name="gate", dim=o_dims, stride=o_strides, data_type=cudnn.data_type.BFLOAT16)
o_gated = graph.mul(a=o, b=graph.sigmoid(input=gate, name="sig"), name="gated")   # the tail the engine fuses
o_gated.set_output(True).set_dim(o_dims).set_stride(o_strides).set_data_type(cudnn.data_type.BFLOAT16)
```

The same fusion is reachable without the graph API through the
[gated attention block](/operations/Attention/gated_attention_block) (`fuse_gate=True`).

#### Tensors
##### Input Tensors

| Tensor Name                                    | Device     | Data Type      | Dimensions                                                                                                     |
|------------------------------------------------|------------|----------------|----------------------------------------------------------------------------------------------------------------|
| Q                                              | GPU        | FP16 or BF16   | $(B, H_{q}, S_{q}, D_{qk})$                                                                                    |
| K                                              | GPU        | FP16 or BF16   | $(B, H_{k}, S_{kv}, D_{qk})$, or $(num\_blocks_{k}, H_{k}, bs_{k}, D_{qk})$ in case of paged K cache           |
| V                                              | GPU        | FP16 or BF16   | $(B, H_{v}, S_{kv}, D_{v})$, or $(num\_blocks_{v}, H_{v}, bs_{v}, D_{v})$  in case of paged V cache            |
| (Bias mask) Bias Mask                          | GPU        | FP16 or BF16   | $(1, 1, S_{q}, S_{kv})$, $(1, H_{q}, S_{q}, S_{kv})$, $(B, 1, S_{q}, S_{kv})$, or $(B, H_{q}, S_{q}, S_{kv})$  |
| (Padding mask/Paged Caches) Sequence Length Q  | GPU        | INT32          | $(B, 1, 1, 1)$                                                                                                 |
| (Padding mask/Paged Caches) Sequence Length KV | GPU        | INT32          | $(B, 1, 1, 1)$                                                                                                 |
| (Philox RNG Dropout) Seed                      | CPU or GPU | INT32 or INT64 | $(1, 1, 1, 1)$                                                                                                 |
| (Philox RNG Dropout) Offset                    | CPU or GPU | INT32 or INT64 | $(1, 1, 1, 1)$                                                                                                 |
| (Custom Dropout Mask) Mask                     | GPU        | FP16 or BF16   | $(1, 1, S_{q}, S_{kv})$, $(1, H_{q}, S_{q}, S_{kv})$, $(B, 1, S_{q}, S_{kv})$, or $(B, H_{q}, S_{q}, S_{kv})$  |
| (Custom Dropout Mask) Scale                    | GPU        | FP32           | $(1, 1, 1, 1)$                                                                                                 |
| (Packed Layout) Ragged Offset                  | GPU        | INT32          | $(B + 1, 1, 1, 1)$                                                                                             |
| (Paged Attention) Page Table K                 | GPU        | INT32          | $(B, 1, ceil(S_{kv}/bs_{k}), 1)$                                                                               |
| (Paged Attention) Page Table V                 | GPU        | INT32          | $(B, 1, ceil(S_{kv}/bs_{v}), 1)$                                                                               |
| (Paged Attention) Max Sequence Length KV       | CPU        | INT32 or INT64 | $(1, 1, 1, 1)$                                                                                                 |

##### Output Tensors

| Tensor Name                         | Device     | Data Type    | Dimensions                   |
|-------------------------------------|------------|--------------|------------------------------|
| O                                   | GPU        | FP16 or BF16 | $(B, H_{q}, S_{q}, D_{v})$   |
| Stats (training only)               | GPU        | FP32         | $(B, H_{q}, S_{q}, 1)$       |
| (Philox RNG Dropout) RNG Dump       | GPU        | FP32         | $(B, H_{q}, S_{q}, S_{kv})$  |

Where:

- $B$ is the batch size
- $H_{q}$ is the number of query heads
- $H_{k}$ is the number of key heads
- $H_{v}$ is the number of value heads
- $S_{q}$ is the sequence length of the query
- $S_{kv}$ is the sequence length of the key and value
- $D_{qk}$ is the embedding dimension per head of query and key
- $D_{v}$ is the embedding dimension per head of value
- $bs_{k}$ is the (power of 2) block size of the K container
- $bs_{v}$ is the (power of 2) block size of the V container
- $num\_blocks_{k}$ is the number of blocks in the K container
- $num\_blocks_{v}$ is the number of blocks in the V container


#### Samples and Tests

- Python forward sample: [samples/python/50_sdpa_forward.ipynb](https://github.com/NVIDIA/cudnn-frontend/blob/main/samples/python/50_sdpa_forward.ipynb)

- Python backward sample: [samples/python/51_sdpa_backward.ipynb](https://github.com/NVIDIA/cudnn-frontend/blob/main/samples/python/51_sdpa_backward.ipynb)

- Python prefill sample with paged caches: [samples/python/52_sdpa_with_paged_caches.ipynb](https://github.com/NVIDIA/cudnn-frontend/blob/main/samples/python/52_sdpa_with_paged_caches.ipynb)

- Python decode sample with packed paged caches: [samples/python/53_sdpa_decode_with_paged_caches.ipynb](https://github.com/NVIDIA/cudnn-frontend/blob/main/samples/python/53_sdpa_decode_with_paged_caches.ipynb)

- C++ sample: [samples/cpp/sdpa](https://github.com/NVIDIA/cudnn-frontend/tree/main/samples/cpp/sdpa)

- Python tests (v2 with randomized configurations): [test/python/sdpa/graph/test_mhas_v2.py](https://github.com/NVIDIA/cudnn-frontend/blob/main/test/python/sdpa/graph/test_mhas_v2.py)


**Example Usage:**

```python
import cudnn
import torch
import math

# Create graph
graph = cudnn.pygraph(
    io_data_type=cudnn.data_type.HALF,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
)

# Create tensor descriptors
q = graph.tensor_like(q_gpu)
k = graph.tensor_like(k_gpu)
v = graph.tensor_like(v_gpu)

# Forward pass with causal masking
o, stats = graph.sdpa(
    name="sdpa",
    q=q,
    k=k,
    v=v,
    attn_scale=1.0 / math.sqrt(d),
    generate_stats=True,                          # For training
    diagonal_band_right_bound=0,                  # Causal mask
    diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT,
)

o.set_output(True).set_dim(shape_o).set_stride(stride_o)
stats.set_output(True).set_data_type(cudnn.data_type.FLOAT)

# Build and execute
graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
```
#### Batch-invariant forward (SM90)

Request the `BATCH_INVARIANT` numerical note on the forward graph:

```python
o, stats = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=scale, use_causal_mask_bottom_right=True)
...
g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
g.build_operation_graph()
g.create_execution_plans([cudnn.heur_mode.A])
```

On Hopper (cc 9.0) the note selects `sdpa_fwd_sm90_bi`, and the backend is not consulted. A token's O and Stats bits then
depend only on its own Q, K, V and position: the same token computes the same bits in a training forward, a ragged or
paged prefill, a chunked prefill and a decode step, whatever the batch around it, the plan's knobs or the SM count. The
engine serves the three-warpgroup body's layouts (dense, THD, dense-Q and THD-Q paged K/V, sinks, windows, PackGQA) with a
positive `attn_scale` and no additive bias. For dense queries, and THD queries over paged K/V, up to D256 the `KV_CHUNK_SPLIT` knob splits the KV range by
absolute 512-key chunk for decode parallelism; split and fused plans store the same bits. Dense, uniform-length D128 prefill also runs
on the dedicated D128 body's 128 x 128 tile, again with the same bits. A graph it cannot serve raises
`cudnnGraphNotSupportedError`
instead of running a non-invariant plan. The class and its proofs are described in
[the SM90 support page](../../python/cudnn/sdpa/frost/support/sm90.md#batch-invariant-class) and
[determinism](determinism.md#sm90-batch-invariant-sdpa-forward).

#### Batch-invariant classes (SM100 / SM103)

The `batch_invariant` attribute of `sdpa` picks the class and also requests the note:

```python
o, stats = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=scale, use_causal_mask_bottom_right=True,
                  batch_invariant="prefill_optimized")  # or "decode_optimized" (the default, same as True or the note alone)
```

`decode_optimized` folds each row in absolute 512-key chunks, so a decode step can split a long cache across CTAs.
`prefill_optimized` folds every key tile of a row in one pass with no KV split, which lets the prefill bodies keep O on
chip; it suits prefill-only workloads (diffusion LMs, scoring). Rows of at most 512 keys store the same bits in both
classes, longer rows do not. The classes, their engines and limits are in
[the SM100 support page](../../python/cudnn/sdpa/frost/support/sm100.md#batch-invariant-class).

### SDPA FP16/BF16 Backward

This operation computes gradient tensors for scaled dot product attention (SDPA) using the FlashAttention-2 algorithm as described in the paper [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691). You are required to pass the stats tensor from the forward operation to the backward operation as input.

#### C++ API
```cpp
// returns [dQ, dK, dV]
std::array<std::shared_ptr<Tensor_attributes>, 3>
sdpa_backward(std::shared_ptr<Tensor_attributes> q,
              std::shared_ptr<Tensor_attributes> k,
              std::shared_ptr<Tensor_attributes> v,
              std::shared_ptr<Tensor_attributes> o,
              std::shared_ptr<Tensor_attributes> dO,
              std::shared_ptr<Tensor_attributes> stats,
              SDPA_backward_attributes);
```

The `options` parameter of type `SDPA_backward_attributes` is used to control the attributes of backward operation, as detailed below:

```cpp
SDPA_backward_attributes& set_attn_scale(std::shared_ptr<Tensor_attributes> value);
SDPA_backward_attributes& set_attn_scale(float const value);

// ========================== BEGIN    var len options =====================
SDPA_backward_attributes& set_padding_mask(bool const value);

// integer tensor that specifies the sequence length of each batch
SDPA_backward_attributes& set_seq_len_q(std::shared_ptr<Tensor_attributes> value);
SDPA_backward_attributes& set_seq_len_kv(std::shared_ptr<Tensor_attributes> value);

// Token-axis capacity bounds, including gaps between sequences, used for workspace allocation
SDPA_backward_attributes& set_max_total_seq_len_q(int64_t const value);
SDPA_backward_attributes& set_max_total_seq_len_kv(int64_t const value);
// ==========================  END     var len options =====================

// ========================== BEGIN score mod options =====================
SDPA_backward_attributes& set_score_mod(std::function<Tensor_t(Graph_t, Tensor_t)>);

// Use in combination to set_diagonal_alignment to set (bottom right) causal masking
SDPA_backward_attributes& set_diagonal_alignment(DiagonalAlignment_t const alignment);
SDPA_backward_attributes& set_diagonal_band_left_bound(int const value);
SDPA_backward_attributes& set_diagonal_band_right_bound(int const value);

// DEPRECATED
// Sets the diagonal position to TOP_LEFT
// calls set_diagonal_band_right_bound(0) if no right_bound was specified
SDPA_backward_attributes& set_causal_mask(bool const value);

// DEPRECATED
// Sets the diagonal position to BOTTOM_RIGHT
// and calls set_diagonal_band_right_bound(0) if no right_bound was specified
SDPA_backward_attributes& set_causal_mask_bottom_right(bool const value);

// DEPRECATED
// calls set_diagonal_band_left_bound(value)
SDPA_backward_attributes& set_sliding_window_length(int const value);

SDPA_backward_attributes& set_bias(std::shared_ptr<Tensor_attributes> value);
SDPA_backward_attributes& set_dbias(std::shared_ptr<Tensor_attributes> value);

SDPA_backward_attributes& set_alibi_mask(bool const value);
// ==========================  END  score modoptions =====================

// ========================== BEGIN   dropout options =====================
SDPA_backward_attributes& set_dropout(float const probability,
                                      std::shared_ptr<Tensor_attributes> seed,
                                      std::shared_ptr<Tensor_attributes> offset);
SDPA_backward_attributes& set_dropout(std::shared_ptr<Tensor_attributes> mask,
                                      std::shared_ptr<Tensor_attributes> scale,
                                      std::shared_ptr<Tensor_attributes> scale_inv);

// for debugging dropout mask with seed and offset
SDPA_backward_attributes& set_rng_dump(std::shared_ptr<Tensor_attributes> value);
// ==========================  END    dropout options =====================

SDPA_backward_attributes& set_deterministic_algorithm(bool const value);

SDPA_backward_attributes& set_compute_data_type(DataType_t const value);

// Sets the underlying SDPA backward implementation to use (default is AUTO).
SDPA_backward_attributes& set_implementation(AttentionImplementation_t value);

```

#### Python API

```python
graph.sdpa_backward(
    q,                                    # Query tensor from forward pass
    k,                                    # Key tensor from forward pass
    v,                                    # Value tensor from forward pass
    o,                                    # Output tensor from forward pass
    dO,                                   # Gradient of output
    stats,                                # Softmax statistics from forward pass
    attn_scale=None,                      # Attention scale factor (must match forward)
    bias=None,                            # Bias tensor from forward pass
    dBias=None,                           # Output tensor for bias gradient
    use_alibi_mask=False,                 # Enable ALiBi (must match forward)
    use_padding_mask=False,               # Enable variable sequence length masking
    seq_len_q=None,                       # Per-batch query sequence lengths
    seq_len_kv=None,                      # Per-batch key/value sequence lengths
    cu_seq_len_q=None,                    # Cumulative query sequence lengths (UNIFIED only)
    cu_seq_len_kv=None,                   # Cumulative key/value sequence lengths (UNIFIED only)
    max_total_seq_len_q=None,             # Q-side token capacity, including inter-sequence gaps
    max_total_seq_len_kv=None,            # KV-side token capacity, including inter-sequence gaps
    diagonal_alignment=TOP_LEFT,          # Diagonal alignment (must match forward)
    diagonal_band_left_bound=None,        # Left bound (must match forward)
    diagonal_band_right_bound=None,       # Right bound (must match forward)
    dropout=None,                         # Dropout config (must match forward)
    use_deterministic_algorithm=False,    # Force deterministic gradient computation
    implementation=AUTO,                  # SDPA backward implementation: AUTO, COMPOSITE, UNIFIED
    compute_data_type=NOT_SET,            # Computation data type
    name=None,                            # Operation name
)
```

**Args:**
- `q` (cudnn_tensor): The query data from the forward pass.
- `k` (cudnn_tensor): The key data from the forward pass.
- `v` (cudnn_tensor): The value data from the forward pass.
- `o` (cudnn_tensor): The output data from the forward pass.
- `dO` (cudnn_tensor): The gradient of the loss with respect to the output.
- `stats` (cudnn_tensor): The softmax statistics tensor from the forward pass (`generate_stats=True`), in its natural-log form. `sdpa_backward` has no log2 flag: if the forward pass used `stats_use_log2=True`, rescale the tensor by `ln(2)` first — a log2 tensor passed as-is produces wrong gradients without any error.
- `attn_scale` (Optional[Union[float, cudnn_tensor]]): The attention scale factor. Must match the forward pass.
  - **Known issue (backward, f16/bf16)**: backend engines return non-finite gradients for a float `attn_scale <= 0` where a score is masked: the native engines of cc 10.0 / 10.3 (engine 5) and cc 10.7 (engine 17) on every graph, and engines 6 (cc 9.0) and 7 (cc 8.x, 9.0, 10.x, 12.x) on dense graphs without a causal mask whose `S_kv` is not a multiple of 128. The frontend keeps these engines off such graphs until a cuDNN release with the fix is recorded in `NONPOSITIVE_SCALE_NAN_FIXED_IN` (`python/cudnn/sdpa/bwd/backend_guard.py`); the remaining backend engines and FROST serve them, and a graph with neither is declined. A tensor `attn_scale` is not covered.
- `bias` (Optional[cudnn_tensor]): The bias tensor from the forward pass.
- `dBias` (Optional[cudnn_tensor]): Output tensor to store the bias gradient.
- `use_alibi_mask` (Optional[bool]): Enable ALiBi. Must match the forward pass configuration.
- `use_padding_mask` (Optional[bool]): Enable variable sequence length masking. Must match forward pass.
- `seq_len_q` (Optional[cudnn_tensor]): Per-batch query sequence lengths.
- `seq_len_kv` (Optional[cudnn_tensor]): Per-batch key/value sequence lengths.
- `cu_seq_len_q`, `cu_seq_len_kv` (Optional[cudnn_tensor]): Cumulative sequence lengths (prefix sums with a leading 0), as on the forward `sdpa`; an alternative to `seq_len_q` / `seq_len_kv` with the `UNIFIED` implementation.
- `max_total_seq_len_q` (Optional[int]): Token-axis capacity bound for the ragged Q side, including gaps between sequences. Used for workspace allocation. The bound must cover the token positions addressed by Q, O, dO, Stats and dQ. Defaults to `None` (no explicit packed-capacity bound).
- `max_total_seq_len_kv` (Optional[int]): Token-axis capacity bound for the ragged K/V side, including gaps between sequences. Used for workspace allocation. The bound must cover the token positions addressed by K, V, dK and dV. Defaults to `None` (no explicit packed-capacity bound).
- `diagonal_alignment` (Optional[cudnn.diagonal_alignment]): Must match the forward pass.
- `diagonal_band_left_bound` (Optional[int]): Must match the forward pass.
- `diagonal_band_right_bound` (Optional[int]): Must match the forward pass.
- `dropout` (Optional[tuple]): Dropout configuration. Must match the forward pass to ensure the same dropout mask is applied.
- `use_deterministic_algorithm` (Optional[bool]): If True, forces deterministic gradient computation. This ensures bitwise-identical results across multiple runs but may be slower. Default is False.
  - **Known issue (backward, f16/bf16, cc 9.0)**: backend engine 6 returns a wrong dQ (and, with fewer KV heads than query heads, a wrong dK) for a deterministic dense graph whose head pair is inside `128 < d_qk <= 192`, `64 < d_v <= 128` other than (192, 128), unless the mask is causal on the top-left diagonal. The frontend keeps the engine off such graphs until a cuDNN release with the fix is recorded in `DETERMINISTIC_DENSE_DQ_FIXED_IN` (`python/cudnn/sdpa/bwd/backend_guard.py`); the remaining backend engines and FROST serve them. Packed graphs and graphs without the deterministic request are not affected.
- `implementation` (Optional[cudnn.attention_implementation]): SDPA backward implementation to use. `AUTO` (default), `COMPOSITE`, or `UNIFIED`. `UNIFIED` lowers the whole backward pass to a single cuDNN SDPA backward operation and requires cuDNN 9.30 or newer. It covers dense and ragged (THD) layouts with arbitrary strides, GQA / MQA, padding masks, cumulative sequence lengths (`cu_seq_len_q` / `cu_seq_len_kv`) and ragged offset multipliers, the sink token, bias and dBias, ALiBi, diagonal band masks, score modifiers, dropout and the deterministic algorithm, on SM8x, SM9x, SM10x and SM12x; the backend decides per architecture which of these a given graph can run. `UNIFIED` reports `GRAPH_NOT_SUPPORTED` for a graph its backend declines; `AUTO` picks `UNIFIED` where it serves the graph and `COMPOSITE` otherwise, and keeps `COMPOSITE` on backends older than 9.30.
- `compute_data_type` (Optional[cudnn.data_type]): Data type for internal computation.
- `name` (Optional[str]): Name for the operation.

**Returns:**
- `dQ` (cudnn_tensor): The gradient with respect to the query tensor.
- `dK` (cudnn_tensor): The gradient with respect to the key tensor.
- `dV` (cudnn_tensor): The gradient with respect to the value tensor.

**Important Notes:**
- The backward operation does NOT support paged attention. K and V must be contiguous tensors.
- All masking and dropout configurations must exactly match the forward pass to ensure correct gradients.
- Omitting a bound is not equivalent to explicitly passing $B \times S_q$ or $B \times S_{kv}$. With no bound, the native backward path uses padded intermediate workspace layouts instead of copying ragged offsets into those intermediates. Behavior depends on the engine and backend: the native path discards explicit bounds on cuDNN older than 9.6.0, when a head dimension is not a multiple of 16, and on SM8x/SM12x GPUs with cuDNN 9.18.1 or newer, falling back to padded layouts; some FROST THD backward engines reject graphs that do not declare both totals. Where a bound is kept, it enables packed intermediate layouts and must cover their addressed span.
- When setting `max_total_seq_len_q` and `max_total_seq_len_kv`, use an upper bound on the **physical token span**, including gaps and any nonzero starting offset. For a fully packed buffer starting at token zero, the sum of sequence lengths suffices. For a partially packed buffer, use at least `max(start_token[b] + seq_len[b])` over all sequences and all tensors on the corresponding side; convert ragged element offsets to token positions using each tensor's layout first.
- `max_total_seq_len_q` / `max_total_seq_len_kv` bound the token count, not the allocation: for THD ports addressed at ragged offsets the caller guarantees each buffer holds at least `offsets[B]` rows, and the frontend does not read the offsets on the host, so it cannot detect a shorter buffer.
- For example, two 128-token sequences beginning at token positions 0 and 256 need a bound of at least **384**, although their lengths sum to 256. Passing 256 can under-allocate intermediate workspace and corrupt gradients or memory. The frontend cannot infer this span while building a graph because ragged offsets reside in device memory.


- Python sample: [samples/python/51_sdpa_backward.ipynb](https://github.com/NVIDIA/cudnn-frontend/blob/main/samples/python/51_sdpa_backward.ipynb)

- C++ sample: [samples/cpp/sdpa](https://github.com/NVIDIA/cudnn-frontend/tree/main/samples/cpp/sdpa)

- Python tests (v2 with randomized configurations): [test/python/sdpa/graph/test_mhas_v2.py](https://github.com/NVIDIA/cudnn-frontend/blob/main/test/python/sdpa/graph/test_mhas_v2.py)

#### Tensors

##### Input Tensors

| Tensor Name           | Device     | Data Type      | Dimensions                 |
|-----------------------|------------|----------------|----------------------------|
| dO                    | GPU        | FP16 or BF16   | $(B, H_{q}, S_{q}, D_{v})$ |

##### Output Tensors

| Tensor Name           | Device     | Data Type    | Dimensions                   |
|-----------------------|------------|--------------|------------------------------|
| dQ                    | GPU        | FP16 or BF16 | $(B, H_{q}, S_{q}, D_{qk})$  |
| dK                    | GPU        | FP16 or BF16 | $(B, H_{k}, S_{kv}, D_{qk})$ |
| dV                    | GPU        | FP16 or BF16 | $(B, H_{v}, S_{kv}, D_{v})$  |

**Example Usage:**

```python
# Backward pass graph
graph_backward = cudnn.pygraph(
    io_data_type=cudnn.data_type.HALF,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
)

q = graph_backward.tensor_like(q_gpu)
k = graph_backward.tensor_like(k_gpu)
v = graph_backward.tensor_like(v_gpu)
o = graph_backward.tensor_like(o_gpu)
dO = graph_backward.tensor_like(dO_gpu)
stats = graph_backward.tensor_like(stats_gpu)

dQ, dK, dV = graph_backward.sdpa_backward(
    name="sdpa_backward",
    q=q,
    k=k,
    v=v,
    o=o,
    dO=dO,
    stats=stats,
    attn_scale=attn_scale,
    diagonal_band_right_bound=0,  # Must match forward
    diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT,
    use_deterministic_algorithm=True,  # For reproducible training
)

dQ.set_output(True).set_dim(q_gpu.shape).set_stride(q_gpu.stride())
dK.set_output(True).set_dim(k_gpu.shape).set_stride(k_gpu.stride())
dV.set_output(True).set_dim(v_gpu.shape).set_stride(v_gpu.stride())
```

### Block Sparse Attention FE OSS API

The experimental [Block Sparse Attention API](/operations/sparse_attention/bsa) provides
CuTe DSL forward and explicit backward kernels driven by per-query-block lists
of selected key/value blocks. It is a standalone Python FE OSS API and is
separate from the cuDNN Graph API described above.

### HSTU Attention FE OSS API (SM100/SM103)

The experimental [HSTU Attention API](/operations/sparse_attention/hstu_attention)
provides packed-variable-length forward and backward CuTe DSL kernels for
Blackwell SM100/SM103 GPUs. HSTU applies SiLU to scaled QK scores without
softmax, supports its specialized mask modes, and exposes the sequence
normalization factor separately as `scaling_seqlen`. FP16 and BF16 arbitrary-mask
forward and backward automatically build private block metadata on the active
CUDA stream without adding public API parameters; D256 backward builds both
Q-to-K and K-to-Q views from one coarse classification.

### Gated Attention Block FE OSS API (SM107)

The experimental [Gated Attention Block API](/operations/Attention/gated_attention_block) is a model-level FE OSS
API for NVIDIA Rubin (SM107): the QKV+gate projection, QK-RMSNorm (optional) with partial RoPE, GQA SDPA,
sigmoid gate and out projection of a Qwen3.5-style gated attention sub-layer behind one class, one workspace
and one `execute()`, every stage a FROST kernel; on a `QsaSpec` geometry the in-block indexer serves its decode and extend steps
over the paged side caches. It runs bf16 / fp16, per-tensor FP8 and MXFP8 -- the MXFP8
pipeline optionally with MXFP4 (e2m1 x E8M0) projection weights and with an NVFP4 or MXFP4 block-quantized output
feeding an fp4 x fp4 out projection -- with two fusion knobs (`fuse_norm_rope`, `fuse_gate`) that take the block to
three launches (four with the fp4 output), plus a bf16 backward with a recompute policy. It is separate from the
cuDNN Graph API above; the fused epilogue gate it uses is also available as the graph pattern described under
"Fused epilogue gate".

### SDPA PyTorch Custom Ops (`cudnn::sdpa_fwd` / `cudnn::sdpa_bwd`)

PyTorch custom ops (`torch.library`) exposing the full cuDNN SDPA feature
surface — the features `torch.nn.functional.scaled_dot_product_attention`'s
aten contract cannot express:

- **attention sinks** — per-Q-head logits folded into the softmax denominator
- **diagonal bands** — `window_left` and `window_right`. The two bounds use
  different conventions, matching `diagonal_band_left_bound` /
  `diagonal_band_right_bound`: `window_left` counts visible tokens *including*
  self (so FA2's `(w, 0)` maps to `window_left = w + 1`), while `window_right`
  is the last visible column *past* the diagonal, with no offset (FA2's
  `(_, r)` maps to `window_right = r`). `window_right=0` is exactly causal;
  `window_right > 0` admits future columns and so cannot be combined with
  `is_causal`, which the op rejects rather than silently resolving.
- **bottom-right causal alignment** — inference-style diagonals
- **padded batches** — per-batch actual lengths via `seq_len_q` / `seq_len_kv`
- **THD / varlen packing** — FlashAttention-style `(T, H, D)` + `cu_seqlens`
- **paged KV caches** — `block_table` `(B, max_pages)` int32 over K/V page pools
  `(num_pages, page_size, H_kv, D)` (FlashAttention's layout), with per-sequence
  KV lengths in `seq_len_kv`; queries are dense BHSD (with `seq_len_q`) or THD
  (with `cu_seqlens_q`). The declared KV extent is the table's capacity
  (`max_pages * page_size`). Forward only.
- **batch invariance** — `batch_invariant=True` selects plans with the
  `BATCH_INVARIANT` numerical note (a sequence's bytes do not depend on the
  rest of the batch); the call raises when no plan has it. On SM100 / SM103,
  `batch_invariant="prefill_optimized"` selects the prefill-optimized class
  (no KV split; faster prefill, slower long-cache decode) and
  `"decode_optimized"` the default class. The two classes store different bits
  for rows past 512 keys, so a deployment uses one of them.

The ops build cuDNN pygraph `sdpa` / `sdpa_backward` nodes; the engine Router
picks the best serving plan (FROST OSS kernels or cuDNN-backend engines) per
configuration. Graphs are cached per configuration (bounded, thread-safe;
cuDNN handles are thread-local).

#### Usage

```python
import torch
import cudnn

_ = cudnn.sdpa_torch  # lazy public export: importing registers cudnn::sdpa_fwd / cudnn::sdpa_bwd

# Dense BHSD with sinks + sliding window
o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, scale, is_causal=True,
                                  window_left=128, sinks=sinks, return_lse=True)

# THD / varlen (FA-style packed (T, H, D) + cu_seqlens), differentiable:
q, k, v = (t.requires_grad_(True) for t in (q_thd, k_thd, v_thd))
o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, scale, is_causal=True,
                                  cu_seqlens_q=cu, cu_seqlens_kv=cu,
                                  max_seqlen_q=mx, max_seqlen_kv=mx,
                                  return_lse=True)
o.backward(grad)  # routes through cudnn::sdpa_bwd via register_autograd

# Paged KV cache (decode): one query per sequence, as dense (B, H, 1, D)
o, _ = torch.ops.cudnn.sdpa_fwd(q_bh1d, k_pages, v_pages, scale, is_causal=True, causal_bottom_right=True,
                                seq_len_q=ones, seq_len_kv=cache_lens, block_table=block_table)

# Or through the python wrapper (same op underneath). It defaults to
# return_lse=False; autograd needs the stats, so ask for them explicitly:
o, lse = cudnn.sdpa_torch(q, k, v, is_causal=True, cu_seqlens_q=cu, cu_seqlens_kv=cu,
                          max_seqlen_q=mx, max_seqlen_kv=mx, return_lse=True)
```

#### Contracts and limits

- Dense tensors are BHSD `(B, H, S, D)` (any strides; the graph declares the
  actual layout). Varlen tensors are packed `(T, H, D)`; non-contiguous views
  (e.g. K/V slices of a fused `(T, 2, H, D)` KV projection) are declared with
  their true strides. On the varlen path, a non-dense innermost dim or a
  misaligned base pointer is repaired by one copy (warned as slow path); the
  dense path declares the given strides as-is.
- One io dtype per call (`fp16` or `bf16`); mixed-dtype inputs are rejected.
- `sdpa_bwd` serves the **THD/varlen** path. Dense backward and sink backward
  (dSink) are follow-ups and raise `NotImplementedError`. It consumes a
  **padded** `(B, H, max_seqlen_q, 1)` fp32 LSE (backend restriction: bprop
  THD rejects ragged LSE on SM8X/SM12X).
- Autograd (`register_autograd`) requires `return_lse=True` on the forward;
  the glue converts the packed TH1 stats to the padded layout device-side.
- Both ops ship `register_fake` meta kernels. `cudnn::sdpa_fwd` passes
  `torch.library.opcheck` on the dense and varlen paths, including
  dynamic-shape AOT dispatch (`torch.compile`-ready); the opcheck autograd
  case exercises `cudnn::sdpa_bwd` through the registered backward.

#### Requirements

- `nvidia-cudnn-frontend`, cuDNN backend ≥ 9.6 (THD token-major
  stats), sm80+.

Tests: [test/python/sdpa/torch/test_torch_ops.py](https://github.com/NVIDIA/cudnn-frontend/blob/main/test/python/sdpa/torch/test_torch_ops.py).

### SDPA FP8 Forward

This operation computes the scaled dot product attention (SDPA) in the 8-bit floating point (FP8) datatype, using the FlashAttention-2 algorithm as described in the paper [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691). It is applicable for both training and inference phases, with an option to generate a stats tensor to be used for backwards training computation.

The FP8 datatype consists of two encodings:
- `FP8_E4M3` (1 sign bit, 4 exponent bits, and 3 mantissa bits)
- `FP8_E5M2` (1 sign bit, 5 exponent bits, 2 mantissa bits).

Due to the limited numerical precision of FP8 data type, for practical use cases, you must scale values computed in FP32 format before storing them in FP8 format, and descale the values stored in FP8 format before performing computations on them. For more information, refer to [the Transformer Engine FP8 Primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html).

The suggested value for the scaling factor is computed as: (Max representable value in the fp8 format) / (Max absolute value seen in the tensor for the previous layer).
- For E4M3, the suggested scaling factor is `448.f/ prev_layer_tensor_amax` (rounded to the nearest lower power of two)
- For E5M2, the suggested scaling factor is `57344.f/ prev_layer_tensor_amax` (rounded to the nearest lower power of two)

The suggested value for the descale factor is the reciprocal of the scale factor.

Since scaling and descaling are critical for convergence with FP8 datatype, you are required to pass scaling and descaling input tensors, as well as amax output tensors.

#### C++ API
```cpp
// returns [o, stats, amax_s, amax_o]
std::array<std::shared_ptr<Tensor_attributes>, 4>
Graph::sdpa_fp8(std::shared_ptr<Tensor_attributes> q,
                std::shared_ptr<Tensor_attributes> k,
                std::shared_ptr<Tensor_attributes> v,
                std::shared_ptr<Tensor_attributes> descale_q,
                std::shared_ptr<Tensor_attributes> descale_k,
                std::shared_ptr<Tensor_attributes> descale_v,
                std::shared_ptr<Tensor_attributes> descale_s,
                std::shared_ptr<Tensor_attributes> scale_s,
                std::shared_ptr<Tensor_attributes> scale_o,
                SDPA_fp8_attributes attributes);
```

The `options` parameter of type `SDPA_fp8_attributes` is used to control the attributes of the forward operation, as detailed below:

```cpp
// Indicates that softmax_stats should be generated (useful during training).
// If false, the softmax_stats output will be nullptr.
SDPA_fp8_attributes&
set_generate_stats(bool const value);

SDPA_fp8_attributes&
set_logit_max(std::shared_ptr<Tensor_attributes> value);

SDPA_fp8_attributes&
set_score_sum_exp(std::shared_ptr<Tensor_attributes> value);

SDPA_fp8_attributes&
set_attn_scale(std::shared_ptr<Tensor_attributes> value);

SDPA_fp8_attributes&
set_attn_scale(float const value);

SDPA_fp8_attributes&
set_causal_mask(bool const value);

SDPA_fp8_attributes&
set_bias(std::shared_ptr<Tensor_attributes> value);

SDPA_fp8_attributes&
set_padding_mask(bool const value);

SDPA_fp8_attributes&
set_seq_len_q(std::shared_ptr<Tensor_attributes> value);

SDPA_fp8_attributes&
set_seq_len_kv(std::shared_ptr<Tensor_attributes> value);

SDPA_fp8_attributes&
set_dropout(float const probability,
            std::shared_ptr<Tensor_attributes> seed,
            std::shared_ptr<Tensor_attributes> offset);

SDPA_fp8_attributes&
set_dropout(std::shared_ptr<Tensor_attributes> mask,
            std::shared_ptr<Tensor_attributes> scale);

// DEPRECATED
// Calls set_generate_stats(!value) (note the negation of `value`).
SDPA_fp8_attributes&
set_is_inference(bool const value);
```


#### Python API
```python
graph.sdpa_fp8(
    q, k, v,
    descale_q, descale_k, descale_v, descale_s,
    scale_s, scale_o,
    is_inference=None,
    attn_scale=None,
    bias=None,
    use_alibi_mask=False,
    use_padding_mask=False,
    seq_len_q=None,
    seq_len_kv=None,
    use_causal_mask=False,
    use_causal_mask_bottom_right=False,
    sliding_window=None,
    diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT,
    left_bound=None,
    right_bound=None,
    dropout=None,
    rng_dump=None,
    paged_attention_k_table=None,
    paged_attention_v_table=None,
    paged_attention_max_seq_len_kv=None,
    max_total_seq_len_q=None,
    max_total_seq_len_kv=None,
    compute_data_type=cudnn.data_type.NOT_SET,
    name=None,
    fn=None,
    generate_stats=None,
    score_max=None,
    score_sum_exp=None,
    sink_token=None,
    unfuse_fma=False,
    implementation=cudnn.attention_implementation.AUTO,
    cu_seq_len_q=None,
    cu_seq_len_kv=None,
    stats_use_log2=False,
)
```

```
Args:
    q (cudnn_tensor): The query data.
    k (cudnn_tensor): The key data.
    v (cudnn_tensor): The value data.
    descale_q (cudnn_tensor): Descale factor for query.
    descale_k (cudnn_tensor): Descale factor for key.
    descale_v (cudnn_tensor): Descale factor for value.
    descale_s (cudnn_tensor): Descale factor for S tensor.
    scale_s (cudnn_tensor): Scale factor for S tensor.
    scale_o (cudnn_tensor): Scale factor for output.
    attn_scale (Optional[Union[float, cudnn_tensor]]): The scale factor for attention. Default is None.
    bias (Optional[cudnn_tensor]): The bias data for attention. Default is None. See the bias tensor contract in the Input Tensors table.
    use_causal_mask (Optional[bool]): Whether to use causal mask. Default is False.
    use_padding_mask (Optional[bool]): Enable variable sequence length masking. Requires seq_len_q/seq_len_kv or cu_seq_len_q/cu_seq_len_kv. Default is False.
    seq_len_q (Optional[cudnn_tensor]): Per-batch query sequence lengths with shape (B, 1, 1, 1).
    seq_len_kv (Optional[cudnn_tensor]): Per-batch key/value sequence lengths with shape (B, 1, 1, 1).
    cu_seq_len_q (Optional[cudnn_tensor]): Cumulative query sequence lengths (prefix sums with a leading 0) with shape (B+1, 1, 1, 1) or 1-D (B+1,), int32 or int64. Mutually exclusive with seq_len_q (a side cannot use both forms); a KV-side length tensor (seq_len_kv or cu_seq_len_kv) must also be provided. The two sides may use different forms (e.g. cu_seq_len_q with seq_len_kv). Requires cuDNN 9.25+ and the UNIFIED implementation (the FP8 path requires 9.25+ for cumulative sequence lengths in any form).
    cu_seq_len_kv (Optional[cudnn_tensor]): Cumulative key/value sequence lengths; same shape, type, and constraints as cu_seq_len_q.
    compute_data_type (Optional[cudnn.data_type]): The data type for computation. Default is NOT_SET.
    name (Optional[str]): The name of the operation.
    generate_stats (Optional[bool]): If true, compute and output softmax stats (useful at training time). Default is None, but one of {generate_stats, is_inference} must be set.
Deprecated Args:
    is_inference (Optional[bool]): If false, compute and output softmax stats. Prefer generate_stats instead (NOTE: generate_stats takes the negation of the argument to is_inference).

Returns:
    o (cudnn_tensor): The output data.
    stats (Optional[cudnn_tensor]): The softmax statistics, if generate_stats is true.
    amax_s (cudnn_tensor): The maximum of the softmax probabilities S. Optional; see "Amax S" below.
    amax_o (cudnn_tensor): The absolute maximum of output tensor.
```

#### Configurable Options

The current FP8 support is a subset of the options supported in FP16 and BF16 support.
- Attention scale (`attn_scale`): Applies a scaling factor to attention scores before the softmax, such as $\frac{1}{\sqrt{\text{d}}}$. Default is None, which lowers to no scaling (1.0).
- Causal mask: Fills the upper triangular matrix of attention scores with negative infinity.
- Padding mask (`use_padding_mask`): Variable sequence lengths, provided either as per-batch lengths (`seq_len_q`/`seq_len_kv`) or as cumulative sequence lengths (`cu_seq_len_q`/`cu_seq_len_kv`; cuDNN 9.25+, UNIFIED implementation only).

#### Limitations

- Requires Hopper (SM90) or newer architecture.
- Head dimension must be a multiple of 16.
- Masking support is limited compared to FP16/BF16; FP8 supports causal, padding and bias masks.
- Requires explicit scale/descale tensors for all FP8 inputs and outputs.
- **Known issue (cuDNN 9.21 through 9.30 and later until a fix is recorded; dropout, cc 9.0)**: no backend plan computes per-tensor FP8 SDPA with dropout correctly on SM90, forward or backward, and none raises. In the forward, the engine 9 (or engine 2) plan at `TILE_N` 3, often the heuristics' first, writes shared memory out of bounds and the launch fails with an illegal address; the `TILE_N` 2 plan returns O without the dropout mask applied. The backward (engine 6) returns wrong dQ / dK / dV. A dropout node with probability 0 still lowers the RNG in the backward, which is equally wrong. The frontend declines these graphs, a dropout probability of 0 included, with `GRAPH_NOT_SUPPORTED` in plan creation, in explicit engine pins and in `check_support`; with a device-properties descriptor (deviceless AoT) the descriptor's target SM decides. A restored serialized plan skips these checks: discard SM90 FP8 dropout plans serialized with an earlier frontend and rebuild them. Use FP16/BF16 SDPA for dropout on SM90, or build the FP8 graph without a dropout node.

#### Tensors

The tensors in forward operation are defined as the following:

$P = QK^T$

$S = \text{softmax}(P)$

$O = SV$

##### Input Tensors

| Tensor Name           | Device     | Data Type    | Dimensions                   |
|-----------------------|------------|--------------|------------------------------|
| Q                     | GPU        | E4M3 or E5M2 | $(B, H_{q}, S_{q}, D_{qk})$  |
| K                     | GPU        | E4M3 or E5M2 | $(B, H_{k}, S_{kv}, D_{qk})$ |
| V                     | GPU        | E4M3 or E5M2 | $(B, H_{v}, S_{kv}, D_{v})$  |
| Descale Q             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Descale K             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Descale V             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| (Bias mask) Bias Mask               | GPU        | E4M3 or E5M2   | $(1, 1, S_{q}, S_{kv})$, $(1, H_{q}, S_{q}, S_{kv})$, $(B, 1, S_{q}, S_{kv})$, or $(B, H_{q}, S_{q}, S_{kv})$  |
| (Padding mask) Sequence Length Q    | GPU        | INT32          | $(B, 1, 1, 1)$                                                                                                 |
| (Padding mask) Sequence Length KV   | GPU        | INT32          | $(B, 1, 1, 1)$                                                                                                 |
| (Philox RNG Dropout) Seed           | CPU or GPU | INT32 or INT64 | $(1, 1, 1, 1)$                                                                                                 |
| (Philox RNG Dropout) Offset         | CPU or GPU | INT32 or INT64 | $(1, 1, 1, 1)$                                                                                                 |
| (Custom Dropout Mask) Mask          | GPU        | E4M3 or E5M2   | $(1, 1, S_{q}, S_{kv})$, $(1, H_{q}, S_{q}, S_{kv})$, $(B, 1, S_{q}, S_{kv})$, or $(B, H_{q}, S_{q}, S_{kv})$  |
| (Custom Dropout Mask) Scale         | GPU        | FP32           | $(1, 1, 1, 1)$                                                                                                 |
| Descale S             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Scale S               | GPU        | FP32         | $(1, 1, 1, 1)$               |

##### Output Tensors

| Tensor Name           | Device     | Data Type    | Dimensions                   |
|-----------------------|------------|--------------|------------------------------|
| O                     | GPU        | E4M3 or E5M2 | $(B, H_{q}, S_{q}, D_{v})$   |
| Stats (training only) | GPU        | FP32         | $(B, H_{q}, S_{q}, 1)$       |
| AMax S                | GPU        | FP32         | $(1, 1, 1, 1)$               |
| AMax O                | GPU        | FP32         | $(1, 1, 1, 1)$               |

Where:

- $B$ is the batch size
- $H_{q}$ is the number of query heads
- $H_{k}$ is the number of key heads
- $H_{v}$ is the number of value heads
- $S_{q}$ is the sequence length of the query
- $S_{kv}$ is the sequence length of the key and value
- $D_{qk}$ is the embedding dimension per head of query and key
- $D_{v}$ is the embedding dimension per head of value

##### Amax S (deprecated)

`Amax_S` is deprecated. Leave it virtual (do not call `set_output(True)` on it) and set `scale_s` from the bounds below: `448.f` (the E4M3 maximum) without dropout, $448(1-p)$ with dropout probability $p$, and $448 / (|c| \cdot \max |m|)$ with a custom dropout mask $m$ and scale $c$ ($448/c$ for a 0/1 mask and $c > 0$; when $c = 0$ or $m$ is all zero, kept entries are 0 and any finite `scale_s`, such as `448.f`, is safe). Declaring it as an output restricts the graph to cuDNN backend engines, because the FROST engines do not produce it. On some shapes that costs about 2x: on Rubin, a d256 GQA causal FP8 prefill runs 1.7-2.3x slower on the backend than on the FROST FP8 row. FE logs a warning, once per process, when a graph declares it on a device where a FROST FP8 row would otherwise consider the graph.

A data-derived `scale_s` gains nothing over `448.f`. `Amax_S` is the maximum of $S = \text{softmax}(P)$ over the whole tensor, before `scale_s`. Without dropout, every entry of $S$ is at most 1, so deriving `scale_s` from the E4M3 maximum and an amax of 1 (`448.f`) never saturates $S$, whatever the previous step's value was. With dropout probability $p$, the graph scales kept entries by $1/(1-p)$ before `scale_s`, so `scale_s` = $448(1-p)$ is a conservative choice that keeps the same guarantee. A custom dropout mask $m$ with scale $c$ multiplies kept entries by $c \cdot m$, so $448 / (|c| \cdot \max |m|)$ keeps it. If, in addition, there is no `sink_token` and every row has at least one unmasked key, every row of $S$ sums to 1 and the value is at least $1/S_{kv}$; for example, row 0 of a top-left causal mask (one key) gives exactly 1.

- E4M3 is a floating-point format, so a `scale_s` above `448.f` (from an `Amax_S` below 1) does not change the relative precision of $S$; it only moves the underflow threshold lower.
- Every engine scales O by `scale_s * descale_s`, so a pair whose product is not 1 scales O by that product. The FROST FP8 rows quantize P with their own internal scale, so on those rows `scale_s` does not change the precision of $S$.
- A graph that declares `Amax_S` is declined by every FROST FP8 row, so it runs only if a cuDNN backend engine supports it; otherwise the graph has no supported plan (for example the FP8 decode cases in [#1415](https://github.com/NVIDIA/cudnn-frontend/issues/1415)).
- On SM100, the backend currently reports a value below the true maximum when $S_{q}$ is short ([#1613](https://github.com/NVIDIA/cudnn-frontend/issues/1613)).

#### Samples and tests
- C++ sample: [samples/cpp/sdpa](https://github.com/NVIDIA/cudnn-frontend/tree/main/samples/cpp/sdpa)

### SDPA FP8 Backward

This operation computes the gradients for scaled dot product attention (SDPA) 8-bit floating point (FP8) datatype, using the FlashAttention-2 algorithm as described in the paper [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691). You are required to pass the stats tensor from the forward operation to the backward operation as input.

- C++ sample: [samples/cpp/sdpa](https://github.com/NVIDIA/cudnn-frontend/tree/main/samples/cpp/sdpa)

#### C++ API
```cpp
// returns [dQ, dK, dV, amax_dQ, amax_dK, amax_dV, amax_dP]
std::array<std::shared_ptr<Tensor_attributes>, 7>
Graph::sdpa_fp8_backward(std::shared_ptr<Tensor_attributes> q,
                         std::shared_ptr<Tensor_attributes> k,
                         std::shared_ptr<Tensor_attributes> v,
                         std::shared_ptr<Tensor_attributes> o,
                         std::shared_ptr<Tensor_attributes> dO,
                         std::shared_ptr<Tensor_attributes> Stats,
                         std::shared_ptr<Tensor_attributes> descale_q,
                         std::shared_ptr<Tensor_attributes> descale_k,
                         std::shared_ptr<Tensor_attributes> descale_v,
                         std::shared_ptr<Tensor_attributes> descale_o,
                         std::shared_ptr<Tensor_attributes> descale_do,
                         std::shared_ptr<Tensor_attributes> descale_s,
                         std::shared_ptr<Tensor_attributes> descale_dp,
                         std::shared_ptr<Tensor_attributes> scale_s,
                         std::shared_ptr<Tensor_attributes> scale_dq,
                         std::shared_ptr<Tensor_attributes> scale_dk,
                         std::shared_ptr<Tensor_attributes> scale_dv,
                         std::shared_ptr<Tensor_attributes> scale_dp,
                         SDPA_fp8_backward_attributes attributes);
```

The `options` parameter of type `SDPA_fp8_backward_attributes` is used to control the attributes of the backward operation, as detailed below:


```cpp
SDPA_fp8_backward_attributes&
set_attn_scale(std::shared_ptr<Tensor_attributes> value);

SDPA_fp8_backward_attributes&
set_attn_scale(float const value);

SDPA_fp8_backward_attributes&
set_causal_mask(bool const value);

SDPA_fp8_backward_attributes&
set_max_total_seq_len_q(int64_t const value);

SDPA_fp8_backward_attributes&
set_max_total_seq_len_kv(int64_t const value);
```

`set_max_total_seq_len_q` / `set_max_total_seq_len_kv` declare the packed token totals of a ragged (THD) layout, exactly as on `SDPA_backward_attributes` (see the glossary above); they are accepted only when the Q/K/V/O/dO/Stats or the gradients carry a ragged offset. The same two attributes serve the MXFP8 backward (`sdpa_mxfp8_backward` builds `SDPA_fp8_backward_attributes` too).

#### Python API
```python
graph.sdpa_fp8_backward(
    q, k, v, o, dO, stats,
    descale_q, descale_k, descale_v, descale_o, descale_dO, descale_s, descale_dP,
    scale_s, scale_dQ, scale_dK, scale_dV, scale_dP,
    attn_scale=None,
    use_padding_mask=False,
    seq_len_q=None,
    seq_len_kv=None,
    use_causal_mask=False,
    use_causal_mask_bottom_right=False,
    diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT,
    left_bound=None,
    right_bound=None,
    use_deterministic_algorithm=False,
    dropout=None,
    compute_data_type=cudnn.data_type.NOT_SET,
    name=None,
    sink_token=None,
    dSink_token=None,
    max_total_seq_len_q=None,
    max_total_seq_len_kv=None,
    implementation=cudnn.attention_implementation.AUTO,
)
```

`implementation` (C++: `SDPA_fp8_backward_attributes::set_implementation`) selects the FP8 backward implementation, as for `sdpa_backward`: `UNIFIED` lowers the per-tensor FP8 or MXFP8 backward to the single cuDNN SDPA backward operation, carrying the descale, scale and amax tensors, and requires cuDNN 9.30 or newer; `COMPOSITE` builds the graph of separate operations; `AUTO` (default) currently selects `COMPOSITE`, so `UNIFIED` is opt-in. The unified FP8 backward accepts FP8 or FP16 / BF16 O and dQ / dK / dV; which architectures, head dimensions and layouts run is up to the backend.

```
Args:
    q (cudnn_tensor): The query data.
    k (cudnn_tensor): The key data.
    v (cudnn_tensor): The value data.
    o (cudnn_tensor): The output data.
    dO (cudnn_tensor): The output gradient data.
    stats (cudnn_tensor): The softmax statistics in case the operation is in a training step.
    descale_q (cudnn_tensor): Descale factor for query.
    descale_k (cudnn_tensor): Descale factor for key.
    descale_v (cudnn_tensor): Descale factor for value.
    descale_o (cudnn_tensor): Descale factor for output.
    descale_dO (cudnn_tensor): Descale factor for output gradient.
    descale_s (cudnn_tensor): Descale factor for S tensor.
    descale_dP (cudnn_tensor): Descale factor for P gradient tensor.
    scale_s (cudnn_tensor): Scale factor for S tensor.
    scale_dQ (cudnn_tensor): Scale factor for query gradient.
    scale_dK (cudnn_tensor): Scale factor for key gradient.
    scale_dV (cudnn_tensor): Scale factor for value gradient.
    scale_dP (cudnn_tensor): Scale factor for dP gradient.
    attn_scale (Optional[Union[float, cudnn_tensor]]): The scale factor for attention. Default is None.
    use_padding_mask (Optional[bool]): Enable variable sequence length masking; on a ragged (THD) layout it is required, with both length tensors. Default is False.
    seq_len_q (Optional[cudnn_tensor]): Per-batch valid sequence lengths of Q (int32, shape (B, 1, 1, 1)). Required with use_padding_mask. Default is None.
    seq_len_kv (Optional[cudnn_tensor]): Per-batch valid sequence lengths of K/V (int32, shape (B, 1, 1, 1)). Required with use_padding_mask. Default is None.
    use_causal_mask (Optional[bool]): Whether to use causal mask. Default is False.
    compute_data_type (Optional[cudnn.data_type]): The data type for computation. Default is NOT_SET.
    name (Optional[str]): The name of the operation.
    max_total_seq_len_q (Optional[int]): Packed token total of the ragged Q (and the O / dO / Stats / dQ sharing its token axis). Only valid on a ragged layout. Default is None.
    max_total_seq_len_kv (Optional[int]): Packed token total of the ragged K/V (and dK / dV). Only valid on a ragged layout. Default is None.

Returns:
    dQ (cudnn_tensor): The query gradient data.
    dK (cudnn_tensor): The key gradient data.
    dV (cudnn_tensor): The value gradient data.
    amax_dQ (cudnn_tensor): The absolute maximum of query gradient tensor.
    amax_dK (cudnn_tensor): The absolute maximum of key gradient tensor.
    amax_dV (cudnn_tensor): The absolute maximum of value gradient tensor.
    amax_dP (cudnn_tensor): The absolute maximum of dP tensor.
```

#### Limitations

- Requires Hopper (SM90) or newer architecture.
- Dropout in FP8 backward needs per-tensor scaling (`sdpa_fp8_backward`), a custom dropout mask passed as `dropout=(mask, scale, scale_inv)`, and SM100, SM103 or SM107. `scale_inv` is required although the custom-mask graph does not read it. Bottom-right causal masking does not combine with dropout. A dropout probability above 0, a custom mask on any other architecture, or any dropout in `sdpa_mxfp8_backward` declines with `GRAPH_NOT_SUPPORTED`.
- Only causal masking is supported.
- Requires explicit scale/descale tensors for all FP8 inputs and outputs.
- Pass a nonzero `scale_dP` when the graph requests `amax_dP`. The per-tensor FP8 backward engines 20613, 20614, 20622 and 20623 (SM100, SM103, SM107) and 20616 (SM120) take the maximum of the scaled dS and divide it by `scale_dP`, so `scale_dP = 0` gives `amax_dP = NaN` there; dQ, dK and dV still follow the graph. 20641 takes the maximum before the scale, so its `amax_dP` is defined at any `scale_dP`.
- `use_deterministic_algorithm=True` on compute capability 10.x (cuDNN 9.19 or newer, no dropout probability) admits only the backend's deterministic bprop configuration; when the backend does not serve it, the graph declines with `GRAPH_NOT_SUPPORTED`. An `(engine_id, knobs)` record replayed with `create_execution_plan` meets the same admission: any other engine or knob value, or a record that omits one of that configuration's knobs, declines. On other architectures the backend FP8 backward accumulates dQ atomically, so a deterministic request declines there. Left at `False`, the request constrains nothing: the deterministic configuration and the backend's other configurations are all candidates, ordered by measured speed, and for MXFP8 and D192/V128 the deterministic configuration is the only backend plan. On a ragged (THD) layout with an FP16/BF16 dQ the deterministic configuration is the only one admitted, because the other configurations leave dQ multiplied by `scale_dP` there (cuDNN 9.24 to 9.30). A custom dropout mask is served only by the non-deterministic configurations, so it declines with `use_deterministic_algorithm=True` or with a ragged FP16/BF16 dQ.

#### Tensors

The tensors in backward operation are defined as the following:

$dV = S^TdO$

$dS = dOV^T$

$dP = \text{dSoftmax}(dS)$

$dQ = dPK$

$dK = QdP$

##### Input Tensors

| Tensor Name           | Device     | Data Type    | Dimensions                   |
|-----------------------|------------|--------------|------------------------------|
| Q                     | GPU        | E4M3 or E5M2 | $(B, H_{q}, S_{q}, D_{qk})$  |
| K                     | GPU        | E4M3 or E5M2 | $(B, H_{k}, S_{kv}, D_{qk})$ |
| V                     | GPU        | E4M3 or E5M2 | $(B, H_{v}, S_{kv}, D_{v})$  |
| O                     | GPU        | E4M3 or E5M2 | $(B, H_{q}, S_{q}, D_{v})$   |
| dO                    | GPU        | E4M3 or E5M2 | $(B, H_{q}, S_{q}, D_{v})$   |
| Stats                 | GPU        | FP32         | $(B, H_{q}, S_{q}, 1)$       |
| Descale Q             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Descale K             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Descale V             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Descale O             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Descale dO            | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Descale S             | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Descale dP            | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Scale S               | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Scale dQ              | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Scale dK              | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Scale dV              | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Scale dP              | GPU        | FP32         | $(1, 1, 1, 1)$               |

##### Output Tensors

| Tensor Name           | Device     | Data Type    | Dimensions                   |
|-----------------------|------------|--------------|------------------------------|
| dQ                    | GPU        | E4M3 or E5M2 | $(B, H_{q}, S_{q}, D_{qk})$  |
| dK                    | GPU        | E4M3 or E5M2 | $(B, H_{k}, S_{kv}, D_{qk})$ |
| dV                    | GPU        | E4M3 or E5M2 | $(B, H_{v}, S_{kv}, D_{v})$  |
| Amax dQ               | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Amax dK               | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Amax dV               | GPU        | FP32         | $(1, 1, 1, 1)$               |
| Amax dP               | GPU        | FP32         | $(1, 1, 1, 1)$               |

Where:

- $B$ is the batch size
- $H_{q}$ is the number of query heads
- $H_{k}$ is the number of key heads
- $H_{v}$ is the number of value heads
- $S_{q}$ is the sequence length of the query
- $S_{kv}$ is the sequence length of the key and value
- $D_{qk}$ is the embedding dimension per head of query and key
- $D_{v}$ is the embedding dimension per head of value


## Execute-Time Shape Overrides

Unified SDPA forward distinguishes the shape a graph **declares** from the shape a
run **uses**:

| stage | what it says | who sees it |
|---|---|---|
| build, `pygraph(is_override_shape_enabled=True)` | the largest extent this graph will ever be asked for | the heuristic, i.e. the plan choice |
| execute, `override_uids` / `override_shapes` / `override_strides` | the extent **this** run actually uses | the backend, at launch |

The declaration is the envelope the plan is built for, not a promise about any
one run. One plan can then serve many extents without being rebuilt, which is
what a serving stack wants when it groups requests into length buckets.

The example requires a frontend compiled against cuDNN >= 9.21 and a cuDNN
>= 9.23 runtime for the workspace query with overrides. Its 64-row extent is
from the measured plan below; validate other plans before using that window.

```python
import cudnn
import torch

B, H, D = 1, 4, 64
g = cudnn.pygraph(
    io_data_type=cudnn.data_type.HALF,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
    is_override_shape_enabled=True,
)
Q = g.tensor(name="q", dim=[B, H, 256, D], stride=[H * 256 * D, 256 * D, D, 1], data_type=cudnn.data_type.HALF)
K = g.tensor(name="k", dim=[B, H, 256, D], stride=[H * 256 * D, 256 * D, D, 1], data_type=cudnn.data_type.HALF)
V = g.tensor(name="v", dim=[B, H, 256, D], stride=[H * 256 * D, 256 * D, D, 1], data_type=cudnn.data_type.HALF)
O, _ = g.sdpa(Q, K, V, generate_stats=False, attn_scale=1.0 / (D ** 0.5))
O.set_output(True).set_data_type(cudnn.data_type.HALF)
g.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])

# This run uses 64 of the declared 256 rows. Buffers keep the declared extent.
q, k, v = (torch.randn(B, H, 256, D, dtype=torch.float16, device="cuda") for _ in range(3))
o = torch.empty(B, H, 256, D, dtype=torch.float16, device="cuda")
geometry = [B, H, 64, D]
strides = [H * 256 * D, 256 * D, D, 1]
overrides = dict(
    override_uids=[Q.get_uid(), K.get_uid(), V.get_uid(), O.get_uid()],
    override_shapes=[geometry, geometry, geometry, geometry],
    override_strides=[strides, strides, strides, strides],
)
# Query for the same geometry passed to execute (cuDNN >= 9.23).
workspace = torch.empty(g.get_workspace_size(**overrides), dtype=torch.uint8, device="cuda")
g.execute({Q: q, K: k, V: v, O: o}, workspace, **overrides)
```

### What an override does and does not do

- **Buffers are sized for the declaration.** An override says how much of a
  declared buffer this run uses; it neither shrinks the allocation nor re-packs
  the layout, and the strides describe the declared storage. Allocating only the
  run's extent leaves the kernel addressing past the buffer. `override_strides`
  that differ from the declared strides are accepted but not used: the kernel
  reads and writes with the declared strides
  ([#1570](https://github.com/NVIDIA/cudnn-frontend/issues/1570)).
- **The plan is chosen at build time.** `override_*` does not re-run the
  heuristic and does not reselect an engine, so grouping lengths into buckets is
  the caller's policy rather than something this feature does. Two graphs
  declared at different extents are two different plans.
- **It is not `set_dynamic_shape_enabled` / the kernel cache.** That feature
  reuses compiled kernels across dynamic-shape graphs (see
  [Dynamic Shapes and Kernel Cache](../utilities/dynamic-kernel-cache.md)); this
  one keeps a single plan and re-describes its operands per run.
- **It is not CUDA graph capture/replay.** Overrides are an execute-path
  argument; capturing a graph populated with a fixed variant pack is a separate
  contract.

### Boundaries

On an SM89 part with cuDNN 9.26, FP16, `B=1 H=4 D=64`, plan
`eng8_k24=1_k27=0_k38=0_k40=3_k41=1` for prefill and
`eng8_k24=1_k27=0_k38=0_k40=2_k41=1` for decode. Buffers cover the declared
extent, or the larger override for the explicitly oversized probe:

| declared | run | result |
|---|---|---|
| 256, non-causal | 64 / 128 / 192 / 256 | served, max abs error ~3e-4 (FP16 storage) |
| 256, causal | 2 / 33 / 64 / 96 / 128 | served, same error |
| 256, `generate_stats=True` | 64 | served, O and Stats both follow the override |
| 1 (decode), KV declared 256 | `s_q=1`, `s_kv=64` | served |
| 256 | `s_q = 1` | **rejected**: `CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE` |
| 256 | 96 / 160 (non-causal, `s_kv` off the plan's 64-row KV tile) | **not rejected, wrong output**: the KV tail up to the tile boundary is attended ([#1567](https://github.com/NVIDIA/cudnn-frontend/issues/1567)) |
| 256 | 320 (beyond the declaration, with storage and strides for 320 rows) | **not rejected** on the measured plan; outside the declared envelope |
| 256 | 256, buffers in BSHD layout with matching `override_strides` | **not rejected, wrong output**: the declared BHSD strides are used ([#1570](https://github.com/NVIDIA/cudnn-frontend/issues/1570)) |
| `b = 1` | `b = 2` | **not rejected**: batch 1 of O is not written ([#1570](https://github.com/NVIDIA/cudnn-frontend/issues/1570)) |
| any | `override_uids` and `override_shapes` of different length | rejected at variant-pack finalize (`CUDNN_STATUS_BAD_PARAM`) |

These are observations of this platform and plan, not a portable supported-shape
contract. The tests gate measured overrides and strict xfails on the device,
runtime version, and selected plan. The oversized probe allocates physical
storage for every overridden row; an xfail does not make an undersized CUDA
allocation safe. Acceptance outside the declaration is not a correctness guarantee.

Two consequences for callers:

1. **Decode and prefill are different engine classes.** A declared prefill graph
   cannot be overridden to `s_q == 1`, and a graph declared at `s_q == 1` should
   not be expected to serve prefill lengths. Keep one graph per class.
2. **The legal window is narrower than "anything up to the declaration".** When
   the declared `s_kv` is a multiple of the plan's KV tile, a non-causal run is
   correct only at `s_kv` overrides that are also multiples of that tile; other
   lengths attend to the padding rows up to the tile boundary and return wrong
   output without an error. The `s_q` override is not affected, and the causal
   mask hides the extra rows. The KV tile is 128 on the first-ranked H100/B200
   plans (`eng9`/`eng10`), so there even `s_kv = 64` is wrong. Two forms served
   every override measured, on A100, L40S, H100 and B200 with cuDNN 9.27: a
   declaration off the KV tile (e.g. 255), and a graph that also carries the
   real lengths in `seq_len_q` / `seq_len_kv` with `use_padding_mask=True`
   (dense and ragged)
   ([#1567](https://github.com/NVIDIA/cudnn-frontend/issues/1567)). Validate the
   window you intend to use against your own plan and shapes before relying on
   it.

The `s_q == 1` boundary and the declared-max-length sensitivity of the heuristic
(an `eng8` -> `eng10` flip between a declared 128 and 256, and 2.0-2.3x cost on
4-token rows on B200) were reported in
[#1087](https://github.com/NVIDIA/cudnn-frontend/issues/1087) for SM100/SM107.
Those numbers belong to the reporter's platform; the table above is this
repository's L20 measurement, and on that configuration the plan list did not
change between a declared 64 and a declared 256. The split-KV note in the same
report (an override forces the split-KV factor to 1; 1.2-1.6x on low-occupancy
shapes for the per-batch `seq_len` form) is likewise the reporter's measurement
and has not been repeated here.

## FAQs

### Logical vs Physical Layout

#### BHSD Layout (Batch-Head-Sequence-Dim)

The default logical layout where dimensions are ordered as $(B, H, S, D)$.

- **Dimensions:** $[B, H_q, S_q, D_{qk}]$
- **Strides:** $[H_q \times S_q \times D_{qk}, S_q \times D_{qk}, D_{qk}, 1]$

This is the most common layout and matches PyTorch's default attention tensor ordering.

#### BSHD Layout (Batch-Sequence-Head-Dim)

A physical layout where sequence comes before heads in memory, while maintaining the logical $(B, H, S, D)$ dimension order.

- **Dimensions:** $[B, H_q, S_q, D_{qk}]$ (logical order, unchanged)
- **Strides:** $[S_q \times H_q \times D_{qk}, D_{qk}, H_q \times D_{qk}, 1]$

Note: The dimension order remains $(B, H, S, D)$ but strides are reordered so that in memory, sequence varies faster than head.

### Determinism Support

#### Fprop
Always deterministic on all architectures

#### Bprop
SM100 - Deterministic requires cuDNN backend version 9.19.0 or later.
SM80 and SM120 do not support deterministic algorithm with ragged input tensor.
SM90 - Determinism is supported.

FROST plans: fprop is bitwise repeatable on every architecture; `use_deterministic_algorithm=True` selects the FROST bprop rows of the FROST support matrix above.



### cuDNN Flex Attention API

SDPA forward operations accept `set_score_mod`, and SDPA backward operations accept both `set_score_mod` and `set_score_mod_bprop`, which allow modification of the attention score matrix and its backward propagation. These functions can be used to program a sub-graph of pointwise operations that can subsequently be used to program the score modifier. Note that this function usage is mutually exclusive to the usage of ready made options. Also, note that the graph argument in the score_mod function is not the same as the sdpa graph. So, any tensor to be passed as input to the score-mod sub-graph must first be registered with main graph and subsequently passed as argument to the score_mod function. The SDPA operation also now accepts the function `set_block_mask`, which applies a block mask to the score matrix. The implementation assumes a 128 x 128 block size.
