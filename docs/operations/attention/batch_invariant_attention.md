# Batch-invariant paged and ragged attention

**Experimental.** `cudnn.ops.decode_paged_plan` / `decode_paged_forward`, `cudnn.ops.prefill_paged_plan` /
`prefill_paged_forward` and `cudnn.ops.prefill_ragged_plan` / `prefill_ragged_forward` run one attention class whose bits
for a token depend on that token's query, its request's keys and values up to its position, its head and the class
arguments alone. They never depend on the batch around the token, its position in the batch, its neighbours, how the plan
splits the work or the SM count. The three operations compute the same bits for the same token. A request decoded token by
token, prefilled in chunks, or prefilled at once over a paged or a ragged cache therefore reproduces one set of bits. Use
them where rollout and training must see the same attention outputs.

The bytes are those of FlashInfer's `BatchDecodeWithPagedKVCacheWrapper`, `BatchPrefillWithPagedKVCacheWrapper` and
`BatchPrefillWithRaggedKVCacheWrapper` with `batch_invariant=True`. The functions need CuTe DSL >= 4.8.0 and run on compute
capability 10.0, 10.3 and 10.7; compute capability 10.7 also needs a DSL that compiles with CUDA 13.4 or newer. A DSL outside
these bounds raises `ImportError` naming the version before any kernel module is imported.

## Use

Each operation is a plan and a forward. A plan reads the batch's metadata on the host and uploads the work tables; reuse it
for every layer of a step. A forward checks its tensors against the plan and launches the kernels on the current stream.

```python
import torch
import cudnn

# FlashInfer's page table: request r owns kv_indices[kv_indptr[r]:kv_indptr[r + 1]]; its last page holds kv_last_page_len[r] keys
plan = cudnn.ops.decode_paged_plan(
    kv_indptr, kv_indices, kv_last_page_len,
    num_qo_heads=32, num_kv_heads=8, head_dim=128, page_size=16,
)
for layer in range(num_layers):
    out, lse = cudnn.ops.decode_paged_forward(q[layer], k_cache[layer], v_cache[layer], plan, return_lse=True)

plan = cudnn.ops.prefill_paged_plan(qo_indptr, kv_indptr, kv_indices, kv_last_page_len,
                                    num_qo_heads=32, num_kv_heads=8, head_dim=128, page_size=16)
out = cudnn.ops.prefill_paged_forward(q, k_cache, v_cache, plan)["out"]

plan = cudnn.ops.prefill_ragged_plan(qo_indptr, kv_indptr, num_qo_heads=32, num_kv_heads=8, head_dim=128)
out = cudnn.ops.prefill_ragged_forward(q, k, v, plan)["out"]
```

Every forward returns a `TupleDict(out=..., lse=...)`; `lse` is `None` without `return_lse=True`.

| Function | Inputs |
| --- | --- |
| `decode_paged_plan(kv_indptr, kv_indices, kv_last_page_len, *, num_qo_heads, num_kv_heads, head_dim, page_size, q_len_per_req=1, causal=True, window_left=-1, sm_scale=None, kv_data_type=None, use_token_head_sf=False, v_sf_swizzled=False, has_sinks=None, kv_layout="NHD", workspace=None, cuda_graph=False, kv_indptr_buffer=None, kv_indices_buffer=None, kv_last_page_len_buffer=None, non_blocking=True)` | int32 page table, host or device. Every request has `q_len_per_req` query tokens, the last ones of its sequence. A request without pages is a null request: zeros, LSE `-inf`. |
| `prefill_paged_plan(qo_indptr, kv_indptr, kv_indices, kv_last_page_len, *, ..., custom_mask=None, packed_custom_mask=None, ..., cuda_graph=False, qo_indptr_buffer=None, ..., max_total_num_rows=None, custom_mask_buffer=None)` | Packed query offsets and the page table. |
| `prefill_ragged_plan(qo_indptr, kv_indptr, *, num_qo_heads, num_kv_heads, head_dim, ...)` | Packed query and KV offsets. |
| `*_forward(q, k, v, plan, *, out=None, lse=None, return_lse=False, lse_base="log2", lse_layout="NH", sinks=None, k_scale=None, v_scale=None, kv_cache_sf=None, enable_pdl=None)` | bf16 `q` of `(total_q, num_qo_heads, head_dim)`. Paged caches are `(num_pages, page_size, num_kv_heads, head_dim)` (`"NHD"`) or `(num_pages, num_kv_heads, page_size, head_dim)` (`"HND"`), and ragged K / V are `(total_kv, num_kv_heads, head_dim)` or `(num_kv_heads, total_kv, head_dim)`. All have unit stride along the head dim and 16-byte-aligned bases and outer strides. A non-contiguous `q` is copied first. |

## The class

- **Heads:** `head_dim` 64, 128 or 256; `num_qo_heads` a multiple of `num_kv_heads`, at most 128 query heads per KV head.
  Page size: a power of two up to 128.
- **Mask:**
  - `causal=True` rows see the keys up to their bottom-right aligned position, optionally within `window_left` keys before
    it.
  - `causal=False` rows see their request's whole key range (on decode, with `q_len_per_req > 1`).
  - `custom_mask` (prefill) gives one bool per (query row, key), flattened request by request. `packed_custom_mask` is the
    same bits packed little-endian per request. A row sees its own mask row ANDed with the window, and a row without a
    visible key is zeros with an LSE of `-inf`.
- **KV cache:** `kv_data_type` selects the class.
  - `torch.bfloat16` (default).
  - `torch.float8_e4m3fn` / `torch.float8_e5m2` with per-tensor `k_scale` / `v_scale`. The key scale folds into the softmax
    constant and the value scale multiplies the output once. With `use_token_head_sf=True`, `kv_cache_sf=(k_sf, v_sf)`
    instead carries one float32 scale per token and KV head.
  - `torch.uint8`: packed NVFP4, with e4m3 block scales in `kv_cache_sf` and per-tensor `k_scale` / `v_scale`. The V block
    scales are linear, or with `v_sf_swizzled=True` in the 4-token swizzle of a paged cache.

  Queries and outputs are bf16 in every class. Custom masks take a bf16 cache.
- **LSE:** `return_lse` returns the fp32 LSE of the softmax that normalises each row, in base 2 (`lse_base="log2"`) or base
  e (`"ln"`). The layout is `(total_q, num_qo_heads)` (`"NH"`) or its `(num_qo_heads, total_q)` copy (`"HN"`). The output bits
  are the same with and without it.
- **Sinks:** an fp32 `(num_qo_heads,)` tensor of per-head logits, one virtual key of zero value per head. `has_sinks` at the
  plan declares whether every forward brings them. Custom masks take no sinks.
- **Scale:** `sm_scale` defaults to `1 / sqrt(head_dim)`. Positional encodings, soft caps and fp16 queries are outside the
  class and raise.

Inputs outside the class raise `BatchInvariantUnsupportedError`, a `ValueError` subclass from `cudnn.sdpa.batch_invariant`.
Nothing falls back to another kernel.

## Workspace, streams and CUDA graphs

- **Workspace:** a plan keeps its split-KV partials in `workspace`. With `None`, the plan allocates the batch's exact size.
  A smaller buffer plans unsplit units, which cost parallelism, never bits.
- **Streams:** a plan's table uploads are queued on the stream current at planning, and a forward on another stream must
  wait for them. Two forwards of one plan must be stream-ordered.
- **Capture:** an eager plan's forward can be captured into a CUDA graph; a replay reproduces the planned batch.
- **Fixed launches:** with `cuda_graph=True` (the paged operations), the plan's launch is fixed. The captured kernels read
  `kv_indptr_buffer`, `kv_indices_buffer`, `kv_last_page_len_buffer` (and `qo_indptr_buffer` for prefill) in place, and
  `plan.replan(...)` writes each later batch into them. One capture therefore replays every later batch with the bits of
  an eager forward.
  - The batch size (decode) or the request slots and `max_total_num_rows` (prefill), and every class argument of the first
    plan, stay fixed for the plan's lifetime.
  - A prefill plan built with `custom_mask_buffer` takes a custom mask at every replan.
  - A fixed launch allocates a 128 MiB workspace when none is given.
- **Scales:** a device `k_scale` / `v_scale` tensor is read back once per tensor version; give a forward one before
  capturing it.

## Guarantees

On the same GPU architecture and software stack, a token's output and LSE bytes are the same alone, in any batch, reordered,
duplicated, next to other requests, under another work split, across repeated launches and across CUDA-graph replays. The
tests compare raw bytes, never a tolerance. They also compare against an independent fp32 reference and, when FlashInfer is
installed, against its batch-invariant wrappers. Bytes are not promised across GPU architectures or across a change of the
class. See the [test guide](../../../test/python/sdpa/batch_invariant/README.md) and the
[determinism support matrix](/operations/determinism).

This class is separate from the `BATCH_INVARIANT` numerical note of `pygraph.sdpa`: the two compute different bytes.

The kernels in `python/cudnn/sdpa/batch_invariant/` are adapted from FlashInfer's `flashinfer/attention/batch_invariant/`
and keep its Apache-2.0 notice; see [LICENSING.md](../../../LICENSING.md).
