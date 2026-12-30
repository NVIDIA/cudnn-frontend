# Batch-invariant sparse MLA forward

`cudnn.ops.sparse_mla_forward` computes multi-head latent attention over a caller-selected
list of physical cache rows for each query. It serves prefill, chunked prefill,
decode and multi-token verification with one row layout. This experimental
PyTorch API supports forward inference only.

Use it on SM100, SM103 or SM107 with CuTe DSL 4.8.0 or newer. SM107 also
requires the DSL target `sm_107a` and its CUDA 13.4 or newer compiler.
See [determinism support](/operations/determinism)
([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md))
for verified hardware.

## Example

```python
import torch
import cudnn

q = torch.randn(3, 8, 576, device="cuda", dtype=torch.bfloat16)
kv = torch.randn(16, 576, device="cuda", dtype=q.dtype)
indices = torch.tensor([[7, 3, 9], [2, -1, -1], [-1, -1, -1]], device="cuda", dtype=torch.int32)
lengths = torch.tensor([3, 1, 0], device="cuda", dtype=torch.int32)

output, lse = cudnn.ops.sparse_mla_forward(
    q, kv, indices, lengths, batch_invariant=True, softmax_scale=1 / 24
)
# output.shape == (3, 8, 512), lse.shape == (3, 8)
```

## Inputs and outputs

```python
cudnn.ops.sparse_mla_forward(
    query, kv_cache, indices, lengths, *,
    batch_invariant=False, softmax_scale, output_scale=1.0, output=None, lse=None
)
```

Set `batch_invariant=True` explicitly. The default raises a `ValueError`.
The result is a `TupleDict` containing `output` and `lse` in that order.
All tensors must reside on one CUDA device, with no gradients or negative views.

| Argument | Shape | Contract |
| --- | --- | --- |
| `query` | `[T, H, D]` | BF16 or `torch.float8_e4m3fn`. Use 1–128 heads and 512 or 576 columns. BF16 accepts at most 65,535 query rows per call. |
| `kv_cache` | `[S, D]` | Same dtype as the query. Use a nonempty cache. For a contiguous paged cache, flatten the page and offset axes into S. |
| `indices` | `[T, K]` | INT32, K positive, last stride 1. Each entry identifies a physical row, e.g. `page * page_size + offset`. |
| `lengths` | `[T]` | INT32 counts in the range 0 through K. The caller supplies the visible keys, including any causal restriction. |
| `softmax_scale`, `output_scale` | scalar | Each accepts a host number or a scalar or one-element FP32 CUDA tensor in `[1e-45, 2.35e38]`. |
| `output` | `[T, H, 512]` | Optional BF16 destination for the scaled weighted sum. |
| `lse` | `[T, H]` | Optional FP32 destination for the natural logarithm of the softmax denominator. |

All tensors except `indices` must be contiguous. Align the query, cache and
output to 16 bytes. Destinations must be disjoint from each other and the
storage spans of the inputs. Omitted destinations are allocated automatically.

Pack each list in the intended reduction order with live indices in `[0, S)`
followed by `-1` padding. A trailing `-1` suffix within the count is masked.
Holes between live keys are unsupported. The caller must ensure valid counts,
indices and device scales. The function checks tensor metadata without
synchronizing to inspect device values.

## Row semantics and capture

For each head, form scores by multiplying the query with each selected cache
row over all D columns and applying `softmax_scale`. The values are the first
512 cache columns. Apply `output_scale` to their softmax-weighted sum. The last
64 columns in the 576-wide layout contribute only to scores. An empty list
produces a zero output and negative-infinite LSE.

Two CTAs process a query row in 128-key tiles in list order. Keeping the same
query, ordered keys, values and scales preserves the row's output bytes when
other requests are inserted, removed or reordered on the same configuration.
Reordering the keys themselves can change rounding.

The operation runs on the current PyTorch stream for the query device. Before
CUDA graph capture, warm up with a nonempty call on the same device with the
same number of heads, dtype, D and choice of host or tensor for each scale.
The compiled kernel accepts different T, S and K at launch. Preallocate both
destinations for allocation-free replay and update device scale tensors in
place to change scales between replays.
