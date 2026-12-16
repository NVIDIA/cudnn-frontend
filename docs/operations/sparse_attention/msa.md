# MiniMax Sparse Attention (MSA)

Experimental PyTorch forward APIs for MiniMax Sparse Attention. Every query
token and KV head attends to up to 16 selected blocks of 128 keys. An indexer
selects them: it scores key blocks with a few index heads and keeps each
token's own block plus the highest-scoring earlier blocks. The kernels ship in
the `nvidia-cudnn-frontend` wheel. Install PyTorch separately. CuTe DSL 4.8.0
or newer is required.

| API | Returns |
| --- | --- |
| `cudnn.ops.msa.sparse_attention_forward` | `out`, `lse`, `metadata` |
| `cudnn.ops.msa.indexer_forward` | `block_ids`, `lse` |
| `cudnn.ops.msa.top_k_forward` | `block_ids` |
| `cudnn.ops.msa.SparseAttentionMetadata` | The selection of a forward call, reusable by later calls |

## Packed layout and positions

All tensors are packed (THD) over `B` variable-length segments.

- Segment `b` owns queries `q[cu_seqlens_q[b] : cu_seqlens_q[b + 1]]` and
  reads keys `k[cu_seqlens_k[fragment_indices[b]] : cu_seqlens_k[b + 1]]`.
  Without `fragment_indices`, segment `b` reads its own keys
  `k[cu_seqlens_k[b] : cu_seqlens_k[b + 1]]`. `cu_seqlens_q` starts at 0 and
  ends at `Tq`: every query belongs to a segment.
- Context-parallel fragments of one document point `fragment_indices` at the
  document's first segment, so they share one copy of its keys:
  `fragment_indices[b]` is `b`, or `fragment_indices[b - 1]` for a segment that
  continues the previous segment's document. Different documents' key ranges do
  not overlap.
- Queries are bottom-right aligned. Query `l` of a segment with `q_len`
  queries and `kv_len` keys sits at position `pos = kv_len - q_len + l` of its
  key range and sees keys `0 .. pos`. A query with `pos < 0` sees no key.
- Keys form blocks of 128, numbered from the start of the segment's key range.
  A query's own block is `pos // 128`.

## Sparse attention forward

```python
import torch
from cudnn.ops import msa

# q: [Tq, Hq, 128], k/v: [Tk, Hkv, 128] BF16, contiguous; block_ids: int32 [Hkv, Tq, 16].
result = msa.sparse_attention_forward(
    q, k, v, block_ids, cu_seqlens_q, cu_seqlens_k,
    fragment_indices=None,          # int32 [B] for context-parallel fragments
    softmax_scale=None,             # default 128 ** -0.5
    out=None, lse_out=None,         # optional preallocated outputs
    stream=None,                    # CUstream; default: the current stream of q's device
)
out, lse, metadata = result         # also result["out"], result["lse"], result["metadata"]
```

KV head `r` serves query heads `r * G` to `(r + 1) * G - 1`, with
`G = Hq / Hkv`. Row `(token, query head h)` attends to the keys of the blocks in
`block_ids[h // G, token]` at positions `<= pos`.

- `block_ids` lists each KV head's and token's 16 blocks. `-1` marks an empty
  slot anywhere in a row. The order within a row is free, and an id appears at
  most once per row. A row that is not all `-1` holds the token's own block; an
  all `-1` row attends to nothing. Each KV head's `[Tq, 16]` rows must be
  dense; the KV-head stride is free.
- `out` has `q`'s shape and dtype. `lse` is FP32 `[Tq, Hq]`, the natural-log
  softmax normalizer of the scaled scores. A row without a visible key gets
  `out = 0` and `lse = -inf`.
- `metadata` is a `SparseAttentionMetadata`. Passing it back as `metadata=`
  with the same `block_ids`, `cu_seqlens_q`, `cu_seqlens_k`, and
  `fragment_indices` tensor objects reuses it. It can also be built ahead of
  the call: `msa.SparseAttentionMetadata(block_ids, cu_seqlens_q, cu_seqlens_k)`.
  It holds the tensors by reference and checks only their host properties
  (dtype, shape, strides, device), so their values may change between calls.

### Schedule

Attention walks each group of 8 consecutive tokens over the union of the blocks
they selected, so a block that several of them share loads once. When
neighbouring tokens barely share their selections, that union grows to many
blocks per group; a block that at most 3 of a group's tokens selected is then
computed key-outer instead (for tokens that see at least 24 blocks, positions
3072 and up; in a segment of at most 896 query tokens, only when many groups of
its 128-token window selected it): one tile per block and up to 8 of the
(token, block) pairs that selected it, each pair's partial result (its
output as 8-bit values with a BF16 step per 32 columns, and its sum of
exponentials) kept in a scratch pool and merged into the token's result. The
choice reads only the document's own selections, so the
output stays deterministic and independent of the other documents in the pack; a
token's bits can depend on the other tokens of its 128-token window.

Attention scratch: about 24 KB per 128 tokens (and per segment) and KV head for
the schedule, and the partial-result pool, which serves the windows in chunks:
about 4.4 MB per KV head for each window of a chunk, at most one window per 9
query tokens and at most 1 GiB. A pack of at most 3072 keys or of fewer than 9
query tokens needs no pool. The key-outer pass is one cooperative launch with a
thread block on every SM the device reports, so it cannot run in a context
limited to fewer SMs (a green context).

## Indexer forward

```python
# qi: [Tq, H, 128], ki: [Tk, 1, 128] BF16.
block_ids, lse = msa.indexer_forward(
    qi, ki, cu_seqlens_q, cu_seqlens_k,
    fragment_indices=None,
    block_ids_out=None, lse_out=None, stream=None,
)
```

Indexer scratch: about 330 bytes per (token, index head) and 28 bytes per 128
keys and per segment.

For query token `i` at position `pos` and index head `r`, key `j` of the
segment's key range scores `qi[i, r] . ki[j, 0] * softmax_scale` in FP32 for
`j <= pos` (`softmax_scale` must be positive; inputs and scaled scores must be
finite). A block
scores the maximum over its visible keys. The own block is always selected.
The other 15 slots take the highest-scoring earlier blocks; among equal scores
the lower block id wins. A token with fewer than 16 visible blocks selects all
of them.

- `block_ids` is int32 `[H, Tq, 16]`: the selected ids in ascending order, then
  `-1`. With `H == Hkv` it is the `block_ids` argument of
  `sparse_attention_forward`.
- `lse` is FP32 `[Tq, H]`: the natural log of the summed `exp(score)` over the
  visible keys of the selected blocks, `-inf` for a token without a visible key.

`top_k_forward(block_scores, cu_seqlens_q, cu_seqlens_k, fragment_indices=None,
max_seqlen_k=None)` selects the same way from caller-computed FP32 block
scores `[H, Tq, N]`. `N` must cover every segment's key range,
`N >= ceil(max_seqlen_k / 128)`; it is checked when `max_seqlen_k` is given.
Scores of blocks past a token's own block are ignored, and a NaN score gives an
undefined selection.

## Supported configurations

| Property | Supported values |
| --- | --- |
| GPU | SM100, SM103 |
| Input dtype | BF16 (`block_scores`: FP32) |
| Head dimension | 128 (attention and index heads) |
| `Hq / Hkv` | 16 |
| Index heads | 1, 2, 4, 8, 16 |
| Selected blocks per row | 16 |
| Block size | 128 |
| Q/K/V layout | Packed THD, contiguous, 16-byte-aligned base |
| `qi` / `ki` layout | Contiguous, 16-byte-aligned base |
| `block_scores` layout | Last dim contiguous; other strides free |
| `softmax_scale` (indexer) | Positive; scaled scores finite in FP32 |
| Indexer rows `Tq * H` | Fewer than 2^26 |
| Directions | Forward |

## Execution

The calls run on `stream`, by default the current stream of the input device,
and read no device memory on the host. Outputs and scratch they allocate are
allocated on that stream. An output can instead be passed in (`out` and
`lse_out` for attention, `block_ids_out` and `lse_out` for the indexer,
`block_ids_out` for top-k): a contiguous tensor of the output's shape, dtype
and device, written in place and returned; it may not share memory with an
input or another output. After the first call compiles its
kernel, calls can be captured in a CUDA graph. Outputs are deterministic, and
a document's outputs do not depend on the other documents in the pack; see
Determinism support ([docs](/operations/determinism),
[GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md))
for the verified GPUs.

Host-visible arguments are validated before any launch: a malformed argument
raises `TypeError` or `ValueError`, a configuration outside the table raises
`NotImplementedError` naming it, and a CuTe DSL below 4.8.0 raises
`ImportError`. Values inside device tensors (offsets, block ids) are not
validated; out-of-range values give undefined results.
