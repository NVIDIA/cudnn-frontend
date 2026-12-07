# Batch-invariant RMSNorm tests

Run the suite from `test/python` on a supported GPU (SM100, SM103 or SM107).

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDNN_DETERMINISM_GOLDENS="$PWD/norm/batch_invariant/goldens" \
    python -m pytest -n0 -q -rs norm/batch_invariant/
```

- [Plan selection](test_bi_rmsnorm_dispatch.py) checks that the BATCH_INVARIANT note selects the engine, that unsupported graphs raise,
  and that every class of at most 65536 elements keeps its granules and lanes. It also checks the cluster limit:
  - on a device limited to clusters of 8 CTAs, whether the driver reports no larger clusters or rejects their size, rows that fit get
    placements of at most 8 CTAs, also through overrides, and wider rows decline;
  - a full part keeps its largest cluster, and a failed driver query falls back to the part's limit;
  - a plan launches every row count with the limit it was built with, even if the device's answer changes later;
  - rows of one CTA never query the device.
- [Determinism](test_bi_rmsnorm_determinism.py) covers:
  - Byte comparisons against the exact CPU model of the class, for FP32, FP16 and BF16 inputs, mixed-dtype weights, uneven lane loads, sub-warp rows, hidden sizes whose granules are 8, 4 and 2 bytes, and a row of 131072 elements held by a cluster. The model is `reference` in [bi_rmsnorm_utils.py](bi_rmsnorm_utils.py).
  - Replays, batch invariance under reordering, duplication, truncation and changed neighbours, and training-versus-inference equality,
    for the RMSNorm graph and for the residual add + RMSNorm graph.
  - Every placement of the class, including staged prefetch and clusters, at its scheduled grid and at grids small
    enough that each CTA or cluster walks many row groups; for classes up to 131072 elements (two blocks of the fold,
    ragged and 2-byte granules, FP32), the first and last placement of each cluster size
    ([every placement](test_bi_rmsnorm_cluster_placements.py) at L1).
  - The cluster's exchange of group sums under warm and poisoned launches with two CTAs per SM.
  - Row groups across waves, row counts run through execute-time shape overrides (one per placement the plan can
    pick, for inference and training graphs, at 4096 elements and at 65536, where the plan includes clusters),
    rejected overrides, mismatched bindings (short or wrong-dtype buffers), misaligned operand pointers, rank-3
    inputs, kernel row strides, and known output bytes at 4096 and 131072 elements (row-count overrides and known bytes
    also with the residual add).
  - Rows addressed through a token stride and a head stride (8 heads of 128 elements, 2 heads of 65536), under CTAs
    that hold rows of several tokens and heads, staged and direct loads, and every cluster size, without writing
    outside the rows of Y ([every placement](test_bi_rmsnorm_cluster_placements.py) of three QK-norm classes at L1).
- [Strided rows](test_bi_rmsnorm_strided.py) covers graphs over rows sliced from wider rows, in BF16 (2-D and rank 3),
  FP16 and FP32, and over the query and key heads of a fused QKV projection (QK-norm), in BF16, FP16 and FP32, with
  packed, strided or heads-major outputs: byte comparisons against the exact model and against the same rows packed,
  replays, batch invariance (reordered, duplicated and truncated tokens, and changed neighbours, including the other
  heads of the projection), row and token counts run through overrides (also from a QK view declared for one token),
  rejected layouts (negative strides included) and overrides (another head count, or an inverse RMS that is not
  packed), inverse-RMS outputs the kernel cannot write (ragged, reordered or pass by value), output dims and strides
  inferred from X (also after X is resized), a layout that stays immutable when a built graph is validated again, the
  note requested after `validate()`, `key()` on rows the backend cannot lay out, and a multi-head kernel launched
  without head strides.
- [Residual add](test_bi_add_rmsnorm.py) covers what only the residual add + RMSNorm graph (`h = x + residual`, an
  output, then `rmsnorm(h)`) has; the determinism tests above that take `residual` also run it, comparing the sum with
  `torch.add` and the exact model of the sum. It covers byte equality with `torch.add` followed by the RMSNorm graph;
  execution in place (the sum over the residual and Y over X, packed, with X sliced from wider rows, and with X read as
  heads of a fused projection; the sum over X and Y over the residual), plain RMSNorm with Y over X, and the overlaps
  that are rejected (another address, element size or row layout, the inverse RMS over X, Y over the scale, an output
  over another output); placements that stage both rows (direct and staged loads, rows held in registers or read back
  from shared memory, CTAs of several rows, clusters at 65536 and 131072 elements, and rows of several tokens and heads)
  at their scheduled grids and at grids of 1 and 7; and the add graphs the engine declines (a virtual sum, a broadcast
  residual, addends of different dtypes).

The [goldens](goldens/) are grouped by the test runtime hash. Each JSON file records its GPU and software versions.
