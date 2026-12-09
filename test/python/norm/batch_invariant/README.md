# Batch-invariant RMSNorm tests

Run the suite from `test/python` on a supported GPU (SM100, SM103 or SM107).

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDNN_DETERMINISM_GOLDENS="$PWD/norm/batch_invariant/goldens" \
    python -m pytest -n0 -q -rs norm/batch_invariant/
```

- [Plan selection](test_bi_rmsnorm_dispatch.py) checks that the BATCH_INVARIANT note selects the engine, that unsupported graphs raise,
  that every class of at most 65536 elements keeps its granules and lanes, and that the placements a plan compiles for
  row-count overrides include every one the heuristic picks for a quantized class, with and without the residual add.
  It also checks the cluster limit:
  - on a device limited to clusters of 8 CTAs, whether the driver reports no larger clusters or rejects their size, rows that fit get
    placements of at most 8 CTAs, also through overrides, and wider rows decline;
  - a full part keeps its largest cluster, and a failed driver query falls back to the part's limit;
  - a plan launches every row count with the limit it was built with, even if the device's answer changes later;
  - rows of one CTA never query the device.
- [Determinism](test_bi_rmsnorm_determinism.py) covers:
  - Byte comparisons against the exact CPU model of the class, for FP32, FP16 and BF16 inputs, mixed-dtype weights, uneven lane loads, sub-warp rows, hidden sizes whose granules are 8, 4 and 2 bytes, and a row of 131072 elements held by a cluster. The model is `reference` in [bi_rmsnorm_utils.py](bi_rmsnorm_utils.py).
  - Replays, batch invariance under reordering, duplication, truncation and changed neighbours, and training-versus-inference equality,
    for the RMSNorm graph and for the residual add + RMSNorm graph, and for both with Y quantized: to FP8 over every
    input case, and to NVFP4 and MXFP4 (128x4 scale layout) and MXFP8 (linear) over four (granules of 8 and 4
    elements, rows sharing warps, a cluster row), the codes and scale bytes compared as rows and with an FP64 reference
    of the decoded values.
  - Every placement of the class, including staged prefetch and clusters, at its scheduled grid and at grids small
    enough that each CTA or cluster walks many row groups; for classes up to 131072 elements (two blocks of the fold,
    ragged and 2-byte granules, FP32), the first and last placement of each cluster size
    ([every placement](test_bi_rmsnorm_cluster_placements.py) at L1).
  - The cluster's exchange of group sums under warm and poisoned launches with two CTAs per SM.
  - Row groups across waves, row counts run through execute-time shape overrides (one per placement the plan can
    pick, for inference and training graphs, at 4096 elements and at 65536, where the plan includes clusters),
    rejected overrides, mismatched bindings (short or wrong-dtype buffers), misaligned operand pointers, rank-3
    inputs, kernel row strides, and known output bytes at 4096 and 131072 elements (row-count overrides and known bytes
    also with the residual add, and for the quantized graphs, the block-scaled ones at 4096 elements).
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
- [FP8 quantization](test_bi_rmsnorm_quant.py) covers RMSNorm with Y quantized per tensor to FP8 (`mul` or `div` of Y
  by a one-element FP32 scale, `mul` by its `reciprocal`, or a Y declared FP8); the determinism tests above that take
  the graph also run `div(Y, scale)` to E4M3 from a virtual FP32 Y, with and without the residual add, against the
  exact model of the codes and an FP64 reference. It covers the vectorized FP8 model against the exact conversion
  (midpoints, saturation, infinities, subnormals); byte comparisons against the exact model for BF16, FP16 and FP32
  inputs, granules of 8, 4 and 1 elements and a cluster row, for E4M3 and E5M2, `mul`, `div`, `mul` by the reciprocal
  and no scale, and FP32 and BF16 values of Y; scale values bound at execute (saturating and underflowing ones
  included); Y also an output, equal to the RMSNorm graph's Y, with Q its quantization; the residual add; X and Q as
  heads of fused projections; row-count overrides of every operand, and an override of a bound virtual Y, which the
  plan does not address (rejected); a scale overlapping Q; and the quantizations the engine declines (a per-channel,
  BF16 or host scale, Y as a divisor, a BF16 reciprocal of the scale or one the graph outputs, a non-FP8 output, and a
  scale the norm itself writes, its inverse RMS).
- [Block-scaled quantization](test_bi_rmsnorm_block_quant.py) covers RMSNorm with Y quantized by `block_scale_quantize`
  to NVFP4 (with and without its `global_scale` input), MXFP4 and MXFP8, against the exact Y quantized by the standalone
  batch-invariant quantizers (`cudnn.ops`), codes and the whole scale buffer byte for byte: BF16, FP16 and FP32 inputs,
  padded scale columns, rows sharing warps and a cluster row, in the 128x4 and linear layouts at 135 rows (padded scale
  rows), with replays; Y declared BF16 and also an output; global-scale values bound at execute (an ordinary and a
  saturating one; more at L1); the residual add; row-count overrides across the 128-row padding boundary, and scale bytes left at the declared rows when X is
  overridden (rejected); QK-norm head views; staged and shared-memory placements at grids of 1 and 7, with the residual
  add too (the store pass reading the sum back); the 128x4 padding pass at the end of a grid of 2^31 threads (no write
  outside the scale bytes); the quantizations the engine declines (a pointwise `mul` or `div` before the quantize, a
  global scale on an MX quantize, a BF16 global scale or one the norm writes, a quantize computed in BF16, MX E5M2
  codes, a column quantize, NVFP4 with UE8M0 scales,
  scale bytes not packed by row: 128x4 planes set apart, declared or through an override, and linear bytes ordered by
  head); that without the note no frontend norm engine takes the graph, and nothing serves one with a global scale. Replays, batch invariance, training against
  inference, row-count overrides and known bytes of these graphs run in the determinism tests above.
- [Quantization sweeps](test_bi_rmsnorm_quant_sweeps.py) (L1) run every combination of input case and encoding of the
  two files above, which run one case per input path and one per encoding at L0, the division codes of both formats
  under 13 scales, and the rest of the scale and global-scale values; every placement of five block-scaled quantizations, one with the residual add, runs in
  the [placement sweeps](test_bi_rmsnorm_cluster_placements.py).

The [goldens](goldens/) are grouped by the test runtime hash. Each JSON file records its GPU and software versions.
