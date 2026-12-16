# Batch-invariant RMSNorm tests

Run the suite from `test/python` on a supported GPU (SM100, SM103 or SM107).

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDNN_DETERMINISM_GOLDENS="$PWD/norm/batch_invariant/goldens" \
    python -m pytest -n0 -q -rs norm/batch_invariant/
```

- [Plan selection](test_bi_rmsnorm_dispatch.py) checks that the BATCH_INVARIANT note selects the engine, that unsupported graphs raise,
  that every class of at most 65536 elements keeps its granules and lanes, and that the placements a plan compiles for
  row-count overrides include every one the heuristic picks for a quantized class (per tensor, NVFP4 over blocks of 16
  and 32, MX, 1x128 FP8), with and without the residual add, and that every placement of a 1x128 FP8 class keeps a
  block's lanes in one warp.
  It also checks the cluster limit:
  - on a device limited to clusters of 8 CTAs, whether the driver reports no larger clusters or rejects their size, rows that fit get
    placements of at most 8 CTAs, also through overrides, and wider rows decline;
  - a full part keeps its largest cluster, and a failed driver query falls back to the part's limit;
  - a plan launches every row count with the limit it was built with, even if the device's answer changes later;
  - rows of one CTA never query the device.

  It also checks that `enable_pdl` requires the note and is a bool, and that `CUDNN_FRONTEND_DISABLE_PDL=1` launches
  its plan without PDL.

  It also checks the persistent grid:
  - a persistent launch holds no more CTAs than the device holds of its compiled kernel, by the driver's occupancy
    query on the kernel's device image, nor more than the estimate, and computes the class at that grid;
  - the grid follows the query, down to one CTA per SM;
  - without the kernel's device image the estimate's grid stays.
- [Determinism](test_bi_rmsnorm_determinism.py) covers:
  - Byte comparisons against the exact CPU model of the class, for FP32, FP16 and BF16 inputs, mixed-dtype weights, uneven lane loads, sub-warp rows, hidden sizes whose granules are 8, 4 and 2 bytes, and a row of 131072 elements held by a cluster. The model is `reference` in [bi_rmsnorm_utils.py](bi_rmsnorm_utils.py).
  - Replays, batch invariance under reordering, duplication, truncation and changed neighbours, and training-versus-inference equality,
    for the RMSNorm graph and for the residual add + RMSNorm graph, and for both with Y quantized: to FP8 over every
    input case, and to NVFP4 and MXFP4 (128x4 scale layout), MXFP8 (linear), NVFP4 over blocks of 32 (both scale
    layouts and a BF16 copy of Y) and 1x128 FP8 (FP32 scales by column) over four (granules of 8 and 4 elements, rows
    sharing warps, a cluster row), the codes and scales compared as rows and with an FP64 reference of the decoded
    values.
  - Every placement of the class, including staged prefetch and clusters, at its scheduled grid and at grids small
    enough that each CTA or cluster walks many row groups, without writing past the launch's last row; for classes up
    to 131072 elements (two blocks of the fold, ragged and 2-byte granules, FP32), the first and last placement of each
    cluster size ([every placement](test_bi_rmsnorm_cluster_placements.py) at L1).
  - The cluster's exchange of group sums under warm and poisoned launches with two CTAs per SM.
  - Programmatic dependent launch (`enable_pdl`): every graph kind computes the class, and a chain of launches, each
    normalizing the rows the one before wrote in another row order, gives the bytes of the chain without it, eagerly and
    replayed from a CUDA graph.
  - Row groups across waves, row counts run through execute-time shape overrides (one per placement the plan can
    pick, for inference and training graphs, at 4096 elements and at 65536, where the plan includes clusters),
    rejected overrides, mismatched bindings (short or wrong-dtype buffers), misaligned operand pointers, rank-3
    inputs, kernel row strides, and known output bytes at 4096 and 131072 elements (row-count overrides and known bytes
    also with the residual add, and for the quantized graphs, the block-scaled ones at 4096 elements).
  - Rows addressed through a token stride and a head stride (8 heads of 128 elements, 2 heads of 65536), under CTAs
    that hold rows of several tokens and heads, staged and direct loads, and every cluster size, without writing
    outside the rows of Y ([every placement](test_bi_rmsnorm_cluster_placements.py) of three QK-norm classes at L1).
- A zero-centered scale `1 + w` (Gemma's), over a weight near zero (`centered_weight`), compares with the exact model
  of the class without it over the FP32 weight `rd(add.rn(w, 1))` (`zero_centered_weight` in
  [bi_rmsnorm_utils.py](bi_rmsnorm_utils.py)). In the determinism tests above:
  - replays, the exact model and batch invariance of every graph kind once, rounded in FP32: RMSNorm, both residual
    adds, FP8, NVFP4, MXFP4, MXFP8, NVFP4 over blocks of 32 (both layouts and a BF16 copy of Y) and 1x128 FP8;
  - RMSNorm rounded to BF16 and FP16 (also over granules of one element), and in FP32 over an FP32 weight, FP16 rows
    and granules of one and two elements;
  - the residual add of the FP32 sum under `enable_pdl`;
  - training against inference, row-count overrides and known bytes, for RMSNorm and the residual add of the FP32 sum;
  - staged, row-group (several tokens and heads), one-element-granule and NVFP4 placements.

  [Strided rows](test_bi_rmsnorm_strided.py) runs query and key heads under it. [Plan selection](test_bi_rmsnorm_dispatch.py)
  checks:
  - the class name;
  - a constant or bound offset of 1, in either operand order; a bound offset of another value or dtype rejected;
  - the declined scales, each by its reason: an FP64 sum, an FP16 offset, an offset other than 1, an offset added twice;
  - a residual add with a zero-centered scale, with and without the note.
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
  at their scheduled grids and at grids of 1 and 7; and the add graphs the engine declines (a virtual sum nothing
  stores, a broadcast residual, addends of different dtypes, a stored sum that is not a virtual FP32 sum, that the
  identity stores in another dtype or computes in FP16, and the stored sum also bound as the scale, declined when
  built). The graph that normalizes the FP32 sum, a virtual sum stored by a `pygraph.identity`, runs in the
  determinism tests above (granules of 8 elements and a cluster row, each graph kind; goldens at 4096 elements) and
  here against the exact model of the FP32 sum (its inverse RMS differs from that of the rounded sum), in place and
  under the staging (FP16, BF16 and 2-byte granules), cluster and head-stride (sub-warp rows) placements, the store
  pass adding the two staged rows again; for FP32 rows the plan takes the rounded class, the same bits.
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
  to NVFP4 over blocks of 16 and 32 (with and without its `global_scale` input), MXFP4 and MXFP8, against the exact Y
  quantized by the standalone batch-invariant quantizers (`cudnn.ops`), or for blocks of 32, which no standalone
  quantizer computes, by the CPU model of the NVFP4 chain (`nvfp4_blocks` in [bi_rmsnorm_utils.py](bi_rmsnorm_utils.py),
  which has the bytes of `nvfp4_quantize_forward` over blocks of 16, also checked), codes and the whole scale buffer
  byte for byte: BF16, FP16 and FP32 inputs,
  padded scale columns, rows sharing warps and a cluster row, in the 128x4 and linear layouts at 135 rows (padded scale
  rows), with replays; Y declared BF16 and also an output; a copy of the virtual Y stored by a pointwise identity
  (FP32 Y to BF16, FP16 and FP32, BF16 Y to FP32), equal to the RMSNorm graph that stores Y in that dtype, beside
  unchanged codes (and beside FP8 codes in [FP8 quantization](test_bi_rmsnorm_quant.py)); both scale layouts from two
  quantizes, whichever writes the codes, each layout's whole buffer equal to the graph with that quantize alone (rows
  of 10 and 5 blocks too, whose 128x4 bytes go out a word per column tile and linear ones a byte each); the residual
  add with the copy and both layouts, over the rounded and the FP32 sum (whose identity is a node apart from the
  identity of Y), the sum over the residual and the copy over X in place; global-scale values bound
  at execute (an ordinary and a saturating one; more, for blocks of 16 and 32, at L1); the residual add; row-count
  overrides across the 128-row padding boundary, with the copy and both layouts too, and scale bytes (128x4 or linear)
  left at the declared rows when X is overridden (rejected); QK-norm head views; staged and shared-memory placements
  at grids of 1 and 7, with the residual add too (the store pass reading the sum back), and with blocks of 32, a copy
  of Y and both layouts, also over the FP32 sum; the 128x4 padding pass at the end of a grid of 2^31 threads (no write outside the scale
  bytes); the quantizations the engine declines, each by its reason (a pointwise `mul` or `div` before the quantize, a
  global scale on an MX quantize, a BF16 global scale or one the norm writes, a quantize computed in BF16, MX E5M2
  codes, FP8 codes with E4M3 scales, a column quantize, NVFP4 with UE8M0 scales, two quantizes of another block size
  or global scale, of one layout, both or neither writing the codes, three quantizes, an identity of Y without a
  quantization, beside a Y output or to FP8, scale bytes not packed by row: 128x4 planes set apart, declared or
  through an override, and linear bytes ordered by head); that the norm analyzer describes a copy of Y and a pair of
  quantizes and every FROST forward norm engine declines them (host only); that without the note no frontend norm
  engine takes the graph (also with both layouts, a copy of Y or blocks of 32; the backend rejects the first two
  itself), and nothing serves one with a global scale. Replays,
  batch invariance, training against inference, row-count overrides and known bytes of these graphs run in the
  determinism tests above.
  The 1x128 FP8 recipe (`block_size=128`, E4M3 codes, FP32 scales) has no standalone quantizer: its codes and scales,
  by row and by column (the zero padding rows of the column layout included), match the exact model of its spec
  functions (`quantize_fp8_1x128` in [bi_rmsnorm_utils.py](bi_rmsnorm_utils.py)) byte for byte and an FP64 evaluation
  of its formula within its rounding, for BF16 4096, FP32 2048 (a block per warp), BF16 128 (two rows per warp), BF16
  384 (lanes holding a granule more than others) and BF16 65536 (a cluster row). It also covers boundary blocks
  (zeros, magnitudes below 1e-4 and FP32 subnormals, magnitudes near the BF16 and FP32 maxima, infinities and NaNs,
  with FP32 and BF16 values of Y), a BF16 copy of Y, the add + RMSNorm step with Y in BF16 also an output and the sum
  (FP32, stored through its identity, or rounded) written over the residual, overrides that move the column stride
  with the row count and the column strides they reject, head views, staged placements over the FP32 sum, and the
  1x128 graphs declined (E5M2 codes, FP16 scales, the F8_128x4 reordering, a second quantize, a global scale, a
  pointwise op before the quantize, columns not padded to 4 rows, blocks of 256).
- [Quantization sweeps](test_bi_rmsnorm_quant_sweeps.py) (L1) run every combination of input case and encoding of the
  two files above, which run one case per input path and one per encoding at L0, the division codes of both formats
  under 13 scales, and the rest of the scale and global-scale values (every one over blocks of 32); every placement of
  fifteen block-scaled quantizations runs in the [placement sweeps](test_bi_rmsnorm_cluster_placements.py): six with
  the residual add (three over the FP32 sum), four with a copy of Y and both scale layouts (blocks of 32 with the add,
  the FP32 sum, rows of 10 blocks, and 65536 elements over clusters), and five of the 1x128 FP8 recipe (with the add,
  over the FP32 sum with a copy of Y, two rows per warp, a block per warp, clusters).
- [Lean model](test_bi_rmsnorm_lean.py) keeps the generated classes and placements in `lean/BIRmsNorm/Cases.lean`
  current; with `lake` installed it builds the model and checks its axioms.

The [goldens](goldens/) are grouped by the test runtime hash. Each JSON file records its GPU and software versions.
