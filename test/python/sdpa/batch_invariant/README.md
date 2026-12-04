# Batch-invariant attention tests

Run from `test/python` on SM100, SM103 or SM107. The kernels compile on first use (minutes per kernel variant on a cold
cache); run the suite with several workers. Put a FlashInfer with its batch-invariant attention class on the path to include
the parity cases; without it those cases skip.

```sh
CUDNN_DETERMINISM_GOLDENS="$PWD/sdpa/batch_invariant/goldens" \
    python -m pytest -n 8 -q -rs -m L0 sdpa/batch_invariant/
```

[`attention_problem.py`](attention_problem.py) builds a batch as a paged cache and as packed K / V. It places each request's
pages in a random order of a pool whose unused pages and page tails hold NaN. It also provides the per-class quantizers
(fp8 per tensor or per token and head, NVFP4) and an independent fp64 / fp32 reference written from the class's stated
semantics.

- [`test_bi_attention.py`](test_bi_attention.py), the bf16 class at D64, D128 and D256:
  - The three operations agree byte for byte on every token.
  - A token's bytes do not depend on its batch: alone, reordered, duplicated, next to other requests, or among 64 decode
    requests with another work split.
  - Chunked prefill and token-by-token decode reproduce one-shot prefill.
  - The LSE member (both bases, both layouts), the sink member, the window, the non-causal class and multi-token decode.
  - Null decode requests, the HND layout, page sizes 1 and 128, the current stream, `out=`, and no host synchronisation
    in a warm forward.
- [`test_bi_attention_lowbit.py`](test_bi_attention_lowbit.py): the fp8 (e4m3, e5m2), token-head-scale and NVFP4 classes,
  with the same agreement, invariance and reference checks. Also per-tensor scales as tensors, swizzled NVFP4 V scales (L1)
  and the refusals.
- [`test_bi_attention_mask.py`](test_bi_attention_mask.py): custom masks, including rows without a visible key, packed and
  boolean forms, the window, and the mask rows' batch invariance.
- [`test_bi_attention_graph.py`](test_bi_attention_graph.py): `cuda_graph=True` plans. One capture, then a replan per batch
  (null requests and slots without rows included); every replay equals an eager plan of that batch. Masked prefill and fp8
  decode are L1.
- [`test_bi_attention_determinism.py`](test_bi_attention_determinism.py): replays with fresh outputs under concurrent GPU
  work, small [goldens](goldens/) grouped by the runtime hash, and a warm stress of the row and decode bodies' refilled K / V
  stages.
- [`test_bi_attention_flashinfer.py`](test_bi_attention_flashinfer.py): byte equality of outputs and LSE with FlashInfer's
  `batch_invariant=True` attention wrappers.
- [`test_bi_attention_contract.py`](test_bi_attention_contract.py), no kernel launch:
  - the exports and the light package import;
  - the CuTe DSL and architecture gates before any kernel module loads;
  - the refused plans and forwards;
  - the workspace a plan allocates.
