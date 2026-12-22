# Batch-invariant GEMM tests

Run the GPU suite from `test/python` on a supported GPU. Install a FlashInfer build with cuDNN batch-invariant support to include the rollout integration tests. GPU commands omit `-n` so the upstream crash-isolation worker remains active; use `-n0` only for the separate CPU-only selection.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDNN_DETERMINISM_GOLDENS="$PWD/gemm/batch_invariant/goldens" \
    python -m pytest -m "L0 and not cpu_only_test" -q -rs gemm/batch_invariant/
```

- [Plan selection](test_dispatch.py) covers the BATCH_INVARIANT numerical note, engine discovery, replay and unsupported graphs.
- [Quantized plan selection](test_quantized_dispatch.py) covers scale multiplication order, PDL eligibility and byte-buffer validation for swizzled scales.
- [BF16 matmul](test_matmul_determinism.py) covers BF16 and FP32 output (FP32 router logits included), batch invariance, pipeline stress, known output bytes and batch-invariant forward paired with native cuDNN matmul and reduction plans for the gradients.
- [Quantized matmul](test_quantized_matmul.py) exercises both FP16 and BF16 output for tensor-scaled E4M3/E5M2, groupwise E4M3, MXFP8, NVFP4, MXFP4 and mixed MXFP8 × MXFP4. On SM90 only the tensor-scaled E4M3/E5M2 cases run; they add rows across batch sizes (decode to prefill, the K-split router class included) and CUDA-graph replay that reads updated device scales. It compares rollout, training and the original FlashInfer kernel byte for byte where those architectures are admitted, checks independent references, and runs native cuDNN gradients for the effective floating-point operands. On SM120 (cc 12.0), NVFP4 cases cover batch invariance across batch sizes and row positions, strided `lda`, CUDA-graph replay with an updated `alpha`, PDL opt-out parity, partial-K tails, and goldens (verified on RTX PRO 6000; see [the coverage record](../../determinism_goldens/README.md#sm120-nvfp4-batch-invariant-matmul-2026-12-22)).
- [SM120 standalone bit exactness](test_sm120_bit_exactness.py) and its [evidence guide](SM120_BIT_EXACTNESS.md) provide restricted end-to-end bit references, post-MMA workspace oracle checks, replay, tails, `lda`, PDL, signed-zero and cross-process checks through the `cudnn.gemm.batch_invariant` graph API.
- [SM120 compile invariants](test_sm120_compile_invariants.py) covers CPU-only, host-only SM120 (cc 12.0) compile, PTX and SASS invariants for the NVFP4 kernel. These are generated-code checks, not runtime validation.
- [Lean model](test_gemm_lean.py) keeps the generated plan records in `lean/BIGemm/Cases.lean` current; with `lake` installed it builds the model and checks its axioms. The SM120 additions are scoped to the named opaque model terms and finite generated records.
- [FlashInfer integration](test_flashinfer_integration.py) compares a rollout row bitwise with the corresponding training row and the original FlashInfer implementation only on architectures admitted by `gemm_device`; SM120 FlashInfer rollout integration is not yet qualified.

The [goldens](goldens/) are grouped by the test runtime hash. Each JSON file records its GPU and software versions. A skipped GPU case is a coverage gap, not a pass.
