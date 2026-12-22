# SM120 NVFP4 standalone bit-exactness suite

## Scope and evidence boundary

`test_sm120_bit_exactness.py` and `sm120_bit_exactness_support.py` test the in-repo `cudnn.gemm.batch_invariant` graph path directly with no external development harness dependencies. `sm120_bit_exactness_oracle.py` is a local exact-rational model of the post-MMA chain only. The signed-zero anchor uses a K=64 control to measure the hardware sign rule and a K=96 tail with finite scale padding against the local IEEE `+0` tail prediction.

The suite uses three deliberately different checks. Restricted integer cases with unit scales and bounded sums have an independent bitwise reference. Split cases read the actual FP32 workspace partials and compare the ordered post-MMA fold, optional alpha multiplication, and BF16/FP16 conversion against the exact oracle. General random NVFP4 cases use an independently decoded FP64 reference only for relative-L2 accuracy and finiteness; FP64 matmul is not a general bitwise oracle for an opaque tensor-core MMA. Row, replay, stream, and cross-process comparisons are raw-byte batch-invariance or determinism checks, not proof of mathematical correctness by themselves. The signed-zero check is likewise a targeted control/tail post-MMA oracle check, not a general CPU bitwise model of the opaque MMA.

This suite is **verified on RTX PRO 6000 Blackwell Workstation Edition (cc 12.0, 188 SMs)** as of 2026-12-22: 7/7 CPU cases and 44/44 strict GPU cases passed, alongside 24/24 forward NVFP4 functional cases, 2/2 recorded and strictly replayed NVFP4 goldens (`7d3a88e45c58883c`), 13/13 compile/PTX/SASS invariant cases, and both Lean axiom checks. See [the determinism coverage record](../../determinism_goldens/README.md#sm120-nvfp4-batch-invariant-matmul-2026-12-22) for the full software stack, commands, pass/skip counts, and golden hashes. The SM120 NVFP4 batch-invariant path is forward-only; backward batch invariance, SM121 (GB10), warm stress on the 1-CTA/SM production schedule, and FlashInfer rollout integration are not covered.

## Files

- `sm120_bit_exactness_support.py`: seeded packed FP4 data, finite E4M3 scales, native 128x4 scale swizzling with explicit padding codes, independent decoding, graph construction, execution, NaN output and workspace poison/write assertions, raw-byte comparison, digests, and bounded exact integer references.
- `sm120_bit_exactness_oracle.py`: exact rational FP32 addition/multiplication, ordered partial folds, optional alpha, RNE conversion, chunk ranges, and the IEEE signed-zero predicate.
- `test_sm120_bit_exactness.py`: device-free helper/oracle tests and SM120 GPU tests for exact integer outputs, split-workspace oracle checks, FP64 accuracy, batch sizes and row positions, repeats, side streams, CUDA graphs, `lda`, PDL, tails, the signed-zero control/tail anchor, and two path-checked fresh-process digests.

## Host prerequisites

Use the host Python environment with PyTorch, cuDNN Frontend, CuTe DSL, pytest, pytest-xdist, and NumPy. NumPy is required by the existing golden recorder. Install Lean 4.15.0 and `lake` before running the Lean gates, and install `pre-commit` and Fern before the final documentation gates. Set `CUTE_DSL_ARCH=sm_120a` before Python starts and use an on-disk `TMPDIR`.

From a repository checkout, verify the imported checkout and device before every GPU stage:

```sh
cd test/python
export PYTHONPATH="$PWD/../../python:$PWD"
export CUTE_DSL_ARCH=sm_120a
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SM120_BIT_EXACTNESS_STRICT=1
python -c 'import pathlib, cudnn, torch; root=pathlib.Path.cwd().resolve().parents[1]; assert root in pathlib.Path(cudnn.__file__).resolve().parents; assert torch.cuda.is_available(); assert torch.cuda.get_device_capability() == (12, 0); print(cudnn.__file__); print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count)'
```

The device must have compute capability `(12, 0)`. Strict mode makes a missing device or wrong capability a failure rather than a skip. GPU pytest commands intentionally omit `-n` so the upstream crash-isolation worker remains active; do not run concurrent GPU jobs on the card. The fresh-process digest child pins the exact `cudnn`, support, SM120 launch, and native module paths to the same checkout as the parent; an installed or other copy fails the identity assertion instead of contributing a digest. Partial-K tails require finite scale padding in the producer and test inputs; zero-filled FP4 values do not make NaN or infinite scale padding harmless.

## Run

Device-free support and oracle tests:

```sh
cd test/python
CUTE_DSL_ARCH=sm_120a OMP_NUM_THREADS=4 \
  python -m pytest -n0 -m "L0 and cpu_only_test" -q -rs \
  gemm/batch_invariant/test_sm120_bit_exactness.py \
  gemm/batch_invariant/test_quantized_dispatch.py
```

Standalone SM120 GPU suite:

```sh
cd test/python
env -u CUDNN_FRONTEND_DISABLE_PDL -u CUDNN_DETERMINISM_RECORD -u CUDNN_DETERMINISM_GOLDENS \
  CUTE_DSL_ARCH=sm_120a CUBLAS_WORKSPACE_CONFIG=:4096:8 SM120_BIT_EXACTNESS_STRICT=1 \
  python -m pytest -m "L0 and not cpu_only_test" -q -rs \
  gemm/batch_invariant/test_sm120_bit_exactness.py
```

Existing NVFP4 golden, row, layout, replay, PDL, and warm-stress coverage remains in `test_quantized_matmul.py`. Record goldens only into a fresh directory after replay and the independent reference checks pass; approve exactly the BF16 and FP16 NVFP4 JSON files before installing them. Then run the focused strict NVFP4 golden replay and the remaining non-golden GPU validation separately:

```sh
env -u CUDNN_FRONTEND_DISABLE_PDL -u CUDNN_DETERMINISM_RECORD \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 SM120_BIT_EXACTNESS_STRICT=1 \
  CUDNN_DETERMINISM_GOLDENS="$PWD/gemm/batch_invariant/goldens" \
  python -m pytest -m "L0 and not cpu_only_test" -q -rs \
  gemm/batch_invariant/test_quantized_matmul.py -k 'golden and nvfp4'
env -u CUDNN_FRONTEND_DISABLE_PDL -u CUDNN_DETERMINISM_RECORD -u CUDNN_DETERMINISM_GOLDENS -u SM120_BIT_EXACTNESS_STRICT \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python -m pytest -m "L0 and not cpu_only_test" -q -rs \
  gemm/batch_invariant/ -k 'not golden and not pipeline_refill'
```

Warm stress is a separate gate; the current 93,184 B SMEM production schedule occupies 1 CTA per SM and cannot satisfy the `> 2` blocks/SM warm-stress geometry (it skips in ordinary mode and fails in strict mode, and remains an explicit unverified gap). Require an explicit no-skip result for required SM120 cases and investigate every skip; a skipped required GPU case is unverified, not a pass.

When re-running on a new runtime or GPU, record the exact command, GPU/runtime versions, pass/fail/skip counts and reasons, independent-reference results, and golden hashes in `test/python/determinism_goldens/README.md`.
