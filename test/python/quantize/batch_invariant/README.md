# Batch-invariant quantization tests

Run from `test/python` on SM100, SM103 or SM107. Install FlashInfer with its batch-invariant quantizers to include the
parity cases; without it those cases skip.

```sh
CUDNN_DETERMINISM_GOLDENS="$PWD/quantize/batch_invariant/goldens" \
    python -m pytest -n0 -q -rs -m L0 quantize/batch_invariant/
```

[`test_mx_quantize.py`](test_mx_quantize.py) covers `mxfp8_quantize_forward` and `mxfp4_quantize_forward`, and
[`test_nvfp4_quantize.py`](test_nvfp4_quantize.py) covers `nvfp4_quantize_forward` per tensor and per token across both
the standard NVFP4 recipe and the exact 4over6 MAE/MSE recipes (`e4m3_max` 448 and 256), including global scale forms,
cross-stream cached device constants, CUDA Graph replay, the per-token scale vector and the per-tensor scale input. Both share the cases below:

- rows are independent of the batch (replay with concurrent GPU work, reorder and duplicate, a single row, changed neighbours) for each input dtype and scale layout;
- codes and scale bytes against an independent torch implementation of the recipe ([`quant_reference.py`](quant_reference.py));
- boundary inputs (zero and signed-zero blocks, subnormal and near-max values, rounding midpoints, a wide exponent range, outliers, and inf and NaN blocks where no independent reference exists) through the same row-independence, reference and FlashInfer checks;
- byte equality with FlashInfer's `batch_invariant=True` quantizers;
- the current stream, strided and misaligned inputs, K padding, empty batches, leading dimensions and rejected inputs;
- small [goldens](goldens/) grouped by the runtime hash. Each JSON file records its GPU and software versions.

[`test_quantize_contract.py`](test_quantize_contract.py) checks what the three functions share: named (`TupleDict`) results,
inputs strided along the last dimension, the CuTe DSL gate before any compilation, and the compile target of the input's device.

[`test_quant_lean.py`](test_quant_lean.py) couples the quantizers to their Lean model in
[`lean/`](lean/) (`Quant.lean` for
NVFP4, `MXQuant.lean` for MXFP8 and MXFP4). It needs no GPU. The L0 case checks that the committed `QuantCases.lean` is
byte for byte what `lean_cases.py` generates from the Python specs and the reduction engine; after changing a spec, a
schedule or the engine, regenerate it with `python quantize/batch_invariant/lean_cases.py` from `test/python`. The Lean project and the generator are
test assets and are not part of the Python package. The L1 case needs the
Lean toolchain pinned in `lean-toolchain` (`elan`, `lake`) and skips without it: `lake build` checks the proofs and the
generated cases, `lake exe axioms` checks that no theorem uses `sorry` or an axiom outside Lean's standard three (plus
the 24 named `native_decide` 4over6 error-term list theorems in `Axioms.lean`), and
`lake exe quantconformance` prints the Lean model's terms, which the test compares with the Python S-expressions.
