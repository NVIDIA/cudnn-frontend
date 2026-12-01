# The SM90 batch-invariant SDPA forward class, in Lean

`SdpaBI/Attention.lean` models the per-row dataflow of the class that `sdpa_fwd_sm90_bi` computes
(`python/cudnn/sdpa/fwd/kernels/sm90/f16_three_wg/kernel.py` under `batch_invariant`) and proves that a row's term depends
only on its position, window or key count, and its own row: batch invariance, permutation and sub-batch invariance,
prefill == chunked prefill == decode (output, Stats, sinks), placement invariance over the plan's knobs, and the split
placement's equality with the fused fold. `SdpaBI/Butterfly.lean` shows the quad butterfly computes the class's row-sum
tree up to the commutativity of `add`. The model is adapted from FlashInfer's `BIKernels/Attention.lean`; what it does not
model (instruction semantics, plumbing, null steps) is checked bit for bit by
`test/python/sdpa/frost/test_sdpa_fwd_bi_sm90.py`.

Check (Lean 4.15.0, no Mathlib; `lean-toolchain` pins it):

```bash
cd formal/sdpa_batch_invariant
lake build && lake exe axioms
```

A GitHub Actions job running the same commands on every change under `formal/` is proposed separately.
