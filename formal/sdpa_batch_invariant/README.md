# The batch-invariant SDPA forward classes (SM90; SM100 / SM103), in Lean

`SdpaBI/Attention.lean` models the per-row dataflow of two classes: `sm90Class`, which `sdpa_fwd_sm90_bi` computes
(`python/cudnn/sdpa/fwd/kernels/sm90/f16_three_wg/kernel.py` under `batch_invariant`), and `sm100Class`, which
`sdpa_fwd_sm100_bi` computes (`kernels/sm100/d128_f16_single_q/kernel.py` under `BI`: ascending walk, 128-key tiles in
512-key chunks, the lazy max in scaled units), with `sm100D256Class` its D256 form over 2048-key chunks (the swap-AB and
lookahead placements), and `sm100ThClass` its per-(token, KV head) scale form over FP8 K/V (each score times its key's K
scale before the maximum, each PV operand its probability times the key's V scale before the cast). It proves that a row's term depends
only on its position, window or key count, and its own row: batch invariance, permutation and sub-batch invariance,
prefill == chunked prefill == decode (output, Stats, sinks), placement invariance over the plan's knobs, and the split
placement's equality with the fused fold. `SdpaBI/Butterfly.lean` shows the quad butterfly computes the class's row-sum
tree up to the commutativity of `add`. The split placement's workspace slot stores the chunk's `mul(M, c)` instead of `M`
(`kernels/sm90/f16_three_wg/bi_fixup.py`): the fixup's merge then reads `mul(m, c)` and `-mul(max, c)` where the model has
`mul(m, c)` and `mul(max, nc)`, the same values under round-to-nearest for `c > 0`; the GPU tests check those bits. The model is adapted from FlashInfer's `BIKernels/Attention.lean`; what it does not
model (instruction semantics, plumbing, null steps) is checked bit for bit by
`test/python/sdpa/frost/test_sdpa_fwd_bi.py`.

Check (Lean 4.15.0, no Mathlib; `lean-toolchain` pins it):

```bash
cd formal/sdpa_batch_invariant
lake build && lake exe axioms
```

`.github/workflows/lean.yml` runs the same commands on every change under `formal/`.
