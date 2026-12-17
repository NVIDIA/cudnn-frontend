# The batch-invariant SDPA forward classes (SM90; SM100 / SM103), in Lean

`SdpaBI/Attention.lean` models the per-row dataflow of two classes: `sm90Class`, which `sdpa_fwd_sm90_bi` computes
(`python/cudnn/sdpa/fwd/kernels/sm90/f16_three_wg/kernel.py` under `batch_invariant`), and `sm100Class`, which
`sdpa_fwd_sm100_bi` computes (`kernels/sm100/d128_f16_single_q/kernel.py` under `BI`: ascending walk, 128-key tiles in
512-key chunks, the lazy max in scaled units), with `sm100D256Class` its D256 form, the same class (the swap-AB and
lookahead placements), and `sm100ThClass` its per-(token, KV head) scale form over FP8 K/V (each score times its key's K
scale before the maximum, each PV operand its probability times the key's V scale before the cast). It proves that a row's term depends
only on its position, window or key count, and its own row: batch invariance, permutation and sub-batch invariance,
prefill == chunked prefill == decode (output, Stats, sinks), placement invariance over the plan's knobs, and the split
placement's equality with the fused fold. `SdpaBI/Butterfly.lean` shows the quad butterfly computes the class's row-sum
tree up to the commutativity of `add`.

`SdpaBI/Placements.lean` proves that three SM100 / SM103 placements compute the class. The quadrant placement
(`sdpa_fwd_sm100_bi_quad`, D64 decode) and swap-AB decode (`sdpa_fwd_sm100_bi_swap`, D64 / D128 / D256) are proved
up to `TermEquiv`, for every column lane and every arrival order of swap-AB's `red.shared.max`. The lookahead CTA pair
(`sdpa_fwd_sm100_bi_lookahead`, D256) is proved equal to the class.
`TermEquiv` is equality up to:

- the commutativity of `add`;
- the commutativity and associativity of `fmax`;
- the `-inf` identity of `fmax`.

Swap-AB's theorem holds at any live column count (up to 16 query rows per unit), since each column reduces only its own
row's keys.

Here `fmax` is the maximum under the total order of non-NaN fp32 values with `-0 < +0`, which is what the ftz `FMNMX`
leaf reductions, `cute.arch.fmax` and `red.shared.max.s32` on order-preserving keys compute. Under ftz the `-inf`
identity needs normalized inputs: `FMNMX.FTZ` flushes a denormal operand to a signed zero, so `fmax(-inf, d)` is not
`d` for a denormal `d`. Each placement's output,
Stats and sink terms are equivalent to the class's, and so all the theorems above hold for every placement.

A row carries the keep bits of the SM100 class's per-row `key_mask` (`Row.keep`). A key is visible if it is in the row's range and kept, while the tiles and chunks walked
are those of the range (`walk_ignores_keep`). Every theorem above, the placement theorems included, quantifies over the keep bits, and a mask that keeps
the whole range stores the unmasked terms (`keep_all_terms`).

The paths below change no term of the model:

- Pages of 1, 2 or 4 keys (single-Q at D128, swap-AB) load the same keys at the same positions through a gather stage;
  like dense, ragged and paged K/V, they are the same rows.
- FP8 and NVFP4 K/V are widened exactly into the half K/V ring, so `score` and `pv` run over the widened K/V. The
  per-(token, KV head) scales are `sm100ThClass`. Low-bit K/V runs on the single-Q body only, fused or split.

Three steps are not modelled and are checked bit for bit by the GPU tests:

- The single-Q body and the quadrant combine their leaf maxima with `cute.math.max` without `ftz`. That is a compare and
  select, which returns its second operand on a tie, so the sign of a zero tile maximum can differ between the two
  partitions. The sign reaches only `ex2(±0) = 1` and an `add` with `lg2(l) > 0`.
- The lookahead pair's `cta_group::2` MMA rounds as `cta_group::1` does.
- The per-tensor `descale_v` of low-bit K/V: one `mul` of the normalized O before the epilogue's `add +0`, the same in
  the fused store and the split fixup.

The split placement's workspace slot stores the chunk's `mul(M, c)` instead of `M`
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
