# Vendored CuTe DSL MLA decode

Engines `sdpa_fwd_sm100_mla_decode` (BF16/FP16) and `sdpa_fwd_sm100_mla_decode_fp8` serve absorbed-MLA decode
(D576/V512, one latent KV head, paged, S_q <= 16) on SM100/SM103 with these kernels.

## Source

FlashInfer `flashinfer/cute_dsl/attention/monolithic/`, last changed at
`b4af846126d25a846b672ef631a2c56935a32f15`. The kernels themselves derive from the CUTLASS example
`examples/python/CuTeDSL/blackwell/mla/`.

| File here | Upstream file | State |
|---|---|---|
| `mla_decode_fp16.py` | same name | byte-identical |
| `mla_helpers.py` | same name | byte-identical |
| `mla_decode_fp8.py` | same name | FE edits (b), (c); license header |
| `mla_reducer.py` | same name | FE edit (c); license header |

FlashInfer's launcher (`monolithic/mla_decode.py`, Apache-2.0) is not copied. `host.py` and `contract.py` are the FE
side: graph binding, plan-time compile, the split rule, and the domain.

## FE edits

Each edit is marked `# FE edit (x)` in the vendored files. The device code of the edits lives in `fe_edits.py`.

- **(a) V from its own tensor: not made.** The kernel reads V as the latent prefix of K, through the K block table.
  `contract.mismatch` requires the graph's V to have K's strides and its block table to have K's table strides.
  `host.execute_resolved` requires the same storage at execute, so a non-MLA D576/V512 graph never reaches this body.
- **(b) Device-resident FP8 scales.** The FP8 graph's `descale_q/k/v` and `scale_o` are device tensors.
  - New trailing optional arguments `fe_descale_q/k/v` and `fe_scale_o` on `__call__` and `split_kv_kernel`.
  - The kernel folds them into `softmax_scale_log2` (x `descale_q * descale_k`) and `output_scale` (x `descale_v * scale_o`) at entry.
  - P is still quantized unscaled, so `descale_s` / `scale_s` are not read; the FROST FP8 bodies do the same.
- **(c) Amax_O.** A new trailing optional argument `fe_amax_o` holds max |O| before `scale_o`, over valid rows.
  - Unsplit: the attention epilogue merges into it. The host clears it before the launch.
  - Split: block (0, 0, 0) of the attention kernel clears it, and the reducer merges into it.
  - Compiled in only when the graph's Amax_O is a real output.
- **(d) Q / O strides: not made.** The contract admits Q stored `[B, S_q, H, D]` (token stride = H x head stride) and
  compact O `[B, S_q, H, 512]`, the layouts the kernel flattens. Other layouts are declined.

## What the FE path uses

- Fixed-Q, non-persistent, `is_var_seq=True`.
- Not used: variable Q (`cum_seq_lens_q`), DCP and the persistent scheduler. Their branches stay in the files, so the
  vendored code stays byte-diffable; they are compiled out by the static flags the host passes.
- Split count per plan (`contract.choose_split`, upstream's occupancy rule with the 48 cap). Explicit `SPLIT_KV` knobs
  are honored in [1, 48].
- LSE is always written by the kernel; the host places it in the caller's workspace.
- No PDL.

## Repository checks

- The vendored `mla_*.py` files are excluded from pre-commit (black, SPDX, `python-source-invariants`). The edits stay
  diffable against upstream.
- Rule 6's cuDNN symbol prefix is applied to their three kernels from `host._attribute_kernels`, not in the files.

## Re-sync

```
diff <flashinfer>/flashinfer/cute_dsl/attention/monolithic/<file> <this dir>/<file>
```

The only differences should be the `# FE edit` blocks and the license headers of the two edited files. Carry new upstream
versions over whole, then re-apply the blocks.

## Not supported

- Negative `descale_q * descale_k`: the folded scale flips the softmax order. The FROST FP8 bodies negate the QK MMA
  instead (#1435). The value is device-resident, so it cannot be declined at plan time.
- Sinks, windows, bias, Stats output, ragged Q, MXFP8.
