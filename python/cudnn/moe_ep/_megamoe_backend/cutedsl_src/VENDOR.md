# Vendoring record: cutedsl_megamoe

This file records provenance and synchronization state for the CuTeDSL
MegaMoE source snapshot. Runtime behavior and integration details are
documented in the parent backend `README.md`.

## Upstream

- **Project**: `cutedsl_megamoe` (NVIDIA-internal repository; URL omitted).
- **Source tree**: `sources` at the repository root (formerly
  `next/sources`).
- **Current synchronized commit**:
  `f2403f61ed2ebaa7edb154408f4298d7a2ccb6e7`.
  This is the official upstream `main` baseline. Select a commit on the
  first-parent history of upstream `main` for each synchronization.
- **Discrete-weight implementation ancestor**:
  `7cc8d2eb2fb2fc9643ccd6244d6c810ed9f4341b`.
- **Last synced**: 2026-12-21.
- **Vendored subset**: the export closure after the pre-export changes below for
  `RubinTrainingFwdGluMegaMoE`, `RubinTrainingBwdDgluMegaMoE`,
  `RubinTrainingWgrad`, `RubinTrainingCombineWgrad`, `RubinTrainingSharedExpertFwd`,
  `BlackwellTrainingFwdGluMegaMoE`, and
  `BlackwellTrainingBwdDgluMegaMoE`, including the materialized source copy
  `kernel_src/rubin/custom_mix_cga_helpers.py` (from
  `kernel_src/blackwell/custom_mix_cga_helpers.py`). Adding the Blackwell
  kernels to the export leaves the Rubin and shared source bodies unchanged.
- **Raw exported source files**: 92 (plus 24 generated package markers).
- **Expected vendored Python files**: 116 after the local overlay.
- **Expected vendored Python tree SHA256**:
  `20b7cffb90c1c065b184e7be06b67d81aeef5f3a8ab4612bd5538b8407d4a114`.
  This uses the same relative-path-and-content algorithm as
  `_megamoe_backend.mxfp8._fingerprint.source_tree_sha256`.

## Changes required before export

The unmodified baseline exports five training kernels. It lacks named
Combine–WGrad and Shared Expert entries.
The [pre-export patch](../../../../../scripts/moe_ep/pre_export.patch)
contains the following changes relative to the baseline. It includes
`tests/test_training_export.py` for the host checks. These changes are
applied in the upstream source tree before computing the export closure.
Post-export differences are listed separately below.

- **Rubin Shared Expert forward.** Register `RubinTrainingSharedExpertFwd`
  in `export_src.py`. In `sources/kernel_src/rubin/training/mega/fwd_glu/`,
  add `shared_expert_entry.py` with a 32-offset TVM FFI signature, workspace
  checks and initialization of the BF16 landing area and local token count.
  In `glu_mxfp8_three_stage_kernel.py`, allow this entry to preserve that
  count instead of overwriting it with the fixed activation capacity.
  Other callers still use the activation extent. The export also brings in
  the upstream CTA-Sp kernel, CTA specialization and contiguous FC1 scheduler.
  Retire the adapter when main exports equivalent runtime count and output
  bindings. Check zero and uneven counts, overflow, saved layouts and replay
  in `test_moe_ep_shared_expert_abi.py`.

- **Rubin Combine–WGrad.** Register `RubinTrainingCombineWgrad` in
  `export_src.py`. Under `sources/kernel_src/rubin/training/mega/combine_wgrad/`,
  add `entry.py` for the TVM FFI signature, runtime token count, rank and
  eight peer offsets. Use the shared `combine_reduce.CombineBuffers`.
  The entry builds the AOT signature and reports resource requirements.
  In `kernel.py` and `wgrad_role.py`, validate two external WGrad problem
  descriptors before constructing the scheduler. Reuse the pair across
  preferred and fallback clusters. The structured constructor retains
  K-major dW1 A. FE supplies MN-major dW1 A for token-major activations.
  FE cannot register the missing export or change the fixed internal
  operand layout at launch. Retire these changes when the main export
  provides equivalent behavior. Check descriptor rejection, both layouts,
  resource sizes, the runtime ABI and fused EP1–8 paths.

The former SM dispatch patch was removed. Upstream now uses the CUDA driver
without importing torch. It queries the calling thread's current device,
tries the first visible device if the context query fails, and returns one
locality domain if the device or attribute is unavailable. The previous
patch returned one immediately without a context. MoeEP defaults to warp dispatch. The opt-in Rubin SM path queries the
locality domain during preparation on the selected device.

### Reproduce the raw export

From the FE repository root, use a complete local upstream clone with
`origin/main` refreshed from the upstream repository. Choose a new or
empty destination outside the vendored tree. With the CuTeDSL test
dependencies installed, run:

```bash
python scripts/moe_ep/export_kernels.py /path/to/cutedsl_megamoe /path/to/raw --test
```

The [helper](../../../../../scripts/moe_ep/export_kernels.py) verifies
first-parent membership, applies the patch in a temporary clone and
checks the resulting Git tree
`ddcb927686086bcf479ff855d8cacbb289415e76`. This tree ID is a check
on the patched files. Only the main baseline needs to be available.
The optional `--test` runs the host regression for the seven exported names,
K and MN layouts, and device queries with a current context, a visible
device only, or no device. The helper then runs
the following command in the patched checkout:

```bash
python export_src.py \
  --kernels RubinTrainingFwdGluMegaMoE RubinTrainingBwdDgluMegaMoE \
    RubinTrainingWgrad RubinTrainingCombineWgrad RubinTrainingSharedExpertFwd \
    BlackwellTrainingFwdGluMegaMoE BlackwellTrainingBwdDgluMegaMoE \
  --dst_dir <empty-directory>
```

## Exported dependencies

The WGrad closure adds `helpers/cute_py_helpers.py`,
`kernel_src/schedulers/wgrad_mapping.py`,
`kernel_src/schedulers/wgrad_scheduler.py`, and the four
`kernel_src/rubin/training/traditional/wgrad/block_scaled_moe_wgrad_*.py`
modules.

The Combine–WGrad export includes four files under
`kernel_src/rubin/training/mega/combine_wgrad/` and uses the shared
`communication/nvlink_domain/{combine_reduce,combine_smem_plan}.py`.
The closure also includes SM-specialized dispatch and Blackwell combine
configuration. MoeEP additionally selects SM dispatch on Rubin for the explicit
sm_specialized backward preset. Blackwell keeps in-dgrad combine.

All four MegaMoE entry points use upstream physical receive capacity.
MoeEP passes only `data_token_capacity`. The router checks the actual
padded rows against the usable pool and retains the full raw route bound.

The forward closure includes `helpers/training_fwd_batch_invariant.py`,
`helpers/bi_arithmetic/`, `helpers/route_reset.py` and the Rubin fused
column requantizer. MoeEP keeps routing weights at FC1 and the standard
final reduction. Persistent reduction and deferred output remain disabled.
The Rubin training path uses the full routed pool and separate column
requantization. Its fused alternative and ring workspace are not enabled.
The polled top-k reducer now masks scores in dropped slots before multiplication.

MoeEP passes `MoeEpConfig.batch_invariant` to both forward kernels for
rollout and training. The default is `False`. The frontend configures the
auxiliary outputs separately for each role. The routing-capacity checks
validate the rank and top-k fields as well as the token field.

On Rubin, the baseline and rolling backward profiles use `"epi_warps"`
by default and also support `"standalone_warps"`. Both return gradients
within the backward kernel. With SM dispatch, ordinary backward launches
`CombinePush` from `communication/nvlink_domain/combine_push/` and
`TopkReduce` from `helpers/topk_reduce.py` separately. Fused backward uses
the Combine–WGrad entry. Neither SM path requires an additional export patch.

The token communication components share
`communication/nvlink_domain/cta_split.py`. MoeEP keeps its existing fused
CTA placement and routing defaults.

The exporter also follows the module-level imports of
`communication/nvlink_domain/adaptive_route.py` and
`helpers/expert_operands.py` in `communication/nvlink_domain/token_comm.py`.
MoeEP's deterministic communication component rejects adaptive routes, and
the operand checks run only for narrow-token inference, which MoeEP does
not use.

Upstream commit `8e854936` moved token-back write completion into
`TokenCommDeterministic.token_back`. Its issuing lanes drain pending peer
writes before the enclosing CTA reaches its tail barrier. The downstream
waits in Rubin forward, Rubin backward and Blackwell forward were removed.
Blackwell backward retains the waits already present in its upstream caller.

## Policy

- Vendored Python source bodies track the raw export from the recorded
  main baseline plus the documented pre-export changes.
- Repository-required copyright and BSD-3-Clause SPDX headers may be added
  where the upstream snapshot did not carry them.
- Local kernel fixes should go upstream first and then be synchronized here.
  Any unavoidable local code difference must be listed below.
- Comments, docstrings and error-message text may be worded differently from
  upstream, for example to keep them self-contained. Such wording-only
  differences are not listed below.
- Temporary exception: the MoeEP row-major
  column-requantization overlays are carried in the Rubin and Blackwell
  kernel copies. Remove the corresponding overlays and this exception once
  upstream provides equivalent options.
- The three PR #3277 correctness fixes below are carried locally until
  equivalent upstream fixes are synchronized.

Keep the upstream copyright and license notices. Seven FlashInfer arithmetic
modules under `helpers/bi_arithmetic/` carry Apache-2.0 notices. The NVIDIA
quantized combine helper in the same directory carries BSD-3-Clause.
See [LICENSE.Apache-2.0](LICENSE.Apache-2.0) and entry 12 in
[THIRD_PARTY_LICENSES.txt](../../../../../THIRD_PARTY_LICENSES.txt).

## Local differences from upstream

- The root `cutedsl_src/__init__.py` is a package marker rather than the
  exporter's eager kernel re-export. The integration imports concrete kernel
  implementation modules; an eager re-export would import every kernel
  whenever any vendored module is imported. Removal: when the exporter emits
  a plain package marker.
- The Rubin and Blackwell forward MegaMoE column-requantization outputs keep
  MoeEP's established row-major WGrad operand ABI with fake stride `(1, 0)`,
  `dst_k_major=False`, and row-major fixed-matrix validation. Both the
  vendored and grouped WGrad paths consume `fc1_a` with shape
  `(pool_rows, hidden)` and stride `(hidden, 1)`. Each token occupies one
  contiguous row, so callers can stash and restore consecutive token rows
  as a single contiguous range per page. Writing this layout directly
  avoids a separate layout conversion from the upstream K-major output.
  Remove this overlay when upstream provides equivalent row-major output
  or after validating a layout migration with WGrad consumers and paged
  activation storage and restoration.
- The Blackwell forward MegaMoE kernel does not pass
  `previous_expert_token_sizes` to the column requantizer. The clearing path
  supports only K-major output, and MoeEP leaves the row-major capacity tail
  unspecified. The previous-size snapshot region is still allocated and
  maintained. Remove this overlay when upstream supports row-major clearing
  or MoeEP adopts the upstream K-major layout.
- `communication/nvlink_domain/combine_push/` and
  `kernel_src/rubin/training/mega/combine_wgrad/kernel.py` validate the shared
  packed `src_pool` contract before either launch. The byte copies require
  rank-2 byte tensors (Uint8 or Int8) with row width `row_bytes` and strides
  `(row_bytes, 1)`.
  Remove the overlay when both upstream launchers enforce the same layout
  or account for the source strides.
  Covered by [`test_combine_push_requires_packed_byte_rows`](../../../../../test/python/moe_ep/test_megamoe_vendor_contracts.py).
  [PR #3277 review](https://github.com/NVIDIA/cudnn-frontend/pull/3277#discussion_r4833904973)
- `communication/nvlink_domain/token_comm.py` rejects ring configurations
  that hold FC2 output and gate all combine warps on a positive dispatch
  completion count. Dispatch can need a token-back retirement before any
  dispatch warp finishes. Remove the overlay when upstream rejects this
  configuration or can retire ring slots before the gate opens.
  Covered by [`test_token_comm_ring_requires_an_ungated_retirement_path`](../../../../../test/python/moe_ep/test_megamoe_vendor_contracts.py).
  [PR #3277 review](https://github.com/NVIDIA/cudnn-frontend/pull/3277#discussion_r4833905051)
- `helpers/utils.py` sizes block-padded receive pools for all top-k route
  entries, including repeated expert IDs. Remove the overlay when upstream
  sizing covers repeated IDs or its callers enforce unique IDs per token.
  Covered by [`test_padded_route_pool_counts_repeated_experts`](../../../../../test/python/moe_ep/test_megamoe_vendor_contracts.py).
  [PR #3277 review](https://github.com/NVIDIA/cudnn-frontend/pull/3277#discussion_r4833905081)
- Repository-required copyright and BSD-3-Clause SPDX headers are added to
  generated empty package markers, `communication/nvlink_domain/cta_split.py`
  and the Blackwell `kernel_src/blackwell/training/mega/bwd_dglu/dgrad_config.py`.

No other vendored Python code differences are expected.

The group-consistent overflow policy, previously a local difference, is
upstream as of this snapshot: every rank derives the same group-wide overflow
bit from the replicated pre-truncation destination totals, while only the
overflowing destination truncates its local expert sizes. The export closure
no longer reaches Blackwell swap-AB extension types, so the former `Any`
annotation overlay is no longer needed. `kernel_src/blackwell` holds only the
Blackwell training MegaMoE closure.

## Synchronization procedure

1. Verify the new main baseline and review each pre-export change for
   upstream equivalents. Update the patch, `BASELINE` and `PATCHED_TREE`
   together. Reproduce the raw export in an empty directory and compare
   its paths and contents with the previous snapshot.
2. Reapply the local differences that still meet the criteria above to the
   affected files, and carry over the wording-only changes to comments,
   docstrings and error messages from the previously vendored tree.
3. Diff the vendored tree against the export. Verify
   both architectures' physical token capacity and row-major forward
   outputs, including the Blackwell clearing behavior documented above.
   Verify that training token-back write completion comes from the current
   upstream communication component.
4. Run `test_vendored_mega_kernels_accept_physical_capacity` in
   `test/python/moe_ep/test_moe_ep_forward.py` and the layout, ring progress
   and pool capacity checks in
   `test/python/moe_ep/test_megamoe_vendor_contracts.py`. Update those checks
   if an upstream fix changes the supported contract.
5. Update the main SHA, patch description, patched tree ID, synchronization
   date, consumers, file counts and final Python tree SHA256 in this file.
   Record any upstream verification that remains outstanding.

Public `nvidia-cutlass-dsl` 4.8.0 and 4.8.1 do not provide
`PipelineUmmaAsync.create(defer_init=...)`. Upstream's forward fused FC1/FC2
kernel feature-detects that keyword at import: without it, the kernel keeps
the per-create mbarrier initialization that mixed-CGA launches already use
instead of the folded initialization. No local overlay is needed for this.

The Rubin WGrad kernel builds its TMA descriptor overrides through
`helpers/dsl_helpers.py` (`make_override_tma_atom`, `make_tma_residue_tensor`)
from the DSL's override copy ops and traits and its residue-tensor MLIR op.
Public `nvidia-cutlass-dsl` 4.8.0 and 4.8.1 provide all of them, so WGrad
compiles and runs on the public wheels.
`_cutedsl.rubin_wgrad_cutedsl_error` probes these capabilities before the WGrad
module is imported.

## Integration boundary

Public API validation, symmetric-workspace ownership, overflow reporting,
input and weight staging, CUDA Graph handling, dprob materialization, and
grouped-WGrad layout conversion live in the parent `_megamoe_backend`
package.

Discrete mode passes four caller-owned CUDA `int64[E_local]` pointer arrays
directly to the vendored forward/backward kernels. MoeEP owns neither the
per-expert buffers nor the pointer tables.

The vendored routing metadata record stores the source token index in 16 bits,
so the communication component rejects `max_tokens_per_rank > 65536`. The
MegaMoE capability check declines such configurations before compilation.

For backward dispatch, the frontend resolves `input_dedup_mode` before
selecting the vendored kernel. DS3 requires rank deduplication. On Rubin,
baseline and rolling can also enable it explicitly, with a receive pool sized
for all routes and a required padded capacity below `2**22` rows.

The vendored Rubin sources require a CUTLASS DSL distribution that provides
`cutlass.utils.rubin_helpers`. The executable backend enforces
`nvidia-cutlass-dsl>=4.8.0` before importing these kernels.

## Consumers

- `_megamoe_backend/mxfp8/_arch.py`: per-architecture selection of the Rubin
  SM107 and Blackwell SM100 forward and backward kernel classes.
- `_megamoe_backend/mxfp8/_compile.py` prepares and compiles Rubin and
  Blackwell MXFP8 forward kernels. For shared forward, it constructs
  `RubinTrainingSharedExpertFwd` and reads its workspace layout.
- `_megamoe_backend/mxfp8/_shared_forward.py` validates the shared-forward
  configuration and binds tensors, peer offsets and the runtime token count.
  It calls `entry.aot_compile` on first use and reuses the compiled callable
  for subsequent launches.
- `_megamoe_backend/mxfp8/_backward_compile.py`: Rubin and Blackwell MXFP8
  backward dGLU preparation and compilation.
- `_megamoe_backend/_comm.py`: symmetric-buffer peer mapping.
- `_megamoe_backend/mxfp8/_training_stage_kernel.py`: MXFP8 staging constants
  and PTX conversion helpers.
- `_megamoe_backend/mxfp8/_wgrad_compile.py`: Rubin MXFP8 WGrad preparation,
  compilation, and launch.
- `_megamoe_backend/mxfp8/_standalone_combine.py`: separate Rubin CombinePush
  and TopkReduce launches for ordinary SM backward.
- `_megamoe_backend/mxfp8/_combine_wgrad_compile.py` prepares and launches
  the Rubin Combine–WGrad entry with MN-major dW1 A.
- `_megamoe_backend/mxfp8/_fingerprint.py` and `_training_resources.py`:
  vendored source-tree fingerprint.
