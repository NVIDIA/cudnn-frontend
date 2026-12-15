# Vendoring record: cutedsl_megamoe

This file records provenance and synchronization state for the CuTeDSL
MegaMoE source snapshot. Runtime behavior and integration details are
documented in the parent backend `README.md`.

## Upstream

- **Project**: `cutedsl_megamoe` (NVIDIA-internal repository; URL omitted).
- **Source tree**: `sources` at the repository root (formerly
  `next/sources`).
- **Current synchronized commit**:
  `6bf2dabb55c7b5c4add1266212e5898e17701cfe`, based on
  `08f5a3f52d3b0ef4fc67ba769748e3869ba8a804` with the Rubin shared-forward
  dependencies selected from `7b22acc9e36060eb6bc25ad170fbaf8a5b577dda`.
- **Discrete-weight implementation ancestor**:
  `7cc8d2eb2fb2fc9643ccd6244d6c810ed9f4341b`.
- **Last synced**: 2026-12-09.
- **Runtime qualification**: Rubin SM107 BF16-combine shared forward passed
  the private and public EP4 ABI cases and the direct-NVLink EP32 public case
  with `nvidia-cutlass-dsl[cu13]==4.8.1`. The EP32 case used the default eight
  token-back warps. See `test/python/moe_ep/test_moe_ep_shared_expert_abi.py`.
- **Vendored subset**: the exact export closure produced for
  `RubinTrainingFwdGluMegaMoE`, `RubinTrainingBwdDgluMegaMoE`,
  `RubinTrainingWgrad`, `RubinTrainingCombineWgrad`, `BlackwellTrainingFwdGluMegaMoE`, and
  `BlackwellTrainingBwdDgluMegaMoE`, and `RubinTrainingSharedExpertFwd`,
  including the materialized source copy
  `kernel_src/rubin/custom_mix_cga_helpers.py` (from
  `kernel_src/blackwell/custom_mix_cga_helpers.py`).
- **Raw exported source files**: 78 (plus 22 generated package markers).
- **Expected vendored Python files**: 100 after the local overlay.
- **Expected vendored Python tree SHA256**:
  `b8f69274a84b59c47bb1513a1f529ea34b32df8ede9c425649496d9ee481a045`.
  This uses the same relative-path-and-content algorithm as
  `_megamoe_backend.mxfp8._fingerprint.source_tree_sha256`.

The export command, run from the upstream repository root, is:

```bash
python export_src.py \
  --kernels RubinTrainingFwdGluMegaMoE RubinTrainingBwdDgluMegaMoE \
    RubinTrainingWgrad RubinTrainingCombineWgrad \
    BlackwellTrainingFwdGluMegaMoE BlackwellTrainingBwdDgluMegaMoE RubinTrainingSharedExpertFwd \
  --dst_dir <empty-directory>
```

The WGrad closure adds `helpers/cute_py_helpers.py`,
`kernel_src/schedulers/wgrad_mapping.py`,
`kernel_src/schedulers/wgrad_scheduler.py`, and the four
`kernel_src/rubin/training/traditional/wgrad/block_scaled_moe_wgrad_*.py`
modules.

The six Combine–WGrad modules remain byte-identical to the parent snapshot.
The shared-forward entry and its CTA-Sp dependencies serve the opt-in BF16
shared-forward path. Ordinary Rubin forward continues to select the baseline
deterministic communication implementation.

The forward closure also includes `helpers/training_fwd_batch_invariant.py`.
Upstream's `batch_invariant` and `is_inference` constructor options retain
their default `False` values in MoeEP. They are not new MoeEP public options;
the existing forward and training configurations keep selecting their
established arithmetic and auxiliary outputs. The routing-capacity checks
now validate the rank and top-k fields as well as the token field.

The closure also contains modules that MoeEP never executes; they are
vendored because the exporter follows their imports:

- `communication/nvlink_domain/adaptive_route.py` and
  `helpers/expert_operands.py` are imported at module level by
  `communication/nvlink_domain/token_comm.py`. The deterministic
  communication component used by MoeEP rejects adaptive routes, and the
  operand checks run only for narrow-token inference, which MoeEP does not
  use.
- `communication/nvlink_domain/combine_push/` is imported lazily by the
  backward dGLU kernel only when `token_back_mode=None`. MoeEP uses
  `"epi_warps"` by default and also exposes `"standalone_warps"` for the
  Rubin baseline and rolling backward profiles. The standalone path returns
  gradients within the backward kernel.
- `communication/nvlink_domain/cta_split.py` is shared by the token
  communication components. MoeEP keeps its existing fused CTA placement and
  routing defaults.

Upstream commit `8e854936` moved token-back write completion into
`TokenCommDeterministic.token_back`. Its issuing lanes drain pending peer
writes before the enclosing CTA reaches its tail barrier. The downstream
waits in Rubin forward, Rubin backward and Blackwell forward were removed.
Blackwell backward retains the waits already present in its upstream caller.

## Policy

- Vendored Python source bodies track the corresponding upstream paths at the
  synchronized commit.
- Repository-required copyright and BSD-3-Clause SPDX headers may be added
  where the upstream snapshot did not carry them.
- Local kernel fixes should go upstream first and then be synchronized here.
  Any unavoidable local code difference must be listed below.
- Comments, docstrings and error-message text may be worded differently from
  upstream, for example to keep them self-contained. Such wording-only
  differences are not listed below.
- Temporary exception: the MoeEP `data_token_capacity` and row-major
  column-requantization overlays are carried in the Rubin and Blackwell
  kernel copies. Remove the corresponding overlays and this exception once
  upstream provides equivalent options.
- The three PR #3277 correctness fixes below are carried locally until
  equivalent upstream fixes are synchronized.

The synchronized Python sources use BSD-3-Clause SPDX identifiers.
`LICENSE.Apache-2.0` is retained as historical snapshot metadata.

## Local differences from upstream

- The root `cutedsl_src/__init__.py` is a package marker rather than the
  exporter's eager kernel re-export. The integration imports concrete kernel
  implementation modules; an eager re-export would import every kernel
  whenever any vendored module is imported. Removal: when the exporter emits
  a plain package marker.
- The Rubin and Blackwell forward MegaMoE column-requantization outputs keep
  MoeEP's established row-major WGrad operand ABI with fake stride `(1, 0)`,
  `dst_k_major=False`, and row-major fixed-matrix validation. This preserves `fc1_a` as
  `(pool_rows, hidden)` with stride `(hidden, 1)`, which both the vendored
  WGrad kernel and the FE grouped WGrad consume. Upstream's K-major output
  serves its own consumers, and converting it on the FE side would add a
  layout-copy kernel, so this stays local. Removal: when MoeEP's WGrad
  operands move to the upstream layout, or upstream offers a row-major
  option.
- The Blackwell forward MegaMoE kernel does not pass
  `previous_expert_token_sizes` to the column requantizer. The clearing path
  supports only K-major output, and MoeEP leaves the row-major capacity tail
  unspecified. The previous-size snapshot region is still allocated and
  maintained. Remove this overlay when upstream supports row-major clearing
  or MoeEP adopts the upstream K-major layout.
- MoeEP supplies a `data_token_capacity` physical-row count independently from
  the logical `max_recv_size_per_rank` route limit. The deterministic router
  and Rubin forward take it from the integration snapshot. The older Rubin
  backward and Blackwell forward/backward classes retain their local descriptor
  and forwarding changes. The router defaults the physical extent to the
  padded logical capacity and rejects smaller physical extents.
- `communication/nvlink_domain/combine_push/` and
  `kernel_src/rubin/training/mega/combine_wgrad/kernel.py` validate the shared
  packed `src_pool` contract before either launch. The byte copies require
  rank-2 byte tensors (Uint8 or Int8) with row width `row_bytes` and strides
  `(row_bytes, 1)`.
  Remove the overlay when both upstream launchers enforce the same layout
  or account for the source strides.
  [PR #3277 review](https://github.com/NVIDIA/cudnn-frontend/pull/3277#discussion_r4833904973)
- `communication/nvlink_domain/token_comm.py` rejects ring configurations
  that hold FC2 output and gate all combine warps on a positive dispatch
  completion count. Dispatch can need a token-back retirement before any
  dispatch warp finishes. Remove the overlay when upstream rejects this
  configuration or can retire ring slots before the gate opens.
  [PR #3277 review](https://github.com/NVIDIA/cudnn-frontend/pull/3277#discussion_r4833905051)
- `helpers/utils.py` sizes block-padded receive pools for all top-k route
  entries, including repeated expert IDs. Remove the overlay when upstream
  sizing covers repeated IDs or its callers enforce unique IDs per token.
  [PR #3277 review](https://github.com/NVIDIA/cudnn-frontend/pull/3277#discussion_r4833905081)
- The Rubin shared-forward entry passes up to 32 typed `Int64` peer offsets
  individually through the CuTeDSL TVM FFI for the EP32 evaluation. At each
  EP size the mapper uses the applicable prefix of that fixed signature.
  Remove the overlay when the upstream entry exposes these offsets.
- Repository-required copyright and BSD-3-Clause SPDX headers are added to
  generated empty package markers, `communication/nvlink_domain/cta_split.py`,
  `communication/nvlink_domain/token_comm_cta_mainloop.py`, and the Blackwell
  `kernel_src/blackwell/training/mega/bwd_dglu/dgrad_config.py`.

No other vendored Python code differences are expected.

The group-consistent overflow policy, previously a local difference, is
upstream as of this snapshot: every rank derives the same group-wide overflow
bit from the replicated pre-truncation destination totals, while only the
overflowing destination truncates its local expert sizes. The export closure
no longer reaches Blackwell swap-AB extension types, so the former `Any`
annotation overlay is no longer needed. `kernel_src/blackwell` holds only the
Blackwell training MegaMoE closure.

## Synchronization procedure

1. Export the seven kernels listed above at the target upstream commit into an
   empty directory.
2. Reapply the local differences that still meet the criteria above to the
   affected files, and carry over the wording-only changes to comments,
   docstrings and error messages from the previously vendored tree.
3. Diff the vendored tree against the export. Verify
   both architectures' physical token capacity and row-major forward
   outputs, including the Blackwell clearing behavior documented above.
   Verify that training token-back write completion comes from the current
   upstream communication component.
4. Run `test_vendored_mega_kernels_keep_data_token_capacity_overlay` in
   `test/python/moe_ep/test_moe_ep_forward.py` and the layout, ring progress
   and pool capacity checks in
   `test/python/moe_ep/test_megamoe_vendor_contracts.py`. Update those checks
   if an upstream fix changes the supported contract.
5. Update the upstream commit, file counts and tree SHA256 in this file.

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
- `_megamoe_backend/mxfp8/_compile.py`: Rubin and Blackwell MXFP8 forward
  preparation and compilation.
- `_megamoe_backend/mxfp8/_backward_compile.py`: Rubin and Blackwell MXFP8
  backward dGLU preparation and compilation.
- `_megamoe_backend/_comm.py`: symmetric-buffer peer mapping.
- `_megamoe_backend/mxfp8/_training_stage_kernel.py`: MXFP8 staging constants
  and PTX conversion helpers.
- `_megamoe_backend/mxfp8/_wgrad_compile.py`: Rubin MXFP8 WGrad preparation,
  compilation, and launch.
- `_megamoe_backend/mxfp8/_fingerprint.py` and `_training_resources.py`:
  vendored source-tree fingerprint.
