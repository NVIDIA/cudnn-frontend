# Vendoring record: cutedsl_megamoe

This file records provenance and synchronization state for the CuTeDSL
MegaMoE source snapshot. Runtime behavior and integration details are
documented in the parent backend `README.md`.

## Upstream

The snapshot tracks `cutedsl_megamoe` at
`f2403f61ed2ebaa7edb154408f4298d7a2ccb6e7` (2026-12-18). The previous
snapshot was `08f5a3f52d3b0ef4fc67ba769748e3869ba8a804`.

From the upstream repository root, export to an empty directory.

```bash
python export_src.py \
  --kernels BatchInvariantMegaMoE RubinTrainingFwdGluMegaMoE \
    RubinTrainingBwdDgluMegaMoE RubinTrainingWgrad \
    BlackwellTrainingFwdGluMegaMoE BlackwellTrainingBwdDgluMegaMoE \
  --dst_dir <empty-directory>
```

The export contains 180 source files and 39 generated package files. It
includes the input quantizer, shared arithmetic, BF16 and MXFP8 training
forward, block-scaled standard and GenPhase inference, and the W4A16 and
W8A16 dependencies under `_deps/pre_unification`. The exporter resolves
both architectures' mixed cluster helpers to the Blackwell module and
materializes Rubin's `inference/local_mega/tma_gather.py` under
`inference/mega/`.

After retaining the six Combine–WGrad files below, the 225 vendored Python
files have SHA256
`a4c1becffe4faedd0ce55114eb395f666b661600398cfafd292be22b20e4115f`
using `_megamoe_backend.mxfp8._fingerprint.source_tree_sha256`.

## Local differences from upstream

Preserve source licenses and existing notices when synchronizing. Generated
package markers and new files without headers receive the repository's BSD
header. Some comments, docstrings and diagnostics are edited to be
self-contained. Keep functional changes upstream where possible.

- Keep the published mixed-cluster TMA helper from cuDNN Frontend
  [#2523](https://github.com/NVIDIA/cudnn-frontend/pull/2523) at
  `kernel_src/blackwell/custom_mix_cga_helpers.py`. The export resolves
  both architectures to that module.
- In the mixed-input dependencies, retain the public descriptor size
  used by `python/cudnn/gemm/cutedsl/grouped/moe_utils.py`. Omit the
  unused general grouped GEMM example and the upstream-only scheduler
  notes. The mixed-input kernels use the pointer and token utilities.
- Represent both symmetric buffer host arguments as named tuples of
  base address, peer offsets and rank. The offset tuple fixes the rank
  count at compile time. This avoids the CuTe DSL 4.9 dataclass conversion
  path when an older Quack converter is installed. Keep the constructor
  check for callers that pass an explicit rank count.
- Make the abstract kernel factory raise `NotImplementedError` if invoked
  directly. In the internode relay, remove unused gather locals, inline
  the unconditional work loop body and leave its initialization index unnamed.
- Keep the root `__init__.py` as a package marker. Eager imports of all
  exported kernels would pull architecture-specific dependencies into
  callers that only use the communication helpers.
- Retain `kernel_src/rubin/training/mega/combine_wgrad/` from the previous
  snapshot with its [#3277](https://github.com/NVIDIA/cudnn-frontend/pull/3277)
  layout checks. This upstream revision does not register
  `RubinTrainingCombineWgrad`. Replace the six files together when the
  export includes that entry again.
- Keep the standalone Blackwell and Rubin MXFP8 forward column requantizers'
  `col_quant_data` in row-major order for both WGrad consumers. Its shape is
  `(pool_rows, hidden)` with stride `(hidden, 1)`. Blackwell omits
  `previous_expert_token_sizes` because clearing requires K-major data and
  the unused tail is unspecified. The optional Rubin fused store keeps
  upstream's K-major layout. Remove these overrides when both consumers
  can use the same upstream layout.
- Reject `fuse_routed_col_quant=True` during batch-invariant MXFP8
  construction. The fused epilogue requires `use_stg_fc1=True` while this
  arithmetic fixes it to false. Remove this check when upstream enforces
  the same constraint or supports a compatible fused store.
- The router accepts upstream's physical `data_token_capacity` alone.
  For non-BI callers with an explicit logical limit below the raw route
  count, preserve MoeEp's independent logical overflow check and physical
  pool size. Require enough physical rows for the padded logical bound.
  Remove this exception if upstream supports simultaneous limits or MoeEp
  stops exposing the independent limit.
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
## Synchronization procedure

1. Export the six kernels listed above at the target upstream commit into an
   empty directory.
2. Review the export for release restrictions before copying it into
   the public tree. Exclude entire restricted sections and individual
   restricted lines, including documentation. For code needed by the
   kernel, use a verified public implementation and record its source.
   Reapply the local differences that still meet the criteria above to the
   affected files, and carry over the wording-only changes to comments,
   docstrings and error messages from the previously vendored tree.
3. Diff the vendored tree against the export. Verify
   both architectures' physical token capacity and row-major forward
   outputs, including the Blackwell clearing behavior documented above.
   Verify that training token-back write completion comes from the current
   upstream communication component.
4. Run `test_vendored_mega_kernels_support_data_token_capacity` in
   `test/python/moe_ep/test_moe_ep_forward.py` and the layout, ring progress
   and pool capacity checks in
   `test/python/moe_ep/test_megamoe_vendor_contracts.py`. Update those checks
   if an upstream fix changes the supported contract.
5. Run the BF16, inference and MoeEp batch-invariance tests on both GPU
   families. Check the default and opt-in backward paths, WGrad and
   Combine–WGrad. Rebuild all cached kernels after changing the snapshot.
6. Update the upstream commit, file counts and tree SHA256 in this file.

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

For managed MoeEp calls, public API validation, symmetric-workspace ownership, overflow reporting,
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

- `BatchInvariantMegaMoE` is an internal factory. The managed `MoeEp`
  backend selects it for batch-invariant forward, keeps the role internal
  and owns the native workspaces and peer mapping.
- `_megamoe_backend/_bi_forward.py` and `_bi_weights.py` prepare BF16,
  FP4 and mixed-format calls, including input quantization where needed.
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
