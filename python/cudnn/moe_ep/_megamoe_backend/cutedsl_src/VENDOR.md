# Vendoring record: cutedsl_megamoe

This file records provenance and synchronization state for the CuTeDSL
MegaMoE source snapshot. Runtime behavior and integration details are
documented in the parent backend `README.md`.

## Upstream

- **Project**: `cutedsl_megamoe` (NVIDIA-internal repository; URL omitted).
- **Source tree**: `sources` at the repository root (formerly
  `next/sources`).
- **Current synchronized commit**:
  `2ff66aa301486a6fc8f88123ab7552f78b851342`.
  This is the official upstream `main` baseline. Select a commit on the
  first-parent history of upstream `main` for each synchronization.
- **BF16 pointwise update**: apply the six-entry export delta from
  `909792797c82f8c09e0990253bf1db358ccd7f51` to its direct child
  `f77324213cccb2c69697743e4ae3e860d1638075` on upstream `main` after
  the eight-entry export. This preserves the baseline for the other kernels.
- **Discrete-weight implementation ancestor**:
  `7cc8d2eb2fb2fc9643ccd6244d6c810ed9f4341b`.
- **Last synced**: 2026-12-23.
- **Vendored subset**: the export closure after the pre-export changes below for
  `BatchInvariantMegaMoE`, `RubinTrainingFwdGluMegaMoE`, `RubinTrainingBwdDgluMegaMoE`,
  `RubinTrainingWgrad`, `RubinTrainingCombineWgrad`, `RubinTrainingSharedExpertFwd`,
  `BlackwellTrainingFwdGluMegaMoE`, and
  `BlackwellTrainingBwdDgluMegaMoE`, including the dependencies of the
  batch-invariant factory under `_deps/pre_unification/`. The exporter
  resolves the mixed-CGA helper under `kernel_src/blackwell/`. Rubin's two
  FC12 files and the traditional WGrad kernel and mainloop import it there.
- **Raw exported source files**: 196 plus 40 generated package markers.
- **Raw Python tree SHA256**:
  `473eb177ac41688d1464273bd65909920ddbcca3a1d23afba9f59ff8dce8a66a`.
- **Python tree after the BF16 pointwise update**: 238 files,
  `6a5b6aeb12a6c0e1c83a429785bcf208fe095f9ff31a5487e4adbcba9bfa008e`.
- **Expected vendored Python files**: 238 after the local overlay.
- **Expected vendored Python tree SHA256**:
  `548b004cb56d8955f2201d130440c4d8107cca4ad542e10a4df9ded38a73d5c4`.
  This uses the same relative-path-and-content algorithm as
  `_megamoe_backend.mxfp8._fingerprint.source_tree_sha256`.

## Changes required before export

The unmodified baseline exports six of the seven required training kernels.
Only the named Shared Expert entry is missing.
The [pre-export patch](../../../../../scripts/moe_ep/pre_export.patch)
contains the following changes relative to the baseline. It includes
`tests/test_training_export.py` for the host checks. These changes are
applied in the upstream source tree before computing the export closure.
Post-export differences are listed separately below.

- **Rubin Shared Expert forward.** Register `RubinTrainingSharedExpertFwd`
  in `export_src.py`. In `sources/kernel_src/rubin/training/mega/fwd_glu/`,
  add `shared_expert_entry.py` with a 32-offset TVM FFI signature, workspace
  checks and initialization of the BF16 landing area and local token count.
  The clear uses a 64-bit word index and bound. Its length follows the
  full token capacity, top-k and hidden size, even when few tokens are
  active or the receive pool is capped. Widen the block index before
  multiplication to avoid skipping the clear or writing outside the plane.
  In `glu_mxfp8_three_stage_kernel.py`, allow this entry to preserve that
  count instead of overwriting it with the fixed activation capacity.
  Other callers still use the activation extent. The export also brings in
  the upstream CTA-Sp kernel, CTA specialization and contiguous FC1 scheduler.
  Retire the adapter when main exports equivalent runtime count and output
  bindings. Check zero and uneven counts, overflow, saved layouts and replay
  in `test_moe_ep_shared_expert_abi.py`. Check the clear at and above
  2^31 words in `test_moe_ep_shared_expert_validation.py` before replacing
  the entry with its upstream equivalent.

### Retired adaptations

Upstream now registers `RubinTrainingCombineWgrad` directly. The local
`combine_wgrad/entry.py`, the dual external descriptors in `kernel.py`
and `wgrad_role.py`, and the extra registration have been removed.
Both upstream CombinePush and Combine–WGrad validate packed byte rows
through `combine_push/role.py`. Keep the
[packed-row regression](../../../../../test/python/moe_ep/test_megamoe_vendor_contracts.py)
and [binding tests](../../../../../test/python/moe_ep/test_moe_ep_combine_wgrad.py).
FE requests MN-major dW1 A, checks launch bounds and adapts the
dynamic dX extent and peer mapping outside the snapshot.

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
`0162c6a2115efa085478d1c8d779801159565f0a`. This tree ID is a check
on the patched files. The raw export requires only the main baseline.
The optional `--test` runs the host regression for the seven training names,
K and MN layouts, and device queries with a current context, a visible
device only, or no device. The helper then runs
the following command in the patched checkout:

```bash
python export_src.py \
  --kernels BatchInvariantMegaMoE RubinTrainingFwdGluMegaMoE RubinTrainingBwdDgluMegaMoE \
    RubinTrainingWgrad RubinTrainingCombineWgrad RubinTrainingSharedExpertFwd \
    BlackwellTrainingFwdGluMegaMoE BlackwellTrainingBwdDgluMegaMoE \
  --dst_dir <empty-directory>
```

### Reproduce the BF16 pointwise update and local overlay

The pointwise delta modifies nine files and adds two BSD-3-Clause helpers,
`helpers/bf16_pointwise.py` and `helpers/bi_arithmetic/bf16_pointwise.py`.
Nine of the eleven files match the pointwise export byte for byte. For
`communication/nvlink_domain/token_comm.py` and `helpers/topk_reduce.py`,
apply only the vector load and store alignment changes. Keep the other
behavior from the eight-entry snapshot, including the FE ring check.

From the FE repository root, set `UPSTREAM` to the same refreshed clone and
`RAW` to the raw export above, both as absolute paths. Use a private
temporary directory outside the FE checkout. The six common entries isolate
the upstream change without requiring the Shared Expert patch in either
pointwise checkout. Keep the intermediate sources and diff private.

```bash
set -euo pipefail
vendor=python/cudnn/moe_ep/_megamoe_backend/cutedsl_src
work=$(mktemp -d)
parent=909792797c82f8c09e0990253bf1db358ccd7f51
pointwise=f77324213cccb2c69697743e4ae3e860d1638075
git -C "$UPSTREAM" rev-list --first-parent origin/main | grep -Fx -- "$pointwise"
test "$(git -C "$UPSTREAM" rev-parse "$pointwise^1")" = "$parent"
export_pointwise_source() (
  mkdir "$work/$2-src"
  git -C "$UPSTREAM" archive "$1" | tar -xf - -C "$work/$2-src"
  cd "$work/$2-src"
  python export_src.py --kernels BatchInvariantMegaMoE \
    RubinTrainingFwdGluMegaMoE RubinTrainingBwdDgluMegaMoE RubinTrainingWgrad \
    BlackwellTrainingFwdGluMegaMoE BlackwellTrainingBwdDgluMegaMoE \
    --dst_dir "$work/$2"
)
export_pointwise_source "$parent" parent
export_pointwise_source "$pointwise" pointwise
(
  cd "$work"
  cp -R "$RAW" rebuilt
  git diff --no-index --binary parent pointwise > pointwise.diff || test "$?" -eq 1
  git -C rebuilt apply -p2 ../pointwise.diff
)
python - "$work" "$RAW" "$vendor" <<'PYTHON'
import runpy, sys
from pathlib import Path
work, raw, vendor = map(Path, sys.argv[1:])
digest = runpy.run_path(str(vendor.parent / "mxfp8/_fingerprint.py"))["source_tree_sha256"]
def files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*.py")}
record = (vendor / "VENDOR.md").read_text()
rebuilt = work / "rebuilt"
for root, count in ((raw, 236), (work / "parent", 226), (work / "pointwise", 228), (rebuilt, 238), (vendor, 238)):
    assert len(files(root)) == count and digest(root) in record, root
a, b = files(rebuilt), files(vendor)
assert a.keys() == b.keys()
for name in sorted(a):
    if a[name] != b[name]:
        print(name)
        (rebuilt / name).write_bytes(b[name])
assert files(rebuilt) == b
PYTHON
```

The six-entry Python tree digests are
`b0fff0318b27b00ef82a0b49a1242f186cabebf6c43b8c8e0e8065ea3c843ef2`
for the parent and
`0e4414341fb63d25829c193885e9d428f17a9c3d7d88a2a2ea469f1e904887b8`
for the pointwise revision. The printed paths identify the remaining FE
overlay, including license headers and wording changes.

## Exported dependencies

The WGrad closure adds `helpers/cute_py_helpers.py`,
`kernel_src/schedulers/wgrad_mapping.py`,
`kernel_src/schedulers/wgrad_scheduler.py`, and the four
`kernel_src/rubin/training/traditional/wgrad/block_scaled_moe_wgrad_*.py`
modules.

The Combine–WGrad export includes three Python files (including the package marker) under
`kernel_src/rubin/training/mega/combine_wgrad/` and uses the shared
`communication/nvlink_domain/{combine_reduce,combine_smem_plan}.py`.
The closure also includes SM-specialized dispatch and Blackwell combine
configuration. MoeEP additionally selects SM dispatch on Rubin for the explicit
sm_specialized backward preset. Blackwell keeps in-dgrad combine.

The four MXFP8 training kernels use upstream physical receive capacity.
MoeEP passes only `data_token_capacity`. The router checks the actual
padded rows against the usable pool and retains the full raw route bound.

The forward closure includes `helpers/training_fwd_batch_invariant.py`,
`helpers/bi_arithmetic/`, `helpers/route_reset.py` and the Rubin fused
column requantizer. MoeEP keeps routing weights at FC1 and the standard
final reduction. Persistent reduction and deferred output remain disabled.
The Rubin training path uses the full routed pool and separate column
requantization. Its fused alternative and ring workspace are not enabled.
FE explicitly disables fused routed column quantization on Rubin because
the upstream automatic selection can use a K-major destination. Ordinary
non-batch-invariant Rubin forward inherits the pure Mega fast path. For
non-batch-invariant routed training, FE passes `router_max_cta_capacity=None` to match backward.
The automatic 4096-route CTA cap can change the order of saved FC1 rows
within each expert. Inference keeps the upstream router default. Shared
Expert and batch-invariant forward retain their separate defaults. Rubin
backward keeps standalone grad_y2 column quantization, including SM dispatch.
New dependencies `communication/nvlink_domain/bf16_dispatch.py`,
`helpers/training_dispatch.py` and Blackwell `fwd_glu/x_columns.py` are
included through the import closure. FE does not select BF16 input dispatch.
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
  main baseline plus the documented pre-export changes and BF16 pointwise delta.
- Repository-required copyright and BSD-3-Clause SPDX headers may be added
  where the upstream snapshot did not carry them.
- Local kernel fixes should go upstream first and then be synchronized here.
  Any unavoidable local code difference must be listed below.
- Comments, docstrings and error-message text may be worded differently from
  upstream, for example to keep them self-contained. Such wording-only
  differences include omitting benchmark timings, bandwidth measurements and
  associated run identifiers from kernel comments and docstrings, including
  those in the pre-unification dependencies. Keep the scheduling and synchronization
  rationale when refreshing the export. These wording edits are included in
  the vendored tree digest and are not itemized below.
- Temporary exception: the MoeEP row-major
  column-requantization overlays are carried in the Rubin and Blackwell
  kernel copies. Remove the corresponding overlays and this exception once
  upstream provides equivalent options.
- The two remaining PR #3277 correctness fixes below are carried locally until
  equivalent upstream fixes are synchronized.

Keep the upstream copyright and license notices. The training-only export
includes seven FlashInfer arithmetic modules with Apache-2.0 notices under
`helpers/bi_arithmetic/`. The full export adds `fc1.py` and `nvfp4_spec.py`
for batch-invariant inference, bringing the total to nine. The NVIDIA
quantized combine helper in the same directory carries BSD-3-Clause.
See [LICENSE.Apache-2.0](LICENSE.Apache-2.0) and entry 12 in
[THIRD_PARTY_LICENSES.txt](../../../../../THIRD_PARTY_LICENSES.txt).

The BI closure retains Apache-2.0 and BSD-3-Clause notices in the W4A16
and workspace sources. The FlashInfer-derived LLVM transformation in
`helpers/nccl_device_bitcode.py` has its source attribution and BSD notice
in the same third-party record. Additional inference and relay dependencies
are included through import closure. This does not enable internode execution.

## Local differences from upstream

- `api.py` raises `NotImplementedError` for direct factory construction.
  Keep this guard until upstream rejects that use. The BI forward helper
  `helpers/training_fwd_batch_invariant.py` rejects the fused column store
  because the BI arithmetic disables STG FC1. Check direct factory calls in
  `test_megamoe_vendor_contracts.py` before retiring either guard.
- `communication/nvlink_domain/symmetric_buffer.py` and
  `_deps/pre_unification/comm/sym_buffer.py` use a named tuple of the base
  address, offsets and rank. They validate the optional rank count and
  derive its static value from the tuple length. This preserves the
  TVM-FFI argument contract with converters that reject dataclass fields.
  Check EP32 peer mapping and both ordinary and fused launches before
  reverting to upstream. The fused FE call uses the same three fields.
- The Blackwell mixed-cluster helper keeps the previously published FE
  source. Under `_deps/pre_unification/moe_nvfp4_swapab/`, `moe_utils.py`
  uses the descriptor size from FE's grouped GEMM and omits an example.
  `moe_persistent_scheduler.py` omits the associated notes. Retain these
  source selections until the raw export is publishable. Check mixed-CGA
  launches and W4A16/W8A16 in `test_megamoe_inference_bi.py`.
- `communication/internode/token_comm_internode.py` retains the removal of
  dead locals and an unconditional branch in the relay loop. Drop this
  cleanup when upstream removes them. Review the loop increment and slot
  initialization on each update. SM dispatch comments omit private tuning
  references. The bitcode helper points to FE's license record.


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
- The Blackwell forward MegaMoE path used by FE does not pass
  `previous_expert_token_sizes` to the column requantizer. The clearing path
  supports only K-major output, and MoeEP leaves the row-major capacity tail
  unspecified. The previous-size region remains allocated. The upstream fused
  and PDL column branches are unused by FE. Remove this overlay when upstream supports row-major clearing
  or MoeEP adopts the upstream K-major layout.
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
- In Blackwell training forward, the optional kernel name suffix in
  `kernel_src/blackwell/training/mega/fwd_glu/glu_mxfp8_mega_moe_kernel.py`
  spells out `_pdl_columns` to match the option name and avoid an ambiguous
  abbreviation in public sources. The suffix is generated inside the kernel
  class. FE leaves this option off, so the default name is unchanged.
  Compare names with the option off and on when updating the snapshot.
  Drop this naming change when the exported suffix uses the full spelling.
- Repository-required copyright and BSD-3-Clause SPDX headers are added to
  generated package markers and sources missing them, including the macro-batch,
  relay and scheduling helpers.

No other vendored Python code differences are expected.

The group-consistent overflow policy, previously a local difference, is
upstream as of this snapshot: every rank derives the same group-wide overflow
bit from the replicated pre-truncation destination totals, while only the
overflowing destination truncates its local expert sizes.

## Synchronization procedure

1. Verify the new main baseline and review each pre-export change for
   upstream equivalents. Update the patch, `BASELINE` and `PATCHED_TREE`
   together. Reproduce the raw export in an empty directory and compare
   its paths and contents with the previous snapshot.
2. Check whether the new baseline already provides the pointwise behavior
   and alignment fixes. Verify `test_megamoe_bf16_bi.py` and
   `test_moe_ep_bi_formats.py` before retiring the separate delta.
   Reapply the local differences that still meet the criteria above to the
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

- `_megamoe_backend/_bi_forward.py` uses the batch-invariant factory for
  BF16, FP4 and mixed-format forward. `_bi_weights.py` prepares the weights.
  Single-projection BF16 experts support identity, squared ReLU and
  tanh-clamped squared ReLU with BF16 or FP32 final output.
  Matching MXFP8 uses the same factory for BI rollout and training forward
  with different auxiliary output settings.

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
