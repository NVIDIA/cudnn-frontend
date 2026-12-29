# Vendoring record for cutedsl_megamoe

The synchronization baseline is `f2403f61ed2ebaa7edb154408f4298d7a2ccb6e7`
on the first-parent history of upstream `main` (2026-12-18). The previous
FE snapshot tracked `08f5a3f52d3b0ef4fc67ba769748e3869ba8a804`.
The BF16 pointwise update applies the six-entry export diff from
`909792797c82f8c09e0990253bf1db358ccd7f51` to its direct child
`f77324213cccb2c69697743e4ae3e860d1638075` on upstream `main`.
This keeps the existing FE adaptations and excludes unrelated changes
between the baseline and the pointwise update.

| Python tree | Files | `source_tree_sha256` |
| --- | ---: | --- |
| Previous FE snapshot | 93 | `b20973bb47cfcfccf302f6cd61edf862e628f69a5764641ba4201e4389f07f27` |
| Baseline export | 219 | `7d13fdfd867927827d73d0f2b764453b378c10c846c5ff366b455e61b23653ed` |
| FE baseline | 225 | `a4c1becffe4faedd0ce55114eb395f666b661600398cfafd292be22b20e4115f` |
| Parent export | 226 | `b0fff0318b27b00ef82a0b49a1242f186cabebf6c43b8c8e0e8065ea3c843ef2` |
| Pointwise export | 228 | `0e4414341fb63d25829c193885e9d428f17a9c3d7d88a2a2ea469f1e904887b8` |
| Final FE snapshot | 227 | `c277b5f5fa34db505b5ad559c980cf17b00ff92c652124717172461cc0c93b94` |

## Reproduce the snapshot

Run these blocks in the same Bash session from the FE repository root.
Set `UPSTREAM` to a complete local `cutedsl_megamoe` clone whose `origin`
tracks upstream. The two FE commits pin the previous tree and the published
post-export edits. Use a fresh private temporary directory for comparison.
Keep the raw export and its diffs out of the public tree.

```bash
set -euo pipefail
baseline=f2403f61ed2ebaa7edb154408f4298d7a2ccb6e7
pointwise=f77324213cccb2c69697743e4ae3e860d1638075
previous=ea730fe0b7c73f430f39b09bf3a5622120021374
published=09db02b585076783b339d5eb70eeb41688c498e5
vendor=python/cudnn/moe_ep/_megamoe_backend/cutedsl_src
work=$(mktemp -d)
mkdir "$work"/{prior,published,rebuilt}
(
  cd "$UPSTREAM"
  test "$(git rev-parse --is-shallow-repository)" = false
  git fetch --no-tags origin +refs/heads/main:refs/remotes/origin/main
  git rev-list --first-parent refs/remotes/origin/main | grep -Fx -- "$baseline"
  git rev-list --first-parent refs/remotes/origin/main | grep -Fx -- "$pointwise"
)
export_tree() (
  mkdir "$work/$2-src"
  git -C "$UPSTREAM" archive "$1" | tar -xf - -C "$work/$2-src"
  cd "$work/$2-src"
  python export_src.py --kernels BatchInvariantMegaMoE \
    RubinTrainingFwdGluMegaMoE RubinTrainingBwdDgluMegaMoE RubinTrainingWgrad \
    BlackwellTrainingFwdGluMegaMoE BlackwellTrainingBwdDgluMegaMoE \
    --dst_dir "$work/$2"
)
export_tree "$baseline" raw
export_tree "$pointwise^1" parent
export_tree "$pointwise" pointwise
```

At the baseline the six entries produce 180 source files and 39 generated `__init__.py`
files. The closure includes input quantization, shared arithmetic, BF16 and
MXFP8 forward, block-scaled standard and GenPhase inference, and W4A16 and
W8A16 dependencies under `_deps/pre_unification`. The exporter resolves the
mixed-cluster helper to Blackwell and materializes Rubin's
`inference/local_mega/tma_gather.py` under `inference/mega/`.

The baseline lacks the `RubinTrainingCombineWgrad` export entry and its
`entry.py`. Restore the complete previous FE directory, including its
[packed-layout check](https://github.com/NVIDIA/cudnn-frontend/pull/3277),
and the historical license file. The six Python files are `__init__.py`,
`entry.py`, `kernel.py`, `reduce_role.py`, `smem_plan.py` and `wgrad_role.py`.

```bash
fused=kernel_src/rubin/training/mega/combine_wgrad
git archive "$previous:$vendor" | tar -xf - -C "$work/prior"
git archive "$published:$vendor" | tar -xf - -C "$work/published"
git archive "$previous:$vendor" "$fused" LICENSE.Apache-2.0 |
  tar -xf - -C "$work/rebuilt"
cmp "$work/prior/kernel_src/rubin/custom_mix_cga_helpers.py" \
    "$work/published/kernel_src/blackwell/custom_mix_cga_helpers.py"
```

The previous tree and raw export share 84 paths. Of these, 26 are identical.
The export adds 135 paths and leaves out nine. In addition to the six
restored files, the old Rubin mixed-cluster path and both architectures'
`training/mega/helpers/utils.py` drop out of the closure.

Of the 219 raw files, 96 match the FE baseline byte for byte. For the other 123, use
the published copies as the exact overlay, including license headers and
wording. Apply the pointwise diff to this tree. It changes nine files and
adds `helpers/bf16_pointwise.py` and `helpers/bi_arithmetic/bf16_pointwise.py`,
both under BSD-3-Clause. Only the alignment changes are taken from
`communication/nvlink_domain/token_comm.py` and `helpers/topk_reduce.py`.
The other nine files match the pointwise export byte for byte.

```bash
python - "$work" "$vendor" <<'PY'
import runpy
import subprocess
import sys
from pathlib import Path

work, vendor = map(Path, sys.argv[1:])
digest = runpy.run_path(str(vendor.parent / "mxfp8/_fingerprint.py"))["source_tree_sha256"]

def sources(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*.py")}

prior, raw, published, rebuilt = (work / d for d in ("prior", "raw", "published", "rebuilt"))
old, export, edits = map(sources, (prior, raw, published))
assert len(export.keys() - old.keys()) == 135
assert len(old.keys() - export.keys()) == 9
assert sum(old.get(p) == data for p, data in export.items()) == 26
assert edits.keys() - export.keys() == sources(rebuilt).keys()
assert sum(edits[p] == data for p, data in export.items()) == 96
for path, payload in export.items():
    target = rebuilt / path
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_bytes(payload if payload == edits[path] else edits[path])
assert sources(rebuilt) == edits
delta = subprocess.run(
    ["git", "diff", "--no-index", "--binary", "parent", "pointwise"], cwd=work, stdout=subprocess.PIPE
)
assert delta.returncode == 1
subprocess.run(["git", "apply", "-p2"], cwd=rebuilt, input=delta.stdout, check=True)
assert sources(rebuilt) == sources(vendor)
record = (vendor / "VENDOR.md").read_text()
for directory in (prior, raw, published, work / "parent", work / "pointwise", rebuilt):
    count, checksum = len(sources(directory)), digest(directory)
    print(directory, count, checksum)
    assert f"| {count} | `{checksum}` |" in record
PY
```

## Local differences and retirement checks

Paths below are relative to this directory. Of the 123 updated paths, 109
differ only in notices, comments, docstrings or diagnostic text. Preserve
copyright and Apache-2.0 or BSD-3-Clause notices, including the FlashInfer
attribution in `THIRD_PARTY_LICENSES.txt`, entry 12. Add the repository's
BSD header to generated package files and new sources lacking headers.
Exclude restricted lines and complete restricted sections, including
documentation, before publishing. Carry only reviewed changes across syncs.

- **Source selection.** Use the previously published
  [mixed-cluster helper](https://github.com/NVIDIA/cudnn-frontend/pull/2523)
  from `kernel_src/rubin/custom_mix_cga_helpers.py` in the previous FE tree
  at `kernel_src/blackwell/custom_mix_cga_helpers.py`. The files match byte
  for byte. Under `_deps/pre_unification/moe_nvfp4_swapab/`, `moe_utils.py`
  uses the descriptor size from `python/cudnn/gemm/cutedsl/grouped/moe_utils.py`
  and omits an unused example. `moe_persistent_scheduler.py` omits associated
  notes. Keep these selections until the export can be published unchanged.
  Check both architectures' training imports and the W4A16 and W8A16 cases
  in `test_megamoe_inference_bi.py`.
- **Package and factory.** The root `__init__.py` avoids loading every
  architecture when FE imports a communication helper. `api.py` raises
  `NotImplementedError` on direct construction of the abstract factory.
  Use the exported versions when they provide lazy imports and reject
  direct construction. Check package imports, direct construction and
  `test_megamoe_factory_is_private`.
- **Peer arguments.** `communication/nvlink_domain/symmetric_buffer.py` and
  `_deps/pre_unification/comm/sym_buffer.py` use named tuples for the base
  address, offsets and rank. Offset count determines the static rank count.
  Validate an explicit count at construction. CuTe DSL 4.9 with Quack 0.6.2
  rejects dataclass fields during TVM-FFI compilation, before FE can supply
  runtime values. Retire this change when upstream supports both converter
  signatures. Check `test_ep32_peer_mapping_selects_version_compatible_payload`
  and EP1 and EP2 in `test_moe_ep_bi_formats.py` with DSL 4.8 and 4.9.
- **Relay cleanup.** `communication/internode/token_comm_internode.py`
  removes unused locals and an unconditional branch, and leaves an unused
  initialization index unnamed. Check that `_gather_items` advances `work`
  once per iteration and `_scan_relay_routes` still initializes every slot.
  Drop this cleanup when upstream removes the redundant statements.
  Managed calls do not select the GIN relay.
- **Receive capacity.** Both architectures' forward and backward kernels
  now expose `data_token_capacity` upstream. Keep only the router change in
  `communication/nvlink_domain/token_comm_deterministic.py`. Non-BI callers
  can set a smaller logical route limit while preserving physical rows.
  The router enforces the padded minimum and detects logical overflow even
  when the actual routes fit. FE cannot recover that overflow from physical
  allocation size. Remove this change when upstream admits both limits with
  the same overflow decision. Keep both capacity tests below.
- **MXFP8 column requantization.** In both
  `kernel_src/{blackwell,rubin}/training/mega/fwd_glu/glu_mxfp8_mega_moe_kernel.py`
  copies, the standalone store, fake layout and validation keep `col_quant_data`
  row-major with shape `(pool_rows, hidden)` and stride `(hidden, 1)`. This
  feeds both WGrad consumers without another layout copy. Blackwell omits
  `previous_expert_token_sizes` because clearing requires K-major storage
  and the unused tail is unspecified. The optional Rubin fused store keeps
  its upstream layout. Retire these changes when upstream supports row-major
  output and clearing or both consumers adopt its layout. Check
  `test_prepared_kernels_stay_on_integrated_upstream_modes` and
  `test_stateless_training_ep1_poisoned_capacity_matches_reference`.
- **Fused store.** `helpers/training_fwd_batch_invariant.py` rejects
  `fuse_routed_col_quant=True` at kernel construction. The fused store
  requires `use_stg_fc1=True`, incompatible with the shared arithmetic.
  FE settings alone do not guard direct factory calls. Keep
  `test_megamoe_mxfp8_uses_training_forward_for_genphase` when upstream
  enforces the same constraint or provides a compatible store.
- **Combine–WGrad and byte copies.** Retain the six files above until a
  complete export supplies the same fused entry and passes
  `test_moe_ep_combine_wgrad.py`. The restored `kernel.py` and
  `communication/nvlink_domain/combine_push/{kernel,role}.py` check
  `src_pool` before linear copies. Only tracing exposes the final CuTe
  layout. Require rank-2 Int8 or Uint8 with width `row_bytes` and strides
  `(row_bytes, 1)`. Retire these checks only when
  both launchers enforce this contract or honor source strides. Keep
  `test_combine_push_requires_packed_byte_rows`.
- **Ring progress.** `communication/nvlink_domain/token_comm.py` rejects
  holding FC2 output in the ring while all combine warps wait for dispatch
  completion. Dispatch may need a retirement before any warp finishes.
  The kernel resolves the gate threshold. Retire this guard when upstream
  rejects the cycle or can retire slots before the gate opens. Check
  `test_token_comm_ring_requires_an_ungated_retirement_path`.
- **Repeated expert IDs.** `helpers/utils.py` counts every top-k route,
  including repeats, when sizing padded per-expert pools. This bound is
  used during kernel construction before FE binds storage. Remove the
  overlay once upstream supplies the same bound or the routing contract
  requires unique IDs. Check `test_padded_route_pool_counts_repeated_experts`.

## Direct consumers

Paths are relative to `_megamoe_backend/`. The public `MoeEp` owns the
execution role, staging, peer-visible workspace and CUDA Graph lifetimes.

- `_bi_forward.py` selects `BatchInvariantMegaMoE` for BF16, FP4 and mixed
  forward, invokes its input quantizer and constructs the A16 peer argument.
  `_comm.py` builds the other peer argument. `_bi_weights.py` prepares the
  logical weights for these calls.
- `mxfp8/_arch.py` selects the forward and backward kernel classes.
  `mxfp8/_compile.py` selects the shared factory for BI forward and controls
  auxiliary stores by role. `mxfp8/_backward_compile.py` constructs dGLU.
  `mxfp8/_formats.py` resolves `QuantKind`. `mxfp8/_training_stage_kernel.py`
  uses the vendored arithmetic, constants and conversions for input staging.
- `mxfp8/_wgrad_compile.py` builds Rubin WGrad.
  `mxfp8/_combine_wgrad_compile.py` imports the retained fused entry and
  `WorkIdExhaustedSentinel`. `mxfp8/_fingerprint.py` and
  `mxfp8/_training_resources.py` fingerprint the Python tree.

## Integration boundary

FE checks the CuTe DSL floor before importing the kernels and probes
Rubin WGrad descriptor overrides in `mxfp8/_cutedsl.py`. The forward kernel
detects support for `PipelineUmmaAsync.create(defer_init=...)` and uses
per-create barrier initialization when that keyword is absent. Both
behaviors use the upstream kernels.

FE bounds token capacity to 65,536 for the 16-bit routing field. In discrete
mode the caller owns the four CUDA pointer tables and their expert buffers.
For rank-deduplicated backward, FE requires room for all routes and a padded
capacity below `2**22` rows. See the [backend guide](../README.md) for the
phase and architecture limits.

## Check the next sync

Compare the new raw closure with both the previous tree and proposed FE
tree. Reapply only necessary overlays and keep the tests when fixes move
upstream. Verify the upstream `TokenCommDeterministic.token_back` drains
outstanding peer writes before the enclosing barrier. Check initialization,
workspace lifetime and layout in forward, backward and both WGrad paths.
Recompute counts and hashes after every source change, including wording.
Refresh the revisions and consumers above and rebuild cached kernels.

From `test/python` run the focused contracts and the one-node suite on
Blackwell and Rubin. Run the distributed suite with one pytest process per
rank across the target nodes. Report unavailable coverage separately.

```bash
pytest -m "L0 and cpu_only_test" moe_ep/test_megamoe_vendor_contracts.py \
  moe_ep/test_moe_ep_forward.py::test_vendored_mega_kernels_support_data_token_capacity \
  moe_ep/test_moe_ep_forward.py::test_router_uses_independent_exact_physical_data_capacity
pytest moe_ep -m "(L0 or L1) and not moe_ep_multinode"
CUDNN_TEST_NO_ISOLATION=1 torchrun --nnodes="$NODES" --node-rank="$NODE_RANK" \
  --nproc-per-node="$GPUS" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m pytest -m "L1 and moe_ep_multinode" moe_ep/test_moe_ep_multinode.py
```
