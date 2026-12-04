# Vendoring record: cutedsl_megamoe

This file records provenance and synchronization state for the CuTeDSL
MegaMoE source snapshot. Runtime behavior and integration details are
documented in the parent backend `README.md`.

## Upstream

- **Project**: `cutedsl_megamoe` (NVIDIA-internal repository; URL omitted).
- **Source tree**: `sources` at the repository root (formerly
  `next/sources`).
- **Current synchronized commit**:
  `4aea3df282e2e29ba546fd8b0004a0197d7296f6`.
- **Discrete-weight implementation ancestor**:
  `7cc8d2eb2fb2fc9643ccd6244d6c810ed9f4341b`.
- **Last synced**: 2026-12-03.
- **Vendored subset**: the exact export closure produced for
  `RubinTrainingFwdGluMegaMoE`, `RubinTrainingBwdDgluMegaMoE`, and
  `RubinTrainingWgrad`, including the materialized source copy
  `kernel_src/rubin/custom_mix_cga_helpers.py` (from
  `kernel_src/blackwell/custom_mix_cga_helpers.py`).
- **Raw exported source files**: 53 (plus 15 generated package markers).
- **Expected vendored Python files**: 68 after the local overlay.
- **Expected vendored Python tree SHA256**:
  `2de782ea1c66bb04f5fe854e375aacaa0af38ac72078d3efa268d7245eb482f1`.
  This uses the same relative-path-and-content algorithm as
  `_megamoe_backend.mxfp8._fingerprint.source_tree_sha256`.

The export command, run from the upstream repository root, is:

```bash
python export_src.py \
  --kernels RubinTrainingFwdGluMegaMoE RubinTrainingBwdDgluMegaMoE \
    RubinTrainingWgrad \
  --dst_dir <empty-directory>
```

The WGrad closure adds `helpers/cute_py_helpers.py`,
`kernel_src/schedulers/wgrad_mapping.py`,
`kernel_src/schedulers/wgrad_scheduler.py`, and the four
`kernel_src/rubin/training/traditional/wgrad/block_scaled_moe_wgrad_*.py`
modules.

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
  backward dGLU kernel only when `token_back_mode=None`. MoeEP always runs
  the backward kernel with `token_back_mode="epi_warps"`.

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

The synchronized Python sources use BSD-3-Clause SPDX identifiers.
`LICENSE.Apache-2.0` is retained as historical snapshot metadata.

## Local differences from upstream

- The root `cutedsl_src/__init__.py` is a package marker rather than the
  exporter's eager kernel re-export. The integration imports concrete kernel
  implementation modules; an eager re-export would import every kernel
  whenever any vendored module is imported. Removal: when the exporter emits
  a plain package marker.
- The forward MegaMoE column-requantization output keeps MoeEP's established
  row-major WGrad operand ABI: fake stride `(1, 0)`, `dst_k_major=False`, and
  row-major fixed-matrix validation. This preserves `fc1_a` as
  `(pool_rows, hidden)` with stride `(hidden, 1)`, which both the vendored
  WGrad kernel and the FE grouped WGrad consume. Upstream's K-major output
  serves its own consumers, and converting it on the FE side would add a
  layout-copy kernel, so this stays local. Removal: when MoeEP's WGrad
  operands move to the upstream layout, or upstream offers a row-major
  option.
- MoeEP supplies an optional `data_token_capacity` physical-row count
  independently from the upstream `max_recv_size_per_rank` logical route
  limit. The deterministic communication component defaults the new field to
  upstream's padded logical capacity for non-MoeEP consumers, while MoeEP
  always supplies its exact caller-prescribed pool rows. Upstream topology
  clamps remain intact, and the component rejects physical capacity below the
  padded requirement for the clamped logical limit. This kernel workspace
  extent cannot be supplied through the existing upstream descriptor without
  changing the logical route limit. Removal: the upstream
  physical-capacity mode, once it is synchronized and MoeEP passes only the
  physical row count.
- The Rubin forward and Rubin backward MegaMoE kernels call
  `cp_async_bulk_wait_group(0)` after `token_back`, on the dispatch warps and
  on the standalone token-back warps, before the CTA tail barrier.
  `TokenCommDeterministic.token_back` waits only until its bulk copies have
  read shared memory, and the cross-rank barrier in `reset_tail` does not
  complete pending bulk writes. Without the wait, a peer can leave that
  barrier while rows or scales sent to it are still being written. Upstream's
  Blackwell backward kernel already waits this way; the fix is reported
  upstream and carried here until it lands. The issuing GPU threads must
  perform the wait; an FE-side host synchronization cannot order these writes
  before the in-kernel barriers. Removal: when upstream's Rubin
  forward and backward kernels wait after `token_back`.
- Repository-required copyright and BSD-3-Clause SPDX headers are added to
  generated empty package markers.

No other vendored Python code differences are expected.

The group-consistent overflow policy, previously a local difference, is
upstream as of this snapshot: every rank derives the same group-wide overflow
bit from the replicated pre-truncation destination totals, while only the
overflowing destination truncates its local expert sizes. The export closure
no longer reaches Blackwell swap-AB extension types, so the former `Any`
annotation overlay and the omitted `kernel_src/blackwell` package tree are no
longer needed.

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

The vendored Rubin sources require a CUTLASS DSL distribution that provides
`cutlass.utils.rubin_helpers`. The executable backend enforces
`nvidia-cutlass-dsl>=4.8.0` before importing these kernels.

## Consumers

- `_megamoe_backend/mxfp8/_compile.py`: Rubin MXFP8 forward preparation and
  compilation.
- `_megamoe_backend/mxfp8/_backward_compile.py`: Rubin MXFP8 backward dGLU
  preparation and compilation.
- `_megamoe_backend/_comm.py`: symmetric-buffer peer mapping.
- `_megamoe_backend/mxfp8/_training_stage_kernel.py`: MXFP8 staging constants
  and PTX conversion helpers.
- `_megamoe_backend/mxfp8/_wgrad_compile.py`: Rubin MXFP8 WGrad preparation,
  compilation, and launch.
- `_megamoe_backend/mxfp8/_fingerprint.py` and `_training_resources.py`:
  vendored source-tree fingerprint.
