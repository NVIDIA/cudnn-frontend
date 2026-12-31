# FROST SDPA support

This is the current support-documentation entry point for FROST engines behind
the FE Python graph API. Start with your architecture below. Each page describes
the graph declarations its engines serve, including restrictions on combinations
of features. Backend cuDNN support and standalone APIs have their own contracts.

## Architecture pages

Migration is incremental: each refactor updates its own support section from
current code. **Pending documentation does not mean unsupported hardware or
features.** It means this new reference has not yet been checked for that scope.

| Architecture | Current reference | Documentation coverage |
|---|---|---|
| SM80 (cc 8.0; cc 8.6 and cc 8.9 forward) | [SM80 support](sm80.md) | FP16/BF16 forward and backward implementation identities, the cc 8.6 / 8.9 shared-memory budget and the D264–D576 wide backward on cc 8.0 documented; full backward feature reference pending |
| SM89 (cc 8.9; cc 8.6 backward) | [SM89 support](sm89.md) | FP16/BF16 backward fixed-body identities, inherited feature scope and the D264–D576 wide backward documented; forward served by the SM80 rows |
| SM90 (cc 9.0) | [SM90 support](sm90.md) | Forward including dense score maxima, packed score outputs and pinned multi-Q THD overrides, the FP16/BF16 D64/D128/D192-V128/D256 backward chain and the two-subgroup backward through D576 documented |
| SM100 / SM103 (cc 10.0 / 10.3) and Thor (SM110, cc 11.0) | [SM100 / SM103 support](sm100.md) | Thor admission, forward and FP16/BF16 D64/D128 recompute/pair/accumulation, D192/V128 accumulation, D192/V128–D256 two-by-two, D264–D512 and D520–D576 half backward documented, plus D256 per-tensor FP8 backward on SM100/SM103; other backward paths pending migration |
| SM107 (cc 10.7) | [SM107 support](sm107.md) | Forward, shared D64/D128 recompute and D128 accumulation, native D192/V128, D256 and D264–D512 half backward, the shared D520–D576 row, the D256-geometry head-pair envelope, plus native per-tensor FP8 and MXFP8 backward documented; shared quantized feature reference pending |
| SM120 / SM121 (cc 12.0, 12.1) | [SM120 support](sm120.md) | Forward and backward implementation identities documented; full backward feature reference pending |

For a pending section, consult the registered [forward](../../fwd/engines.py) and
[backward](../../bwd/engines.py) `ENGINE_SPECS`, their declaration checks and the
[manifest](../../../engines/manifest.py). The
[legacy tracker](../SUPPORT_MATRIX_TRACKER.md) remains a historical reference;
its claims may be stale or conflict with later entries.

## Dense and ragged layout combinations

For nonpaged FROST attention, Q, K and V must all use dense declarations or all
carry ragged offsets. Mixing ragged queries with dense K/V, or dense queries with
ragged K/V, is declined by both forward and backward FROST engines. Paged K/V is
a separate contract: supported rows may combine ragged queries with page pools.
The shared graph analyzer preserves mixed-layout facts because backend support
is independent; version-specific backend correctness guards still apply.
Detector: `test_mixed_ragged_layout_is_provider_support_not_invalid` in
`test_sdpa_bwd_backend_guard.py`.

## THD and the bound ragged offsets

A THD graph always binds ragged offsets, and whether they equal `prefix(lengths)` or carry gaps (`cu_seqlens_padded`)
is runtime data, so plan time cannot tell the two apart. A backward row with `thd` and without `thd_ragged_offsets`
addresses sequences at the length prefixes and therefore declines every THD graph; a row serves THD only if it reads
the offsets. Every SM107 D256 backward row now reads them. Forward rows are
audited per leg, see the architecture pages. Detector: `test_sdpa_bwd_thd_offset_contract.py`.

On every backward row, `max_total_seq_len_q/kv` bounds the token count, not the allocation: a port addressed at bound
ragged offsets may be bound to storage holding only the rows below `offsets[B]`, as TransformerEngine does when it
declares a bucketed capacity. Head-major Stats keeps its capacity-sized head stride. The binder still checks such a
port against the workspace, and a gradient against the other gradients, by the storage it was bound with; the
launch-time checks cover its first element only. Detectors: `test_sdpa_bwd_thd_capacity.py` and
`test_bucketed_gradients_are_checked_pairwise_on_every_row` in `test_sdpa_native_bwd_binding.py`.

## Attention sinks in the backward

A backward row with `Capabilities.dsink_pass` serves `sink_token` and `dSink_token` with its unchanged chain: Stats from
a sink forward already include the sink, so its dQ / dK / dV are those of the sink graph. The lowering builds the row
without the sink ports and appends fixed-order launches on the same stream ([pass](../../bwd/dsink_pass.py),
[kernels](../../bwd/kernels/dsink_pass.py)): per-warp FP32 partials of `exp(sink - Stats) * rowsum(dO * O)` over
64-token chunks (dense: `B * S_q` tokens; THD: the packed live tokens, after a one-warp prefix scan of the Q lengths),
then one warp per head folds them in index order. dSink therefore repeats bitwise on every launch; it sums over every
sequence, so it is not batch-isolated. The pass reads O and dO once more and adds `16 * H_q * ceil(T / 64)` bytes
(plus `4 * (B + 1)` under THD) after the row's workspace, `T` being `B * S_q` or the declared Q token total. Dense ports
use their declared strides; THD ports are addressed at their bound ragged offsets, so gaps between sequences are not
read.

Rows: SM90 **20634**, SM100/SM103 **20607** and **20629**, SM107 **20629**, **20632**, **20633**, **20610** and **20638**,
and SM120 **20621** (packed THD `D <= 256`) on every sink graph (`dsink_pass="always"`); SM80 and SM89 (all bodies), and
the SM80 two-subgroup body on SM90 (**20639**) and SM100 / SM103 / SM107 (**20640**), under `use_deterministic_algorithm`
only (`"deterministic"`): without it their chain keeps its own dSink, one atomic per batch and head. The dense SM120
`f16_fused` row (**20618**) computes dSink in its own fixed-order chain. Detectors:
[test_sdpa_bwd_dsink_repeat.py](../../../../../test/python/sdpa/frost/test_sdpa_bwd_dsink_repeat.py) (every FROST
deterministic sink plan: FP64 dSink and bitwise replay, THD with gaps) and the sink cells of
[test_sdpa_bi_fwd_det_bwd.py](../../../../../test/python/sdpa/frost/test_sdpa_bi_fwd_det_bwd.py) (a sink graph keeps
every FROST engine its no-sink twin is offered).

## A runtime attn_scale the plan cannot serve

A pass-by-value `attn_scale` has no value at plan time, so plan selection cannot route on its sign: each architecture
page states which rows serve a runtime value <= 0, and execute refuses it on the others with a `ValueError` naming
`attn_scale`. When an offered row whose plans all serve any sign admits the same graph, the error names it. No FROST
forward row serves a runtime value <= 0 on SM80, SM120 or SM90 dense graphs (20541 serves it on THD). On SM107 below
D512 only `sdpa_fwd_sm107_shared_d256_lookahead` / 20570 does, and only on the plans that load the SM100 D256 lookahead
body (paged THD, or nonpaged THD with split-KV); the native `sdpa_fwd_sm107_d256_lookahead` / 20557 refuses it, and the
error does not name 20570 ([SM107](sm107.md#runtime-attn_scale)). Bind the scale as a constant there. Backend plans
follow the same contract. From cuDNN 9.30.0, the engines that fold the scale into the softmax
decline a constant scale <= 0 at build, and FROST serves it; they reject a runtime one at execute ("SDPA requires a finite,
positive attention scale"), and the frontend raises the same `ValueError` from exactly that rejection. Earlier backends
compute NaN or wrong values. The SM80 forward backend engines 1 and 8 serve any sign. Detector:
`test_sdpa_backend_runtime_scale.py`. A device-resident `attn_scale` has no host value to check: on the forward
backend engine 10 (cuDNN 9.30.0, SM100) a device value of zero or below gives NaN in O and Stats. FROST **20535**, **20532**, **20519**
([SM100](sm100.md#runtime-attn_scale)), **20544**, **20537** ([SM120](sm120.md#runtime-attn_scale)), **20540**
([SM90](sm90.md#runtime-attn_scale)) and **20559**, **20557**, **20569**, **20570** ([SM107](sm107.md#runtime-attn_scale)) serve it at any sign.

## Compile target on a host with different GPUs

The CuTe DSL builds a kernel for CUDA device 0 unless `CUTE_DSL_ARCH` names
another target. When the device a plan is built for has a different compute
capability than device 0, every forward and backward FROST row declines before
compilation, with a reason that names both devices; backend plans are
unaffected. To keep the FROST rows there, set `CUTE_DSL_ARCH` to the plan
device's target (`sm_100a`, for example) or expose that device as device 0.
A named target that does not serve the plan's device declines the rows the
same way. Plans on device 0 are not checked against a named target: that is
the caller's cross-compilation.
Enforcement: `dsl_target_error` in [frost/device.py](../../../frost/device.py),
read by the forward `mismatch` and the backward `_declared_mismatch`.
Detectors: `test_dsl_target_error_names_a_device_zero_of_another_part` and
`test_dsl_target_error_checks_a_named_target_against_the_current_device` in
`test/python/core/test_device_info.py`, and
`test_every_row_declines_when_the_dsl_targets_another_part` in
`test_band_capabilities.py`.

On a cc 10.7 device the compiler the installed CuTe DSL is bound to must be
CUDA 13.4 or newer; an older one has no target for that part. Every forward
and backward FROST row then declines before compilation, with a reason that
names both versions; backend plans are unaffected.
`cudnn.frost.cutedsl_runtime_available((10, 7))` reads False there.
Enforcement: `cutedsl_compiler_requirement_error` in
[frost/buffers.py](../../../frost/buffers.py), read by the same two checks
and by the probe.
Detector: `test_cc_10_7_plans_need_a_dsl_compiler_with_the_target` in
`test_sdpa_sm8x_sm110_parts.py`.

## Forward band bound limit

Every forward FROST row declines `diagonal_band_right_bound >= 2**30` and `diagonal_band_left_bound > 2**30` (the
offset `window_left` at `2**30` or past it): the kernels add band bounds to Int32 token coordinates, and a bound at
the limit could wrap. The decline names the parameter. Backward rows and backend plans are unaffected.
Enforcement: `band.bound_limit_reason`, read by the forward probe in [fwd/engines.py](../../fwd/engines.py).
Detectors: `test_forward_probe_declines_band_bounds_past_the_mask_arithmetic` in `test_band_capabilities.py` and
`test_band_bound_past_the_mask_arithmetic_is_declined` in `test_sdpa_fwd_bi.py`.

## Reading a support page

- **Supported** means an engine serves the stated graph domain, subject to all
  listed restrictions. Feature columns are not independent promises: paging,
  THD, masks, packing and split-KV may have combination limits.
- **Native** means the implementation has storage and contraction for that head
  geometry. **Envelope-served** means a larger native geometry covers the heads
  with padding, at that larger geometry's cost. Neither is a speed guarantee.
- **Discovery** describes whether the engine participates in ordinary candidate
  generation or requires opt-in. Eligibility does not promise the engine ranks
  first, or that every legal configuration is proposed automatically.
- **Qualification** describes what was tested on specific hardware and runtimes.
  It does not follow from registration or successful cross-compilation. See the
  [determinism reference](../../../../../docs/operations/determinism.md) for
  repeatability and batch-invariance scope.

The [attention API](../../../../../docs/operations/Attention.md) and
[graph execution contract](../../../../../docs/utilities/python_graph_and_execution_backends.md)
define the public interface. These pages describe the FROST subset of that
interface; callers use the same graph preparation and execution APIs.

## Updating or adding a section

1. Copy [TEMPLATE.md](TEMPLATE.md) to `sm<architecture>.md`, or update the existing
   architecture page. [SM90](sm90.md) is a completed example. Create only the
   sections you have checked; mark the remaining pass or precision sections
   **Pending migration**. Link the page and its exact coverage in the table above.
2. Read the registered capabilities, declaration checks, lowering and binding
   constraints together. Write the current supported domain and its important
   exclusions. Link the enforcing source symbols and relevant accept/reject tests.
   Do not infer support from an old tracker row or copy its chronology.
3. Update the affected section in the same commit as an eligibility change or an
   engine addition/retirement, as required by [SDPA Rule S2](../../AGENTS.md#hard-rules).
   A refactor that preserves support still updates engine identities and source
   links when they move. Keep multiple contributors' changes in separate pass or
   precision sections of the shared architecture page.
4. Keep this a reference to current behavior. Development notes, PR histories,
   temporary commit IDs, test pass counts and benchmark results belong in their
   existing reports or work logs. Link qualification evidence instead of copying
   it. Stop appending updates to the legacy tracker.

No architecture page is required to migrate unrelated sections in one change.
Remove a pending label only after that section has been checked against its
implementation and tests.
