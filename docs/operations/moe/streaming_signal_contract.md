# Streaming Signal Contract for the MoE Grouped GEMMs

**Experimental.** This page is for whoever implements the kernel that **feeds** a grouped GEMM (for example an
expert-parallel dispatch) or **consumes** its output (for example an expert-parallel combine), so that the two run
concurrently instead of one after the other. The kernels stay separate. They share only a few int32 entries in device
memory: the readiness signals.

| Direction | GEMM option | GEMM role | Signal unit | Scheduler |
|---|---|---|---|---|
| producer → GEMM | `streaming_signal_capacity` | consumer | one cluster M tile of A (256 rows) | `MoEStreamingInputBlockSignalTileScheduler` |
| GEMM → consumer | `streaming_output_notify=StreamingOutputNotifyConfig(StreamingOutputNotifyMode.N_CHUNK, ...)` | producer | one N chunk of D columns | `MoEStreamingOutputChunkSignalTileScheduler` |

Kernels:
- BF16 on SM100-class GPUs: `MoEGroupedGemmBf16Kernel` (`unfused/`, both directions) and
  `MoEGroupedGemmGluBiasBf16Kernel` (`glu/`, input direction only).
- MXFP8 / NVFP4 block-scaled on SM100 (section 4): the GLU kernel `BlockScaledMoEGroupedGemmGluBiasKernel` (`glu/`, FC1
  forward) in the input direction (section 4a), and the quant kernel `BlockScaledMoEGroupedGemmQuantKernel`
  (`quant/grouped_gemm_quant.py`, FC2 forward) in the output direction (section 4b).
- dGLU backward on SM100, input direction (section 4a): `MoEGroupedGemmDgluDbiasBf16Kernel` (BF16) and
  `BlockScaledMoEGroupedGemmDgluDbiasKernel` (MXFP8).
- Rubin (SM107): the block-scaled GLU twin `BlockScaledMoEGroupedGemmGluKernel` and dGLU twin
  `BlockScaledMoEGroupedGemmDgluKernel` in the input direction (section 4a), and the quant twin
  `BlockScaledMoEGroupedGemmQuantKernel` (`quant/moe_blockscaled_grouped_gemm_quant_rubin.py`) in the output direction
  (section 4b).
- BF16 on SM90 (Hopper), input direction (section 4d): `MoEGroupedGemmBf16KernelSm90` (`unfused/`),
  `MoEGroupedGemmGluBf16KernelSm90` (`glu/`) and `MoEGroupedGemmDgluBf16KernelSm90` (`dglu/`), through
  `cudnn.ops.grouped_gemm_forward`, `cudnn.ops.grouped_gemm_glu_forward` and `cudnn.ops.grouped_gemm_dglu_backward`.

The GLU-forward, dGLU-backward and quant-forward wrappers (`grouped_gemm_glu_wrapper_sm100`,
`grouped_gemm_dglu_wrapper_sm100`, `grouped_gemm_quant_wrapper_sm100`) take the options as keyword arguments
(section 4c), on SM107 for the Rubin GLU, dGLU and quant twins too.

Both directions need `use_dynamic_sched=True`. Every option is off by default; with the defaults the generated code is the
same as without this feature.

## 1. Input direction: producer → GEMM

### Workspace layout

The kernel's workspace (`get_workspace_bytes()`) holds the signal entries. Hand `signal[]` to the producer as a view
of that workspace (zero-copy). Offsets come from `moe_kernel_helpers.streaming_signal_workspace_offsets(kernel)`, or,
without a kernel instance, from `streaming_signal_workspace_offsets(streaming_signal_capacity=..., num_experts=E)`: the
dense-weight layout (`desc = 0`) of the workspace a wrapper takes as `streaming_signal_workspace` (section 4c). Both
return the byte offsets `counter`, `signal` and `state`, the `streaming_signal_capacity` and the `total_bytes`.

| Byte offset | Contents | Written by | Read by |
|---|---|---|---|
| `desc` | claim counter (1 × int32) | GEMM | GEMM |
| `desc + 4` | `signal[streaming_signal_capacity]` (int32) | **producer** | GEMM |
| `desc + S` | scheduler state | GEMM | GEMM |

- `desc = kernel.get_desc_workspace_bytes()`: 0 for dense weights, TMA descriptors for discrete weights.
- `S = streaming_scheduler_state_offset(capacity) = round_up(4 + 4 * capacity, 128)`, so the producer-written signals
  and the GEMM's own state never share a 128-byte line.
- State size: `4 * (2 * E + 1 + 3 * capacity)` bytes, where E is the local expert count: two int32 entries per expert,
  one claim count and a 3-entry batch record per M tile.

### `signal[t]`

| Value | Meaning |
|---|---|
| `-1` | M tile `t` not ready |
| `t` | M tile `t` complete: its rows `[t * M, (t + 1) * M)` of A (M = cluster tile M), **padding rows included**, are in memory |

- `t` ranges over `[0, padded_offsets[E - 1] / M)`, at most `streaming_signal_capacity` M tiles. Later
  entries stay -1 and the GEMM never waits on them.
- The position is the M tile id. The producer publishes no arrival order; the GEMM picks its own order, running ready
  M tiles in expert-consecutive batches of up to 16 M tiles.
- Readiness is `signal[t] >= 0`. **Reset with `0xFF` bytes (-1), never with zeros**: 0 reads as "M tile 0 ready" and
  every `t >= 0` as ready.

### M tile size and capacity

| Quantity | Rule |
|---|---|
| M tile | The cluster tile M: 256 rows for the 2-CTA 256×256 tile with cluster (2, 1). It must equal the producer's row alignment: each expert's padded row count is a multiple of it, so no M tile spans two experts. |
| `streaming_signal_capacity` | `>= ceil(allocated receive rows / M)`. Derive it from the receive buffer's **allocated** rows, not the routed rows. The allocated rows are A's M extent (`a_tensor.shape[0]`), not `padded_offsets[-1]`. The wrappers, the `cudnn.ops` functions, and the block-scaled GLU and dGLU API classes at construction (sample A) and at every `execute` (that call's A) raise `ValueError` before any launch when it is smaller than `ceil(a_tensor rows / 256)`. |
| `padded_offsets` | **Inclusive** cumulative sum of padded rows per local expert: `offs[e]` is expert e's one-past-last row and `offs[E-1]` is the total. An exclusive "start" array passed by mistake shifts every expert by one and looks plausible. |
| A rows | `<= (2^31 - 1) * M`, since `t` is int32. |
| linear tile indices | `capacity × ceil(N / cluster tile N) < 2^31`, checked at build time. N must be known at build time (dense B). |

### Memory ordering (producer side)

1. Write all rows of M tile `t`, padding included.
2. If they were written with TMA / `cp.async.bulk`, wait for completion with `cp.async.bulk.wait_group 0` (not the
   `.read` variant, which only frees the source).
3. Make every writer's stores happen-before the publishing thread (`__syncthreads()`; across blocks, a per-M-tile
   `acq_rel` counter whose last arrival publishes).
4. Store `t` to `signal[t]` with a gpu-scope release
   (`cuda::atomic_ref<int, cuda::thread_scope_device>::store(t, memory_order_release)`).

The GEMM does a gpu-scope acquire load of `signal[t]` and then a `fence.proxy.async.global` before its TMA loads, so the
producer does not need a proxy fence of its own.

### Reset and termination

- **Who resets:** the caller, before every launch, ordered before both the producer and the GEMM. Use
  `moe_kernel_helpers.reset_streaming_signal_workspace(workspace, kernel)`, or kernel-free
  `reset_streaming_signal_workspace(workspace, streaming_signal_capacity=..., num_experts=E)` for a wrapper's workspace:
  counter and state 0, `signal[]` -1. With
  `all_complete=True` it sets `signal[t] = t`, which runs the GEMM with no producer (tests, warm-up). With `use_pdl`
  the reset must not be the GEMM's immediate predecessor on its stream, since the GEMM waits for that launch only at
  exit (section 5).
- **No GEMM-side reset:** the GEMM never resets the signal workspace, and on this path its helper kernel does not reset
  the claim counter either.
- **Unbounded wait:** waits have no timeout; a bounded wait could return with the M tile not ready. A cluster stops once
  its claim index passes the last tile (every M tile times `ceil(N / cluster tile N)`), before it waits on anything.
- **Two GEMM launches on one counter:** a base kernel and a second kernel launched as its PDL dependent can share one
  workspace and claim from the same counter, and each tile is still computed once. Reset that workspace **once**,
  before the base. The second kernel takes tiles only if the base releases it at entry (`producer_is_pdl_primary`, §5).

### Liveness

- The producer must be able to run while the GEMM waits. Give the GEMM fewer clusters than the device holds
  (`max_active_clusters`), or launch it as the producer's programmatic dependent (section 5). Either way, the producer
  keeps the SMs it needs.
- The producer must not wait on the GEMM.

## 2. Device layout (`device_layout=True`)

Here the producer also writes the per-expert offsets while the GEMM is already running, so the host never reads the
routing.

| Item | Contract |
|---|---|
| buffer | `layout`: `E + 1` int32 entries; the GEMM's `padded_offsets` is the view `layout[1:E+1]` |
| contents | `layout[0:E]` = **exclusive** expert starts, `layout[E]` = padded total, so `layout[1:E+1]` is the inclusive form the GEMM takes |
| reset | the caller sets all `E + 1` entries to -1 before the producer starts, together with the `signal[]` reset |
| producer | writes all `E + 1` entries (gpu-scope release) before it publishes any `signal[]` entry |
| GEMM | every CTA's scheduler warp acquire-waits, without bound, until all `E + 1` entries are `>= 0` |

- The GEMM reads `layout[0]`, one entry **before** `padded_offsets`. A standalone `padded_offsets` tensor therefore
  reads out of bounds.
- With `device_layout`, no CTA exits early on a host-side total of 0, and every warp role runs in every CTA. A total of
  0 ends the first claim in every CTA of the cluster.

## 3. Output direction: GEMM → consumer (`N_CHUNK`)

`StreamingOutputNotifyConfig(mode=StreamingOutputNotifyMode.N_CHUNK, n_chunk_size=C, n_chunk_capacity, caller_reset=False, clusters_beside_consumer)`

### `signal[u]`

- Location: the last `4 × n_chunk_capacity` bytes of the GEMM workspace. Get it from
  `streaming_output_notify_offsets(kernel)["signal"]` and hand it to the consumer zero-copy. Without a kernel instance,
  `moe_kernel_helpers.streaming_output_notify_offsets(streaming_output_notify=config)` gives the dense-weight layout of the
  workspace the quant wrapper takes (section 4c): `signal` (byte 4, after the claim counter), `capacity` and
  `total_bytes`.
- `signal[]` is int32, one entry per N chunk `u` in `[0, ceil(N / C))`. Chunk `u` is D columns
  `[u × C, min((u + 1) × C, N))` of **every** padded row.

| Value | Meaning |
|---|---|
| `-1 - k` (k ≥ 0) | chunk incomplete, `k` CTA tiles counted so far |
| `u` | chunk complete: every row of those columns is in global memory |

- A tile counts only after all its D stores have reached global memory: `cp.async.bulk.wait_group 0`, then one
  `acq_rel` gpu-scope add per finished run of tiles.
- The add that completes the chunk is followed by a gpu-scope release store of `signal[u] = u`.
- **The consumer waits for exactly `u`**, with a gpu-scope acquire load, then reads the chunk with coherent loads.
  An in-progress value is always negative, so it is never mistaken for a publication.
- The GEMM claims tiles N chunk → every M tile → the chunk's N tiles, so chunks complete roughly in order. The consumer
  still waits on each `signal[u]`.

### Sizes

| Quantity | Rule |
|---|---|
| `C` (`n_chunk_size`) | A multiple of the CTA tile N, fixed at build time. Give the consumer the same C; a consumer chunk wider than the GEMM's corrupts data silently. |
| last chunk | May be partial when C does not divide N; it counts only its own tiles. |
| `n_chunk_capacity` | `>= streaming_output_notify_capacity(C, N) = ceil(N / C)`, checked before launch. The device indexes `signal[]` with no bound check. |
| N | `<= (2^31 - 1) * C`, since `u` is int32; known at build time (dense B). |

### Reset

- Default: the GEMM call enqueues a one-block kernel ahead of itself that sets `signal[] = -1`. With `use_pdl=True`
  that reset is the kernel the GEMM depends on, so every GEMM thread runs `griddepcontrol.wait` at entry, before any
  count lands on `signal[]` and before it lets a dependent consumer launch. The consumer therefore never sees a
  previous launch's `signal[u] == u`.
- `caller_reset=True`: the caller runs `streaming_output_notify.reset(workspace_ptr, kernel.get_workspace_bytes(), stream)`
  (or, for a wrapper's workspace, fills the `signal[]` view with -1) before each GEMM, on the GEMM's stream. The caller then owns the ordering: the reset's stores must be visible before
  the GEMM starts counting, which holds when the reset completes before the GEMM launches. The constructor rejects
  `use_pdl=True` here (see §5). The consumer is still the GEMM's programmatic dependent (see below).

### Extra clusters and liveness

- The GEMM launches on every cluster of the device. `clusters_beside_consumer` (≥ 1) is how many clusters fit beside
  the consumer's SMs; clusters at or past that rank are extras.
- An extra stops claiming once its last claim is at or past `max(chunk 0 tiles − grid clusters, 0)`. That frees its
  SMs at about the end of chunk 0. Every tile is still claimed exactly once.
- **The consumer must be the GEMM's programmatic dependent on the same stream.** Build the GEMM with
  `launch_pdl_dependents_at_entry=True` and launch the consumer with PDL. Otherwise the consumer can take SMs the
  persistent GEMM still needs, and both hang.
- A GEMM with no rows (`padded_offsets[E-1] == 0`) exits before publishing anything. The consumer must not wait on
  `signal[]` when it received no rows.

## 4. Block-scaled and dGLU kernels

On SM100 the block-scaled GLU kernel (FC1 forward) and the BF16 and MXFP8 dGLU kernels (backward) take the input
direction (4a), and the block-scaled quant kernel (FC2 forward) the output direction (4b). On Rubin (SM107) the
block-scaled GLU and dGLU twins take the input direction with stock SF atoms or compact SFA rows, and the quant twin the
output direction.

### 4a. Input direction: GLU and dGLU kernels

The MXFP8 / NVFP4 block-scaled GLU kernel `BlockScaledMoEGroupedGemmGluBiasKernel` (`glu/`, FC1 forward, SM100) and its
Rubin twin `BlockScaledMoEGroupedGemmGluKernel` (`glu/moe_blockscaled_grouped_gemm_glu_rubin.py`, SM107) take the BF16
GLU kernel's input-direction options: `streaming_signal_capacity`, `device_layout`, `use_pdl` and
`launch_pdl_dependents_at_entry`. Sections 1 and 2 hold unchanged, and `signal[t]` also covers
M tile t's scale factors:

| Item | Contract |
|---|---|
| SFA | Swizzled SF atoms (the kernel's stock `sfa` layout): 128 rows x 4 scales per 512-byte atom, the K atoms of a 128-row block contiguous, block after block. |
| M tile t | A rows `[256 t, 256 (t + 1))` and SFA atom rows 2t and 2t + 1: the contiguous bytes `[t * 256 * Kc, (t + 1) * 256 * Kc)`, `Kc = round_up(ceil(K / sf_vec_size), 4)`. |
| producer | Writes both, padding rows and padding scale columns included, before the release store of `signal[t]` (section 1, memory ordering). |
| GEMM | The per-tile `fence.proxy.async.global` after the acquire orders the SFA TMA loads as well as A's. |
| other | Dense weights, `padded_offsets` in global memory (no `use_single_group_runtime_offsets`), no `scheduler_counter`; cluster (2, 1) with the 2-CTA MMA; on Rubin no B-reuse. |

#### Compact SFA (`compact_sfa_sf_warp=True`)

An EP dispatch delivers each token's scales as a compact row, not as SF atoms. With `compact_sfa_sf_warp=True` the SM100
GLU kernel takes `sfa` as those rows and builds the atoms itself:

| Item | Contract |
|---|---|
| SFA | Compact E8M0 rows `[M, K / 32]` (row r = A row r's scales, K order); MXFP8 only, `K % 512 == 0`, at least 4 A/B stages. |
| M tile t | A rows and compact SFA rows `[256 t, 256 (t + 1))`: the contiguous bytes `[t * 256 * K / 32, (t + 1) * 256 * K / 32)`. |
| producer | Writes both, padding rows included, before the release store of `signal[t]`. |
| GEMM | A dedicated SF warp (the last warp of each CTA) reads the tile's rows with L2-only loads (`ld.global.cg`) after the tile's acquire, and stores each row's 4-scale word of a K tile into the stage's SF atom. The TMA warp loads no SFA. |

The SF warp hands each stage's atoms to the leader CTA's MMA, whose `tcgen05.cp` reads both CTAs' atoms through the async
proxy, with the PTX `sync_restrict` mbarrier pattern for shared memory, once per K tile:

- SF warp: every lane stores its rows (`st.shared::cta`), then `fence.proxy.async.shared::cta`; `bar.warp.sync`; the
  elected lane issues `fence.release.sync_restrict::shared::cta.cluster` and `mbarrier.arrive.relaxed.cluster` on the
  leader's full barrier.
- MMA leader: after the stage's full wait, `mbarrier.try_wait.relaxed.cluster` on the same barrier, then
  `fence.acquire.sync_restrict::shared::cluster.cluster`, then `tcgen05.cp`.

Both strong operations are `.cluster`, so the release and acquire patterns synchronize across the two CTAs. The release
orders the writer's operations on `.shared::cta` objects (the other lanes' stores through `bar.warp.sync`), the acquire
the leader's later operations on `.shared::cluster` objects (the peer's atoms and its own). Each lane's proxy fence
orders its generic stores before the async-proxy reads that are causally after the release. On SM100 the release lowers
to `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` and the acquire to nothing, so there is no L1 invalidation per K tile.

Known gap: removing the writer lanes' `fence.proxy.async.shared::cta` is not caught by any test. The elected lane's
release fence still emits a hardware async-proxy fence, the handoff takes hundreds of cycles, and shared memory has no
stale copy to read, so the PTX proxy rule it enforces is guarded by review, not by tests (racecheck does not model it
either). Moving the arrive before the stores is caught (the producer and release-order tests fail).

On Rubin (SM107) the same option, `compact_sfa_sf_warp=True`, makes the GLU twin (MXFP8 and NVFP4) and the dGLU twin
(MXFP8) read the compact rows directly. There is no SF warp and no SF atom: a CTA tile's 128 rows are already SM107's
128-lane SFA layout in tensor memory, so callers pass the same rows on either architecture:

| Item | Contract |
|---|---|
| SFA | Compact rows `[M, K / sf_vec_size]`, row r = A row r's scales in K order: E8M0 (MXFP8, `sf_vec_size` 32) or E4M3 / E5M3 (NVFP4, 16; GLU only). `K % 512 == 0` (checked when K is static); cluster (2, 1) with the 2-CTA MMA; no B-reuse. MXFP8 then runs a 128-deep K tile (two K = 64 MMAs). |
| M tile t | A rows and compact SFA rows `[256 t, 256 (t + 1))`: the contiguous bytes `[t * 256 * K / sf_vec_size, (t + 1) * 256 * K / sf_vec_size)`. |
| producer | Writes both, padding rows included, before the release store of `signal[t]`. |
| GEMM | Each CTA's TMA warp loads its tile's 128 rows as 2-D boxes, after the tile's acquire and the per-tile `fence.proxy.async.global`: NVFP4 2 K tiles per box (128 rows x 32 bytes, 32-byte swizzled, whole L2 sectors), MXFP8 4 K tiles (128 rows x 16 bytes). The leader's MMA copies each 16-byte column of a box with one `tcgen05.cp` 128x128b into 4 tensor memory columns, lane r = row r, and issues the block-scaled `tcgen05.mma` with instruction descriptor bit 26 (the SFA layout) set: one copy per K tile for NVFP4, one per 4 K tiles for MXFP8. |

A box lands on its own barrier, which only the TMA warp waits on. The TMA warp hands the box to the MMA `A/B stages - 3 -
(K tiles per box) / 2` K tiles after loading it (the A/B stage count is rounded down to whole boxes): it waits for the box's
barrier, then the elected lane issues `fence.release.sync_restrict::shared::cta.cluster` and
`mbarrier.arrive.relaxed.cluster` on the leader's full barrier of each of the box's stages. The MMA leader acquires them
as above, then copies. The lag keeps about 3 stages of the MMA's runway ahead of the handoff; an MMA that takes each
stage as soon as its box lands is slower at short K. A tile's last boxes are therefore handed off while the TMA warp loads
the next tile's K tiles, or after its last tile: with the signal scheduler, a tile finishes once the next M tile this CTA
claims is ready, or once the scheduler has none left.

#### Backward dGLU

The dGLU kernels `MoEGroupedGemmDgluDbiasBf16Kernel` (BF16) and `BlockScaledMoEGroupedGemmDgluDbiasKernel` (MXFP8), both
in `dglu/` on SM100, and the MXFP8 Rubin twin `BlockScaledMoEGroupedGemmDgluKernel` (SM107, stock SF atoms or compact rows) compute FC1's backward activation: dY x W2 with the dGLU epilogue over the saved pre-activation C.
They read the dispatched output gradient dY as A, so the backward dispatch is the producer and `signal[t]` covers dY's
rows of M tile t (and, for MXFP8, their scales) exactly as A's for the forward GLU. C, prob, alpha, beta and B are
ordinary inputs that must be complete before the GEMM starts.

| Item | Contract |
|---|---|
| options | `streaming_signal_capacity`, `use_pdl` and `launch_pdl_dependents_at_entry`; MXFP8 also `compact_sfa_sf_warp` (SM100 and SM107, as above). No `device_layout`: the expert layout is known before the backward dispatch. |
| M tile t | dY rows `[256 t, 256 (t + 1))`; MXFP8: their SF atoms or compact scale rows, as for the GLU. |
| outputs | D, the row and column SFD and dprob are written per tile as without a producer. With `deterministic=True` (SM100 and SM107) dprob has one slot per N tile, so it is bitwise independent of the release order. Without it the partials are added with fp32 atomics in tile arrival order, so dprob is not deterministic (not even across replays without a producer); D is. |
| other | Dense weights, `padded_offsets` in global memory, cluster (2, 1) with the 2-CTA MMA; on Rubin no B-reuse. |

### 4b. Output direction: quant kernel (FC2 forward)

The SM100 block-scaled quant kernel `BlockScaledMoEGroupedGemmQuantKernel` takes the output direction with the same
options as the BF16 plain kernel: `streaming_output_notify`, `use_pdl` and `launch_pdl_dependents_at_entry`. Section 3
holds unchanged, with these limits. The Rubin (SM107) quant twin (`quant/moe_blockscaled_grouped_gemm_quant_rubin.py`)
takes the same options with the same contract.

| Item | Contract |
|---|---|
| D | BF16, row major. `signal[u]` counts D's bulk tensor stores only. |
| SFD, amax | Not published per chunk. `generate_sfd` is rejected at construction; an `amax_tensor` or SFD tensor at trace time. |
| inputs | Unchanged: E4M3 / E2M1 codes with SF atoms, read in full before any chunk is published. |
| other | Dense weights, `padded_offsets` in global memory (no `use_single_group_runtime_offsets`), no `scheduler_counter`. |

### 4c. Through the wrappers

The GLU-forward, dGLU-backward and quant-forward wrappers take the options of sections 4a and 4b as keyword arguments
appended at the end of their signatures: on SM100 every option, on SM107 (Rubin) the input-direction options of the GLU
and dGLU twins (section 4a) and the output-direction options of the quant twin (section 4b). The defaults leave the
call, its compiled kernel and its generated code unchanged.

| Wrapper | Keywords (defaults) |
|---|---|
| `grouped_gemm_glu_wrapper_sm100` | `streaming_signal_capacity=None`, `streaming_signal_workspace=None`, `device_layout=False`, `use_pdl=False`, `launch_pdl_dependents_at_entry=False`, `compact_sfa_sf_warp=False`, `producer_is_pdl_primary=False` |
| `grouped_gemm_dglu_wrapper_sm100` | `streaming_signal_capacity=None`, `streaming_signal_workspace=None`, `use_pdl=False`, `launch_pdl_dependents_at_entry=False`, `compact_sfa_sf_warp=False` (MXFP8 only), `producer_is_pdl_primary=False` |
| `grouped_gemm_quant_wrapper_sm100` | `streaming_output_notify=None`, `streaming_signal_workspace=None`, `use_pdl=False`, `launch_pdl_dependents_at_entry=False` |

| Item | Contract |
|---|---|
| backends | SM100 block-scaled GLU (FC1 forward), BF16 and MXFP8 dGLU (backward), block-scaled quant (FC2 forward); SM107 block-scaled GLU, dGLU and quant (the Rubin twins); dense weights, `use_dynamic_sched=True`. The BF16 GLU backend and JAX arrays raise `NotImplementedError` naming the options set. Prepared calls (`prepare_grouped_gemm`) reject them too. |
| SM107 | The Rubin twins' limits of section 4a hold: `compact_sfa_sf_warp` takes MXFP8 or NVFP4 rows on the GLU and MXFP8 rows on the dGLU (otherwise `ValueError` naming the option); the MXFP8 GLU takes them only with an FP8 D, since with a 16-bit D the SFD outputs of the MXFP8 recipe leave fewer than the 6 A/B stages the rows need (`ValueError`), and the Rubin GLU writes C (`generate_c=True`; without C it raises `NotImplementedError` with or without the options). |
| workspace | **Caller-owned.** With `streaming_signal_capacity` (or an enabled `streaming_output_notify`) pass `streaming_signal_workspace`: a contiguous CUDA `torch.uint8` tensor on the operands' device, 128-byte aligned, of at least `total_bytes` from the kernel-free `streaming_signal_workspace_offsets(streaming_signal_capacity=, num_experts=)` (quant: `streaming_output_notify_offsets(streaming_output_notify=)`). The wrapper never allocates, resets or keeps it; a wrong one raises `ValueError` before any launch, as does a workspace passed without its option. The caller resets it before every call (`reset_streaming_signal_workspace(..., streaming_signal_capacity=, num_experts=)`); the N_CHUNK `signal[]` resets itself unless `caller_reset` (section 3). Use one workspace per GEMM in flight. |
| `signal[]` | A view of the workspace at the offsets above, handed to the producer (input) or the consumer (N_CHUNK) zero-copy. |
| `device_layout` (GLU) | `padded_offsets` may be the view `layout[1:]` of the producer's `layout` buffer (4-byte aligned; section 2). |
| `use_pdl` | The wrapper enqueues nothing between the caller's work and the GEMM: the GLU and dGLU allocate no amax (none is returned), the quant wrapper requires `generate_amax=False`, and the dGLU wrapper rejects `generate_dbias` and `deterministic=True` with a `dprob_tensor` (`ValueError`; their zero fills would be the GEMM's primary). dprob is then accumulated with atomics into the caller's zeroed `dprob_tensor`. As in section 5, the GEMM's immediate predecessor on the stream must not be the workspace reset or a zero fill. |
| N_CHUNK | `generate_amax=False` and BF16 D (no SFD); hand the consumer the `signal[]` view and launch it as the GEMM's programmatic dependent (`launch_pdl_dependents_at_entry=True`). A preallocated `d_tensor` is the D the chunks publish. |
| caches | The options join the wrapper's compile-cache and memo keys, like `scheduler_counter_tensor`. The options that check N or K at build time (`streaming_signal_capacity`, `streaming_output_notify`, `compact_sfa_sf_warp`) compile without dynamic M/N/K/L shapes. |

```python
from cudnn import grouped_gemm_glu_wrapper_sm100
from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace, streaming_signal_workspace_offsets

capacity = a.shape[0] // 256  # allocated receive rows / M tile
offsets = streaming_signal_workspace_offsets(streaming_signal_capacity=capacity, num_experts=E)
workspace = torch.empty(offsets["total_bytes"], dtype=torch.uint8, device=a.device)
signal = workspace[offsets["signal"] : offsets["signal"] + 4 * capacity].view(torch.int32)  # to the producer

reset_streaming_signal_workspace(workspace, streaming_signal_capacity=capacity, num_experts=E)  # before every call
# ... enqueue the producer (it writes A, SFA and signal[t] = t), then the GEMM:
out = grouped_gemm_glu_wrapper_sm100(
    a, sfa, padded_offsets, alpha, b_tensor=b, sfb_tensor=sfb, prob_tensor=prob, norm_const_tensor=norm_const,
    sf_vec_size=32, use_dynamic_sched=True,
    streaming_signal_capacity=capacity, streaming_signal_workspace=workspace,
)
```

### 4d. SM90 (Hopper) BF16 kernels, input direction

The SM90 plain, GLU and dGLU kernels take the input direction with sections 1 and 2 unchanged (the dGLU without
`device_layout`, as on SM100). They are reached through the `cudnn.ops` functions that run them on SM90, which take the
keywords, the caller-owned workspace and its checks of section 4c:

| Function (SM90 kernel) | Keywords (defaults) |
|---|---|
| `cudnn.ops.grouped_gemm_forward` (`MoEGroupedGemmBf16KernelSm90`) | `streaming_signal_capacity=None`, `streaming_signal_workspace=None`, `device_layout=False`, `use_pdl=False`, `launch_pdl_dependents_at_entry=False` |
| `cudnn.ops.grouped_gemm_glu_forward` (`MoEGroupedGemmGluBf16KernelSm90`) | Those of `grouped_gemm_glu_wrapper_sm100`; `compact_sfa_sf_warp=True` and `producer_is_pdl_primary=True` raise `ValueError` |
| `cudnn.ops.grouped_gemm_dglu_backward` (`MoEGroupedGemmDgluBf16KernelSm90`) | Those of `grouped_gemm_dglu_wrapper_sm100`; `compact_sfa_sf_warp=True` and `producer_is_pdl_primary=True` raise `ValueError` |

| Item | Contract |
|---|---|
| options | `streaming_signal_capacity`, `use_pdl` and `launch_pdl_dependents_at_entry`; the plain and GLU kernels also `device_layout`. |
| workspace | As in section 4c: caller-owned, `total_bytes` of the kernel-free `streaming_signal_workspace_offsets(streaming_signal_capacity=, num_experts=)` (the SM90 kernels have no descriptor bytes, so the claim counter is at byte 0), reset by the caller before every call; a missing, short or stray workspace raises `ValueError` before any launch. |
| M tile t | A rows `[256 t, 256 (t + 1))`: the two CTA tiles (M 128) of a (2, 1) cluster, which multicasts B. CTA tile M 128 and cluster (2, 1) are required; other tiles and clusters raise `ValueError`. |
| schedules | Cooperative (both MMA warp groups on one tile) and pingpong (128x192 tile, each warp group on alternate tiles of the scheduler's sequence) for the plain and GLU kernels; the dGLU is cooperative. |
| GEMM | The scheduler warp's claim acquires `signal[t]`; the TMA warp issues `fence.proxy.async.global` before each tile's loads. Every CTA passes a cluster barrier before it exits. |
| release | `launch_pdl_dependents_at_entry=True` with `streaming_signal_capacity` releases the GEMM's dependent once each CTA's claims have ended, not at entry (section 5). `producer_is_pdl_primary=True`, which keeps the release at entry, is not supported on SM90. |
| `use_pdl` | Only with `streaming_signal_capacity`: without it the claim counter reset is the launch right before the GEMM (`ValueError`, section 5). The dGLU then accumulates dprob with atomics (`deterministic=True` with a `dprob_tensor` is rejected), as in section 4c. |
| SM100 | `grouped_gemm_forward` runs `grouped_gemm_wrapper_sm100`, which takes none of these keywords: on SM100-class GPUs each raises `ValueError`. The GLU and dGLU functions pass them to their SM100 wrappers unchanged. |
| other | Dense weights, `padded_offsets` in global memory, `use_dynamic_sched=True` (the SM90 default). |

```python
import cudnn
from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace, streaming_signal_workspace_offsets

capacity = a.shape[0] // 256
offsets = streaming_signal_workspace_offsets(streaming_signal_capacity=capacity, num_experts=E)
workspace = torch.empty(offsets["total_bytes"], dtype=torch.uint8, device=a.device)
reset_streaming_signal_workspace(workspace, streaming_signal_capacity=capacity, num_experts=E)  # before every call
# ... enqueue the producer (it writes A and signal[t] = t), then the GEMM:
out = cudnn.ops.grouped_gemm_glu_forward(
    a, None, padded_offsets, alpha, b_tensor=b, prob_tensor=prob, generate_c=True,
    streaming_signal_capacity=capacity, streaming_signal_workspace=workspace,
)
```

## 5. Programmatic dependent launch (PDL) options

| Option | Effect | Use |
|---|---|---|
| `use_pdl=True` | The GEMM launches as the programmatic dependent of the kernel before it on the stream, so it can start before that kernel ends; at exit every thread waits for that grid (`griddepcontrol.wait`). With `N_CHUNK` and its own reset, that kernel is the reset, and the wait moves to entry (see §3, Reset). It is rejected whenever the GEMM call enqueues its helper kernel right before the GEMM (discrete weights without `descriptors_prebuilt=True`, or the dynamic scheduler with neither `streaming_signal_capacity`, a caller's `scheduler_counter`, nor `N_CHUNK` `caller_reset=True` with `descriptors_prebuilt=True`), other than that own reset: the GEMM reads what the helper writes (B descriptors, the claim counter) before its exit wait. The constructor rejects what it can tell; the dependence on `scheduler_counter` is rejected at trace time. | The GEMM runs beside its producer on one stream (`streaming_signal_capacity`), or `N_CHUNK` with its own reset. |
| `launch_pdl_dependents_at_entry=True` (plain, GLU, block-scaled quant and dGLU kernels) | The GEMM lets its own dependent launch at entry. With `streaming_signal_capacity` it does so once each CTA's claims have ended instead: a kernel that lets its dependents launch must not then wait on a grid that may still need SMs, and before its last claim the GEMM waits on the producer. `producer_is_pdl_primary=True` keeps the release at entry; set it only when the producer is the GEMM's PDL primary on the same stream, so every producer CTA is resident or done before the GEMM launches. | A second GEMM on the same counter, an `N_CHUNK` consumer, or the next GEMM of a chain takes the SMs this grid leaves. |
| `descriptors_only=True` / `descriptors_prebuilt=True` (SM100/103 low-level `*Kernel` classes) | Splits per-expert TMA descriptor construction (`helper_kernel`) out of the GEMM call so discrete weights (and stock block-scaled wgrad) can run inside a single-stream PDL / streaming-signal chain without an inline `helper_kernel` breaking the PDL dependency. Mutually exclusive; `descriptors_only=True` runs without `use_pdl=True` and leaves dynamic scheduler counters untouched. | See §5a below. |

### 5a. Prebuilt per-expert TMA descriptors (`descriptors_only` / `descriptors_prebuilt`)

On SM100/103, the eight low-level grouped GEMM kernel classes (`BlockScaledMoEGroupedGemmGluBiasKernel`,
`MoEGroupedGemmGluBiasBf16Kernel`, `BlockScaledMoEGroupedGemmDgluDbiasKernel`, `MoEGroupedGemmDgluDbiasBf16Kernel`,
`BlockScaledMoEGroupedGemmQuantKernel`, `MoEGroupedGemmBf16Kernel`, `BlockScaledMoEGroupedGemmWgradKernel`, and
`MoEGroupedGemmWgradBF16Kernel`) accept two mutually exclusive compile-time flags:

1. **Stage 1 (`descriptors_only=True`, `use_pdl=False`)**: Launches only `helper_kernel` to build per-expert TMA
   descriptors into the caller-owned `workspace`, publishes them with `fence.proxy.tensormap::generic.release.gpu`, and
   returns without touching dynamic scheduler counters or launching the main GEMM.
2. **Stage 2 (`descriptors_prebuilt=True`, optionally with `use_pdl=True`, `streaming_signal_capacity`,
   `streaming_output_notify`, or wgrad `pdl_mode="trigger_then_wait_at_exit"`)**: Skips descriptor construction in
   `helper_kernel` and launches the main GEMM directly, reading the prebuilt descriptors from `workspace`.

Ordering and CUDA-graph contract:

- **Workspace layout match:** Compile Stage 1 and Stage 2 with the same `weight_mode`, `expert_cnt`, tile/cluster shape,
  and streaming configuration so both agree on `get_workspace_bytes()` and descriptor/signal offsets.
- **Reset before Stage 1:** Any workspace zeroing or `reset_streaming_signal_workspace` that touches `[0, desc_bytes)`
  must run *before* the `descriptors_only=True` launch.
- **Complete Stage 1 before the PDL chain:** `descriptors_only=True` must complete before the PDL chain starts; never
  make `descriptors_only=True` the immediate PDL primary of a `wait_at_exit` `descriptors_prebuilt=True` GEMM.
- **Workspace reuse & CUDA Graph replay:** Stage 1 publishes each descriptor via `store_tma_desc(..., publish=True)` and
  Stage 2's TMA warps acquire each expert's descriptor via `fence.proxy.tensormap::generic.acquire.gpu`
  (`tensormap_ptr_for_copy(..., acquire=True)` / `acquire_tma_desc`). Reusing the same workspace across layers or
  replaying a captured CUDA graph that overwrites descriptors in place is therefore coherent.

## 6. Sketches

Producer of `signal[]` (CUDA C++; one block per M tile):

```cpp
__global__ void produce_m_tiles(const Row* src, Row* a, int* signal, int m_tile_rows) {
    int t = blockIdx.x;
    copy_rows(src, a, t * m_tile_rows, m_tile_rows);  // padding rows included
    __syncthreads();                              // every thread's stores before the publisher
    if (threadIdx.x == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device>(signal[t]).store(t, cuda::memory_order_release);
    }
}
```

Consumer of an `N_CHUNK` GEMM (launched as the GEMM's PDL dependent):

```cpp
__global__ void consume_chunks(const int* signal, const T* d, int chunk_count) {
    for (int u = 0; u < chunk_count; ++u) {
        if (threadIdx.x == 0) {
            cuda::atomic_ref<const int, cuda::thread_scope_device> entry(signal[u]);
            while (entry.load(cuda::memory_order_acquire) != u) {}
        }
        __syncthreads();
        send_columns(d, u);  // coherent loads of columns [u*C, min((u+1)*C, N)) of every row
    }
    // The per-chunk acquires make D visible; they do not complete the PDL dependency on the GEMM grid.
    cudaGridDependencySynchronize();  // also when chunk_count == 0
}
```

### Single-GPU self-test

Pattern from `test/python/gemm/cutedsl/test_grouped_gemm_streaming_signal.py` (BF16 kernels),
`test_grouped_gemm_blockscaled_streaming_signal.py` (the block-scaled and dGLU GEMMs, through the wrappers of section 4c)
and `test_grouped_gemm_sm90_streaming_signal.py` (the SM90 kernels, through the `cudnn.ops` functions of section 4d):

- **Same bits:** compare against the stock dynamic scheduler, bit for bit. Call `reset_streaming_signal_workspace(...,
  all_complete=True)` so every M tile is ready, and compare `C` and `D` with a launch built with `use_dynamic_sched=True`
  only.
- **Early reads are caught:** fill A with NaN and every `signal[t]` with -1. Enqueue the producer (a sleep, then per
  M tile: copy the rows, then set `signal[t] = t`) on a side stream, and launch the GEMM last with few clusters. Any
  early read puts NaN in D.
- **Module-loading deadlock:** with lazy module loading, the first launch of a kernel waits for running kernels to
  finish. A producer launched after a GEMM that is already spinning therefore deadlocks. To avoid it:
  - run the GEMM once first, which loads its module;
  - enqueue every producer launch before the GEMM's launch.

  `CUDA_MODULE_LOADING=EAGER` also avoids it.
- **`N_CHUNK`:** after the GEMM, `signal[u] == u` for every `u < ceil(N / C)`, and D matches the stock run bit for bit.

## 7. Constraints

- Cluster shapes: the input direction (`streaming_signal_capacity`) supports only (2, 1) with the 2-CTA MMA (on SM90,
  (2, 1) with CTA tile M 128); a (1, 1) cluster is **not supported** (the scheduler broadcasts each claim into a peer CTA's shared memory and asserts at
  least two CTAs). `N_CHUNK` supports (2, 1) with the 2-CTA MMA and (1, 1) with the 1-CTA MMA. Other shapes raise
  `ValueError`, because a CTA could exit while a peer still arrives on its shared memory.
- `streaming_signal_capacity` and `N_CHUNK` cannot be combined in one kernel; both need `use_dynamic_sched=True`.
- N must be known at build time (dense B).
- `device_layout` requires `streaming_signal_capacity`.
- Covered today: the BF16 plain and GLU grouped GEMM forward kernels (sections 1-3); the input direction on the
  block-scaled GLU forward kernel and the BF16 and MXFP8 dGLU kernels, SM100 and the Rubin twins (section 4a);
  `N_CHUNK` on the block-scaled quant forward kernel with BF16 D, SM100 and the Rubin twin (section 4b); all of them
  through the GLU, dGLU and quant wrappers (section 4c); and on SM90 the input direction on the BF16 plain, GLU and dGLU
  kernels, through the `cudnn.ops` grouped GEMM functions (section 4d). Other recipes are not wired up yet.

## 7. BF16 wgrad, input direction

The SM100-class BF16 wgrad kernel `MoEGroupedGemmWgradBF16Kernel` (`wgrad/`) reads a producer's signal from a caller's
vector, not from its own workspace: `streaming_signal_rows=R` at construction and `streaming_signal` at the call
(see [grouped_gemm_wgrad.md](../gemm_fusions/grouped_gemm_wgrad.md)).

| Item | Contract |
|---|---|
| `R` | A multiple of the kernel's K tile (64 token rows for 16-bit inputs). |
| `signal[i]` | int32; -1 not ready, any value `>= 0` ready: token rows `[i R, (i + 1) R)` of A and B are in memory. The producer orders its stores before a gpu-scope release, as in section 1. |
| wait | Per tile, the TMA warp acquires every entry covering the tile's expert rows, then issues `fence.proxy.async.global` before its loads. |
| reset | The caller, before the producer starts. The GEMM never writes `signal[]`. |
| options | `pdl_mode="trigger_then_wait_at_exit"` with `use_pdl` and, with `atomic_counter_claim`, a caller's `scheduler_counter`: the GEMM runs as the producer's programmatic dependent and waits for it at exit. |
| release | `launch_pdl_dependents_at_entry=True` releases the GEMM's dependent once each CTA's TMA warp has passed its last signal wait, as in §5; `producer_is_pdl_primary=True` keeps it at entry. `pdl_mode="wait_then_trigger"` releases at that point too, not right after its wait: the predecessor's end does not make the signal ready. `pdl_mode="trigger_then_wait_at_exit"` keeps its entry trigger: the GEMM runs beside its primary, the producer. |

## Acknowledgements

The streaming signal contract and its schedulers were designed and developed by Wentao Guo, Phuong Nguyen,
Zhongbo Zhu, Subhadeep Bhattacharya, Fei Wu, and Jimmy Zhang.
