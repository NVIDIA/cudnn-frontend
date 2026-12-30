# FROST engines -- design and contributor guide

FROST engines are pure-Python execution engines for `cudnn.pygraph` graphs,
JIT-compiled with the CuTe DSL. They are not a side channel: the library ships
a static table of the engines it was built with
(`python/cudnn/engines/manifest.py`), and `create_execution_plans()` ranks
every engine that claims the graph into the SAME plan list as the cuDNN
backend's own plans. One list, one index space, no registration call, no
monkey-patching of the graph class.

While an engine matures its manifest row is marked `opt_in=True`, so it is
offered only with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`. That flag is a
per-engine maturity gate, not an architecture switch: an engine graduates by
flipping one field once it has the arch coverage and the benchmarks to justify
serving graphs unasked. The SDPA forward f16/bf16 rows for SM100, SM107, SM120 and SM90,
the SM100, SM107 and SM120 per-tensor FP8 rows, the SM107 and SM120 block-scale MXFP8
rows have graduated; where a graduated engine is timed behind the backend its family
ranks the backend's block first (`sdpa/fwd/placement.py`), and the flag, when set,
ranks FROST first everywhere. Engines that are the only implementation of their
operation (GDN/KDA/GDN2 -- the backend has no lowering for those nodes at all)
are never gated.

An opt-in slot may declare `pin_without_opt_in=True`. `create_execution_plan(engine_id, knobs)`
then resolves that id for a graph of the slot's family with the flag unset. Naming an engine id
is asking for the engine, so nothing is served unasked: the slot stays out of `offered_ids()`,
out of the ranked list and out of every heuristic's proposals, and a graph that names no engine
plans exactly as before. With the flag unset the pin resolves only on a graph that is not
lowered for the backend when it is asked for. `validate()` and `build_operation_graph()` lower
a graph the backend has a lowering for, and the pin's own validation lowers a graph with a node
the family's python validation does not cover: on such a graph the pin declines with
`cudnnGraphNotSupportedError`, and so does `deserialize()` of such a plan, which validates
first. A graph the backend has no lowering for is never lowered, and `create_execution_plans()`
drops the lowering of a graph the backend could not build: the pin resolves on both. A graph
the backend built and has no engine for stays lowered after `create_execution_plans()` refuses
it, so the pin declines there too. A graph that selects a numerical note, an id whose slot does
not declare the pin and a graph of another family are declined as before with
`no python engine on this graph owns engine_id N`; a note selected after a pin bars that
graph's plans of the engine, as it does with the flag set. Every call that names the id is
checked by these rules, not only the first: a further plan of the id is declined, with the
error a first request gets there, on a graph that was lowered since (`key()` lowers it) or
that selected a numerical note since, and the plans the graph holds stay with the engine that
owns them. These rules are stated for a graph whose whole life runs under one setting of the
flag. The setting is not stored: each lookup reads the environment, while a graph keeps the
candidate engines an earlier call found, so two calls on one graph can answer from different
settings and a change between them is not covered. Once the flag is unset, an id the graph
found on offer earlier can still be appended beside a numerical note, also on a lowered graph;
once the flag is set, a further plan of a pinned id is appended without these rules, as on any
graph with the flag set. Decide the setting before the graph is created and leave it. What the
engine accepts stays its own `check_support()`. The FROST GEMM slot declares it.

This document is the contract for the FROST side of that mechanism. If you are
an agent or a human adding an engine, a kernel, a knob, or an op: read "The
rules" at the bottom first, then the section for the layer you are touching.
`docs/utilities/python_graph_and_execution_backends.md` covers the graph IR and the
backend contract from the frontend's side; this file covers what a FROST
engine owes it.


## The lifecycle, end to end

Nothing here is FROST-specific API -- it is the ordinary `cudnn.pygraph`
sequence, and the FROST engine is one entry of the list it produces:

```python
import torch
import cudnn

b, h, s, d = 2, 8, 256, 128
dims = (b, h, s, d)
strides = (s * h * d, d, h * d, 1)  # BSHD-physical

g = cudnn.pygraph(
    io_data_type=cudnn.data_type.HALF,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
)
q = g.tensor(dim=dims, stride=strides, name="q")
k = g.tensor(dim=dims, stride=strides, name="k")
v = g.tensor(dim=dims, stride=strides, name="v")
o, _ = g.sdpa(name="sdpa", q=q, k=k, v=v, attn_scale=d**-0.5, generate_stats=False, use_causal_mask=True)
o.set_output(True).set_dim(dims).set_stride(strides)

g.validate()
g.build_operation_graph()
g.create_execution_plans([cudnn.heur_mode.A])   # ONE ranked list: backend + python

names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
# ['eng10_...', 'eng8_...', 'sdpa_fwd_prefill_sm100_d128', '..._d256', '..._d512']

g.select_plan(names.index("sdpa_fwd_prefill_sm100_d128"))   # optional: pin a FROST entry
g.check_support()
g.build_plans()                     # the JIT compile happens here
g.selected_engine                   # FrostSdpaFwdEngine(name='sdpa_fwd_prefill_sm100_d128', engine_id=20300)

q_gpu = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16).transpose(1, 2)
k_gpu = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16).transpose(1, 2)
v_gpu = torch.randn(b, s, h, d, device="cuda", dtype=torch.float16).transpose(1, 2)
o_gpu = torch.empty(b, s, h, d, device="cuda", dtype=torch.float16).transpose(1, 2)

ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")   # 16384 here
g.execute({q: q_gpu, k: k_gpu, v: v_gpu, o: o_gpu}, ws)
```

Reading that sequence line by line:

- **`create_execution_plans()` is the dispatch stage.** It hands the graph's
  family, its engine ids and the backend's own recommendation to
  `engines.heuristics.rank`, which returns ONE list (`graph.plans`, a
  `list[PlanConfig(engine_id, knobs)]`). Planning is one-shot: a second call
  raises, because the classic C++ graph never supported re-planning. To plan
  differently, build a new graph.
- **Which plan runs is read through the classic API.** `graph.plans`,
  `get_execution_plan_count()` and `get_plan_name_at_index(i)` all address that
  one list, and so do `build_plan_at_index` / `execute_plan_at_index` /
  `get_workspace_size_plan_at_index`. There is no FROST-specific query and no
  prefix: a python plan is an entry like any other, at whatever position the
  ranking gave it. `graph.selected_engine` is the `BaseEngine` object behind
  the selected entry, or `None` when a backend plan is selected.
- **`select_plan(i)` is optional and strict.** Without it, the walk starts at
  index 0, at whatever the family's `recommend()` put first. With it,
  `build_plans()` starts at `i` and a decline there raises instead of quietly
  running something else.
- **`build_plans()` walks the list.** It tries the selected entry, and on a
  decline (`NotImplementedError` / `cudnn.cudnnGraphNotSupportedError`, logged
  at info level) moves to the next one. Any other exception is a bug in that
  engine and propagates rather than costing the user a kernel silently.
- **`deselect_engines(names)`** is the classic C++ API and still means what it
  always meant: bar every plan whose name contains one of these substrings.
  It now applies to the whole ranked list -- a python engine name bars that
  engine exactly as a backend engine name bars a backend plan -- and it is
  still forwarded to the lowered C++ graph.
- **`get_workspace_size()` is honest.** For a python plan it returns
  `CompiledPlan.get_workspace_size()`, the executor's real requirement (for
  the dense graph above: 0 — every SM100/SM120 adapter is `lse_optional`, so
  a stats-less inference graph compiles the LSE store out and binds no dummy
  buffer at any level). `execute()` forwards the caller's
  buffer through `ExecutionContext.workspace` and the executor carves its
  scratch out of it in 128-byte-aligned chunks, never touching bytes at or
  beyond the reported size -- no hidden per-execute allocation, stable
  pointers, CUDA-graph friendly. A missing or undersized workspace raises with
  the required size in the message; executors that report 0 never touch the
  buffer.

One documented exception to that accounting: `dense_flex` layout
normalization. A graph whose Q/K/V/O tensors are not BSHD-compact is served by
normalizing them to the kernel's compact-BSHD storage -- gather copies for the
inputs and a scatter-back scratch for O -- and those staging temporaries are
torch-allocated per execute, NOT drawn from the reported workspace.
BSHD-compact callers are zero-copy and unaffected.


## How an engine joins the graph API

By being a row in `python/cudnn/engines/manifest.py`. That is the whole
mechanism:

```python
EngineFamily(
    FROST_SDPA_FWD_ID_BASE, "frost_sdpa_fwd",
    "cudnn.sdpa.fwd.engine", "FrostSdpaFwdEngines",
    slots={"sdpa_fwd_prefill_sm100_d128": EngineSlot(0, opt_in=True), ...},
    analyzer=("cudnn.sdpa.graph_analyzer", "analyze"),
    heuristics=("cudnn.sdpa.fwd.heuristics", "recommend"),
    validator=("cudnn._sdpa_validate", "validate_graph"),
),
```

- A family is **pure data**: strings and ints, zero imports of engine code.
  `import cudnn` must never pay the CuTe-DSL import (~1.2 s) merely to know an
  engine exists. `analyzer`, `heuristics` and `validator` are `(module, callable)`
  pairs for the same reason, resolved only when something needs them. The
  `validator` is what lets `pygraph.validate()` skip the eager C++ lowering for
  a graph a python engine may serve (it runs the family's semantic rules; the
  backend's verdict is deferred to planning) — see
  `docs/utilities/python_graph_and_execution_backends.md`, *The manifest*.
- **A family is a KIND OF GRAPH**, not a group of engines that ship together.
  `_ANCHOR_NODE_TO_FAMILY` maps a node type to the one family that serves that
  kind of graph, so a graph belongs to exactly one family or to none, and
  engines across families never compete. Node types absent from that table
  (POINTWISE, REDUCTION) are ignored when classifying, which is what makes
  `matmul + relu` a gemm graph.
- `slots` is the single source of every python engine id. `instantiate()` HANDS
  each engine the id its slot assigns; engines declare none of their own, so an
  engine cannot claim a number the manifest did not give it, and an id always
  decodes back to a family and a slot (`engine_for_id`). A shipped slot is fixed
  forever -- append the next free one, never reorder or reuse.
- `EngineSlot(opt_in=True)` withholds an engine until it matures. Per engine,
  not per family, so one implementation can graduate while a sibling waits, and
  the gate answers without importing anything.
- An unimportable engine is an ABSENT engine, not an error: `instantiate()`
  logs at info level and returns `[]`, so a missing optional dependency can
  never break planning for everyone else.
- **There is no registration call.** The manifest is the only way a python
  engine exists. An engine handed over at runtime could never be ranked anyway:
  it declares no `Capabilities`, so nothing can enumerate its configs or place
  it against the backend -- it was an entry point into the plan list, not into
  the decision.

### The coarse key is a NECESSARY condition, never the verdict

Candidate selection is two-stage. Stage 1 is the family's node-type key,
matched in microseconds with nothing imported -- a GEMM family is not imported
for an SDPA graph. Stage 2 is the engine's own `check_support()`, reached only
now, and that is the only thing that decides. Stage 1 deliberately does NOT
describe what an engine can do; a coarser copy of that judgment here would be a
second thing to maintain and a place to lie, which is exactly what
`closed_under` was before it was deleted (it lied about RESHAPE).

Keeping stage 1 a FILTER is the same argument this document makes below
against a central opset enum (see "Opsets"), and it is the reason the manifest
is not an authoritative pattern matcher: an authoritative table would be a
second matcher to maintain, and every time an engine widened its envelope
someone would have to remember to widen the table too. Several engines of one
family may all claim a graph and all stay in the ranked list -- a python
engine's claim is "I execute this whole graph", so claims compete rather than
conflict.

### Ids are identity; positions are rank

`python/cudnn/engines/engine_ids.py` defines ONE flat integer id space,
segmented by provider:

```
[0,      10_000)   cuDNN backend engines (ids assigned by the backend)
[10_000, 20_000)   C++-side OSS engines -- reserved, not populated
[20_000, ...)      python engines, one FAMILY_BLOCK-wide block per family
                   (engine_ids.py holds the bases; MANIFEST holds the slots)
```

An `engine_id` is the engine's stable IDENTITY and the key the build walk
dispatches on. A plan's POSITION in `graph.plans` is its RANK. The two are
independent: any engine may sit at any position, and re-ranking never
renumbers anything. That is what makes an autotune result replayable -- it is
`(engine_id, knobs)`, and it must mean the same thing in the next version.

Consequences you must respect when adding engines:

- Ids are append-only. A shipped `engine_id` is never renumbered or reused.
  `EngineFamily.slots` is keyed by the engine's shipped NAME rather than by its
  position in `ENGINE_SPECS`, because that position is preference order and may
  change.
- Each family owns `[engine_id, engine_id + FAMILY_BLOCK)`. Declared intervals
  are what make disjointness checkable -- an arbitrary predicate is not.
- `create_execution_plans()` validates the final ranked list: an entry naming a
  python engine this graph cannot dispatch to raises rather than being dropped.


## The engine contract (`cudnn/engines/base.py`)

```
check_support(graph)              -> None, or raise to decline
build_plan(graph, plan, ctx)      -> CompiledPlan      (the expensive JIT step)

CompiledPlan.get_workspace_size() -> int
CompiledPlan.execute(graph, uid_to_data, ctx)          (the hot path)
```

- **Declining is typed.** `NotImplementedError` or
  `cudnn.cudnnGraphNotSupportedError` mean "not mine"; anything else is a bug
  and propagates. Engines whose internal analyzers raise `ValueError` for
  "cannot express this graph" translate it at the engine boundary -- see
  `FrostGemmEngine.check_support` and `FrostSdpaFwdEngine._decline_reason`.
- **An engine does not propose its own plans.** Which configs of an engine are
  worth running, and in what order against the backend's, is a comparison only
  a party with the whole picture can make -- an engine cannot see its siblings,
  and neither side of the FROST/backend split can place the other. That
  judgment lives in the family's `heuristics.recommend`; the engine's job is to
  say whether a config it is HANDED is servable (`check_support`) and to build
  it. `PlanConfig.knobs` reaches `build_plan` verbatim, which is what makes an
  autotune result replayable as `(engine_id, knobs)`.
- **`build_plan` runs once per (graph, plan)** at `build_plans()` time and the
  compiled artifact lives on the graph, so one engine instance is safely
  reusable across graphs.
- **What a runtime value cannot change belongs in a build-time table.** An
  operand's role and major, each output's shape rule and required alignment,
  which outputs are reductions -- all settled when the kernel compiled, and
  deciding them again per call is most of what a python execute path costs
  (measured: 40-50 -> 20-22 us for one gemm, across six flavors).
  `gemm/frost/recipe.py` is the worked example: one table, captured into a
  closure that loops over it flat. Even what the kernel's parameter list looks
  like is a table entry (`arg_plan`), which is why one loop serves every flavor
  -- a call path per flavor is how two of them disagree. That closure never
  raises and it is the ONLY thing that launches: what it refuses goes to a
  checker that reads the same table, names the rule and raises without running
  anything, and a graph it cannot serve at all is declined at `check_support`.
  A second executor kept for diagnostics is still a second answer to what the
  graph computes, and a differential between two readings of one plan cannot
  catch a misconception they share.
- **`ExecutionContext` carries handle, stream and workspace explicitly.** No
  engine may hard-code a stream, reach into private graph state, or allocate
  hidden workspace. `uid_to_data` is the caller's variant pack (tensor uid ->
  device buffer), exactly as the classic backend receives it.
- **The pack's vocabulary is `index` and `OperandBuffer`,** and the two are not
  the same thing. `pack.index_of(tensor_or_uid)` gives an operand's POSITION in
  the pack; `pack.operands(indices)` turns positions into `OperandBuffer`s --
  one caller buffer described (pointer, shape, stride, dtype), non-owning, and
  itself a DLPack producer. An engine resolves positions once at first execute
  and asks for buffers per call.

`python/cudnn/gemm/frost/engine.py` is the worked example, deliberately thin:
`check_support` delegates to `probe_supported` and
`build_plan` wraps `build_gemm_plan(graph)` in a `CompiledPlan`
whose `execute` keys the kernel's own operands out of the variant pack by uid
and validates the caller's workspace. All the analysis and codegen stayed in
`graph_analyzer.py` / `compiler.py`; the engine file is only the contract
around them.


## Where things live

Engine code lives with its operation under `python/cudnn/<op>/`. The frost
directory holds only the shared kernel-authoring framework -- no dispatch, no
op code, ever.

```
python/cudnn/
  engines/                      the dispatch mechanism (not FROST-specific)
    manifest.py                 the static engine table: which engines this
                                build ships, matched by a coarse node-type key
    engine_ids.py               the flat id space and its segments
    base.py                     BaseEngine / PlanConfig / CompiledPlan /
                                ExecutionContext / resolve_node_buffers
    heuristics.py               rank(graph, engines, backend_plans, modes) --
                                the one entry point; delegates to the family's
                                own recommend() (cudnn/<op>/<pass>/heuristics.py)

  frost/                        kernel-authoring framework ONLY
    template_loader.py          (path, TemplateParams) -> uniquely-named
                                kernel module
    launch_facts.py             what a direct-call entry states about the
                                kernel it launches per row count: the symbols
                                of its compiled forms, the form as plain data,
                                the launch shape (kernel_symbols_for /
                                form_for / launch_shape_for on the entry)
    init_order.py               the order of a direct-call entry's launches
                                behind the initialization of the buffers an
                                entry allocates for itself (pending_of /
                                record / order_behind)
    tile_dsl/                   shared CuTe-DSL primitives (barriers, TMA,
                                MMA, softmax pieces, masks, row reductions).
                                Import by dotted path:
                                cudnn.frost.tile_dsl.<module>

  sdpa/                         ALL sdpa engines, every arch / pass / phase
    graph_analyzer.py           facts extraction: graph.nodes -> SdpaGraphFacts,
                                engine-agnostic, parsed once per graph, cached;
                                plus the shared variant-pack binding helpers
    fwd/
      engine.py                 BaseEngine wrappers + the engine-id offsets
      engines.py                Capabilities + EngineSpec table + SdpaFwdKnobs
                                + mismatch/analyze_for/build
      api_dsl.py                DSL adapters (APIBase). Arch-free filename:
                                APIs differ by PASS (fwd vs bwd), never by
                                sm version or head dim
      config_sm90.py            TemplateParams + flavor picker + the D512
                                envelope check + raising validation
      config_sm100.py           TemplateParams + per-geometry Cfg + raising
                                validation
      config_sm120.py           TemplateParams + supported SM120 tile/layout
                                vocabulary + raising validation
      kernels/                  one package per ARCH LINE; everything below
                                an arch package is owned by that arch alone
        sm80/f16_k_prefetch/          SM80 K-prefetch half body (D_QK <= 192,
                                      D_V <= 128; explicit engine)
        sm80/d256_kv_prefetch/        SM80 D256 K+V-prefetch body (qwen envelope;
                                      explicit engine)
        sm80/wide_cooperative/        SM80 wide-head cooperative body (wide512 /
                                      mla576 envelopes; explicit engine)
        sm90/f16_three_wg/            the D512 body: one 64-row tile over
                                      three warpgroups, every D up to 512 on
                                      native 128/256/512-column storage
        sm90/d64_f16_one_wg/          the D512 body's exact dense D64 subset
        sm90/d128_f16_multi_q/        dedicated exact D128: 128-row tile, two
                                      64-row compute warpgroups
        sm90/_common_hopper.py        SM90-only tile / reduction / softmax helpers
        sm100/d256_f16_lookahead/kernel.py
        sm100/d256_f16_swap_ab/kernel.py      decode-shaped alternate of the d256 flavor
                                      (S_q x packed heads <= 16 rows; swap-AB tile)
        sm100/d512_f16_role_split/kernel.py
        sm100/split_combine.py        the split-KV reduction pass
        sm107/d128_fp8_multi_q/kernel.py     Rubin siblings (dense K=64 MMA, desc v1)
        sm107/d256_f16_swap_ab/kernel.py      the d256 decode tile's Rubin sibling (same
                                      swap-AB body; config_sm107.make_cfg_d256_decode)
        sm120/f16_general/            general SM120 template (d <= 256; explicit engine)
        sm120/d256_f16_all_compute/   d256 flavor (explicit engine)
        sm120/d512_f16_paired/        d512 / d576 flavors (explicit engine)
        sm120/fp8_general/            general SM120 FP8 template (d <= 256; explicit engine)
        sm120/mxfp8_general/          block-scaled MXFP8 template (d <= 256; explicit engine)
        sm120/d512_fp8_paired/        d512 flavor for FP8 (explicit engine)
        sm120/d512_mxfp8_paired/      d512 flavor for MXFP8 (explicit engine)
        sm120/_common.py              SM120-only warp-level primitives
        _common_blackwell.py      SHARED by sm100/ + sm107/ (cc 100-119), so it
                                  sits ABOVE both rather than inside either
        thd_helpers.py            SHARED by sm90/ + sm100/ + sm107/ + sm120/
    bwd/                        same shape, its own api_dsl.py / engines.py /
                                config_sm*.py
      kernels/                  one package per ARCH LINE, like fwd/
        sm80/f16_two_subgroup/kernel.py  one directory per explicit engine body
        sm100/d512_f16_role_split/kernel.py       stage 2 of the large-head-dim chain
        sm100/d256_mxfp8/dq.py        ported MXFP8 kernel classes (+ dkdv,
                                      masks, common, sf_repack)
        sm107/d256_f16_4x1/kernel.py       Rubin d256 bf16/fp16 main kernel (dV in
                                      TMEM, dS to a kv-major GMEM workspace)
        sm107/d256_fp8/kernel.py       its per-tensor FP8 E4M3 twin (e4m3 dS into
                                      the fp8 K64 GEMM arm; a bf16-dS twin for A/B)
        sm120/f16_fused/kernel.py     fused SM120 main kernel
        sm120/bprop_chain_f16.py      the SM120-only part of its launch chain
                                      (dq2k, converts)
        bprop_chain_common.py     SHARED arch-neutral chain kernels (dot,
                                  GQA reduce, dsink, fold_quant): sm120/
                                  re-exports them, the sm100 / sm107 chains
                                  import them
        bprop_matmul_blackwell.py SHARED stage-3 GEMM: codegen targets span
                                  SM100/SM103/SM107/SM110, so it sits ABOVE
                                  the arch packages like _common_blackwell.py
        thd_helpers.py            SHARED by sm80/ + the sm100 chain

  gemm/frost/                   engine.py + graph_analyzer.py + the arch-neutral
                                layer (recipe, tile_config, kernel_registry ...);
    graph_analyzer.py           SHARED dense/MoE builders and per-analysis metadata
    compiler.py                 SHARED executors, launch arguments, source cache,
                                buffer validation and workspace helpers
    epilogue_codegen.py         SHARED pointwise DAG, auxiliary addressing,
                                casts, stores and row-quantization emitters
                                Both files become the active arch tree's module
                                on first import, retaining the shared helpers
                                (arch_family.py selects the tree from the GPU or
                                CUDNN_FRONTEND_GEMM_ARCH_FAMILY)
    sm100/                      compiler.py + epilogue_codegen.py
                                + kernel_templates/ (sm100_*, sm103_*)
    sm120/                      compiler.py + epilogue_codegen.py
                                + kernel_templates/ (sm120_*)
    kernel_templates/           SHARED by both trees (the split-K reduction), so
                                it sits above them like thd_helpers.py does
    tile_helpers.py             SHARED device helpers: tile/group mapping, TMA
                                gather and descriptor operations, plus the
                                SM100-only tcgen05 compatibility wrappers;
                                imported directly, never rendered as a kernel
```

Dense and grouped GEMM analysis share one epilogue DAG builder in
`gemm/frost/graph_analyzer.py`. Architecture-specific resource accounting,
support checks and kernel scheduling remain in each source family.

Two levels under the pass directory, always. **Arch is the one coverage axis
that may be a directory** — `kernels/sm<arch>/` — because it partitions the
kernels into disjoint sets that never run on the same device, and because the
arch lines are separately owned: a Rubin change cannot touch an SM100 file if
the two live in different directories. Every OTHER axis (phase, head dim, dtype
family) stays in the filename and the engine name:
`<phase>_d<dim>_<dtype-family>.py`. A dimension may be omitted when one kernel
implementation covers multiple dimensions.

A module SHARED across arch lines lives at `kernels/` level, not inside one
arch's package (`_common_blackwell.py`, `thd_helpers.py`) — so the directory a
file sits in always names its only owner, and a file inside `sm107/` can be
changed without asking who else imports it.

A new reader should be able to list `sdpa/fwd/kernels/*/` (or
`sdpa/bwd/kernels/*/`) and see the whole coverage matrix on one screen.

As a layer stack (each layer talks only to its neighbors):

```
+----------------------------------------------------------------+
| user code             pygraph build, create_execution_plans,    |
|                       select_plan / deselect_engines, execute   |
+----------------------------------------------------------------+
| cudnn/engines/        manifest (what exists, and which family   |
|                       a graph belongs to) + rank (delegates to  |
|                       the family) + BaseEngine / PlanConfig /   |
|                       CompiledPlan                              |
+----------------------------------------------------------------+
| engine modules        one per op + pass (cudnn/sdpa/fwd,        |
|                       cudnn/gemm/frost): facts analyzer,        |
|                       Capabilities/EngineSpec, knob vocabulary, |
|                       lower(), APIBase adapter,                 |
|                       TemplateParams -> Cfg                     |
+----------------------------------------------------------------+
| kernel templates      CuTe-DSL sources; frost/template_loader   |
|                       makes one specialized module per          |
|                       TemplateParams                            |
+----------------------------------------------------------------+
```


## The flow, end to end

What each line of the lifecycle actually does, across the layers:

```
user code                       cudnn/engines                    engine module (cudnn/sdpa/fwd)
---------                       -------------                    -----------------------------
import cudnn                    nothing imported: the manifest
                                is strings and ints

g.sdpa(...)                     (nothing -- graph.nodes
                                records the op natively)

g.create_execution_plans([A])   family_for(graph): node types
                                  -> 0 or 1 families
                                _freeze(); _attach_facts()  --> analyze(graph) -> facts
                                                                  (parsed once, on the graph)
                                instantiate(family): import --> FrostSdpaFwdEngines()
                                  NOW, ids handed in
                                graph.backend_plan_entries()
                                  -> the backend's own ranked
                                     (engine_id, knobs), one
                                     create_execution_plans
                                     per heur_mode, tagged
                                rank(graph, engines,
                                     backend_plans, modes)
                                  -> resolve_heuristics()   --> recommend(kind, facts, offered)
                                                                  [+ BACKEND marker per shard]
                                                                  mismatch(capabilities,
                                                                    facts, knobs) per cell
                                  -> ONE ranked list = graph.plans

g.select_plan(i)   (optional)   pin index i; the walk is strict

g.check_support()               the selected entry's engine
                                re-affirms                  --> check_support(graph)

g.build_plans()                 walk from the selected index;
                                a decline advances (unless
                                pinned), else finalize
                                build_plan(graph, cfg, ctx) --> lower(spec, facts, knobs):
                                                                  TemplateParams =
                                                                    facts-derived semantics
                                                                    + knob choices
                                                                  load_template(path, params)
                                                                    -> specialized module
                                                                  module.compile(shapes)
                                CompiledPlan cached on graph      (CuTe JIT)

g.get_workspace_size()          CompiledPlan.get_workspace_size()

g.execute(vp, workspace)        ExecutionContext(handle,
                                stream, workspace)          --> resolve variant pack
                                                                -> kernel launch
```

And the same flow as data (which record feeds which decision):

```
                static, per engine          per graph, cached
                Capabilities                SdpaGraphFacts <--analyze-- graph.nodes
                       \                       /
                        v                     v
  SdpaFwdKnobs ------> mismatch(capabilities, facts, knobs)
  (PlanConfig.knobs)        |
                            +-- reason string --> the engine declines
                            |                     (NotImplementedError)
                            +-- None (eligible) --> lower(spec, facts, knobs)
                                                        |
                                                        v
                                             TemplateParams (frozen)
                                                        |
                                          load_template(path, params)
                                                        |
                                                        v
                                    specialized kernel module (one per params)
                                                        |
                                             module.compile(shapes)
                                                        |
                                                        v
                                     executor(variant_pack) -> kernel launch
```

Reading the two diagrams together: everything left of `lower()` is cheap and
compile-free (facts extraction plus field comparisons -- safe to run on every
graph, which is why `recommend()` may run it for every cell); everything right
of it is the expensive JIT, reached only at `build_plans()` for the entry the
walk lands on. The records travel one way: facts and the plan's knobs feed
eligibility; eligibility plus the engine's defaults produce TemplateParams;
TemplateParams produces exactly one specialized module.


## Eligibility: Facts, Capabilities, Knobs, TemplateParams

Four records with distinct jobs:

| record | describes | one entry is | lifetime |
|---|---|---|---|
| `SdpaGraphFacts` | what the graph asks for | a single concrete value ("this graph is bf16") | per graph, runtime |
| `Capabilities` | what one ENGINE can serve | an acceptance set or rule ("dtypes = {fp16, bf16}", "skv % 128") | static, per engine row |
| knobs (requested) | tuning the plan carries | one requested value per knob | per `PlanConfig` |
| `TemplateParams` | how one template instance compiles | one chosen value per compile-time switch | per compiled template |

**Facts** (`graph_analyzer.analyze`) describe what the graph asks for:
geometry, dtype, masks, sink/THD/stats, requested features (bias, dropout,
paged KV, ...). Extraction never judges supportedness. A malformed graph (K/V
shape mismatch, padding mask without seq_len_kv, ...) sets `facts.invalid` and
every engine refuses. `analyze` returning `None` means "not my operation".
Parsed once per graph and cached (a weak-keyed cache), so N engines of an op
share one parse.

**Capabilities** (`fwd/engines.py`) declare, in the same vocabulary, the
envelope one ENGINE can serve -- including the tuning-knob domains it honors.
An engine is a lowering strategy that may span several kernels (and several
engines may share a kernel); its row declares what its lowering can actually
deliver.

**The eligibility check reads both facts and the plan's knobs:**

```python
def analyze_for(spec, graph, knobs=None):
    facts = ga.analyze(graph)
    if facts is None:
        return None, "graph is not a single sdpa() forward node"
    return facts, mismatch(spec.capabilities, facts, knobs)
```

Both checks run before any compile, field by field, returning the first
human-readable reason the engine cannot serve the request (or `None`). The
engine turns a reason into a decline:
`raise NotImplementedError(f"{self.name}: {reason}")`. Engines with different
feature envelopes (one has paged-KV, another has sinks) are just different
rows; there is no shared if-ladder that must know about every engine.

**TemplateParams is the output of a successful match, not an input.** After
the check passes, the engine's `lower` hook assembles the frozen record the
loader injects into the kernel template: graph-derived semantics plus knob
choices (requested values where given, engine defaults otherwise). The
architecture config's validation (`config_sm100._validate_params` /
`make_cfg_*`, `config_sm120.validate_params`) re-validates that record and
raises `ValueError`, but that is a backstop: reaching it means a
`Capabilities` row is dishonest, not that a user did something wrong.

### Feature interactions: the box and the notches

Field-wise capabilities describe an axis-aligned box in feature space (the
product of per-axis sets: dtypes x masks x layouts x ...). Real support
surfaces are almost boxes, with NOTCHES cut where feature conjunctions break
(bottom-right + SWA; THD + stats; a future mxfp8 + SWA + dropout). Both are
expressible, with one discipline separating them:

- The box is pure data: per-axis fields on `Capabilities`. Covers most of the
  surface; adding an engine is writing a row, not logic.
- A SET-valued axis gets a model of its own when "unmentioned" would mean "no":
  the mask band is decided through `cudnn/sdpa/band.py` -- the graph's
  `BandFacts` (left bound present, right mode unbounded / causal / finite-right,
  top-left or bottom-right anchor) against the row's `Capabilities.band`
  (`BandSupport`). The legacy mask flags stay the declaration spelling and are
  mapped onto that set once, in `Capabilities.__post_init__`; a row that serves
  only unmasked graphs, or only a causal diagonal, says so instead of leaving an
  axis to default (one coupling is expressible: `window_right`, the right modes
  a left window pairs with), and the matcher asks every axis in both directions so an
  unset graph flag cannot bypass a restricted claim. See the
  [SDPA support reference](../sdpa/frost/support/README.md).
- A notch is a rule in `mismatch()` gated by a conjunction flag on the row
  (e.g. `padded_stats: bool` — padding mask + generate_stats needs the
  per-batch LSE trim). The matcher encodes the SHAPE of the interaction once;
  each engine's row supplies the VERDICT. When a future
  kernel supports the conjunction, flip its flag -- never edit the matcher.
  This is what keeps interaction checks from regressing into a per-engine
  if-ladder: shared code may know about kinds of interactions, never about
  specific engines.
- Escape hatch for a truly one-engine oddity (if one ever exists): an optional
  `extra_mismatch(facts, requested) -> reason | None` hook on its
  `EngineSpec` -- engine-local code, same reason-string contract, still run
  before lowering so the "ValueError past eligibility is a capabilities bug"
  rule holds. Not built until a constraint needs it.


## The knob channel (no global enum)

The C++ backend forces one global `knobType_t` enum on every engine of every
op -- an ABI constraint, not a design ideal. Here knobs are scoped at three
levels, with no shared vocabulary at all:

- **Vocabulary per operation.** Each op defines a typed, frozen dataclass:
  `cudnn.sdpa.fwd.engines.SdpaFwdKnobs(sched_policy=None, tile_m=None,
  tile_n=None, cga=None, pack_gqa=None)`, where `None` means "no
  preference". SDPA's knobs cannot collide with GEMM's; fields have real
  types instead of enum-plus-int64.
- **Domains per engine.** Each `Capabilities` row advertises the values its
  lowering honors: `sched_policies = {NATURAL}`, `tile_ms = {128}`,
  `tile_ns = {128}`, `cgas = {2}`, `pack_gqas = {False}`. Two engines of the
  same op may honor different subsets.
- **Per plan, not per graph.** A knob set rides on `PlanConfig.knobs`, so a
  tuning choice is part of the plan's identity: a family that wants several
  tunings ranked emits several `PlanConfig`s from `recommend()`, each with its
  own knobs, and the caller picks one with `select_plan(i)`. The knobs reach
  `check_support`'s `mismatch()` and then `build_plan` verbatim, and each
  distinct `TemplateParams` compiles into its own module, so two graphs in one
  process can run different tunings of the same engine.

**A recommendation always names a CONCRETE config.** `recommend()` fills every
knob axis on which the cell declares a domain; `None` means the capability row
declares no domain at all, so there is nothing for the engine to honour. It
never means "engine, pick for me" -- that reading is what let the same choice
be made twice, once in the ranking and once inside the adapter, and drift.

**There is no user-facing knob setter yet.** The old
`graph.set_engine_knobs(...)` was part of the deleted monkey-patch layer and
has no replacement. The plumbing that makes a request expressible is in place
(`PlanConfig.knobs` -> `mismatch()` -> `lower()`); what is missing is the
user-facing producer.

**A knob is honored or the engine is ineligible -- never silently degraded.**
The SM100 half-precision D128/D256 THD decoders honor the existing
`SCHED_POLICY` values 0/1/2 over the live work list: NATURAL visits ascending Q
blocks within each head, LPT visits descending Q blocks across heads, and
LPT_L2 keeps a KV-sharing head group together while reversing its Q blocks.
The kernel reads current GPU lengths, so the same policy handles full and
prefix requests under a retained capture without a host length read,
additional setup launch, or replan.

For D256, Heuristic A prefers LPT only for SM100 BF16 exact-D256 paged THD bottom-right
causal attention without a left window, single-sequence full-prefill
envelopes with 8/1 heads at 4K–16K or 16/2 heads at 2K–16K, page size 16/128,
and no sink or epilogue gate. Requesting Stats does not change this preference.
That plan keeps LPT when its live lengths become prefix chunks; it does not
switch policies at the full/prefix boundary. Other D256 THD defaults stay NATURAL.
The separate D128 THD PackGQA/LPT preference is preserved.
This changes scheduling within FROST, not engine placement, and adds no new
scheduler policy value.

If a kernel cannot run the requested scheduler policy, the answer is "this
engine cannot serve this plan", not "ran with a different policy". A knob
object of the wrong operation's type is rejected outright.

Generic discoverability survives without the enum: knob domains are ordinary
dataclass fields on `Capabilities`, so "list every engine and the knobs it
honors" is a `dataclasses.fields()` walk over the spec table.


## Engines are lowering strategies, not kernels

The engine-to-kernel mapping is many-to-many by design:

- One engine serves several dtypes through one template: the d512 engine
  lowers fp16 and bf16 graphs to `sm100/d512_f16_role_split/kernel.py` with different
  TemplateParams.
- One engine can drive several kernels: `EngineSpec.lower` is a hook
  `(spec, facts, knobs) -> executor`. The default (`lower_dsl_prefill`)
  compiles one template, but an engine may pick between kernels (decode vs
  prefill by S_q) or chain launches -- the THD path already runs an
  O-descriptor builder kernel before the main one.


## Heuristics are per operation

`cudnn/engines/heuristics.py` is the single entry point, and it decides
nothing:

```python
def rank(graph, engines, backend_plans, modes=None) -> List[PlanConfig]:
    family = manifest.family_for(graph)
    recommend = manifest.resolve_heuristics(family)   # the family's own rules
    facts = graph._facts_for(manifest.resolve_analyzer(family))
    offered = {e.name: e.engine_id for e in engines if accepts(e, graph)}
    return _assemble(modes, lambda kind: recommend(kind, facts, offered), backend_plans)
```

Ranking knowledge is op-specific -- what makes one SDPA engine beat another
(seqlen regime, GQA ratio, causal fraction) is meaningless for GEMM -- so it
lives in `cudnn/<op>/<pass>/heuristics.py`, the analogue of the C++ per-op heur
files such as `jit_engine_heur_sdpa.cpp`. A family that declares no
`heuristics` hook falls back to one default plan per accepting engine, ahead of
the backend's.

The family is the smallest scope that can rank, and that is the whole reason
this seam exists rather than an engine-side `propose_plans`:

- **`recommend(kind, facts, offered) -> [PlanConfig]` names the family's own
  configs, best first,** for `kind` `"A"` or `"FALLBACK"`; `_assemble` builds one
  block per requested mode from it.
- **It places BOTH sides through one marker.** The list may hold `BACKEND`
  (`cudnn.engines.heuristics.BACKEND`) once: the backend's own ranked block for the mode
  goes there, so the family says, per shard, whether its configs lead or
  follow. `sdpa/fwd/placement.py` holds the benchmark-driven, tunable policy;
  `test_sdpa_fwd_placement.py` checks the hook contract with synthetic verdicts.
  Performance rankings are evaluated offline. No marker = ours first.
- **Each mode contributes a block, and the blocks concatenate** in the caller's
  order. `[A, FALLBACK]` therefore puts every tuned candidate -- both sides' --
  ahead of every fallback.
  - **A**: candidates worth running, best guess first, runners-up behind it for
    a caller that autotunes.
  - **FALLBACK**: the config expected to build where mode A's choice may not.
    Nothing here is chosen for speed.
  - **OPENSOURCE**: mode A without the backend's recommendation -- these cells
    ARE the open-source implementation. Combine it (`[OPENSOURCE, A, FALLBACK]`)
    to measure coverage: a graph that ends up on a backend plan is one FROST
    does not cover.
  - **B**: answered as A until a family has a wider search to give.
- Knob precedence: **user request > heuristic proposal > engine default** --
  same rule at every level: a proposal outside the engine's `Capabilities`
  domain is a heuristic bug; a request outside it makes that plan ineligible.


## Opsets: graph-to-operation mapping is implicit and multi-valued

The C++ backend maps each graph to exactly one opset (a central pattern
matcher with precedence), and engines register against opsets. There is no
opset enum here, deliberately -- the same reasoning as the knob enum:

- **In code, an opset is one module** (op + pass granularity):
  `cudnn.sdpa.fwd.engines` is the SDPA-forward opset, `cudnn.gemm.frost` the
  GEMM one. A manifest row points at it; the module is imported only when the
  coarse key matches, so the DSL import cost is paid by the graphs that might
  use it and nobody else. (GDN, GDN-2 and KDA are single-node ops with no
  backend lowering at all: their FROST engines are the only way to execute
  them, and they are rows like any other.)
- **Each op's analyzer IS its pattern matcher.** `analyze()` returning facts
  means "this graph is an instance of my operation"; returning `None` means
  "not mine". Membership is a predicate the op owns, not an entry in a central
  table someone must maintain. The manifest's node-type key does NOT overrule
  it -- it only decides whether the question is worth an import (see "The
  coarse key is a NECESSARY condition"). The per-op facts cache keeps this
  cheap: N engines of an op share one parse.
- **Multiple ops may claim one graph.** Nothing prevents two ops' analyzers
  from both matching (a matmul graph claimed by gemm engines and by a future
  fused-epilogue op's engines). This is coherent because a FROST engine's
  `build_plan` executes the ENTIRE graph: a claim is a complete alternative
  execution strategy, never a partition -- so claims compete, they cannot
  conflict. All claims land in the same flat ranked list, resolved by the
  family's `recommend()`, with `select_plan` / `deselect_engines` as the user's
  overrides.
- **Today a graph belongs to at most ONE family**, so no cross-op comparison
  arises: `_ANCHOR_NODE_TO_FAMILY` names one family or none. When two families
  can claim one graph, they must return a common currency -- estimated cost --
  rather than resolving by precedence (that is the opset enum reborn). The
  shape (flat manifest, whole-graph claims, per-family rankers with comparable
  scores) is what must not regress.


## Engine naming

```
sdpa_<pass>_<phase>_sm<arch>[_d<dqk>[x<dv>]][_<quantization>]

sdpa_fwd_prefill_sm100_d512
sdpa_fwd_prefill_sm100_d256
sdpa_fwd_prefill_sm100_d128_fp8
sdpa_fwd_prefill_sm120
sdpa_fwd_decode_sm100_d256          (future)
sdpa_bwd_sm100_d128
```

- The name is what `get_plan_name_at_index()` reports and what
  `deselect_engines()` matches on (substring), so it is user-visible API: do
  not rename a shipped engine.
- dtype is deliberately NOT part of the name: one cell's engine serves every
  dtype its kernel handles (fp16 and bf16 today, via `Capabilities.dtypes`),
  so users do not switch engine strings when they flip precision. A
  quantization suffix (`_fp8`, `_mxfp8`) marks a genuinely different kernel,
  not a dtype flip.
- `sm<arch>` may name an architecture FAMILY (`sm120` = SM120 + SM121) when
  one row serves several compute capabilities. The row's `Capabilities.arches`
  set is the source of truth for exactly which; the name never enumerates
  minors.
- Head dimensions never appear in engine names: one engine per
  arch x dtype family accepts a DOMAIN of dimensions and its lowering picks
  the kernel flavor (the smallest native shape covering the graph).
  `Capabilities.d_shapes` (native flavor shapes) plus `d_pad_multiple`
  (envelope alignment; 0 = exact shapes only) are the source of truth for
  that domain.
- No version counters. If a genuinely distinct second engine ever serves the
  same cell, give it a descriptive variant suffix (e.g. `_cga4`), not a number.
- Names are for humans; `engine_id` is for machines. Pin by index
  (`select_plan`) or replay by id -- never by parsing a name.
- `cudnn.sdpa.fwd.engines.engine_name(arch=..., fp8=..., mxfp8=...)` computes
  the family names (test/user convenience).


## Kernel templates and TemplateParams

Compile-time kernel parameters travel as a frozen `TemplateParams` dataclass
(graph-derived semantics + chosen knob values). The shared loader
(`frost/template_loader.py`) executes each kernel template into a
uniquely-named module per `(path, params)`, injecting them as the module
global `FROST_TEMPLATE_PARAMS` before the body runs. Multiple parameter sets
coexist in one process; nothing is reloaded, nothing is popped from
`sys.modules`, no `sys.path` entries are added, no environment variables are
read or written.

A kernel template:

- imports shared primitives by dotted path
  (`from cudnn.frost.tile_dsl.mma import mma_ss`) -- never via `sys.path`
  manipulation or bare top-level names;
- builds its config once at import:
  `PARAMS = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())` then
  `CFG, _TMA = make_cfg_d<dim>(PARAMS)` -- the plain-import default keeps
  `python kernels/<file>.py` (standalone benchmark) working;
- treats `CFG.*` fields as compile-time constants (`cutlass.const_expr`,
  `cutlass.range_constexpr`) so each parameter set traces to specialized code;
- exposes `compile(b, qh, kh, sq, skv) -> callable` with an `@lru_cache`
  (per-shape cache; the per-parameter split already happened at module load).

Asserts:

- Anything derived from user input raises `ValueError` inside `make_cfg_*` --
  never a module-level `assert` (stripped under `python -O`, and an
  import-time crash is undebuggable from the frontend).
- Hardware-invariant geometry checks in a template use a raising helper (see
  `_require` in `sm100/d512_f16_role_split/kernel.py`) and must be unreachable for any
  parameter set the engine's capabilities admit.
- Never `assert api.check_support()` -- it raises on failure and the assert is
  stripped under `-O`; call it plainly.


## LayerNorm-prologue dual GEMM

`gemm/frost/ln_prologue/` owns the parameter validation, geometry and launch
adapter for the SM100 and SM107 LayerNorm-prologue dual GEMM bodies. These are
specialized renderings beside the host module, rather than entries in the
ordinary GEMM template registry. Preserve matching kernel protocols in both
`sm100_dual_gemm.py` and `sm107_dual_gemm.py`; their architecture constants and
resource limits differ.

The operation normalizes each activation row in FP32, rounds the normalized
operand to BF16, and computes value/gate GEMMs. Its epilogue applies biases,
`sigmoid(gate) * value`, the mask and any configured residual before the final
BF16 store. Masked or padded rows must store exactly positive zero through a
select. Multiplying a stale accumulator by zero does not satisfy that contract.
Statistics are written by pass zero. With `pairing="columns"`, weights are
interleaved so each 128-channel value block precedes its corresponding gate
block. With `pairing="accumulators"`, pass separate value and gate weight
tensors. Biases use the interleaved value/gate block order in both arms.

### Row-block tiling and tile order

A pair processes 256 rows. The host chooses power-of-two `kb` and `r_i` with
`r_i * kb == 256`. For scheduler row-block index `tile_m` and pair row `r`:

```text
ib = tile_m // n_kb
kb_idx = tile_m % n_kb
bi = ib * r_i + (r >> lkb)
k = kb_idx * kb + (r & (kb - 1))
```

Each CTA owns 128 of those rows. Loads zero-fill rows outside `bn` or `n_res`;
mask/statistics accesses and stores must also honor those bounds and `n_pad`.
The descriptor layout, swizzled LayerNorm accesses and MMA operand layout must
agree. The accumulator-pairing arm has two independently normalized operands
and its own output layout.

With `pass_order="major"`, pass is the scheduler's z-axis. With
`pass_order="interleaved"`, scheduler M encodes
`passes * row_block + pass`, and `_decode_pass` restores the two indices.
Every CLC consumer must use the same decode. Reordering work must preserve the
operation's arithmetic and output addressing.

### Stage ownership and LayerNorm reuse

| Barrier | Producer | Consumer / protected lifetime |
|---|---|---|
| `a_full` | CTA-local elected TMA lane | LayerNorm warps wait for A loads |
| `a_norm_full` | One elected lane per LayerNorm warp in both CTAs | Leader MMA waits for normalized A |
| `ab_full` | Elected TMA lane, counting both CTAs' B traffic | Leader MMA waits for B loads |
| `ab_empty` | Leader MMA commit with the pair multicast mask | TMA producers wait before reusing an operand stage |
| `acc_full` / `acc_empty` | MMA / epilogue warps | Protect accumulator production, drain and reuse |
| `clc_full` / `clc_empty` | Scheduler / consumer warps | Protect each scheduler response until every consumer finishes |

Before publishing normalized A through `a_norm_full`, every writing lane
performs the async shared-memory fence, the warp synchronizes, and the elected
lane issues the release arrival. Preserve the leader/follower arrival counts
and the corresponding waits. Fully masked work still commits completion so
the epilogue cannot wait forever. Accumulator loads must complete before TMEM
release or deallocation.

With `ln_once` enabled, one work item covers several N tiles and/or passes.
The A region holds `_A_SLOTS * _NK` immutable stages; LayerNorm runs once per
item, while the B ring, accumulator ring and epilogue remain per tile.
`_item_tile` decodes the item's subtile into N tile and pass. CLC is consumed
once per item. After the last K step of the last subtile, the MMA commits
`a_empty` to release the A slot; both CTAs drain all outstanding slots before
exit. A-region phases advance for each item and slot, rather than with the
B ring's per-tile cadence. Use `ln_once_a_slots` and `ln_once_b_stages_effective` for
the architecture-specific capacity decision.

### Register allocation and LayerNorm forms

The bodies assign epilogue, MMA, TMA, scheduler and LayerNorm warp roles.
Set `min_blocks_per_mp=1` on the launch for their `setmaxregister` requests to
take effect. The adapter defaults to zero; without the hint, ptxas can drop
the register split. Check the generated binary before claiming that a
toolchain honored the requests; do not infer effective register allocation
from source-level requests alone.

`sm100_register_form_unallocatable` declines the measured SM100 C7600 class:
register-resident LayerNorm with K at least `4 * K_STAGE` and a packed epilogue,
for every accumulator-pairing case, or a columns-pairing statistics writer
using `packed_hoist` / `packed_biasfold`. This gate does not apply to SM107.
Keep it a typed host rejection rather than allowing a later compilation error.

The register form retains row words between statistics passes. Shared-memory
forms re-read their unchanged stages; the accumulator-pairing re-read forms
require the MN-major prologue because transpose writes can overwrite another
lane's unread input. The `smem_rolled_tree` form changes the FP32 summation
order and requires its numerical checks; the other forms retain the existing
association. Packed epilogue variants keep the final mask select and their
declared rounding points. These choices do not justify changing barrier
counts, stage ownership or output layout.


## SM100 block-scale descriptor roots

The SM100 block-scale templates declare the scale-factor rings before the
data rings. Their non-versioned `Tcgen05SmemDesc.build` encoding has a 14-bit
start-address field in 16-byte units. A ring root at or above `262144` bytes
wraps into earlier shared memory. `advance_start_address` advances an encoded
descriptor without that root mask, so the restriction applies to the build
roots rather than every stage offset.

`sm100/compiler.py::_block_scale_smem_desc_roots` models each complete ring
in declaration order, with 1024-byte ring alignment and the template's actual
output-staging placement. Dense templates place output staging after the
rings; grouped templates place it before them. The compiler trims stage depth
until every build root fits, and rejects a configuration when even one stage
cannot fit. This check is separate from the target GPU's shared-memory budget.
More shared memory does not make a wrapped descriptor valid.

Keep the root model, declaration order and support gates consistent when
changing ring depth or adding distinct operands. The regression in
`test_block_scale_smem_layout_sm107.py` checks the source order and the
independent root model; source comments link this section instead of repeating
the encoding details.


## Releasing a shared-memory stage: `tile_dsl.consume`

A consumer that read a stage with ordinary shared-memory loads returns it
through this module, never through a bare arrive (`python/cudnn/AGENTS.md`
Rule 11 has the reason and what was measured).

```python
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero

@cute.kernel
def kernel(..., rz_arg: cutlass.Int32):            # the release-zero: one more kernel argument, last
    rz = release_zero(rz_arg)                      # once, at the top of the kernel
    ...
    w = stage.load(base, vector_size=4, alignment=16)
    consume_then_arrive(mb_empty[s], w, rz, pred=nvvm.elect_sync())
    ... w is used here, or later ...

@cute.jit
def host(...):
    kernel(..., cutlass.Int32(0)).launch(...)       # the only value ever passed
```

| Release | Call | Arrives as |
|---|---|---|
| local, every calling lane | `consume_then_arrive(mb, consumed, rz)` | `barrier.arrive` |
| elected lane | `consume_then_arrive(mb, consumed, rz, pred=nvvm.elect_sync())` | one predicated local arrive |
| counted | `consume_then_arrive(mb, consumed, rz, count=n)`, with or without `pred=` | `n` per arriving lane |
| peer CTA | `consume_then_arrive_on_peer(mb, peer, consumed, rz, pred=, release_cta=True)` | `mbar_arrive_on_peer` |
| scheduler slot credit | `consume_then_read_tile_id_arrive(mb, cga_size, consumed, rz)` | the predicated arm of `read_tile_id_arrive` |

Contract:

- **What it emits.** A wrapping 32-bit sum over every word of `consumed`, an
  AND with the release-zero, the result added to the barrier address, then
  the arrive of the chosen form. For W 32-bit words passed in `consumed` that is
  ceil(W / 2) + 2 integer instructions per release (12 for 20 words on
  `sm_100a`: nine three-input adds, one add, the AND, one multiply-add); no
  load, no store, no shared-memory word.
- **`consumed` is required** and may not be empty: every value the calling
  lanes loaded from the stage since they acquired it — scalars, vectors,
  register tiles, nested tuples; 64-bit values contribute both halves. Pass
  each loaded value once, and the loaded value itself: a value derived from
  another passed value (a difference, a negation, a checksum) can cancel the
  term it was computed from and leave that load unread without any error.
  `None`, an empty sequence, a Python number, a constant, a Boolean, the same
  value twice and a vector together with one of its elements are refused at
  trace time. One exception: fragments that are register operands of `mma`
  instructions may be represented by one final word of every independent
  accumulator chain they feed, since each `mma` reads all its operand and
  accumulator registers; a fragment split across two chains needs a word from
  each. It covers `mma` chains only, and the site keeps its disassembly proof.
- **The release-zero is a kernel argument** and the host of the same module
  passes the literal 0. Its only use in the kernel is `release_zero(arg)`,
  which rejects a Python number, a constant and a computed value; the forms
  refuse to trace when the argument already has another use. Never compare
  it, branch on it, assert or assume its value: a kernel that knows the value
  has no ordering left, without any error. A zero the toolchain can see (a
  literal, an inline-asm `mov`) removes the ordering the same way. A non-zero
  argument is undefined behaviour (the arrive lands on another word of shared
  memory); nothing in the kernel may test for it.
- **Lane ledger unchanged.** No form elects for the caller. Each arrives
  where and as often as its plain twin (`barrier.arrive`,
  `mbar_arrive_on_peer`, `read_tile_id_arrive`): init counts do not move when
  a site changes over.
- **Elected arrives take `pred=`.** Every calling lane computes the address;
  one predicated arrive fires. Keep the call out of a lane branch: the
  unconditional sum in front of a predicated arrive is the measured form.
- **Scope.** The helper orders the calling lanes' own loads. A warp that
  loads releases through the helper itself; a release issued by another
  thread block than the one that loaded cannot be ordered this way. A release
  without an address operand (a CTA barrier in front of a refill, a peer
  send) is outside it: see Rule 11 for the two alternatives. Only the
  predicated lowering of the scheduler credit exists here; a kernel whose
  measurement prefers the branch arm of `read_tile_id_arrive` adds that arm
  with its own measurement.
- **Check a new call site** with `warm_stress.assert_release_dependence` on
  the rendering's PTX, by reading its disassembly (no load of the stage first
  read behind the arrive), and with `warm_stress.assert_warm_stress` on a
  shape that refills the stage (`test/AGENTS.md`).


## Handing data to another thread block through global memory: `tile_dsl.handover`

One thread block stores data to global memory with ordinary stores and another
block of the same grid loads it. Two blocks of a 1 x 1 x 1 cluster share no
mbarrier, so the pair is ordered through a counter word in global memory.

```python
from cudnn.frost.tile_dsl.handover import acquired_zero, poll_then_acquire, release_add

# writer: every lane that stored, behind its last store
release_add(word, async_reader=True)                 # async_reader: the reader is a TMA or bulk copy
# reader: a whole warp in converged control flow
count = poll_then_acquire(word, WRITING_LANES, warp_uniform=True)
row = row + acquired_zero(count, WRITING_LANES)      # what the loads are addressed from
```

| Form | Emits |
|---|---|
| `release_add(word, amount=1, async_reader=False)` | one add with release at GPU scope per lane, the previous value unused; with `async_reader`, `fence.proxy.async.global` in front of it |
| `poll_then_acquire(word, at_least, warp_uniform=False)` | relaxed loads until the word reads `at_least`, then one acquire load, whose value is returned; `warp_uniform` leaves the loop on a warp vote |
| `acquired_zero(count, adding_lanes)` | `count - adding_lanes`: 0 while exactly `adding_lanes` lanes add |

Contract:

- **The word is a counter.** It is cleared for every launch by a kernel in
  front on the same stream, every writing lane adds once and the reader waits
  for the number of writing lanes. No form elects, masks or counts for the
  caller: SUM(adding lanes) == the value waited for belongs in the barrier
  table beside the init counts.
- **The reader's loads take a value from the acquire load.** Add
  `acquired_zero` (or `tile_dsl.consume.consumed_zero`) to the address, the
  index or the stored word the loads are formed from; a TMA load is formed
  from its coordinates. A load whose address does not depend on the acquired
  value may be scheduled in front of it.
- **A writer never waits for its reader.** What the reader polls for is
  reached by its writer on a path without a poll; the poll has no time limit,
  so a table that names a reader without its writer hangs the launch.
- **Keep it off per-chunk paths.** The lanes' adds of one warp become one
  reduction behind one GPU-scope memory barrier, which drains the SM.
- **Check a new call site** in the disassembly: the last store, the proxy
  fence where one is asked for, one GPU-scope barrier and one reduction in
  that order; one acquire load behind the poll and the loads' address computed
  from it. `test/python/sdpa/frost/test_tile_dsl_handover.py` pins what the
  forms compile to.


## Reducing a row over one thread block: `tile_dsl.rowwise`

A row kernel launches one thread block per row -- a normalization, a per-row
quantization, a row argmax. Every thread reduces its own elements in
registers; `block_reduce` turns the one value per thread into one result in
every thread of the block: warp shuffles, one shared-memory word per warp, one
thread-block barrier, a second warp level.

```python
from cudnn.frost.tile_dsl.rowwise import WARP, block_reduce, slot_words

@cute.kernel
def kernel(cfg: cutlass.Constexpr, x: cute.Tensor, ...):
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % WARP                                  # the kernel's own two statements
    warp = tid // WARP
    alloc = cutlass.memory.SmemAllocator()             # ONE allocator; one slot array per reduction
    sum_slots = alloc.allocate_tensor(cutlass.Float32, cute.make_layout(slot_words("sum", cfg.WARPS)), byte_alignment=16)
    max_slots = alloc.allocate_tensor(cutlass.Float32, cute.make_layout(slot_words("max", cfg.WARPS)), byte_alignment=16)
    ...
    total = block_reduce(partial_sum, lane, warp, sum_slots, cfg.WARPS, kind="sum", order="ascending")
    amax = block_reduce(largest_magnitude, lane, warp, max_slots, cfg.WARPS, kind="max", order=None)
```

| `kind` | Value per thread | `order` | Result in every thread | Slot words |
|---|---|---|---|---|
| `"sum"` | the thread's partial sum | required, one of `SUM_ORDERS` | the row total | `warps` |
| `"max"` | the thread's maximum (usually of magnitudes) | `None` | the row maximum | `warps` |
| `"max_index"` | `(best value, its index)`, with `index_limit=` | `None` | the maximum and the lowest index that holds it | `2 * warps` |
| `"sum_pair"` | `(first partial sum, second partial sum)` | `"ascending"` | the two row totals, each with the bits `"sum"` returns for its value | `2 * warps` |

Contract:

- **The order of a sum is part of the bytes.** fp32 addition is not
  associative: the same partial sums paired in another order give a total that
  differs in the last bit on some rows. `order` has no default.
  `"ascending"` pairs the lanes of a warp with the shuffle offsets 1, 2, 4, 8,
  16, and the warp sums the same way with `+0` in the lanes past the warp
  count; it is defined for every warp count.
- **`"descending"`** pairs the lanes with the offsets 16, 8, 4, 2, 1; behind
  the barrier every lane loads the sum of warp `lane mod warps` and adds over
  the offsets `warps / 2 .. 1` (`5 + log2(warps)` shuffles, no zero is
  added). It serves a kernel whose bytes follow a reference that reduces in
  that order, and exists for a power-of-two warp count only: any other count
  is refused at trace time.
- **Two sums at one point are one call.** `kind="sum_pair"` reduces two
  partial sums per thread behind ONE barrier: lane 0 of each warp stores both
  warp sums (words `warp` and `warps + warp`), every thread issues the
  barrier once, and both second levels run behind it. Each total is the
  `"ascending"` tree of its own value -- the same additions in the same
  pairing as a `"sum"` call, so the bytes do not move. It is built for
  `"ascending"`; `"descending"` is refused at trace time. Two separate
  `"sum"` calls on values that do not depend on each other are not
  equivalent in the compiled kernel: nothing in front of the second call's
  barrier reads the first call's slot loads, so the compiler may place that
  read behind it (seen in the disassembly of the norm pair kernel on every
  target, with the read in front of the barrier in the PTX). A slot load
  left unread across a barrier is the shape `tile_dsl.consume` exists to
  rule out for refilled stages; the pair form removes the site.
- **A reduction that follows another consumes it.** Where a kernel issues a
  second `block_reduce` (a row maximum behind a row sum), the value lane 0
  stores for the second call must depend on the first call's result -- a
  maximum of values normalized by the row sum does. That store sits in front
  of the second barrier, and it is what keeps the read of the first call's
  loads in front of it.
- **An entry names its order.** A kernel that documents a byte contract states
  the order in its module text and at the call; moving a landed kernel to the
  other order is a numerical change with new goldens, never a refactor.
- **`lane` and `warp` are the caller's.** The kernel computes
  `thread index % 32` and `thread index // 32` itself and passes them in.
  Where those two values are computed is part of the caller's rendering: a
  helper that computed them would emit its lane mask where it is traced, which
  can be behind a dependent-launch wait the kernel placed in front of the
  reduction. Measured on the add + RMSNorm + quantize decode kernel
  (`norm/frost/kernel/add_norm_quant_decode_f16.py`), which takes its row
  total from `block_reduce(..., kind="sum", order="ascending")`: with its own
  two statements every form renders the cubin it rendered with the reduction
  spelled inline (`sm_100a`, `sm_103a`, `sm_107a`, `sm_120a`); with them at
  the call site 16 of its 45 `sm_100a` forms render another image, with the
  same output bytes.
- **Every thread, full warps, no warp-role branch.** A call emits one aligned
  thread-block barrier that all `32 * warps` threads issue once, and
  full-mask shuffles. The call sits under compile-time control flow only.
- **One slot array per call**, from the kernel's one allocator, at least
  `slot_words(kind, warps)` fp32 words. It is written once (lane 0 of each
  warp, before the barrier) and read once (behind it), so nothing releases it
  and `tile_dsl.consume` has no site. A second reduction on the same array
  would be a refill behind a barrier: give it its own array. A slot tensor of
  another type, or statically too small, is refused at trace time.
- **Maxima.** The fp32 warp maximum is one `redux.sync.max.f32` where the
  compile target is known to assemble it (compute capability 10.x) and five
  butterfly steps of `max.f32` on every other target; the two arms are
  bitwise equal on inputs without a NaN, up to the sign of a zero maximum
  that zeros of both signs hold. A NaN value is outside the contract. The
  lanes past the warp count hold `-inf`, the identity of a maximum, so a
  maximum of signed values is exact at every warp count.
  `"max_index"` returns the lowest index among the positions that hold the
  maximum; `index_limit` is a Python int above every index.
- **Refusals are trace-time `ValueError`s** raised in plain Python before any
  operation is emitted: an unknown kind or order, an order given to a
  maximum, a warp count outside 1 .. 32, a missing `index_limit`, a pair of
  sums in another order than `"ascending"` or with a value that is not a pair.
- **Check a new call site** by its rendering (the shuffle offsets in program
  order, one barrier, one slot store and load per reduction:
  `test_rendering_of_every_primitive` in
  `test/python/sdpa/frost/test_tile_dsl_rowwise.py` is the pattern) and by a
  bitwise reference of the tree it asked for
  (`test_block_sum_is_the_documented_tree`: three row classes that tell the
  two levels of the tree apart; `test_block_sum_pair_is_two_block_sums` for
  the pair), and, where the kernel holds more than one thread-block barrier,
  by its disassembly: every slot load is read in front of the next barrier.
  A kernel that adopts the primitive without a numerical change renders every
  form for every target before and after, with one explicit `PYTHONHASHSEED`,
  and compares the cubin md5.

The module also holds the row helpers of an eight-element-per-thread kernel,
each a composition of `tile_dsl.pointwise` and `tile_dsl.tma` helpers with the
element-to-byte order stated once: `row_load8(addr, dtype=)` (one 128-bit load
of eight 16-bit values, widened exactly; element `j` is the value at
`addr + 2 j` bytes; `dtype` is required, `BFloat16` or `Float16`: it decides
the decoded values), `row_store8_bf16(addr, values)` (nearest-even, one 128-bit
store), `row_store8_e4m3(addr, values, inv, clamp=)` (the E4M3 codes of
`values[j] * inv`, the code of `values[j]` in the byte at `addr + j`; `clamp`
adds one `min.xorsign.abs.f32` against 448 per element and changes no code)
and `fp8_dynamic_row_scale(amax)` (`scale = max(div.rn(amax, 448),
fp32(1 / (448 * 512)))` and `inv = div.rn(1, scale)`: the per-row FP8 scale
and its reciprocal, two IEEE divisions). The FP8 row quantization decode
kernel (`row_quantize/frost/kernel/row_quantize_fp8_decode_f16.py`) is these
helpers around one `block_reduce(..., kind="max", order=None)`.
A reduction that closes inside a warp uses
`lane_group_sum_ascending(value, lanes)`: the sum over each aligned group of
`lanes` consecutive lanes (a power of two in 2 .. 32), in every lane of the
group, by butterflies with the offsets 1, 2, 4, ... -- the balanced tree in
lane order, the first level of `block_reduce(..., order="ascending")` cut
at the group; no slot array and no barrier. The pairing is part of the
bytes (`tile_dsl.pointwise.lane_group_sum` pairs in the opposite order). The
gated RMSNorm + quantize prefill kernel
(`norm/frost/kernel/gated_norm_quant_prefill_f16.py`) sums each head of 128
with it: sixteen lanes of eight elements.
One helper serves a sixteen-element-per-thread kernel:
`row_store16_e2m1(addr, values, encode)` (the E2M1 codes of
`values[j] * encode` as one 64-bit store, the code of `values[j]` in nibble
`j`: the block of a 4-bit row that one block scale covers). The byte of that
block scale in the 128 x 4 layout of a padded `rows x columns` scale matrix is
`tile_dsl.sf_layout.sf_band_offset(row, column, atoms_per_band)`.


## Adding coverage, cheapest first

1. **New dtype an existing template already handles**: add it to the row's
   `Capabilities.dtypes`. **New geometry**: one new `EngineSpec` row plus its
   permanent `EngineSlot` in the family's manifest entry.
2. **New knob**: add the field to the op's knobs dataclass (`None` default),
   the domain to `Capabilities`, the check line to `mismatch()`, and the merge
   in `lower`. To make it reachable, teach the family's `recommend()` which
   value to name, and emit the runners-up behind it. Update the gating tests.
3. **New kernel (decode, fp8, new arch)**: write the template in
   `<op>/<pass>/kernels/` following the naming grammar; add its `make_cfg_*`
   to the config module (a new `config_sm90.py` for a new arch); add the spec
   row with an honest `Capabilities` and its id offset. `api_dsl.py` and
   `graph_analyzer.py` should not need changes.
4. **New pass (bwd)**: new `<op>/bwd/` with its own `api_dsl.py` (the tensor
   contract differs), reusing the shared analyzer facts and the loader; a new
   `BaseEngine` subclass and a new `EngineFamily` with a fresh id block
   (`FROST_SDPA_BWD_ID_BASE` is already reserved).
5. **New op**: new `python/cudnn/<op>/` with the same layers (analyzer facts,
   engines/capabilities, kernels), a `BaseEngine` subclass, and one
   `EngineFamily` in `cudnn/engines/manifest.py` naming its module, factory,
   slots, analyzer and heuristics -- plus its anchor node types in
   `_ANCHOR_NODE_TO_FAMILY`. There is no out-of-tree route; the manifest is the
   only way a python engine exists.


## The rules (read before changing anything)

1. **Facts never judge; capabilities never parse.** The analyzer describes,
   the engine rows accept or reject. If you find yourself writing an if-ladder
   that knows about specific kernels inside shared code, stop -- that logic
   belongs in a `Capabilities` row.
2. **Every kernel constraint appears in its engine's `Capabilities`.** A
   `ValueError` escaping a kernel template or `make_cfg_*` after the
   eligibility check passed is a bug in the capabilities row, and there must
   be a test for the constraint (accept AND reject).
3. **Decline with the typed exceptions only.** `NotImplementedError` /
   `cudnn.cudnnGraphNotSupportedError` mean "not mine" and advance the build
   walk; anything else is an engine bug and must propagate.
4. **`engine_id` is forever.** Append-only, never renumbered, never reused,
   always inside the block the manifest reserves for the family. Ranking may
   move a plan's position freely; it may never move its id.
5. **A knob is honored or the engine is ineligible.** Never substitute, never
   silently degrade. Precedence when heuristics land:
   user request > heuristic proposal > engine default.
6. **No global vocabularies.** Knob dataclasses are per operation; no shared
   enum, no shared registry of knob meanings; the manifest's node-type key is
   a filter, never an authoritative opset table.
7. **No environment variables for configuration.** The single flag that
   exists, `CUDNN_FRONTEND_ENABLE_FROST_ENGINES`, gates nothing but engine
   MATURITY (`opt_in=True` rows), and it is read in exactly one place
   (`engines/manifest.py`). It never tunes behaviour, selects a kernel, or
   changes a contract; parameters travel as typed dataclasses through the
   loader. What a graph may reach with the flag unset is declared per slot in
   that same table (`unlocked_by`, `required_numeric_note`,
   `pin_without_opt_in`), never by another variable.
8. **No monkey-patching and no import side effects.** The graph API is native
   Python (`graph.nodes` already records everything); engines are found by
   data, not by an import that mutates `cudnn.pygraph`. An engine module must
   be importable without side effects beyond defining its classes.
9. **No module-level asserts on anything a user could trip.** Raise
   `ValueError` in validation functions; keep `assert` for programmer
   invariants inside tile_dsl at most.
10. **One directory per implementation, under its arch.** ARCH is the only
    coverage axis that is a directory level of its own; each implementation then
    gets one directory holding its body (`kernel.py`), its declaration contract
    (`contract.py`), its fixed host (`host.py`) and, where needed, `config.py`
    (`kernels/sm107/d128_fp8_multi_q/kernel.py`). Head dim, dtype family and the
    pipeline shape go in the implementation directory name and the engine name.
    Contracts and helpers shared by several implementations of one arch stay at
    the arch level (`kernels/sm100/small_half_contract.py`); a module shared
    across arch lines stays at `kernels/` level.
11. **Identifiers are keyed by op geometry, not model names.**
    `make_cfg_d512`, not `make_cfg_dsv4`; model provenance goes in comments
    only.
12. **Tests gate everything.** New capabilities field -> accept and reject
    tests. New knob -> gating tests (in-domain, out-of-domain, wrong
    vocabulary). New engine -> a manifest test that the row exists and a
    frontend-integration test that it appears in `graph.plans` and runs when
    pinned. Mark test modules `pytest.mark.L0` -- the default pytest addopts
    is `-m L0` and unmarked tests silently never run. Run
    `pre-commit run --all-files` (black, 160 cols) before pushing.
13. **Keep this document true.** If code and this contract disagree and you
    change the code, change this file in the same commit.
14. **Coverage changes update the architecture support page.** A change to any SDPA
    `Capabilities` field that affects graph eligibility, or adding/retiring
    an `EngineSpec`, updates
    the affected section under [SDPA support](../sdpa/frost/support/README.md)
    in the same commit. Use its template and SM90 example to migrate a section
    from current source; label unreviewed scopes pending. The old tracker remains
    historical reference and receives no new development logs. Knob-domain-only
    changes are exempt; refactors still update moved links and engine identities.
    `python/cudnn/sdpa/AGENTS.md` **Rule S2** is canonical for the exact scope and
    is the number to cite in review.
15. **A stage that was read is released through `tile_dsl.consume`.** A bare
    arrive behind shared-memory loads of the stage it frees is not accepted
    in new or changed kernel code, even when every test passes
    (`python/cudnn/AGENTS.md` Rule 11); existing sites move over in follow-up
    changes.
16. **A direct-call entry orders its launches behind entry-owned allocations.**
    A buffer an entry allocates for itself (an output, a scratch) is initialized
    by stream work of torch's current stream at that moment: a zero-fill, a fill
    torch adds under deterministic algorithms, a write that stream still owes a
    recycled block. A launch on another stream is not ordered behind it. So an
    entry that allocates calls `cudnn.frost.init_order.record` right behind the
    allocation and its fills, before the tensors are stored where a launch
    finds them; and EVERY direct-call entry -- one that owns nothing too, its
    output can be another entry's buffer -- keeps `init_order.pending_of(device)`
    at construction and, in front of every launch and behind the truth test of
    those records, calls `init_order.order_behind` with the byte ranges the
    launch writes. A `torch.zeros` or `torch.empty` handed to a launch without
    it is not accepted in new or changed entry code, even when every test
    passes: the first launch of a newly compiled kernel has been observed to
    wait for the other streams and hides the missing order, a warm launch on
    another stream does not. The ordering makes ONE host wait: a captured
    launch that writes an allocation whose initialization is still pending
    waits for that one event before the launch (a capturing stream cannot wait
    for an event recorded outside the capture); it is set-up, bounded by what
    the allocating stream had queued, never replayed, and a caller avoids it
    by allocating before the capture and letting that work finish. An eager
    launch stream waits for the event whatever its raw handle, the allocating
    stream's too (a destroyed stream's handle can go to the next new one; on
    the allocating stream itself the wait is free). An accessor returns a copy
    of the entry's table. The test is a WARM launch on another stream than the
    allocation's, with that stream held behind pending work
    (`test/python/init_order_schedules.py`). On the helper today:
    `AddNormQuantDecode`, `AttentionPrepareDecode`, `AttentionGateQuantDecode`,
    `AttentionGateRowQuantDecode`,
    `NormPairQuantDecode`,
    `RowArgmaxDecode`, `RowQuantizeFp8Decode`; `SharedExpertDecode`,
    `RowQuantizeFp4Decode` (they allocate: record and order);
    `Fp8ProjectionDecode`, `SwigluFp4Decode`,
    `GatedNormQuantPrefill` (they own nothing: order).
    Not yet, to follow in a separate change: `GdnDecodeFused`, `GdnVerifyFused`
    (they allocate: record and order). Until then the caller orders (allocates
    on the stream its calls run on, or orders that stream behind the allocating
    one) every launch of one of `GdnDecodeFused`, `GdnVerifyFused` into an
    entry-owned buffer, its own or another entry's; and every launch of any
    other entry into a buffer `GdnDecodeFused` or `GdnVerifyFused` allocated.
