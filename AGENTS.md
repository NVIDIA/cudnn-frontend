# cuDNN Frontend — Agent Guide

cuDNN Frontend (FE) is a **header-only C++ library** plus a **Python package** (`nvidia-cudnn-frontend`, imported as `cudnn`) that wraps the cuDNN Graph API, and a growing set of open-source CuTeDSL kernels (SDPA/Flash Attention, MoE grouped GEMM fusions, fused normalizations).

Directory-specific guides: [include/cudnn_frontend/AGENTS.md](include/cudnn_frontend/AGENTS.md) (C++ library), [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) (Python API + OSS kernels), [test/AGENTS.md](test/AGENTS.md) (running tests), [samples/AGENTS.md](samples/AGENTS.md).

## Repository map

| Path | Purpose |
|---|---|
| `include/` | The header-only C++ library (CMake INTERFACE target `cudnn_frontend`). C++17. |
| `python/` | nanobind bindings (`python/*.cpp`, `python/pygraph/`) + pure-Python `python/cudnn/` package |
| `python/cudnn/<op>/` | Frontend-only OSS CuTeDSL kernels (GEMM fusions, grouped GEMM, BSA/DSA/NSA, SDPA) |
| `samples/` | C++ samples (Catch2 binaries `samples`, `legacy_samples`) and Python notebooks |
| `test/` | `test/cpp` (Catch2 binary `tests`) and `test/python` (pytest) |
| `benchmark/` | Standalone perf harnesses (SDPA training, norms, DSA, CuTeDSL fusions); each has a README |
| `tools/cudnn_repro/` | Standalone CLI that parses cuDNN logs into repro commands (own pyproject) |
| `docs/` | Markdown docs: `operations/` (graph and OSS API reference), how-to guides |
| `cmake/cuDNN.cmake` | Locates the cuDNN backend library (or reuses existing `CUDNN::` targets) |
| `skills/` | Agent skills (see [Agent skills](#agent-skills)) |

## Environment requirements

- NVIDIA GPU required for essentially all tests and samples (SDPA/OSS kernels need Hopper SM90 or Blackwell SM100+).
- CUDA toolkit (`nvcc`), cuDNN **9.x** backend (headers + libs), CMake ≥ 3.26, a C++17 compiler.
- If cuDNN or CUDA are not in default system locations, set `CUDNN_PATH` and `CUDAToolkit_ROOT` (both honored by CMake and `setup.py`).
- Python ≥ 3.10. `cudnn.backend_version()` gates many features at runtime (integer, e.g. 9.12.0 → `91200`); tests skip on older backends.

## Build

C++ (builds samples + tests by default):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release   # add -DCUDNN_PATH=... -DCUDAToolkit_ROOT=... if not system-installed
cmake --build build -j $(nproc)
# artifacts: build/bin/{samples,legacy_samples,tests}
```

CMake options (defaults): `CUDNN_FRONTEND_BUILD_SAMPLES=ON`, `CUDNN_FRONTEND_BUILD_TESTS=ON`, `CUDNN_FRONTEND_BUILD_PYTHON_BINDINGS=OFF`, `CUDNN_FRONTEND_SKIP_JSON_LIB=OFF`.

The C++ build uses `-Werror` (`/WX` on MSVC) with `-Wall -Wextra -Wpedantic` — new warnings break the build.

Python (editable; compiles the nanobind extension via CMake):

```bash
pip install -e .              # graph API + the OSS CuTeDSL kernels (nvidia-cutlass-dsl, cuda-python, tvm-ffi; framework-neutral)
                              # ".[cutedsl]" still resolves -- it now holds only cuda-python, which the DSL pulls in anyway
pip install -e ".[cutile]"    # + the cuTile linear-attention engines (cuda-tile; needs a system tileiras)
pip install --group torch      # + torch for the CuTeDSL APIs (torch, torch-c-dlpack-ext)
pip install --group jax        # + jax for the CuTeDSL APIs (jax >= 0.9.1; XLA entry points via cutlass.jax)
```

`setup.py` honors env vars: `CUDNN_PATH`, `CUDA_PATH` / `CUDAToolkit_ROOT`, `DEBUG=1` (debug build), `CMAKE_BUILD_PARALLEL_LEVEL`, `CMAKE_GENERATOR`.

**Editable installs pin one checkout — a worktree or second clone is silently not under test.** `pip install -e .` installs a `sys.meta_path` finder whose `MAPPING` hard-codes the absolute path of the checkout it was installed from; meta-path finders run before `sys.path`, so `PYTHONPATH` cannot shadow it. Before trusting any measurement from a worktree or second clone, confirm the import actually resolves there: `python -c "import cudnn; print(cudnn.__file__)"`. If a deliberately destructive probe changes nothing, suspect the import path before the code.

## Test

```bash
# C++ (Catch2): list and run cases by name
./build/bin/tests --list-tests
./build/bin/tests "Validate conv node"

# Python: run from test/python so pytest.ini and conftest.py apply
cd test/python
pytest                        # default is -m L0 (smoke level) per pytest.ini
pytest -m L1                  # deeper levels: L0..L4
pytest test_conv_fprop.py     # one file (still filtered by -m L0 — pass -m "L0 or L1" to widen)
pytest fe_api/                # OSS kernel tests; require `--group torch` (and `--group jax` for the *_jax tests) + SM90/SM100 GPU
```

Read [test/AGENTS.md](test/AGENTS.md) before touching tests — `test/python/conftest.py` has import-order and env-var requirements that are easy to break.

A numerics failure on ONE CI lane (e.g. sm103/GB300 red, sm100/B200 green, same cuDNN) is a different **dataset** before it is a different kernel: torch's CUDA Philox lays draws out by grid size, which follows the GPU's SM count, so one `manual_seed` yields different tensors on 148 vs 152 SMs. Detector (`--repro` dicts reproduce the *index*, not the data): dump the failing lane's inputs, then on the green lane monkeypatch the suite's generator to return them (`sdpa.fp8.create_sparse_int_tensor` / `torch.randn`) and rerun. Fails there too → data-dependent rounding (fp8 midpoint flips, see `assert_close_fp8_grad`), not hardware (#879, GB300 test69/test310). Before budgeting a new flip, A/B it against the previous kernel (`git show origin/develop:<kernel> > <kernel>`, rerun, restore): identical mismatch counts = pre-existing rounding; a real defect changes them and exceeds the budget's magnitude cap (GitHub #981 measured 0.42–2.0 vs flips ≤ 0.375).

## Format / lint

```bash
git add <changed files>
pre-commit run                # clang-format 21 (C++/CUDA) + black -l 160 (python + notebooks), staged files only
```

First invocation builds the hook environments and can take >5 minutes; later runs are fast. Run on the files you changed (staged files, or `pre-commit run --files <paths>`), not `--all-files` — some pre-existing files are not currently formatter-clean, and reformatting them would pollute your diff. C++ style is Google-based, 4-space indent, 120 columns (`.clang-format`); Python is black with line length 160.

The internal pipeline's `analysis:guardwords_scan` scans the whole tree, docs included and case-insensitively, against a word list that pre-commit does not check. The list covers informal or negative comment words (#2609 tripped its `COMMENT` rule), internal tool and CI names, and unreleased architecture names. The job log names the rule that fired; reword the text rather than quoting the flagged word elsewhere.

## Conventions

- `include/` is header-only: no `.cpp` files, no new required dependencies. Vendored third-party code lives in `include/cudnn_frontend/thirdparty/`.
- Docs moves: check `/cudnn/<route>` and `/cudnn/latest/<route>` redirects against the navigation slugs. Shared Markdown pages need explicit GitHub links alongside Fern site links; see [docs/README.md](docs/README.md).
- Every new frontend-only Python API needs: public functions, lazy export in `python/cudnn/ops/__init__.py`, docs under `docs/operations/`, and pytest coverage under `test/python/fe_api/`. Full recipe: [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) and the `cutedsl-kernel-integration` skill.
- Frontend-only OSS APIs are experimental; keep the lazy-import boundary intact (no eager `torch`/`cutlass` imports at `cudnn` import time). CuTeDSL is a required dependency now, but a tensor framework is not, and `import cudnn` still has to stay cheap.
- The `pyproject.toml` floor on `nvidia-cutlass-dsl` is `>=4.8.0`, matching the version pinned by vLLM v0.32.0 and SGLang v0.5.22. Every backend/kernel gates the DSL version at runtime and declines with an error that names the version — never assume the installed DSL satisfies your kernel. [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) **Rule 7** is canonical; cite it in review.
- Version lives in three places that must stay in sync: `CMakeLists.txt` (`project(... VERSION ...)`), `include/cudnn_frontend_version.h`, `python/cudnn/__init__.py` (`__version__`).
- Runtime debugging: set `CUDNN_FRONTEND_LOG_INFO=1` and `CUDNN_FRONTEND_LOG_FILE=stderr` for FE logs; backend logs via `CUDNN_LOGLEVEL_DBG=3 CUDNN_LOGDEST_DBG=stderr`.
- Public-API signatures evolve **append-only**: new parameters go at the end (with defaults), never inserted mid-signature — positional callers across C++, pybind, and Python wrappers break silently otherwise (review on PR #266).
- Backend and FROST are peers behind **one FE Python graph contract**. Callers, including FlashInfer, must not need different preparation/execution APIs or engine-specific handling. Share provider-independent host optimizations so both benefit; keep engine-specific lowering internal. [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) **Rule 9** is canonical; cite it in review.
- Knobs are ONE public vocabulary, `KnobType_t` in `include/cudnn_frontend/knobs.h`, for backend and python engines alike: an autotune record is `(engine_id, {cudnn.knob_type: int})` and downstream caches persist the integers. Reuse a backend-mirrored type when the meaning matches (`TILE_M`, `TILE_CGA_M`, ...); a tuning axis the backend has no word for goes in the frontend-only band (`>= FRONTEND_KNOB_TYPE_BASE`, never handed to the backend). Both bands are append-only — never insert, renumber, or reuse a value (the `static_assert`s in `knobs.h` are the tripwire). A python engine keeps whatever native knob object it likes inside `PlanConfig.knobs` and converts at the boundary via `BaseEngine.knobs_to_public` / `knobs_from_public`; no engine-private knob namespace reaches `get_engine_and_knobs_at_index` / `create_execution_plan`. Knobs are performance-only: a plan computes the same function under any knob value, so an autotuner may pick freely. Anything numerics-changing (e.g. `softmax_precision`) is an **op attribute** declared in the op's spec `python_only_attrs` (never forwarded to C++; a SET value makes the node backend-unlowerable) and surfaces as a graph fact the capability rows gate on.
- The FROST GEMM engine's arch-specific half exists once per arch family: `python/cudnn/gemm/frost/sm100/` and `sm120/` each own a `compiler.py`, `epilogue_codegen.py` and `kernel_templates/`. `cudnn.gemm.frost.compiler` / `.epilogue_codegen` are facades that *become* the active family's module on first import (`arch_family.active_family()`: decided once per process from the current GPU, pinned by `CUDNN_FRONTEND_GEMM_ARCH_FAMILY=sm100|sm120`), so callers keep importing the facade path and `monkeypatch.setattr(compiler, ...)` still reaches the real module. Each tree renders only its own pipelines: `_FAMILY` / `_check_own_family` in each compiler decline the other family's template *after* the semantic gates (message `is served by the sm<N> arch tree, but this process runs the sm<M> tree`, which the frost test conftest reports as a skip), and `kernel_registry.preferred_pipeline` never targets a family the process cannot render — so the sm120 pipeline on an SM 10.x GPU needs `CUDNN_FRONTEND_GEMM_ARCH_FAMILY=sm120`. A fix that applies to both trees lands in both copies; a test of one tree's renderer imports that tree by name (`cudnn.gemm.frost.sm120.compiler`). Locate a template through `kernel_registry.template_path(file)` / `KernelTemplate.path` (by its `sm<NNN>_` prefix), never via `Path(compiler.__file__)` — a family may render the other's template where both run. Code both trees' templates import stays above them (`gemm/frost/kernel_templates/`), per the owner-names-the-directory rule in [python/cudnn/frost/README.md](python/cudnn/frost/README.md).
- The five sm100 general block-scale templates (`sm100_general_block_scale_matmul.py`, `sm100_general_moe_grouped_block_scale_matmul_fwd*.py`) run ONE plain MMA per tile pass. A gated pair (two GEMMs over the same tokens, `kernel_registry.general_glu_pair`) is two passes of every tile, the second weight first, and the shared `@@EPILOGUE_DRAIN@@` region drains both accumulator stages through its own `num_gemms` / `acc_gemm_stride`. A wide quantize (`fusion_ir.wide_quant`: one fp32 scale per 128 output columns, FP8 block-128) is a two-sweep drain of its own between `@@WIDE_QUANT_ONLY@@` markers, which the renderer keeps in place of the `@@SHARED_DRAIN_ONLY@@` region. To add an epilogue feature to these templates, do not edit, wrap in an `if`, or re-indent the shared drain region: `test_template_epilogue_parity.py` compares it byte for byte with the source templates, and one more indentation level makes black re-wrap a line of it. The four grouped ones take a launch epoch (`sched_epoch`, the last element of the problem tuple) and open their scheduler counter themselves (`_sched_open`), so no `dynamic_scheduler_counter_initialization` launch precedes them and the workspace stays scratch. A host-drawn launch argument is frozen into a CUDA graph at capture (`%gridid` too repeats across replays), so the cluster that draws a launch's last claim returns the counter to zero (`_sched_close`): check a change to that protocol with back-to-back replays of one captured launch (`test_general_grouped_graph_replays_write_every_tile`), which eager launches do not exercise. Keep such bookkeeping out of the claim loop: it paces short tiles, and in a same-session A/B one more variable carried through it cost the swapped COMBINE FC2 of small-I models 3.5-8.7%, one more branch per claim 0.5-0.8%; the close runs after the loop, as a compare-and-swap from the word the launch's claims left, since a dependent launch may have opened the counter by then. A cluster can hold a tile past the extent (a partial cluster): every store of such a tile is predicated on its own bound, the wide quantize's scale included -- a swapped tile past M addresses scale block M / 128 or more, which is the next token's. They also take the release-zero of `tile_dsl.consume` as the last kernel argument: every warp that reads a scheduler slot, the broadcast mailbox or the promotion scale table releases it through that helper with each word it loaded ([python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) Rule 11; the buffer table is in [python/cudnn/frost/README.md](python/cudnn/frost/README.md)), and a new slot word or consumer warp joins the same release. What a kernel constant-folds from the graph is not a launch-time choice: the count of scale matrices (one shared, or one per expert) is rendered as `sfa_batch_broadcast` / `sfb_batch_broadcast`, so the launch check (`_general_moe_scale_reject`, the dense `LinearScaleRule`) accepts only the declared count -- accepting either let a per-expert kernel read past a single matrix. Every role of the grouped ones, the scheduler warp included, waits for its programmatic predecessor (`griddepcontrol.wait`) before it touches global memory: a routing kernel may release its dependents before it writes `first_token_offset`, and a COMBINE call's output fill (`sm100/combine_zero.py`, a programmatic launch that releases the GEMM at entry and waits before its first store) is correct only behind those waits. The host draws each epoch at random in [2^30, 2^31), never the previous draw (`_next_sched_epoch`): the counter word may hold another plan's tensor map or small integers, and a sequential epoch once took up such a count and wrote nothing. A 1x1 cluster claims its tiles directly; the broadcast mailbox exists only for clusters of several CTAs. The fwd and fwd_swap_ab templates load token rows through the host's whole-tensor map at absolute rows, so a tile's rows (swapped: columns) past `group_end` hold other rows, which a token scale zeroes and an unscaled token operand does not: every drain, reduction and quantize store bounds them by `group_end`. Under swap a run of token columns shares a token scale block of several rows only within `first_token_offset`'s `alignment_value`, and never under GATHER (`sfb_group_cols`). Each warpgroup moves its registers with one `setmaxnreg` outside the role branches, and the grouped control warpgroup takes exactly what the epilogue and promotion warpgroups leave of the 64K-register pool (`_GENERAL_BS_GROUPED_CTL_REGS`, or `_GENERAL_BS_WIDE_GROUPED_CTL_REGS` under `acc_in_partial`): raising one count without lowering another leaves `setmaxnreg.inc` waiting forever, and a count below the 128-register entry takes `setmaxnreg.dec` (an `.inc` to it faults as an illegal instruction). A 256-column tile of the dense and the plain grouped template keeps no main stage (`acc_in_partial`, `KernelTemplate.supports_acc_in_partial`): the promotion stores its sum into the partial buffer of its last window, the epilogue drains it there, and the MMA waits on `acc_empty` before the next tile's second window (its first takes the other buffer), not at the tile's start -- check a change there with `test_general_block_scale_wide_accumulator_alternates_its_buffers_across_tiles` (one, odd and even windows a tile). The scheduler's shared-memory copy of `first_token_offset` is taken only where it moves the kernel to no larger shared-memory carveout, and a plan with the copy refuses a call that routes more groups than it holds (`_check_sched_groups`) before any output fill. A gated pair's wide-quantize drain returns its first-pass stage after the first sweep's `tcgen05.wait::st`, never between `tcgen05.wait::ld` and the first read of the loaded registers (Rule 11, tensor memory). Only a general gated pair evaluates SiLU in the one-MUFU tanh form (`_glu_silu_tanh`, a numerics change); every other SiLU keeps its numerics. A grouped call replays a recorded launch by buffer signature (`gemm/frost/launch_cache.py`): a new output fill, workspace carve or launch goes through its recording hooks, and a new per-call check reads only plan and signature facts. Mechanics: "Grouped (MoE) general block scale" in [python/cudnn/frost/README.md](python/cudnn/frost/README.md); traps and detectors: the FROST paragraphs that close "CuTeDSL kernel bodies" in [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) and "FROST grouped GEMM launch replay and layer timing" in [test/AGENTS.md](test/AGENTS.md).
- Never delete an existing log or diagnostic statement in a cleanup/refactor — several were added after repeated hard-to-repro failures and are the only tripwire for a recurrence (review on PR #280). If one looks redundant, ask before removing.
- Every new source file needs the repo's SPDX/license header (flagged in review on PR #747) — enforced by the `spdx-license-header` pre-commit hook.
- Changing any FROST SDPA `Capabilities` field that affects graph eligibility, or adding/retiring an `EngineSpec`, updates the affected architecture section under [python/cudnn/sdpa/frost/support/](python/cudnn/sdpa/frost/support/README.md) in the same commit. Use its template and SM90 example for sections not yet migrated; mark unchecked scopes pending. The old `SUPPORT_MATRIX_TRACKER.md` is historical reference. A change confined to knob domains (`tile_ms`, `sched_policies`, ...) is exempt; a support-preserving refactor still updates moved source links and engine identities. [python/cudnn/sdpa/AGENTS.md](python/cudnn/sdpa/AGENTS.md) **Rule S2** is canonical for the exact scope; cite it in review.

## Agent skills

Reusable task recipes live in `skills/` (auto-discovered by Claude Code via `.claude/skills` and by Codex via `.agents/skills`; other agents: read the relevant `skills/<name>/SKILL.md` before starting a matching task):

- `skills/cutedsl-kernel-integration/` — integrating a CuTeDSL kernel as a frontend-only Python API end to end (API class, wrapper, exports, docs, tests).
- [skills/determinism_tests/](skills/determinism_tests/SKILL.md) — required for new numerical APIs and changes to kernels, datatypes, or GPU targets: add and run L0 determinism tests, then update the API support page.

## Links

- Published documentation: <https://docs.nvidia.com/deeplearning/cudnn/latest/developer/overview.html>
- In-repo docs index: [llms.txt](llms.txt) · operation reference in [docs/operations/](docs/operations/) · OSS kernel APIs in [docs/operations/overview.md](docs/operations/overview.md)
- PyPI: <https://pypi.org/project/nvidia-cudnn-frontend/>


## PR labels

When opening a pull request, apply **at minimum one label from each group**: one `cat-*` (change type), one or more `area:*` / `op:*` (affected area), and one `orig-*` (originator). See the full label list at <https://github.com/NVIDIA/cudnn-frontend/labels>.

Leave `closed-*` and `open-*` labels for maintainers; Milestone/Projects sidebar fields are set by reviewers/maintainers, not authors.

## Reviewing a PR (human or agent)

### Kernel determinism and batch invariance

- Use [skills/determinism_tests/SKILL.md](skills/determinism_tests/SKILL.md) when adding a numerical API or changing its kernel paths, datatypes, or GPU targets. Run the affected L0 suites and update the support page in the same PR; mark unavailable GPU coverage unverified.
- New kernels and numerical kernel changes need forward and backward determinism tests in the same PR. Include every output, input gradient, gate gradient, and state gradient. If a direction is unsupported, name that gap in the test documentation.
- Use raw-byte equality for replay and batch invariance. Do not replace it with a tolerance, a rounded metric, or float-value equality. Keep an independent numerical reference as a separate correctness check.
- Build inputs once. Reuse the same values and upstream gradients after batch splitting, insertion, removal, and reordering. Restore mutable state and RNG state where used. Include ragged lengths and partial tiles; include empty sequences where supported.
- Exercise fresh allocations, concurrent GPU work, and a shape large enough to cross scheduling boundaries. Test the public entry point with its deterministic mode enabled. Do not silently select another provider when a required plan is absent.
- Update the applicable suite and coverage table in [test/python/determinism_goldens/README.md](test/python/determinism_goldens/README.md). A skipped GPU run is a coverage gap, not a pass. Record the GPU, runtime, command, and pytest summary.
- Keep [docs/operations/determinism.md](docs/operations/determinism.md) as an API-by-dtype/GPU support page. Distinguish repeatability from batch invariance. Put test results and failure diagnostics in the test report above.
- Golden changes need a stated numerical reason and a successful independent reference check. Record into a new directory, inspect the byte-hash diff, then replace the approved files. Never regenerate goldens during a normal check or hide a failure with an unbounded skip/xfail.

Each Hard Rule is numbered so it can be cited by number in review comments. Before approving or requesting changes on a diff, check it against every Hard Rules section whose directory it touches: [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) (all numbered Python rules, including Rule 9 on backend/FROST parity), [python/cudnn/sdpa/AGENTS.md](python/cudnn/sdpa/AGENTS.md) (SDPA Rules S1+), [include/cudnn_frontend/AGENTS.md](include/cudnn_frontend/AGENTS.md) (header-only, warnings-as-errors), plus the conventions in [test/AGENTS.md](test/AGENTS.md) and [samples/AGENTS.md](samples/AGENTS.md). Where a rule names a detector (grep pattern, `set_sync_debug_mode` snippet, a `RED-then-green` test), prefer running or citing it over an eyeballed read. When a review surfaces a new concrete, checkable technique or trap that these guides don't already cover, land it in the relevant `AGENTS.md` in the same PR rather than leaving it in a review comment.
