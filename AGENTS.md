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

`setup.py` honors env vars: `CUDNN_PATH`, `CUDA_PATH` / `CUDAToolkit_ROOT`, `DEBUG=1` (debug build), `CMAKE_BUILD_PARALLEL_LEVEL`, `CMAKE_GENERATOR`, `CUDNN_FRONTEND_PYTHON_NB_DOMAIN` (nanobind domain of the extension; set it for a vendored copy, see below).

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
pytest sdpa/frost/test_sdpa_fwd_dsl_sm100.py   # one file (still filtered by -m L0; pass -m "L0 or L1" to widen)
pytest norm/cutedsl/          # OSS kernel tests live in test/python/<op>/cutedsl/; need `--group torch` (`--group jax` for *_jax)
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
- Every new frontend-only Python API needs: public functions, lazy export in `python/cudnn/ops/__init__.py`, docs under `docs/operations/<family>/`, and pytest coverage under `test/python/<op>/cutedsl/`. The checklist in [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) and the `cutedsl-kernel-integration` skill are canonical.
- Frontend-only OSS APIs are experimental; keep the lazy-import boundary intact (no eager `torch`/`cutlass` imports at `cudnn` import time). CuTeDSL is a required dependency now, but a tensor framework is not, and `import cudnn` still has to stay cheap.
- The `nvidia-cutlass-dsl` floor must not exceed the lowest version any downstream pins exactly or caps: vLLM, SGLang, FlashInfer, TransformerEngine, Megatron-LM, and PyTorch's `torch/_native/cutedsl_utils.py` allowlist (4.8.0 as of 2026-11, set by vLLM/SGLang `==4.8.0`). Re-check them before raising it. Every backend/kernel gates the DSL version at runtime and declines with an error that names the version — never assume the installed DSL satisfies your kernel. [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) **Rule 7** is canonical; cite it in review.
- Version lives in three places that must stay in sync: `CMakeLists.txt` (`project(... VERSION ...)`), `include/cudnn_frontend_version.h`, `python/cudnn/__init__.py` (`__version__`).
- Runtime debugging: set `CUDNN_FRONTEND_LOG_INFO=1` and `CUDNN_FRONTEND_LOG_FILE=stderr` for FE logs; backend logs via `CUDNN_LOGLEVEL_DBG=3 CUDNN_LOGDEST_DBG=stderr`.
- Public-API signatures evolve **append-only**: new parameters go at the end (with defaults), never inserted mid-signature — positional callers across C++, pybind, and Python wrappers break silently otherwise (review on PR #266).
- Backend and FROST are peers behind **one FE Python graph contract**. Callers, including FlashInfer, must not need different preparation/execution APIs or engine-specific handling. Share provider-independent host optimizations so both benefit; keep engine-specific lowering internal. [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) **Rule 9** is canonical; cite it in review.
- Knobs are ONE public vocabulary, `KnobType_t` in `include/cudnn_frontend/knobs.h`, for backend and python engines alike: an autotune record is `(engine_id, {cudnn.knob_type: int})` and downstream caches persist the integers. Reuse a backend-mirrored type when the meaning matches (`TILE_M`, `TILE_CGA_M`, ...); a tuning axis the backend has no word for goes in the frontend-only band (`>= FRONTEND_KNOB_TYPE_BASE`, never handed to the backend). Both bands are append-only — never insert, renumber, or reuse a value (the `static_assert`s in `knobs.h` are the tripwire). A python engine keeps whatever native knob object it likes inside `PlanConfig.knobs` and converts at the boundary via `BaseEngine.knobs_to_public` / `knobs_from_public`; no engine-private knob namespace reaches `get_engine_and_knobs_at_index` / `create_execution_plan`. Knobs are performance-only: a plan computes the same function under any knob value, so an autotuner may pick freely. Anything numerics-changing (e.g. `softmax_precision`) is an **op attribute** declared in the op's spec `python_only_attrs` (never forwarded to C++; a SET value makes the node backend-unlowerable) and surfaces as a graph fact the capability rows gate on.
- FROST GEMM has one arch tree per family (`gemm/frost/sm100/`, `sm120/`) behind facade modules; see "FROST GEMM arch trees" in [python/cudnn/AGENTS.md](python/cudnn/AGENTS.md) before editing either.
- Never delete an existing log or diagnostic statement in a cleanup/refactor — several were added after repeated hard-to-repro failures and are the only tripwire for a recurrence (review on PR #280). If one looks redundant, ask before removing.
- Every new source file needs the repo's SPDX/license header (flagged in review on PR #747) — enforced by the `spdx-license-header` pre-commit hook.
- Changing any FROST SDPA `Capabilities` field that affects graph eligibility, or adding/retiring an `EngineSpec`, updates the affected architecture section under [python/cudnn/sdpa/frost/support/](python/cudnn/sdpa/frost/support/README.md) in the same commit. Use its template and SM90 example for sections not yet migrated; mark unchecked scopes pending. The old `SUPPORT_MATRIX_TRACKER.md` is historical reference. A change confined to knob domains (`tile_ms`, `sched_policies`, ...) is exempt; a support-preserving refactor still updates moved source links and engine identities. [python/cudnn/sdpa/AGENTS.md](python/cudnn/sdpa/AGENTS.md) **Rule S2** is canonical for the exact scope; cite it in review.
- **Vendoring.** `scripts/export_vendored_subset.py` copies the modules a downstream project imports into another package root and renames the torch operator namespace and the on-disk cache directories, so the copy can share a process with an installed `nvidia-cudnn-frontend`. It recognizes only these spellings: `cudnn` imports; module paths as whole string literals (`"cudnn.engines.manifest"`) or relative names; operators as `"cudnn::op"`, `torch.library.Library("cudnn", ...)` or `torch.ops.cudnn`; cache directory names as literals starting with `cudnn_frontend`. It follows imports only; `--follow cudnn.sdpa` copies a whole subpackage, because FROST engines are named only in the manifest and their kernels are templates loaded by file path. Detector: `test/python/core/test_vendored_subset.py`.
- The native extension never names its package. C++ imports and process-wide registrations (tvm-ffi global functions) go through `import_package()` / `extension_package()` in `python/extension_package.h`, so a vendored copy built with its own `CUDNN_FRONTEND_PYTHON_NB_DOMAIN` loads only itself. Detector: `test_copy_serves_sdpa_without_the_original_package`.

## Code, comments and tests

**Value versus complexity.** A change should pay for the complexity it adds, because the project carries that cost long after the change lands.
- The PR description states the value: which callers, shapes or arches gain what (measured), or which bug class it closes. It also states the cost: net product and test LOC (`git diff --numstat`) and any new concepts (public kwargs, knobs, capability fields, placement keys, engines, test files). When a concept is added and none removed, say why.
- Prefer fixing a weakness where it lives. A slow kernel is usually fixed in the kernel rather than routed around with a placement key, heuristic rule or special-case branch. Placement and heuristics tables should grow delete-to-add.
- A gain of a few percent that needs a new concept, or a feature with no named caller, is usually better recorded as an issue than merged. Exceptions exist; the PR says why it is one.
- Judge tests the same way. Cost: CI time per lane, LOC, fragility (edits forced by unrelated changes, false reds). Value: how severe, likely and hard to diagnose the bug it catches is, minus what other tests already catch. Silent wrong output, hangs and nondeterminism rank highest. Delete a low-value test rather than polish it.
- Reviewers, human or agent, cite this section when a diff's cost is not matched by its stated value. Detector: the description has no value or cost line, or `--numstat` shows growth with no deletion and no reason.

**One concept, one definition.**
- The graph API keeps each concept in one place: engine registry (`engines/manifest.py`), execute contract, public symbol lists, device facts (`cudnn._device`, reached as `Handle.device`), stream conversion (`cudnn._torch_stream`), DSL version (`cudnn.frost.buffers`), compiled cache (`cudnn.frost.compiled_cache`), dtype maps (`cudnn.datatypes`). Grep for the owner before adding a helper.
- Engines may duplicate implementation. They may not answer the same public call differently (stream, device, overrides, error type). Fix a divergence; leave a duplicate that behaves the same.
- No `__getattr__` forwarding to another object. No broad `except` that silently changes the result.
- A graph-API engine builds for the device in scope (`frost.device.current_device()` inside the graph's `build_device`, or `ctx.handle.device`) and launches on `ctx.stream`. It never calls `torch.cuda.current_device()`, reads device 0, or falls back with `stream or 0`. Detectors: `engines.base.require_stream` refuses a missing stream; the `python-source-invariants` pre-commit hook flags a device-0 property query.
- Every `execute()` argument (`context`, overrides, workspace) is honored or rejected by the graph; a plan never drops one silently.
- A graph's `sm_count` below the device's SM count is honored or declined. An engine sets `honors_sm_count` only when every kernel its plans launch occupies at most `min(sm_count, device SMs)` SMs and its heuristics read that budget instead of the device. Detector: `engines.base.check_engine_support` declines the rest; `test/python/core/test_sm_carveout.py`.
- A cache of device facts (arch, SM count, shared memory) or of handles is keyed by device ordinal; a handle cache is also per thread. Detector: grep `lru_cache` and module globals next to `get_device_capability` / `get_device_properties` / `create_handle`.
- License headers: NVIDIA-only code is `SPDX-License-Identifier: Apache-2.0`. Code derived from a third party keeps its upstream license and is listed in [LICENSING.md](LICENSING.md).
- Kernels not behind the graph API (HSTU, BSA, DSA, NSA, CSA, flex attention, `gemm/cutedsl`, ...) belong to their contributing teams. Fix clear bugs there; do not impose graph-API conventions.

**Comments** state what a reader cannot get from the code: an invariant, why a constraint exists, a trap. History, PR/issue numbers, dates, measurements and design narrative go in the PR description. A number stays only when it is the threshold itself. A module docstring states the contract (inputs, outputs, constraints). Public API docstrings are user documentation; keep them complete.

**Tests**
- Every test function has exactly one level marker. L0 covers one case per dtype × arch code path; sweeps go to L1 and above.
- Test behavior through public entry points. Do not assert on repository source or doc text; a source-level invariant belongs in a pre-commit or lint check.
- Do not re-encode measured tables (placement, heuristics, scheduler constants) or PTX/SASS hashes. Assert properties: well-formed, admissible, monotone, near-best (a regret bound against recorded timings). Append-only integer contracts (knob values) are the exception.
- No wall-clock thresholds in unit tests. `pytest.raises(match=...)` matches a stable token such as the parameter name.
- A new family, dtype or arch extends an existing parametrized harness instead of copying a test file.

**AGENTS.md** holds rules: one to three imperative sentences per rule plus its detector. Keep rule numbers stable. Evidence and case histories go in the PR description.

## Agent skills

Reusable task recipes live in `skills/`. Read the relevant `skills/<name>/SKILL.md` before starting a matching task:

- `skills/cutedsl-kernel-integration/` — integrating a CuTeDSL kernel as a frontend-only Python API end to end (API class, wrapper, exports, docs, tests).
- [skills/determinism_tests/](skills/determinism_tests/SKILL.md) — required for new numerical APIs and changes to kernels, datatypes, or GPU targets: add and run L0 determinism tests, then update the API support page.

## Links

- Published documentation: <https://docs.nvidia.com/deeplearning/cudnn/latest/developer/overview.html>
- In-repo docs index: [llms.txt](llms.txt) · operation reference in [docs/operations/](docs/operations/) · OSS kernel APIs in [docs/operations/overview.md](docs/operations/overview.md)
- PyPI: <https://pypi.org/project/nvidia-cudnn-frontend/>


## PR labels

When opening a pull request, apply **at minimum one label from each group**: one `cat-*` (change type), one or more `area:*` / `op:*` (affected area), and one `orig-*` (originator). See the full label list at <https://github.com/NVIDIA/cudnn-frontend/labels>.

A draft PR gets no automatic review and skips the GitHub checks. Mark it ready (`gh pr ready <N>`) when it should be reviewed. GPU test lanes do not start on push: post a comment whose whole body is `@cudnn-ci-bot run <targets>` (the bot lists valid targets when one is wrong).

Leave `closed-*` and `open-*` labels for maintainers; Milestone/Projects sidebar fields are set by reviewers/maintainers, not authors.

## Reviewing a PR (human or agent)

- Do not commit symlinks, including agent skill discovery links. Check the full proposed tree with `git ls-tree -r HEAD`; no entry may have mode `120000`.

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
