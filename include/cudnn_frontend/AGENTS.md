# include/cudnn_frontend — Agent Guide

The header-only C++ library (CMake INTERFACE target `cudnn_frontend`, C++17). Umbrella header: `include/cudnn_frontend.h`. Build/test commands: [../../AGENTS.md](../../AGENTS.md).

## Hard rules

- **Header-only**: no `.cpp` files, no link-time dependencies beyond cuDNN/CUDA. New third-party code must be vendored under `thirdparty/` (currently only `nlohmann/json.hpp`, excludable via `CUDNN_FRONTEND_SKIP_JSON_LIB`).
- Builds with `-Wall -Wextra -Wpedantic -Werror` (GCC/Clang) and `/W4 /WX` (MSVC) — code must be warning-clean on both.
- C++17 only in `include/` (the nanobind layer under `python/` is C++20).
- Validate integer kind/range before narrowing JSON fields, and tensor rank before fixed-array descriptor copies.
  Ragged-offset walks must detect cycles and avoid input-controlled native recursion. Check the shared creation path
  as well as public validation, including direct builds without an earlier `validate()`. Run `[boundary]` and
  `[integer_schema]` with `-fsanitize=undefined,float-cast-overflow` and `NV_CUDNN_DISABLE_EXCEPTION`; that FE macro
  does not disable exceptions from parsers or user callbacks. Keep the new test translation units in CMake's explicit
  test source list, and show old-code failure plus valid sibling/retry controls.
- When loading plan tensor metadata, build the complete UID table before resolving ragged-offset references and
  recursively validating descriptors. Reject cycles before creating strong links. Test both tensor-record orders and
  a real plan's default structural and plan-only round trips.
- Guard anything needing a newer cuDNN with runtime `detail::get_backend_version()` checks (compare against `CUDNN_FRONTEND_VERSION`-style integers, e.g. 9.12.0 → 91200); the same headers must compile against older cuDNN 9.x. **Declare unconditionally, gate in the body**: an `#if`-conditional declaration bakes the build-time cuDNN version into the artifact, so a wheel built against 9.23 silently loses the symbol on a 9.24 system — declare the API always and return not-supported at runtime instead (review on PR #246).
- **Guard new enum attributes with the header version, like the rest of the codebase.** Wrap the use of an attribute that only exists from cuDNN X.Y on in `#if (CUDNN_VERSION >= XY00)` with a not-supported `#else` branch, and keep the runtime backend version check (`NV_CUDNN_FE_DYNAMIC_CHECK_CUDNN_BACKEND_VERSION`) inside it. Only gate on a version whose released headers actually define the attribute; `#ifdef` cannot detect an enum constant, and guessing its integer value risks an ABI collision.
- Native CUDA graph entry points retain the selected execution plan on the caller's CUDA graph after successful population and update. Cover graphExecs instantiated from clones after destroying both source graphs and the frontend Graph; the plan owns runtime-compiled kernel code.
- clang-format (Google-based, indent 4, 120 cols, `SortIncludes: false`) via `pre-commit run`.

Ragged offsets replace only the batch stride of that operand. Alignment checks
must ignore that unused stride while retaining dense batch, head and sequence
checks. Cache this fact for runtime overrides and restore it from resolved tensor
metadata when loading a plan. Plan-only serialization must retain the fact
without the tensor records; legacy opaque blobs keep their existing checks.
Do not infer it from another operand or read device offsets on the host. `test/cpp/sdpa_alignment.cpp` keeps the unused-stride
regression and real misalignment controls together.
- Windows shim loader errors: capture `GetLastError()` immediately after the primary load fails; preserve it only if the fallback also fails, and clear errors on success. Test with primary and fallback failures that return different codes.
- Windows runtime validation must establish scoped ownership before diagnostics can throw and transfer ownership only on success. Allocation-failure tests must verify cleanup releases exactly the validator's reference.
- A backend correctness workaround belongs to the affected native support surface, not an unrelated frontend engine's admission. For SDPA block masks, test `AUTO` and explicit `UNIFIED`, runtime versions below/at the fix, and unaffected architectures/no-mask controls. Mask contents are mutable device data; an all-visible validation sample cannot establish a safe reusable plan. `SDPA block-mask backend support boundary` is the descriptor-only detector; actual numerical qualification must identify the loaded released backend artifact, not just its version label.

## Layering

```
graph_interface.h   Graph class (namespace cudnn_frontend::graph); includes every node/*.h
  node/*.h          one header per op node (matmul, conv_fprop, sdpa, rmsnorm, ...): <Op>Node + <Op>_attributes
  node_interface.h  INode base; graph_properties.h holds attribute classes
  cudnn_interface.h ICudnn: lowering to cuDNN backend ops/plans
  backend/          C-backend descriptor wrappers (execution plans, kernel cache, device properties)
plans.h, knobs.h, graph_helpers.h, context.h   plan management, autotuning knobs, error handling
```

Legacy flat API (`include/cudnn_frontend_*.h`: Tensor, Operation, ExecutionPlan, Heuristics...) is maintained but frozen — new features target the graph API under this directory.

## Adding a graph operation (typical shape)

1. `node/<op>.h`: `<Op>_attributes` (+ `NLOHMANN_DEFINE_TYPE_INTRUSIVE`-style serialization where applicable) and the node class implementing infer/expand/lowering.
2. Wire into `graph_interface.h` (include + `Graph::<op>(...)` builder method returning tensor attributes).
3. Serialization support in `utils/serialize.h` if the op is cacheable.
4. Doc page in `docs/operations/`, sample under `samples/cpp/`, tests (C++ and/or `test/python/`).
5. Python surface: pybind wrapper in `python/pygraph/` when the op should be scriptable.

## experimental/ and generated/

- `generated/` holds **open-sourced kernel source embedded as raw C++ string literals** (`inline constexpr const char <name>_source[]`, namespace `cudnn_frontend::experimental::generated`) — RMSNorm+SiLU. These files are large and machine-produced; don't hand-edit kernel bodies casually, and don't "clean them up".
- `experimental/` is the NVRTC glue that compiles those strings at runtime (`IOssNormEngine`: `check_support`/`build`/`execute`, per-arch engines, `nvrtc_shim.h`).

## Versioning

`cudnn_frontend_version.h` defines `CUDNN_FRONTEND_{MAJOR,MINOR,PATCH}_VERSION`. Keep in sync with `CMakeLists.txt` `project(VERSION ...)` and `python/cudnn/__init__.py.__version__` when bumping.

## Runtime scalar defaults

`ScalarType::RUNTIME_PARAM` values the caller declares as graph inputs (`Graph::tensor(scalar)`, `tensor_scalar`) are defaults, not immutable inputs. A caller binding for the same UID must override the default on every execution entry, including prepared pointer arrays, native CUDA graph recording and serialized plans. Keep these slots in the sorted binding schema; compile-time constants, internal workspace/replacement slots and scalars a node creates itself (SDPA's float `attn_scale`) are omitted. A node-internal scalar's UID is auto-assigned and can equal an unrelated caller key, so it is graph-owned on every entry; serialized plans list the bindable set in `runtime_scalar_uids`. A payload without that field has unknown ownership: a binding under any of its scalar uids fails, and re-serializing keeps the field absent. The detector is `test/python/core/graph/test_runtime_scalar_bindings.py`, which covers raw C++, Python mapping/ordered execution, serialization, capture, exact scalar payload widths and a stray caller key on a node-internal scalar; `test/cpp/cuda_graph_lifetime.cpp` covers the same key on native CUDA graph recording.

Native CUDA graph population and update must not insert graph-owned scalar defaults or workspace pointers into the caller's UID map. A map can be reused after the original Graph is destroyed; those inserted pointers would become dangling overrides. Test both native APIs, explicit scalar overrides, errors, and reuse with a different graph default.
