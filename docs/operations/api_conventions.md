# Python API Naming Conventions

These rules apply to every **new** public op API: any op name added to
`test/python/api_index/api_index.txt`. The graph API (`cudnn.pygraph` and its
enums) is out of scope. This page defines conventions for new names only; it
does not announce renames or removals of existing names.

## Name pattern

```
cudnn.ops.<op_name>_<direction>               # PyTorch
cudnn.ops.<op_name>_<direction>_jax           # JAX
cudnn.ops.<op_name>_<direction>_standalone    # no framework
```

- `<op_name>`: the operation in snake_case, such as `grouped_gemm_glu` or `sdpa`.
- `jax`: marks the JAX variant. The PyTorch variant has no framework token.
- `standalone`: marks the framework-free variant, which takes raw device
  pointers and a stream instead of framework tensors.
- `<direction>`: `forward` or `backward`. Every op has a direction, including an
  op without a backward.

Each name is a function exported from `cudnn.ops` or from one of its families.
Ops are imperative: forward and backward are separate calls.

## Helpers

A helper supports an op without being its forward or backward call: a workspace
size, a weight or metadata preparation, a state reset. Name it
`<op_name>_<what>` and export it next to its op. A helper has no direction:

```
cudnn.ops.gqa_attention_workspace_size
cudnn.ops.moe_prepare_weights
cudnn.ops.kimi_delta_attention_reset_state
cudnn.ops.dsa.det_prepare_segments
```

## Families

A family groups related ops under `cudnn.ops.<family>`:

```
cudnn.ops.<family>.<op_name>_<direction>      # plus _jax / _standalone
```

Make a family when either holds:

- The ops are distinct steps that compose into one model block, such as DSA's
  indexer, top-k and sparse attention.
- The ops share public input types, such as GNN's `CscGraph` and its
  aggregation enums.

Otherwise the op stays flat in `cudnn.ops`. An op with its variants or helpers
is still one op: dtype paths, `causal_conv1d_update`, and the linear-attention
`*_summary` ops stay flat. Being used by the same model is not enough.

Inside a family:

- Drop the family name from the op name: `cudnn.ops.dsa.indexer_forward`, not
  `cudnn.ops.dsa.dsa_indexer_forward`.
- Export the family's shared types from the family: `cudnn.ops.gnn.CscGraph`.
- Do not nest families.

Families: `dsa` (DeepSeek sparse attention, including the CSA/HCA compressor),
`nsa` (native sparse attention), `mhc` (manifold-constrained hyper-connections)
and `gnn`.

## Rules

1. **Functions only.** Do not export op classes. Exported op classes such as
   `GroupedGemmSwigluSm100` are legacy. Input types such as `CscGraph` are not
   ops.
2. **No `wrapper` in names.** The function is the framework op; `wrapper` adds
   nothing.
3. **Spell out the direction.** Use `forward` / `backward`, never `fwd` / `bwd`.
4. **Keep implementation details out of names.** Do not add an architecture
   (`sm90`, `sm100`, ...) or an implementation technology (`dsl`, `cutedsl`,
   `frost`, `triton`, ...). The function dispatches internally and raises a
   clear error for an unsupported configuration.
5. **Ops live in `cudnn.ops`.** Do not add op APIs to the top-level `cudnn`
   package, `cudnn.torch`, `cudnn.jax`, or an op package such as `cudnn.gemm`; a
   JAX variant is marked by a `_jax` suffix, and a family is a subpackage of
   `cudnn.ops`. Existing exports are unaffected by these naming rules; this page
   does not define a deprecation or removal schedule.
6. **Numerical modes are parameters.** Batch invariance is the `batch_invariant=True`
   keyword of the op, not part of its name: `cudnn.ops.gated_delta_net_forward(..., batch_invariant=True)`,
   not `cudnn.ops.batch_invariant_gated_delta_net_forward`.

## Examples

| Existing name | New API name |
| --- | --- |
| `cudnn.gemm.cutedsl.grouped.grouped_gemm_glu_wrapper_sm100` | `cudnn.ops.grouped_gemm_glu_forward` |
| `cudnn.gemm.cutedsl.grouped.GroupedGemmGluSm100` | none; use `cudnn.ops.grouped_gemm_glu_forward` |
| `cudnn.gemm.cutedsl.grouped.grouped_gemm_glu_jax_sm100` | `cudnn.ops.grouped_gemm_glu_forward_jax` |
| `cudnn.sdpa.fwd.sdpa_fwd_wrapper_dsl_sm100` | `cudnn.ops.sdpa_forward` |
| `cudnn.deepseek_sparse_attention.sparse_attention_backward_wrapper` | `cudnn.ops.dsa.sparse_attention_backward` |
| `cudnn.csa.csa_compressor_forward_wrapper` | `cudnn.ops.dsa.compressor_forward` |
| `cudnn.NSA.selection_attention_wrapper` | `cudnn.ops.nsa.selection_attention_forward` |
| `cudnn.gnn.CscGraph` | `cudnn.ops.gnn.CscGraph` |
| `cudnn.gnn_mha_gat_forward` (raw pointers) | `cudnn.ops.gnn.mha_gat_forward_standalone` |
| `cudnn.flex_attention.FlexAttentionBwd` | `cudnn.ops.flex_attention_backward` |
| `cudnn.rmsnorm_rht_amax.rmsnorm_rht_amax_wrapper_sm100` | `cudnn.ops.rmsnorm_rht_amax_forward` |
| `cudnn.BSA.block_sparse_attention_forward` | `cudnn.ops.block_sparse_attention_forward` |
| `cudnn.jax.block_sparse_attention_forward` | `cudnn.ops.block_sparse_attention_forward_jax` |
| `cudnn.jax.kimi_delta_attention_fwd` | `cudnn.ops.kimi_delta_attention_forward_jax` |
| `cudnn.ops.causal_conv1d` | `cudnn.ops.causal_conv1d_forward` |
| `cudnn.causal_conv1d_forward` (raw pointers) | `cudnn.ops.causal_conv1d_forward_standalone` |

## Marking an op

Mark each public op function with `cudnn_api` where it is defined, and wrap each
kernel launch in `kernel_range`:

```python
from cudnn._api import cudnn_api, kernel_range


@cudnn_api(stability="experimental")
def my_op_forward(x, *, out=None):
    ...
    with kernel_range("my_op_fwd"):
        launch(...)
```

- `stability` is `"experimental"` or `"stable"`. New ops start as
  `experimental`. The level and the public name are recorded on the function:
  `cudnn._api.api_info(cudnn.ops.my_op_forward)`.
- The public name defaults to `cudnn.ops.<function name>`. Pass `name=` when the
  op is exported under another name or in a family:
  `@cudnn_api(stability="experimental", name="cudnn.ops.dsa.indexer_forward")`.
- A call emits an NVTX range named for the public name. A launch emits
  `cudnn.kernel.<label>` inside it.
- Ranges are on when an NVTX tool such as Nsight Systems is attached.
  `CUDNN_FRONTEND_NVTX=1` forces them on and `0` off. When they are off,
  `cudnn_api` returns the function unchanged.
- The ranges use the `nvtx` package when it is installed, otherwise PyTorch's
  NVTX binding when PyTorch is loaded. Without either, no range is emitted and
  nothing fails.
- A JAX op emits no range while JAX is tracing it (`jax.jit`, `jax.grad`,
  `jax.vmap`): that call records the op and launches nothing. A jitted JAX call
  therefore carries no range; an eager call carries the API range.
