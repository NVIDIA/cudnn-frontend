# Batch-invariant collectives

These experimental entry points run the collectives of a `torch.distributed` process group with a fixed summation order, so that a sum's bytes depend only on its contributions. An element's sum does not change with the batch around it, the tensor's size, the placement chosen for the transfer, or the rank that computes it. A token therefore gets the same bytes in an inference batch and in a training batch, and every rank receives the same bytes. Each collective has two forms:

- `cudnn.ops.<collective>_forward(input, group=None[, root=0], *, batch_invariant=True)` takes a PyTorch tensor, runs on the current CUDA stream, and returns a `TupleDict` whose one entry, `output`, is a new tensor. Only `batch_invariant=True` is served; the default `False` raises, and `torch.distributed` serves the other collectives.
- `pygraph.<collective>(input[, group=..., root=...])` adds a collective node to a graph. Every rank builds the same graph. The plan runs on the stream of the execute call.

| Collective | Direct call | Graph builder | Input | Output |
| --- | --- | --- | --- | --- |
| All-reduce | `all_reduce_forward` | `all_reduce` | `[d0, ...]` | the sum, `[d0, ...]`, on every rank |
| Reduce-scatter | `reduce_scatter_forward` | `reduce_scatter` | `[N * d0, ...]` | rows `[r * d0, (r + 1) * d0)` of the sum on rank `r` |
| Reduce | `reduce_forward` | `reduce` | `[d0, ...]` | the sum on `root` |
| All-gather | `all_gather_forward` | `all_gather` | `[d0, ...]` | every rank's input in rank order, `[N * d0, ...]` |
| All-to-all | `all_to_all_forward` | `all_to_all` | `[N * d0, ...]` | block `r` holds block `rank` of rank `r`'s input |
| Broadcast | `broadcast_forward` | `broadcast` | `[d0, ...]` | `root`'s input on every rank |
| Gather | `gather_forward` | `gather` | `[d0, ...]` | every rank's input in rank order on `root` |
| Scatter | `scatter_forward` | `scatter` | `[N * d0, ...]` | block `r` of `root`'s input on rank `r` |

`N` is the group size. The leading dimension is the one split or concatenated, as in `torch.distributed`. `group` is a `torch.distributed.ProcessGroup` (`None` selects the default group) and `root` is a rank of that group, not a global rank. Reduce and gather deliver to `root` only: the direct call returns `None` on the other ranks, and a graph leaves their output buffer untouched. Broadcast and scatter read only `root`'s input; the other ranks supply a tensor of the same shape and dtype.

## Numerics

All-reduce, reduce-scatter and reduce add BF16, FP16 or FP32 tensors. Every output element is

```text
round(((x_0 + x_1) + x_2) + ... + x_{N-1})
```

over the `N` contributions in group-rank order. The sum starts from rank 0's value widened to FP32. Each addition is an FP32 addition rounded to nearest even that keeps subnormals. The result is rounded once to the tensor's dtype (no rounding for FP32). A NaN result has no specified payload. With `N = 1` the output equals the input for finite values.

The order does not change with the batch: NCCL and the custom all-reduce kernels of serving frameworks choose an algorithm, and with it the summation order, from the message size, the rank count and the topology, so the same token can be summed in different orders in two batches. Here the order is fixed by the definition above.

All-gather, all-to-all, broadcast, gather and scatter copy bytes of any dtype exactly.

## Placement

The bytes move through the caller's process group, which only copies them; the additions run in this package's kernel after the data arrives. An all-reduce uses one of two placements, chosen from the size:

- **one-shot**: every rank gathers all `N` inputs into the workspace and adds them. One collective call; `N` times the input's bytes of workspace.
- **two-shot**: the ranks exchange `1/N` slices (all-to-all), each rank adds its slice into the output, and the ranks gather the summed slices in place. Two collective calls; the input's bytes of workspace. Eligible when the element count divides into `N` slices of whole 16-byte vectors.

Both placements add every element in the order above, so the choice changes time and workspace, never bytes. Reduce-scatter exchanges slices and adds each rank's slice; reduce gathers onto `root` and adds there. Because the additions happen after the transfer, these collectives move more bytes than an all-reduce that adds in flight; use them where rollout and training must agree bit for bit.

## Direct call

```python
import torch
import torch.distributed as dist
import cudnn

dist.init_process_group("nccl")
torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())

x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
y = cudnn.ops.all_reduce_forward(x, batch_invariant=True)["output"]
shard = cudnn.ops.reduce_scatter_forward(x, batch_invariant=True)["output"]  # needs 8 % group size == 0
```

The input is a contiguous CUDA tensor with at least one dimension. The output and the workspace are allocated per call on the input's device. The functions are not differentiable.

## Graph

```python
graph = cudnn.pygraph(compute_data_type=cudnn.data_type.FLOAT)
x_desc = graph.tensor_like(x)
y_desc = graph.all_reduce(x_desc)  # graph.reduce(x_desc, root=1), graph.all_gather(x_desc, group=pg), ...
y_desc.set_output(True)
graph.build()

workspace = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device="cuda")
out = torch.empty_like(x)
graph.execute({x_desc: x, y_desc: out}, workspace)
```

The `batch_invariant_collective` engine serves these nodes; its plans carry the `BATCH_INVARIANT` numerical note, which the graph may also request with `select_numeric_notes`. It serves a graph of one collective node whose input and output are dense row-major device tensors of one dtype: BF16, FP16 or FP32 with FP32 (or unset) compute for the reducing collectives, any whole-byte dtype for the copying ones. The input and the output may be one buffer for all-reduce, reduce and broadcast; otherwise the operands and the workspace must not overlap. The graph takes no tuning knobs, shape overrides or dynamic shapes. The output dims are inferred from the input and the group size, so the process group must be initialized before the graph is validated. A graph whose node names a `group` cannot be serialized, and `key()` is unavailable because the backend has no lowering for these nodes. A warm execute allocates no device memory and does not block the host, and it can be captured in a CUDA graph when the process group's backend supports capture (NCCL does).

## Requirements and limits

- The reducing collectives compile one kernel on first use and need CuTe DSL 4.8.0 or newer; SM107 also needs a DSL compiler for CUDA 13.4 or newer. The copying collectives compile nothing.
- Every rank calls with the same shape, dtype, group and `root`, in the same order, as for any collective.
- Only sums are provided. Point-to-point send and receive are not collectives and add nothing, so they are left to `torch.distributed`.
- The all-reduce placement uses an estimate of transfer and addition times that has not been calibrated; a poor choice costs time only.

Device qualification is recorded in the [determinism support table](/operations/determinism) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md)).
