# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eager expert-parallel SwiGLU step, starting at routed BF16 activations.

The torchrun world defines the EP group. Run each backend in a fresh process.
torchrun --standalone --nproc-per-node=gpu benchmark/bench_w4a8_megamoe_vs_te.py --backend compare --tokens 512

Use --backend replay to verify a captured MegaMoE step against eager execution.
Uses nvidia-ml-py when installed for per-rank device sampling, falling back to torch.cuda.mem_get_info.
MegaMoE requires direct peer mappings across the EP group.
The TE baseline uses the MXFP4 custom recipe with PyTorch collectives or native TE NCCL EP.
"""

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import json
import math
import os
import statistics
import threading
import time

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single

# When present, TE must load its CUDA libraries before the frontend.
try:
    import transformer_engine
except (ImportError, OSError):
    pass

import cudnn


def exchange(tensor, send, recv):
    output = tensor.new_empty((sum(recv), *tensor.shape[1:]))
    return all_to_all_single(output, tensor.contiguous(), output_split_sizes=recv, input_split_sizes=send, group=dist.group.WORLD)


class TEExperts(torch.nn.Module):
    """Variable-split all-to-all and local expert grouping outside TE's two GroupedLinear calls."""

    def __init__(self, args, device):
        super().__init__()
        try:
            import transformer_engine.pytorch as te
            from transformer_engine.common.recipe import CustomRecipe
            from transformer_engine.pytorch.custom_recipes.quantizer_factory_zoo import mxfp4_weight_mxfp8_activation_factory
        except ImportError as error:
            raise RuntimeError("TE comparison requires a Transformer Engine build with the MXFP4-weight MXFP8-activation custom recipe") from error

        if not te.is_mxfp4_available():
            raise RuntimeError(te.is_mxfp4_available(return_reason=True))
        self.te = te
        self.routing = args.te_routing
        self.recipe = CustomRecipe(qfactory=mxfp4_weight_mxfp8_activation_factory)
        self.world = dist.get_world_size()
        self.local = args.experts // self.world
        options = dict(device=device, params_dtype=torch.bfloat16, bias=False, fuse_wgrad_accumulation=args.fused)
        if self.routing == "nccl-ep":
            from transformer_engine.pytorch import ep

            # FP32 transport isolates the effect of rounding partial
            # per-rank sums before the final cross-rank reduction.
            payload = torch.float32 if args.te_ep_payload == "fp32" else torch.bfloat16
            if not ep.is_ep_bootstrapped():
                ep.ep_bootstrap(dist.group.WORLD, args.experts, args.tokens, args.hidden, args.topk, max_token_dtype=payload)
            self.ep = ep
            # NCCL EP keeps dispatch handles live until the matching backward.
            pending = args.microbatches if args.grouped else 1
            self.ep_buffers = tuple(
                ep.EpBuffer(args.topk, args.tokens, args.hidden, self.local, alignment=32, payload_dtype=payload, device=device) for _ in range(pending)
            )
            self.next_buffer = 0
        self.fc1 = te.GroupedLinear(self.local, args.hidden, 2 * args.intermediate, **options)
        self.activation = te.ops.ScaledSwiGLU()
        self.fc2 = te.GroupedLinear(self.local, args.intermediate, args.hidden, **options)

    def _mlp(self, grouped, grouped_scores, splits, is_first_microbatch):
        with self.te.autocast(enabled=True, recipe=self.recipe):
            gu = self.fc1(grouped, splits, is_first_microbatch=is_first_microbatch)
            mid = self.activation(gu, grouped_scores)
            return self.fc2(mid, splits, is_first_microbatch=is_first_microbatch)

    def forward(self, x, idx, probs, *, is_first_microbatch):
        t, k = idx.shape
        if self.routing == "nccl-ep":
            buffer = self.ep_buffers[self.next_buffer]
            self.next_buffer = (self.next_buffer + 1) % len(self.ep_buffers)
            grouped, scores, counts = self.ep.ep_dispatch(buffer, x.to(buffer.payload_dtype), idx, probs)
            splits = [((n + 31) // 32) * 32 for n in counts.tolist()]
            if sum(splits) != grouped.size(0):
                raise RuntimeError("NCCL EP receive alignment disagrees with GroupedLinear splits")
            down = self._mlp(grouped.to(x.dtype), scores.reshape(-1), splits, is_first_microbatch)
            return self.ep.ep_combine(buffer, down.to(buffer.payload_dtype), num_local_tokens=t).to(x.dtype)
        if self.routing == "te":
            # Top-k selects distinct experts. Build the dense mask and scores
            # inside the timed path, including the differentiable scatter.
            indices = idx.long()
            mask = idx.new_zeros(t, self.world * self.local).scatter_(1, indices, 1)
            dense = probs.new_zeros(mask.shape).scatter_(1, indices, probs)
            dispatched, routed, row_map = self.te.moe_permute_with_probs(x, dense, mask, t * k)
            counts = mask.sum(0).view(self.world, self.local)
        else:
            flat = idx.flatten().long()
            order = flat.argsort(stable=True)
            counts = flat.new_zeros(self.world * self.local).scatter_add_(0, flat, torch.ones_like(flat)).view(self.world, self.local)
            dispatched = x.index_select(0, order // k)
            routed = probs.flatten().index_select(0, order)
        incoming = torch.empty_like(counts)
        dist.all_to_all_single(incoming, counts)
        # One D2H boundary for PyTorch split lists and TE's m_splits.
        padded = (incoming.sum(0) + 31) // 32 * 32
        sizes = torch.cat([counts.sum(1), incoming.sum(1), padded]).tolist()
        send, recv, splits = sizes[: self.world], sizes[self.world : 2 * self.world], sizes[2 * self.world :]
        # Received order [source, expert] -> [expert, source, padding].
        start = incoming.flatten().cumsum(0).view_as(incoming) - incoming
        dest = padded.cumsum(0) - padded + incoming.cumsum(0) - incoming
        slot = torch.arange(sum(recv), device=x.device) + torch.repeat_interleave((dest - start).flatten(), incoming.flatten(), output_size=sum(recv))
        received = exchange(dispatched, send, recv)
        scores = exchange(routed, send, recv)
        del dispatched, routed
        grouped = x.new_zeros(sum(splits), x.size(1)).index_copy_(0, slot, received)
        grouped_scores = probs.new_zeros(sum(splits)).index_copy_(0, slot, scores)
        down = self._mlp(grouped, grouped_scores, splits, is_first_microbatch)
        returned = exchange(down.index_select(0, slot), recv, send)
        if self.routing == "te":
            return self.te.moe_unpermute(returned, row_map, restore_shape=x.shape)
        inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        return returned.index_select(0, inverse).view(t, k, -1).sum(1, dtype=torch.float32).to(x.dtype)


def build(args, backend, device):
    if backend == "te":
        return TEExperts(args, device)
    model = cudnn.MoeEpModelConfig(num_experts=args.experts, hidden_size=args.hidden, intermediate_size=args.intermediate, top_k=args.topk)
    memory = dict(recompute_fc1=args.recompute_fc1, route_window_size=args.route_window_size)
    if args.compact:
        memory = dict(
            memory_policy=cudnn.MoeEpW4A8MemoryPolicy(
                route_window_size=args.route_window_size,
                fc1_ring_slots=args.fc1_ring_slots,
                dgrad_ring_slots=args.dgrad_ring_slots,
                recycle_wgrad=True,
                wgrad_ring_slots=args.wgrad_ring_slots,
            )
        )
    config = cudnn.MoeEpConfig.for_w4a8_training(
        model,
        max_tokens_per_rank=args.tokens,
        ep_group=dist.group.WORLD,
        capacity_factor=args.capacity_factor,
        physical_recv_pool_rows=args.recv_rows,
        swiglu_io_precision=args.swiglu_io_precision,
        combine_reduction=args.combine_reduction,
        symmetric_backend=args.symmetric_backend,
        fc1_ring_slots=args.fc1_ring_slots,
    )
    layout = cudnn.MoeEpFc1WeightLayout.GATE_THEN_UP if args.standard else config.data_path.fc1_weight_layout
    config = replace(config, data_path=replace(config.data_path, combine_format=cudnn.MoeFormat(args.combine), fc1_weight_layout=layout))
    return cudnn.MoeEpW4A8(config, device=device, **memory)


def native_fc1(layer):
    return not isinstance(layer, TEExperts) and layer.config.data_path.fc1_weight_layout == cudnn.MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32


def gate_then_up(w):
    return w.reshape(-1, 2, 32, w.shape[-1]).transpose(0, 1).reshape_as(w)


def matrices(layer, index, grad=False):
    if isinstance(layer, TEExperts):
        module = getattr(layer, f"fc{index}")
        weights = [getattr(module, f"weight{e}") for e in range(layer.local)]
        return [w.grad if grad else w for w in weights]
    weight = getattr(layer, f"fc{index}_weight")
    return (weight.grad if grad else weight).unbind()


@torch.no_grad()
def initialize(layer, device, depth=0):
    generator = torch.Generator(device=device).manual_seed(1200 + dist.get_rank() + depth * dist.get_world_size())
    for index in (1, 2):
        for weight in matrices(layer, index):
            bound = math.sqrt(3 / weight.shape[1])
            weight.uniform_(-bound, bound, generator=generator)
            if index == 1 and native_fc1(layer):
                # One-time checkpoint layout conversion, outside the timed step.
                weight.copy_(weight.view(2, -1, 32, weight.shape[-1]).transpose(0, 1).contiguous().view_as(weight))


def batches(args, device):
    generator = torch.Generator(device=device).manual_seed(3200 + dist.get_rank())

    def normal(n):
        return torch.randn(args.tokens, n, device=device, generator=generator, dtype=torch.bfloat16)

    result = []
    for _ in range(args.microbatches):
        x = normal(args.hidden).requires_grad_()
        logits = torch.rand(args.tokens, args.experts, device=device, generator=generator)
        if args.skew:
            # Make a fraction of the batch prefer the first receiving rank.
            logits[: round(args.tokens * args.skew), : args.experts // dist.get_world_size()] += 1
        ids = logits.topk(args.topk).indices.int().contiguous()
        p = normal(args.topk).float().softmax(-1).requires_grad_()
        dy = normal(args.hidden).mul_(1 / math.sqrt(args.hidden) / args.microbatches)
        result.append((x, ids, p, dy))
    return result


def step(layer, opt, data, fused, collect=False, *, grouped=False):
    opt.zero_grad(set_to_none=True)
    saved = {}
    te = isinstance(layer, TEExperts)
    for x, _, p, _ in data:
        x.grad = p.grad = None
    if grouped:
        if te:
            ys = tuple(layer(x, idx, p, is_first_microbatch=(j == 0)) for j, (x, idx, p, _) in enumerate(data))
        else:
            ys = layer.forward_microbatches([(x, idx, p) for x, idx, p, _ in data])
        torch.autograd.backward(ys, [dy for _, _, _, dy in data])
        if collect:
            for j, (y, (x, _, p, _)) in enumerate(zip(ys, data, strict=True)):
                saved.update({f"y{j}": [y.detach()], f"dx{j}": [x.grad], f"dprob{j}": [p.grad]})
        del ys
    else:
        with layer.accumulate_gradients() if fused and not te else nullcontext():
            for j, (x, idx, p, dy) in enumerate(data):
                y = layer(x, idx, p, is_first_microbatch=(j == 0) if te else None)
                y.backward(dy)
                if collect:
                    saved.update({f"y{j}": [y.detach()], f"dx{j}": [x.grad], f"dprob{j}": [p.grad]})
                del y
    if fused and te:
        for param in layer.parameters():
            param.grad = param.main_grad
    opt.step()
    if collect:
        for i in (1, 2):
            saved[f"dw{i}"] = matrices(layer, i, True)
    return saved


def reduce_max(values, device):
    values = torch.tensor(values, device=device, dtype=torch.float64)
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    return values.tolist()


def report(record):
    if dist.get_rank() == 0:
        print(json.dumps(record, allow_nan=False), flush=True)


def parity_metrics(left, right, device):
    # Bounded temporary storage even for the full expert matrices.
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    for a, b in zip(left, right, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        a, b = a.detach().flatten().float(), b.detach().flatten().float()
        d = a - b
        totals[:4] += torch.stack([a.dot(a), b.dot(b), a.dot(b), d.dot(d)])
        totals[4] = torch.maximum(totals[4], d.abs().amax())
    aa, bb, ab, dd, peak = totals.unbind()
    # An idle receiver can legitimately have two all-zero WGrads.
    empty = (aa == 0) & (bb == 0)
    cosine = torch.where(empty, 1.0, ab / (aa * bb).sqrt())
    relative = torch.where(empty, 0.0, (dd / bb).sqrt())
    v = torch.stack([-cosine, relative, peak])
    # Preserve any rank's failure across MAX, including a one-sided zero.
    v.masked_fill_(~torch.isfinite(v), math.inf)
    dist.all_reduce(v, op=dist.ReduceOp.MAX)
    negcos, rel, absolute = v.tolist()
    if not all(map(math.isfinite, (negcos, rel, absolute))):
        raise AssertionError("non-finite comparison metric on an EP rank")
    return dict(min_cosine=-negcos, max_relative_l2=rel, max_abs=absolute)


def native_values(w, lut):
    e, n, k2 = w.payload.shape
    codes = torch.stack((w.payload & 15, w.payload >> 4), dim=-1).view(e, n, k2 * 2)
    values = lut[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
    sf = w.scale.view(torch.uint8).reshape(e, n // 128, k2 // 64, 32, 4, 4).permute(0, 1, 4, 3, 2, 5).reshape(e, n, k2 // 16)
    return (values.view(e, n, -1, 32) * torch.exp2(sf.float() - 127).unsqueeze(-1)).view(e, n, -1)


@torch.no_grad()
def check_weights(mega, te, device):
    from transformer_engine.pytorch.tensor.mxfp4_tensor import MXFP4Quantizer

    mega.refresh_weights()
    pair = mega._weights
    mismatches = []
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
    # Check every expert, one at a time to bound temporary storage.
    for index, forward, backward in ((1, pair.forward.fc1, pair.backward.w1_transpose), (2, pair.forward.fc2, pair.backward.w2_transpose)):
        for col, w in ((False, forward), (True, backward)):
            quant = MXFP4Quantizer(rowwise=not col, columnwise=col)
            count = torch.zeros((), device=device, dtype=torch.int64)
            for expert, master in enumerate(matrices(te, index)):
                ref = quant(master).dequantize(dtype=torch.float32)
                sl = slice(expert, expert + 1)
                sample = cudnn.MoeEpNativeWeight(w.payload[sl], w.scale[sl], w.layout_id)
                v = native_values(sample, lut)[0]
                if col:
                    v = v.T
                if index == 1:
                    v = gate_then_up(v)
                count += (v != ref).sum()
            mismatches.append(count)
    bad = torch.stack(mismatches)
    dist.all_reduce(bad)
    report(dict(weight_mismatches=bad.tolist()))
    return not bad.any().item()


def optimizer(layers, args):
    if args.fused and isinstance(layers[0], TEExperts):
        for param in layers.parameters():
            param.main_grad = torch.empty_like(param)
    return torch.optim.SGD(layers.parameters(), lr=args.lr, foreach=True)


def build_layers(stack, args, backend, device):
    layers = torch.nn.ModuleList()
    for depth in range(args.layers):
        layer = build(args, backend, device)
        if backend == "mega":
            stack.enter_context(layer)
        initialize(layer, device, depth)
        layers.append(layer)
    if backend == "mega" and args.share_workspace:
        cudnn.MoeEpW4A8.prepare_shared(layers)
    return layers


def compare(args, device, data):
    with ExitStack() as stack:
        mega = build_layers(stack, args, "mega", device)
        te = build_layers(stack, args, "te", device)
        passed = True
        for left, right in zip(mega, te, strict=True):
            passed &= check_weights(left, right, device)
        opts = [optimizer(group, args) for group in (mega, te)]

        def collect(layers, opt):
            if len(layers) > 1:
                return stacked_step(layers, opt, data, collect=True)
            layer = layers[0]
            tensors = step(layer, opt, data, args.fused, True, grouped=args.grouped)
            if native_fc1(layer):
                tensors["dw1"] = map(gate_then_up, tensors["dw1"])
            return tensors

        for j in range(args.steps):
            a = collect(mega, opts[0])
            b = collect(te, opts[1])
            result = {name: parity_metrics(a[name], b[name], device) for name in a}
            report(dict(step=j, metrics=result))
            passed &= all(v["min_cosine"] >= args.min_cosine and v["max_relative_l2"] <= args.max_rel for v in result.values())
            del a, b
        torch.cuda.synchronize()
    if not passed:
        raise AssertionError("weight equality or end-to-end numerical gate failed")


def verify_replay(args, device, data):
    """Replay the same graph after changing routes and updating the masters."""
    with ExitStack() as stack:
        layers = build_layers(stack, args, "mega", device)
        opt = optimizer(layers, args)
        layer = layers[0]

        def train():
            return step(layer, opt, data, args.fused, collect=True, grouped=args.grouped)

        for _ in range(args.warmup):
            train()
        replay = layer.capture_step(train)
        try:
            for j in range(args.steps):
                with torch.no_grad():
                    for x, idx, _, _ in data:
                        x.neg_()
                        idx.copy_(idx.roll(1, 0))
                    before = [w.clone() for w in layer.parameters()]
                captured = replay()
                with torch.no_grad():
                    updated = [w.clone() for w in layer.parameters()]
                    for param, saved in zip(layer.parameters(), before):
                        param.copy_(saved)
                    del before
                eager = train()
                # Compare the actual SGD result in addition to the tensors exposed by step.
                captured = {**captured, "updated": updated}
                eager["updated"] = list(layer.parameters())
                metrics = {name: parity_metrics(captured[name], eager[name], device) for name in eager}
                report(dict(replay=j, metrics=metrics))
                if not all(v["max_relative_l2"] <= 1e-5 for v in metrics.values()):
                    raise AssertionError("graph replay differs from eager execution")
                del eager, updated, captured
        finally:
            replay.reset()


class DevicePeak:
    """Sample the rank's CUDA device, respecting CUDA_VISIBLE_DEVICES on each host."""

    def __init__(self, device):
        self.device = device
        self.stop = threading.Event()
        self.error = None
        self._use_nvml = True

    def _sample(self):
        if self._use_nvml:
            try:
                return torch.cuda.device_memory_used(self.device)
            except (ImportError, ModuleNotFoundError, RuntimeError):
                self._use_nvml = False
        free, total = torch.cuda.mem_get_info(self.device)
        return total - free

    def __enter__(self):
        self.peak = self._sample()

        def poll():
            try:
                while not self.stop.wait(0.01):
                    self.peak = max(self.peak, self._sample())
            except Exception as error:
                self.error = error

        self.thread = threading.Thread(target=poll)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def stacked_step(layers, opt, data, *, collect=False):
    # Isolate the effect of multiple simultaneously live layers. Reuse the
    # supplied routing decisions and accumulate dProbability across layers.
    opt.zero_grad(set_to_none=True)
    ((x, ids, probs, dy),) = data
    x.grad = probs.grad = None
    y = x
    snapshots = {}
    for depth, layer in enumerate(layers):
        y = layer(y, ids, probs, is_first_microbatch=True)
        if collect:
            snapshots[f"y{depth}"] = [y.detach()]
    y.backward(dy)
    opt.step()
    if collect:
        snapshots.update(dx0=[x.grad], dprob0=[probs.grad])
        for depth, layer in enumerate(layers):
            dw1 = matrices(layer, 1, True)
            snapshots[f"dw1_layer{depth}"] = map(gate_then_up, dw1) if native_fc1(layer) else dw1
            snapshots[f"dw2_layer{depth}"] = matrices(layer, 2, True)
    return snapshots


def profile_phases(layer, opt, data, device, iters):
    """Profile ordinary single-microbatch execution separately from wall timing."""
    ((x, ids, probs, dy),) = data
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(iters)]
    dist.barrier()
    torch.cuda.synchronize()
    for start, forwarded, backwarded, done in events:
        opt.zero_grad(set_to_none=True)
        x.grad = probs.grad = None
        start.record()
        y = layer(x, ids, probs, is_first_microbatch=True)
        forwarded.record()
        y.backward(dy)
        backwarded.record()
        opt.step()
        done.record()
        del y
    torch.cuda.synchronize()
    phases = ("forward", "backward", "sgd")
    samples = [a.elapsed_time(b) for row in events for a, b in zip(row, row[1:])]
    maxima = reduce_max(samples, device)
    report(dict(phase_ms={key: statistics.median(maxima[i :: len(phases)]) for i, key in enumerate(phases)}))


def measure(args, device, data):
    torch.cuda.reset_peak_memory_stats()
    with DevicePeak(device) as peak:
        with ExitStack() as stack:
            layers = build_layers(stack, args, args.backend, device)
            layer = layers[0]
            if args.backend == "mega":
                report(dict(routes=layer.receive_capacity, window_routes=layer.route_window_size, padded_rows=layer.physical_recv_pool_rows))
            opt = optimizer(layers, args)

            def train():
                if args.layers > 1:
                    stacked_step(layers, opt, data)
                else:
                    step(layer, opt, data, args.fused, grouped=args.grouped)

            for _ in range(args.warmup):
                train()
            torch.cuda.synchronize()
            cold = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(args.rounds):
                dist.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(args.iters):
                    train()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000 / args.iters)
            memory = (cold, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
            values = [*layers.parameters(), *(w.grad for w in layers.parameters()), *(v.grad for x, _, p, _ in data for v in (x, p))]
            failed = any(v is None or not torch.isfinite(torch.linalg.vector_norm(v, dtype=torch.float32)).item() for v in values)
            failed, cold, steady, reserved, *times = reduce_max([int(failed), *memory, *times], device)
            if failed:
                raise RuntimeError("missing or non-finite parameters or gradients on an EP rank")
            del values
            if args.profile_phases:
                profile_phases(layer, opt, data, device, args.iters * args.rounds)
            dist.barrier()
    failed, peak_bytes = reduce_max([int(peak.error is not None), peak.peak], device)
    if failed:
        raise RuntimeError("device memory sampling failed on an EP rank") from peak.error
    report(
        dict(
            ms=times,
            median_ms=statistics.median(times),
            cold_alloc_mib=cold / 2**20,
            steady_alloc_mib=steady / 2**20,
            reserved_mib=reserved / 2**20,
            device_peak_mib=peak_bytes / 2**20,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("mega", "te", "compare", "replay"))
    parser.add_argument(
        "--te-routing",
        choices=("torch", "te", "nccl-ep"),
        default="torch",
        help="PyTorch or TE permutation with variable-split all-to-all, or native TE NCCL EP transport.",
    )
    parser.add_argument("--profile-phases", action="store_true", help="Follow the timing run with CUDA-event phase measurements for one ordinary microbatch.")
    parser.add_argument(
        "--te-ep-payload",
        choices=("bf16", "fp32"),
        default="bf16",
        help="TE NCCL EP transport dtype. FP32 keeps rank partials in full precision. Grouped linear layers still use BF16 interfaces.",
    )
    parser.add_argument("--layers", type=int, default=1, help="Chain independent expert layers for single-microbatch timing or comparison.")
    parser.add_argument("--grouped", action="store_true", help="Use one ordinary autograd backward over all microbatches.")
    parser.add_argument("--skew", type=float, default=0.0, help="Fraction of source tokens prioritizing rank zero.")
    parser.add_argument("--share-workspace", action="store_true", help="Prepare stacked MegaMoE layers with one workspace.")
    parser.add_argument("--compact", action="store_true", help="Checkpoint FC1, bound DGrad and recycle WGrad scratch.")
    parser.add_argument("--wgrad-ring-slots", type=int, default=1, help="Bound the number of live WGrad windows with --compact.")
    parser.add_argument("--dgrad-ring-slots", type=int, help="Override the compact DGrad ring floor, or zero to disable.")
    parser.add_argument("--recompute-fc1", action="store_true", help="Rebuild FC1 during backward, with automatic lossless windows by default.")
    parser.add_argument("--route-window-size", type=int, help="Route budget per receiver per pass. Zero disables windowing.")
    parser.add_argument("--fc1-ring-slots", type=int, help="Minimum number of activation slots. Zero disables the ring.")
    parser.add_argument("--capacity-factor", type=float, help="MegaMoE receive capacity in multiples of mean load.")
    parser.add_argument("--fused", action="store_true", help="Accumulate WGrad directly into BF16 gradient buffers for both backends.")
    parser.add_argument(
        "--swiglu-io-precision",
        choices=("bf16", "fp32"),
        default="fp32",
        help="Round MegaMoE SwiGLU inputs and outputs at BF16 module boundaries or retain FP32 intermediates.",
    )
    parser.add_argument("--standard", action="store_true", help="Use gate-then-up master parameters for MegaMoE.")
    parser.add_argument("--recv-rows", type=int, help="Explicit MegaMoE padded capacity. Uses rolling DGrad and fails on overflow.")
    parser.add_argument("--symmetric-backend", choices=("nvshmem", "torch"), default="nvshmem")
    parser.add_argument("--combine-reduction", choices=("flat", "rank_bf16"), default="flat")
    parser.add_argument("--combine", choices=("bf16", "mxfp8"), default="bf16")
    for name, default in dict(tokens=512, hidden=7168, intermediate=2048, experts=256, topk=8, microbatches=1, warmup=3, iters=5, rounds=5, steps=2).items():
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=0.00005)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-rel", type=float, default=0.04)
    args = parser.parse_args()
    if args.share_workspace and (args.layers < 2 or args.backend == "te"):
        parser.error("--share-workspace requires multiple MegaMoE layers")
    if args.wgrad_ring_slots != 1 and not args.compact:
        parser.error("--wgrad-ring-slots requires --compact")
    if args.dgrad_ring_slots is not None and not args.compact:
        parser.error("--dgrad-ring-slots requires --compact")
    if args.te_ep_payload != "bf16" and (args.te_routing != "nccl-ep" or args.backend not in ("te", "compare")):
        parser.error("--te-ep-payload fp32 requires --te-routing nccl-ep and --backend te or compare")
    if args.profile_phases and (args.layers != 1 or args.microbatches != 1 or args.backend not in ("mega", "te") or args.grouped or args.fused):
        parser.error("phase profiling requires one ordinary microbatch, one layer and the mega or te backend")
    if args.layers < 1 or (args.layers > 1 and (args.fused or args.grouped or args.microbatches != 1 or args.backend == "replay")):
        parser.error("stacked layers require one ordinary microbatch in timing or comparison mode")
    if args.grouped and args.fused:
        parser.error("--grouped uses ordinary autograd, incompatible with --fused")
    if not 0 <= args.skew <= 1:
        parser.error("--skew must be in [0,1]")
    if args.standard and args.fused:
        parser.error("standard FC1 layout is incompatible with fused mode")
    if args.capacity_factor is not None and args.recv_rows is not None:
        parser.error("--capacity-factor and --recv-rows are mutually exclusive")
    if args.backend == "te" and (
        args.recompute_fc1
        or args.compact
        or args.route_window_size is not None
        or args.fc1_ring_slots is not None
        or args.standard
        or args.capacity_factor is not None
        or args.recv_rows is not None
        or args.swiglu_io_precision != "fp32"
        or args.symmetric_backend != "nvshmem"
        or args.combine_reduction != "flat"
        or args.combine != "bf16"
    ):
        parser.error("FC1 layout, receive pool and combine options apply to MegaMoE only")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        if (
            args.experts % dist.get_world_size()
            or args.topk > args.experts
            or min(args.tokens, args.steps, args.warmup, args.iters, args.rounds, args.microbatches) < 1
        ):
            raise ValueError("invalid expert, token or iteration counts")
        report(dict(config=vars(args), ep=dist.get_world_size(), torch=torch.__version__, cudnn=cudnn.__version__))
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            data = batches(args, device)
            if args.backend == "replay":
                verify_replay(args, device, data)
            elif args.backend == "compare":
                compare(args, device, data)
            else:
                measure(args, device, data)
    finally:
        if args.te_routing == "nccl-ep" and args.backend in ("te", "compare"):
            try:
                from transformer_engine.pytorch import ep
            except ImportError:
                ep = None
            if ep is not None and ep.is_ep_bootstrapped():
                torch.cuda.synchronize()
                ep.ep_finalize()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
