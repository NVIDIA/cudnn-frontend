# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EP1 and EP2 batch invariance for gated and single-projection experts at the public MoeEp boundary."""

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from determinism_utils import assert_bitwise, assert_replays
from moe_ep.moe_ep_test_support import _join_spawned_with_deadline, _mxfp8_test_device
from moe_ep.test_megamoe_inference_bi import _first_column, _require_support
from moe_ep.test_moe_ep_batch_invariance import _SUPPORTED_ARCHITECTURES, _select_tokens


def _operand(values, scales, width, fmt):
    """Build an activation or expert bank with only the first K coordinate populated."""
    from cudnn import BlockScaledTensor, MoeFormat

    if fmt is MoeFormat.BF16:
        return _first_column(values * scales, width, torch.bfloat16).movedim(-1, 1).contiguous()

    nvfp4 = fmt is MoeFormat.NVFP4
    dtype = {MoeFormat.MXFP8: torch.float8_e4m3fn, MoeFormat.MXFP8_E5M2: torch.float8_e5m2}.get(fmt, torch.uint8)
    data = _first_column(values, width, dtype).movedim(-1, 1).contiguous()
    block = 16 if nvfp4 else 32
    scale = scales.unsqueeze(1).repeat_interleave(width // block, dim=1).to(torch.float8_e4m3fn if nvfp4 else torch.float8_e8m0fnu)
    logical_shape = (values.shape[0], width, *values.shape[1:])
    return BlockScaledTensor(data=data, scale=scale, logical_shape=logical_shape, axis=1, format=fmt)


@contextmanager
def _reject_before_launch():
    """Keep staging and the rank exchanges real, but never run a kernel on a lone peer."""
    from cudnn.moe_ep._megamoe_backend._bi_forward import _ForwardPlan

    forward = _ForwardPlan.forward

    def guarded(plan, *args, **kwargs):
        with patch.object(plan, "run", side_effect=AssertionError("unexpected MegaMoE launch")):
            return forward(plan, *args, **kwargs)

    with patch.object(_ForwardPlan, "forward", guarded):
        yield


def _check_bf16_retries(op, x, fc1, fc2, ids, scores, rank):
    from cudnn.moe_ep._megamoe_backend._bi_weights import BiWeights

    with _reject_before_launch():
        # Reject a bad shard both before initialization and after a failed first pack.
        for _ in range(2):
            with pytest.raises(ValueError if rank == 0 else RuntimeError, match="fc1_weight"):
                op(x, fc1[:1] if rank == 0 else fc1, fc2, ids, scores)
            failure = patch.object(BiWeights, "prepare", side_effect=ValueError("injected pack failure")) if rank == 0 else nullcontext()
            with failure, pytest.raises(ValueError if rank == 0 else RuntimeError, match="injected pack failure"):
                op(x, fc1, fc2, ids, scores)
    # The next call in the format test retries with valid inputs and checks the reference.


def _check_bf16_training(train, x, ids, scores, fc1, fc2, expected):
    from cudnn import MoeEpForwardWeights, MoeEpTrainingForwardOutputs

    requirements = train.prepare_training(device=x.device)

    def allocate(name):
        shape, stride, dtype, _ = requirements[name]
        return torch.empty_strided(shape, stride, device=x.device, dtype=dtype)

    out = MoeEpTrainingForwardOutputs(output=train.training_symmetric_buffers()["output"], fc1_preact=allocate("fc1_preact"), fc1_a=allocate("fc1_a"))
    assert out.output.dtype == expected.dtype
    weights = MoeEpForwardWeights(fc1, fc2)
    if train.ep_size == 2:
        # Inference has warmed up, but this training plan still needs all ranks.
        local = dist.get_rank() == 0
        with _reject_before_launch():
            with pytest.raises(TypeError if local else RuntimeError, match="out.fc1_a"):
                train.training_forward(x, ids, scores, weights=weights, out=replace(out, fc1_a=None) if local else out)
            with pytest.raises(ValueError if local else RuntimeError, match="topk_idx"):
                train.training_forward(x, -torch.ones_like(ids) if local else ids, scores, weights=weights, out=out)
            with pytest.raises(TypeError if local else RuntimeError, match="MoeEpForwardWeights"):
                train.training_forward(x, ids, scores, weights=fc1 if local else weights, out=out)
    for rows in (torch.arange(len(x), device=x.device), torch.tensor([len(x) - 1, 4, 4, 2], device=x.device)):
        for _ in range(2):
            y = train.training_forward(x[rows], ids[rows], scores[rows], weights=weights, out=out)
            assert_bitwise({"output": y}, {"output": expected[rows]}, "BF16 training versus rollout")
        if train.ep_size == 1:
            # Dispatch can permute tokens within a padded expert segment.
            # Only the first hidden coordinate varies in these inputs.
            offset = 0
            for expert in range(len(fc1)):
                routed = x[rows[(ids[rows] == expert).nonzero(as_tuple=True)[0]]]
                if not len(routed):
                    continue
                section = slice(offset, offset + len(routed))
                actual = out.fc1_a[section]
                order = actual[:, 0].argsort()
                routed = routed[routed[:, 0].argsort()]
                preact = routed[:, :1] * fc1[expert, 0]
                if train.config.data_path.act_func is None:
                    preact = preact.unflatten(1, (2, -1, 16)).transpose(1, 2).flatten(1)
                assert_bitwise(
                    {"fc1_a": actual[order], "fc1_preact": out.fc1_preact[section][order]},
                    {"fc1_a": routed, "fc1_preact": preact},
                    "BF16 training auxiliary outputs",
                )
                offset += (len(routed) + 127) // 128 * 128

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = train.training_forward(x, ids, scores, weights=weights, out=out)
    graph.replay()
    assert_bitwise({"output": y}, {"output": expected}, "BF16 training graph replay")
    if train.ep_size == 1:
        other = MoeEpForwardWeights(torch.zeros_like(fc1), fc2)
        assert not train.training_forward(x, ids, scores, weights=other, out=out).count_nonzero()
        graph.replay()
        assert_bitwise({"output": y}, {"output": expected}, "BF16 training replay after changing eager weights")

    # Switching roles must leave both plans warm.
    with patch.object(dist, "all_gather_object", side_effect=AssertionError("unexpected steady-state preflight")):
        rollout = train(x, fc1, fc2, ids, scores)
        y = train.training_forward(x, ids, scores, weights=weights, out=out)
    assert_bitwise({"output": y}, {"output": expected}, "training after rollout")
    assert_bitwise({"output": rollout}, {"output": expected}, "rollout after training")


_FORMATS = {
    "bf16": ("bf16", None),
    "mxfp8_e4m3": ("mxfp8", None),
    "mxfp8_e5m2": ("mxfp8_e5m2", None),
    "nvfp4": ("nvfp4", None),
    "mxfp4": ("mxfp4", None),
    "mxfp4_mxfp8": ("mxfp4", "mxfp8"),
    "bf16_nvfp4": ("nvfp4", "bf16"),
    "bf16_mxfp8_e4m3": ("mxfp8", "bf16"),
    "bf16_mxfp8_e5m2": ("mxfp8_e5m2", "bf16"),
}
_POINTWISE = {f"bf16_{act}_{fmt}": (act, fmt) for act in ("identity", "srelu", "tanh_clamp_srelu_act") for fmt in ("bf16", "fp32")}


def _pointwise_weights_and_reference(x, ids, scores, down, shard, intermediate, act_func, clamp):
    # Select every FC1 channel independently in FC2 to expose any gate/up permutation.
    experts, hidden = down.shape
    channels = torch.arange(intermediate, device=x.device)
    values = x.new_tensor([-1.25, 0.375, 0.52734375, 1.9921875, 8.0])
    projection = values[(torch.arange(experts, device=x.device)[:, None] + channels) % len(values)]
    fc1 = _first_column(projection[shard], hidden, x.dtype).transpose(1, 2).contiguous()
    outputs = torch.arange(hidden, device=x.device)
    selected = outputs % intermediate
    fc2 = x.new_zeros((len(fc1), intermediate, hidden))
    fc2[:, selected, outputs] = down[shard].bfloat16()

    # Round at each handoff. The two BF16 route contributions add in FP32.
    z = (x[:, 0, None, None] * projection[ids]).float()
    if clamp is not None:
        z = (clamp * torch.tanh(z / clamp)).bfloat16().float()
    if act_func != "identity":
        z = z.relu().square().bfloat16().float()
    v = (z * scores[..., None]).bfloat16().float()
    terms = (v[..., selected] * down[ids]).bfloat16().float()
    return fc1, fc2, terms.sum(1)


def _check_bi_format(kind, group=None, *, async_ids=False):
    import cudnn
    from cudnn import MoeEpConfig, MoeEpDataPathConfig, MoeEpModelConfig, MoeEpParallelConfig, MoeFormat

    act_func, output_format = _POINTWISE.get(kind, (None, "bf16"))
    output_dtype = torch.float32 if output_format == "fp32" else torch.bfloat16
    clamp = 16.0 if act_func == "tanh_clamp_srelu_act" else None
    capacity, experts, hidden, topk = 257, 4, 512, 2
    intermediate = 320 if act_func else 512
    rank, world = (0, 1) if group is None else (group.rank(), group.size())
    tokens = capacity - 4 * rank
    local = experts // world
    shard = slice(rank * local, (rank + 1) * local)
    weight_format, activation_format = _FORMATS["bf16" if act_func else kind]
    weight_format = MoeFormat(weight_format)
    activation_format = MoeFormat(activation_format) if activation_format else None
    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=experts, hidden_size=hidden, intermediate_size=intermediate, top_k=topk),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=capacity, ep_group=group),
        batch_invariant=True,
        data_path=MoeEpDataPathConfig(
            operand_format=weight_format,
            activation_format=activation_format,
            act_func=act_func,
            tanh_clamp_scale=clamp,
            output_format=MoeFormat(output_format),
            apply_topk_in_fc1=kind not in ("bf16_nvfp4", "mxfp4_mxfp8"),
        ),
    )

    down = 1 + (torch.arange(experts, device="cuda")[:, None] + torch.arange(hidden, device="cuda")) % 4
    down[:, 1::2].neg_()
    factors = torch.where(down.abs() <= 2, 0.5, 2.0)

    row = torch.arange(tokens, device="cuda")
    # At EP2 each row uses one expert on each rank. The peer owns a
    # different FC1 projection and FC2 row, and sees different source tokens.
    ids = ((row[:, None] + world * torch.arange(topk, device="cuda")) % experts).int()
    if async_ids:
        config = replace(config, validation_mode="async")
        ids = ids.long()
    scores = torch.tensor([0.73, 0.19] if act_func else [0.5, 0.25], device="cuda").repeat(tokens, 1)
    codes = torch.full_like(row, 3 if weight_format is MoeFormat.NVFP4 else 2)
    scales = 1.0 + (row // 3 + rank) % 2
    x = _operand(codes, scales, hidden, MoeFormat.BF16)
    fmt = activation_format or weight_format
    activations = [x]
    if fmt is not MoeFormat.BF16:
        activations.append(_operand(codes, scales, hidden, fmt))

    if act_func:
        x[:, 0].add_(3 / 32)  # Make the preactivation sensitive to rounding before the clamp.
        fc1, fc2, reference = _pointwise_weights_and_reference(x, ids, scores, down * factors, shard, intermediate, act_func, clamp)
        reference = reference.to(output_dtype)
    else:
        # Gate and up differ in both payload and scale, so incorrect interleaving
        # of either plane changes the first intermediate channel fed to FC2.
        gate = torch.full((local, intermediate), 2, device="cuda")
        up_scale = (1 + rank) * gate / 8
        fc1 = _operand(torch.cat((gate, 2 * gate), dim=1), torch.cat((gate.float(), up_scale), dim=1), hidden, weight_format)
        fc2 = _operand(down[shard], factors[shard], intermediate, weight_format)
        # For x in {2, 4} or NVFP4's {3, 6}, SiLU(4*x)*x rounds to 4*x^2.
        # Each destination's up projection contributes an additional factor of 1 or 2.
        value = codes * scales
        activated = (torch.nn.functional.silu(4 * value) * value).bfloat16().float()
        terms = activated[:, None] * (1 + ids // local) * scores
        reference = (terms[:, :, None] * (down * factors)[ids]).sum(1).bfloat16()
    with cudnn.MoeEp(config) as op:
        if group is not None and kind == "bf16":
            _check_bf16_retries(op, x, fc1, fc2, ids, scores, rank)
        full = assert_replays(lambda: {"output": op(x, fc1, fc2, ids, scores)})
        assert full["output"].dtype == output_dtype
        torch.testing.assert_close(full["output"], reference, rtol=0, atol=0)
        for activation in activations:
            for indices in ([4], [4, 2, tokens - 1, 0, 4][: 5 - rank]):
                rows = torch.tensor(indices, device="cuda")
                y = op(_select_tokens(activation, rows), fc1, fc2, ids[rows], scores[rows])
                assert_bitwise({"output": y}, {"output": full["output"][rows]}, f"{kind} rows={indices}")

        if group is None:
            # Replay uses the original addresses, including the operator's cached weight pack.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = op(x, fc1, fc2, ids, scores)
            graph.replay()
            assert_bitwise({"output": y}, full, "graph replay")
            # Keep the captured source weights alive while evicting their private pack.
            other = torch.zeros_like(fc1) if weight_format is MoeFormat.BF16 else replace(fc1, data=torch.zeros_like(fc1.data))
            assert not op(x, other, fc2, ids, scores).count_nonzero()
            graph.replay()
            assert_bitwise({"output": y}, full, "graph replay after changing eager weights")

        if group is None and not kind.startswith("mxfp8_"):
            empty = op(x[:0], fc1, fc2, ids[:0], scores[:0])
            assert empty.shape == (0, hidden)
            # A one-row slice can be contiguous with an unaligned pointer
            # and a noncanonical leading stride.
            shifted = x.new_empty((1, hidden + 1))[:, 1:]
            shifted.copy_(x[:1])
            y = op(shifted, fc1, fc2, ids[:1], scores[:1])
            assert_bitwise({"output": y}, {"output": full["output"][:1]}, "unaligned input")

        if weight_format is MoeFormat.BF16:
            _check_bf16_training(op, x, ids, scores, fc1, fc2, full["output"])


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("kind", [*_FORMATS, *_POINTWISE])
def test_moe_ep_bi_formats(kind):
    _require_support(kind)
    _check_bi_format(kind)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_moe_ep_async_int64_capture():
    """MXFP8 routing must downcast validated IDs without a host read during capture."""
    _require_support("mxfp8_e4m3")
    _check_bi_format("mxfp8_e4m3", async_ids=True)


def _ep2_worker(rank, init_file, kind):
    from cudnn.moe_ep._megamoe_backend._runtime import get_runtime_manager

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=2, device_id=device, timeout=timedelta(seconds=180))
    try:
        _check_bi_format(kind, dist.group.WORLD)
    finally:
        get_runtime_manager().shutdown()
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("kind", [kind for kind in _FORMATS if not kind.startswith("mxfp8_")] + ["bf16_tanh_clamp_srelu_act_fp32"])
def test_moe_ep_bi_formats_ep2(kind, tmp_path, monkeypatch):
    _mxfp8_test_device(2, architectures=_SUPPORTED_ARCHITECTURES)
    _require_support(kind)
    monkeypatch.setenv("NVIDIA_IMEX_CHANNELS", "0")
    workers = mp.spawn(_ep2_worker, args=(str(tmp_path / "init"), kind), nprocs=2, join=False)
    _join_spawned_with_deadline(workers, timeout_seconds=360, what=f"MoeEp {kind} EP2 workers")
