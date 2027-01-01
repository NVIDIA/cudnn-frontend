# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""W4A8 checkpoint format. Version 1 stored the active layout with no tag."""

from __future__ import annotations

from collections import OrderedDict

import torch

from ._config import MoeEpFc1WeightLayout

CANONICAL = MoeEpFc1WeightLayout.GATE_THEN_UP
NATIVE = MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32
CHECKPOINT_VERSION = 2


def convert_fc1(tensor: torch.Tensor, source: MoeEpFc1WeightLayout, target: MoeEpFc1WeightLayout) -> torch.Tensor:
    if not isinstance(source, MoeEpFc1WeightLayout) or not isinstance(target, MoeEpFc1WeightLayout):
        raise TypeError("source and target must be MoeEpFc1WeightLayout values")
    if tensor.ndim != 3 or tensor.shape[1] % 64:
        raise ValueError("FC1 must have shape (local_experts, 2I, H) with I divisible by 32")
    if source is target:
        return tensor
    e, n, h = tensor.shape
    groups = (2, n // 64) if source is CANONICAL else (n // 64, 2)
    return tensor.reshape(e, *groups, 32, h).transpose(1, 2).contiguous().view(e, n, h)


def upgrade_legacy(state_dict, fc1_layout, prefix):
    name = prefix + "fc1_weight"
    metadata = getattr(state_dict, "_metadata", {})
    module = prefix.removesuffix(".")
    entry = metadata.get(module, {})
    if entry.get("version", 1) != 1:
        raise ValueError(f"{name} is not an unversioned or v1 checkpoint")
    upgraded = OrderedDict(state_dict)
    upgraded[name] = convert_fc1(state_dict[name], fc1_layout, CANONICAL)
    upgraded._metadata = OrderedDict(metadata)
    upgraded._metadata[module] = {**entry, "version": CHECKPOINT_VERSION}
    return upgraded


_NAMES = ("fc1_weight", "fc2_weight")


def _geometry(layer):
    m = layer.config.model
    return (m.num_experts, m.hidden_size, m.intermediate_size, m.top_k)


def _optimizer_groups(layer, optimizer):
    groups = {}
    for name in _NAMES:
        param = getattr(layer, name)
        matches = [group for group in optimizer.param_groups if any(p is param for p in group["params"])]
        if len(matches) != 1:
            raise ValueError(f"optimizer must own {name} exactly once")
        groups[name] = matches[0]
    return groups


def _optimizer_name(optimizer):
    cls = type(optimizer)
    return f"{cls.__module__}.{cls.__qualname__}"


def _layout(value, name, source, target):
    return convert_fc1(value, source, target) if name == "fc1_weight" else value


def _scalar(value):
    return isinstance(value, (bool, int, float)) or isinstance(value, torch.Tensor) and value.ndim == 0


@torch.no_grad()
def training_shard(layer, optimizer):
    """Copy one local shard to CPU in canonical order, independent of live tensor storage."""
    _optimizer_groups(layer, optimizer)
    weights, state = {}, {}
    source = layer.config.data_path.fc1_weight_layout
    for name in _NAMES:
        param = getattr(layer, name)

        def snapshot(t):
            return _layout(t.detach().to("cpu", copy=True), name, source, CANONICAL)

        weights[name] = snapshot(param)
        slots = state[name] = {}
        for key, value in optimizer.state.get(param, {}).items():
            if isinstance(value, torch.Tensor) and value.shape == param.shape:
                slots[key] = snapshot(value)
            elif _scalar(value):
                slots[key] = value.detach().to("cpu", copy=True) if isinstance(value, torch.Tensor) else value
            else:
                raise ValueError(f"unsupported optimizer slot {name}.{key}: expected a scalar or full parameter shape")
    return dict(
        version=1,
        layout=CANONICAL.value,
        model=_geometry(layer),
        ep_size=layer._op.ep_size,
        ep_rank=layer._op.ep_rank,
        optimizer=_optimizer_name(optimizer),
        weights=weights,
        state=state,
    )


def _same_scalar(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    return a == b


@torch.no_grad()
def restore_training_shards(layer, optimizer, shards):
    """Stream intersecting expert ranges into local staging, then publish validated state."""
    groups = _optimizer_groups(layer, optimizer)
    if isinstance(shards, dict):
        shards = (shards,)
    total = layer.config.model.num_experts
    local = layer._op.experts_per_rank
    begin = layer._op.ep_rank * local
    target = layer.config.data_path.fc1_weight_layout
    weights = {}
    slots = {name: {} for name in _NAMES}
    covered = set()
    source_size = None
    for shard in shards:
        if shard.get("version") != 1 or shard.get("layout") != CANONICAL.value or shard.get("model") != _geometry(layer):
            raise ValueError("incompatible W4A8 training shard format, layout or model")
        if shard.get("optimizer") != _optimizer_name(optimizer):
            raise ValueError("optimizer type differs from the checkpoint")
        size, rank = shard["ep_size"], shard["ep_rank"]
        if type(size) is not int or size <= 0 or total % size or type(rank) is not int or not 0 <= rank < size:
            raise ValueError("invalid source EP size or shard rank")
        if source_size is not None and source_size != size:
            raise ValueError("mixed source EP sizes")
        source_size = size
        count = total // size
        first = rank * count
        lo, hi = max(begin, first), min(begin + local, first + count)
        if lo >= hi:
            continue
        if rank in covered:
            raise ValueError("duplicate source shard")
        if set(shard["state"]) != set(_NAMES) or set(shard["weights"]) != set(_NAMES):
            raise ValueError("training shard must contain both weights and optimizer records")
        for name in _NAMES:
            param = getattr(layer, name)
            group = groups[name]
            source_shape = (count, *param.shape[1:])

            def copy_slice(dst, src):
                if not isinstance(src, torch.Tensor) or src.shape != source_shape or src.dtype != dst.dtype:
                    raise ValueError(f"inconsistent shape or dtype for {name} or its optimizer slots")
                view = src[lo - first : hi - first]
                dst[lo - begin : hi - begin].copy_(_layout(view, name, CANONICAL, target))

            if not covered:
                weights[name] = torch.empty_like(param)
            copy_slice(weights[name], shard["weights"][name])
            record = shard["state"][name]
            if covered and record.keys() != slots[name].keys():
                raise ValueError(f"inconsistent optimizer slots for {name}")
            for key, value in record.items():
                if _scalar(value):
                    if covered:
                        if not _same_scalar(value, slots[name][key]):
                            raise ValueError(f"inconsistent scalar optimizer slot {name}.{key}")
                    elif isinstance(value, torch.Tensor):
                        device = "cpu" if key == "step" and not (group.get("capturable") or group.get("fused")) else param.device
                        slots[name][key] = value.to(device, copy=True)
                    else:
                        slots[name][key] = value
                elif isinstance(value, torch.Tensor) and value.shape == source_shape:
                    if not covered:
                        slots[name][key] = torch.empty_like(param, dtype=value.dtype)
                    dest = slots[name][key]
                    if _scalar(dest):
                        raise ValueError(f"inconsistent optimizer slot kind for {name}.{key}")
                    copy_slice(dest, value)
                else:
                    raise ValueError(f"unsupported optimizer slot {name}.{key}")
        covered.add(rank)
    if not covered or len(covered) != (begin + local - 1) // count - begin // count + 1:
        raise ValueError("missing source shards for this expert range")
    for name in _NAMES:
        param = getattr(layer, name)
        param.copy_(weights[name])
        param.grad = None
        optimizer.state[param] = slots[name]
    layer.invalidate_weights()
