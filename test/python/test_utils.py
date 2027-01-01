# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pytest
import torch
import functools

# Repeats for bitwise-determinism checks. A reduction-order race is timing-dependent, so a
# single repeat proves little; overridable for bisecting a flaky one.
DETERMINISM_REPEATS = int(os.environ.get("DETERMINISM_REPEATS", "8"))


def bitwise_bits(t: torch.Tensor) -> torch.Tensor:
    """View a tensor as raw bytes, so comparisons are bitwise rather than by value.

    torch.equal on floats would call +0.0 and -0.0 equal -- a difference a change in
    reduction order can produce.
    """
    return t.contiguous().view(torch.uint8)


def assert_bitwise_runs(launch, repeats=DETERMINISM_REPEATS, label=""):
    """``launch()`` returns a tuple of freshly-written output tensors.  Launch
    ``repeats`` times back to back (single sync at the end) and require every
    run to match run 0 bit for bit (barrier/fence races are timing-dependent;
    any mismatching bit is a failure, there is no tolerance)."""
    # DETERMINISM_REPEATS is settable, and below 2 there is nothing to compare run 0
    # against -- the loop below would be empty and the assertion would pass vacuously.
    assert repeats >= 2, f"{label}: assert_bitwise_runs needs repeats >= 2, got {repeats}"
    runs = [launch() for _ in range(repeats)]
    torch.cuda.synchronize()
    for out in runs[0]:
        assert torch.isfinite(out.float()).all(), f"{label}: non-finite output in run 0"
    for r, outs in enumerate(runs[1:], start=1):
        for i, (a, b) in enumerate(zip(runs[0], outs)):
            assert torch.equal(bitwise_bits(a), bitwise_bits(b)), f"{label}: output {i} differs between run 0 and run {r}"


# decorator function to fork the RNG and set the seed for each tests
def torch_fork_set_rng(seed=None):
    def decorator_(func):
        @functools.wraps(func)
        def wrapper_(*args, **kwargs):
            with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
                if seed is not None:
                    torch.manual_seed(seed)
                return func(*args, **kwargs)

        return wrapper_

    return decorator_


class OperandGpuNotCurrent:
    """A two-GPU process on one GPU, for the cudnn.ops entries that run on their operands' GPU.

    The real GPU holds the operands and reports ``operand_capability``; a second, fake ordinal reporting
    ``current_capability`` is torch's current device. ``torch.cuda.device`` switches between the two, so code that
    leaves the fake one current reads its capability (and, on a one-GPU host, fails to query its stream). Each class in
    ``api_classes`` records its compile and its kernel launch (the current device and the launch's CUDA streams) in
    ``events`` instead of building and running the kernel, and the module-level caches of ``api_modules`` start empty.
    """

    def __init__(self, monkeypatch, operand_capability, current_capability, api_classes, api_modules):
        import sys

        import cudnn._device as cudnn_device
        from cuda.bindings import driver as cuda

        operand = self.operand = torch.cuda.current_device()
        self.other = operand + 1
        self.events = []
        capability = {operand: tuple(operand_capability), self.other: tuple(current_capability)}
        state = {"current": self.other}

        def index(device=None):
            if device is None:
                return state["current"]
            if isinstance(device, int):
                return device
            device = torch.device(device)
            return state["current"] if device.index is None else device.index

        class Device:
            def __init__(self, device):
                self.index = index(device)

            def __enter__(self):
                self.saved, state["current"] = state["current"], self.index

            def __exit__(self, *exc):
                state["current"] = self.saved

        real_info = cudnn_device.device_info

        class Info:
            def __init__(self, ordinal):
                self.compute_capability, self._info = capability[int(ordinal)], real_info(operand)

            def __getattr__(self, name):
                return getattr(self._info, name)

        monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
        monkeypatch.setattr(torch.cuda, "device", Device)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability[index(device)])
        for module in [module for name, module in sys.modules.items() if name.startswith("cudnn") and module is not None]:
            if getattr(module, "device_info", None) is real_info:
                monkeypatch.setattr(module, "device_info", Info)
        for module in api_modules:
            for name, value in list(vars(module).items()):
                if isinstance(value, dict) and (name.startswith("_cache_of_") or name.endswith("_memo")):
                    monkeypatch.setattr(module, name, {})

        def launch(*args, **kwargs):
            streams = [int(value) for value in (*args, *kwargs.values()) if isinstance(value, cuda.CUstream)]
            self.events.append(("launch", state["current"], streams))

        def compile(api):
            self.events.append(("compile", state["current"]))
            api._compiled_kernel = launch

        for api_class in api_classes:
            monkeypatch.setattr(api_class, "compile", compile)

    def expected_events(self):
        """One compile and one launch, both with the operands' GPU current, the launch on its current stream."""
        return [("compile", self.operand), ("launch", self.operand, [torch.cuda.current_stream(self.operand).cuda_stream])]


def operand_and_current_gpus(supports, label):
    """Ordinals ``(operand, current)`` of two different GPUs, for a test that holds its operands on ``operand`` while
    ``current`` is torch's current device. ``operand`` is the first GPU whose ``(major, minor)`` compute capability
    passes ``supports``; ``current`` is another GPU of any architecture. ``label`` names the architecture in skip messages.

    Skips unless both GPUs exist and CuTe DSL compiles for ``operand``: its default compile target is GPU 0's
    architecture, not the operands' GPU, so ``operand`` must have GPU 0's compute capability unless CUTE_DSL_ARCH names
    ``operand``'s architecture. The check reads every GPU, not the current one, so a test calling this overrides its
    module's autouse check of the current GPU.
    """
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    capabilities = [tuple(torch.cuda.get_device_capability(ordinal)) for ordinal in range(count)]
    candidates = [ordinal for ordinal, capability in enumerate(capabilities) if supports(capability)]
    if not candidates:
        pytest.skip(f"needs an {label} GPU")
    if count < 2:
        pytest.skip(f"needs a second GPU besides the {label} GPU")
    operand = candidates[0]
    current = next(ordinal for ordinal in range(count) if ordinal != operand)
    major, minor = capabilities[operand]
    target = f"sm_{major}{minor}a"
    arch = os.environ.get("CUTE_DSL_ARCH")
    if arch is None and capabilities[0] != capabilities[operand]:
        pytest.skip(f"GPU 0 and GPU {operand} have different architectures: set CUTE_DSL_ARCH={target} to run")
    if arch is not None and arch != target:
        pytest.skip(f"CUTE_DSL_ARCH={arch} is not GPU {operand}'s architecture: set CUTE_DSL_ARCH={target} to run")
    return operand, current
