# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cudnn._device.DeviceInfo is the FE's single owner of a GPU's facts: each fact
is queried from the driver once and cached ON the instance, and there is one
instance per CUDA ordinal. Handle.device is that object; frost reads the same one
through thin shims (no parallel introspection stack)."""

import pytest

import cudnn
from cudnn._device import DeviceInfo, device_info, is_available

pytestmark = pytest.mark.L0


def test_device_info_one_per_ordinal_and_caches_on_the_instance():
    if not is_available():
        pytest.skip("no CUDA device")
    device_info.cache_clear()
    d0 = device_info(0)
    assert isinstance(d0, DeviceInfo)
    assert device_info(0) is d0  # one shared instance per ordinal

    # A fact is cached on the INSTANCE (cached_property), not in a free-function cache.
    assert "compute_capability" not in d0.__dict__  # not queried yet
    cc = d0.compute_capability
    assert d0.__dict__["compute_capability"] == cc  # now stored on the instance
    assert d0.sm_version == cc[0] * 10 + cc[1]  # derived, cannot drift from the tuple


def test_total_memory_is_the_device_memory():
    if not is_available():
        pytest.skip("no CUDA device")
    torch = pytest.importorskip("torch")
    assert device_info(0).total_memory == torch.cuda.get_device_properties(0).total_memory > 0


def test_handle_device_is_the_shared_device_info():
    if not is_available():
        pytest.skip("no CUDA device")
    h = cudnn.create_handle()
    try:
        assert isinstance(h.device, DeviceInfo)
        assert h.device is device_info(h.device.ordinal)  # the handle reads the shared object
    finally:
        cudnn.destroy_handle(h)


def test_frost_facts_are_shims_onto_the_common_device_info():
    if not is_available():
        pytest.skip("no CUDA device")
    from cudnn.frost import device as F

    d = device_info(0)
    assert F.compute_capability(0) == d.compute_capability
    assert F.multiprocessor_count(0) == d.sm_count
    assert F.shared_memory_per_block_optin(0) == d.shared_memory_per_block_optin
    assert F.shared_memory_per_multiprocessor(0) == d.shared_memory_per_multiprocessor
    assert F.l2_cache_bytes(0) == d.l2_cache_bytes
    assert F.device_name(0) == d.device_name


def test_dsl_target_error_names_a_device_zero_of_another_part(monkeypatch):
    """A kernel for the current device cannot be built when the DSL would target another part's device 0."""
    from cudnn.frost import device as F

    parts = {0: (8, 0), 1: (10, 0), 2: (8, 0)}
    monkeypatch.setattr(F, "compute_capability", lambda device: parts[device])
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    for current, declined in ((0, False), (1, True), (2, False)):
        monkeypatch.setattr(F, "current_device", lambda current=current: current)
        error = F.dsl_target_error()
        assert (error is not None) == declined, (current, error)
        assert error is None or ("device 0" in error and "CUTE_DSL_ARCH" in error)
    monkeypatch.setattr(F, "current_device", lambda: 1)
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100a")
    assert F.dsl_target_error() is None, "a named target stands"


@pytest.mark.parametrize(
    "current,target,declined",
    [
        (1, "sm_107a", False),
        (1, "sm_100a", True),  # device 0's target, named for the whole process
        (1, "sm_80", True),  # a plain target does not reach another major
        (2, "sm_80", False),  # ... and serves the later parts of its own
        (2, "sm_89a", False),
        (2, "sm_100a", True),
        (3, "sm_120f", False),  # a family target serves the family from its part on
        (3, "sm_121a", False),
        (3, "sm_120a", True),
        (0, "sm_107a", False),  # device 0: the caller's cross-compilation
        (1, "not-a-target", False),  # an unknown name is left to the DSL
    ],
)
def test_dsl_target_error_checks_a_named_target_against_the_current_device(monkeypatch, current, target, declined):
    """A named target stands only where it builds for the current device; device 0 is not checked."""
    from cudnn.frost import device as F

    parts = {0: (10, 0), 1: (10, 7), 2: (8, 9), 3: (12, 1)}
    monkeypatch.setattr(F, "compute_capability", lambda device: parts[device])
    monkeypatch.setattr(F, "current_device", lambda: current)
    monkeypatch.setenv("CUTE_DSL_ARCH", target)
    error = F.dsl_target_error()
    assert (error is not None) == declined, error
    assert error is None or (f"CUTE_DSL_ARCH={target}" in error and f"device {current}" in error)
