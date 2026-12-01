# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine selection under the BATCH_INVARIANT numerical note."""

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import adversarial, build, weight

pytestmark = pytest.mark.L0


def test_note_selects_the_engine(bi_device):
    x = adversarial(8, 1024, torch.bfloat16, 1, bi_device)
    w = weight(1024, torch.bfloat16, 2, bi_device)
    assert build(x, w)[0].selected_engine.name == "batch_invariant_rmsnorm"
    plain = build(x, w, note=False)[0]
    assert plain.selected_engine is None or plain.selected_engine.name != "batch_invariant_rmsnorm"


def _graph(x, w, *, bias=None, constant_eps=False, compute=cudnn.data_type.FLOAT):
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=compute)
    xt = graph.tensor_like(x)
    wt = graph.tensor_like(w.view(1, -1))
    bt = graph.tensor_like(bias.view(1, -1)) if bias is not None else None
    if constant_eps:
        et = graph.tensor_scalar(1e-6, cudnn.scalar_type.COMPILE_TIME_CONST).set_data_type(cudnn.data_type.FLOAT)
    else:
        et = graph.tensor_like(torch.full((1, 1), 1e-6, dtype=torch.float32), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=bt, epsilon=et)
    y.set_output(True).set_data_type(x.dtype)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return graph


@pytest.mark.parametrize("case", ["bias", "hidden-beyond-the-largest-class", "constant-epsilon", "fp64-compute"])
def test_unsupported_graph_raises_instead_of_falling_back(bi_device, case):
    from cudnn.norm.batch_invariant._spec import MAX_ELEMENTS_PER_THREAD, MAX_LANES

    hidden = MAX_LANES * MAX_ELEMENTS_PER_THREAD + 8 if case == "hidden-beyond-the-largest-class" else 1024
    x = adversarial(8, hidden, torch.bfloat16, 3, bi_device)
    w = weight(hidden, torch.bfloat16, 4, bi_device)
    compute = cudnn.data_type.DOUBLE if case == "fp64-compute" else cudnn.data_type.FLOAT
    graph = _graph(x, w, bias=w.clone() if case == "bias" else None, constant_eps=case == "constant-epsilon", compute=compute)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        graph.build([cudnn.heur_mode.A])


def test_classes_of_one_cta_keep_their_lanes():
    """Every class of at most 65536 elements keeps the granule and lane count it had before rows could span a cluster,
    so its bits are unchanged."""
    from cudnn.norm.batch_invariant import class_for

    for in_dtype, element_bytes in (("bf16", 2), ("fp16", 2), ("fp32", 4)):
        per_lane = 4 * 16 // element_bytes
        for hidden in range(1, 65537):
            vector = min(hidden & -hidden, 16 // element_bytes)
            granules = hidden // vector
            lanes = min(1 << (granules.bit_length() - 1), max(32, min(1024, 1 << (max(1, hidden // per_lane).bit_length() - 1))))
            if -(-granules // lanes) * vector > 64:
                continue  # not a class before: a single CTA could not hold the row
            cls = class_for(hidden, in_dtype)
            assert (cls.vector, cls.lanes) == (vector, lanes), f"{in_dtype} H={hidden}"


def test_rows_fit_the_device_cluster_limit(bi_device, monkeypatch):
    """On a device that co-schedules clusters of at most 8 CTAs, every row that 8 CTAs hold gets a placement of at most
    8, at every row count an override can reach, and a row that needs more declines."""
    from cudnn.norm.batch_invariant import _schedule
    from cudnn.norm.batch_invariant._heuristic import reachable
    from cudnn.norm.batch_invariant._spec import CTA_LANES, class_for

    monkeypatch.setattr(_schedule, "_active_clusters", lambda device, size: 0 if size > 8 else 1)
    for in_dtype in ("bf16", "fp16", "fp32"):
        for hidden in (16384, 65536, 65537, 131072, 524288, 524289):
            cls = class_for(hidden, in_dtype)
            for rows in (1, 64, 32768):
                if cls.lanes > 8 * CTA_LANES:
                    with pytest.raises(NotImplementedError, match="at most 8"):
                        _schedule.select_schedule(rows, hidden, in_dtype, bi_device.index)
                else:
                    assert _schedule.select_schedule(rows, hidden, in_dtype, bi_device.index).knobs.cluster <= 8
            if cls.lanes <= 8 * CTA_LANES:
                assert max(k.cluster for k in reachable(cls, *_schedule.part_for(bi_device.index, cls))) <= 8


def test_cluster_limit_query(bi_device, monkeypatch, caplog):
    """A device with its part's SM count runs the part's largest cluster; if the driver cannot answer, the part's limit
    holds, with a warning."""
    from cudnn.norm.batch_invariant import _schedule
    from cudnn.norm.batch_invariant._spec import class_for

    cls = class_for(131072, "bf16")
    part, sm_count = _schedule.part_for(bi_device.index, cls)
    nominal = _schedule.PART_TABLE[part.family]
    if sm_count >= nominal.sm_count:
        assert part.max_cluster == nominal.max_cluster

    def fail(device, size):
        raise RuntimeError("CUDA_ERROR_NOT_PERMITTED")

    monkeypatch.setattr(_schedule, "_active_clusters", fail)
    assert _schedule.part_for(bi_device.index, cls)[0] == nominal
    assert "could not query occupancy" in caplog.text


def test_rows_of_one_cta_never_query_the_cluster_limit(bi_device, monkeypatch):
    """Building a graph whose rows no placement spreads over a cluster loads no occupancy module, so it waits for no
    work queued on the device."""
    from cudnn.norm.batch_invariant import _schedule

    def query(device, size):
        raise AssertionError("the cluster limit was queried")

    monkeypatch.setattr(_schedule, "_active_clusters", query)
    x = adversarial(8, 8192, torch.bfloat16, 5, bi_device)
    w = weight(8192, torch.bfloat16, 6, bi_device)
    assert build(x, w)[0].selected_engine.name == "batch_invariant_rmsnorm"
