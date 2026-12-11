# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine selection under the BATCH_INVARIANT numerical note."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import adversarial, build, exact, weight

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


def test_pdl_requires_the_note(bi_device):
    """``enable_pdl`` asks for the batch-invariant engine's launch; without the note no engine takes it."""
    x = adversarial(8, 1024, torch.bfloat16, 5, bi_device)
    w = weight(1024, torch.bfloat16, 6, bi_device)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="enable_pdl"):
        build(x, w, note=False, pdl=True)


#: The probe of :func:`test_pdl_follows_the_process_opt_out`: the PDL launch of every kernel of a built plan whose
#: rmsnorm sets ``enable_pdl``.
_PDL_PROBE = """
import sys

import torch

sys.path.insert(0, sys.argv[2])
from bi_rmsnorm_utils import adversarial, build, weight

device = torch.device("cuda", int(sys.argv[1]))
torch.cuda.set_device(device)
graph, run = build(adversarial(8, 1024, torch.bfloat16, 5, device), weight(1024, torch.bfloat16, 6, device), pdl=True)
run()
torch.cuda.synchronize()
print(sorted({kernel.config.pdl for kernel in graph._compiled_plans[0].kernels.values()}))
"""


@pytest.mark.parametrize("disabled", [False, True], ids=["default", "disabled"])
def test_pdl_follows_the_process_opt_out(bi_device, tmp_path, disabled):
    """``enable_pdl`` launches with PDL unless ``CUDNN_FRONTEND_DISABLE_PDL=1``, which every graph-API plan honours. The
    probe runs in a fresh process: the variable is read when the plan is built, and the compiled cache keys on it."""
    probe = tmp_path / "pdl_probe.py"
    probe.write_text(_PDL_PROBE)
    env = {**os.environ, "CUDNN_FRONTEND_DISABLE_PDL": "1" if disabled else "0"}
    run = subprocess.run([sys.executable, str(probe), str(bi_device.index), str(Path(__file__).parent)], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == str([not disabled])


def test_pdl_is_a_bool():
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = graph.tensor(dim=[8, 64], stride=[64, 1], data_type=cudnn.data_type.BFLOAT16)
    w = graph.tensor(dim=[1, 64], stride=[64, 1], data_type=cudnn.data_type.BFLOAT16)
    eps = graph.tensor(dim=[1, 1], stride=[1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    with pytest.raises(TypeError, match="enable_pdl"):
        graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=x, scale=w, bias=None, epsilon=eps, enable_pdl=1)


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


def test_an_fp32_sum_of_fp32_rows_is_the_rounded_class():
    """Rounding an FP32 sum to FP32 changes nothing, so the FP32-sum form of FP32 rows is the rounded class itself."""
    from cudnn.norm.batch_invariant._spec import class_for

    assert class_for(2048, "fp32", residual=True, fp32_sum=True) == class_for(2048, "fp32", residual=True)
    assert class_for(2048, "bf16", residual=True, fp32_sum=True).name.endswith(",residual-fp32]")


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


@pytest.mark.parametrize("residual", [False, True], ids=["rmsnorm", "add-rmsnorm"])
@pytest.mark.parametrize("quantized", [False, True], ids=["y", "nvfp4"])
def test_pdl_placements_are_reachable(residual, quantized):
    """A plan of a graph with ``enable_pdl`` built for row-count overrides compiles the placements ``reachable`` lists
    for its launches, so the list holds every one ``choose`` returns under PDL, which packs short rows differently: every
    row count up to 2048, then every 13th up to beyond the most waves a rule tests."""
    from cudnn.norm.batch_invariant import class_for
    from cudnn.norm.batch_invariant._heuristic import PART_TABLE, choose, reachable
    from cudnn.norm.batch_invariant._spec import QuantEpilogue

    quant = QuantEpilogue("nvfp4", "e2m1", "gs", "fp32") if quantized else None
    part = PART_TABLE["sm_100"]
    for hidden in (64, 128, 256, 512, 4096):
        cls = class_for(hidden, "bf16", residual, quant)
        placements = reachable(cls, part, part.sm_count, pdl=True)
        rows = [*range(1, 2048), *range(2048, 2**17, 13)]
        assert {choose(cls, r, part, part.sm_count, pdl=True) for r in rows} <= placements, cls.name


@pytest.mark.parametrize("residual", [False, True], ids=["rmsnorm", "add-rmsnorm"])
@pytest.mark.parametrize("recipe", ["tensor", "nvfp4", "nvfp4_b32", "mx", "fp8_1x128"])
def test_quantized_classes_reach_every_scheduled_placement(residual, recipe):
    """A plan built for row-count overrides compiles the placements ``reachable`` lists, so the list holds every one
    ``choose`` returns for a quantized class: every row count up to 2048, then every 13th up to beyond the most waves a
    rule tests."""
    from cudnn.norm.batch_invariant import class_for
    from cudnn.norm.batch_invariant._heuristic import PART_TABLE, choose, reachable
    from cudnn.norm.batch_invariant._spec import QuantEpilogue

    quant = {
        "tensor": QuantEpilogue("tensor", "e4m3", "mul_rcp", "fp32"),
        "nvfp4": QuantEpilogue("nvfp4", "e2m1", "gs", "fp32"),
        "nvfp4_b32": QuantEpilogue("nvfp4_b32", "e2m1", "gs", "fp32"),
        "mx": QuantEpilogue("mx", "e4m3", "", "fp32"),
        "fp8_1x128": QuantEpilogue("fp8_1x128", "e4m3", "", "bf16"),
    }[recipe]
    part = PART_TABLE["sm_100"]
    for hidden in (1024, 2048, 4096, 7168, 8192, 32768):
        cls = class_for(hidden, "bf16", residual, quant)
        placements = reachable(cls, part, part.sm_count)
        rows = [*range(1, 2048), *range(2048, 2**17, 13)]
        assert {choose(cls, r, part, part.sm_count) for r in rows} <= placements, cls.name


def test_blocks_of_128_stay_in_one_warp():
    """Every placement of the 1x128 FP8 classes holds each block's granules at one slot of consecutive lanes, aligned to
    the block, of one warp of one CTA: the kernel takes a block's maximum as a butterfly over ``128 / V`` lanes, which
    reads another block's lanes otherwise. Rows of fewer than 32 lanes share warps (host only)."""
    import numpy as np

    from cudnn.norm.batch_invariant import class_for
    from cudnn.norm.batch_invariant._knobs import knob_space
    from cudnn.norm.batch_invariant._spec import QuantEpilogue

    quant = QuantEpilogue("fp8_1x128", "e4m3", "", "fp32")
    for in_dtype in ("bf16", "fp32"):
        for hidden in (128, 384, 1024, 4096, 7168, 65536, 131072):
            cls = class_for(hidden, in_dtype, quant=quant)
            per_block = 128 // cls.vector
            g = np.arange(cls.granules)
            lane, j = g % cls.lanes, g // cls.lanes
            for knobs in knob_space(cls):
                cta_lanes = cls.lanes // knobs.cluster
                t, i = (lane % cta_lanes) % knobs.threads_per_row, (lane % cta_lanes) // knobs.threads_per_row
                for row in range(min(2, knobs.rows_per_cta)):
                    thread = row * knobs.threads_per_row + t
                    where = np.stack([lane // cta_lanes, thread // 32, i, j], axis=1).reshape(-1, per_block, 4)
                    warp_lane = (thread % 32).reshape(-1, per_block)
                    assert (where == where[:, :1]).all(), f"{cls.name} {knobs}: a block spans CTAs, warps or slots"
                    assert (warp_lane == warp_lane[:, :1] + np.arange(per_block)).all() and (warp_lane[:, 0] % per_block == 0).all(), f"{cls.name} {knobs}"


def _driver_error(status: str) -> RuntimeError:
    """The error the DSL's occupancy query raises when the driver returns ``status``."""
    from cuda.bindings import driver
    from cutlass.utils import HardwareInfo

    try:
        object.__new__(HardwareInfo)._checkCudaErrors((getattr(driver.CUresult, status),))
    except RuntimeError as exc:
        return exc
    raise AssertionError(f"{status} raised nothing")


@pytest.fixture
def cluster_driver(monkeypatch):
    """``install(answer)`` makes the driver's cluster-occupancy query return ``answer(size)``, or raise what it raises."""
    import cutlass.utils

    from cudnn.norm.batch_invariant import _schedule

    def install(answer):
        class Driver:
            def __init__(self, device_id):
                pass

            def get_max_active_clusters(self, size):
                return answer(size)

        monkeypatch.setattr(cutlass.utils, "HardwareInfo", Driver)
        _schedule._active_clusters.cache_clear()

    yield install
    _schedule._active_clusters.cache_clear()


@pytest.mark.parametrize("refusal", ["no-clusters", "invalid-size"])
def test_rows_fit_the_device_cluster_limit(bi_device, cluster_driver, refusal):
    """On a device that co-schedules clusters of at most 8 CTAs, whether the driver reports no larger clusters or rejects
    their size, every row that 8 CTAs hold gets a placement of at most 8, at every row count an override can reach, and
    a row that needs more declines."""
    from cudnn.norm.batch_invariant import _schedule
    from cudnn.norm.batch_invariant._heuristic import reachable
    from cudnn.norm.batch_invariant._spec import CTA_LANES, class_for

    rejected = _driver_error("CUDA_ERROR_INVALID_CLUSTER_SIZE")

    def answer(size):
        if size <= 8:
            return 1
        if refusal == "invalid-size":
            raise rejected
        return 0

    cluster_driver(answer)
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


def test_cluster_limit_query(bi_device, cluster_driver, caplog):
    """A device with its part's SM count runs the part's largest cluster; if the driver cannot answer, the part's limit
    holds, with a warning."""
    from cudnn.norm.batch_invariant import _schedule
    from cudnn.norm.batch_invariant._spec import class_for

    cls = class_for(131072, "bf16")
    part, sm_count = _schedule.part_for(bi_device.index, cls)
    nominal = _schedule.PART_TABLE[part.family]
    if sm_count >= nominal.sm_count:
        assert part.max_cluster == nominal.max_cluster

    failed = _driver_error("CUDA_ERROR_NOT_PERMITTED")

    def fail(size):
        raise failed

    cluster_driver(fail)
    assert _schedule.part_for(bi_device.index, cls)[0] == nominal
    assert "could not query occupancy" in caplog.text


def test_a_plan_keeps_the_cluster_limit_it_was_built_with(bi_device, cluster_driver):
    """A plan launches every row count with the cluster limit its placements were compiled for, even when the device's
    answer changes after the build: here the query fails during the build and reports 8 CTAs later."""
    from determinism_utils import assert_bitwise

    failed = _driver_error("CUDA_ERROR_UNKNOWN")

    def fail(size):
        raise failed

    hidden, most = 131072, 8
    x = adversarial(most, hidden, torch.bfloat16, 81, bi_device)
    w = weight(hidden, torch.bfloat16, 82, bi_device)
    cluster_driver(fail)
    _, run = build(x, w, override=True)
    cluster_driver(lambda size: 0 if size > 8 else 1)
    for rows in (1, 2, most):
        y_ref, _ = exact(x[:rows], w)
        assert_bitwise(run(rows), {"y": y_ref}, f"{rows} rows through overrides")


def test_rows_of_one_cta_never_query_the_cluster_limit(bi_device, cluster_driver):
    """Building a graph whose rows no placement spreads over a cluster loads no occupancy module, so it waits for no
    work queued on the device."""

    def query(size):
        raise AssertionError("the cluster limit was queried")

    cluster_driver(query)
    x = adversarial(8, 8192, torch.bfloat16, 5, bi_device)
    w = weight(8192, torch.bfloat16, 6, bi_device)
    assert build(x, w)[0].selected_engine.name == "batch_invariant_rmsnorm"
