# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared-expert dense GEMM: numerics, the counter base / tail pair under PDL, declines and the Rule 3 check."""

import pytest
import torch

pytest.importorskip("cutlass")

from cudnn.gemm.cutedsl.dense.shared_expert import api as shared_expert_api
from cudnn.gemm.cutedsl.dense.shared_expert.api import (
    SharedExpertGemm,
    shared_expert_gemm_dglu_backward,
    shared_expert_gemm_forward,
    shared_expert_gemm_workspace_size,
)
from gemm.cutedsl.test_shared_expert_gemm_utils import (
    assert_close,
    device_supported,
    dswiglu_reference,
    make_operands,
    swiglu_reference,
)

pytestmark = pytest.mark.L0

RECIPES = ("bf16", "mxfp8")
SCHEDULERS = ("clc", "static", "counter")
#: (M, N, K): tile-aligned, and ragged in M with N and K off the tile.
SHAPES = ((1024, 512, 1024), (1000, 448, 576))
POISON = 0xA5

recipe_params = pytest.mark.parametrize("recipe", RECIPES)
shape_params = pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: "x".join(map(str, shape)))


@pytest.fixture
def require_device():
    if not device_supported():
        pytest.skip("shared expert GEMM requires SM100 or SM107")
    try:
        SharedExpertGemm().check_support()
    except NotImplementedError as error:
        pytest.skip(str(error))


def workspace_for(scheduler):
    if scheduler != "counter":
        return None
    return torch.zeros(shared_expert_gemm_workspace_size("counter"), dtype=torch.uint8, device="cuda")


def skip_unsupported(recipe, scheduler):
    if recipe == "bf16" and scheduler == "static":
        pytest.skip("the static scheduler is MXFP8 only")


@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("epilogue", ("none", "swiglu", "swiglu_h"))
@recipe_params
@shape_params
def test_forward_matches_reference(require_device, recipe, shape, epilogue, scheduler):
    skip_unsupported(recipe, scheduler)
    m, n, k = shape
    a, b, a_scales, b_scales, a_ref, b_ref = make_operands(recipe, m, n, k)
    reference = a_ref @ b_ref.t()
    gated = epilogue != "none"
    result = shared_expert_gemm_forward(
        a,
        b,
        a_scales=a_scales,
        b_scales=b_scales,
        workspace=workspace_for(scheduler),
        recipe=recipe,
        scheduler=scheduler,
        epilogue="swiglu" if gated else "none",
        store_preactivation=epilogue == "swiglu_h",
    )
    torch.cuda.synchronize()
    if gated:
        assert_close(result["c_tensor"], swiglu_reference(reference), "act")
    else:
        assert_close(result["c_tensor"], reference, "c")
    if epilogue == "swiglu_h":
        assert_close(result["preactivation_tensor"], reference, "h")


@pytest.mark.parametrize("store_act", (False, True))
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@recipe_params
@shape_params
def test_dglu_matches_reference(require_device, recipe, shape, scheduler, store_act):
    skip_unsupported(recipe, scheduler)
    m, i, h_dim = shape
    a, b, a_scales, b_scales, a_ref, b_ref = make_operands(recipe, m, i, h_dim)
    h = (torch.randn((m, 2 * i), device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))).to(torch.bfloat16)
    result = shared_expert_gemm_dglu_backward(
        a,
        b,
        h,
        a_scales=a_scales,
        b_scales=b_scales,
        workspace=workspace_for(scheduler),
        recipe=recipe,
        scheduler=scheduler,
        store_act=store_act,
    )
    torch.cuda.synchronize()
    dh, act = dswiglu_reference(a_ref @ b_ref.t(), h.float())
    assert_close(result["dh_tensor"], dh, "dh")
    if store_act:
        assert_close(result["act_tensor"], act, "act")


def device_clusters(cluster_shape_mn=(2, 1)):
    import cutlass.utils as utils

    return utils.HardwareInfo().get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1])


def expected_claims(m, n, tiler_mn, cluster_shape_mn, persistent_clusters):
    """Counter value after the launches: every tile once and one past-the-end claim per persistent cluster."""
    cta_m = tiler_mn[0] // 2 if tiler_mn[0] >= 256 else tiler_mn[0]
    tiles = -(-m // (cta_m * cluster_shape_mn[0])) * -(-n // (tiler_mn[1] * cluster_shape_mn[1]))
    return tiles + sum(min(clusters, tiles) for clusters in persistent_clusters)


def poisoned_like(tensor):
    out = torch.empty_like(tensor)
    out.view(torch.uint8).fill_(POISON)
    return out


@pytest.mark.parametrize("epilogue", ("none", "swiglu"))
@recipe_params
def test_counter_base_tail_pair_matches_plain(require_device, recipe, epilogue):
    """A base on one cluster and a PDL tail on the rest claim every tile once: the counter holds the exact claim
    count and the poisoned output ends equal to a plain launch's bytes."""
    m, n, k = 4096, 1024, 1024
    a, b, a_scales, b_scales, _, _ = make_operands(recipe, m, n, k)
    common = dict(a_scales=a_scales, b_scales=b_scales, recipe=recipe, epilogue=epilogue)
    plain = shared_expert_gemm_forward(a, b, **common)["c_tensor"].clone()
    out = poisoned_like(plain)
    workspace = torch.zeros(shared_expert_gemm_workspace_size("counter"), dtype=torch.uint8, device="cuda")
    total = device_clusters()
    assert total > 1
    kwargs = dict(c_tensor=out, workspace=workspace, scheduler="counter", **common)
    shared_expert_gemm_forward(a, b, launch_pdl_dependents_at_entry=True, max_active_clusters=1, **kwargs)
    shared_expert_gemm_forward(a, b, use_pdl=True, max_active_clusters=total - 1, **kwargs)
    torch.cuda.synchronize()
    assert int(workspace.view(torch.int32)[0]) == expected_claims(m, n, (256, 256), (2, 1), (1, total - 1))
    assert torch.equal(out.view(torch.uint8), plain.view(torch.uint8)), "the pair differs from a plain launch"


@recipe_params
def test_counter_base_tail_pair_dglu(require_device, recipe):
    m, i, h_dim = 4096, 512, 1024
    a, b, a_scales, b_scales, _, _ = make_operands(recipe, m, i, h_dim)
    h = (torch.randn((m, 2 * i), device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))).to(torch.bfloat16)
    common = dict(a_scales=a_scales, b_scales=b_scales, recipe=recipe)
    plain = shared_expert_gemm_dglu_backward(a, b, h, **common)["dh_tensor"].clone()
    out = poisoned_like(plain)
    workspace = torch.zeros(shared_expert_gemm_workspace_size("counter"), dtype=torch.uint8, device="cuda")
    total = device_clusters()
    assert total > 1
    kwargs = dict(dh_tensor=out, workspace=workspace, scheduler="counter", **common)
    shared_expert_gemm_dglu_backward(a, b, h, launch_pdl_dependents_at_entry=True, max_active_clusters=1, **kwargs)
    shared_expert_gemm_dglu_backward(a, b, h, use_pdl=True, max_active_clusters=total - 1, **kwargs)
    torch.cuda.synchronize()
    assert int(workspace.view(torch.int32)[0]) == expected_claims(m, i, (256, 256), (2, 1), (1, total - 1))
    assert torch.equal(out.view(torch.uint8), plain.view(torch.uint8)), "the pair differs from a plain launch"


@pytest.mark.parametrize("cluster_shape_mn", ((1, 2), (2, 2), (2, 1), (1, 1)))
@recipe_params
def test_counter_few_tiles_many_clusters(require_device, recipe, cluster_shape_mn):
    """Fewer tiles than clusters: the last claims of every cluster exit cleanly (counter exactly tiles + clusters)."""
    m, n, k = 256, 256, 512
    tiler_mn = (128, 128)
    a, b, a_scales, b_scales, a_ref, b_ref = make_operands(recipe, m, n, k)
    workspace = torch.zeros(shared_expert_gemm_workspace_size("counter"), dtype=torch.uint8, device="cuda")
    result = shared_expert_gemm_forward(
        a,
        b,
        a_scales=a_scales,
        b_scales=b_scales,
        workspace=workspace,
        recipe=recipe,
        scheduler="counter",
        mma_tiler_mn=tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
    )
    torch.cuda.synchronize()
    assert_close(result["c_tensor"], a_ref @ b_ref.t(), "c")
    clusters = device_clusters(cluster_shape_mn)
    assert int(workspace.view(torch.int32)[0]) == expected_claims(m, n, tiler_mn, cluster_shape_mn, (clusters,))


def test_execute_declines_mismatched_arguments(require_device):
    a, b, _, _, _, _ = make_operands("bf16", 1024, 512, 1024)
    out = torch.empty((1024, 512), dtype=torch.bfloat16, device="cuda")
    scales = torch.zeros(1, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    api = SharedExpertGemm(scheduler="counter", max_active_clusters=1)
    api.check_support()
    api.compile()
    workspace = torch.zeros(8, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="mxfp8 only"):
        api.execute(a, b, out, a_scales=scales, b_scales=scales, workspace=workspace)
    with pytest.raises(ValueError, match="exactly when store_preactivation"):
        api.execute(a, b, out, preactivation_tensor=out, workspace=workspace)
    with pytest.raises(ValueError, match="dglu direction only"):
        api.execute(a, b, out, act_tensor=out, workspace=workspace)
    with pytest.raises(ValueError, match="needs a uint8 workspace"):
        api.execute(a, b, out)
    with pytest.raises(ValueError, match="4-byte aligned"):
        api.execute(a, b, out, workspace=workspace[1:5])
    with pytest.raises(ValueError, match="4-byte aligned"):
        api.execute(a, b, out, workspace=torch.zeros(4, dtype=torch.uint8))
    clc = SharedExpertGemm()
    clc.check_support()
    clc.compile()
    with pytest.raises(ValueError, match="scheduler='counter' only"):
        clc.execute(a, b, out, workspace=workspace)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "kwargs,error",
    [
        (dict(scheduler="clc", use_pdl=True), ValueError),
        (dict(scheduler="static", recipe="mxfp8", launch_pdl_dependents_at_entry=True), ValueError),
        (dict(scheduler="static", recipe="bf16"), ValueError),
        (dict(scheduler="clc", max_active_clusters=4), ValueError),
        (dict(recipe="nvfp4"), ValueError),
        (dict(scheduler="warp"), ValueError),
        (dict(epilogue="geglu"), ValueError),
        (dict(epilogue="none", store_preactivation=True), ValueError),
    ],
)
def test_check_support_declines_configuration(kwargs, error):
    with pytest.raises(error):
        SharedExpertGemm(**kwargs).check_support()


@pytest.mark.cpu_only_test
def test_check_support_declines_without_the_sm_107a_target(monkeypatch):
    import cudnn.frost.buffers as buffers

    monkeypatch.setattr(shared_expert_api, "get_compute_capability", lambda *args: (10, 7))
    monkeypatch.setattr(SharedExpertGemm, "_cuda_is_available", staticmethod(lambda: True))
    monkeypatch.setattr(buffers, "cutedsl_requirement_error", lambda *args, **kwargs: None)
    monkeypatch.setattr(buffers, "cutedsl_arch_requirement_error", lambda cc: "SM107 requires a CuTe DSL build supporting sm_107a")
    with pytest.raises(NotImplementedError, match="sm_107a"):
        SharedExpertGemm().check_support()


def _pretend_device(monkeypatch, cc):
    import cudnn.frost.buffers as buffers

    monkeypatch.setattr(shared_expert_api, "get_compute_capability", lambda *args: cc)
    monkeypatch.setattr(SharedExpertGemm, "_cuda_is_available", staticmethod(lambda: True))
    monkeypatch.setattr(buffers, "cutedsl_arch_requirement_error", lambda cc: None)
    return buffers


@pytest.mark.cpu_only_test
def test_check_support_declines_sm107_below_the_compiler_floor(monkeypatch):
    buffers = _pretend_device(monkeypatch, (10, 7))
    monkeypatch.setattr(buffers, "cutedsl_requirement_error", lambda *args, **kwargs: None)
    monkeypatch.setattr(shared_expert_api, "_dsl_compiler_version", lambda: (13, 3))
    with pytest.raises(NotImplementedError, match=r"CUDA 13\.4"):
        SharedExpertGemm().check_support()
    monkeypatch.setattr(shared_expert_api, "_dsl_compiler_version", lambda: (13, 4))
    assert SharedExpertGemm().check_support()


@pytest.mark.cpu_only_test
def test_check_support_declines_old_dsl_before_kernel_import(monkeypatch):
    buffers = _pretend_device(monkeypatch, (10, 0))
    monkeypatch.setattr(buffers, "cutedsl_requirement_error", lambda *args, **kwargs: "requires nvidia-cutlass-dsl >= 4.8.0; found 4.6.2")

    def kernel_imported(*args):
        raise AssertionError("the kernel module was imported before the DSL check")

    monkeypatch.setattr(shared_expert_api, "_get_blackwell_kernel", kernel_imported)
    monkeypatch.setattr(shared_expert_api, "_get_rubin_kernel", kernel_imported)
    with pytest.raises(NotImplementedError, match="4.6.2"):
        SharedExpertGemm().check_support()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(mma_tiler_mn=(192, 256)),
        dict(mma_tiler_mn=(256, 48)),
        dict(recipe="mxfp8", mma_tiler_mn=(256, 32)),
        dict(cluster_shape_mn=(1, 3)),
        dict(cluster_shape_mn=(4, 8)),
        dict(recipe="mxfp8", cluster_shape_mn=(8, 1)),
        dict(mma_tiler_mn=(256, 256), cluster_shape_mn=(1, 2)),
    ],
)
def test_check_support_declines_tile_and_cluster(kwargs):
    with pytest.raises(ValueError):
        SharedExpertGemm(**kwargs).check_support()


@pytest.mark.cpu_only_test
def test_check_support_declines_cc12(monkeypatch):
    monkeypatch.setattr(shared_expert_api, "get_compute_capability", lambda *args: (12, 0))
    monkeypatch.setattr(SharedExpertGemm, "_cuda_is_available", staticmethod(lambda: True))
    with pytest.raises(RuntimeError, match=r"not cc 12\.x"):
        SharedExpertGemm().check_support()


@pytest.mark.cpu_only_test
def test_check_support_declines_sm103(monkeypatch):
    monkeypatch.setattr(shared_expert_api, "get_compute_capability", lambda *args: (10, 3))
    monkeypatch.setattr(SharedExpertGemm, "_cuda_is_available", staticmethod(lambda: True))
    with pytest.raises(NotImplementedError, match="SM103"):
        SharedExpertGemm().check_support()


#: (name, Rubin kernel, DSL target): the PTX of a kernel is compiled on the host for each.
PTX_TARGETS = (pytest.param("sm100", False, "sm_100a", id="sm100"), pytest.param("sm107", True, "sm_107a", id="sm107"))


def counter_ptx(monkeypatch, tmp_path, recipe, rubin, target, **pdl):
    """The PTX lines of a counter kernel compiled for ``target`` with no device (as the wrapper compiles it)."""
    import cutlass.cute as cute

    from cudnn.frost.buffers import cutedsl_arch_requirement_error

    if rubin and (
        cutedsl_arch_requirement_error((10, 7)) or (shared_expert_api._dsl_compiler_version() or (0, 0)) < shared_expert_api.DSL_COMPILER_FLOORS[(10, 7)]
    ):
        pytest.skip("the CuTe DSL does not provide the sm_107a target with a CUDA 13.4 compiler")
    api = SharedExpertGemm(recipe=recipe, scheduler="counter", max_active_clusters=4, **pdl)
    api._is_rubin_kernel = rubin
    api._is_supported = True
    compile_ptx = cute.compile
    dump_dir = tmp_path / "ptx"
    dump_dir.mkdir(exist_ok=True)
    for stale in dump_dir.rglob("*.ptx"):
        stale.unlink()

    def compile_keeping_ptx(*args, options="", no_cache=False, **kwargs):
        kept = " ".join(opt for opt in str(options).split() if not opt.startswith("--gpu-arch"))
        # no_cache: a DSL JIT cache hit (keyed without the dump dir) would skip compiling and dump no PTX
        return compile_ptx(*args, options=f"{kept} --gpu-arch={target} --keep-ptx --dump-dir={dump_dir}".strip(), no_cache=True, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cute, "compile", compile_keeping_ptx)
        api.compile()
    paths = sorted(dump_dir.rglob("*.ptx"))
    assert paths, f"no PTX in {dump_dir}"
    return [line.split("//")[0].strip() for path in paths for line in path.read_text().splitlines()]


def griddepcontrol_placement(ptx):
    """([(line, op)] of the griddepcontrol instructions, the lines of the TMA copies) in PTX order."""
    ops = [(i, line.split("griddepcontrol.")[1].rstrip(";")) for i, line in enumerate(ptx) if "griddepcontrol." in line]
    copies = [i for i, line in enumerate(ptx) if "cp.async.bulk.tensor" in line]
    assert copies, "no TMA copy in the PTX"
    return ops, copies


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("name, rubin, target", PTX_TARGETS)
def test_pdl_placement_in_ptx(monkeypatch, tmp_path, recipe, name, rubin, target):
    """Where the counter kernels issue griddepcontrol, read from the PTX (compile only). The base launches its dependents
    once, at entry from every warp role, before the first TMA copy, and never waits. The tail never launches and waits
    after the last TMA copy, never at entry. An outcome test cannot see a missing exit wait or a missing launch."""
    ops, _ = griddepcontrol_placement(counter_ptx(monkeypatch, tmp_path, recipe, rubin, target))
    assert ops == [], f"no pdl option, yet griddepcontrol is issued: {ops}"
    ops, copies = griddepcontrol_placement(counter_ptx(monkeypatch, tmp_path, recipe, rubin, target, launch_pdl_dependents_at_entry=True))
    assert [op for _, op in ops] == ["launch_dependents"], f"base: {ops}"
    assert ops[0][0] < copies[0], f"base: the launch is after the first TMA copy: {ops}, TMA copies on lines {copies[0]}..{copies[-1]}"
    ops, copies = griddepcontrol_placement(counter_ptx(monkeypatch, tmp_path, recipe, rubin, target, use_pdl=True))
    where = f"{ops}, TMA copies on lines {copies[0]}..{copies[-1]}"
    assert ops and {op for _, op in ops} == {"wait"}, f"tail: expected waits only: {where}"
    assert min(line for line, _ in ops) > copies[-1], f"tail: a wait before the last TMA copy: {where}"


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_counter_claim_ring_warm_refill(require_device):
    """Rule 11: the counter scheduler's claim ring refills its two slots many times per launch; every consumer thread reads
    a slot through consume_then_arrive before the claim warp may refill it. Warm launches stay byte-equal to the cold one."""
    from cudnn.gemm.cutedsl.dense.shared_expert.moe_dense_tile_claim import NUM_CLAIM_STAGES
    from warm_stress import StressCase, assert_warm_stress

    tiler_mn, cluster_shape_mn, (m, n, k) = (128, 128), (1, 1), (16384, 1024, 256)
    a, b, _, _, _, _ = make_operands("bf16", m, n, k)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    workspace = workspace_for("counter")
    clusters = device_clusters(cluster_shape_mn)

    def launch():
        workspace.zero_()
        shared_expert_gemm_forward(a, b, out, workspace=workspace, scheduler="counter", mma_tiler_mn=tiler_mn, cluster_shape_mn=cluster_shape_mn)

    launch()
    tiles = (m // tiler_mn[0]) * (n // tiler_mn[1])
    assert_warm_stress(
        StressCase(
            "shared expert claim ring",
            launch=launch,
            outputs={"c": out},
            thread_blocks=clusters,
            refills_per_launch=tiles // clusters - NUM_CLAIM_STAGES,
        )
    )


@pytest.mark.cpu_only_test
def test_workspace_size():
    assert shared_expert_gemm_workspace_size("counter") == 4
    assert shared_expert_gemm_workspace_size("clc") == shared_expert_gemm_workspace_size("static") == 0


@pytest.mark.parametrize("scheduler", ("clc", "counter"))
def test_execute_does_not_sync(require_device, scheduler):
    """Rule 3: a warm launch reads nothing back to the host."""
    a, b, _, _, _, _ = make_operands("bf16", 1024, 512, 1024)
    out = torch.empty((1024, 512), dtype=torch.bfloat16, device="cuda")
    workspace = workspace_for(scheduler)
    shared_expert_gemm_forward(a, b, out, workspace=workspace, scheduler=scheduler)
    torch.cuda.synchronize()
    if workspace is not None:
        workspace.zero_()
    torch.cuda.set_sync_debug_mode("error")
    try:
        shared_expert_gemm_forward(a, b, out, workspace=workspace, scheduler=scheduler)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
