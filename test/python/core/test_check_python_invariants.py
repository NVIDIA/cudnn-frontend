# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The detectors of scripts/check_python_invariants.py (the python-source-invariants pre-commit hook), on synthetic sources."""

import ast
import importlib.util
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "check_python_invariants.py"
_spec = importlib.util.spec_from_file_location("check_python_invariants", _SCRIPT)
lint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lint)

_KERNEL_FILE = "python/cudnn/gemm/frost/example.py"


def test_called_decorator_and_nested_kernel():
    tree = ast.parse("def outer():\n    @cute.kernel()\n    def missing():\n        pass\n")
    assert lint.missing_name_prefixes(tree) == ["3:outer.missing"]


def test_experimental_layer_decorator_on_a_method():
    """A kernel on the ``cute.experimental`` layer is a method of its kernel class; the prefix call is the next statement of the class body."""
    missing = "class K:\n    @cute.experimental.kernel\n    def body(self):\n        pass\n"
    assert lint.missing_name_prefixes(ast.parse(missing)) == ["3:K.body"]
    prefixed = missing + '    body.set_name_prefix("cudnn")\n'
    assert lint.missing_name_prefixes(ast.parse(prefixed)) == []


def test_prefix_must_be_cudnn_and_name_the_kernel():
    src = '@cute.kernel\ndef k():\n    pass\nother.set_name_prefix("cudnn")\n'
    assert lint.missing_name_prefixes(ast.parse(src)) == ["2:k"]
    src = '@cute.kernel\ndef k():\n    pass\nk.set_name_prefix("cutlass")\n'
    assert lint.missing_name_prefixes(ast.parse(src)) == ["2:k"]


def test_kernel_rule_applies_only_under_its_roots():
    src = "@cute.kernel\ndef k():\n    pass\n"
    assert len(lint.check_file(_KERNEL_FILE, src)) == 1
    assert lint.check_file("python/cudnn/hstu/kernel.py", src) == []


@pytest.mark.parametrize(
    "call",
    [
        "torch.cuda.get_device_properties(0)",
        "torch.cuda.get_device_capability(0)",
        "torch.cuda.get_device_properties(device=0)",
        "get_device_capability(0)",
    ],
)
def test_device0_query_is_reported(call):
    errors = lint.check_file("python/cudnn/x.py", f"p = {call}\n")
    assert len(errors) == 1 and "device 0" in errors[0]


@pytest.mark.parametrize(
    "src",
    [
        "p = torch.cuda.get_device_properties(device)\n",
        "p = torch.cuda.get_device_capability()\n",
        "p = torch.cuda.get_device_properties(0)  # allow-device-0\n",
    ],
)
def test_device0_query_allowed(src):
    assert lint.check_file("python/cudnn/x.py", src) == []


def test_main_exit_status(tmp_path, monkeypatch):
    target = tmp_path / "python" / "cudnn" / "x.py"
    target.parent.mkdir(parents=True)
    target.write_text("p = torch.cuda.get_device_properties(0)\n")
    monkeypatch.chdir(tmp_path)
    assert lint.main(["python/cudnn/x.py"]) == 1
    target.write_text("p = 1\n")
    assert lint.main(["python/cudnn/x.py"]) == 0


def test_binding_reference_import_is_reported():
    assert len(lint.check_file("python/cudnn/sdpa/x.py", "from sdpa_binding_reference import bind\n")) == 1
    assert len(lint.check_file("python/cudnn/sdpa/x.py", "import sm80_binding_reference\n")) == 1
    assert lint.check_file("python/cudnn/sdpa/x.py", "from cudnn.sdpa.fwd import prepared\n") == []


def test_inline_ptx_only_reported_in_tile_library_kernels():
    src = "from cutlass._mlir.dialects import llvm\nllvm.inline_ptx('x')\n"
    assert len(lint.check_file("python/cudnn/norm/frost/kernel/k.py", src)) == 1
    assert lint.check_file("python/cudnn/linear_attention/frost/kernel/k.py", src) == []


_BARRIER_ROLE = "def role():\n{}\n"


@pytest.mark.parametrize(
    "ops,errors",
    [
        (["arrive", "wait(b, 0)", "arrive", "wait(b, 1)", "dealloc_tmem()"], 0),
        (["arrive", "wait(b, 0)", "arrive", "arrive"], 0),
        (["arrive", "arrive", "wait(b, 0)"], 1),
        (["arrive", "wait(b, 0)", "arrive", "dealloc_tmem()"], 1),
        (["arrive", "wait(b, phase)"], 1),
    ],
)
def test_two_phase_barrier_order(ops, errors):
    lines = [f"    cute.arch.mbarrier_{'arrive(b)' if op == 'arrive' else op}" if not op.startswith("dealloc") else f"    t.{op}" for op in ops]
    tree = ast.parse(_BARRIER_ROLE.format("\n".join(lines)))
    assert len(lint.two_phase_barrier_errors(tree, "b")) == errors


def _template(drain, *, setup="x = 1\n", extra=""):
    return f"def k():\n    # @@EPILOGUE_SETUP:BEGIN@@\n    {setup}    # @@EPILOGUE_SETUP:END@@\n    # @@EPILOGUE_DRAIN:BEGIN@@\n    {drain}    # @@EPILOGUE_DRAIN:END@@\n{extra}"


def _template_set(**overrides):
    names = {name for groups in lint.EPILOGUE_GROUPS.values() for members in groups.values() for name in members}
    texts = {name: _template("y = 2\n") for name in names}
    texts.update(overrides)
    return texts


def test_epilogue_parity_accepts_identical_groups():
    assert lint.epilogue_parity_errors(_template_set()) == []


def test_epilogue_parity_reports_a_drifted_region():
    errors = lint.epilogue_parity_errors(_template_set(**{"sm100_matmul_mainloop.py": _template("y = 3\n")}))
    assert len(errors) == 1 and errors[0].startswith("sm100_matmul_mainloop.py: DRAIN")


def test_epilogue_parity_reports_an_undeclared_template():
    errors = lint.epilogue_parity_errors(_template_set(**{"sm100_new.py": _template("y = 2\n")}))
    assert len(errors) == 2 and all("undeclared ['sm100_new.py']" in e for e in errors)


def test_epilogue_parity_ignores_only_the_cluster_reduction_arm():
    clustered = "if cutlass.const_expr(cluster_k_reduce):\n        z = 0\n    y = 2\n"
    assert lint.epilogue_parity_errors(_template_set(**{"sm100_matmul.py": _template(clustered)})) == []
    assert lint.epilogue_parity_errors(_template_set(**{"sm100_moe_grouped_matmul_fwd.py": _template(clustered)})) != []


def test_packed_ldtm_needs_a_layout_guard():
    assert lint.packed_ldtm_errors("t.py", "if epi_rows_per_mma_m == 64:\n    s = SHAPE_16X32BX2\n") != []
    assert lint.packed_ldtm_errors("t.py", "if epi_packed_lanes:\n    s = SHAPE_16X32BX2\n") == []


def test_mailbox_acknowledgement_must_release():
    src = "nvvm.mbarrier_arrive(sched_empty_mbar_ptr.subview(s), relaxed={})\n"
    assert lint.mailbox_release_errors("t.py", src.format("True")) != []
    assert lint.mailbox_release_errors("t.py", src.format("False")) == []
    assert lint.mailbox_release_errors("t.py", "nvvm.mbarrier_arrive(other_ptr, relaxed=True)\n") == []


def test_mailbox_acknowledgements_keep_their_declared_count():
    ack = "nvvm.mbarrier_arrive({}.subview(s))\n"
    two = ack.format("sched_empty_mbar_ptr") * 2 + ack.format("sched_bcast_empty_mbar_ptr")
    required = {"sched_empty_mbar_ptr": 2, "sched_bcast_empty_mbar_ptr": 1}
    assert lint.mailbox_release_errors("t.py", two, required) == []
    assert lint.mailbox_release_errors("t.py", ack.format("sched_empty_mbar_ptr") + ack.format("sched_bcast_empty_mbar_ptr"), required) != []
    assert lint.mailbox_release_errors("t.py", "x = 1\n", required) != []
    assert lint.mailbox_release_errors("t.py", two + ack.format("sched_empty_mbar_ptr"), required) != []


_HOISTED = """
def _kernel():
    desc_a_roots = [Tcgen05SmemDesc.build(start_address=a[i]) for i in range(2)]
    for k in cutlass.range(n):
        d = desc_a_roots[0].advance_start_address(stage)
"""


@pytest.mark.parametrize(
    "src,errors",
    [
        (_HOISTED, 0),
        (_HOISTED.replace("desc_a_roots = [", "desc_a = ["), 1),
        ("def _kernel():\n    for k in cutlass.range(n):\n        desc_a_roots = Tcgen05SmemDesc.build(start_address=a)\n", 2),
        ("def _kernel():\n    desc_a_roots = Tcgen05SmemDesc.build(start_address=a)\n", 1),
        ("def _kernel():\n    pass\n", 1),
    ],
)
def test_descriptor_hoist(src, errors):
    assert len(lint.descriptor_hoist_errors("t.py", src)) == errors


_DENSE = """
fallback_cluster_shape_mnk = None
def _kernel(a, swizzle_w: cutlass.Int32):
    m, n = _l2_swizzle_tile(rm, rn, nm, nn, swizzle_w, identity=tile_swizzle_n == 1)
def _host():
    w = _auto_swizzle_w(m, n, k, nt)
"""


@pytest.mark.parametrize(
    "src,errors",
    [
        (_DENSE, 0),
        (_DENSE.replace("w = _auto_swizzle_w(m, n, k, nt)", "w = 8"), 1),
        (_DENSE.replace("    m, n = _l2", "    w = _auto_swizzle_w(m, n, k, nt)\n    m, n = _l2"), 1),
        (_DENSE.replace("a, swizzle_w: cutlass.Int32", "a"), 1),
        (_DENSE.replace("identity=tile_swizzle_n == 1", "identity=False"), 1),
    ],
)
def test_swizzle_width_resolved_in_host(src, errors):
    assert len(lint.swizzle_host_errors("t.py", src)) == errors


_HELPER = """
def l2_swizzle_tile(raw_m, raw_n, nt_m, nt_n, swizzle_w, identity=False):
    \"\"\"doc\"\"\"
    if cutlass.const_expr(identity):
        return raw_m, raw_n
    if swizzle_w != 1:
        t = raw_n // nt_m
    return t, raw_n
"""


def test_l2_helper_identity_first_and_divisions_behind_the_width_test():
    assert lint.l2_helper_errors("h.py", _HELPER) == []
    assert len(lint.l2_helper_errors("h.py", _HELPER.replace("if swizzle_w != 1:", "if True:"))) == 1
    assert len(lint.l2_helper_errors("h.py", _HELPER.replace("cutlass.const_expr(identity)", "identity"))) == 1


_MIXED = """
if any(_d <= 0 or (_d & (_d - 1)) != 0 for _d in cluster_shape_mnk[:2]):
    raise NotImplementedError("pow2")
if fallback_cluster_shape_mnk is not None and any((_d & (_d - 1)) != 0 for _d in fallback_cluster_shape_mnk[:2]):
    raise NotImplementedError("pow2")
_preferred_cluster_m_shift = cluster_shape_mnk[0].bit_length() - 1
def _kernel():
    n_rank = cta_rank_in_cluster >> _preferred_cluster_m_shift
"""


@pytest.mark.parametrize(
    "src,errors",
    [
        (_MIXED, 0),
        (_MIXED.replace(">> _preferred_cluster_m_shift", ">> (cluster_m.bit_length() - 1)"), 0),
        (_MIXED.replace("n_rank = cta_rank_in_cluster", "cluster_m_shift = 1\n    n_rank = cta_rank_in_cluster >> cluster_m_shift + cta_rank_in_cluster"), 1),
        (_MIXED.replace(">> _preferred_cluster_m_shift", "// cluster_m"), 1),
        (_MIXED.replace("in cluster_shape_mnk[:2]", "in shape[:2]"), 1),
    ],
)
def test_mixed_cga_host_constants(src, errors):
    assert len(lint.mixed_cga_errors("t.py", src)) == errors


_SM107 = "python/cudnn/sdpa/fwd/kernels/sm107/d128_x/kernel.py"
_STEP = "m = running_max_step_finite_sentinel(raw_max, current_max, total_max, NEG_INF, R, masked=CFG.MASK_FLAGS != MASK_NONE)\n"


@pytest.mark.parametrize(
    "src,errors",
    [
        (_STEP + "t = SmemTile(a, desc_version=DESC_VERSION)\n", 0),
        (_STEP + "t = SmemTile(a)\n", 1),
        (_STEP + "t = SmemTile(a, desc_version=1)\n", 1),
        (_STEP.replace("raw_max", "scaled_max"), 1),
        (_STEP.replace(", masked=CFG.MASK_FLAGS != MASK_NONE", ""), 1),
        ("m = row_max_for_exp2(x)\n", 0),
        ("m = 1\n", 1),
    ],
)
def test_sm107_prefill_kernel_rules(src, errors):
    assert len(lint.check_file(_SM107, src)) == errors


def test_sm107_running_max_rule_only_on_kernel_bodies():
    assert lint.check_file("python/cudnn/sdpa/fwd/kernels/sm107/d128_x/host.py", "m = 1\n") == []


def test_cutlass_symbol_choice_is_per_kernel():
    src = 'k.set_name_prefix(f"cudnn_{NAME}", remove_cutlass_symbol=True)\n'
    assert lint.check_file("python/cudnn/sdpa/fwd/x.py", src) == []


@pytest.mark.parametrize(
    "rel,src,errors",
    [
        ("python/cudnn/sdpa/fwd/kernels/sm120/f16_general/kernel.py", "@lru_cache(maxsize=None)\ndef compile():\n    pass\n", 1),
        ("python/cudnn/sdpa/fwd/kernels/sm100/x/kernel.py", "@functools.lru_cache\ndef compile_prepared():\n    pass\n", 1),
        ("python/cudnn/sdpa/fwd/kernels/sm100/x/kernel.py", "@lru_cache(maxsize=128)\ndef compile():\n    pass\n", 1),
        ("python/cudnn/sdpa/fwd/kernels/forward_metadata.py", "@lru_cache(maxsize=128)\ndef compile_metadata():\n    pass\n", 0),
        ("python/cudnn/sdpa/fwd/kernels/sm80/prepared_host.py", "@functools.lru_cache(maxsize=128)\ndef compile_thd_host():\n    pass\n", 0),
        ("python/cudnn/sdpa/fwd/kernels/forward_metadata.py", "@lru_cache\ndef compile_metadata():\n    pass\n", 0),
        ("python/cudnn/sdpa/fwd/kernels/forward_metadata.py", "@lru_cache(None)\ndef compile_metadata():\n    pass\n", 1),
        ("python/cudnn/sdpa/fwd/kernels/packed_lse.py", "@lru_cache(maxsize=None)\ndef compile_packed_lse():\n    pass\n", 1),
        ("python/cudnn/sdpa/fwd/engines.py", "@lru_cache(maxsize=None)\ndef spec():\n    pass\n", 0),
    ],
)
def test_sdpa_fwd_lru_cache_rule(rel, src, errors):
    assert len(lint.check_file(rel, src)) == errors


def test_sm90_d128_multi_q_source_invariants():
    path = Path(__file__).resolve().parents[3] / lint.SM90_D128_MULTI_Q
    src = path.read_text(encoding="utf-8")
    assert lint.check_file(lint.SM90_D128_MULTI_Q, src) == []
    for old, new in (
        ("bars.mb_tma_q_empty.arrive()", "pass"),
        ("bars.mb_o_empty[o_slot].arrive()", "pass"),
        ("bars.mb_tma_q_full.wait(q_full_phase)", "bars.mb_tma_q_full.wait(0)"),
        ("tma_store_wait(0)", "tma_store_wait(1)"),
    ):
        assert lint.check_file(lint.SM90_D128_MULTI_Q, src.replace(old, new, 1)), old
