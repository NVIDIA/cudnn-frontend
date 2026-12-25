# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What each dispatch stage is allowed to drag in.

These boundaries are load-bearing, not tidiness:

* The graph API must not require a framework. A caller describing a graph has
  not chosen an engine yet, so making description depend on torch would make
  the whole front end depend on it.
* Deciding whether an engine COULD serve a graph must not cost the machinery
  that would serve it. Importing the CuTe DSL measured ~1.0 s and 357 modules;
  paying that only to decline is why `closed_under` existed, and deleting that
  workaround is only safe while this holds.

Each check runs in a FRESH interpreter: once a module is imported in the test
process it stays, so an in-process assertion would pass for the wrong reason.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_HEAVY = ("torch", "jax", "jaxlib", "cutlass", "nvidia_cutlass_dsl")


def _modules(code: str) -> set:
    probe = code + "\nimport json, sys; print('@@' + json.dumps(sorted(sys.modules)))"
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    if run.returncode != 0:
        # Not skip: a probe that cannot `import cudnn` is the regression this
        # file exists to catch, and skipping would report it as "not checked".
        pytest.fail(f"probe code failed: {run.stderr.strip()[-200:]}")
    line = next(ln for ln in run.stdout.splitlines() if ln.startswith("@@"))
    return set(json.loads(line[2:]))


def _imported_by(code: str) -> set:
    """What ``code`` ADDED to a fresh interpreter.

    A delta, not an absolute set: some distributions inject packages at startup
    through a .pth file (nvidia_cutlass_dsl is one), so asking "is it in
    sys.modules" would blame us for something the interpreter did before our
    first line ran.
    """
    return _modules(code) - _modules("")


def _assert_absent(module_names: set, stage: str) -> None:
    present = sorted(m for m in _HEAVY if m in module_names)
    assert not present, f"{stage} imported {present}; it must not"


@pytest.mark.L0
def test_importing_cudnn_pulls_no_framework():
    _assert_absent(_imported_by("import cudnn"), "import cudnn")


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="the gated attention block requires torch")
def test_gated_block_declaration_and_execute_preflight_do_not_import_cache_kernel():
    """Exercise the public constructor in a fresh process, including on the real DSL floor -- the write-through declared
    separately and fused with the norm + RoPE (``fuse_prepare=True``): neither kernel module is imported at declaration or
    at the execute preflight."""
    modules = _modules("""
import torch
from cudnn.gated_attention_block import GatedAttentionBlockFwd, GatedAttentionBlockGeometry

g = GatedAttentionBlockGeometry(d_model=32, h_q=4, h_kv=1, d_head=256, rope_dim=64)
def empty(*shape):
    return torch.empty(shape, dtype=torch.bfloat16, device="cpu")
args = (empty(1, 16, 32), empty(2560, 32), empty(256), empty(256),
        empty(1, 16, 64), empty(1, 16, 64), empty(32, 1024), empty(1, 16, 32))
for page_size, fuse_prepare in ((0, False), (16, False), (16, True)):
    block = GatedAttentionBlockFwd(*args, g, paged_kv_page_size=page_size, fuse_prepare=fuse_prepare)
    cache_args = {}
    if page_size:
        cache_args = dict(k_cache=empty(1, 1, 16, 256), v_cache=empty(1, 1, 16, 256),
                          slot_mapping=torch.arange(16, dtype=torch.int32))
    try:
        block.execute(*args, workspace=None, **cache_args)
    except RuntimeError as error:
        assert "compile() before execute()" in str(error), str(error)
    else:
        raise AssertionError("an uncompiled declaration executed")
""")
    assert "cudnn.gated_attention_block.kernels.cache_write" not in modules
    assert "cudnn.gated_attention_block.kernels.qsa_prepare" not in modules
    assert "cudnn.frost.tile_dsl" not in modules


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="the gated attention block requires torch")
def test_indexer_decode_declaration_under_fuse_prepare_does_not_import_the_prepare_kernel():
    """The in-block indexer's DECODE step over the pools (``QsaSpec(index_source="indexer")`` with ``kv_source="paged"``), declared on
    CPU samples with the prepare fusion -- an explicit ``fuse_prepare=True`` and the measured default (``None``) on a part that reads it
    True -- builds the fused launch's arms record (``QsaPrepareIndexArms``) at DECLARATION.  The record's home is the DSL-free contract
    module, so neither the prepare kernel module nor the DSL is imported before the stage's ``check_support`` gates the floor (Rule 7):
    on a sub-floor DSL the constructor must raise the typed version decline, never die inside ``cudnn.frost.tile_dsl``."""
    modules = _modules("""
import torch
import cudnn.gated_attention_block.api as api
from cudnn.gated_attention_block import GatedAttentionBlockFwd, GatedAttentionBlockGeometry, QsaSpec

g = GatedAttentionBlockGeometry(d_model=512, h_q=8, h_kv=2, d_head=256, rope_dim=64, causal_bottom_right=True,
                                qsa=QsaSpec(index_source="indexer", index_band=True))
def empty(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="cpu")
page, n_pages = 16, 4
args = (empty(1, 1, 512), empty(g.n_qkvg, 512), torch.ones(256, dtype=torch.bfloat16), torch.ones(256, dtype=torch.bfloat16),
        empty(1, 1, 64), empty(1, 1, 64), empty(512, 8 * 256), empty(1, 1, 512))
samples = dict(paged_kv_page_size=page, kv_source="paged", sample_k_cache=empty(n_pages, 2, page, 256),
               sample_v_cache=empty(n_pages, 2, page, 256), sample_block_table=torch.zeros(1, n_pages, dtype=torch.int32),
               sample_index_kv_cache=empty(n_pages, page // 4, 1, 128), sample_index_state_cache=empty(2, 8, 1, 128),
               sample_index_state_block_table=torch.zeros(1, 1, dtype=torch.int32))
explicit = GatedAttentionBlockFwd(*args, g, fuse_prepare=True, **samples)
assert explicit.fuse_prepare is True and explicit._prepare is not None and explicit._prepare.decode_arms
api._device_cc_of = lambda device: (10, 7)  # the measured part's reading of the AUTO knob, on a CPU sample
auto = GatedAttentionBlockFwd(*args, g, **samples)
assert auto.fuse_prepare is True and auto.fuse_prepare_requested is None and auto._prepare is not None
""")
    assert "cudnn.gated_attention_block.kernels.qsa_prepare" not in modules
    assert "cudnn.gated_attention_block.kernels.qsa_compress" not in modules
    assert "cudnn.gated_attention_block.kernels.cache_write" not in modules
    assert "cudnn.frost.tile_dsl" not in modules


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="the gated attention block requires torch")
def test_indexer_decode_declaration_declines_old_dsl_at_check_support_not_at_construction():
    """The same declaration on a DSL below the floor (4.6.2, simulated through the buffers hook as the NVFP4 cell does): it
    CONSTRUCTS under the prepare fusion, and the fused prepare stage and the indexer stage each decline at ``check_support`` with the
    typed version error naming the floor and the installed version -- never a ``ModuleNotFoundError`` from inside the DSL at construction
    (Rule 7), and the kernel module stays unimported through both declines."""
    probe = """
import sys
from pathlib import Path
from cudnn.frost import buffers
buffers._DSL_STATE = (True, ("nvidia-cutlass-dsl", "4.6.2"))
import torch
import cudnn.gated_attention_block.api as api
from cudnn.gated_attention_block import GatedAttentionBlockFwd, GatedAttentionBlockGeometry, QsaSpec

g = GatedAttentionBlockGeometry(d_model=512, h_q=8, h_kv=2, d_head=256, rope_dim=64, causal_bottom_right=True,
                                qsa=QsaSpec(index_source="indexer", index_band=True))
def empty(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="cpu")
page, n_pages = 16, 4
args = (empty(1, 1, 512), empty(g.n_qkvg, 512), torch.ones(256, dtype=torch.bfloat16), torch.ones(256, dtype=torch.bfloat16),
        empty(1, 1, 64), empty(1, 1, 64), empty(512, 8 * 256), empty(1, 1, 512))
samples = dict(paged_kv_page_size=page, kv_source="paged", sample_k_cache=empty(n_pages, 2, page, 256),
               sample_v_cache=empty(n_pages, 2, page, 256), sample_block_table=torch.zeros(1, n_pages, dtype=torch.int32),
               sample_index_kv_cache=empty(n_pages, page // 4, 1, 128), sample_index_state_cache=empty(2, 8, 1, 128),
               sample_index_state_block_table=torch.zeros(1, 1, dtype=torch.int32))
api._device_cc_of = lambda device: (10, 7)
for kw in (dict(fuse_prepare=True), dict()):
    block = GatedAttentionBlockFwd(*args, g, **samples, **kw)
    assert block.fuse_prepare is True and block._prepare is not None, kw
    for stage in (block._prepare, block._indexer_decode):
        try:
            stage.check_support()
        except NotImplementedError as error:
            assert "4.8.0" in str(error) and "4.6.2" in str(error), (stage.name, str(error))
        else:
            raise AssertionError(f"{stage.name} accepted the unsupported DSL 4.6.2")
assert "cudnn.gated_attention_block.kernels.qsa_prepare" not in sys.modules
assert "cudnn.frost.tile_dsl" not in sys.modules
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.L0
def test_gnn_import_failure_has_optional_dependency_guidance():
    code = """
import sys
from pathlib import Path
sys.modules["torch"] = None
import cudnn
try:
    cudnn.gnn
except ImportError as error:
    # GNN does not use CuTeDSL, but this is currently the existing optional
    # dependency extra that installs Torch.
    assert "nvidia-cudnn-frontend[cutedsl]" in str(error)
else:
    raise AssertionError("cudnn.gnn unexpectedly imported without torch")
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.L0
def test_importing_cudnn_ops_pulls_no_framework():
    _assert_absent(_imported_by("import cudnn\nimport cudnn.ops"), "import cudnn.ops")


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="QSA operations require torch")
@pytest.mark.parametrize("implementation_first", [False, True])
def test_qsa_public_entries_resolve_after_package_move(implementation_first):
    """The unreleased QSA APIs have one documented prefix and no DSA/GAB shims."""
    _modules(f"""
import importlib
import inspect
import cudnn.ops

targets = {{
    "qsa_forward": "cudnn.QSA.api",
    "qsa_backward": "cudnn.QSA.api",
    "qsa_indexed_forward": "cudnn.QSA.indexed",
    "qsa_indexed_backward": "cudnn.QSA.indexed",
    "qsa_select_forward": "cudnn.QSA.selection",
    "qsa_select_decode_forward": "cudnn.QSA.selection",
    "qsa_select_decode_paged_forward": "cudnn.QSA.selection_paged",
}}
for name, module in targets.items():
    if {implementation_first!r}:
        implementation = importlib.import_module(module)
    entry = getattr(cudnn.ops, name)
    implementation = importlib.import_module(module)
    assert inspect.isfunction(entry) and entry is getattr(implementation, name), name
    assert name.endswith(("_forward", "_backward")), name
    assert getattr(cudnn.ops, name) is entry, name

assert not hasattr(cudnn.ops, "qsa_two_pass_backward")
for name in ("qsa_indexed_forward", "qsa_indexed_backward",
             "GqaSparseAttentionBackward", "gqa_sparse_attention_backward_wrapper"):
    assert not hasattr(cudnn.DSA, name), name
for module in ("cudnn.deepseek_sparse_attention.qsa_training",
               "cudnn.deepseek_sparse_attention.gqa_sparse_attention_backward",
               "cudnn.gated_attention_block.qsa_select",
               "cudnn.gated_attention_block.qsa_select_paged",
               "cudnn.QSA.two_pass"):
    assert importlib.util.find_spec(module) is None, module
""")


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="the sampling operations require torch")
def test_sampling_ops_are_public_through_cudnn_ops_only():
    """API convention 5: the batch-invariant sampling ops (the row ops and the seven draws) resolve from the
    ``cudnn.ops.sampling`` family alone, not flat in ``cudnn.ops``; their package exports the receipts and the error
    class, not a second entry point."""
    _modules("""
import cudnn.ops
import cudnn.sampling.batch_invariant as package
from cudnn.sampling.batch_invariant import api

assert "sampling" in cudnn.ops.__all__
for name in ("softmax_forward", "log_softmax_forward", "log_probs_forward", "from_probs_forward", "from_logits_forward",
             "top_k_from_probs_forward", "top_p_from_probs_forward", "min_p_from_probs_forward",
             "top_k_top_p_from_probs_forward", "top_k_top_p_from_logits_forward"):
    assert getattr(cudnn.ops.sampling, name) is getattr(api, name), name
    assert name in cudnn.ops.sampling.__all__ and name not in cudnn.ops.__all__ and not hasattr(cudnn.ops, name), name
    assert name not in package.__all__ and not hasattr(package, name), name
for name in ("softmax_fingerprint", "log_softmax_fingerprint", "log_probs_fingerprint", "fingerprint", "class_name",
             "BatchInvariantUnsupportedError"):
    assert hasattr(package, name), name
""")


@pytest.mark.L0
@pytest.mark.parametrize("module", ["cudnn.ops", "cudnn.ops.norm", "cudnn.ops.sampling", "cudnn.experimental.ops"])
def test_importing_norm_op_packages_pulls_no_framework(module):
    imported = _imported_by(f"import cudnn\nimport {module}")
    _assert_absent(imported, f"import {module}")
    assert "jax" not in imported, f"import {module} imported jax"


@pytest.mark.L0
@pytest.mark.parametrize(
    "module",
    [
        "cudnn.quantize.batch_invariant",
        "cudnn.norm.batch_invariant.engine",
        "cudnn.linear_attention.batch_invariant",
        "cudnn.linear_attention.batch_invariant.gdn",
        "cudnn.linear_attention.batch_invariant.gdn.spec",
        "cudnn.linear_attention.batch_invariant.kda",
        "cudnn.linear_attention.batch_invariant.kda.spec",
        "cudnn.sampling",
        "cudnn.sampling.batch_invariant",
        "cudnn.sampling.batch_invariant._keys",
        "cudnn.sampling.batch_invariant.classes",
        "cudnn.sampling.batch_invariant.draw_schedule",
        "cudnn.sampling.batch_invariant.draw_spec",
        "cudnn.sampling.batch_invariant.schedule",
        "cudnn.sampling.batch_invariant.spec",
        "cudnn.sampling.batch_invariant.sterm",
        "cudnn.sampling.batch_invariant.stream",
        "cudnn.sampling.batch_invariant.support_schedule",
        "cudnn.sampling.batch_invariant.support_spec",
    ],
)
def test_importing_batch_invariant_quantization_pulls_no_framework(module):
    """The batch-invariant quantizers export their torch functions lazily, so the batch-invariant RMSNorm engine, which
    reads the quantizers' layout module, imports without a tensor framework or the DSL."""
    _assert_absent(_imported_by(f"import {module}"), f"import {module}")


@pytest.mark.L0
def test_importing_nvfp4_qat_package_pulls_no_framework():
    """Import the QAT namespace without materializing torch or Triton."""
    stage = "import cudnn.sdpa.bwd.qat"
    imported = _imported_by(stage)
    _assert_absent(imported, stage)
    assert "triton" not in imported, f"{stage} imported triton; it must not"


@pytest.mark.parametrize("name", ["Nvfp4AttentionQatBackward", "AlignedHCABackward", "aligned_hca_backward_wrapper"])
def test_missing_framework_retains_triton_install_hint(name):
    """Preserve the Triton extra hint alongside named framework errors."""
    probe = f"""
import sys
from pathlib import Path
sys.modules["torch"] = None
import cudnn
try:
    getattr(cudnn, {name!r})
except ImportError as error:
    assert "torch" in str(error), str(error)
    assert "nvidia-cudnn-frontend[cutedsl,triton]" in str(error), str(error)
else:
    raise AssertionError("{name} unexpectedly imported without torch")
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.L0
def test_ops_symbol_reports_install_hint_without_torch():
    probe = """
import importlib.abc
import sys
from pathlib import Path

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError("blocked torch for import-boundary test")
        return None

sys.meta_path.insert(0, BlockTorch())
import cudnn.ops
try:
    cudnn.ops.fft_causal_conv1d
except ImportError as error:
    assert "pip install nvidia-cudnn-frontend[cutedsl]" in str(error)
else:
    raise AssertionError("lazy symbol access unexpectedly succeeded without torch")
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.L0
@pytest.mark.parametrize(
    "module,symbol",
    [
        ("cudnn.ops.norm", "layer_norm"),
        ("cudnn.experimental.ops", "rms_norm"),
    ],
)
def test_norm_symbols_report_install_hint_without_torch(module, symbol):
    probe = f"""
import importlib
import importlib.abc
import sys
from pathlib import Path

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError("blocked torch for import-boundary test")
        return None

sys.meta_path.insert(0, BlockTorch())
package = importlib.import_module({module!r})
try:
    getattr(package, {symbol!r})
except ImportError as error:
    assert "torch" in str(error), str(error)
    assert "pip install nvidia-cudnn-frontend[cutedsl]" in str(error), str(error)
else:
    raise AssertionError("lazy norm symbol unexpectedly loaded without torch")
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.L0
def test_d192_f16_kernel_compile_does_not_require_torch(tmp_path):
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("cutlass/dsl not installed")
    probe = """
import importlib.abc
import pathlib
import sys
from pathlib import Path

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError("blocked torch for import-boundary test")
        return None

sys.meta_path.insert(0, BlockTorch())
import cudnn
import cutlass
import cutlass.cute as cute
from cudnn.block_sparse_attention.csrc.utils.kernel_utils import ex2_emulation_2
from cudnn.frost.template_loader import load_template
from cudnn.sdpa.fwd.config_sm100 import TemplateParams

path = pathlib.Path(cudnn.__file__).parent / "sdpa/fwd/kernels/sm100/d192_f16_multi_q/kernel.py"
load_template(str(path), TemplateParams(dtype_qkv=3), tag="d192_f16_no_torch")

class Ex2Probe:
    @cute.jit
    def __call__(self):
        self.kernel().launch(grid=(1, 1, 1), block=(1, 1, 1))

    @cute.kernel
    def kernel(self):
        ex2_emulation_2(cutlass.Float32(0.25), cutlass.Float32(-0.5))

cute.compile(Ex2Probe(), options="--enable-tvm-ffi")
assert "torch" not in sys.modules
"""
    probe_path = tmp_path / "d192_f16_no_torch.py"
    probe_path.write_text(probe)
    run = subprocess.run([sys.executable, str(probe_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.L0
def test_describing_a_graph_pulls_no_framework():
    """Build and validate an SDPA graph through the graph API alone."""
    _assert_absent(
        _imported_by("""
import cudnn
g = cudnn.pygraph(
    io_data_type=cudnn.data_type.HALF,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
)
dim, stride = (2, 8, 256, 128), (256 * 8 * 128, 128, 8 * 128, 1)
q, k, v = [g.tensor(dim=dim, stride=stride, data_type=cudnn.data_type.HALF, name=n) for n in "qkv"]
o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
o.set_output(True).set_dim(dim).set_stride(stride).set_data_type(cudnn.data_type.HALF)
g.validate()
"""),
        "describing a graph",
    )


@pytest.mark.L0
@pytest.mark.parametrize(
    "module",
    ["cudnn.sdpa.graph_analyzer", "cudnn.conv.frost.fprop_heuristics", "cudnn.conv.frost.wgrad_heuristics", "cudnn.conv.frost.dgrad_heuristics"],
)
def test_classification_and_facts_pull_no_framework(module):
    """The manifest classifies and the analyzer describes; neither lowers."""
    _assert_absent(
        _imported_by(f"import cudnn\nfrom cudnn.engines import manifest\nimport {module}"),
        "classification + facts",
    )


@pytest.mark.L0
@pytest.mark.parametrize("op", ["fprop", "wgrad", "dgrad"])
@pytest.mark.parametrize("with_epilogue", [False, True], ids=["identity", "epilogue"])
def test_conv_analysis_and_disabled_ranking_pull_no_framework(op, with_epilogue):
    """Invoking conv graph analysis and disabled-family ranking pulls neither frameworks nor Cutlass."""
    probe = f"""
import importlib
import importlib.abc
import os
import sys

os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "0"

class BlockCutlass(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cutlass" or fullname.startswith(("cutlass.", "nvidia_cutlass_dsl.")):
            raise ImportError("blocked cutlass for import-boundary test")
        return None

sys.meta_path.insert(0, BlockCutlass())

import cudnn
from cudnn.engines import heuristics, manifest
from cudnn.engines.base import PlanConfig

def stride_5d(dim):
    _n, c, d, h, w = dim
    return (c * d * h * w, 1, h * w * c, w * c, c)

g = cudnn.pygraph(
    io_data_type=cudnn.data_type.BFLOAT16,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
)
x_shape = (1, 64, 4, 4, 4)
w_shape = (64, 64, 1, 1, 1)
op = {op!r}
with_epilogue = {with_epilogue!r}
if op == "fprop":
    x = g.tensor(dim=x_shape, stride=stride_5d(x_shape), data_type=cudnn.data_type.BFLOAT16)
    w = g.tensor(dim=w_shape, stride=stride_5d(w_shape), data_type=cudnn.data_type.BFLOAT16)
    out = g.conv_fprop(x, w, pre_padding=(0, 0, 0), post_padding=(0, 0, 0), stride=(1, 1, 1), dilation=(1, 1, 1))
    out.set_dim(x_shape).set_stride(stride_5d(x_shape))
    if with_epilogue:
        out.set_data_type(cudnn.data_type.FLOAT)
        out = g.relu(input=out)
    out.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(x_shape).set_stride(stride_5d(x_shape))
    heuristics_module = "cudnn.conv.frost.fprop_heuristics"
elif op == "wgrad":
    x = g.tensor(dim=x_shape, stride=stride_5d(x_shape), data_type=cudnn.data_type.BFLOAT16)
    dy = g.tensor(dim=x_shape, stride=stride_5d(x_shape), data_type=cudnn.data_type.BFLOAT16)
    out = g.conv_wgrad(x, dy, pre_padding=(0, 0, 0), post_padding=(0, 0, 0), stride=(1, 1, 1), dilation=(1, 1, 1))
    out.set_dim(w_shape).set_stride(stride_5d(w_shape))
    if with_epilogue:
        out.set_data_type(cudnn.data_type.FLOAT)
        out = g.relu(input=out)
    out.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(w_shape).set_stride(stride_5d(w_shape))
    heuristics_module = "cudnn.conv.frost.wgrad_heuristics"
else:
    dy = g.tensor(dim=x_shape, stride=stride_5d(x_shape), data_type=cudnn.data_type.BFLOAT16)
    w = g.tensor(dim=w_shape, stride=stride_5d(w_shape), data_type=cudnn.data_type.BFLOAT16)
    out = g.conv_dgrad(dy, w, pre_padding=(0, 0, 0), post_padding=(0, 0, 0), stride=(1, 1, 1), dilation=(1, 1, 1))
    out.set_dim(x_shape).set_stride(stride_5d(x_shape))
    if with_epilogue:
        out.set_data_type(cudnn.data_type.FLOAT)
        aux = g.tensor(dim=x_shape, stride=stride_5d(x_shape), data_type=cudnn.data_type.BFLOAT16)
        out = g.relu_backward(loss=out, input=aux)
    out.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(x_shape).set_stride(stride_5d(x_shape))
    heuristics_module = "cudnn.conv.frost.dgrad_heuristics"

assert manifest.family_for(g).offered_ids(g) == {{}}
backend = [PlanConfig(0, mode=cudnn.heur_mode.A)]
ranked = heuristics.rank(g, [], backend, [cudnn.heur_mode.A])
assert [p.engine_id for p in ranked] == [0]

analyze_facts = importlib.import_module(heuristics_module).analyze_facts
facts = analyze_facts(g)
assert facts is not None
expected_epilogue = ("relu_backward" if op == "dgrad" else "relu") if with_epilogue else "identity"
assert facts.epilogue == expected_epilogue
"""
    loaded = _imported_by(probe)
    _assert_absent(loaded, f"conv {op} analysis + disabled ranking")
    assert "cudnn.conv.frost.templates.epilogue" not in loaded


@pytest.mark.L0
@pytest.mark.parametrize("module", ["cudnn.sdpa.fwd.engines", "cudnn.sdpa.bwd.engines"])
def test_support_check_pulls_no_framework(module):
    """Capabilities and mismatch() are pure data and comparisons.

    They live in the same file as the lowering helpers, so the DSL adapter and
    torch are resolved inside the functions that need them rather than at
    module level. Regressing that would restore a ~1.0 s cost paid by every
    process that merely asks whether an engine applies.
    """
    _assert_absent(_imported_by(f"import cudnn\nimport {module}"), module)


_FWD_KERNELS = Path(__file__).resolve().parents[3] / "python" / "cudnn" / "sdpa" / "fwd" / "kernels"
_FWD_HOSTS = sorted(
    [".".join(("cudnn.sdpa.fwd.kernels",) + p.relative_to(_FWD_KERNELS).with_suffix("").parts) for p in _FWD_KERNELS.glob("sm*/*/host.py")]
    + ["cudnn.sdpa.fwd.kernels.sm100.d128_f16_multi_q.config", "cudnn.sdpa.fwd.kernels.sm100.d64_f16_quadrant.config"]
)


@pytest.mark.L0
@pytest.mark.parametrize("module", _FWD_HOSTS)
def test_kernel_host_import_pulls_no_registry_kernel_or_framework(module):
    """A kernel folder's host/config is imported by placement and the prepared path; it must not load the engine registry, the
    DSL, torch, or any kernel module."""
    loaded = _imported_by(f"import {module}")
    _assert_absent(loaded, module)
    registry = {"cudnn.sdpa.fwd.engines", "cudnn.sdpa.fwd.api_dsl", "cudnn.sdpa.fwd.heuristics"}
    kernels = {m for m in loaded if m.startswith("cudnn.sdpa.fwd.kernels.") and m.endswith(".kernel")}
    assert not (registry & loaded) and not kernels, sorted((registry & loaded) | kernels)
    arch = module.split(".")[4]
    if arch != "sm107":  # the sm107 half hosts still derive their configuration from config_sm107
        folder = module.rsplit(".", 1)[0]
        shared = {
            m
            for m in loaded
            if m == f"cudnn.sdpa.fwd.config_{arch}"
            or (m.endswith((".config", ".host")) and m.startswith("cudnn.sdpa.fwd.kernels.") and not m.startswith(folder + "."))
        }
        assert not shared, sorted(shared)


@pytest.mark.L0
def test_importing_cudnn_loads_no_decode_step():
    loaded = _imported_by("import cudnn")
    prefixes = ("cudnn.norm", "cudnn.attention_gate", "cudnn.attention_prepare", "cudnn.row_quantize")
    steps = sorted(m for m in loaded if "projection_decode" in m or "swiglu_decode" in m or m.startswith(prefixes))
    assert not steps, steps


_DECODE_DECLARATIONS = {
    "projection": """
import cudnn
from cudnn.gemm import ProjectionGeometry
k = cudnn.Fp8ProjectionDecode("cpu", ProjectionGeometry(8192, 2048))
try:
    k.compile(1)
except NotImplementedError:
    pass
""",
    "add_norm_quant": """
import cudnn
import cudnn.norm.frost.kernel.add_norm_quant_decode_config, cudnn.norm.frost.add_norm_quant_decode
cudnn.AddNormQuantDecode("cpu", 5120, 1e-6, add=True, bf16=True, quant="nvfp4", pdl=True)
try:
    cudnn.AddNormQuantDecode("cpu", 5120, 1e-6, add=True, bf16=False, quant=None)
except ValueError:
    pass
""",
    "attention_gate": """
import cudnn
cudnn.AttentionGateQuantDecode("cpu", 2048)
""",
    "attention_prepare": """
import cudnn
import cudnn.attention_prepare.frost.kernel.prepare_decode_config, cudnn.attention_prepare.frost.prepare_decode
from cudnn.attention_prepare import AttentionPrepareGeometry as G
k = cudnn.AttentionPrepareDecode("cpu", G(24, 4, 256, 64), 1e-6, positions="3d", mrope_section=(11, 11, 10), page_size=64,
                                 position_dtype="int64", slot_dtype="int64", pdl=True)
k.launch_shape_for(3)
try:
    cudnn.AttentionPrepareDecode("cpu", G(24, 4, 256, 64), 1e-6, positions="1d", page_size=48, position_dtype="int64", slot_dtype="int64")
except ValueError:
    pass
""",
    "row_quantize": """
import cudnn
import cudnn.row_quantize.frost.kernel.row_quantize_fp4_decode_config, cudnn.row_quantize.frost.row_quantize_fp4_decode
cudnn.RowQuantizeFp4Decode("cpu", 5120, pdl=True)
try:
    cudnn.RowQuantizeFp4Decode("cpu", 5120, pdl_release=True)
except ValueError:
    pass
""",
}


@pytest.mark.L0
@pytest.mark.parametrize("step", sorted(_DECODE_DECLARATIONS))
def test_decode_step_declaration_and_declines_load_no_kernel(step):
    """Declaring a decode step and running its declines must not compile or import its kernel module or the DSL."""
    loaded = _imported_by(_DECODE_DECLARATIONS[step])
    suffixes = ("fp8_projection_decode_e4m3", "add_norm_quant_decode_f16", "gate_quant_decode_f16", "prepare_decode_f16", "row_quantize_fp4_decode_f16")
    kernels = sorted(m for m in loaded if m.split(".")[0] in ("cutlass", "nvidia_cutlass_dsl") or m.endswith(suffixes))
    assert not kernels, kernels


@pytest.mark.parametrize("name", ["ops", "experimental", "wrapper", "Graph"])
def test_lazy_top_level_attribute_resolves(name):
    """Every name cudnn.__getattr__ special-cases must actually resolve.

    Regression: `experimental` was fetched with `from . import experimental`,
    the one form the comment six lines above it documents as recursive —
    _handle_fromlist calls hasattr(cudnn, "experimental"), which re-enters
    __getattr__ because the name is not in __dict__ yet. `cudnn.experimental`
    raised RecursionError, so the documented experimental namespace was
    unreachable by attribute access.
    """
    out = subprocess.run(
        [sys.executable, "-c", f"import cudnn; x = cudnn.{name}; print(type(x).__name__)"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, f"cudnn.{name} failed:\n{out.stderr[-1500:]}"


@pytest.mark.parametrize("symbol", ["causal_conv1d", "fft_causal_conv1d"])
@pytest.mark.parametrize("import_order", ["submodule_first", "sibling_first", "symbol_first"])
def test_ops_callable_exports_survive_import_order(symbol, import_order):
    """A same-named implementation module must not replace the callable API."""
    probe = f"""
import importlib
import cudnn.ops
symbol = {symbol!r}
order = {import_order!r}
if order == "symbol_first":
    first = getattr(cudnn.ops, symbol)
elif order == "sibling_first" and symbol == "causal_conv1d":
    assert callable(cudnn.ops.causal_conv1d_nwh)
module = importlib.import_module("cudnn.ops." + symbol)
export = getattr(cudnn.ops, symbol)
assert callable(export), type(export)
assert export is getattr(module, symbol)
assert getattr(cudnn.ops, symbol) is export
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_nvfp4_conversion_declines_old_dsl_before_kernel_import():
    """A DSL below the floor must produce an operation-specific decline."""
    probe = """
import importlib
import sys
from pathlib import Path
from cudnn.frost import buffers
buffers._DSL_STATE = (True, ("nvidia-cutlass-dsl", "4.6.2"))
try:
    importlib.import_module("cudnn.ops.nvfp4")
except ImportError as exc:
    assert "4.8.0" in str(exc) and "4.6.2" in str(exc), str(exc)
else:
    raise AssertionError("NVFP4 conversion accepted unsupported DSL 4.6.2")
assert "cudnn.ops._nvfp4_block_scale_kernels" not in sys.modules
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="requires torch")
def test_torch_sdpa_import_without_jax():
    modules = _modules("""
import sys
from pathlib import Path
sys.modules["jax"] = None
sys.modules["jaxlib"] = None
import torch
import cudnn
import cudnn.ops
assert callable(cudnn.sdpa_torch)
assert hasattr(torch.ops.cudnn, "sdpa_fwd")
assert hasattr(torch.ops.cudnn, "sdpa_bwd")
assert not hasattr(cudnn, "sdpa_jax")
assert not hasattr(cudnn.ops, "sdpa_jax")
for name in ("sdpa_forward_jax", "sdpa_backward_jax"):
    assert name in cudnn.ops.__all__
    assert not hasattr(cudnn, name)
    try:
        getattr(cudnn.ops, name)
    except ImportError as error:
        assert "jax" in str(error).lower(), str(error)
    else:
        raise AssertionError(f"{name} loaded without JAX")
""")
    assert "cudnn.sdpa.jax_runtime" not in modules
    assert "cudnn.sdpa.jax_api" not in modules
