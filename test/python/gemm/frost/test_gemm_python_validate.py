# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pygraph.validate() for GEMM-family graphs through the manifest's per-family
validator hook (issue #704): with a python engine candidate the frost_gemm
validator runs instead of the eager C++ lowering; without one, or for a graph
holding a node it does not cover, the classic lowering is unchanged. Device-free.
"""

import pytest

import cudnn
from cudnn.engines import manifest

pytestmark = pytest.mark.L0


@pytest.fixture
def frost_candidate(monkeypatch):
    """Pretend the manifest offers a python engine for every graph."""
    monkeypatch.setattr(manifest, "engines_for", lambda graph: [object()])


@pytest.fixture
def no_candidates(monkeypatch):
    """Manifest offers no python engine (frost off / family unavailable)."""
    monkeypatch.setattr(manifest, "engines_for", lambda graph: [])


def _matmul_graph(a_dim=(2, 64, 32), b_dim=(2, 32, 48), c_dim=None):
    """A minimal batched matmul pygraph; returns (graph, C)."""
    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def rm(d):
        s, out = 1, []
        for x in reversed(d):
            out.append(s)
            s *= x
        return list(reversed(out))

    a = g.tensor(name="A", dim=list(a_dim), stride=rm(a_dim))
    b = g.tensor(name="B", dim=list(b_dim), stride=rm(b_dim))
    c = g.matmul(A=a, B=b)
    c.set_output(True)
    if c_dim is not None:
        c.set_dim(list(c_dim)).set_stride(rm(c_dim))
    return g, c


@pytest.mark.cpu_only_test
def test_family_declares_validator():
    """frost_gemm and both SDPA families declare a resolvable native validator."""
    by_name = {f.name: f for f in manifest.MANIFEST}
    for name in ("frost_gemm", "frost_sdpa_fwd", "frost_sdpa_bwd"):
        assert by_name[name].validator is not None, name
        assert callable(manifest.resolve_validator(by_name[name])), name
    for name in ("gdn", "kda", "gdn2", "gdp"):  # python_only families: never eagerly lowered anyway
        assert by_name[name].validator is None


@pytest.mark.cpu_only_test
def test_valid_matmul_does_not_lower(frost_candidate):
    """With a python candidate, a GEMM graph validates natively (no C++ lowering)."""
    g, _ = _matmul_graph()
    g.validate()
    assert g._lowered_graph is None


def test_classic_path_without_candidates(no_candidates):
    """No python candidate: the classic eager C++ lowering is unchanged."""
    g, _ = _matmul_graph()
    g.validate()
    assert g._lowered_graph is not None


@pytest.mark.cpu_only_test
def test_reshape_graph_uses_python_validation(frost_candidate):
    """Reshape is now covered; validation does not construct backend operations."""
    g, c = _matmul_graph()
    g.reshape(input=c).set_dim([2, 32, 96]).set_stride([3072, 96, 1]).set_output(True)
    g.validate()
    assert g._lowered_graph is None


@pytest.mark.cpu_only_test
def test_uncovered_node_validator_declines():
    """The every-node-covered rule retains the fallback for unknown families."""
    from types import SimpleNamespace
    from cudnn._gemm_validate import validate_graph

    assert not validate_graph(SimpleNamespace(_nodes=[SimpleNamespace(node_type=object())]))


@pytest.mark.parametrize("candidate", ["frost_candidate", "no_candidates"])
@pytest.mark.parametrize("dequant", [False, True])
@pytest.mark.parametrize("epilogue", ["pointwise", "quantize", "reduction"])
def test_gemm_fusions_validation(candidate, dequant, epilogue, request):
    """GEMM fusions use Python validation whenever a candidate exists."""
    request.getfixturevalue(candidate)
    if dequant:
        g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        a = g.tensor(dim=[1, 64, 128], stride=[8192, 128, 1], data_type=cudnn.data_type.FP4_E2M1)
        sf = g.tensor(dim=[1, 64, 8], stride=[512, 8, 1], data_type=cudnn.data_type.FP8_E4M3)
        b = g.tensor(dim=[1, 128, 48], stride=[6144, 48, 1])
        a = g.block_scale_dequantize(input=a, descale=sf, block_size=[1, 16])
        c = g.matmul(A=a, B=b)
    else:
        g, c = _matmul_graph()
    y = g.relu(input=c)
    if epilogue == "quantize":
        q, sf = g.block_scale_quantize(input=y, block_size=16)
        q.set_output(True).set_data_type(cudnn.data_type.FP4_E2M1)
        sf.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3)
    elif epilogue == "reduction":
        g.reduction(input=y, mode=cudnn.reduction_mode.ADD).set_dim([1 if dequant else 2, 64, 1]).set_stride([64, 1, 1]).set_output(True)
    else:
        y.set_output(True)
    g.validate()
    assert (g._lowered_graph is None) == (candidate == "frost_candidate")


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("op, attribute, message", [("quantize", "block_size", "Block size not set"), ("reduction", "mode", "Reduction mode not set")])
def test_fusion_required_attributes(frost_candidate, op, attribute, message):
    """Skipping C++ validation still checks required operation attributes."""
    g, c = _matmul_graph(c_dim=(2, 64, 48))
    if op == "quantize":
        q, sf = g.block_scale_quantize(input=c, block_size=16)
        q.set_output(True).set_data_type(cudnn.data_type.FP4_E2M1)
        sf.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3)
    else:
        g.reduction(input=c, mode=cudnn.reduction_mode.ADD).set_dim([2, 64, 1]).set_stride([64, 1, 1]).set_output(True)
    del g._nodes[-1].params[attribute]
    with pytest.raises(ValueError, match=message):
        g.validate()
    assert g._lowered_graph is None and g._is_validated is False


def test_quantize_with_a_global_scale_is_declined():
    """The GEMM epilogue's block-scale quantize has no global scale: a ``block_scale_quantize`` that binds one is
    declined, where it would otherwise run without it."""
    from cudnn.gemm.frost.graph_analyzer import probe_gemm_plan

    def graph(global_scale):
        g, c = _matmul_graph(c_dim=(2, 64, 48))
        gs = g.tensor(name="gs", dim=[1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.FLOAT) if global_scale else None
        q, sf = g.block_scale_quantize(input=c, block_size=16, global_scale=gs)
        q.set_output(True).set_data_type(cudnn.data_type.FP4_E2M1)
        sf.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3)
        return g

    if not probe_gemm_plan(graph(False)):
        pytest.skip("cudnn.gemm.frost does not take the matmul + NVFP4 quantize graph on this device")
    assert not probe_gemm_plan(graph(True))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("candidate", ["frost_candidate", "no_candidates"])
def test_contraction_mismatch_rejected(candidate, request):
    """The native validator reports K mismatch; classic node validation keeps its error type."""
    request.getfixturevalue(candidate)
    g, _ = _matmul_graph(a_dim=(2, 64, 32), b_dim=(2, 40, 48))
    error, message = (
        (cudnn.cudnnGraphNotSupportedError, "contraction mismatch") if candidate == "frost_candidate" else (ValueError, "Inner dimensions must match")
    )
    with pytest.raises(error, match=message):
        g.validate()
    assert g._lowered_graph is None and g._is_validated is False


@pytest.mark.parametrize("candidate", ["frost_candidate", "no_candidates"])
def test_batch_broadcast_rules(candidate, request):
    """Batch extents must be equal or 1 (broadcast)."""
    request.getfixturevalue(candidate)
    g, _ = _matmul_graph(a_dim=(1, 64, 32), b_dim=(4, 32, 48))
    g.validate()  # broadcast OK
    g, _ = _matmul_graph(a_dim=(3, 64, 32), b_dim=(4, 32, 48))
    error = cudnn.cudnnGraphNotSupportedError if candidate == "frost_candidate" else ValueError
    with pytest.raises(error, match="not broadcastable"):
        g.validate()
    assert g._lowered_graph is None and g._is_validated is False


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("family_result", [True, False, None])
def test_node_error_survives_family_validation(frost_candidate, monkeypatch, family_result):
    """A family accepting, declining or being unavailable cannot erase a node error."""
    validator = None if family_result is None else lambda graph: family_result
    monkeypatch.setattr(manifest, "resolve_validator", lambda family: validator)
    g, _ = _matmul_graph(a_dim=(2, 64, 32), b_dim=(2, 40, 48))
    with pytest.raises(ValueError, match="Inner dimensions must match"):
        g.validate()
    assert g._lowered_graph is None and g._is_validated is False


@pytest.mark.cpu_only_test
def test_declared_output_dims_checked(frost_candidate):
    """A user-declared C must carry the (M, N) the operands imply."""
    g, _ = _matmul_graph(c_dim=(2, 64, 40))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="do not match"):
        g.validate()


def test_family_without_validator_lowers_classically(frost_candidate, monkeypatch):
    """A family that declares no validator (or whose module is unavailable) keeps
    the classic eager lowering even with a candidate."""
    monkeypatch.setattr(manifest, "resolve_validator", lambda family: None)
    g, _ = _matmul_graph()
    g.validate()
    assert g._lowered_graph is not None


def _transpose_graph():
    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    a = g.tensor(name="A", dim=[1, 32, 64], stride=[2048, 1, 32])
    b = g.tensor(name="B", dim=[1, 32, 48], stride=[1536, 1, 32])
    value = g.relu(input=a).set_data_type(cudnn.data_type.HALF)
    transposed = g.transpose(input=value, permutation=[0, 2, 1])
    g.matmul(A=transposed, B=b).set_output(True)
    return g, transposed


@pytest.mark.cpu_only_test
def test_frost_transpose_validates_without_backend_descriptor(frost_candidate):
    """A Python candidate does not require the backend's cuDNN 9.22 transpose op."""
    g, output = _transpose_graph()
    g.validate()
    g.build_operation_graph()
    assert output.get_data_type() == cudnn.data_type.HALF
    assert g._lowered_graph is None


def test_frost_transpose_without_candidate_keeps_classic_lowering(no_candidates):
    g, _ = _transpose_graph()
    g.validate()
    assert g._lowered_graph is not None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "permutation,message",
    [(None, "Permutation must be set"), ([0, 1], "size must match"), ([0, 2, 3], "indices must be in range"), ([0, 2, 2], "indices must be unique")],
)
def test_frost_transpose_invalid_permutation(frost_candidate, permutation, message):
    g, output = _transpose_graph()
    output.set_dim([1, 64, 32])  # retain a declared shape so the attribute validator runs
    node = next(n for n in g._nodes if n.node_type.name == "TRANSPOSE")
    node.params["permutation"] = permutation
    with pytest.raises(ValueError, match=message):
        g.validate()
    assert not g._is_validated and g._lowered_graph is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("problem", ["dtype", "shape"])
def test_frost_transpose_invalid_output(frost_candidate, problem):
    g, output = _transpose_graph()
    if problem == "dtype":
        output.set_data_type(cudnn.data_type.FLOAT)
        error, message = ValueError, "data types must match"
    else:
        output.set_dim([1, 64, 40])
        error, message = cudnn.cudnnGraphNotSupportedError, "Transpose output dims"
    with pytest.raises(error, match=message):
        g.validate()
    assert not g._is_validated
