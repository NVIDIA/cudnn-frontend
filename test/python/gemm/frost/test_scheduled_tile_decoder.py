# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The mainloop template's scheduled-tile decoder, executed on CPU. Source-level template invariants live in
scripts/check_python_invariants.py."""

import ast
import pathlib

import pytest

import cudnn.gemm.frost
from cudnn.gemm.frost.kernel_registry import template_path

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def test_mainloop_scheduled_tile_decoder_matches_cluster_raster():
    """Execute the exact integer helper on CPU against an enumerated raster.

    This validates decoding only, not native CLC scheduling or synchronization.
    """
    from types import SimpleNamespace

    tree = ast.parse(template_path("sm100_matmul_mainloop.py").read_text())
    decoder = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_decode_scheduled_tile")
    tree = ast.parse((pathlib.Path(cudnn.gemm.frost.__file__).parent / "tile_helpers.py").read_text())
    raster = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "l2_swizzle_tile")
    decoder.decorator_list = raster.decorator_list = []
    module = compile(ast.Module(body=[raster, decoder], type_ignores=[]), "<scheduled-tile-decoder>", "exec")
    for preferred, fallback in (((1, 1), None), ((2, 2), None), ((2, 2), (1, 1)), ((4, 2), (2, 1)), ((2, 4), (1, 2))):
        for pinned in (0, 1):
            namespace = {
                "cutlass": SimpleNamespace(const_expr=bool, Int32=int, min=min),
                "cluster_shape_mnk": (*preferred, 1),
                "fallback_cluster_shape_mnk": None if fallback is None else (*fallback, 1),
                "tile_swizzle_n": pinned,
            }
            for kind, shape in (("preferred", preferred), ("fallback", fallback or preferred)):
                for axis, extent in zip(("m", "n"), shape):
                    namespace[f"_{kind}_cluster_{axis}_shift"] = extent.bit_length() - 1
            exec(module, namespace)
            namespace["_l2_swizzle_tile"] = namespace["l2_swizzle_tile"]
            for cluster_m, cluster_n in (preferred,) if fallback is None else (preferred, fallback):
                for nt_m, nt_n in ((1, 1), (3, 7), (5, 2)):
                    for width in (1, 2, 3, 8):
                        effective = 1 if pinned == 1 else width
                        order = [(m, n) for start in range(0, nt_n, effective) for m in range(nt_m) for n in range(start, min(start + effective, nt_n))]
                        for block_n in range(nt_n * cluster_n):
                            for block_m in range(nt_m * cluster_m):
                                expected = order[(block_n // cluster_n) * nt_m + block_m // cluster_m]
                                got = namespace["_decode_scheduled_tile"](block_m, block_n, nt_m * cluster_m, nt_n * cluster_n, cluster_m, cluster_n, width)
                                assert got == expected


def test_l2_swizzle_raster_is_a_bijection_and_width_one_is_the_identity():
    """Execute the integer helper on CPU over small grids."""
    from types import SimpleNamespace

    tree = ast.parse((pathlib.Path(cudnn.gemm.frost.__file__).parent / "tile_helpers.py").read_text())
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "l2_swizzle_tile")
    helper.decorator_list = []
    namespace = {"cutlass": SimpleNamespace(const_expr=bool, Int32=int, min=min)}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "<l2-swizzle>", "exec"), namespace)
    raster = namespace["l2_swizzle_tile"]
    for nt_m in (1, 3, 13):
        for nt_n in (1, 2, 7, 19):
            raw = [(m, n) for n in range(nt_n) for m in range(nt_m)]
            for width in (1, 2, 3, 8):
                mapped = [raster(m, n, nt_m, nt_n, width) for m, n in raw]
                assert sorted(mapped) == sorted(raw)
                if width == 1:
                    assert mapped == raw
            assert [raster(m, n, nt_m, nt_n, 8, identity=True) for m, n in raw] == raw
