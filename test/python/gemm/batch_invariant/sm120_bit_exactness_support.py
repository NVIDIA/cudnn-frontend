# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained NVFP4 data, reference, and graph helpers for SM120 tests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import torch

SEED = 913
ALPHA = 0.75
UNIT_SCALE_CODE = 0x38
FINITE_TAIL_SCALE_CODE = 0x40
FP32_EXACT_INTEGER_MAX = 1 << 24
OUTPUT_NAN_SENTINEL = float("nan")
WORKSPACE_SENTINEL_F32 = torch.finfo(torch.float32).max
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
SCALE_CODES = tuple(range(0x08, 0x51))


@dataclass
class NVFP4Case:
    x: torch.Tensor
    weight: torch.Tensor
    sa: torch.Tensor
    sb: torch.Tensor
    alpha: torch.Tensor | None
    scale_pad_code: int = UNIT_SCALE_CODE

    @property
    def k(self) -> int:
        return self.x.shape[1] * 2

    def select_rows(self, rows) -> NVFP4Case:
        index = torch.tensor(list(rows), dtype=torch.long, device=self.x.device)
        return replace(self, x=self.x.index_select(0, index), sa=self.sa.index_select(0, index))

    def inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.x,
            self.weight.transpose(-1, -2),
            swizzle_scales(self.sa, self.k, self.scale_pad_code),
            swizzle_scales(self.sb, self.k, self.scale_pad_code),
        )

    def decoded(self) -> tuple[torch.Tensor, torch.Tensor]:
        return decode_operand(self.x.cpu(), self.sa.cpu()), decode_operand(self.weight.cpu(), self.sb.cpu())


@dataclass
class GraphRun:
    graph: object
    bindings: dict
    out: torch.Tensor
    workspace: torch.Tensor
    case: NVFP4Case
    dtype: torch.dtype

    def execute(self) -> torch.Tensor:
        self.graph.execute(self.bindings, self.workspace)
        return self.out


def pack_fp4(nibbles: torch.Tensor) -> torch.Tensor:
    if nibbles.shape[-1] % 2:
        raise ValueError("packed FP4 requires an even K extent")
    return (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).contiguous()


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    values = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    low = values[(packed & 0xF).long()]
    high = values[(packed >> 4).long()]
    return torch.stack((low, high), dim=-1).flatten(-2)


def decode_operand(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    values = unpack_fp4(packed).double()
    scale_values = scales.view(torch.float8_e4m3fn).double()
    return values * scale_values.repeat_interleave(16, dim=1)


def scale_groups(k: int) -> int:
    return ((k // 16 + 3) // 4) * 4


def scale_flat_bytes(rows: int, k: int) -> int:
    return ((rows + 127) // 128) * 128 * scale_groups(k)


def _scale_offsets(row, block, k: int):
    return (row % 32) * 16 + ((row % 128) // 32) * 4 + (block % 4) + (block // 4) * 512 + (row // 128) * 128 * scale_groups(k)


def scale_offset(row: int, block: int, k: int) -> int:
    return _scale_offsets(row, block, k)


def swizzle_scales(scales: torch.Tensor, k: int, pad_code: int = UNIT_SCALE_CODE) -> torch.Tensor:
    rows, blocks = scales.shape
    if blocks != k // 16:
        raise ValueError(f"scale shape {tuple(scales.shape)} does not match K={k}")
    flat = torch.full((scale_flat_bytes(rows, k),), pad_code, dtype=torch.uint8, device=scales.device)
    row_index = torch.arange(rows, dtype=torch.long, device=scales.device)[:, None]
    block_index = torch.arange(blocks, dtype=torch.long, device=scales.device)[None, :]
    offsets = _scale_offsets(row_index, block_index, k)
    flat[offsets.reshape(-1)] = scales.reshape(-1)
    return flat


def unswizzle_scales(flat: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    result = torch.empty((rows, k // 16), dtype=torch.uint8, device=flat.device)
    row_index = torch.arange(rows, dtype=torch.long, device=flat.device)[:, None]
    block_index = torch.arange(k // 16, dtype=torch.long, device=flat.device)[None, :]
    offsets = _scale_offsets(row_index, block_index, k)
    result.reshape(-1)[:] = flat[offsets.reshape(-1)]
    return result


def make_case(m: int, n: int, k: int, *, seed: int = SEED, exact: bool = False, device="cpu", alpha: float | None = ALPHA) -> NVFP4Case:
    if k % 32:
        raise ValueError(f"NVFP4 K must be divisible by 32, got {k}")
    rng = torch.Generator().manual_seed(seed)

    def operand(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        if exact:
            codes = torch.tensor((0, 2, 4), dtype=torch.uint8)
            nibbles = codes[torch.randint(0, len(codes), (rows, k), generator=rng, dtype=torch.long)]
            scales = torch.full((rows, k // 16), UNIT_SCALE_CODE, dtype=torch.uint8)
        else:
            nibbles = torch.randint(0, 16, (rows, k), generator=rng, dtype=torch.uint8)
            scale_codes = torch.tensor(SCALE_CODES, dtype=torch.uint8)
            scales = scale_codes[torch.randint(0, len(SCALE_CODES), (rows, k // 16), generator=rng, dtype=torch.long)]
        return pack_fp4(nibbles), scales

    x, sa = operand(m)
    weight, sb = operand(n)
    alpha_tensor = None if alpha is None else torch.tensor([alpha], dtype=torch.float32, device=device)
    return NVFP4Case(x.to(device), weight.to(device), sa.to(device), sb.to(device), alpha_tensor)


def append_tail(
    case: NVFP4Case,
    width: int,
    scale_code: int = UNIT_SCALE_CODE,
    *,
    scale_pad_code: int | None = None,
) -> NVFP4Case:
    if width % 32:
        raise ValueError(f"tail width must be divisible by 32, got {width}")
    if scale_pad_code is None:
        scale_pad_code = scale_code
    return replace(
        case,
        x=torch.cat((case.x, torch.zeros((case.x.shape[0], width // 2), dtype=torch.uint8, device=case.x.device)), dim=1),
        weight=torch.cat((case.weight, torch.zeros((case.weight.shape[0], width // 2), dtype=torch.uint8, device=case.weight.device)), dim=1),
        sa=torch.cat((case.sa, torch.full((case.sa.shape[0], width // 16), scale_code, dtype=torch.uint8, device=case.sa.device)), dim=1),
        sb=torch.cat((case.sb, torch.full((case.sb.shape[0], width // 16), scale_code, dtype=torch.uint8, device=case.sb.device)), dim=1),
        scale_pad_code=scale_pad_code,
    )


def chunk_count(n: int, k: int) -> int:
    from cudnn.gemm.batch_invariant._schedule import chunks_for

    return chunks_for(n, k, "nvfp4")


def build_run(case: NVFP4Case, dtype: torch.dtype = torch.bfloat16, *, lda: int | None = None) -> GraphRun:
    import cudnn

    if case.x.device.type != "cuda":
        raise ValueError("build_run requires CUDA tensors")
    m, n, k = case.x.shape[0], case.weight.shape[0], case.k
    if lda is None:
        lda = k
    if lda < k or lda % 32:
        raise ValueError(f"lda must be at least K and divisible by 32, got lda={lda}, K={k}")
    a, b, sa, sb = case.inputs()
    if lda != k:
        storage = torch.full((m, lda // 2), 0xFF, dtype=torch.uint8, device=a.device)
        storage[:, : a.shape[1]] = a
        a = storage[:, : a.shape[1]]
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    bindings = {}

    def bind(descriptor, value):
        bindings[descriptor] = value
        return descriptor

    a_desc = bind(graph.tensor(dim=(m, k), stride=(lda, 1), data_type=cudnn.data_type.FP4_E2M1), a)
    b_desc = bind(graph.tensor(dim=(k, n), stride=(1, k), data_type=cudnn.data_type.FP4_E2M1), b)
    scale_args = {
        "data_type": cudnn.data_type.FP8_E4M3,
        "reordering_type": cudnn.tensor_reordering.F8_128x4,
    }
    scale_m = ((m + 127) // 128) * 128
    scale_n = ((n + 127) // 128) * 128
    groups = scale_groups(k)
    sa_desc = bind(graph.tensor(dim=(scale_m, groups), stride=(groups, 1), **scale_args), sa)
    sb_desc = bind(graph.tensor(dim=(groups, scale_n), stride=(1, groups), **scale_args), sb)
    qa = graph.block_scale_dequantize(a_desc, sa_desc, block_size=[1, 16])
    qb = graph.block_scale_dequantize(b_desc, sb_desc, block_size=[16, 1])
    result = graph.matmul(qa, qb)
    if case.alpha is not None:
        alpha_desc = bind(graph.tensor(dim=(1,), data_type=cudnn.data_type.FLOAT), case.alpha)
        result = graph.mul(a=result, b=alpha_desc)
    result.set_output(True).set_data_type(cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF)
    out = torch.full((m, n), OUTPUT_NAN_SENTINEL, dtype=dtype, device=a.device)
    bindings[result] = out
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build()
    assert graph.selected_engine.name == "batch_invariant_gemm"
    workspace = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=a.device)
    return GraphRun(graph, bindings, out, workspace, case, dtype)


def execute_and_sync(run: GraphRun) -> torch.Tensor:
    device = run.out.device
    torch.cuda.synchronize(device)
    run.execute()
    torch.cuda.synchronize(device)
    return run.out


def assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{label}: shape or dtype differs: {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}")
    left = actual.detach().contiguous().view(torch.uint8).cpu()
    right = expected.detach().contiguous().view(torch.uint8).cpu()
    if not torch.equal(left, right):
        different = (left != right).nonzero()
        index = tuple(int(value) for value in different[0])
        raise AssertionError(f"{label}: first byte difference at {index}: {int(left[index])} vs {int(right[index])}")


def bits_digest(tensor: torch.Tensor) -> str:
    flat = tensor.detach().contiguous().view(torch.uint8).reshape(-1).cpu()
    header = repr((tuple(tensor.shape), str(tensor.dtype))).encode()
    return hashlib.sha256(header + b"|" + bytes(flat.tolist())).hexdigest()


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    left = actual.detach().cpu().double().reshape(-1)
    right = expected.detach().cpu().double().reshape(-1)
    return float(torch.linalg.vector_norm(left - right) / torch.linalg.vector_norm(right).clamp_min(1e-30))


def exact_integer_reference(case: NVFP4Case, dtype: torch.dtype) -> torch.Tensor:
    x, weight = case.decoded()
    if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(weight).all()):
        raise ValueError("exact_integer_reference requires finite decoded operands")
    if not torch.equal(x, x.round()) or not torch.equal(weight, weight.round()):
        raise ValueError("exact_integer_reference requires integer-valued decoded operands")
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("exact_integer_reference requires rank-2 operands with matching K extents")
    if x.numel() == 0 or weight.numel() == 0:
        raise ValueError("exact_integer_reference requires nonempty decoded operands")
    max_x = float(x.abs().max())
    max_weight = float(weight.abs().max())
    if max_x > FP32_EXACT_INTEGER_MAX or max_weight > FP32_EXACT_INTEGER_MAX:
        raise ValueError(f"exact_integer_reference requires decoded operand magnitudes <= {FP32_EXACT_INTEGER_MAX}, got {max_x} and {max_weight}")
    bound = int(max_x) * int(max_weight) * x.shape[1]
    if bound > FP32_EXACT_INTEGER_MAX:
        raise ValueError(f"exact_integer_reference requires max_abs_x * max_abs_weight * K <= {FP32_EXACT_INTEGER_MAX}, got {bound}")
    reference = x.to(torch.int64) @ weight.to(torch.int64).transpose(0, 1)
    reference = reference.to(torch.float32)
    if case.alpha is not None:
        reference = reference * case.alpha.cpu().to(torch.float32)
    return reference.to(dtype)


def _workspace_prefix(run: GraphRun, chunks: int) -> torch.Tensor:
    m, n = run.out.shape
    needed = chunks * m * n * 4
    if run.workspace.numel() < needed:
        raise AssertionError(f"workspace has {run.workspace.numel()} bytes, needs {needed}")
    return run.workspace[:needed].view(torch.float32)


def poison_workspace(run: GraphRun, chunks: int) -> None:
    _workspace_prefix(run, chunks).fill_(WORKSPACE_SENTINEL_F32)


def assert_workspace_written(run: GraphRun, chunks: int) -> None:
    """Reject required slots that still contain the max-finite workspace poison."""
    unwritten = int((_workspace_prefix(run, chunks) == WORKSPACE_SENTINEL_F32).sum().cpu())
    if unwritten:
        raise AssertionError(f"split workspace has {unwritten} unwritten sentinel slots")


def workspace_partials(run: GraphRun, chunks: int) -> torch.Tensor:
    m, n = run.out.shape
    return _workspace_prefix(run, chunks).view(chunks, m, n).permute(1, 2, 0)


def output_bits_16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
