-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/BIKernels/Export.lean (e9d1911de3dc).
/-! The operand order of the commutative nodes in the canonical S-expressions, textually as `term.sexpr` sorts them on
the Python side (`python/cudnn/quantize/batch_invariant/fp_interface/term.py`). Only `sortPair`, the definition
`QuantExport.lean` uses, is carried: the GEMM term printer of the original module and the GEMM model it prints are not
part of the sampling model. -/
namespace BIK

def sortPair (a b : String) : String × String := if compare a b == .gt then (b, a) else (a, b)

end BIK
