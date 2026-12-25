-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/lakefile.lean (26075a1331ff).
import Lake
open Lake DSL

-- The kernel decides the generated conformance theorems by evaluating `String` equalities of several KB (a list of
-- characters: the recursion is as deep as the string); the default 8 MB thread stack overflows near 6.4 KB, and the
-- build runs `lean` with a 64 MB thread stack (an argument outside the trace: it changes no build result). The generated
-- cases keep every decided string under a few KB (the NVFP4 4over6 error chains are pinned term by term: their whole strings
-- reach 260 KB, which no thread stack the kernel's recursion could use would hold).
package bikernels where
  weakLeanArgs := #["--tstack=65536"]

@[default_target]
lean_lib BIKernels

lean_exe quantconformance where
  root := `QuantMain

lean_exe axioms where
  root := `Axioms
  supportInterpreter := true
