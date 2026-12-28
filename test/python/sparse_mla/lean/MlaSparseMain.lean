-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
import BIKernels.MlaSparse
import BIKernels.MlaSparseCases
open BIK

def main : IO Unit := do
  for c in mlaSparseCases do
    let n := c.1
    IO.println s!"mlasparse {n} tiles {MlaSparse.keyTiles n} last {MlaSparse.lastLive n}"
