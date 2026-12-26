# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FROST linear-attention engines for Hopper (sm90): the sm90 path of FROST's GDN engine (``gdn_frost``: forward, bf16, head dim 128) on the sm90
CuTe DSL kernels in ``kernel/``, run under FROST's ``FrostLaPlan``, reusing FROST's shared plan and piece-table code (``frost/engine.py``, ``frost/common``)."""
