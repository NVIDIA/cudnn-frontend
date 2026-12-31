# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper (sm90) CuTe DSL kernel of the FROST GDN forward: the prefill (the q/k L2-norm pre-pass, the context-parallel
piece table and the state chain are FROST's: ``frost/common/l2norm.py``, ``frost/common/piece_chain.py``)."""
