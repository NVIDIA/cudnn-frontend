# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the raw MoeEP export from a local, complete cutedsl_megamoe clone."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASELINE = "2ff66aa301486a6fc8f88123ab7552f78b851342"
PATCHED_TREE = "0162c6a2115efa085478d1c8d779801159565f0a"
KERNELS = (
    "BatchInvariantMegaMoE",
    "RubinTrainingFwdGluMegaMoE",
    "RubinTrainingBwdDgluMegaMoE",
    "RubinTrainingWgrad",
    "RubinTrainingCombineWgrad",
    "RubinTrainingSharedExpertFwd",
    "BlackwellTrainingFwdGluMegaMoE",
    "BlackwellTrainingBwdDgluMegaMoE",
)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Local upstream clone with a refreshed origin/main")
    parser.add_argument("destination", type=Path, help="New or empty directory for raw sources")
    parser.add_argument("--test", action="store_true", help="Run the host export regression with pytest before exporting")
    args = parser.parse_args()
    source = args.upstream.resolve()
    destination = args.destination.resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        parser.error("destination must be new or empty")
    if git(source, "rev-parse", "--is-shallow-repository") != "false":
        parser.error("complete upstream history is required")
    if BASELINE not in git(source, "rev-list", "--first-parent", "refs/remotes/origin/main").splitlines():
        parser.error(f"{BASELINE} is absent from the first-parent history of origin/main")

    # Keep the upstream checkout and its index untouched, including local changes.
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "upstream"
        git(source, "clone", "--quiet", "--shared", "--no-checkout", str(source), str(work))
        git(work, "checkout", "--quiet", "--detach", BASELINE)
        git(work, "apply", "--index", "--whitespace=error-all", str(Path(__file__).with_name("pre_export.patch").resolve()))
        if git(work, "write-tree") != PATCHED_TREE:
            raise SystemExit("Unexpected pre-export tree. Review the patch against the pinned baseline.")
        print(f"Upstream main baseline {BASELINE}\nPatched source tree {PATCHED_TREE}", flush=True)
        if args.test:
            env = dict(os.environ, CUTE_DSL_ARCH="sm_107a")
            subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_training_export.py"], cwd=work, env=env, check=True)
        subprocess.run([sys.executable, "export_src.py", "--kernels", *KERNELS, "--dst_dir", str(destination)], cwd=work, check=True)


if __name__ == "__main__":
    main()
