# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which entry each part / dtype transfer borrower resolves to, and how that changed between two placement tables.

Transfers lend by study id, so replacing a lent entry with a study the transfer never timed silently drops the borrower to the default.
Keep the replaced entry in ``TRANSFER_RETAINED`` (or time the borrower and add the new study to the transfer).

Usage: transfer_drift.py [base-ref]   (default origin/develop; compares the working tree's placement_table.py against base-ref's)"""

import importlib.util
import os
import subprocess
import sys
import tempfile

TABLE_PATH = "python/cudnn/sdpa/placement_table.py"


def borrowed(pt):
    """``{borrower key: Entry}`` for every class a part or dtype transfer of ``pt`` lends, resolved by ``pt``'s own lookup. A verify
    graph whose own class has no entry falls back to its prefill class at the verify phase (``_matched_entry``); such a borrower is
    keyed as its verify class with ``"prefill"`` appended."""
    out = {}
    for key in set(pt.TABLE) | set(pt.TRANSFER_RETAINED):
        twins = [key[:1] + (part,) + key[2:] for part, (base, _) in pt.PART_TRANSFERS.items() if base == key[1]]
        twins += [t[:2] + (dtype,) + t[3:] for t in [key] + twins for (row, dtype), (src, _) in pt.DTYPE_TRANSFERS.items() if (row, src) == (t[0], t[2])]
        for twin in twins:
            if twin in pt.TABLE:
                continue
            entry = pt._class_entry(twin)
            if entry is not None:
                out[twin] = entry
            verify = twin[:4] + ("verify",) + twin[5:]
            if twin[4] == "prefill" and pt._class_entry(verify) is None:
                entry = pt._class_entry(twin, phase="verify")
                if entry is not None:
                    out[verify + ("prefill",)] = entry
    return out


def drift(old, new):
    """``[(borrower key, old Entry, new Entry or None)]`` where a borrower ``old`` lent to now resolves differently in ``new``."""
    return sorted(((k, e, new.get(k)) for k, e in old.items() if new.get(k) != e), key=str)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv):
    ref = argv[1] if len(argv) > 1 else "origin/develop"
    root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(subprocess.check_output(["git", "show", f"{ref}:{TABLE_PATH}"], text=True, cwd=root))
    try:
        changed = drift(borrowed(_load(fh.name, "_placement_base")), borrowed(_load(os.path.join(root, TABLE_PATH), "_placement_head")))
    finally:
        os.unlink(fh.name)
    for key, was, now in changed:
        print(f"{key}: {was} -> {now}")
    print(f"{len(changed)} borrower(s) changed against {ref}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
