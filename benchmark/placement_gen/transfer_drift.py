# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which entry each part / dtype transfer borrower resolves to, and how that changed between two placement tables.

Transfers lend by study id, so replacing a lent entry with a study the transfer never timed silently drops the borrower to the default.
Keep the replaced entry in ``TRANSFER_RETAINED`` (or time the borrower and add the new study to the transfer).

Usage: transfer_drift.py [--lost-only] [base-ref]   (default origin/develop; compares the working tree's placement_table.py against
base-ref's). Exits 1 when a borrower changed; with ``--lost-only`` only when one resolves to no entry at all, the form the pre-commit
hook ``placement-transfer-drift`` runs against HEAD on a staged table: a borrower moved to another entry was put there by a transfer
edit."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import types

TABLE_PATH = "python/cudnn/sdpa/placement_table.py"


def borrowed(pt):
    """``{borrower key: Entry}`` for every class a part or dtype transfer of ``pt`` lends, resolved by ``pt``'s own lookup. A verify
    graph whose own class has no entry falls back to its prefill class at the verify phase (``_matched_entry``); such a borrower is
    keyed as its verify class with ``"prefill"`` appended."""
    out = {}
    for key in set(pt.TABLE) | set(getattr(pt, "TRANSFER_RETAINED", {})):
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


def resolve(pt, key):
    """The entry ``pt`` gives borrower ``key``. A verify-fallback borrower (``borrowed``'s key with ``"prefill"`` appended) answers
    from its own verify class first, then from its prefill class at the verify phase, as ``_matched_entry`` does."""
    if len(key) == 11 and key[10] == "prefill":
        return pt._class_entry(key[:10]) or pt._class_entry(key[:4] + ("prefill",) + key[5:10], phase="verify")
    return pt._class_entry(key)


def lost(changed, new_pt):
    """The borrowers of ``changed`` that ``new_pt`` resolves to no entry. ``borrowed`` leaves out a class with its own ``TABLE`` key,
    so a borrower that gained a direct entry reads as changed to None in ``drift`` without being lost."""
    return [c for c in changed if resolve(new_pt, c[0]) is None]


def _load(path, name):
    # The table imports cudnn only for lookups this tool never calls; a stub keeps the check free of the build and the GPU.
    sys.modules.setdefault("cudnn", types.ModuleType("cudnn"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv):
    args = argv[1:]
    lost_only = "--lost-only" in args
    args = [a for a in args if a != "--lost-only"]
    ref = args[0] if args else "origin/develop"
    root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
    base = subprocess.run(["git", "show", f"{ref}:{TABLE_PATH}"], capture_output=True, text=True, cwd=root)
    if base.returncode != 0:
        print(f"{ref} has no {TABLE_PATH}; nothing to compare")
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(base.stdout)
    try:
        head = _load(os.path.join(root, TABLE_PATH), "_placement_head")
        changed = drift(borrowed(_load(fh.name, "_placement_base")), borrowed(head))
    finally:
        os.unlink(fh.name)
    for key, was, now in changed:
        print(f"{key}: {was} -> {now}")
    gone = lost(changed, head)
    print(f"{len(changed)} borrower(s) changed against {ref}, {len(gone)} left with no entry")
    if lost_only and gone:
        print("Keep each replaced lent entry in TRANSFER_RETAINED, or time the borrower and add the new study to its transfer.")
    return 1 if (gone if lost_only else changed) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
