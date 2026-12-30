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
    graph whose own class has no entry falls back to a prefill class at the verify phase (``_matched_entry``); such a borrower is
    keyed as its verify class with that prefill class appended, for each verify class ``pt.verify_fallback_classes`` maps to it."""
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
            for verify in _verify_classes_falling_back_to(pt, twin):
                if pt._class_entry(verify) is None:
                    entry = pt._class_entry(twin, phase="verify")
                    if entry is not None:
                        out[verify + (twin,)] = entry
    return out


def _verify_classes_falling_back_to(pt, prefill):
    """The verify classes whose graphs ``pt.verify_fallback_classes`` maps to the prefill class ``prefill``."""
    fallback = getattr(pt, "verify_fallback_classes", None)  # a base table older than the mapping lends no tracked verify borrowers
    if fallback is None or not prefill[4].startswith("prefill"):
        return []
    groups = {prefill[8], "gqa_partial", "gqa"}
    candidates = {prefill[:4] + ("verify",) + prefill[5:8] + (g,) + prefill[9:] for g in groups}
    return sorted((v for v in candidates if prefill in fallback(v)), key=str)


def drift(old, new):
    """``[(borrower key, old Entry, new Entry or None)]`` where a borrower ``old`` lent to now resolves differently in ``new``."""
    return sorted(((k, e, new.get(k)) for k, e in old.items() if new.get(k) != e), key=str)


def resolve(pt, key):
    """The entry ``pt`` gives borrower ``key``. A verify-fallback borrower (``borrowed``'s verify class with its prefill class appended)
    answers from its own verify class first, then from that prefill class at the verify phase, as ``_matched_entry`` does."""
    if len(key) == 11:
        return pt._class_entry(key[:10]) or pt._class_entry(key[10], phase="verify")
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
