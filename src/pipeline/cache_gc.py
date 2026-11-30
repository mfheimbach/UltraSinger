"""Clean a stage cache (`us cache`): remove entries not written or used since a cut-off.

Cache files are only ever written (a hit doesn't touch them), so "old" means: produced by code or
settings that no current run asked for since the cut-off. Separation folders (separation_*) are kept
by default: they are content-addressed, expensive to recompute and reused across settings.
"""

from __future__ import annotations

import os
import time


def stale_files(cache_dir: str, cutoff: float, keep_prefixes: tuple[str, ...]) -> list[str]:
    out = []
    for root, dirs, files in os.walk(cache_dir):
        dirs[:] = [d for d in dirs if not d.startswith(keep_prefixes)]
        for f in files:
            p = os.path.join(root, f)
            if os.path.getmtime(p) < cutoff:
                out.append(p)
    return out


def clean(cache_dir: str, older_than_hours: float, keep: tuple[str, ...], delete: bool) -> tuple[int, float]:
    """Stale files (count, GB); removed (with emptied folders) when delete."""
    files = stale_files(cache_dir, time.time() - older_than_hours * 3600, keep)
    size = sum(os.path.getsize(p) for p in files)
    if delete:
        for p in files:
            os.remove(p)
        for root, _dirs, _files in os.walk(cache_dir, topdown=False):   # drop emptied folders
            if root != cache_dir and not os.listdir(root):
                os.rmdir(root)
    return len(files), size / 1e9
