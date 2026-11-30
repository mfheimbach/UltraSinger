"""File names and song folders."""

import os

FILENAME_REPLACEMENTS = (('?:"', ""), ("<", "("), (">", ")"), ("/\\|*", "-"))


def sanitize_filename(fname: str) -> str:
    for old, new in FILENAME_REPLACEMENTS:
        for char in old:
            fname = fname.replace(char, new)
    return fname.rstrip(" .") if fname.endswith(".") else fname   # Windows: no trailing periods


def get_unused_song_output_dir(path: str) -> str:
    """path, or "path (i)" with the first free i."""
    if not os.path.isdir(path):
        return path
    for i in range(1, 1000):
        candidate = f"{path} ({i})"
        if not os.path.isdir(candidate):
            return candidate
    raise ValueError(f"no free output folder name for {path} (tried 999)")
