"""New and re-downloaded songs: which ones need measuring before the reference audit (us songs --intake).

A song needs measuring when no chart of ours is stored for its chart file as it is now (a new song, or an edited
chart: another gt_sha), or when its chart or audio file is newer than the newest stored chart (a re-download with
the same chart: the store would otherwise give the old audio's results). Train songs get measured
(`us exp intake --pick-file ... --steps`, fresh: stored results are replaced); holdout and test songs are only
listed (decisions only). The list goes to results/intake/<time>.txt and results/intake/latest.txt, one name per line;
results/intake/check.txt has the protected ones too, for `us songs --refcheck` (it builds nothing of ours).

Routine:
    us songs --intake                                          labels for new songs; the list of songs to measure
    us songs --refcheck --pick-file results/intake/check.txt   every new chart against its audio (cheap, all splits)
    us exp intake --pick-file results/intake/latest.txt --steps    our chart and step values for those (GPU)
    us songs --audit --pick-file results/intake/latest.txt     the audit of those songs, every row
    us songs --label exclude "part of a name" ... --note why   by hand, all at once
"""
from __future__ import annotations

import datetime
import os


def _mtime(s) -> float:
    from evaluation import usdx
    times = [os.path.getmtime(s.txt)]
    try:
        a = usdx.read(s.txt).audio_path()
        if a and os.path.exists(a):
            times.append(os.path.getmtime(a))
    except Exception:          # an unreadable chart: its own mtime decides
        pass
    return max(times)


def find(plan: dict) -> dict:
    """{measure: [train names], protected: [holdout/test names], new_labels: n}"""
    from evaluation import labels
    from evaluation.steps_report import _table
    before = set(labels.load(labels.path_of(plan))["songs"])
    cat, doc = labels.current(plan)
    root = plan["evaluation"]["results"]
    charts = _table(root, "charts", ["song", "gt_sha", "chart", "created"])
    last: dict = {}
    if len(charts):
        charts = charts[charts.chart.notna() & (charts.chart != "")]
        last = charts.groupby(["song", "gt_sha"]).created.max().to_dict()
    out = {"measure": [], "protected": [], "protected_names": [], "new_labels": len(set(doc["songs"]) - before)}
    today = datetime.date.today().isoformat()
    for s, _ in cat.songs:
        split = doc["songs"].get(s.name, {}).get("split")
        t = last.get((s.name, s.gt_sha()))
        stale = t is None or _mtime(s) > datetime.datetime.strptime(str(t), "%Y-%m-%d %H:%M:%S").timestamp()
        if not stale:
            continue
        if split == "train":
            out["measure"].append(s.name)
        elif split in ("holdout", "test") and (t is not None or str(doc["songs"][s.name].get("since")) == today):
            out["protected"].append(f"{s.name} ({split})")   # new today or re-downloaded (most were never run)
            out["protected_names"].append(s.name)
    return out


def run(plan: dict) -> tuple[str, dict]:
    x = find(plan)
    d = os.path.join(plan["evaluation"]["results"], "intake")
    os.makedirs(d, exist_ok=True)
    stem = os.path.join(d, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    text = "".join(n + "\n" for n in x["measure"])
    for p in (stem + ".txt", os.path.join(d, "latest.txt")):
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    with open(os.path.join(d, "check.txt"), "w", encoding="utf-8") as f:   # every split: us songs --refcheck
        f.write("".join(n + "\n" for n in x["measure"] + x["protected_names"]))
    return os.path.join(d, "latest.txt"), x


def read_names(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def missing(plan: dict) -> tuple[str, list[str]]:
    """Song folders of the pool without audio (incomplete downloads): their real paths, one per line, to
    results/intake/missing.txt. Nothing is removed."""
    from evaluation.songs import _song_folders, pool_path
    from evaluation import usdx
    import yaml
    with open(plan["songs"]["catalog"], encoding="utf-8") as f:
        pool = pool_path(plan["songs"]["catalog"], (yaml.safe_load(f) or {})["pool"])
    out = []
    for folder in _song_folders(pool):
        audio = usdx.read(usdx.find_song_txt(folder)).audio_path()
        if not audio or not os.path.exists(audio):
            out.append(os.path.realpath(folder))
    out = sorted(set(out))
    d = os.path.join(plan["evaluation"]["results"], "intake")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "missing.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(p + "\n" for p in out))
    return path, out
