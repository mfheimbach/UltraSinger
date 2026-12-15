"""Reference check: does a chart sit on its own audio? Before a song is used anywhere (us songs --refcheck).

Cheap on purpose: no separation and none of our pipeline. RMVPE (a vocal pitch tracker made for mixed music) runs
on the song's audio file once (one ONNX session for the whole run, the curve cached per audio file under
results/refcheck/pitch/), and the chart's pitched notes are compared with that curve:
  fit        share of voiced frames on the chart's notes within a semitone (octaves folded), at the best
             key and start shift within +-wide_s (audit.wide_fit)
  semitones  that key shift (another key = another recording or a transposed chart)
  offset     that start shift (s): how late the voice sits against the chart; #GAP + offset aligns them
  drift      the spread of the best shift over the chart's thirds, each searched within +-drift_search_s
             around the song's shift: a wrong BPM or an edit with a cut in the middle
  fit_here   the fit where the chart stands now (offset 0, own key, +-fit_here_s)
Nothing of our system is built or scored, so holdout and test songs can be checked: it decides nothing about
them but whether their reference is usable.

Verdicts (thresholds: experiments.yaml refcheck:):
  ok        fit_here >= min_fit
  offset    the chart fits at a shift (fit >= min_fit, own key, |offset| >= min_offset_s, drift <= max_drift_s,
            fit at least offset_gain above fit_here): us songs --offsets can move its #GAP
  drift     it fits in places but its thirds want different shifts: not mendable by one #GAP
  version   it fits only in another key: another recording
  unclear   it fits nowhere: another version, or the tracker cannot follow the voice in this mix (a dense mix,
            spoken or screamed parts); us songs --audit on a measured run (vocal stem) says more
Calibrate min_fit on train songs: the report lists the vocal-stem ref_fit of measured runs next to fit_here.
"""

from __future__ import annotations

import datetime
import hashlib
import os
from dataclasses import replace

import numpy as np

from evaluation import usdx

DEFAULTS = {"threshold": 0.03, "wide_s": 20.0, "fit_here_s": 0.1, "min_fit": 0.5, "min_offset_s": 0.2,
            "offset_gain": 0.1, "drift_search_s": 1.5, "max_drift_s": 0.15, "hop": 0.05}


class Tracker:
    """RMVPE on mixed audio, one ONNX session reused for every song of the run."""

    def __init__(self, device: str, threshold: float):
        from huggingface_hub import hf_hub_download

        from modules import onnx_session
        from modules.Pitcher import rmvpe
        if device == "cuda":                      # one session for the whole run: nothing to grow song by song
            os.environ[onnx_session.WORKER_ENV] = "1"
        self.rmvpe, self.threshold = rmvpe, threshold
        self.session = onnx_session.session(hf_hub_download(rmvpe.RMVPE_REPO, rmvpe.RMVPE_FILE), device)

    def curve(self, audio: str) -> tuple[np.ndarray, np.ndarray]:
        """(times s, midi or nan) on RMVPE's 10 ms grid."""
        import librosa
        y, _ = librosa.load(audio, sr=self.rmvpe.SR, mono=True)
        f0, _ = self.rmvpe._rmvpe_pass(self.session, y, self.threshold)
        midi = np.where(f0 > 0, librosa.hz_to_midi(np.maximum(f0, 1e-3)), np.nan)
        return np.arange(len(midi)) * self.rmvpe.FRAME_SECONDS, midi


def _key(audio: str, threshold: float) -> str:
    st = os.stat(audio)
    return hashlib.sha1(f"{os.path.abspath(audio)}|{st.st_size}|{st.st_mtime_ns}|{threshold}".encode()).hexdigest()[:16]


def pitch_curve(root: str, audio: str, tracker_factory, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    path = os.path.join(root, "refcheck", "pitch", _key(audio, threshold) + ".npz")
    if os.path.isfile(path):
        z = np.load(path)
        return z["t"], z["m"]
    t, m = tracker_factory().curve(audio)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, t=t.astype(np.float32), m=m.astype(np.float32))
    return t, m


def judge(ref: usdx.Song, t: np.ndarray, m: np.ndarray, p: dict) -> dict:
    """The check of one chart against a pitch curve (see the module doc)."""
    from evaluation.audit import wide_fit
    w = usdx.played_window(ref)
    if w is not None:
        ref = usdx.crop(ref, w)
    pitched = [n for n in ref.notes if n.pitched]
    out = {"notes": len(pitched), "fit": None, "semitones": None, "offset_s": None, "fit_here": None,
           "drift_s": None, "thirds": [], "verdict": "unclear"}
    if len(pitched) < 12:
        out["verdict"] = "unclear: too few pitched notes"
        return out
    fit, semis, off = wide_fit(ref, t, m, float(p["wide_s"]), float(p["hop"]))
    here, here_semis, _ = wide_fit(ref, t, m, float(p["fit_here_s"]), float(p["hop"]))
    out.update(fit=None if fit != fit else round(fit, 3), semitones=semis, offset_s=round(off, 3),
               fit_here=None if here != here else round(here, 3))
    if fit != fit:
        out["verdict"] = "unclear: no voice tracked"
        return out
    k = len(pitched) // 3
    for part in (pitched[:k], pitched[k:2 * k], pitched[2 * k:]):
        moved = usdx.Song(ref.path, dict(ref.headers), [replace(n, start=n.start + off, end=n.end + off) for n in part])
        f3, _, o3 = wide_fit(moved, t, m, float(p["drift_search_s"]), float(p["hop"]))
        out["thirds"].append((None if f3 != f3 else round(f3, 3), round(off + o3, 3)))
    good = [o for f3, o in out["thirds"] if f3 is not None and f3 >= p["min_fit"]]
    out["drift_s"] = round(max(good) - min(good), 3) if len(good) >= 2 else None
    if fit >= p["min_fit"] and semis != 0 and not (here == here and here >= p["min_fit"] and here_semis == 0):
        out["verdict"] = "version"
    elif out["drift_s"] is not None and out["drift_s"] > p["max_drift_s"]:
        out["verdict"] = "drift"                  # even where it fits in part: one #GAP does not align it
    elif fit >= p["min_fit"] and abs(off) >= p["min_offset_s"] and fit - (here if here == here else 0.0) >= p["offset_gain"]:
        out["verdict"] = "offset"                 # it fits clearly better shifted
    elif here == here and here >= p["min_fit"] and here_semis == 0:
        out["verdict"] = "ok"
    elif fit >= p["min_fit"] and abs(off) >= p["min_offset_s"]:
        out["verdict"] = "offset"
    elif fit >= p["min_fit"]:
        out["verdict"] = "ok"                     # fits within min_offset_s of where it stands
    return out


def run(plan: dict, device: str, only: list[str] | None = None, splits: tuple = ("train", "holdout", "test", "hard")) -> tuple[str, list[dict]]:
    """Check every song of these splits (or the named ones); write results/refcheck/<time>.md and .csv."""
    import pandas as pd

    from evaluation import labels
    from evaluation.steps_report import _table
    p = {**DEFAULTS, **(plan.get("refcheck") or {})}
    root = plan["evaluation"]["results"]
    cat, doc = labels.current(plan)
    songs = [s for s, _ in cat.songs + cat.hard + cat.excluded]
    if only is not None:
        songs = [s for s in songs if s.name in set(only)]
    else:
        songs = [s for s in songs if doc["songs"].get(s.name, {}).get("split") in splits]
    steps = _table(root, "steps", ["song", "gt_sha", "metric", "value"])
    stem_fit = (steps[steps.metric == "ref_fit"].groupby(["song", "gt_sha"]).value.median().to_dict()
                if len(steps) else {})
    tracker: list = []
    factory = lambda: tracker[0] if tracker else (tracker.append(Tracker(device, float(p["threshold"]))) or tracker[0])  # noqa: E731
    rows = []
    for i, s in enumerate(sorted(songs, key=lambda x: x.name)):
        split = doc["songs"].get(s.name, {}).get("split", "?")
        r = {"song": s.name, "split": split}
        try:
            ref = usdx.read(s.txt)
            audio = ref.audio_path()
            if not audio or not os.path.isfile(audio):
                r.update(verdict="unclear: no audio")
            else:
                t, m = pitch_curve(root, audio, factory, float(p["threshold"]))
                r.update(judge(ref, t, m, p))
        except Exception as e:                   # one broken song must not stop the check of the others
            r.update(verdict=f"unclear: {type(e).__name__}: {e}"[:160])
        r["stem_fit"] = stem_fit.get((s.name, s.gt_sha()))
        rows.append(r)
        if (i + 1) % 25 == 0:
            print(f"  refcheck {i + 1}/{len(songs)}", flush=True)
    stem = os.path.join(root, "refcheck", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    pd.DataFrame(rows).to_csv(stem + ".csv", index=False)
    _write(stem + ".md", rows, p)
    return stem + ".md", rows


def _write(path: str, rows: list[dict], p: dict) -> None:
    from collections import Counter
    by = Counter(r["verdict"].split(":")[0] for r in rows)
    f = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
    out = [f"# Reference check ({len(rows)} songs)", "",
           "RMVPE on each song's audio file (no separation), against the chart's notes. " +
           ", ".join(f"{k}: {n}" for k, n in by.most_common()) + ".", "",
           f"Thresholds: min_fit {p['min_fit']}, min_offset_s {p['min_offset_s']}, max_drift_s {p['max_drift_s']}.", "",
           "## Not ok", "",
           "| song | split | verdict | fit here | best fit | semitones | offset s | drift s | thirds (fit, shift s) | stem ref_fit |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["verdict"] == "ok", r["verdict"], r["song"])):
        if r["verdict"] == "ok":
            continue
        thirds = " ".join(f"({f(a)}, {b:+.2f})" for a, b in r.get("thirds") or [])
        out.append(f"| {r['song']} | {r['split']} | {r['verdict']} | {f(r.get('fit_here'))} | {f(r.get('fit'))} | "
                   f"{'' if r.get('semitones') is None else r['semitones']} | "
                   f"{'' if r.get('offset_s') is None else format(r['offset_s'], '+.2f')} | {f(r.get('drift_s'))} | "
                   f"{thirds} | {f(r.get('stem_fit'))} |")
    cal = [(r["fit_here"], r["stem_fit"]) for r in rows if r.get("fit_here") is not None and r.get("stem_fit") is not None]
    if cal:
        a, b = np.array(cal).T
        out += ["", "## Calibration against the vocal stem (songs with measured runs)", "",
                f"{len(cal)} songs: fit here on the mix vs ref_fit on our vocal stem, Spearman "
                f"{float(pd_rank(a).corr(pd_rank(b))):+.2f}; median {np.median(a):.2f} vs {np.median(b):.2f}.", "",
                "| stem ref_fit | songs | fit here on the mix: 10th / 50th / 90th percentile |", "|---|---|---|"]
        for lo, hi in ((0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.01)):
            sel = a[(b >= lo) & (b < hi)]
            if sel.size:
                q = np.percentile(sel, [10, 50, 90])
                out.append(f"| {lo:.2f}–{min(hi, 1):.2f} | {sel.size} | {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


def pd_rank(x):
    import pandas as pd
    return pd.Series(x).rank()
