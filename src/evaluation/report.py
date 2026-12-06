"""Standard reports on engine results (long table: song, label, metric, value).

objective()  per-song objective from the stored metrics (any objective: a query, no rerun)
summary()    mean of every metric per configuration
paired()     configuration - reference per song, mean and bootstrap 95% CI over songs
noise()      SD of the mean objective when a stage's seed is re-rolled (per-song seed variances)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def wide(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index=["song", "label"], columns="metric", values="value", aggfunc="first").reset_index()


def objective(w: pd.DataFrame, spec: dict) -> pd.Series:
    """Per row: weighted sum of the `sum` terms times floor + (1 - floor) x each `multiply` metric.
    A metric a song doesn't have (NaN) is left out of the sum / counts as 1 in the product; a metric no song
    has is an error (a typo, or text metrics that failed to load must not score 0 quietly)."""
    absent = [k for k in list(spec["sum"]) + list(spec.get("multiply") or {}) if len(w) and k not in w]
    if absent:
        raise KeyError(f"objective names {absent}, which no result has (a typo? metrics/text failed to load?)")
    total = sum(float(wt) * w[k].fillna(0.0) if k in w else 0.0 for k, wt in spec["sum"].items())
    for k, floor in (spec.get("multiply") or {}).items():
        if k in w:
            f = float(floor) + (1.0 - float(floor)) * w[k]
            total = total * f.fillna(1.0)
    return total


def with_objective(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    w = wide(df)
    w["objective"] = objective(w, spec)
    return w


FIRST = ["objective", "note_score", "note_score_start", "note_score_end", "note_score_pitch", "note_score_text",
         "start_bias_ms", "end_bias_ms", "duration_bias_ms", "start_mae_ms", "end_mae_ms", "pitch_err_semitones",
         "syllable_text_sim", "note_pairs", "note_missing", "note_extra", "kind_mismatch", "time_pitch_iou"]


def shown(w: pd.DataFrame, wanted) -> list[str]:
    """Metrics for a report: 'all' = every numeric column (objective and note score first), else the list."""
    cols = [c for c in w.columns if c not in ("song", "label") and pd.api.types.is_numeric_dtype(w[c])]
    if wanted != "all":
        return ["objective"] + [m for m in wanted if m in cols and m != "objective"]
    return [m for m in FIRST if m in cols] + sorted(c for c in cols if c not in FIRST)


def summary(w: pd.DataFrame, metrics: list[str]) -> str:
    """Metrics as rows, configurations as columns: mean over songs."""
    labels = list(w["label"].unique())
    means = w.groupby("label")[metrics].mean()
    n = w.groupby("label")["song"].nunique()
    lines = ["| metric | " + " | ".join(f"{lb} ({n[lb]})" for lb in labels) + " |", "|---|" + "---|" * len(labels)]
    for m in metrics:
        lines.append(f"| {m} | " + " | ".join(f"{means.loc[lb, m]:.4f}" for lb in labels) + " |")
    return "\n".join(lines)


def paired(w: pd.DataFrame, reference: str, metrics: list[str], boot: int, seed: int) -> str:
    """Metrics as rows: the reference's mean, then per configuration the paired difference
    (configuration - reference) over songs with a bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    ref = w[w["label"] == reference].set_index("song")
    others = [x for x in w["label"].unique() if x != reference]
    cur = {lb: w[w["label"] == lb].set_index("song") for lb in others}
    common = {lb: cur[lb].index.intersection(ref.index) for lb in others}
    head = ["metric", f"{reference} ({len(ref)})"] + [f"{lb} ({len(common[lb])})" for lb in others]
    lines = [f"Paired difference configuration - {reference}: mean over songs [bootstrap 95% CI]." if others
             else f"Only {reference} ran: its mean over songs.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for m in metrics:
        cells = []
        for lb in others:
            d = (cur[lb].loc[common[lb], m] - ref.loc[common[lb], m]).dropna().to_numpy()
            if d.size == 0:
                cells.append("-")
                continue
            lo, hi = np.percentile(rng.choice(d, (boot, d.size)).mean(axis=1), [2.5, 97.5])
            cells.append(f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append("| " + " | ".join([m, f"{ref[m].mean():.4f}"] + cells) + " |")
    return "\n".join(lines)


def by_group(w: pd.DataFrame, group: dict[str, str], title: str, reference: str | None, boot: int, seed: int,
             metric: str = "objective") -> str:
    """One metric per subgroup of songs (language, edition): the mean per configuration, or with a
    reference the paired difference to it with a bootstrap 95% CI. Biases often hide in subgroups."""
    rng = np.random.default_rng(seed)
    w = w.assign(_g=w["song"].map(group).fillna("?"))
    labels = list(w["label"].unique())
    others = [lb for lb in labels if lb != reference] if reference else labels
    head = [f"{reference} (mean)"] if reference else []
    lines = [f"{metric} by {title}" + (f": paired difference to {reference} [bootstrap 95% CI]" if reference and others else ""),
             "", f"| {title} | songs | " + " | ".join(head + others) + " |", "|---|---|" + "---|" * (len(head) + len(others))]
    for g, sub in sorted(w.groupby("_g"), key=lambda kv: (-kv[1]["song"].nunique(), kv[0])):
        cells = []
        if reference:
            ref = sub[sub["label"] == reference].set_index("song")[metric]
            cells.append(f"{ref.mean():.4f}")
            for lb in others:
                cur = sub[sub["label"] == lb].set_index("song")[metric]
                d = (cur - ref).dropna().to_numpy()
                if d.size == 0:
                    cells.append("-")
                    continue
                lo, hi = np.percentile(rng.choice(d, (boot, d.size)).mean(axis=1), [2.5, 97.5])
                cells.append(f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        else:
            cells += [f"{sub[sub['label'] == lb][metric].mean():.4f}" for lb in others]
        lines.append(f"| {g} | {sub['song'].nunique()} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def noise(w: pd.DataFrame, groups: dict[str, list[str]]) -> tuple[str, dict]:
    """groups: engine -> labels of its seed replicates. SD of the N-song mean = sqrt(mean per-song
    variance over seeds / N) (uses every song; the SD of the seed means is shown as a check)."""
    lines = ["| engine | songs | seeds | SD of mean | SD of seed means | songs changed | mean |", "|---|---|---|---|---|---|---|"]
    out = {}
    for engine, labels in groups.items():
        y = w[w["label"].isin(labels)].pivot_table(index="song", columns="label", values="objective").dropna()
        if y.shape[1] < 2 or y.empty:
            continue
        sd = float(np.sqrt(y.var(axis=1, ddof=1).mean() / len(y)))
        sd_means = float(y.mean(axis=0).std(ddof=1))
        changed = int((y.max(axis=1) - y.min(axis=1) > 1e-9).sum())
        out[engine] = {"sd": sd, "songs": len(y), "n": y.shape[1], "sd_seed_means": sd_means, "changed": changed}
        lines.append(f"| {engine} | {len(y)} | {y.shape[1]} | {sd:.4f} | {sd_means:.4f} | {changed}/{len(y)} | {y.values.mean():.4f} |")
    return "\n".join(lines), out
