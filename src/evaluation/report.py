"""Standard reports on engine results (long table: song, label, metric, value).

objective()  per-song objective from the stored metrics (any objective: a query, no rerun)
summary()    mean of every metric per configuration
paired()     configuration - reference per song, mean and bootstrap 95% CI over songs
noise()      SD of the mean objective when a stage's seed is re-rolled (per-song seed variances)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def engine_key(stage) -> str:
    """Stage name plus its model, e.g. separate[htdemucs_ft]: noise is a property of the engine."""
    import os
    prm = vars(getattr(stage, "params", None) or object())
    model = next((prm[k] for k in ("separator_model", "model", "model_dir") if prm.get(k)), None)
    return f"{stage.name}[{os.path.basename(str(model).rstrip('/'))}]" if model else stage.name


def wide(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index=["song", "label"], columns="metric", values="value", aggfunc="first").reset_index()


def objective(w: pd.DataFrame, spec: dict) -> pd.Series:
    """Per row: weighted sum of the `sum` terms times floor + (1 - floor) x each `multiply` metric.
    A metric a song doesn't have (NaN) is left out of the sum / counts as 1 in the product."""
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


def summary(w: pd.DataFrame, metrics: list[str]) -> str:
    rows = w.groupby("label")[metrics].mean()
    n = w.groupby("label")["song"].nunique()
    lines = ["| config | songs | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
    for label, r in rows.iterrows():
        lines.append(f"| {label} | {n[label]} | " + " | ".join(f"{r[m]:.4f}" for m in metrics) + " |")
    return "\n".join(lines)


def paired(w: pd.DataFrame, reference: str, metrics: list[str], boot: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    ref = w[w["label"] == reference].set_index("song")
    lines = [f"Paired difference config - {reference}: mean over songs [bootstrap 95% CI].", "",
             "| config | songs | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics),
             f"| {reference} (mean) | {len(ref)} | " + " | ".join(f"{ref[m].mean():.4f}" for m in metrics) + " |"]
    for label in [x for x in w["label"].unique() if x != reference]:
        cur = w[w["label"] == label].set_index("song")
        common = cur.index.intersection(ref.index)
        cells = []
        for m in metrics:
            d = (cur.loc[common, m] - ref.loc[common, m]).dropna().to_numpy()
            if d.size == 0:
                cells.append("-")
                continue
            lo, hi = np.percentile(rng.choice(d, (boot, d.size)).mean(axis=1), [2.5, 97.5])
            cells.append(f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append(f"| {label} | {len(common)} | " + " | ".join(cells) + " |")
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
