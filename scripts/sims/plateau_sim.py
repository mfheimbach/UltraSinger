"""Simulation: is the plateau centre a better pick than the best trial, and do the shape diagnostics work?
Mimics the tuner: TPE over continuous settings, each trial scored on the same 15 songs (paired), noise like
ours. Truth is known, so every pick is judged by its true value."""
import sys

import numpy as np
import optuna
from scipy import stats

optuna.logging.set_verbosity(optuna.logging.WARNING)
S, D, REL = 15, 6, 3                 # songs, settings, relevant settings (the rest do nothing)
SD_IDIO = 0.015                      # per song and configuration (paired difference SD ~ 0.021)


def landscape(kind, rng):
    c1 = rng.uniform(0.2, 0.8, REL)
    c2 = np.clip(1 - c1 + rng.normal(0, 0.05, REL), 0.05, 0.95)          # a second peak, far away
    def bump(x, c, w, a):
        return a * np.exp(-np.sum((x[:REL] - c) ** 2) / (2 * w ** 2))
    def plateau(x, c, w, a):
        r = np.sqrt(np.sum((x[:REL] - c) ** 2))
        return a / (1 + np.exp((r - w) / 0.03))
    f = {"peak": lambda x: bump(x, c1, 0.18, 0.02),
         "plateau": lambda x: plateau(x, c1, 0.25, 0.02),
         "narrow": lambda x: bump(x, c1, 0.07, 0.02),
         "two_equal": lambda x: max(bump(x, c1, 0.12, 0.02), bump(x, c2, 0.12, 0.02)),
         "two_unequal": lambda x: max(bump(x, c1, 0.12, 0.02), bump(x, c2, 0.12, 0.014))}[kind]
    top = 0.02
    return f, top, (c1, c2)


def search(f, rng, trials=100, seed=0):
    song = rng.normal(0, 0.05, S)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    X, Y = [], []
    for _ in range(trials):
        tr = study.ask()
        x = np.array([tr.suggest_float(f"x{i}", 0, 1) for i in range(D)])
        y = 0.6 + f(x) + song + rng.normal(0, SD_IDIO, S)
        study.tell(tr, float(y.mean()))
        X.append(x)
        Y.append(y)
    return np.array(X), np.array(Y)


def plateau_members(Y, b):
    """Candidates not significantly worse than the best (paired over songs, 95% t)."""
    d = Y[b][None, :] - Y                                 # best - candidate, per song
    m, s = d.mean(1), d.std(1, ddof=1) / np.sqrt(S)
    s[b] = 0
    return np.where(m - stats.t.ppf(0.975, S - 1) * s <= 0)[0]


def relevance(X, Y):
    """Per setting: does a quadratic in it explain the top 30%? (|t| of the quadratic fit's F test)"""
    m = Y.mean(1)
    top = np.argsort(m)[-max(12, len(m) * 3 // 10):]
    out = []
    for j in range(D):
        x = X[top, j]
        A = np.c_[np.ones_like(x), x, x ** 2]
        beta, res, *_ = np.linalg.lstsq(A, m[top], rcond=None)
        rss1 = float(np.sum((m[top] - A @ beta) ** 2))
        rss0 = float(np.sum((m[top] - m[top].mean()) ** 2))
        F = ((rss0 - rss1) / 2) / (rss1 / (len(top) - 3)) if rss1 > 0 else 0
        out.append(1 - stats.f.cdf(F, 2, len(top) - 3))      # p value
    return np.array(out)


def regions(X, members, w):
    """Single-linkage clusters of plateau members in relevance-weighted space (threshold 0.3)."""
    P = X[members] * w
    n = len(members)
    lab = list(range(n))
    def find(i):
        while lab[i] != i:
            i = lab[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(P[i] - P[j]) < 0.3:
                lab[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    sizes = {r: roots.count(r) for r in set(roots)}
    return sum(1 for v in sizes.values() if v >= 2), roots


def one(kind, rep):
    rng = np.random.default_rng(1000 * hash(kind) % 10 ** 6 + rep)
    f, top, (c1, c2) = landscape(kind, rng)
    X, Y = search(f, rng, seed=rep)
    m = Y.mean(1)
    b = int(np.argmax(m))
    mem = plateau_members(Y, b)
    p = relevance(X, Y)
    w = (p < 0.05).astype(float)
    w = w if w.sum() else np.ones(D)
    k, roots = regions(X, mem, w)
    # plateau centre: within the best's region only (relevance-weighted), flat settings from the best trial
    own = [mem[i] for i in range(len(mem)) if roots[i] == roots[list(mem).index(b)]] if b in mem else [b]
    centre = X[b].copy()
    centre[w > 0] = X[own][:, w > 0].mean(0)
    medoid = own[int(np.argmin([np.sum(np.linalg.norm((X[own] - X[i]) * w, axis=1)) for i in own]))]
    # bootstrap: how often the pick, and its region, come out best when songs are resampled
    idx = rng.integers(0, S, (300, S))
    bests = np.argmax(Y[:, idx].mean(2), axis=0)
    freq_pick = float(np.mean(bests == b))
    freq_region = float(np.mean([np.linalg.norm((X[x] - X[b]) * w) < 0.3 for x in bests]))
    truth = lambda x: f(x)  # noqa: E731
    return {"argmax": top - truth(X[b]), "centre": top - truth(centre), "medoid": top - truth(X[medoid]),
            "plateau": len(mem), "regions": k, "freq_pick": freq_pick, "freq_region": freq_region,
            "flat_found": float(np.mean(p[REL:] >= 0.05)), "rel_found": float(np.mean(p[:REL] < 0.05)),
            "near": float(min(np.linalg.norm(X[b][:REL] - c1), np.linalg.norm(X[b][:REL] - c2)))}


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    allrows = []
    for kind in ["peak", "plateau", "narrow", "two_equal", "two_unequal"]:
        rows = [one(kind, r) for r in range(reps)]
        allrows += rows
        a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        d = a["argmax"] - a["centre"]
        print(f"{kind:11s} regret: best trial {a['argmax'].mean():.4f}  centre {a['centre'].mean():.4f}  "
              f"medoid {a['medoid'].mean():.4f} | centre better in {np.mean(d > 0):.0%} "
              f"(paired diff {d.mean():+.4f} ± {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.4f}) | plateau size "
              f"{np.median(a['plateau']):.0f} | 2+ regions {np.mean(a['regions'] >= 2):.0%} | flat found "
              f"{a['flat_found'].mean():.0%}, relevant found {a['rel_found'].mean():.0%}")
    a = {k: np.array([r[k] for r in allrows]) for k in allrows[0]}
    for key in ("freq_pick", "freq_region"):
        q = np.quantile(a[key], [0, 1 / 3, 2 / 3, 1])
        bins = np.digitize(a[key], q[1:-1])
        print(f"{key}: " + "; ".join(f"{q[i]:.2f}-{q[i + 1]:.2f}: regret {a['argmax'][bins == i].mean():.4f}, "
                                      f"distance to a true peak {a['near'][bins == i].mean():.2f}"
                                      for i in range(3)))
    print(f"spearman(freq_region, -regret) = {stats.spearmanr(a['freq_region'], -a['argmax']).statistic:+.2f}, "
          f"(freq_pick) = {stats.spearmanr(a['freq_pick'], -a['argmax']).statistic:+.2f}")
