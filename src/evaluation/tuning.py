"""Tuning on the engine: search declared groups of parameters on the train songs, keep what beats the
noise, confirm the combination once on the holdout. Writes a candidate overlay; adopting it into
config.yaml (with a history entry) is a separate, deliberate step.

    us tune --groups "note timing,beat grid"     # named groups
    us tune --changed                             # groups whose stage code changed since
                                                                 # the last tuning recorded in config history
    us tune --with segment.game.use=segment.rosvot --groups "ROSVOT settings,note timing"
                                                  # search in another configuration (an engine swapped
                                                  # in): its own settings and the steps after it, so a
                                                  # candidate engine is compared tuned against tuned
Nothing is tuned by default: a run names what to tune. A group with `with:` is searched only in a run
with those overrides. The holdout compares the current configuration with the run's
(--with + adopted) once.

Method (experiments.yaml tuning):
  - no cross-validation: each group is searched on all tuning songs (one fixed, stratified subset);
    the holdout scores the final combination once
  - noise: SD of the mean objective when the first random stage at or after the group's earliest step
    is re-rolled (seed replicates in the store, computed once per base configuration)
  - adoption: gain > max(min_gain, noise SD x sqrt(2 ln k)), k = candidates the group evaluated (the
    best of k noisy candidates beats the base by that much from noise alone), and then confirmed: base and
    pick once on fresh train songs (tuning.confirm; no search or experiment uses them), adopted only if the
    paired gain there is above 0 at one-sided `confirm_level` (bootstrap) and no guard metric is
    significantly worse there. The search gain is selected from many candidates on the same songs and
    overstates (winner's curse: every 2026-12 tuning gain vanished on unseen songs); the confirmation is
    one comparison on songs the selection did not see, so its gain is unbiased
  - ties: among candidates within the threshold of the best, the one with the most `prefer`red values
    (config: faster settings), else the base
  - effect probe on a few songs first: a dimension that changes no chart is dropped
  - working best (evaluation/best.py): the run starts from results/best.yaml (--no-best: the plain
    configuration); a group confirmed on fresh songs and passing the guard, with the holdout not
    significantly worse, adds its --with and adopted overrides there for later runs
  - plateau centre (tuning.plateau_centre, default on): the candidates not significantly worse than the best
    (paired over songs, 95% t), in its choice cell and near it (normalized settings), form its plateau; their
    centre is scored once and tried first: prescreened against the noise SD (one comparison, not the best of
    k) and confirmed on fresh songs; if it does not confirm, the best trial is tried the same way. In
    simulation (2026-12-09) the centre had about half the regret of the best trial on smooth landscapes, but
    in a ring-shaped plateau it fell into the hole 22% of the time; a check on the search songs could not
    tell (it rejected good centres as often as bad ones), the confirm step on fresh songs does. The report
    gives how often the pick's region is best when songs are resampled (below ~57%: regret ~3x in
    simulation); the result keeps alternatives (centre, best trial, up to 3 spread plateau members)
  - guard in the selection: the pick is the best candidate whose guard metrics (plan `guard`, e.g.
    note_score) are not significantly worse than the base on the search songs; the objective alone can be
    raised by changes the guard rejects (claim_gap fragments notes: same sung time, more notes)
  - sampler (tuning.sampler / a group's sampler): grid (every choice combination) | tpe | hybrid | auto (grid
    when everything is a choice and fits the trials, else TPE). hybrid is only used when asked for: in
    simulations it found no better optima than TPE, and comparing cells at shared (early, random) points can
    drop a cell whose optimum lies elsewhere (review 2026-12-09). hybrid: the choice combinations are grid
    cells, each with its own TPE over the continuous settings active in it; the cells take turns proposing and
    every proposal runs in every live cell (paired across cells at the same point). After
    hybrid_min_rounds rounds a cell significantly worse than the best cell over the shared points (paired over
    songs, 95% t interval) is dropped, and so is a cell whose last two points both stopped early; more than
    hybrid_max_cells cells, or none with a continuous setting: plain TPE
  - early stop (evaluation.early_stop): a candidate significantly worse than the base on the songs done so
    far stops there; it tells TPE its estimated mean and is never picked; a pick stopped on the confirm
    songs is not confirmed
  - TPE groups: the optimum of a quadratic response surface over the trials is evaluated too and
    taken when it is within noise of the best trial (less winner's curse than the best single trial)
  - a group's own `objective:` (same form as the plan's): searched and judged on it, e.g. a metric the note
    score does not see (golden notes, octaves); adopted only if the plan's objective does not drop by more
    than the threshold too; the holdout still compares on the plan's objective
"""

from __future__ import annotations

import datetime
import itertools
import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from evaluation import early_stop, report
from evaluation.engine import Engine, Job
from evaluation.songs import songs as select
from pipeline import bars, config


@dataclass
class Dim:
    key: str
    kind: str                      # choice | float | int
    choices: list | None = None
    low: float | None = None
    high: float | None = None
    log: bool = False
    parent: tuple | None = None    # (key, value): active only when that dimension has that value
    prefer: object = None


def dims_of(cfg: dict, params: list[str], spaces: dict | None = None) -> list[Dim]:
    """The group's parameters as dimensions (conditionals from config.search: enabled / when / use);
    spaces: the group's own ranges or value lists (experiments.yaml) over the configuration's."""
    out: list[Dim] = []

    def add(tree, parent):
        for key, sp in tree.items():
            prefer = _prefer(cfg, key)
            if isinstance(sp, dict) and {"low", "high"} & set(sp):
                kind = "int" if isinstance(sp["low"], int) and isinstance(sp["high"], int) else "float"
                out.append(Dim(key, kind, None, sp["low"], sp["high"], bool(sp.get("log")), parent, prefer))
            elif isinstance(sp, dict):
                out.append(Dim(key, "choice", list(sp), parent=parent, prefer=prefer))
                for v, sub in sp.items():
                    if isinstance(sub, dict) and sub:
                        if key.endswith(".use"):     # a swapped stage's companion settings: fixed lists
                            for k2, v2 in sub.items():
                                out.append(Dim(k2, "choice", list(v2), parent=(key, v)))
                        else:
                            add(sub, (key, v))
            else:
                out.append(Dim(key, "choice", list(sp), parent=parent, prefer=prefer))
    add(config.search(cfg, params, spaces), None)
    return out


def _prefer(cfg: dict, key: str):
    step, attr = key.rsplit(".", 1)
    try:
        e = (cfg["stages"].get(config._step(cfg, step)["use"], {}).get("params") or {}).get(attr)
    except KeyError:
        return None
    return e.get("prefer") if isinstance(e, dict) else None


def group_trials(t: dict, g: dict) -> int:
    """A group's trial budget; `us tune --trials N` (t["max_trials"]) caps every group (smoke runs)."""
    n = int(g.get("trials", t["trials"]))
    return min(n, int(t["max_trials"])) if t.get("max_trials") else n


def patience(t: dict, n_dims: int, g: dict | None = None) -> int:
    """TPE trials without a gain before a group stops: more dimensions, more patience. A group's own
    `patience` replaces both."""
    if g and g.get("patience") is not None:
        return int(g["patience"])
    return max(int(t["patience"]), int(t.get("patience_per_dim", 0)) * n_dims)


def stability(cand: list, pick: tuple, base_y: np.ndarray, songs: list, seed: int) -> str:
    """Does the pick hold on subsets? Its gain and rank among all candidates in two random halves of
    the songs, and the share of editions where it gains."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(base_y))
    halves = [idx[: len(idx) // 2], idx[len(idx) // 2:]] if len(idx) >= 2 else [idx, idx]
    parts = []
    for h in halves:
        means = [c[2][h].mean() for c in cand]
        mine = pick[2][h].mean()
        parts.append(f"{mine - base_y[h].mean():+.4f} (rank {1 + sum(m > mine for m in means)}/{len(cand)})")
    diff = pick[2] - base_y
    eds: dict[str, list] = {}
    for s, d in zip(songs, diff):
        eds.setdefault(getattr(s, "edition", "") or "?", []).append(d)
    up = sum(np.mean(v) > 0 for v in eds.values())
    return f"stability: song halves {parts[0]} / {parts[1]}; gains in {up} of {len(eds)} editions"


def overrides(point: dict, dims: list[Dim]) -> list[str]:
    """step.param=value for the active dimensions of a point, parents first."""
    out = []
    for d in dims:
        if d.key in point and (d.parent is None or point.get(d.parent[0]) == d.parent[1]):
            out.append(f"{d.key}={config._fmt(point[d.key])}")
    return out


def grid(dims: list[Dim]) -> list[dict]:
    if any(d.kind != "choice" for d in dims):
        return []
    points = []
    for combo in itertools.product(*[d.choices for d in dims]):
        p = {d.key: v for d, v in zip(dims, combo)}
        active = {d.key: p[d.key] for d in dims if d.parent is None or p.get(d.parent[0]) == d.parent[1]}
        if active not in points:
            points.append(active)
    return points


class Tuner:
    confirm: list = []                             # fresh train songs a pick must gain on before adoption
    es: dict | None = None                         # early stop settings (None: off)
    stopped: tuple | None = None                   # the last score's early stop: (songs run, upper bound)
    guard_of: dict = {}                            # overrides -> {guard metric: per-song values} (search songs)
    best: list = []                                # the working best this run builds on (best.yaml)

    def __init__(self, plan: dict, device: str, progress=None, with_: list[str] | None = None,
                 use_best: bool = True, promote: bool = True):
        from evaluation import best
        from pipeline.log import console
        self.plan, self.device = plan, device
        self.use_best = use_best
        self.promote = promote                     # False: build on the working best, write nothing to it
        self.best = best.overrides(plan) if use_best else []
        self.with_ = list(with_ or [])
        self.cfg = config.with_steps(plan["config"], self.best + self.with_)   # what the groups search over
        self.t = plan["tuning"]
        self.progress = progress or console
        self.eng = Engine(plan, device)
        self.songs = select(plan, self.t["songs"])
        self.es = early_stop.settings(plan)
        if self.t.get("confirm"):
            self.confirm = select(plan, self.t["confirm"])
            both = {s.name for s in self.songs} & {s.name for s in self.confirm}
            if both:
                raise SystemExit(f"tuning: confirm songs overlap the search songs ({len(both)}, e.g. {sorted(both)[0]}): "
                                 f"raise tuning.confirm.skip")
        self.base: list[str] = best.merge(self.best, self.with_)   # the run's configuration + overrides adopted so far
        self.start = list(self.base)               # what the groups start from (--with included)
        self.lines: list[str] = []
        self.obj = plan["objective"]               # the group's objective while it is searched (score)
        self.jobs_done = 0                         # jobs evaluated so far (the run's estimate, bars.expect)
        self.jobs_ahead = 0                        # expected jobs of the groups not started yet + the holdout

    # --- scoring
    def score(self, ov: list[str], songs=None, label="trial", ref=None) -> tuple[float, np.ndarray, list]:
        """Mean objective, per song, results. ref: the base's per-song objective on these songs: the
        candidate stops once significantly worse (early stop; self.stopped set, y NaN where not run, the mean
        estimated as ref's mean + the mean paired difference)."""
        songs = songs or self.songs
        pos = {s.name: i for i, s in enumerate(songs)}
        d = np.full(len(songs), np.nan)

        def stop(r):
            if not r.values:
                return ()
            try:
                v = float(report.objective(pd.DataFrame([r.values]), self.obj).iloc[0])
            except KeyError:
                return ()
            d[pos[r.job.song.name]] = v - ref[pos[r.job.song.name]]
            return {r.job.label} if early_stop.worse(d, self.es) is not None else ()
        res = self.eng.evaluate([Job(s, label, self.base + ov, fresh=not ov) for s in songs],   # the base: run here
                                stop=stop if ref is not None and self.es else None)
        self.jobs_done += len(res)
        failed = [r for r in res if r.status == "failed"]
        if failed:
            raise RuntimeError(f"{len(failed)} jobs failed, e.g. {failed[0].job.song.name}:\n{failed[0].error}")
        w = pd.DataFrame([r.values for r in res])
        y_run = report.objective(w, self.obj).to_numpy()
        guard = (getattr(self, "plan", None) or {}).get("guard")
        if guard and songs is self.songs and len(res) == len(songs):
            self.guard_of = {**self.guard_of, tuple(ov): {
                m: report.objective(w, {"sum": {m: 1.0}}).to_numpy() for m in guard if m in w}}
        if len(res) == len(songs):
            self.stopped = None
            return float(y_run.mean()), y_run, res
        y = np.full(len(songs), np.nan)
        for r, v in zip(res, y_run):
            y[pos[r.job.song.name]] = v
        self.stopped = (len(res), early_stop.upper(y - ref, self.es["level"]))
        return float(np.mean(ref) + np.nanmean(y - ref)), y, res

    def noise_stage(self, dims: list[Dim]):
        """(stage, seed parameter) of the first random stage at or after the group's earliest step, or None."""
        # steps that are off by default are left out of the pipeline: switch on what the group can switch on
        on = [f"{d.key}=true" for d in dims if d.key.endswith(".enabled")]
        on += [f"{d.parent[0]}={config._fmt(d.parent[1])}" for d in dims if d.parent]
        p = self.eng.pipeline(self.songs[0], self.base + list(dict.fromkeys(on)))
        ids = [st.id for st in p.stages]
        steps = {d.key.rsplit(".", 1)[0] for d in dims}
        names = steps | {config._step(self.cfg, s)["use"] for s in steps}
        pos = [i for i, sid in enumerate(ids) if sid in names]
        if not pos:
            raise RuntimeError(f"tuning: none of the group's steps {sorted(steps)} is in the pipeline {ids}")
        for st in p.stages[min(pos):]:
            seed = config.chaos_param(self.plan["config"], st.name)
            if seed is not None:
                return st, seed
        return None

    def group_jobs(self, g: dict, dims: list[Dim] | None = None, probed: bool = False) -> int:
        """An upper bound of the jobs a group runs: effect probe, noise replicates, base, candidates
        (grid points, or the TPE budget plus the response-surface point)."""
        n = len(self.songs)
        dims = dims_of(self.cfg, g["params"], g.get("spaces")) if dims is None else dims
        probe = 0
        if self.t["effect_probe"] and not probed:
            probe = sum(len(d.choices) if d.kind == "choice" else 2 for d in dims) * min(int(self.t["probe_songs"]), n)
        if not dims:
            return probe
        noise = len(self.t["noise_seeds"]) * n if self.noise_stage(dims) else 0
        pts, trials = grid(dims), group_trials(self.t, g)
        sampler = g.get("sampler", self.t["sampler"])
        cand = len(pts) if sampler == "grid" or (sampler == "auto" and pts and len(pts) <= trials) else trials + 1
        return probe + noise + n + cand * n + 2 * len(self.confirm)

    def expect(self, current_left: int = 0) -> None:
        bars.expect(self.jobs_done + current_left + self.jobs_ahead, upper_bound=True)

    def noise_sd(self, dims: list[Dim]) -> tuple[float, str]:
        """SD of the mean objective for the first random stage at or after the group's earliest step."""
        found = self.noise_stage(dims)
        if found is None:
            return 0.0, "deterministic downstream"
        st, seed = found
        ys = []
        for s in self.t["noise_seeds"]:
            bars.run(detail=f"noise: {st.name} seed {s}")
            ys.append(self.score([f"{st.id}.{seed}={s}"], label=f"noise {st.name} {s}")[1])
        y = np.vstack(ys).T                       # songs x seeds
        return float(np.sqrt(y.var(axis=1, ddof=1).mean() / len(y))), st.name

    def probe(self, dims: list[Dim]) -> list[Dim]:
        """Drop dimensions whose extreme values change no chart on the first probe songs."""
        n = int(self.t["probe_songs"])
        songs = self.songs[:n]
        keep = []
        for d in dims:
            vals = d.choices if d.kind == "choice" else [d.low, d.high]
            pre = [f"{d.parent[0]}={config._fmt(d.parent[1])}"] if d.parent else []
            keys = set()
            for v in vals:
                bars.run(detail=f"effect probe: {d.key}={config._fmt(v)}")
                res = self.eng.evaluate([Job(s, "probe", self.base + pre + [f"{d.key}={config._fmt(v)}"]) for s in songs])
                self.jobs_done += len(res)
                failed = [r for r in res if r.status == "failed"]
                if failed:   # failed jobs have no chart: they would all look alike ("no effect")
                    raise RuntimeError(f"effect probe: {len(failed)} jobs failed, e.g. {failed[0].job.song.name}:\n"
                                       f"{failed[0].error}")
                keys.add(tuple(self.eng.store.chart(r.job.song.name, r.job.song.gt_sha(), r.key) for r in res))
            if len(keys) > 1:
                keep.append(d)
            else:
                self.lines.append(f"- no effect on {n} songs (dropped): `{d.key}`")
        return keep

    # --- one group
    def group(self, g: dict) -> dict:
        self.obj = g.get("objective") or self.plan["objective"]
        try:
            return self._group(g)
        finally:
            self.obj = self.plan["objective"]

    def _guarded(self, adopted: list[str], songs=None) -> list[str]:
        """The plan's guard metrics (e.g. note_score) must not get significantly worse: paired over the songs
        (the search songs, or the confirm songs), the 95% interval of pick - base below 0 -> not adopted."""
        from evaluation.steps_report import half
        own = self.obj
        on = {"songs": songs} if songs else {}
        try:
            for m in self.plan.get("guard") or []:
                self.obj = {"sum": {m: 1.0}}
                b, p = self.score([], label="base", **on)[1], self.score(adopted, **on)[1]
                d = p - b
                h = half(list(d)) or 0.0
                self.lines.append(f"guard {m}: {float(d.mean()):+.4f} ±{h:.4f}")
                if d.mean() + h < 0:
                    self.lines.append(f"guard {m} significantly worse: not adopted")
                    return []
        finally:
            self.obj = own
        return adopted

    def _gate(self, g: dict) -> str | None:
        """gate: {experiment, configs, min_gain (default 0)}: the group runs only if one of those configurations
        beat the experiment's reference (all its songs run) in that experiment's latest full run; the reason to
        skip it, or None. Without such a run it stops: run the experiment first."""
        gate = g.get("gate")
        if not gate:
            return None
        from evaluation.experiments import latest_gains
        got = latest_gains(self.plan, gate["experiment"])
        if got is None:
            raise SystemExit(f"group '{g['name']}' is gated by exp {gate['experiment']}: run it first")
        ran = {c: v["gain"] for c, v in got["configs"].items()
               if c in gate["configs"] and v.get("complete") and v.get("gain") is not None}
        best = max(ran.items(), key=lambda kv: kv[1], default=None)
        if best is not None and best[1] > float(gate.get("min_gain", 0.0)):
            self.lines += [f"gate ({g['name']}): {best[0]} beat {got['reference']} by {best[1]:+.4f} in exp "
                           f"{gate['experiment']}: tuned", ""]
            return None
        return (f"no configuration of exp {gate['experiment']} ({', '.join(gate['configs'])}) beat {got['reference']}"
                + (f" (best {best[0]} {best[1]:+.4f})" if best else " (none ran on every song)"))

    def _plateau(self, top, pool, dims, base_y):
        """(centre candidate or None, alternatives [(point, mean, what)]); see the module docstring."""
        from scipy import stats
        S = len(top[2])
        tq = stats.t.ppf(0.975, max(1, S - 1))
        cont = [d for d in dims if d.kind != "choice" and d.key in top[0]]
        choice_keys = [d.key for d in dims if d.kind == "choice"]

        def norm(point):
            out = []
            for d in cont:
                v = float(point.get(d.key, np.nan))
                lo, hi = (np.log(d.low), np.log(d.high)) if d.log else (float(d.low), float(d.high))
                out.append(((np.log(v) if d.log else v) - lo) / (hi - lo) if hi > lo else 0.0)
            return np.array(out)

        def not_worse(c, ref):
            dd = ref[2] - c[2]
            return float(dd.mean() - tq * dd.std(ddof=1) / np.sqrt(S)) <= 0 if S > 1 else True
        radius = max(0.3, 0.5 * np.sqrt(len(cont) / 6))
        cell = [c for c in pool if all(c[0].get(k) == top[0].get(k) for k in choice_keys)
                and all(d.key in c[0] for d in cont) and not np.isnan(c[2]).any()]
        members = [c for c in cell if c is top or (not_worse(c, top) and np.linalg.norm(norm(c[0]) - norm(top[0])) < radius)]
        alts = [(top[0], top[1], "best trial")]
        rest = [c for c in members if c is not top]
        chosen = []                                    # spread members for reverts: farthest from what is kept
        while rest and len(chosen) < 3:
            far = max(rest, key=lambda c: min(np.linalg.norm(norm(c[0]) - norm(x[0])) for x in [top] + chosen))
            chosen.append(far)
            rest.remove(far)
        alts += [(c[0], c[1], "plateau member") for c in chosen]
        trust = self._resample_trust(top, cell, norm, radius)
        if not cont or len(members) < 3:
            self.lines.append(f"plateau: {len(members)} candidates within the noise of the best: the best trial"
                              + (f"; {trust}" if trust else ""))
            return None, alts
        z = np.mean([norm(c[0]) for c in members], axis=0)
        centre = dict(top[0])
        for d, v in zip(cont, z):
            lo, hi = (np.log(d.low), np.log(d.high)) if d.log else (float(d.low), float(d.high))
            x = lo + float(v) * (hi - lo)
            x = float(np.exp(x)) if d.log else x
            centre[d.key] = int(round(x)) if d.kind == "int" else x
        bars.run(detail=f"plateau centre of {len(members)}: {' '.join(overrides(centre, dims))}")
        m, y, _ = self.score(overrides(centre, dims), ref=base_y)
        if self.stopped:
            self.lines.append(f"plateau: the centre of {len(members)} candidates stopped early (worse than the base): "
                              f"the best trial; {trust}")
            return None, alts
        self.lines.append(f"plateau: {len(members)} candidates within the noise of the best; their centre scores "
                          f"{m:.4f} (best trial {top[1]:.4f}, inflated by its selection) and is tried first; {trust}")
        return (centre, m, y), [(centre, m, "plateau centre")] + alts

    def _resample_trust(self, top, cell, norm, radius) -> str:
        """How often the best candidate, with the songs resampled, lies in the pick's region."""
        ys = np.array([c[2] for c in cell])
        if len(cell) < 2 or ys.ndim != 2:
            return ""
        rng = np.random.default_rng(int(self.t["seed"]))
        idx = rng.integers(0, ys.shape[1], (300, ys.shape[1]))
        best = np.argmax(ys[:, idx].mean(axis=2), axis=0)
        z0 = norm(top[0])
        share = float(np.mean([np.linalg.norm(norm(cell[b][0]) - z0) < radius for b in best]))
        return (f"its region is best in {share:.0%} of song resamples"
                + (" (low: such picks were ~3x further from the optimum in simulation)" if share < 0.57 else ""))

    def _guard_ok(self, ov: list[str]) -> bool:
        """The guard metrics of a candidate not significantly worse than the base's on the search songs
        (paired 95% interval below 0 = worse); unknown values count as passing."""
        from evaluation.steps_report import half
        b, c = self.guard_of.get(()), self.guard_of.get(tuple(ov))
        if not b or not c:
            return True
        for m, v in c.items():
            if m in b and len(v) == len(b[m]):
                d = v - b[m]
                if float(d.mean()) + (half(list(d)) or 0.0) < 0:
                    return False
        return True

    def _confirmed(self, adopted: list[str]) -> tuple[list[str], float | None, float | None]:
        """Base and pick once on the confirm songs: (adopted or [], gain there, its one-sided lower bound)."""
        if not self.confirm:
            return self._guarded(adopted), None, None
        bars.run(detail=f"confirm: base and pick on {len(self.confirm)} fresh train songs")
        b = self.score([], self.confirm, "confirm base")[1]
        p = self.score(adopted, self.confirm, "confirm pick", ref=b)[1]
        level = float(self.t.get("confirm_level", 0.95))
        if self.stopped:
            k, hi = self.stopped
            self.lines.append(f"confirm on {len(self.confirm)} fresh train songs: stopped after {k} songs, "
                              f"significantly worse (gain {np.nanmean(p - b):+.4f}, upper bound {hi:+.4f}) -> not confirmed")
            return [], float(np.nanmean(p - b)), hi
        d = p - b
        from scipy import stats            # one-sided t bound: a percentile bootstrap on 15 songs passes ~7% of nulls
        lo = float(d.mean() - stats.t.ppf(level, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else -np.inf
        ok = lo > 0
        self.lines.append(f"confirm on {len(self.confirm)} fresh train songs: gain {d.mean():+.4f}, one-sided "
                          f"{level:.0%} lower bound {lo:+.4f} -> " + ("confirmed" if ok else "not confirmed"))
        if not ok:
            return [], float(d.mean()), lo
        return self._guarded(adopted, self.confirm), float(d.mean()), lo

    def _group(self, g: dict) -> dict:
        dims = dims_of(self.cfg, g["params"], g.get("spaces"))
        self.progress(f"\n=== {g['name']}: {[d.key for d in dims]}")
        self.lines += [f"## {g['name']}", ""]
        if self.t["effect_probe"]:
            dims = self.probe(dims)
            if not dims:
                self.lines += ["no dimension changes a chart", ""]
                return {"name": g["name"], "adopted": []}
        self.expect(self.group_jobs(g, dims, probed=True))     # the probe dropped dimensions: fewer jobs
        sd, src = self.noise_sd(dims)
        bars.run(detail="base")
        base_mean, base_y, _ = self.score([], label="base")
        sampler = g.get("sampler", self.t["sampler"])
        pts = grid(dims)
        trials = group_trials(self.t, g)
        if sampler == "grid" or (sampler == "auto" and pts and len(pts) <= trials):
            cand, self.n_stopped = [], 0
            for i, p in enumerate(pts, 1):
                bars.run(detail=f"candidate {i}/{len(pts)}: {' '.join(overrides(p, dims))}")
                m, y, _ = self.score(overrides(p, dims), ref=base_y)
                if self.stopped:
                    self.n_stopped += 1
                else:
                    cand.append((p, m, y))
        elif sampler == "hybrid":
            cand = self.hybrid(dims, trials, base_mean, g, base_y)
        else:
            cand = self.tpe(dims, trials, base_mean, g, base_y)
        if self.n_stopped:
            self.lines.append(f"early stops: {self.n_stopped} candidates significantly worse than the base (not picked)")
        if not cand:
            self.lines += ["every candidate stopped early: nothing better than the base", ""]
            return {"name": g["name"], "adopted": [], "gain": None, "threshold": None,
                    "confirm_gain": None, "confirm_lower": None, "pick": list(self.base)}
        k = max(2, len(cand) + self.n_stopped)
        thr = max(float(self.t["min_gain"]), sd * math.sqrt(2 * math.log(k)))
        best = max(cand, key=lambda c: c[1])
        pool = cand
        if self.plan.get("guard") and self.guard_of:
            ok = [c for c in cand if self._guard_ok(overrides(c[0], dims))]
            if ok and len(ok) < len(cand):
                pool = ok
                self.lines.append(f"guard on the search songs: {len(ok)} of {len(cand)} candidates pass; "
                                  f"the pick is the best of them" + ("" if best in ok else " (the best overall fails)"))
            elif not ok:
                self.lines.append(f"guard on the search songs: none of {len(cand)} candidates passes")
        top = max(pool, key=lambda c: c[1])
        near = [c for c in pool if c[1] >= top[1] - thr]
        pick = max(near, key=lambda c: (sum(1 for d in dims if d.prefer is not None and c[0].get(d.key) == d.prefer), c[1]))
        alternatives, tries = [], [(pick, thr, "best trial")]
        if self.t.get("plateau_centre", True):
            centre, alternatives = self._plateau(top, pool, dims, base_y)
            if centre is not None:
                cand.append(centre)
                tries = [(centre, max(float(self.t["min_gain"]), sd), "plateau centre")] + tries
        adopted, conf_gain, conf_lo, why = [], None, None, " (gain within the threshold)"
        for c, th, what in tries:                       # the centre first, then the best trial
            gain = c[1] - base_mean
            if gain <= th:
                self.lines.append(f"{what}: gain {gain:+.4f} within its threshold {th:.4f}")
                continue
            adopted, conf_gain, conf_lo = self._confirmed(overrides(c[0], dims))
            why = "" if adopted else (" (guard)" if conf_lo is None or conf_lo > 0 else " (not confirmed on fresh songs)")
            pick, thr = c, th
            if adopted:
                if len(tries) > 1:
                    self.lines.append(f"{what} confirmed")
                break
            self.lines.append(f"{what}: not adopted{why}")
        gain = pick[1] - base_mean
        if g.get("objective"):
            self.lines.append(f"objective of this group: {g['objective']}")
            if adopted:                               # its own metric up, the plan's objective must hold
                own, self.obj = self.obj, self.plan["objective"]
                main_base, main_pick = self.score([], label="base")[0], self.score(adopted)[0]
                self.obj = own
                self.lines.append(f"plan objective: base {main_base:.4f}, pick {main_pick:.4f}")
                if main_pick < main_base - thr:
                    self.lines.append("the plan objective drops beyond the threshold: not adopted")
                    adopted, why = [], " (plan objective)"
        self.lines += [f"noise SD {sd:.4f} ({src}); {len(cand)} candidates -> threshold {thr:.4f}",
                       f"base {base_mean:.4f}; best {best[1]:.4f} {overrides(best[0], dims)}; "
                       f"pick {pick[1]:.4f} {overrides(pick[0], dims)}",
                       f"gain {gain:+.4f} -> " + (f"**adopted** {adopted}" if adopted else "not adopted" + why),
                       stability(cand, pick, base_y, self.songs, int(self.t["seed"])),
                       "candidates: " + "; ".join(f"{t} {y:.4f}" + (f" (x{k})" if k > 1 else "")
                                                  for t, y, k in _distinct(cand, dims)[:12]), ""]
        self.progress("\n".join(self.lines[-6:]))
        prior = list(self.base)
        self.base += adopted
        # the pick also when not adopted (guard, threshold): a module comparison (tuned against tuned) needs
        # each module's best settings, and the decision is the comparison's, on songs the tuning did not see
        return {"name": g["name"], "adopted": adopted, "gain": gain, "threshold": thr,
                "confirm_gain": conf_gain, "confirm_lower": conf_lo,
                "pick": prior + (overrides(pick[0], dims) if gain > 0 else []),
                "alternatives": [{"overrides": prior + overrides(a[0], dims), "search_mean": round(float(a[1]), 5),
                                  "what": a[2]} for a in alternatives]}

    def tpe(self, dims: list[Dim], trials: int, base_mean: float, g: dict | None = None, base_y=None) -> list:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=int(self.t["seed"])))
        cand, best, since, self.n_stopped = [], -1e9, 0, 0
        for i in range(1, trials + 1):
            tr = study.ask()
            point = {}
            for d in dims:
                if d.parent and point.get(d.parent[0]) != d.parent[1]:
                    continue
                if d.kind == "choice":
                    point[d.key] = tr.suggest_categorical(d.key, d.choices)
                elif d.kind == "int":
                    point[d.key] = tr.suggest_int(d.key, int(d.low), int(d.high), log=d.log)
                else:
                    point[d.key] = tr.suggest_float(d.key, float(d.low), float(d.high), log=d.log)
            bars.run(detail=f"trial {i}/{trials} (TPE, stops early without gains): {' '.join(overrides(point, dims))}")
            m, y, _ = self.score(overrides(point, dims), ref=base_y)
            study.tell(tr, m)                         # stopped: its estimated mean (well below the base)
            if self.stopped:
                self.n_stopped += 1
            else:
                cand.append((point, m, y))
            since = 0 if m > best + float(self.t["min_gain"]) else since + 1
            best = max(best, m)
            if since >= patience(self.t, len(dims), g):
                break
        surf = _surface_optimum(cand, dims)
        if surf is not None:
            bars.run(detail=f"response surface optimum: {' '.join(overrides(surf, dims))}")
            m, y, _ = self.score(overrides(surf, dims), ref=base_y)
            if self.stopped:
                self.n_stopped += 1
            else:
                cand.append((surf, m, y))
        return cand

    def hybrid(self, dims: list[Dim], trials: int, base_mean: float, g: dict | None = None, base_y=None) -> list:
        """Grid over the choice combinations (cells) x TPE over the continuous settings, one TPE per cell; see the
        module docstring. Candidates as tpe(): (point, mean, per song)."""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from evaluation import early_stop
        cells = grid([d for d in dims if d.kind == "choice"])

        def active(d, cell):
            return d.parent is None or cell.get(d.parent[0]) == d.parent[1]
        cont = [[d for d in dims if d.kind != "choice" and active(d, c)] for c in cells]
        if len(cells) <= 1 or len(cells) > int(self.t.get("hybrid_max_cells", 6)) or not any(cont):
            if len(cells) > 1:
                self.lines.append(f"hybrid: {len(cells)} choice combinations (more than hybrid_max_cells): plain TPE")
            return self.tpe(dims, trials, base_mean, g, base_y)
        seed = int(self.t["seed"])
        studies = {i: optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + i))
                   for i in range(len(cells)) if cont[i]}
        name = lambda i: " ".join(overrides(cells[i], dims)) or "(defaults)"   # noqa: E731
        self.lines.append(f"hybrid: {len(cells)} cells ({'; '.join(name(i) for i in range(len(cells)))}), "
                          f"TPE over {len({d.key for c in cont for d in c})} continuous settings")

        def suggest(tr, d):
            if d.kind == "int":
                return tr.suggest_int(d.key, int(d.low), int(d.high), log=d.log)
            return tr.suggest_float(d.key, float(d.low), float(d.high), log=d.log)
        cand, self.n_stopped = [], 0
        rec: dict[int, dict[int, np.ndarray]] = {i: {} for i in range(len(cells))}   # cell -> round -> per song
        stops: dict[int, int] = {i: 0 for i in range(len(cells))}                     # early stops in a row
        live = list(range(len(cells)))
        evals, rnd, best, since = 0, 0, -1e9, 0
        limit = patience(self.t, len(dims), g)

        def run_point(i, point, label):
            nonlocal evals, best, since
            bars.run(detail=f"{label} (hybrid): {' '.join(overrides(point, dims))}")
            m, y, _ = self.score(overrides(point, dims), ref=base_y)
            evals += 1
            if self.stopped:
                self.n_stopped += 1
            else:
                cand.append((point, m, y))
            since = 0 if m > best + float(self.t["min_gain"]) else since + 1
            best = max(best, m)
            return m, y
        for i in range(len(cells)):                    # cells without a continuous setting: one point each
            if not cont[i] and evals < trials:
                run_point(i, dict(cells[i]), f"cell {i + 1}/{len(cells)}")
        min_rounds = int(self.t.get("hybrid_min_rounds", 5))
        while evals < trials and since < limit:
            turn = [i for i in live if cont[i]]
            if not turn:
                break
            proposer = turn[rnd % len(turn)]
            tr = studies[proposer].ask()
            prop = {d.key: suggest(tr, d) for d in cont[proposer]}
            for i in turn:
                if evals >= trials:
                    break
                if i == proposer:
                    t_i = tr
                else:
                    keys = {d.key for d in cont[i]}
                    studies[i].enqueue_trial({k: v for k, v in prop.items() if k in keys})
                    t_i = studies[i].ask()
                point = {**cells[i], **{d.key: suggest(t_i, d) for d in cont[i]}}
                m, y = run_point(i, point, f"round {rnd + 1}, cell {i + 1}/{len(cells)}")
                studies[i].tell(t_i, m)
                stops[i] = stops[i] + 1 if self.stopped else 0
                if not self.stopped:
                    rec[i][rnd] = y
            rnd += 1
            for i in [c for c in live if cont[c] and stops[c] >= 2 and len([x for x in live if cont[x]]) > 1]:
                live.remove(i)
                self.lines.append(f"hybrid: dropped {name(i)} after round {rnd}: its last two points stopped early")
            if rnd >= min_rounds and len(turn) > 1:
                live = self._drop_cells(live, cont, rec, name, early_stop)
        self.lines.append(f"hybrid: {rnd} rounds, {evals} evaluations; cells kept: "
                          f"{'; '.join(name(i) for i in live)}")
        return cand

    def _drop_cells(self, live: list[int], cont: list, rec: dict, name, early_stop) -> list[int]:
        """Cells significantly worse than the best cell over the rounds both ran (paired over songs) are dropped."""
        with_cont = [i for i in live if cont[i]]
        mean = {i: float(np.mean([v.mean() for v in rec[i].values()])) if rec[i] else -1e9 for i in with_cont}
        b = max(with_cont, key=lambda i: mean[i])
        keep = list(live)
        for c in with_cont:
            common = sorted(set(rec[b]) & set(rec[c]))
            if c == b or len(common) < 2:
                continue
            d = np.mean([rec[c][r] - rec[b][r] for r in common], axis=0)     # per song, over the shared points
            hi = early_stop.upper(d, 0.95)
            if hi is not None and hi < 0:
                keep.remove(c)
                self.lines.append(f"hybrid: dropped {name(c)} after {len(common)} shared points: "
                                  f"{float(d.mean()):+.4f} vs {name(b)} (upper bound {hi:+.4f})")
        return keep

    # --- run
    def run(self, names: list[str]) -> str:
        groups = {g["name"]: g for g in self.t["groups"]}
        unknown = [n for n in names if n not in groups]
        if unknown:
            raise SystemExit(f"unknown tuning groups {unknown} (experiments.yaml tuning.groups: {list(groups)})")
        if not names:
            raise SystemExit("nothing to tune: name groups (--groups) or use --changed")
        for n in names:
            need = [o for o in groups[n].get("with") or [] if o not in self.with_ and o not in self.best]
            if need:
                raise SystemExit(f"group '{n}' is searched only with --with {' '.join(need)}")
        gated = {n: why for n in names if (why := self._gate(groups[n]))}
        names = [n for n in names if n not in gated]
        capped = int(self.t.get("max_trials") or 0)
        small = (self.t.get("plan_songs") and len(self.songs) < self.t["plan_songs"]) or bool(capped)
        why = []
        if self.t.get("plan_songs") and len(self.songs) < self.t["plan_songs"]:
            why.append(f"{len(self.songs)} of {self.t['plan_songs']} songs")
        if capped:
            why.append(f"at most {capped} trials per group")
        self.lines = [f"# Tuning {datetime.date.today()}" + (f" ({', '.join(why)}: not adoptable)" if why else ""), "",
                      f"{len(self.songs)} songs ({self.t['songs']}), device {self.device}, objective {self.plan['objective']}", ""]
        if self.best:
            self.lines += [f"working best (results/best.yaml): {self.best}", ""]
        if self.with_:
            self.lines += [f"configuration: current with {self.with_}", ""]
        for n, why in gated.items():
            self.lines += [f"## {n}", "", f"skipped: {why}", ""]
        if not names:
            bars.run("tune · done", total=1, done=1, detail="every group skipped by its gate")
            return self._write(small, [], None, None, [])
        hold = select(self.plan, self.t["holdout"], allow_protected=True)   # the one decision it is for
        decides = getattr(self, "promote", True) and not capped      # else the holdout is not looked at
        plans = {n: self.group_jobs(groups[n]) for n in names}
        results = []
        for k, n in enumerate(names):
            self.jobs_ahead = sum(plans[x] for x in names[k + 1:]) + (2 * len(hold) if decides else 0)
            self.expect(plans[n])
            bars.run(f"tune · {n}", total=len(names) + 1, done=k, detail="")
            results.append(self.group(groups[n]))
        self.jobs_ahead = 0
        if self.base == self.start or not decides:    # nothing adopted, or a run that decides nothing
            why = ("nothing adopted beyond what the run started from" if self.base == self.start
                   else "--no-promote: this run decides nothing" if not getattr(self, "promote", True)
                   else "a quick check (--trials) decides nothing")
            self.lines += ["## Holdout", "", f"{why}: holdout not run", ""]
            self.expect(0)                             # the bar counted the holdout's jobs: done now
            bars.run("tune · done", total=len(names) + 1, done=len(names) + 1, detail="holdout not needed")
            return self._write(small, results, None, None, [])
        self.expect(2 * len(hold))
        bars.run("tune · holdout", done=len(names), detail="current configuration")
        saved, self.base = self.base, list(self.best)     # "current": what this run started from
        cur_m, cur_y, _ = self.score([], hold, "holdout current")
        self.base = saved
        bars.run(detail="candidate")
        new_m, new_y, _ = self.score([], hold, "holdout candidate")
        bars.run(done=len(names) + 1)
        d = new_y - cur_y
        rng = np.random.default_rng(int(self.t["seed"]))
        lo, hi = np.percentile(rng.choice(d, (int(self.plan["evaluation"]["bootstrap"]), d.size)).mean(axis=1), [2.5, 97.5])
        self.lines += ["## Holdout", "", f"{len(hold)} songs: current {cur_m:.4f} -> candidate {new_m:.4f}, "
                       f"gain {d.mean():+.4f} (95% CI {lo:+.4f} .. {hi:+.4f})", "",
                       f"candidate overrides: {self.base}"]
        self._promote(results, float(d.mean()), float(hi), bool(capped))
        return self._write(small, results, float(d.mean()), [float(lo), float(hi)], [s.name for s in hold])

    def _promote(self, results: list, hold_gain: float, hold_hi: float, capped: bool) -> None:
        """Confirmed groups into the working best (best.yaml), unless the holdout is significantly worse."""
        from evaluation import best
        alt = {g["name"] for g in self.t["groups"] if g.get("promote") is False}
        ok = [r for r in results if r.get("adopted") and r.get("confirm_gain") is not None and r["name"] not in alt]
        if not ok:
            return
        n_min = int(self.t.get("best_min_songs", 10))
        why = ("--no-best" if not self.use_best else "--no-promote" if not getattr(self, "promote", True)
               else "a quick check (--trials)" if capped
               else f"fewer than {n_min} songs" if min(len(self.songs), len(self.confirm)) < n_min
               else "the holdout is significantly worse" if hold_hi < 0 else "")
        if why:
            self.lines += ["", f"working best: not updated ({why})"]
            return
        for r in ok:
            ovs = best.merge(self.with_, r["adopted"])
            best.add(self.plan, f"tune {r['name']}", ovs,
                     {"search_gain": r["gain"], "confirm_gain": r["confirm_gain"],
                      "confirm_lower": r["confirm_lower"], "holdout_gain": hold_gain, "songs": len(self.songs)})
            self.lines += ["", f"working best: added {ovs} ({r['name']})"]

    def _write(self, small, results: list, gain: float | None, ci: list | None, hold: list[str]) -> str:
        out = os.path.join(self.plan["evaluation"]["results"], "tuning",
                           datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{len(self.songs)}songs" if small else ""))
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")
        with open(os.path.join(out, "candidate.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump({"name": "candidate", "base": self.plan["config_path"], "overrides": self.base,
                            "songs": len(self.songs), "plan_songs": int(self.t.get("plan_songs") or len(self.songs)),
                            "max_trials": int(self.t.get("max_trials") or 0) or None,
                            "evidence": {"groups": results, "holdout_gain": gain, "holdout_ci": ci,
                                         "holdout_songs": hold}}, f, sort_keys=False, allow_unicode=True)
        self.progress("\n".join(self.lines[-4:]) + f"\nwritten: {out}/report.md, candidate.yaml")
        return out


def latest_candidate(results: str, group: str, pick: bool = False) -> list[str]:
    """Overrides of the newest tuning result (results/tuning/*/candidate.yaml) that searched `group`
    (quick checks with `us tune --trials` do not count). pick: the group's best settings even when they
    were not adopted (guard, threshold), on top of what came before it in that run."""
    import glob
    for path in sorted(glob.glob(os.path.join(results, "tuning", "*", "candidate.yaml")), reverse=True):
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        if doc.get("max_trials"):
            continue                                  # a quick check (us tune --trials), not a tuning result
        hit = [g for g in (doc.get("evidence") or {}).get("groups") or [] if isinstance(g, dict) and g.get("name") == group]
        if hit:
            if not pick:
                return list(doc.get("overrides") or [])
            if "pick" in hit[0]:
                return list(hit[0]["pick"])
            return _pick_from_report(os.path.dirname(path), group, list(doc.get("overrides") or []))
    raise SystemExit(f"no tuning result for group {group!r} yet: run `us tune --groups \"{group}\"` first")


def _pick_from_report(folder: str, group: str, adopted: list[str]) -> list[str]:
    """Results written before candidate.yaml recorded picks (2026-12-07): the group's pick and gain from
    its section of report.md, on top of the run's --with configuration (a pick below the base: none)."""
    import ast
    import re
    with open(os.path.join(folder, "report.md"), encoding="utf-8") as f:
        text = f.read()
    sec = text.split(f"## {group}\n", 1)
    if len(sec) < 2:
        raise SystemExit(f"{folder}: no section for {group!r} in report.md: tune it again")
    body = sec[1].split("\n## ", 1)[0]
    m, g = re.search(r"; pick [-\d.]+ (\[.*?\])\n", body), re.search(r"^gain ([-+\d.]+)", body, re.M)
    w = re.search(r"^configuration: current with (\[.*?\])$", text, re.M)
    if not (m and g):
        raise SystemExit(f"{folder}: no pick for {group!r} in report.md: tune it again")
    prior = ast.literal_eval(w.group(1)) if w else []
    if set(adopted) - set(prior):
        raise SystemExit(f"{folder}: several groups adopted settings; the pick of {group!r} is ambiguous: tune it again")
    return prior + (ast.literal_eval(m.group(1)) if float(g.group(1)) > 0 else [])


def _surface_optimum(cand: list, dims: list[Dim]) -> dict | None:
    """Optimum of a quadratic fit over the continuous dimensions (choices fixed at the best trial's),
    inside the ranges; None when there is nothing continuous or too few trials."""
    cont = [d for d in dims if d.kind != "choice" and d.parent is None]
    if not cont or len(cand) < 3 * (len(cont) + 1) ** 2 // 2:
        return None
    best = max(cand, key=lambda c: c[1])[0]

    def norm(d, v):
        lo, hi = (math.log(d.low), math.log(d.high)) if d.log else (d.low, d.high)
        return ((math.log(v) if d.log else v) - lo) / (hi - lo)
    X = np.array([[norm(d, c[0][d.key]) for d in cont] for c in cand if all(d.key in c[0] for d in cont)])
    y = np.array([c[1] for c in cand if all(d.key in c[0] for d in cont)])

    def feats(x):
        x = np.atleast_2d(x)
        cols = [np.ones(len(x))] + [x[:, i] for i in range(x.shape[1])]
        cols += [x[:, i] * x[:, j] for i in range(x.shape[1]) for j in range(i, x.shape[1])]
        return np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(feats(X), y, rcond=None)
    g = np.linspace(0, 1, 21)
    mesh = np.array(list(itertools.product(*[g] * len(cont)))) if len(cont) <= 3 else X
    xo = mesh[np.argmax(feats(mesh) @ coef)]
    point = dict(best)
    for d, u in zip(cont, xo):
        lo, hi = (math.log(d.low), math.log(d.high)) if d.log else (d.low, d.high)
        v = lo + u * (hi - lo)
        v = math.exp(v) if d.log else v
        point[d.key] = int(round(v)) if d.kind == "int" else float(v)
    return point


def changed_groups(plan: dict) -> list[str]:
    """Groups with a parameter of a stage whose code changed since the last tuning in config history
    (entries carry `code`: stage -> fingerprint), or of a stage new since then."""
    import pipeline.stages  # noqa: F401
    from pipeline.core import REGISTRY, code_fingerprint
    cfg = plan["config"]
    last = next((h for h in (cfg.get("history") or []) if h.get("code")), None)
    if last is None:
        return [g["name"] for g in plan["tuning"]["groups"]]
    out = []
    for g in plan["tuning"]["groups"]:
        c = config.with_steps(cfg, g.get("with"))
        stages = {config._step(c, k.rsplit(".", 1)[0])["use"] for k in g["params"]}
        if any(last["code"].get(s) != code_fingerprint(REGISTRY[s], True) for s in stages):
            out.append(g["name"])
    return out


def _distinct(cand, dims) -> list[tuple[str, float, int]]:
    """Candidates best first, each setting once (a sampler at a bound proposes the same point again): (text, score, times)."""
    seen: dict = {}
    for c in sorted(cand, key=lambda c: -c[1]):
        t = " ".join(overrides(c[0], dims)) or "base"
        if t in seen:
            seen[t][2] += 1
        else:
            seen[t] = [t, c[1], 1]
    return [tuple(v) for v in seen.values()]


def adopt(plan: dict, candidate: str, note: str) -> list[str]:
    """Write a candidate's overrides into config.yaml (comments kept) and add a history entry with its
    evidence and the code fingerprints of every stage (what --changed compares against)."""
    import pipeline.stages  # noqa: F401
    from ruamel.yaml import YAML
    from pipeline.core import REGISTRY, code_fingerprint
    with open(candidate, encoding="utf-8") as f:
        cand = yaml.safe_load(f)
    if cand.get("max_trials"):
        raise SystemExit(f"{candidate} was searched with at most {cand['max_trials']} trials per group "
                         "(us tune --trials): a quick check, not adoptable; tune without --trials")
    if cand.get("songs") and cand.get("plan_songs") and cand["songs"] < cand["plan_songs"]:
        raise SystemExit(f"{candidate} was tuned on {cand['songs']} of {cand['plan_songs']} songs: "
                         "not adoptable (run it at the plan's size)")
    path = plan["config_path"]
    ry = YAML()
    ry.preserve_quotes = True
    ry.width = 120
    ry.indent(mapping=2, sequence=4, offset=2)      # the file's own layout
    ry.representer.add_representer(type(None), lambda r, d: r.represent_scalar("tag:yaml.org,2002:null", "null"))
    with open(path, encoding="utf-8") as f:
        doc = ry.load(f)
    changed = []
    for ov in cand["overrides"]:
        ov = ov.replace(".fold{fold}", "")          # cross-fitted models in evaluation; the full model to keep
        key, value = ov.split("=", 1)
        step_id, attr = key.rsplit(".", 1)
        v = yaml.safe_load(value)
        steps = doc["pipeline"]["steps"]
        idx = next(i for i, s in enumerate(steps) if (s if isinstance(s, str) else (s.get("id") or s["use"])) == step_id)
        step = steps[idx]
        use = step if isinstance(step, str) else step["use"]
        if attr in ("enabled", "use") and not (attr == "enabled" and "enabled" in (doc["stages"][use]["params"] or {})):
            if isinstance(step, str):
                from ruamel.yaml.comments import CommentedMap
                step = CommentedMap([("use", step)])
                steps[idx] = step
            step[attr] = v
        else:
            entry = doc["stages"][use]["params"][attr]
            if hasattr(entry, "keys") and "value" in entry:
                entry["value"] = v
            else:
                doc["stages"][use]["params"][attr] = v
        changed.append(ov)
    ev = cand.get("evidence") or {}
    doc.setdefault("history", []).insert(0, {         # newest first
        "date": datetime.date.today(), "change": note or "; ".join(changed),
        "evidence": f"tuning holdout gain {ev.get('holdout_gain', float('nan')):+.4f} "
                    f"(95% CI {ev.get('holdout_ci', [float('nan')] * 2)[0]:+.4f} .. {ev.get('holdout_ci', [float('nan')] * 2)[1]:+.4f})",
        "overrides": changed,
        "code": {n: code_fingerprint(c, True) for n, c in sorted(REGISTRY.items()) if not n.startswith("test.")}})
    with open(path, "w", encoding="utf-8") as f:
        ry.dump(doc, f)
    burn(plan, ev.get("holdout_songs") or [], "an adoption was scored on them")
    return changed


def burn(plan: dict, names: list[str], why: str = "") -> None:
    """Songs a decision was made on are burned (evaluation.labels): later holdout scores (burned:
    exclude) use songs no decision has seen."""
    from evaluation import labels
    labels.burn(plan, list(names), why or "a decision was made on them")
