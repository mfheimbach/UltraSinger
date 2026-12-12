"""The experiment engine: songs x configurations -> charts -> every metric, in the results store.

    eng = Engine(plan, device="cuda")      # plan: evaluation.plan.load()
    res = eng.evaluate([Job(song, "tuned", []), Job(song, "no snapping", ["notes.snap_edges.enabled=false"])])

A job is one song under one configuration (the config plus overrides). The engine
  - skips what the store already has (same song and reference chart, same resolved pipeline and device,
    same metrics code), and re-scores stored charts when only the metrics changed;
  - runs the rest through the pipeline: stages the config caches (stages.<s>.cache) are shared between
    jobs through the disk cache, so configurations that differ late only rerun their tail;
  - drives several songs at once (threads; one song's configurations in order, so shared stages are
    computed once; the stages run in the runner's workers, so parallelism and memory limits are the
    runner's: config runner);
  - never stops on a failed job: it is reported with its error, the rest goes on.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import os
import shutil
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from evaluation import metrics, usdx
from evaluation.songs import LANGUAGE_STEPS, Song, language_code, slug
from evaluation.store import Store



def error_summary(text: str | None) -> str:
    """The innermost exception line of a traceback (worker tracebacks are nested in the message)."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    exc = [ln for ln in lines if re.match(r"^[\w.]+(Error|Exception|Crash|Timeout|Interrupt|Exit)\b", ln)]
    return (exc or lines or ["(no message)"])[-1]


def chart_metrics(gt, chart_path_or_text: str, transform=None, params: dict | None = None) -> dict:
    """Every metric of a chart against the reference, plus derived ones (time_ratio: our sung time over
    the chart's, = voicing recall / precision). transform(song) edits the parsed chart before scoring;
    params: metric parameters ({family: {param: value}}, the plan's `metrics:`)."""
    if os.path.exists(chart_path_or_text):
        pred = usdx.read(chart_path_or_text)
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write(chart_path_or_text)
        try:
            pred = usdx.read(f.name)
        finally:
            os.unlink(f.name)
    if transform is not None:
        transform(pred)
    m = dict(metrics.evaluate(gt, pred, params))
    r, p = m.get("voicing_recall"), m.get("voicing_precision")
    m["time_ratio"] = r / p if r is not None and p else float("nan")
    return {k: v for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


@dataclass
class Job:
    song: Song
    label: str
    overrides: list[str] = field(default_factory=list)
    fresh: bool = False          # run once in this engine before the store may answer (compared with
                                 # configurations that run now: same stage cache on both sides); the store
                                 # then holds the fresh result


def _files(st) -> list:
    """Model files a step reads (its class's model_params naming existing files): size and time, so a
    retrained model under the same name is a new configuration and is not answered from the store."""
    out = []
    for k in getattr(st, "model_params", ()):
        path = os.path.expanduser(str(getattr(st.params, k)))
        if os.path.isfile(path):
            stt = os.stat(path)
            out.append([k, stt.st_size, stt.st_mtime_ns])
    return out


@dataclass
class Result:
    job: Job
    key: str | None
    values: dict | None
    status: str          # stored | rescored | computed | measured (steps measured on a stored chart) | failed
    error: str | None = None
    seconds: float = 0.0


class Engine:
    def __init__(self, plan: dict, device: str = "cpu", verbose: bool = False, steps: bool = False):
        """steps: measure every checkpoint (an intermediate artifact after its step) against the chart too;
        a stored chart without step values then reruns its pipeline (cached stages: fast)."""
        import pipeline.stages  # noqa: F401  (registers the stages)
        self.plan = plan
        self.cfg = plan["config"]
        self.device = device
        self.verbose = verbose
        from pipeline import progress as prog
        prog.enable()            # long stage calls report while they run (workers inherit it)
        ev = plan["evaluation"]
        self.store = Store(ev["results"], int(ev["flush_every"]))
        self.work = os.path.abspath(ev["work"])
        self.mversion = metrics.version(plan.get("metrics"))
        self.steps = steps
        self._gt: dict = {}
        self._gt_lock = threading.Lock()
        self._ran: set[tuple[str, str]] = set()   # (song, key) run by this engine: fresh jobs may use the store

    # --- configuration
    def pipeline(self, song: Song, overrides: list[str]):
        from pipeline.core import load_preset
        ov = list(self.plan["evaluation"]["overrides"]) + list(overrides)
        if any("{fold}" in o for o in ov):          # cross-fitting: the model trained without this song's fold
            from evaluation.songs import fold_of
            f = str(fold_of(song.name, int(self.plan["evaluation"].get("folds", 2))))
            ov = [o.replace("{fold}", f) for o in ov]
        if self.plan["evaluation"]["gt_language"]:
            p0 = load_preset(self.cfg, ov)
            ids = {st.id for st in p0.stages}
            code = language_code(self.gt(song).language)
            ov = [f"{s}.language={code}" for s in LANGUAGE_STEPS if s in ids] + ov
        return load_preset(self.cfg, ov)

    def key(self, p) -> str:
        """What produced a chart: every step's stage, version, values and code, plus the device."""
        from pipeline.core import code_fingerprint
        parts = [self.device] + [[st.id, st.name, st.version, dataclasses.asdict(st.params),
                                  code_fingerprint(type(st), st.hash_modules)] + ([f] if (f := _files(st)) else [])
                                 for st in p.stages]             # no model file: the key as before (store kept)
        return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]

    def stored(self, job: Job) -> bool:
        """The store has this job's metrics (it would not run)."""
        key = self.key(self.pipeline(job.song, job.overrides))
        return self.store.metric_values(job.song.name, job.song.gt_sha(), key, self.mversion) is not None

    def gt(self, song: Song):
        with self._gt_lock:
            if song.txt not in self._gt:
                self._gt[song.txt] = usdx.read(song.txt)
            return self._gt[song.txt]

    # --- running
    def evaluate(self, jobs: list[Job], stop=None) -> list[Result]:
        """stop(result) -> labels to stop (evaluation.early_stop): their jobs not started yet never run and
        are missing from the results."""
        n = _threads(self.cfg)
        stopped: set[str] = set()
        results: list[Result] = []
        t0, done, planned = time.time(), 0, len(jobs)
        # one song's configurations run one after another (the first computes the shared stages, the
        # rest reuse them from the disk cache); songs run in parallel, interleaved
        locks = {j.song.name: threading.Lock() for j in jobs}
        by_song: dict[str, list[Job]] = {}
        for j in jobs:
            by_song.setdefault(j.song.name, []).append(j)
        rounds = max(len(v) for v in by_song.values()) if by_song else 0
        ordered = [v[i] for i in range(rounds) for v in by_song.values() if i < len(v)]

        def locked(job):
            if job.label in stopped:                 # waiting for its song while the label stopped
                return None
            with locks[job.song.name]:
                if job.label in stopped:
                    return None
                bars.song_started(f"{job.label} | {job.song.name}")
                return self._one(job, cancelled=lambda: job.label in stopped)
        import logging

        from pipeline import bars
        from pipeline import progress as prog
        log = logging.getLogger("ultrasinger.engine")
        bars.songs(len(jobs))

        def overall():
            left = (time.time() - t0) / done * (planned - done) if done else None
            return f"{done}/{planned} jobs done, ~{prog.fmt(left)} left in this run"
        try:
            with ThreadPoolExecutor(n) as ex, prog.heartbeat("run", None, overall, first=300, every=300, force=True):
                futs = {ex.submit(locked, j): j for j in ordered}
                try:
                    for fut in as_completed(futs):
                        if fut.cancelled():
                            continue
                        res = fut.result()
                        if res is None:                  # its label stopped while it waited for its song
                            planned -= 1
                            bars.skipped(1)
                            continue
                        results.append(res)
                        done += 1
                        bars.song_done(res.status == "failed")
                        left = (time.time() - t0) / done * (planned - done)
                        if res.error:
                            log.error(f"{res.job.label} | {res.job.song.name} failed: {error_summary(res.error)}\n"
                                      f"{res.error.strip()}")
                        else:
                            log.info(f"[{done}/{planned}] {res.status} {res.job.label} | {res.job.song.name} "
                                     f"({res.seconds:.0f} s; ~{prog.fmt(left)} left)")
                        for lb in set(stop(res) if stop else ()) - stopped:
                            stopped.add(lb)
                            skipped = [f for f, j in futs.items() if j.label == lb and f.cancel()]
                            planned -= len(skipped)
                            bars.skipped(len(skipped))
                            log.info(f"early stop: {lb} is significantly worse than its reference; "
                                     f"{len(skipped)} of its jobs not started, running ones end at their next step")
                except BaseException:           # stopped (Ctrl-C, us ui stop): the queued jobs never start
                    for f in futs:
                        f.cancel()
                    raise
        finally:
            self.store.flush()
        order = {id(j): i for i, j in enumerate(jobs)}
        return sorted(results, key=lambda r: order[id(r.job)])

    def _one(self, job: Job, cancelled=None) -> Result | None:
        """None: the job's label stopped early while it ran (it ends at its next step, nothing stored)."""
        from pipeline.core import Cancelled
        t = time.time()
        try:
            p = self.pipeline(job.song, job.overrides)
            key = self.key(p)
            sha = job.song.gt_sha()
            force = job.fresh and (job.song.name, key) not in self._ran
            got = None if force else self.store.metric_values(job.song.name, sha, key, self.mversion)
            need_steps = self.steps and (self.store.step_values(job.song.name, sha, key, self.mversion) is None
                                         or not self.store.has_views(job.song.name, sha, key))
            if got is not None and not need_steps:
                return Result(job, key, got, "stored", seconds=time.time() - t)
            chart = None if force else self.store.chart(job.song.name, sha, key)
            status = "rescored"
            views = self.store.views(job.song.name, sha, key) if need_steps and chart is not None else None
            if views:                                  # measured before: score what the steps wrote again, no run
                from evaluation import restep
                self.store.put_steps(job.song.name, sha, key, self.mversion,
                                     restep.rows(views, self.gt(job.song), chart, self.plan.get("metrics")))
                need_steps = False
            if chart is None or need_steps:
                fresh = chart is None
                chart, rows, views = self._run(job.song, p, measure=self.steps, cancelled=cancelled)
                if self.steps:
                    self.store.put_steps(job.song.name, sha, key, self.mversion, rows)
                    self.store.put_views(job.song.name, sha, key, views)
                status = "computed" if fresh else "measured"
            values = got if got is not None else chart_metrics(self.gt(job.song), chart, params=self.plan.get("metrics"))
            self.store.put(job.song.name, sha, key, job.label, json.dumps(job.overrides), self.device,
                           chart, time.time() - t, self.mversion, values, replace=force)
            self._ran.add((job.song.name, key))
            return Result(job, key, values, status, seconds=time.time() - t)
        except Cancelled:
            return None
        except Exception:  # noqa: BLE001  (one failed job never stops the others)
            return Result(job, None, None, "failed", traceback.format_exc(), seconds=time.time() - t)

    def _run(self, song: Song, p, measure: bool = False, cancelled=None) -> tuple[str, list, list]:
        """The chart, and with measure every checkpoint after its step against the chart:
        [(position, step, artifact, metric, value)] (evaluation.metrics.steps), and what each checkpoint
        artifact was: [{position, step, artifact, data}] (evaluation.lines.view)."""
        from evaluation.lines import view
        from evaluation.checkpoints import CHECKPOINTS
        from evaluation.metrics.steps import measure as measure_artifact
        from pipeline.core import Context
        from pipeline.run import media_from_filename
        gt = self.gt(song)
        out = tempfile.mkdtemp(prefix="engine_")
        rows: list = []
        views: list = []
        position = iter(range(10_000))

        def observe(step: str, written: dict) -> None:
            pos = next(position)
            for art, value in written.items():
                if art in CHECKPOINTS:
                    try:
                        values = measure_artifact(art, value, gt, self.plan.get("metrics"))
                    except Exception as e:  # noqa: BLE001  (a measurement never fails the chart)
                        import logging
                        logging.getLogger("ultrasinger.engine").warning(f"{song.name}: measuring {art} after {step} failed: {e!r}")
                        values = {}                    # the step's view is still kept (the lines page, diagnostics)
                    rows.extend((pos, step, art, m, v) for m, v in values.items())
                    fit = values.get("ref_fit")
                    if fit is not None and fit == fit and fit < 0.5:
                        import logging
                        logging.getLogger("ultrasinger.engine").warning(
                            f"{song.name}: the reference chart fits its vocal at {fit:.2f} (below 0.5): bad timing, "
                            "another version or a voice the tracker cannot follow; its scores mislead "
                            "(label it excluded in Songs if the chart is the problem)")
                    try:
                        views.append({"position": pos, "step": step, "artifact": art, "data": view(art, value)})
                    except Exception as e:  # noqa: BLE001  (a view never fails the chart either)
                        import logging
                        logging.getLogger("ultrasinger.engine").warning(f"{song.name}: keeping {art} after {step} failed: {e!r}")
        try:
            ctx = Context(cache_dir=os.path.join(self.work, "cache", slug(song.name)), output_dir=out,
                          device=self.device, basename=f"{gt.artist} - {gt.title}", verbose=self.verbose,
                          extra={"strict": True})    # a broken stage output fails the job, never scores
            store = {"audio.mix": os.path.abspath(gt.audio_path()),
                     "media": media_from_filename(gt.audio_path(), gt.artist, gt.title)}
            res = p.run(ctx, store, observe if measure else None, cancelled=cancelled)
            with open(res["file.txt"], encoding="utf-8") as f:
                return f.read(), rows, views
        finally:
            shutil.rmtree(out, ignore_errors=True)


def _threads(cfg: dict) -> int:
    """Songs driven at once: the CPU worker pool's size (the runner limits memory itself). Only with
    every stage in a worker: stages run here would share this process's file descriptors and memory."""
    if cfg["runner"]["isolate"] != "all":
        return 1
    n = cfg["runner"]["cpu_workers"]
    return max(1, (os.cpu_count() or 2) - 2) if n == "auto" else int(n)
