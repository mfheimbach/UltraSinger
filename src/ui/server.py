"""`us ui`: the local workbench (127.0.0.1 only).

The UI holds no logic of its own: every action is a CLI command started in the background (as
`--detach` does) and every view reads what those commands write (results/: run logs and status
files, reports, review pages, the store). Reads are files under results/ only; writes are runs and
the plan (experiments.yaml: checked like `us check` does, the old file kept under results/plans/).
The pipeline view is Pipeline.layout() of the configuration with a list of overrides.

    GET  /                   the page (static/)
    GET  /api/state          the active run (its bars), recent runs, results
    GET  /api/plan           experiments, tuning groups, metric variants, train songs
    GET  /api/file?path=     a result file (results/ only: .md, .html, .yaml, .csv)
    GET  /api/log?path=&n=   the last n lines of a run log
    GET  /api/plan/text      experiments.yaml as text, and its version
    POST /api/plan/check     {text}: would it load (every configuration builds and type-checks)?
    POST /api/plan/save      {text, version}: check, keep the old file (results/plans/), write, reload
    POST /api/plan/add       {text, experiment, name, overrides}: the text with that configuration added
    POST /api/tuning/group   {name, spaces, trials, patience}: a tuning group's own ranges and stops
    POST /api/pipeline       {overrides}: the step list with valid positions, engines, problems
    POST /api/steps          {overrides}: that configuration's step values against the chart (us exp --steps)
    GET  /api/songs          every song's label (evaluation.labels), the pool folder, counts
    POST /api/songs/label    {names, label, note?}: labels by hand
    POST /api/songs/unburn   {}: unburn every song (the objective changed)
    POST /api/songs/pool     {path}: point the catalog at another song folder
    GET  /api/lab            metrics/text: its files, metrics, checks
    POST /api/lab/preview    {files, metric, overrides, pos, step, song?, line?, only?}: a text metric on the stored step
    POST /api/lab/save       {files, version}: metrics/text written (loaded first, a copy of the old one kept)
    GET  /api/lines          ?o=<overrides json>&pos=<position>&step=<step>: the lines page of a measured step
    GET  /api/report/songs   ?path=reports/<exp>/<time>: per song and configuration its run, objective, gain
    GET  /api/song/runs      ?song=: every stored run of a train song (configuration, when, objective)
    GET  /api/song/lines     ?song=&key=[&pos=&step=]: one stored run's lines: its written chart, or a measured step
    GET  /api/song/checkpoints ?song=&key=: what that run's lines can show
    GET  /api/notes          every module's notes {stage: markdown} (docs/modules/<stage>.md)
    POST /api/notes          {stage, text}: write a module's notes (empty text: remove them)
    POST /api/start {...}    start exp [configs] | tune | rescore | review [overrides] (validated against the plan)
    POST /api/stop {now}     stop the active run (now: at once)

POST requests need the header X-Ultrasinger: 1, which a page from another site cannot send.
"""

from __future__ import annotations

import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".md": "text/markdown; charset=utf-8", ".yaml": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8",
         ".log": "text/plain; charset=utf-8", ".json": "application/json"}
READABLE = (".md", ".html", ".yaml", ".csv", ".log")
SONGS_CHOICES = (3, 5, 15)


class BadRequest(Exception):
    pass


class Workbench:
    """What the handler asks: the plan, the results folder, and the commands it may start."""

    def __init__(self, plan: dict):
        self.plan = plan
        self.results = os.path.abspath(plan["evaluation"]["results"])
        self._train: list[str] | None = None
        self._lock = threading.Lock()
        self._rescoring: dict = {}          # configuration -> {"done", "total"} while its steps are scored again
        self._rescore_lock = threading.Lock()

    # --- reading
    def inside(self, rel: str) -> str:
        path = os.path.realpath(os.path.join(self.results, rel))
        if not path.startswith(os.path.realpath(self.results) + os.sep) or not path.endswith(READABLE):
            raise BadRequest("only result files under results/ can be read")
        if not os.path.isfile(path):
            raise BadRequest("no such file")
        return path

    def state(self) -> dict:
        from evaluation import jobs
        from pipeline import bars
        held = jobs.active(self.results)
        out: dict = {"active": None, "bars": None, "runs": [], "results": self.listing()}
        if held:
            out["active"] = {k: held.get(k) for k in ("pid", "command", "started")}
            log = held.get("log")
            if log:
                out["active"]["log"] = os.path.relpath(log, self.results)
                snap = bars.read_status(bars.status_path(log))
                if snap:
                    out["bars"] = [list(x) for x in bars.lines(snap)]
        runs = os.path.join(self.results, "runs")
        if os.path.isdir(runs):
            logs = sorted((f for f in os.listdir(runs) if f.endswith(".log")), reverse=True)[:30]
            out["runs"] = [{"name": f[:-4], "path": f"runs/{f}"} for f in logs]
        return out

    def listing(self) -> list[dict]:
        """Reports, tuning results, rescore reports and review pages, newest first."""
        found = []
        r = self.results

        def add(kind, name, rel, **extra):
            p = os.path.join(r, rel)
            if os.path.isfile(p):
                m = re.search(r"-(\d+)songs$", os.path.dirname(rel) if kind != "review" else "")
                found.append({"kind": kind, "name": name, "path": rel, "time": os.path.getmtime(p),
                              "songs": int(m.group(1)) if m else None, **extra})
        for exp in _ls(os.path.join(r, "reports")):
            for run in _ls(os.path.join(r, "reports", exp)):
                add("experiment", f"{exp} · {run}", f"reports/{exp}/{run}/summary.md", experiment=exp)
        for run in _ls(os.path.join(r, "tuning")):
            add("tuning", run, f"tuning/{run}/report.md", groups=_groups(os.path.join(r, "tuning", run, "candidate.yaml")))
        for f in _ls(os.path.join(r, "rescore")):
            add("rescore", f[:-3], f"rescore/{f}")
        for f in _ls(os.path.join(r, "review")):
            add("review", f[:-5], f"review/{f}")
        return sorted(found, key=lambda x: -x["time"])[:80]

    def tail(self, rel: str, n: int) -> str:
        path = self.inside(rel)
        with open(path, encoding="utf-8", errors="replace") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 200_000))
            lines = f.read().splitlines()
        return "\n".join(lines[-max(1, min(n, 2000)):])

    def plan_info(self) -> dict:
        p = self.plan
        from evaluation.tuning import latest_candidate

        def overrides(v):             # {candidate: GROUP}: the latest tuning result's overrides (none yet: [])
            if isinstance(v, dict):
                try:
                    return latest_candidate(p["evaluation"]["results"], v.get("candidate"))
                except SystemExit:
                    return []
            return list(v or [])
        exps = {n: {"songs": s.get("songs"), "configs": list((s.get("configs") or {}).keys()),
                    "overrides": {k: overrides(v) for k, v in (s.get("configs") or {}).items()},
                    "reference": s.get("reference"), "report": s.get("report")} for n, s in p["experiments"].items()}
        from pipeline import config
        groups = []
        for g in p["tuning"]["groups"]:
            c = config.with_steps(p["config"], g.get("with"))
            base = {}
            for k in g["params"]:
                try:
                    base[k] = config.space(c, k)[0]
                except KeyError:
                    base[k] = None
            groups.append({"name": g["name"], "params": g["params"], "with": g.get("with") or [],
                           "trials": g.get("trials"), "patience": g.get("patience"), "spaces": dict(g.get("spaces") or {}),
                           "config_spaces": base})
        t = p["tuning"]
        tuning = {k: t.get(k) for k in ("trials", "patience", "patience_per_dim", "min_gain", "sampler")}
        return {"experiments": exps, "groups": groups, "tuning": tuning, "metric_variants": p.get("metric_variants") or {},
                "metrics": p["metrics"], "objective": p["objective"], "songs_choices": list(SONGS_CHOICES), "metrics_error": p.get("metrics_error"),
                "tuning_songs": p["tuning"]["songs"].get("n"), "train": self.train(),
                "no_song_folder": not os.path.exists(p["songs"]["catalog"])}

    def train(self) -> list[str]:
        with self._lock:
            if self._train is None:
                from evaluation.songs import songs as select
                try:
                    self._train = sorted(s.name for s in select(self.plan, {"split": "train"}))
                except (OSError, ValueError):
                    self._train = []
            return self._train

    # --- the plan as text, and the pipeline
    def plan_text(self) -> dict:
        from evaluation.plan import version
        with open(self.plan["plan_path"], encoding="utf-8") as f:
            text = f.read()
        return {"text": text, "version": version(text), "path": os.path.basename(self.plan["plan_path"])}

    def plan_check(self, text: str) -> None:
        from evaluation.plan import check_text
        try:
            check_text(text, self.plan["plan_path"])
        except ValueError as e:
            raise BadRequest(str(e)) from None

    def plan_save(self, text: str, expected: str) -> dict:
        from evaluation.plan import save_text, version
        with self._lock:
            try:
                new = save_text(text, expected, self.plan["plan_path"], keep=os.path.join(self.results, "plans"))
            except ValueError as e:
                raise BadRequest(str(e)) from None
            new["evaluation"]["results"] = self.plan["evaluation"]["results"]   # the folder this server reads
            self.plan, self._train = new, None
        return {"version": version(text)}

    def plan_add(self, req: dict) -> dict:
        from evaluation.plan import add_config
        overrides = req.get("overrides") or []
        if not isinstance(overrides, list) or not all(isinstance(o, str) for o in overrides):
            raise BadRequest("overrides: a list of strings")
        try:
            return {"text": add_config(req.get("text") or "", str(req.get("experiment")), str(req.get("name") or ""), overrides)}
        except Exception as e:  # noqa: BLE001  (ruamel parse errors have no common base)
            raise BadRequest(str(e)) from None

    def set_group(self, req: dict) -> dict:
        """A tuning group's own ranges and stops written to the plan (checked, old file kept)."""
        from evaluation.plan import set_group, version
        spaces = req.get("spaces") or {}
        if not isinstance(spaces, dict):
            raise BadRequest("spaces: {parameter: [values] | {low, high}}")
        num = lambda v: None if v in (None, "") else v                                   # noqa: E731
        with open(self.plan["plan_path"], encoding="utf-8") as f:
            text = f.read()
        try:
            new = set_group(text, str(req.get("name")), spaces, num(req.get("trials")), num(req.get("patience")))
        except (ValueError, TypeError) as e:
            raise BadRequest(str(e)) from None
        return self.plan_save(new, version(text))

    # --- module notes: docs/modules/<stage>.md, what we learned about each module
    def notes_dir(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(self.plan["plan_path"])), "docs", "modules")

    def notes(self) -> dict:
        d, out = self.notes_dir(), {}
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith(".md") and f != "README.md":
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    out[f[:-3]] = fh.read()
        return out

    def save_notes(self, stage: str, text: str) -> dict:
        import pipeline.stages  # noqa: F401  (registers the stages)
        from pipeline.core import REGISTRY
        if stage not in REGISTRY or stage.startswith("test."):
            raise BadRequest(f"no module {stage!r}")
        d = self.notes_dir()
        path = os.path.join(d, f"{stage}.md")
        if not text.strip():
            if os.path.exists(path):
                os.remove(path)
            return {"stage": stage, "text": ""}
        os.makedirs(d, exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")
        os.replace(tmp, path)
        return {"stage": stage, "text": text.rstrip() + "\n"}

    def steps(self, overrides: list) -> dict:
        """The configuration's measured step values (us exp --steps) over songs."""
        from evaluation import restep
        from evaluation.steps_report import summary
        if not isinstance(overrides, list) or not all(isinstance(o, str) for o in overrides):
            raise BadRequest("overrides: a list of strings")
        # the metrics changed: score the stored views again (no run), song by song in the background; the
        # page shows what is done and asks again ("rescoring": done of total)
        key = json.dumps(sorted(overrides))
        with self._rescore_lock:
            st = self._rescoring.get(key)
            if st is None:
                try:
                    todo = restep.pending(self.plan, overrides)
                except (OSError, ValueError) as e:
                    import logging
                    logging.getLogger("ultrasinger.ui").warning(f"scoring the stored steps again failed: {e}")
                    todo = []
                if todo:
                    st = self._rescoring[key] = {"done": 0, "total": len(todo)}
                    threading.Thread(target=self._rescore, args=(key, todo, st), daemon=True).start()
            st = dict(st) if st else None
        out = summary(self.plan, overrides)
        if st:
            out["rescoring"] = st
        return out

    def _rescore(self, key: str, todo: list, st: dict) -> None:
        import logging

        from evaluation import restep
        try:
            for item in todo:
                try:
                    restep.score(self.plan, item)
                except Exception as e:  # noqa: BLE001  (one song never stops the others)
                    logging.getLogger("ultrasinger.ui").warning(f"scoring {item[0]} again failed: {e!r}")
                st["done"] += 1
        finally:
            with self._rescore_lock:
                self._rescoring.pop(key, None)

    # --- songs: labels and the pool (evaluation.labels)
    def songs(self) -> dict:
        from evaluation import labels
        try:
            return labels.table(self.plan)
        except (OSError, ValueError) as e:
            return {"error": str(e), "pool": None, "songs": [], "counts": {}, "catalog": self.plan["songs"]["catalog"]}

    def songs_label(self, body: dict) -> dict:
        from evaluation import labels
        names, label = body.get("names"), body.get("label")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise BadRequest("names: a list of song names")
        note = body.get("note")
        try:
            labels.set_label(self.plan, names, str(label), None if note is None else str(note))
        except ValueError as e:
            raise BadRequest(str(e)) from None
        with self._lock:
            self._train = None
        return {"ok": True}

    def songs_unburn(self) -> dict:
        from evaluation import labels
        return {"unburned": labels.unburn(self.plan)}

    def songs_pool(self, body: dict) -> dict:
        from evaluation import labels
        try:
            folder = labels.set_pool(self.plan, str(body.get("path") or ""))
        except ValueError as e:
            raise BadRequest(str(e)) from None
        with self._lock:
            self._train = None
        return {"pool": folder}

    # --- the metric lab (evaluation.lab): metrics/text next to live results
    def lab(self) -> dict:
        from evaluation import lab
        return lab.state(self.plan["metrics_path"])

    def lab_preview(self, body: dict) -> dict:
        from evaluation import lab
        ov, files = body.get("overrides") or [], body.get("files")
        if not isinstance(ov, list) or not isinstance(files, dict) or not body.get("metric") or not body.get("step"):
            raise BadRequest("files, metric, overrides, pos, step")
        try:
            pos = int(body.get("pos"))
            line = None if body.get("line") is None else int(body["line"])
        except (TypeError, ValueError):
            raise BadRequest("pos, line: numbers") from None
        only = body.get("only")
        if only is not None and not (isinstance(only, list) and all(isinstance(x, str) for x in only)):
            raise BadRequest("only: a list of song names")
        return lab.preview(self.plan, {str(k): str(v) for k, v in files.items()}, str(body["metric"]), ov, pos,
                           str(body["step"]), body.get("song"), line, only)

    def lab_save(self, body: dict) -> dict:
        from evaluation import lab, textmetrics as tm
        files = body.get("files")
        if not isinstance(files, dict):
            raise BadRequest("files: {name: text}")
        try:
            return lab.save(self.plan, {str(k): str(v) for k, v in files.items()}, str(body.get("version") or ""))
        except tm.MetricsError as e:
            raise BadRequest(f"{e.where()}: {e}" if e.file else str(e)) from None
        except ValueError as e:
            raise BadRequest(str(e)) from None

    def lines(self, overrides_json: str, position: str, step: str) -> str:
        """The lines page (evaluation.lines) of a step of a measured configuration, from the stored views."""
        from evaluation import lines
        try:
            overrides = json.loads(overrides_json or "[]")
            pos = int(position)
        except (TypeError, ValueError):
            raise BadRequest("o: overrides as JSON, pos: a step position") from None
        if not isinstance(overrides, list) or not all(isinstance(o, str) for o in overrides) or not step:
            raise BadRequest("o: a list of strings, step: a step name")
        return lines.build(self.plan, overrides, pos, step)

    # --- one song's stored runs (evaluation.song_runs): from a result to a song's lines, no new run
    def report_songs(self, rel: str) -> dict:
        from evaluation import song_runs
        path = self.inside(rel)
        if os.path.basename(path) != "summary.md":
            raise BadRequest("path: reports/<experiment>/<time>/summary.md")
        try:
            return song_runs.report_songs(self.plan, os.path.dirname(path))
        except (OSError, ValueError) as e:
            raise BadRequest(str(e)) from None

    def song_runs(self, song: str) -> dict:
        from evaluation import song_runs
        try:
            return song_runs.song_runs(self.plan, song)
        except ValueError as e:
            raise BadRequest(str(e)) from None

    def song_checkpoints(self, song: str, key: str) -> list:
        from evaluation import lines
        return lines.checkpoints(self.plan, song, key)

    def song_lines(self, song: str, key: str, position: str, step: str) -> str:
        from evaluation import lines
        if not song or not re.fullmatch(r"[0-9a-f]{6,40}", key or ""):
            raise BadRequest("song and key (a stored run's key)")
        try:
            pos = int(position) if position not in ("", None) else None
        except ValueError:
            raise BadRequest("pos: a step position") from None
        try:
            return lines.build_run(self.plan, song, key, pos, step or None)
        except ValueError as e:
            raise BadRequest(str(e)) from None

    def pipeline(self, overrides: list) -> dict:
        """The configuration's step list with the plan's evaluation overrides and these on top."""
        import pipeline.stages  # noqa: F401  (registers the stages)
        from evaluation.plan import INITIAL
        from pipeline.stages import DOMAINS
        from pipeline import config
        from pipeline.core import load_preset
        if not isinstance(overrides, list) or not all(isinstance(o, str) for o in overrides):
            raise BadRequest("overrides: a list of strings")
        cfg, base = self.plan["config"], list(self.plan["evaluation"].get("overrides") or [])
        try:
            p = load_preset(cfg, base + overrides)
        except (KeyError, ValueError) as e:
            raise BadRequest(str(e).strip('"')) from None
        out = p.layout(INITIAL, config.declared_engines(cfg))
        out["domains"] = list(DOMAINS)
        from evaluation.checkpoints import analyse
        out["checkpoints"] = analyse(p, INITIAL)     # where a step's result can be compared to the chart
        for row in out["steps"]:                 # the search space and doc of each value (config.yaml)
            entry = (cfg.get("stages") or {}).get(row["use"]) or {}
            table = entry.get("params") or {}
            row["title"] = entry.get("title")    # the speaking name (config.yaml), shown next to the id
            row["resources"] = {"device": (entry.get("resources") or {}).get("device"), "cache": entry.get("cache"),
                                "cache_code": entry.get("cache_code")}
            row["file"] = "src/" + row.pop("module").replace(".", "/") + ".py" if row.get("module") else None
            row["params"] = [{"name": k, "value": v, "source": row["sources"].get(k, "?"),
                              "space": (table.get(k) or {}).get("space") if isinstance(table.get(k), dict) else None,
                              "doc": (table.get(k) or {}).get("doc") if isinstance(table.get(k), dict) else None}
                             for k, v in row["params"].items()]
            del row["sources"]
        plain = load_preset(cfg, base)
        out["defaults"] = {(s.ref or s.id or s.use): {"enabled": s.enabled, "use": s.use} for s in plain.declared}
        return out

    # --- starting and stopping
    def argv(self, req: dict) -> tuple[list[str], bool]:
        """A validated command line for a start request, and whether it takes the run lock."""
        cmd = req.get("cmd")
        songs = req.get("songs")
        size = []
        if songs not in (None, "", 0):
            if int(songs) not in SONGS_CHOICES:
                raise BadRequest(f"songs: one of {SONGS_CHOICES} or the plan's size")
            size = ["--songs", str(int(songs))]
        if cmd == "exp":
            name = req.get("name")
            if name not in self.plan["experiments"]:
                raise BadRequest(f"no experiment {name!r}")
            only = req.get("configs") or []
            known = (self.plan["experiments"][name].get("configs") or {})
            if not isinstance(only, list) or any(c not in known for c in only):
                raise BadRequest(f"experiment {name}: configurations are {sorted(known)}")
            pick = req.get("pick") or []
            if pick:
                train = set(self.train())
                if not isinstance(pick, list) or len(pick) > 500 or any(n not in train for n in pick):
                    raise BadRequest("pick: train songs only (holdout and test are for decisions)")
                size = [x for n in pick for x in ("--pick", n)]
            return ["exp", name, *(["--configs", ",".join(only)] if only else []), *(["--steps"] if req.get("steps") else []),
                    *size], True
        if cmd == "tune":
            known = {g["name"]: g for g in self.plan["tuning"]["groups"]}
            groups = req.get("groups") or []
            if not groups or any(g not in known for g in groups):
                raise BadRequest("tune: name one or more known groups")
            with_ = sorted({w for g in groups for w in known[g].get("with") or []})
            return ["tune", "--groups", ",".join(groups), *(["--with", *with_] if with_ else []), *size], True
        if cmd == "rescore":
            name = req.get("name")
            if name not in self.plan["experiments"]:
                raise BadRequest(f"no experiment {name!r}")
            variants = req.get("variants") or []
            if any(v not in (self.plan.get("metric_variants") or {}) for v in variants):
                raise BadRequest("unknown metric variant")
            return ["rescore", name, *(["--variants", ",".join(variants)] if variants else [])], False
        if cmd == "review":
            picked = req.get("review_songs") or []
            train = set(self.train())
            if any(s not in train for s in picked) or len(picked) > 8:
                raise BadRequest("review: up to 8 train songs")
            overrides = [f"{o[1:]}.enabled=false" if o.startswith("-") else o for o in req.get("overrides") or []]
            if overrides:
                problems = self.pipeline(overrides)["problems"]     # builds, or BadRequest with the reason
                if problems:
                    raise BadRequest("this configuration does not run: " + "; ".join(problems))
            return ["review", *(["--songs", ",".join(picked)] if picked else []),
                    *(["--set", *overrides] if overrides else [])], False
        raise BadRequest("cmd: exp | tune | rescore | review")

    def start(self, req: dict) -> dict:
        from evaluation import jobs
        argv, exclusive = self.argv(req)
        try:
            run = jobs.start(self.results, argv, exclusive=exclusive)
        except SystemExit as e:
            raise BadRequest(str(e)) from None
        return {"pid": run["pid"], "log": os.path.relpath(run["log"], self.results), "command": run["command"]}

    def stop(self, now: bool) -> dict:
        from evaluation import jobs
        held = jobs.stop(self.results, now)
        if not held:
            raise BadRequest("no active run")
        return {"stopped": held.get("pid"), "now": now}


def _groups(candidate: str) -> list[str]:
    """The groups a tuning run searched (its candidate.yaml)."""
    import yaml
    try:
        with open(candidate, encoding="utf-8") as f:
            ev = (yaml.safe_load(f) or {}).get("evidence") or {}
        return [g.get("name") for g in ev.get("groups") or [] if isinstance(g, dict)]
    except (OSError, yaml.YAMLError):
        return []


def _ls(path: str) -> list[str]:
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def handler(bench: Workbench):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ultrasinger-ui"

        def log_message(self, fmt, *args):          # quiet: the terminal shows the address only
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass                    # the page moved on before the answer was ready: nobody to tell

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode(), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    return self._static("index.html")
                if re.fullmatch(r"/static/[\w.-]+", u.path):
                    return self._static(u.path.split("/")[-1])
                if u.path == "/api/state":
                    return self._json(bench.state())
                if u.path == "/api/plan":
                    return self._json(bench.plan_info())
                if u.path == "/api/plan/text":
                    return self._json(bench.plan_text())
                if u.path == "/api/notes":
                    return self._json(bench.notes())
                if u.path == "/api/songs":
                    return self._json(bench.songs())
                if u.path == "/api/lab":
                    return self._json(bench.lab())
                if u.path == "/api/lines":
                    return self._send(200, bench.lines(q.get("o", "[]"), q.get("pos", ""), q.get("step", "")).encode(),
                                      "text/html; charset=utf-8")
                if u.path == "/api/report/songs":
                    return self._json(bench.report_songs(q.get("path", "")))
                if u.path == "/api/song/runs":
                    return self._json(bench.song_runs(q.get("song", "")))
                if u.path == "/api/song/checkpoints":
                    return self._json(bench.song_checkpoints(q.get("song", ""), q.get("key", "")))
                if u.path == "/api/song/lines":
                    return self._send(200, bench.song_lines(q.get("song", ""), q.get("key", ""), q.get("pos", ""),
                                                            q.get("step", "")).encode(), "text/html; charset=utf-8")
                if u.path == "/api/file":
                    path = bench.inside(q.get("path", ""))
                    with open(path, "rb") as f:
                        return self._send(200, f.read(), TYPES.get(os.path.splitext(path)[1], "text/plain"))
                if u.path == "/api/log":
                    return self._send(200, bench.tail(q.get("path", ""), int(q.get("n", "200"))).encode(),
                                      "text/plain; charset=utf-8")
                self._json({"error": "not found"}, 404)
            except BadRequest as e:
                self._json({"error": str(e)}, 400)

        def do_POST(self):
            if self.headers.get("X-Ultrasinger") != "1":
                return self._json({"error": "missing X-Ultrasinger header"}, 403)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/api/start":
                    return self._json(bench.start(body))
                if self.path == "/api/stop":
                    return self._json(bench.stop(bool(body.get("now"))))
                if self.path == "/api/plan/check":
                    bench.plan_check(str(body.get("text") or ""))
                    return self._json({"ok": True})
                if self.path == "/api/plan/save":
                    return self._json(bench.plan_save(str(body.get("text") or ""), str(body.get("version") or "")))
                if self.path == "/api/plan/add":
                    return self._json(bench.plan_add(body))
                if self.path == "/api/tuning/group":
                    return self._json(bench.set_group(body))
                if self.path == "/api/lab/preview":
                    return self._json(bench.lab_preview(body))
                if self.path == "/api/lab/save":
                    return self._json(bench.lab_save(body))
                if self.path == "/api/songs/label":
                    return self._json(bench.songs_label(body))
                if self.path == "/api/songs/unburn":
                    return self._json(bench.songs_unburn())
                if self.path == "/api/songs/pool":
                    return self._json(bench.songs_pool(body))
                if self.path == "/api/notes":
                    return self._json(bench.save_notes(str(body.get("stage") or ""), str(body.get("text") or "")))
                if self.path == "/api/steps":
                    return self._json(bench.steps(body.get("overrides") or []))
                if self.path == "/api/pipeline":
                    return self._json(bench.pipeline(body.get("overrides") or []))
                self._json({"error": "not found"}, 404)
            except (BadRequest, ValueError) as e:
                self._json({"error": str(e)}, 400)

        def _static(self, name: str):
            path = os.path.join(STATIC, name)
            if not os.path.isfile(path):
                return self._json({"error": "not found"}, 404)
            with open(path, "rb") as f:
                self._send(200, f.read(), TYPES.get(os.path.splitext(name)[1], "application/octet-stream"))
    return Handler


def serve(plan: dict, port: int = 8765, open_browser: bool = False) -> ThreadingHTTPServer:
    """The server (not yet serving: call serve_forever)."""
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler(Workbench(plan)))
    if open_browser:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{httpd.server_port}/")).start()
    return httpd
