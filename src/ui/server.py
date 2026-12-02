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
    POST /api/pipeline       {overrides}: the step list with valid positions, engines, problems
    POST /api/start {...}    start exp | tune | rescore | review (validated against the plan)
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

        def add(kind, name, rel):
            p = os.path.join(r, rel)
            if os.path.isfile(p):
                found.append({"kind": kind, "name": name, "path": rel, "time": os.path.getmtime(p)})
        for exp in _ls(os.path.join(r, "reports")):
            for run in _ls(os.path.join(r, "reports", exp)):
                add("experiment", f"{exp} · {run}", f"reports/{exp}/{run}/summary.md")
        for run in _ls(os.path.join(r, "tuning")):
            add("tuning", run, f"tuning/{run}/report.md")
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
        exps = {n: {"songs": s.get("songs"), "configs": list((s.get("configs") or {}).keys()),
                    "overrides": {k: list(v or []) for k, v in (s.get("configs") or {}).items()},
                    "reference": s.get("reference"), "report": s.get("report")} for n, s in p["experiments"].items()}
        groups = [{"name": g["name"], "params": g["params"], "with": g.get("with") or []} for g in p["tuning"]["groups"]]
        return {"experiments": exps, "groups": groups, "metric_variants": p.get("metric_variants") or {},
                "metrics": p["metrics"], "objective": p["objective"], "songs_choices": list(SONGS_CHOICES),
                "tuning_songs": p["tuning"]["songs"].get("n"), "train": self.train()}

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

    def pipeline(self, overrides: list) -> dict:
        """The configuration's step list with the plan's evaluation overrides and these on top."""
        import pipeline.stages  # noqa: F401  (registers the stages)
        from evaluation.plan import INITIAL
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
            return ["exp", name, *size], True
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
            return ["review", *(["--songs", ",".join(picked)] if picked else [])], False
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
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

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
