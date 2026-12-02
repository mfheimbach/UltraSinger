import json
import os
import sys
import threading
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluation import plan as plan_mod  # noqa: E402
from ui import server  # noqa: E402


@pytest.fixture()
def ui(tmp_path):
    plan = plan_mod.load()
    plan["evaluation"] = {**plan["evaluation"], "results": str(tmp_path)}
    (tmp_path / "reports" / "engines" / "20261202-0800").mkdir(parents=True)
    (tmp_path / "reports" / "engines" / "20261202-0800" / "summary.md").write_text("# Experiment engines\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "20261202-0801.html").write_text("<!DOCTYPE html><p>review</p>")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "20261202-0802-tune.log").write_text("2026-12-02T08:02:00.000+01:00 INFO    ultrasinger: hi\n")
    (tmp_path / "secret.txt").write_text("no")
    bench = server.Workbench(plan)
    bench._train = ["A - Song", "B - Song"]
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.handler(bench))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{httpd.server_port}", bench
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.read().decode()


def _post(url, body, header=True):
    req = urllib.request.Request(url, json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"X-Ultrasinger": "1"} if header else {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_pages_state_and_results(ui):
    base, _ = ui
    assert "UltraSinger workbench" in _get(base + "/")[1]
    assert _get(base + "/static/app.js")[0] == 200
    st = json.loads(_get(base + "/api/state")[1])
    assert st["active"] is None and st["runs"][0]["path"] == "runs/20261202-0802-tune.log"
    assert {r["kind"] for r in st["results"]} == {"experiment", "review"}
    assert "| 1 | 2 |" in _get(base + "/api/file?path=reports/engines/20261202-0800/summary.md")[1]
    assert "hi" in _get(base + "/api/log?path=runs/20261202-0802-tune.log&n=5")[1]
    info = json.loads(_get(base + "/api/plan")[1])
    assert "engines" in info["experiments"] and info["train"] == ["A - Song", "B - Song"]


@pytest.mark.parametrize("path", ["../../etc/passwd", "secret.txt", "/etc/hostname", "runs/../../x.md"])
def test_only_result_files_can_be_read(ui, path):
    base, _ = ui
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base + "/api/file?path=" + path)
    assert e.value.code == 400


def test_runs_are_started_only_as_validated_commands(ui, monkeypatch):
    base, _ = ui
    started = []
    monkeypatch.setattr("evaluation.jobs.start", lambda results, argv, exclusive=True: started.append((argv, exclusive))
                        or {"pid": 1, "log": os.path.join(results, "runs", "x.log"), "command": argv})
    assert _post(base + "/api/start", {"cmd": "exp", "name": "engines"}, header=False)[0] == 403
    assert _post(base + "/api/start", {"cmd": "exp", "name": "nope"})[0] == 400
    assert _post(base + "/api/start", {"cmd": "exp", "name": "engines", "songs": 7})[0] == 400
    assert _post(base + "/api/start", {"cmd": "rm", "name": "-rf"})[0] == 400
    assert _post(base + "/api/start", {"cmd": "review", "review_songs": ["Not - Train"]})[0] == 400
    assert _post(base + "/api/start", {"cmd": "exp", "name": "engines", "songs": 3})[0] == 200
    assert _post(base + "/api/start", {"cmd": "tune", "groups": ["ROSVOT settings", "note merging"], "songs": "15"})[0] == 200
    assert _post(base + "/api/start", {"cmd": "rescore", "name": "engines", "variants": ["no_text"]})[0] == 200
    assert started[0] == (["exp", "engines", "--songs", "3"], True)
    assert started[1] == (["tune", "--groups", "ROSVOT settings,note merging", "--with", "segment.game.use=segment.rosvot",
                           "--songs", "15"], True)
    assert started[2] == (["rescore", "engines", "--variants", "no_text"], False)
    assert _post(base + "/api/stop", {})[0] == 400                        # nothing active


def test_pipeline_view(ui):
    base, _ = ui
    code, out = _post(base + "/api/pipeline", {"overrides": []})
    assert code == 200 and not out["problems"]
    steps = {s["id"]: s for s in out["steps"]}
    assert steps["separate"]["gaps"][0]["status"] == "here"
    assert all(g["status"] == "no" for g in steps["separate"]["gaps"][1:])       # nothing runs without stems
    assert steps["separate.lead"]["enabled"] is False and steps["separate.lead"]["gaps"] is None
    assert steps["pitch.rmvpe"]["alternatives"] == ["pitch.rmvpe", "pitch.crepe", "pitch.fcpe"]
    assert "segment.contour" in steps["segment.game"]["alternatives"]            # declared in the config's space
    assert steps["notes.calibrate"]["alternatives"] == ["notes.calibrate"]       # a transform, not an engine
    assert "unused" in {g["status"] for g in steps["notes.merge"]["gaps"]}       # its syllables output is read by no one
    code, out = _post(base + "/api/pipeline", {"overrides": ["segment.game.use=segment.rosvot"]})
    seg = next(s for s in out["steps"] if s["id"] == "segment.game")             # the name overrides use stays
    assert seg["use"] == "segment.rosvot" and out["defaults"]["segment.game"]["use"] == "segment.game"
    assert _post(base + "/api/pipeline", {"overrides": ["nope.after=separate"]})[0] == 400
    code, out = _post(base + "/api/pipeline", {"overrides": ["tempo.before=separate"]})
    assert code == 200 and any(p.startswith("tempo:") for p in out["problems"])


@pytest.fixture()
def plan_copy(tmp_path):
    root = os.path.join(os.path.dirname(__file__), "..")
    for name in ("experiments.yaml", "config.yaml"):
        (tmp_path / name).write_text(open(os.path.join(root, name), encoding="utf-8").read(), encoding="utf-8")
    return tmp_path


def test_plan_text_check_save_and_add(ui, plan_copy):
    base, bench = ui
    bench.plan["plan_path"] = str(plan_copy / "experiments.yaml")
    r = json.loads(_get(base + "/api/plan/text")[1])
    text, ver = r["text"], r["version"]
    assert _post(base + "/api/plan/check", {"text": text})[0] == 200
    bad = text.replace("rosvot: [segment.game.use=segment.rosvot]", "rosvot: [segment.game.after=nowhere]")
    code, err = _post(base + "/api/plan/check", {"text": bad})
    assert code == 400 and "rosvot" in err["error"] and "nowhere" in err["error"]
    code, err = _post(base + "/api/plan/check", {"text": text.replace("experiments:", "experiments: [")})
    assert code == 400 and "line" in err["error"]
    code, added = _post(base + "/api/plan/add", {"text": text, "experiment": "engines", "name": "late_rosvot",
                                                 "overrides": ["segment.game.use=segment.rosvot", "segment.game.after=notes.from_pitch"]})
    assert code == 200
    new = added["text"]
    assert "late_rosvot: [segment.game.use=segment.rosvot, segment.game.after=notes.from_pitch]" in new
    assert [line for line in new.splitlines() if "late_rosvot" not in line] == text.splitlines()   # comments and layout kept
    assert _post(base + "/api/plan/add", {"text": new, "experiment": "engines", "name": "late_rosvot", "overrides": []})[0] == 400
    assert _post(base + "/api/plan/save", {"text": bad, "version": ver})[0] == 400                 # checked first
    assert _post(base + "/api/plan/save", {"text": new, "version": "stale"})[0] == 400             # changed elsewhere
    code, saved = _post(base + "/api/plan/save", {"text": new, "version": ver})
    assert code == 200 and (plan_copy / "experiments.yaml").read_text() == new
    kept = os.listdir(os.path.join(bench.results, "plans"))
    assert len(kept) == 1 and open(os.path.join(bench.results, "plans", kept[0])).read() == text
    assert "late_rosvot" in json.loads(_get(base + "/api/plan")[1])["experiments"]["engines"]["configs"]
    assert bench.plan["evaluation"]["results"] == bench.results


def test_bench_runs_a_configuration_reviews_overrides_and_lists_tuned_groups(ui, monkeypatch):
    base, bench = ui
    started = []
    monkeypatch.setattr("evaluation.jobs.start", lambda results, argv, exclusive=True: started.append(argv)
                        or {"pid": 1, "log": os.path.join(results, "runs", "x.log"), "command": argv})
    assert _post(base + "/api/start", {"cmd": "exp", "name": "engines", "configs": ["rosvot"], "songs": "3"})[0] == 200
    assert started[-1] == ["exp", "engines", "--configs", "rosvot", "--songs", "3"]
    assert _post(base + "/api/start", {"cmd": "exp", "name": "engines", "configs": ["nope"]})[0] == 400
    assert _post(base + "/api/start", {"cmd": "review", "overrides": ["-notes.merge", "notes.calibrate.offset=-0.2"]})[0] == 200
    assert started[-1] == ["review", "--set", "notes.merge.enabled=false", "notes.calibrate.offset=-0.2"]   # no "-x" for argparse
    code, err = _post(base + "/api/start", {"cmd": "review", "overrides": ["tempo.before=separate"]})
    assert code == 400 and "does not run" in err["error"]
    run = os.path.join(bench.results, "tuning", "20261202-0900-3songs")
    os.makedirs(run)
    open(os.path.join(run, "report.md"), "w").write("# Tuning\n")
    open(os.path.join(run, "candidate.yaml"), "w").write("evidence:\n  groups:\n  - {name: note timing, adopted: []}\n")
    t = next(r for r in json.loads(_get(base + "/api/state")[1])["results"] if r["kind"] == "tuning")
    assert t["groups"] == ["note timing"] and t["songs"] == 3
