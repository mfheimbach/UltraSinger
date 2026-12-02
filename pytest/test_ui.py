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
