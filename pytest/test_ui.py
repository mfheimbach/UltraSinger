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
    plan["songs"] = {**plan["songs"], "labels": str(tmp_path / "labels.yaml")}       # never the local labels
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
    for js in ("main", "api", "state", "overrides", "pipeline", "configuration", "stage", "runs", "sheet", "measure", "songs", "lab", "nav", "split"):
        assert _get(base + f"/static/{js}.js")[0] == 200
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
    assert _post(base + "/api/start", {"cmd": "rescore", "name": "engines", "variants": ["note_score"]})[0] == 200
    assert started[0] == (["exp", "engines", "--songs", "3"], True)
    assert started[1] == (["tune", "--groups", "ROSVOT settings,note merging", "--with", "segment.game.use=segment.rosvot",
                           "--songs", "15"], True)
    assert started[2] == (["rescore", "engines", "--variants", "note_score"], False)
    assert _post(base + "/api/stop", {})[0] == 400                        # nothing active


def test_pipeline_view(ui):
    base, _ = ui
    code, out = _post(base + "/api/pipeline", {"overrides": []})
    assert code == 200 and not out["problems"]
    steps = {s["id"]: s for s in out["steps"]}
    assert steps["separate"]["gaps"][0]["status"] == "here"
    assert {g["status"] for g in steps["separate"]["gaps"][1:]} == {"no", "stuck"}   # nothing runs without stems
    groups = {g["family"]: g for g in out["groups"]}                             # families stick together
    assert groups["syllables"]["members"] == ["syllables.hyphenate", "syllables.silence_split", "syllables.trim_overlaps",
                                              "syllables.snap_beats"]
    assert groups["separate"]["members"] == ["separate", "separate.lead"]        # a disabled member still belongs
    notes = steps["notes.calibrate"]["gaps"]
    assert all(g["status"] == "stuck" for g in notes[:12]) and "stays with the notes group" in notes[0]["why"]
    assert steps["key"]["gaps"][7]["status"] == "stuck" and "split the syllables group" in steps["key"]["gaps"][7]["why"]
    assert any(g["status"] == "ok" for g in groups["syllables"]["gaps"])         # the group moves as a whole
    modules = {m["use"]: m for m in out["modules"]}                              # optional modules, insertable
    assert "write.midi" in modules and "pitch.crepe" not in modules              # engines are swapped, not added
    assert any(g["status"] == "ok" for g in modules["write.midi"]["gaps"])
    assert "lyrics.lrclib" not in modules and steps["lyrics.lrclib"]["enabled"] is False   # a step, off (lyrics first)
    code, out = _post(base + "/api/pipeline", {"overrides": ["lyrics.lrclib.enabled=true", "lyrics.lrclib.after=prepare",
                                                             "transcribe.whisper.use=words.align_text"]})
    assert code == 200 and not out["problems"]                                   # known lyrics in place of transcription
    assert steps["separate.lead"]["enabled"] is False and steps["separate.lead"]["gaps"] is None
    assert steps["pitch.rmvpe"]["alternatives"] == ["pitch.rmvpe", "pitch.crepe", "pitch.fcpe"]
    assert "segment.contour" in steps["segment.game"]["alternatives"]            # declared in the config's space
    assert steps["notes.calibrate"]["alternatives"] == ["notes.calibrate"]       # a transform, not an engine
    assert not out["notes"]                                                      # notes.merge's side output (syllables) is no "no effect"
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
    assert code == 200, added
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


def test_tuning_ranges_and_stops_go_to_the_plan(ui, plan_copy):
    base, bench = ui
    bench.plan["plan_path"] = str(plan_copy / "experiments.yaml")
    g = next(x for x in json.loads(_get(base + "/api/plan")[1])["groups"] if x["name"] == "note timing")
    assert g["config_spaces"]["notes.calibrate.offset"] == {"low": -0.35, "high": 0.06} and g["spaces"] == {}
    req = {"name": "note timing", "trials": 30, "patience": 12,
           "spaces": {"notes.calibrate.offset": {"low": -0.5, "high": 0.0}, "notes.calibrate.end_extension": [-0.2, -0.1, 0.0]}}
    assert _post(base + "/api/tuning/group", req)[0] == 200
    text = (plan_copy / "experiments.yaml").read_text()
    assert "      notes.calibrate.offset: {low: -0.5, high: 0.0}\n      notes.calibrate.end_extension: [-0.2, -0.1, 0.0]\n" in text
    g = next(x for x in bench.plan["tuning"]["groups"] if x["name"] == "note timing")
    assert g["trials"] == 30 and g["patience"] == 12 and g["spaces"]["notes.calibrate.end_extension"] == [-0.2, -0.1, 0.0]
    from evaluation.tuning import dims_of, patience
    from pipeline import config
    dims = {d.key: d for d in dims_of(config.with_steps(bench.plan["config"], g.get("with")), g["params"], g["spaces"])}
    assert (dims["notes.calibrate.offset"].low, dims["notes.calibrate.offset"].high) == (-0.5, 0.0)
    assert dims["notes.calibrate.end_extension"].choices == [-0.2, -0.1, 0.0]
    assert patience(bench.plan["tuning"], 2, g) == 12
    bad = dict(req, spaces={"notes.calibrate.offset": {"low": 1, "high": 0}})
    code, err = _post(base + "/api/tuning/group", bad)
    assert code == 400 and "low < high" in err["error"]
    assert _post(base + "/api/tuning/group", dict(req, spaces={"prepare.denoise": [True]}))[0] == 400   # not its parameter
    assert _post(base + "/api/tuning/group", {"name": "note timing"})[0] == 200                          # back to the defaults
    g = next(x for x in bench.plan["tuning"]["groups"] if x["name"] == "note timing")
    assert "spaces" not in g and "trials" not in g and "patience" not in g
    assert len(os.listdir(os.path.join(bench.results, "plans"))) == 2                                    # every save kept the old file


def test_checkpoints_say_where_a_step_is_compared_to_the_chart(ui):
    base, _ = ui
    code, out = _post(base + "/api/pipeline", {"overrides": []})
    ck = out["checkpoints"]["steps"]
    assert ck["notes.calibrate"] == {"direct": ["notes"], "via": [], "mode": "alone"}       # tune alone
    assert ck["tempo"]["mode"] == "together" and ck["tempo"]["via"][0] == {"step": "notes.merge", "artifact": "notes"}
    assert ck["key"]["via"][0]["step"] == "notes.quantize_key"                             # explore with it
    assert ck["separate"]["mode"] == "together" and {"step": "pitch.rmvpe", "artifact": "pitch"} in ck["separate"]["via"]
    markers = {(m["after"], m["artifact"]): m["measured"] for m in out["checkpoints"]["markers"]}
    assert markers[("write.conventions", "file.txt")] is True and markers[("pitch.rmvpe", "pitch")] is True   # us exp --steps
    assert "separate.lead" not in ck                                                       # switched off: not analysed
    code, out = _post(base + "/api/pipeline", {"overrides": ["lyrics.lrclib.enabled=true"]})
    assert out["checkpoints"]["steps"]["lyrics.lrclib"]["mode"] == "alone"                 # lyrics vs the chart's text


def test_module_notes_are_files_next_to_the_plan(ui, plan_copy):
    base, bench = ui
    bench.plan["plan_path"] = str(plan_copy / "experiments.yaml")
    assert json.loads(_get(base + "/api/notes")[1]) == {}
    assert _post(base + "/api/notes", {"stage": "notes.merge", "text": "On since 2026-11-30.\n\nMore."})[0] == 200
    assert (plan_copy / "docs" / "modules" / "notes.merge.md").read_text() == "On since 2026-11-30.\n\nMore.\n"
    assert json.loads(_get(base + "/api/notes")[1]) == {"notes.merge": "On since 2026-11-30.\n\nMore.\n"}
    assert _post(base + "/api/notes", {"stage": "../etc/passwd", "text": "x"})[0] == 400
    assert _post(base + "/api/notes", {"stage": "notes.merge", "text": "  "})[0] == 200          # empty: removed
    assert not (plan_copy / "docs" / "modules" / "notes.merge.md").exists()


def test_lines_of_a_step_are_served_from_the_store(ui):
    import urllib.parse
    base, _ = ui
    code, page = _get(base + "/api/lines?o=" + urllib.parse.quote("[]") + "&pos=4&step=syllables.hyphenate")
    assert code == 200 and "No stored lines for syllables.hyphenate" in page and "Measure it" in page
    for bad in ("o=notjson&pos=1&step=x", "o=%5B%5D&pos=x&step=x", "o=%5B1%5D&pos=1&step=x", "o=%5B%5D&pos=1&step="):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base + "/api/lines?" + bad)
        assert e.value.code == 400


def test_songs_labels_pool_and_picked_runs(ui, tmp_path, monkeypatch):
    from evaluation import labels
    from evaluation import songs as S
    from evaluation.songs import Catalog, Song
    base, bench = ui
    bench.plan["songs"] = {**bench.plan["songs"], "catalog": str(tmp_path / "catalog.yaml"), "labels": str(tmp_path / "labels.yaml")}
    cat = Catalog(tuple((Song(f"A{i} - S", f"/x/{i}.txt", "E1", "English"), "E1") for i in range(20)), (), frozenset({"A1 - S"}), (), "/pool")
    monkeypatch.setattr(S, "catalog", lambda path: cat)
    code, page = _get(base + "/api/songs")
    t = json.loads(page)
    assert code == 200 and t["pool"] == "/pool" and sum(t["counts"].values()) == 20 and t["burned"] == 1
    train = [r["name"] for r in t["songs"] if r["split"] == "train"]
    assert _post(base + "/api/songs/label", {"names": train[:1], "label": "hard"})[0] == 200
    assert labels.load(str(tmp_path / "labels.yaml"))["songs"][train[0]]["by"] == "hand"
    assert _post(base + "/api/songs/label", {"names": train[:1], "label": "nope"})[0] == 400
    assert _post(base + "/api/songs/unburn", {})[1] == {"unburned": 1}
    assert _post(base + "/api/songs/pool", {"path": str(tmp_path / "nope")})[0] == 400
    bench._train = None
    started = []
    monkeypatch.setattr("evaluation.jobs.start", lambda results, argv, exclusive: started.append(argv) or {"pid": 1, "command": argv, "log": str(tmp_path / "x.log")})
    exp = next(n for n, x in bench.plan["experiments"].items() if x.get("configs"))
    assert _post(base + "/api/start", {"cmd": "exp", "name": exp, "pick": train[1:3], "steps": True})[0] == 200
    assert started[-1][-4:] == ["--pick", train[1], "--pick", train[2]]
    assert _post(base + "/api/start", {"cmd": "exp", "name": exp, "pick": [train[0]]})[0] == 400        # hard now: not train


def test_the_metric_lab_endpoints(ui, tmp_path):
    import shutil

    from evaluation import textmetrics as tm
    base, bench = ui
    shutil.copytree(tm.WORKSPACE, tmp_path / "text")
    bench.plan["metrics_path"] = str(tmp_path / "text")
    code, page = _get(base + "/api/lab")
    d = json.loads(page)
    assert code == 200 and d["order"][:3] == ["parse.py", "pair.py", "grade.py"] and "words_text" in d["metrics"]
    assert d["error"] is None and all(c["ok"] for c in d["checks"])
    code, r = _post(base + "/api/lab/preview", {"files": d["files"], "metric": "words_text", "overrides": [], "pos": 0, "step": "x"})
    assert code == 200 and "Measure it first" in r["error"]
    bad = dict(d["files"], **{"pair.py": "def x(:\n"})
    code, r = _post(base + "/api/lab/preview", {"files": bad, "metric": "words_text", "overrides": [], "pos": 0, "step": "x"})
    assert r["file"] == "pair.py" and r["line"] == 1 and "SyntaxError" in r["error"]
    assert _post(base + "/api/lab/preview", {"files": {}, "metric": "m", "overrides": [], "pos": "x", "step": "x"})[0] == 400
    code, r = _post(base + "/api/lab/save", {"files": bad, "version": d["version"]})
    assert code == 400 and "pair.py:1" in r["error"]
    edited = dict(d["files"], **{"grade.py": d["files"]["grade.py"] + "\n"})
    code, r = _post(base + "/api/lab/save", {"files": edited, "version": d["version"]})
    assert code == 200 and (tmp_path / "text" / "grade.py").read_text(encoding="utf-8") == edited["grade.py"]
    assert bench.plan["metrics"]["text"]["names"] == sorted(d["metrics"])


def test_stored_steps_are_scored_again_in_the_background(ui, monkeypatch):
    import time

    from evaluation import restep, steps_report
    base, bench = ui
    todo, done = [("A - Song", "g", "k", ""), ("B - Song", "g", "k", "")], []
    monkeypatch.setattr(restep, "pending", lambda plan, ov: [x for x in todo if x not in done])
    monkeypatch.setattr(restep, "score", lambda plan, item: (time.sleep(0.3), done.append(item)))
    monkeypatch.setattr(steps_report, "summary", lambda plan, ov: {"songs": [s for s, *_ in done]})
    code, r = _post(base + "/api/steps", {"overrides": []})
    assert code == 200 and r["rescoring"] == {"done": 0, "total": 2}           # answered at once, not after
    for _ in range(50):
        time.sleep(0.1)
        code, r = _post(base + "/api/steps", {"overrides": []})
        if "rescoring" not in r:
            break
    assert r["songs"] == ["A - Song", "B - Song"] and "rescoring" not in r


def test_a_songs_runs_and_lines_from_a_report(ui, monkeypatch):
    import urllib.parse
    base, bench = ui
    calls = []
    monkeypatch.setattr("evaluation.song_runs.report_songs", lambda plan, d: calls.append(d) or {"songs": []})
    monkeypatch.setattr("evaluation.song_runs.song_runs", lambda plan, s: {"song": s, "runs": []})
    monkeypatch.setattr("evaluation.lines.build_run", lambda plan, s, k, p, st: f"<p>{s} {k} {p} {st}</p>")
    monkeypatch.setattr("evaluation.lines.checkpoints", lambda plan, s, k: [{"position": None, "step": "write", "artifact": "file.txt"}])
    code, body = _get(base + "/api/report/songs?path=reports/engines/20261202-0800/summary.md")
    assert code == 200 and calls and calls[0].endswith(os.path.join("engines", "20261202-0800"))
    assert json.loads(_get(base + "/api/song/runs?song=A%20-%20Song")[1])["song"] == "A - Song"
    assert "file.txt" in _get(base + "/api/song/checkpoints?song=A&key=abcdef12")[1]
    q = urllib.parse.urlencode({"song": "A - Song", "key": "abcdef1234", "pos": "5", "step": "syllables.split"})
    assert _get(base + "/api/song/lines?" + q)[1] == "<p>A - Song abcdef1234 5 syllables.split</p>"
    assert _get(base + "/api/song/lines?song=A&key=abcdef1234")[1] == "<p>A abcdef1234 None None</p>"
    for bad in ("/api/song/lines?song=A&key=../x", "/api/song/lines?song=A&key=abcdef12&pos=x",
                "/api/report/songs?path=runs/20261202-0802-tune.log", "/api/report/songs?path=../secret.txt"):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base + bad)
        assert e.value.code == 400
