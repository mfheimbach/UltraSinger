"""us queue: chains run in order, a failed step skips the rest of its chain only, bad lines are refused."""
import pytest

from evaluation import queue


def write(tmp_path, text):
    p = tmp_path / "q.yaml"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_chains_stop_at_a_failure_items_go_on(tmp_path):
    q = write(tmp_path, '- [exp engines --songs 3, exp engines --songs 15]\n'
                        '- tune --groups "note merging" --songs 15\n'
                        '- [rescore engines, exp engines --songs 15]\n')
    ran = []

    def runner(argv):
        ran.append(" ".join(argv))
        return 1 if argv[0] == "tune" or argv == ["exp", "engines", "--songs", "3"] else 0
    assert queue.run(q, str(tmp_path / "results"), runner=runner) == 1
    assert ran == ["exp engines --songs 3", "tune --groups note merging --songs 15", "rescore engines", "exp engines --songs 15"]
    summary = next((tmp_path / "results" / "queue").glob("*.md")).read_text()
    assert "skipped (an earlier step failed)" in summary and summary.count("| ok |") == 2


def test_a_stop_ends_the_queue(tmp_path):
    q = write(tmp_path, "- exp engines --songs 3\n- exp engines --songs 15\n")
    ran = []

    def runner(argv):
        ran.append(argv)
        raise KeyboardInterrupt
    assert queue.run(q, str(tmp_path), runner=runner) == 130 and len(ran) == 1


def test_only_long_runs_that_parse(tmp_path):
    with pytest.raises(SystemExit):
        queue.load(write(tmp_path, "- cache --clear\n"))
    with pytest.raises(SystemExit):
        queue.load(write(tmp_path, "- exp engines --no-such-flag\n"))
    assert queue.load(write(tmp_path, "- us exp engines --songs 3\n")) == [[["exp", "engines", "--songs", "3"]]]


def test_every_kept_queue_is_valid(tmp_path):
    import glob
    import os

    from evaluation import plan as plan_mod
    files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "queues", "*.yaml")))
    assert files
    for path in files:
        assert queue.run(path, str(tmp_path), dry=True, plan=plan_mod.load()) == 0, os.path.basename(path)


def test_names_the_plan_does_not_know_are_refused_before_anything_runs(tmp_path):
    from evaluation import plan as plan_mod
    p = plan_mod.load()
    for line in ('tune --groups "no such group"', 'exp no_such_experiment',
                 'tune --groups "segmentation with edges (ROSVOT)" --songs 3'):     # needs its --with
        with pytest.raises(SystemExit):
            queue.check(queue.load(write(tmp_path, f"- {line}\n")), p)


# ---- real processes: a fake `us` that behaves like a step (finishes its songs on a signal, then exits 130)

FAKE_US = r'''
import os, signal, sys, time
cmd, name = sys.argv[1], sys.argv[2]
out = os.environ["FAKE_OUT"]
open(os.path.join(out, f"start-{name}"), "w").write(os.environ.get("ULTRASINGER_RUN_LOG", ""))
if name.startswith("fail"):
    sys.exit(3)
if name in ("slow", "stubborn"):
    hits = []
    def handler(signum, frame):
        hits.append(signum)
        if name == "stubborn" and len(hits) == 1:
            return                                  # ignores the first stop, keeps "computing"
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
    t0 = time.time()
    while not hits and time.time() - t0 < 30:
        time.sleep(0.05)
    if name == "stubborn":
        time.sleep(30)
    time.sleep(0.3)                                 # finishing the running songs, saving
    open(os.path.join(out, f"saved-{name}"), "w").write(str(hits))
    sys.exit(130)
sys.exit(0)
'''


def start_queue(tmp_path, items, results=None):
    import os
    import subprocess
    import sys
    fake = tmp_path / "fake_us.py"
    fake.write_text(FAKE_US)
    qfile = write(tmp_path, "".join(f"- {x}\n" for x in items))
    results = results or str(tmp_path / "results")
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    code = (f"import sys; sys.path.insert(0, {src!r}); from evaluation import queue; "
            f"queue.us_command = lambda: [sys.executable, {str(fake)!r}]; "
            f"sys.exit(queue.run({qfile!r}, {results!r}, poll=0.1))")
    env = {**os.environ, "FAKE_OUT": str(tmp_path), "ULTRASINGER_RUN_LOG": "/leaked/from/the/queue.log"}
    return subprocess.Popen([sys.executable, "-c", code], env=env, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), results


def wait_for(path, seconds=10.0):
    import time
    t0 = time.time()
    while not path.exists():
        assert time.time() - t0 < seconds, f"{path.name} never appeared"
        time.sleep(0.05)


def summary(results):
    import pathlib
    return next((pathlib.Path(results) / "queue").glob("*.md")).read_text()


def test_real_steps_exit_codes_and_a_clean_environment(tmp_path):
    p, results = start_queue(tmp_path, ["exp ok", "exp fail", "[exp fail2, exp never]"])
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 1, out
    s = summary(results)
    assert "failed (exit 3)" in s and "skipped (an earlier step failed)" in s and "| ok |" in s
    assert (tmp_path / "start-ok").read_text() == ""          # the queue's run log does not leak into a step
    assert not (tmp_path / "start-never").exists()


def test_ctrl_c_lets_the_step_save_then_ends_the_queue(tmp_path):
    import os
    import signal
    p, results = start_queue(tmp_path, ["exp slow", "exp ok"])
    wait_for(tmp_path / "start-slow")
    os.killpg(p.pid, signal.SIGINT)                            # what Ctrl-C in the terminal does
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 130, out
    assert (tmp_path / "saved-slow").exists()                  # the step finished its songs and saved
    assert not (tmp_path / "start-ok").exists() and "| stopped |" in summary(results)


def test_sigterm_to_the_queue_is_passed_on_gently(tmp_path):
    import os
    import signal
    p, results = start_queue(tmp_path, ["exp slow", "exp ok"])
    wait_for(tmp_path / "start-slow")
    os.kill(p.pid, signal.SIGTERM)                             # only the queue gets it
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 130, out
    assert (tmp_path / "saved-slow").read_text() == str([int(signal.SIGTERM)])
    assert not (tmp_path / "start-ok").exists()


def test_a_second_ctrl_c_kills_a_step_that_does_not_stop(tmp_path):
    import os
    import signal
    import time
    p, results = start_queue(tmp_path, ["exp stubborn", "exp ok"])
    wait_for(tmp_path / "start-stubborn")
    os.killpg(p.pid, signal.SIGINT)
    time.sleep(0.5)
    t0 = time.time()
    os.killpg(p.pid, signal.SIGINT)
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 130 and time.time() - t0 < 10, out
    assert not (tmp_path / "saved-stubborn").exists() and not (tmp_path / "start-ok").exists()


def test_waits_for_another_run_and_a_second_queue_waits_behind_the_first(tmp_path):
    import json
    import os
    import subprocess
    import sys
    import time
    results = tmp_path / "results"
    results.mkdir()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
    (results / "run.lock").write_text(json.dumps({"pid": other.pid, "command": ["exp", "x"], "started": "now"}))
    p, _ = start_queue(tmp_path, ["exp slow"], str(results))
    time.sleep(0.8)
    assert not (tmp_path / "start-slow").exists()             # still waiting for the other run
    second, _ = start_queue(tmp_path, ["exp ok"], str(results))
    time.sleep(0.8)
    assert second.poll() is None and not (tmp_path / "start-ok").exists()   # waits behind the first queue
    other.wait()
    wait_for(tmp_path / "start-slow")                          # the lock's owner ended: the queue goes on
    assert not (tmp_path / "start-ok").exists()
    os.killpg(p.pid, __import__("signal").SIGINT)
    p.communicate(timeout=30)
    out2, _ = second.communicate(timeout=30)                  # the first ended: the second runs its items
    assert second.returncode == 0 and "waiting for the queue that runs now" in out2, out2
    assert (tmp_path / "start-ok").exists()
    assert not (results / "queue" / "queue.lock").exists()     # released after both


def test_two_quick_ctrl_cs_kill_the_step_and_end_the_queue(tmp_path):
    """The second Ctrl-C right after the first (while the queue prints its stop message) must not slip past
    the queue: that left the step running on its own."""
    import os
    import signal
    import time
    for _ in range(3):
        d = tmp_path / str(time.monotonic_ns())
        d.mkdir()
        p, _ = start_queue(d, ["exp stubborn", "exp ok"])
        wait_for(d / "start-stubborn")
        os.killpg(p.pid, signal.SIGINT)
        time.sleep(0.05)                # a fast double Ctrl-C (signals within microseconds merge into one)
        os.killpg(p.pid, signal.SIGINT)
        out, _ = p.communicate(timeout=20)
        assert p.returncode == 130, out
        assert not (d / "start-ok").exists()


def test_follow_shows_a_running_queue_also_in_a_step_without_a_run(tmp_path):
    """A queue's training step holds no run lock: us follow used to say "no run active" and show an old log."""
    import io
    import subprocess
    import sys

    from evaluation import jobs
    results = tmp_path / "results"
    (results / "queue").mkdir(parents=True)
    out_file = results / "queue" / "20261217-112256.out"
    with open(out_file, "w") as f:
        p = subprocess.Popen([sys.executable, "-c",
                              "import time; print('epoch 1/30', flush=True); time.sleep(1); print('learning curve: done', flush=True)"],
                             stdout=f, stderr=subprocess.STDOUT)
    (results / "queue" / "queue.lock").write_text(str(p.pid))
    buf = io.StringIO()
    assert jobs.follow(str(results), poll=0.05, out=buf) == 0
    p.wait()
    text = buf.getvalue()
    assert f"following the queue (pid {p.pid})" in text and "epoch 1/30" in text and "learning curve: done" in text
    assert "queue finished" in text
