"""Stage workers (pipeline.workers): persistence, recycling, crash retry, timeouts, same results."""

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import worker_stages  # noqa: E402,F401
from pipeline import workers  # noqa: E402
from pipeline.core import Context, Pipeline, StepSpec  # noqa: E402

S = {"isolate": "all", "recycle_calls": 3, "memory_growth": 1.5, "gpu_share": 0.9, "cpu_workers": 1, "ram_share": 0.8,
     "timeout": {"factor": 20, "min_s": 1, "first_call_s": 2}}


def _run(use, tmp, settings=S, **params):
    p = Pipeline([StepSpec(use=use, params=params)], runner=settings)
    return p.run(Context(cache_dir=tmp, output_dir=tmp, verbose=False), {"text": "x"})["pid"]


@pytest.fixture(autouse=True)
def _clean():
    yield
    workers.shutdown()


def test_worker_persists_then_recycles_after_n_calls():
    with tempfile.TemporaryDirectory() as tmp:
        pids = [_run("test.w.pid", tmp) for _ in range(4)]
    assert pids[0] != os.getpid()
    assert pids[0] == pids[1] == pids[2] != pids[3]       # 3 calls, then a fresh worker


def test_hard_crash_is_retried_once_in_a_fresh_worker():
    with tempfile.TemporaryDirectory() as tmp:
        pid = _run("test.w.crash_once", tmp, marker=os.path.join(tmp, "m"))
        assert pid != os.getpid()


def test_exception_in_stage_is_raised_with_its_traceback():
    with tempfile.TemporaryDirectory() as tmp, pytest.raises(RuntimeError, match="boom in the stage"):
        _run("test.w.fail", tmp)


def test_hung_call_is_killed_at_the_timeout():
    with tempfile.TemporaryDirectory() as tmp, pytest.raises(workers.StageTimeout):
        _run("test.w.sleep", tmp, seconds=30)


def test_memory_growth_recycles_the_worker():
    many = {**S, "recycle_calls": 100}
    with tempfile.TemporaryDirectory() as tmp:
        pids = [_run("test.w.grow", tmp, many) for _ in range(5)]
    assert len(set(pids)) > 1     # baseline = RSS after the first call; +200 MB per call passes 1.5x


def test_runner_settings_are_required_for_gpu_stages_on_cuda():
    class St:
        id, gpu_model = "x", True
    ctx = Context(cache_dir="/tmp", output_dir="/tmp", device="cuda")
    with pytest.raises(ValueError, match="runner"):
        workers.isolated(St, ctx, None)
    with pytest.raises(ValueError, match="missing"):
        workers.check_settings({"isolate": "gpu"})


def test_cpu_pool_is_capped_by_measured_worker_memory(monkeypatch):
    import psutil
    from types import SimpleNamespace
    r = object.__new__(workers.Runner)
    r.s = {"cpu_workers": 64, "ram_share": 0.5}
    r.cpu_busy = set()
    r.cpu_idle = []
    assert r.cpu_cap() == 1                      # nothing measured yet: one worker
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=8 * 2**30))
    r.cpu_idle = [SimpleNamespace(base_rss=1024.0)]   # 1 GB per worker, 4 GB allowed
    assert r.cpu_cap() == 4


def test_workers_serve_batch_after_batch_like_the_engine():
    """Regression (2026-12-01): the engine drives each batch of songs from a thread pool that ends with
    the batch. Workers were tied to the thread that started them (PR_SET_PDEATHSIG) and got SIGTERM
    when it ended, so the next batch failed with 'worker died (exit code -15)'."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    two = {**S, "recycle_calls": 100, "cpu_workers": 2}
    with tempfile.TemporaryDirectory() as tmp:
        batches = []
        for _ in range(3):
            with ThreadPoolExecutor(2) as ex:                 # ends with the batch, as in Engine.evaluate
                batches.append(set(ex.map(lambda _: _run("test.w.pid", tmp, two), range(4))))
            time.sleep(0.3)                                   # the batch's threads are gone
        used = set().union(*batches)
        assert len(used) <= 2                                 # the same (at most 2) workers throughout
        assert all(os.path.exists(f"/proc/{p}") for p in used)


def test_other_runner_settings_never_stop_busy_workers():
    import threading
    import time
    with tempfile.TemporaryDirectory() as tmp:
        th = threading.Thread(target=_run, args=("test.w.sleep", tmp), kwargs={"seconds": 1.0})
        th.start()
        time.sleep(0.5)                                       # the call is running in a worker
        with pytest.raises(RuntimeError, match="runner settings changed"):
            workers._runner({**S, "recycle_calls": 7})
        th.join()
        assert workers._runner({**S, "recycle_calls": 7})     # idle: replacing is fine


def test_workers_end_when_the_runner_process_dies():
    import subprocess
    import time
    here = os.path.dirname(os.path.abspath(__file__))
    code = ("import os, sys, tempfile; sys.path[:0] = [%r, %r]\n"
            "import worker_stages\nfrom pipeline.core import Context, Pipeline, StepSpec\n"
            "S = %r\nt = tempfile.mkdtemp()\n"
            "p = Pipeline([StepSpec(use='test.w.pid')], runner=S)\n"
            "print(p.run(Context(cache_dir=t, output_dir=t, verbose=False), {'text': 'x'})['pid'], flush=True)\n"
            "os._exit(0)\n") % (here, os.path.join(os.path.dirname(here), "src"), {**S, "recycle_calls": 100})
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    pid = int(out.stdout.strip().splitlines()[-1])
    from evaluation.jobs import _alive
    deadline = time.time() + 5                            # no atexit ran: the worker notices by itself
    while _alive(pid) and time.time() < deadline:
        time.sleep(0.1)
    assert not _alive(pid)


def test_shutdown_stops_every_worker_at_once():
    import time
    from concurrent.futures import ThreadPoolExecutor
    two = {**S, "recycle_calls": 100, "cpu_workers": 2}
    with tempfile.TemporaryDirectory() as tmp:
        with ThreadPoolExecutor(2) as ex:
            pids = set(ex.map(lambda _: _run("test.w.sleep", tmp, two, seconds=0.3), range(2)))
        procs = [w.proc for w in workers._RUNNER.workers.values()]
        t = time.time()
        workers.shutdown()
        assert time.time() - t < 5 and not any(p.is_alive() for p in procs) and pids


def _run_cuda(use, tmp, **params):
    p = Pipeline([StepSpec(use=use, params=params)], runner=S)
    return p.run(Context(cache_dir=tmp, output_dir=tmp, verbose=False, device="cuda"), {"text": "x"})["pid"]


def test_out_of_gpu_memory_is_retried_once_with_the_card_to_itself():
    """Idle GPU workers are budgeted by what they hold after a call, not by a stage's peak: an
    out-of-memory error gets one retry with every other GPU worker stopped (same device, same result)."""
    with tempfile.TemporaryDirectory() as tmp:
        other = workers._runner(S)._gpu_worker(type("St", (), {"name": "test.w.other"}), Context(
            cache_dir=tmp, output_dir=tmp, verbose=False, device="cuda"))
        pid = _run_cuda("test.w.oom_once", tmp, marker=os.path.join(tmp, "m"))
        assert pid != os.getpid() and not other.proc.is_alive()
        assert "test.w.other@cuda" not in workers._runner(S).gpu
        with pytest.raises(RuntimeError, match="out of memory"):            # only once
            _run_cuda("test.w.oom_once", tmp, marker=os.path.join(tmp, "m2"), always=True)


def test_an_early_stop_check_works_with_stage_workers():
    """The cancel check (a lambda over the engine's stopped labels) stays in this process: the context sent to
    a worker must pickle (2026-12-10: it did not, and every job failed with isolate: all)."""
    import pickle
    with tempfile.TemporaryDirectory() as tmp:
        p = Pipeline([StepSpec(use="test.w.pid")], runner=S)
        ctx = Context(cache_dir=tmp, output_dir=tmp, verbose=False)
        out = p.run(ctx, {"text": "x"}, cancelled=lambda: False)
        assert out["pid"] != os.getpid()                 # it ran in a worker
        pickle.dumps(ctx)                               # nothing unpicklable was put into the context
