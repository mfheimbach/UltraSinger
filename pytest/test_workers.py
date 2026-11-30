"""Stage workers (pipeline.workers): persistence, recycling, crash retry, timeouts, same results."""

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import worker_stages  # noqa: E402,F401
from pipeline import workers  # noqa: E402
from pipeline.core import Context, Pipeline, StepSpec, load_preset  # noqa: E402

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
