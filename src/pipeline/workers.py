"""Stage workers: stages run in persistent, isolated worker processes owned by one runner.

Ownership: stages never start processes; they are plugged into workers. One Runner per process owns
every worker: it starts them on demand (from whichever thread first needs one: the engine drives songs
from threads), replaces and stops them, and stops all of them at shutdown(). A worker also ends by
itself when the runner's process is gone.

Every stage that the config isolates (runner.isolate: gpu = stages with resources.device gpu when the
run is on CUDA; all = every stage; none) runs in a worker process: a GPU stage in its own, CPU stages in
a pool of general workers (see Runner). Workers keep their models loaded between calls, so a model
loads once per worker, not once per song, and a worker is replaced:
  - after runner.recycle_calls calls,
  - when its RAM or GPU memory exceeds runner.memory_growth x its use after its first call,
  - when a call crashes it (the call is retried once in a fresh worker, then raised),
  - when a call runs longer than runner.timeout.factor x this machine's estimate for the stage and
    the audio length (runtime records; at least timeout.min_s), or timeout.first_call_s without an
    estimate (killed, raised).
GPU workers kept alive together use at most runner.gpu_share of the card's memory (measured per worker
process; least recently used ones are stopped to make room; a worker without a measurement yet has
the card to itself). Nothing here is fitted to a machine: limits come from measurements on it.

The main process never loads a GPU model: onnxruntime refuses a CUDA session outside a worker
(modules.onnx_session), so a leak in a new module fails on its first run instead of hours in.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import subprocess
import threading
import time
import traceback
import uuid

from modules.onnx_session import WORKER_ENV

SETTINGS = ("isolate", "recycle_calls", "memory_growth", "gpu_share", "cpu_workers", "ram_share", "timeout")


class StageCrash(RuntimeError):
    pass


class StageTimeout(RuntimeError):
    pass


def check_settings(runner: dict) -> None:
    missing = [k for k in SETTINGS if k not in (runner or {})]
    if missing:
        raise ValueError(f"config runner: missing {missing}")
    if runner["isolate"] not in ("gpu", "all", "none"):
        raise ValueError(f"config runner.isolate: {runner['isolate']!r} (gpu | all | none)")
    for k in ("factor", "min_s", "first_call_s"):
        if k not in runner["timeout"]:
            raise ValueError(f"config runner.timeout: missing {k}")


def isolated(st, ctx, runner: dict | None) -> bool:
    gpu = ctx.device == "cuda" and getattr(st, "gpu_model", False)
    if runner is None:
        if gpu:
            raise ValueError(f"{st.id}: a GPU stage on CUDA needs runner settings (config.yaml runner)")
        return False
    if runner["isolate"] == "all":
        return True
    return runner["isolate"] == "gpu" and gpu


_LAST = threading.local()      # compute seconds of this thread's last stage call (without dispatch/queueing)


def last_compute_seconds() -> float | None:
    return getattr(_LAST, "seconds", None)


def run(st, ctx, args: dict, runner: dict | None) -> dict:
    """Run one stage call: in a worker when the config isolates it, else here."""
    _LAST.seconds = None
    if not isolated(st, ctx, runner):
        from pipeline.core import run_stage_here
        t0 = time.perf_counter()
        out = run_stage_here(st, ctx, args)
        _LAST.seconds = time.perf_counter() - t0
        return out
    return _runner(runner).call(st, ctx, args)


# ----------------------------------------------------------------------------- worker side

def _die_with(parent: int) -> None:
    """End this worker when the runner's process is gone (also mid-stage; idle workers also end on the
    closed pipe). Not prctl(PR_SET_PDEATHSIG): that signal comes when the *thread* that started the
    worker ends, and the engine starts workers from song threads that end with every batch."""
    def watch():
        while os.getppid() == parent:
            time.sleep(1.0)
        os._exit(1)
    threading.Thread(target=watch, daemon=True, name="parent watch").start()


def _rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def _serve(conn, gpu: bool, verbose: bool, parent: int) -> None:
    _die_with(parent)
    if gpu:
        os.environ[WORKER_ENV] = "1"         # this process may open CUDA sessions (it is isolated)
    from pipeline import log as plog
    plog.setup(verbose=verbose)
    import pipeline.stages  # noqa: F401  (registers the stages)
    from pipeline.core import run_stage_here
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        st, ctx, args = msg
        try:
            import contextlib
            cap = contextlib.nullcontext() if plog._state["debug"] else plog._capture_fds(plog.get(f"stage.{st.id}.output"))
            t0 = time.perf_counter()
            with cap:
                res = run_stage_here(st, ctx, args)
            conn.send(("ok", res, _rss_mb(), time.perf_counter() - t0))
        except BaseException:  # noqa: BLE001  (reported to the runner, which raises it)
            conn.send(("err", traceback.format_exc(), _rss_mb(), None))


# ----------------------------------------------------------------------------- runner side

class Worker:
    def __init__(self, key: str, gpu: bool, verbose: bool):
        self.key, self.gpu = key, gpu
        parent, child = mp.get_context("spawn").Pipe()
        self.conn = parent
        self.proc = mp.get_context("spawn").Process(target=_serve, args=(child, gpu, verbose, os.getpid()),
                                                   name=f"stage:{key}")
        self.proc.start()
        child.close()
        self.calls, self.base_rss, self.base_gpu, self.gpu_mb, self.last_used = 0, None, None, None, 0.0
        self.seen: set[str] = set()     # stages this worker has run (a general worker loads models lazily)

    def call(self, st, ctx, args, timeout: float):
        self.conn.send((st, ctx, args))
        if not self.conn.poll(timeout):
            self.stop(kill=True)
            raise StageTimeout(f"{st.id}: no result after {timeout:.0f} s (worker killed)")
        try:
            status, payload, rss, _LAST.seconds = self.conn.recv()
        except (EOFError, ConnectionResetError, OSError):
            self.proc.join(5)
            code = self.proc.exitcode
            self.stop(kill=True)
            raise StageCrash(f"{st.id}: worker died (exit code {code}; see its log lines above)") from None
        self.calls += 1
        self.last_used = time.time()
        return status, payload, rss

    def ask_to_stop(self) -> None:
        try:
            self.conn.send(None)
        except (OSError, BrokenPipeError):
            pass

    def stop(self, kill: bool = False, grace: float = 10.0) -> None:
        if self.proc.is_alive() and not kill:
            self.ask_to_stop()
            self.proc.join(grace)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(5)
        self.conn.close()


class Runner:
    """Owns every worker. GPU stages: one dedicated worker per stage, one GPU call at a time (the card is
    one device; idle GPU workers stay loaded while they fit). CPU stages: a pool of general workers
    (any CPU stage; each keeps the models it loaded), at most runner.cpu_workers (auto: CPU cores - 2),
    fewer if their measured RAM would pass runner.ram_share of the machine's memory. Thread-safe:
    the engine drives several songs at once from threads."""

    def __init__(self, settings: dict):
        check_settings(settings)
        self.s = settings
        self.pid = os.getpid()          # a forked child must not stop its parent's workers
        self.lock = threading.Condition()
        self.gpu_lock = threading.Lock()
        self.gpu: dict[str, Worker] = {}
        self.cpu_idle: list[Worker] = []
        self.cpu_busy: set[Worker] = set()
        atexit.register(self.shutdown)

    @property
    def workers(self) -> dict[str, Worker]:
        return {**self.gpu, **{w.key: w for w in self.cpu_idle + list(self.cpu_busy)}}

    def cpu_cap(self) -> int:
        n = self.s["cpu_workers"]
        cap = max(1, (os.cpu_count() or 2) - 2) if n == "auto" else int(n)
        rss = [w.base_rss for w in self.cpu_idle + list(self.cpu_busy) if w.base_rss]
        if not rss:
            return 1        # no footprint measured yet: one worker first, then as many as fit
        import psutil
        cap = min(cap, max(1, int(float(self.s["ram_share"]) * psutil.virtual_memory().total / 2**20 / max(rss))))
        return cap

    def shutdown(self) -> None:
        if os.getpid() != self.pid:
            return
        ws = list(self.workers.values())
        for w in ws:                        # all at once: a model worker can take seconds to exit
            if w.proc.is_alive():
                w.ask_to_stop()
        deadline = time.time() + 10
        for w in ws:
            w.proc.join(max(0.0, deadline - time.time()))
        for w in ws:
            w.stop(kill=True)               # whatever is left
        self.gpu.clear()
        self.cpu_idle.clear()
        self.cpu_busy.clear()

    # --- GPU
    def _gpu_worker(self, st, ctx) -> Worker:
        key = f"{st.name}@{ctx.device}"
        w = self.gpu.get(key)
        if w is not None and not w.proc.is_alive():
            w.stop(kill=True)
            w = self.gpu.pop(key)
            w = None
        self._make_room(key)
        if w is None:
            w = self.gpu[key] = Worker(key, True, ctx.verbose)
        return w

    def _make_room(self, key: str) -> None:
        """Stop least recently used GPU workers until this one's measured need fits the card's share
        (all GPU workers are idle here: one GPU call at a time)."""
        others = sorted((w for k, w in self.gpu.items() if k != key), key=lambda w: w.last_used)
        if not others:
            return
        me = self.gpu.get(key)
        need = me.gpu_mb if me is not None else None
        total = _gpu_total_mb()
        while others and (need is None or total is None or
                          sum(w.gpu_mb or total for w in others) + need > self.s["gpu_share"] * total):
            w = others.pop(0)
            self.gpu.pop(w.key, None)
            w.stop()

    # --- CPU
    def _cpu_acquire(self, ctx, fresh: bool = False) -> Worker:
        """An idle worker, else a new one when the cap allows, else wait. fresh: always a new worker
        (a retry after a crash), making room by stopping an idle one."""
        with self.lock:
            while True:
                self.cpu_idle = [w for w in self.cpu_idle if w.proc.is_alive() or w.stop(kill=True)]
                if self.cpu_idle and not fresh:
                    w = self.cpu_idle.pop()
                    break
                if fresh and self.cpu_idle and len(self.cpu_busy) + len(self.cpu_idle) >= self.cpu_cap():
                    self.cpu_idle.pop(0).stop()
                if len(self.cpu_busy) < self.cpu_cap():
                    w = Worker(f"cpu#{uuid.uuid4().hex[:6]}", False, ctx.verbose)
                    break
                self.lock.wait()
            self.cpu_busy.add(w)
            return w

    def _cpu_release(self, w: Worker, keep: bool) -> None:
        with self.lock:
            self.cpu_busy.discard(w)
            if keep:
                self.cpu_idle.append(w)
            else:
                w.stop(kill=not w.proc.is_alive())
            self.lock.notify()

    def _timeout(self, st, ctx) -> float:
        t = self.s["timeout"]
        secs = ctx.extra.get("audio_seconds")
        if secs:
            from pipeline import runtimes
            rows, _ = runtimes.estimate([st], secs, ctx.device)
            if rows and rows[0][1]:
                return max(float(t["factor"]) * rows[0][1], float(t["min_s"]))
        return float(t["first_call_s"])

    def call(self, st, ctx, args: dict) -> dict:
        gpu = ctx.device == "cuda" and getattr(st, "gpu_model", False)
        timeout = self._timeout(st, ctx)
        for attempt in (1, 2):
            if gpu:
                with self.gpu_lock:
                    w = self._gpu_worker(st, ctx)
                    out = self._call_on(w, st, ctx, args, timeout, attempt)
                    if out is not _RETRY and self._retire_after(w, out[1], st.name):
                        self.gpu.pop(w.key, None)
                        w.stop()
            else:
                w = self._cpu_acquire(ctx, fresh=attempt == 2)
                out = _RETRY
                try:
                    out = self._call_on(w, st, ctx, args, timeout, attempt)
                finally:
                    self._cpu_release(w, keep=out is not _RETRY and w.proc.is_alive()
                                      and not self._retire_after(w, out[1], st.name))
            if out is _RETRY:
                continue
            status, payload = out[0], out[2]
            if status == "err" and gpu and attempt == 1 and _out_of_memory(payload):
                # idle GPU workers are budgeted by what they hold after a call, not by a stage's peak:
                # retry once with the card to itself (same device, so the same result)
                with self.gpu_lock:
                    for k in list(self.gpu):
                        self.gpu.pop(k).stop()
                from pipeline.log import get
                get("runner").warning(f"FALLBACK: {st.id} ran out of GPU memory; retrying once with the "
                                      f"other GPU workers stopped")
                continue
            if status == "err":
                raise RuntimeError(f"{st.id} failed in its worker:\n{payload}")
            return payload
        raise AssertionError("unreachable")

    def _call_on(self, w: Worker, st, ctx, args, timeout: float, attempt: int):
        try:
            status, payload, rss = w.call(st, ctx, args, timeout)
        except StageCrash as e:
            if w.gpu:
                self.gpu.pop(w.key, None)
            if attempt == 2:
                raise
            from pipeline.log import get
            get("runner").warning(f"FALLBACK: {e}; retrying once in a fresh worker")
            return _RETRY
        except StageTimeout:
            if w.gpu:
                self.gpu.pop(w.key, None)
            raise
        if w.gpu:
            w.gpu_mb = _gpu_used_by(w.proc.pid)
        return status, rss, payload

    def _retire_after(self, w: Worker, rss: float, stage: str) -> bool:
        """Account a finished call; True when the worker should be replaced (calls, memory growth).
        The baseline is the worker's use after the first call of each stage it runs (models loaded once,
        a general CPU worker loads them as stages come); growth is judged on repeat calls only."""
        if stage not in w.seen:
            w.seen.add(stage)
            w.base_rss = max(w.base_rss or 0.0, rss)
            w.base_gpu = max(w.base_gpu or 0.0, w.gpu_mb or 0.0) or None
            return w.calls >= int(self.s["recycle_calls"])
        g = float(self.s["memory_growth"])
        grew = rss > g * w.base_rss or bool(w.gpu_mb and w.base_gpu and w.gpu_mb > g * w.base_gpu)
        return grew or w.calls >= int(self.s["recycle_calls"])


_RETRY = object()

_OOM = ("out of memory", "failed to allocate memory", "does not fit in gpu memory")


def _out_of_memory(error: str) -> bool:
    """A GPU allocation failure (torch, ctranslate2, onnxruntime, GAME's own message)."""
    e = str(error).lower()
    return any(m in e for m in _OOM)


_RUNNER: Runner | None = None
_RUNNER_LOCK = threading.Lock()


def _runner(settings: dict) -> Runner:
    """This process's runner. Other settings replace it only while none of its workers is busy:
    replacing it would stop workers that other threads are using."""
    global _RUNNER
    with _RUNNER_LOCK:
        if _RUNNER is not None and _RUNNER.pid == os.getpid() and _RUNNER.s != settings:
            if _RUNNER.cpu_busy or _RUNNER.gpu_lock.locked():
                raise RuntimeError("runner settings changed while stage calls are running "
                                   "(one runner per process: run pipelines with other settings one after another)")
            _RUNNER.shutdown()
            _RUNNER = None
        if _RUNNER is None or _RUNNER.pid != os.getpid():
            _RUNNER = Runner(settings)
        return _RUNNER


def shutdown() -> None:
    if _RUNNER is not None:
        _RUNNER.shutdown()


def _nvidia_smi(args: list[str]) -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=10)
        return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()] if out.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        return []


def _gpu_total_mb() -> float | None:
    rows = _nvidia_smi(["--query-gpu=memory.total"])
    return float(rows[0]) if rows else None


def _gpu_used_by(pid: int) -> float | None:
    for row in _nvidia_smi(["--query-compute-apps=pid,used_memory"]):
        p, mb = [x.strip() for x in row.split(",")]
        if p == str(pid):
            return float(mb)
    return None
