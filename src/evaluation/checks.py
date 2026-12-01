"""`us check`: is this machine and this code ready for a long run?

  - tests (pytest: generated configuration tests, units, golden chart in-process vs in workers)
  - ffmpeg; on CUDA: onnxruntime really runs on the GPU inside a GPU worker
  - the configuration builds; every experiment and tuning group resolves
  - soak (--soak N): N songs computed fresh, one after another, as experiments do; RAM (this process
    and every worker) and GPU memory must not keep growing after the first song (experiments.yaml
    checks.soak limits)
  - values (--values): every value declared in a search space runs once on an excerpt of one train
    song, with output contracts enforced, so a value that crashes a stage or breaks its output
    fails here instead of hours into a tuning run (optional extras not installed: INFO)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time

RESULTS: list[bool] = []


def _line(name: str, ok: bool | None, detail: str = "") -> None:
    from pipeline.log import console
    RESULTS.append(ok is not False)
    tag = "OK  " if ok is True else ("INFO" if ok is None else "FAIL")
    console(f"[{tag}] {name}" + (f": {detail}" if detail else ""))


def run(plan: dict, soak: int, device: str, values: bool = False) -> int:
    RESULTS.clear()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    t = time.time()
    from pipeline import bars
    bars.run("check · tests")
    run_vars = ("ULTRASINGER_LOG", "ULTRASINGER_RUN_LOG", "ULTRASINGER_SEEN_WARNINGS", "ULTRASINGER_PROGRESS")
    env = {k: v for k, v in os.environ.items() if k not in run_vars}      # the tests start outside this run
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(root, "pytest")],
                       capture_output=True, text=True, cwd=root, env=env)
    tail = (p.stdout.strip().splitlines() or ["no output"])[-1]
    _line("tests", p.returncode == 0, f"{tail} ({time.time() - t:.0f} s)" if p.returncode == 0 else
          tail + "\n" + p.stdout[-3000:])

    from modules.ffmpeg_helper import is_ffmpeg_available
    _line("ffmpeg", bool(is_ffmpeg_available("")))
    _line("device", None, device)
    if device == "cuda":
        _line("onnxruntime on CUDA in a GPU worker", *_onnx_cuda())

    try:
        from evaluation.tuning import dims_of
        from pipeline import config
        from pipeline.core import load_preset
        load_preset(plan["config"]).validate({"audio.mix", "media"})
        for g in plan["tuning"]["groups"]:
            dims_of(config.with_steps(plan["config"], g.get("with")), g["params"])
            load_preset(plan["config"], g.get("with") or []).validate({"audio.mix", "media"})
        from evaluation.experiments import configs
        for spec in plan["experiments"].values():
            configs(plan, spec)
        _line("configuration, experiments, tuning groups", True)
    except Exception as e:  # noqa: BLE001
        _line("configuration, experiments, tuning groups", False, f"{type(e).__name__}: {e}")

    if (values or soak) and all(RESULTS):
        from pipeline import progress
        progress.enable()
    if values and all(RESULTS):
        _values(plan, device)
    if soak and all(RESULTS):
        _soak(plan, soak, device)
    ok = all(RESULTS)
    from pipeline.log import console
    console("\nall checks passed" if ok else "\nfix the FAIL lines first")
    return 0 if ok else 1


def _onnx_cuda() -> tuple[bool, str]:
    code = ("import os, onnx; from onnx import TensorProto, helper; "
            "from modules.onnx_session import session; "
            "g = helper.make_graph([helper.make_node('Identity', ['x'], ['y'])], 'p', "
            "[helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])], "
            "[helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])]); "
            "m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)]); m.ir_version = 8; "
            "print(session(m.SerializeToString(), 'cuda').get_providers())")
    from modules.onnx_session import WORKER_ENV
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, WORKER_ENV: "1", "PYTHONPATH": src})
    active = p.stdout.strip()
    if "CUDAExecutionProvider" in active:
        return True, active
    return False, (active or p.stderr[-500:]) + " (onnxruntime-gpu must match PyTorch's CUDA major version)"


def _values(plan: dict, device: str, seconds: float = 40.0) -> None:
    import traceback

    from evaluation import usdx
    from evaluation.songs import LANGUAGE_STEPS, language_code, songs as select
    from pipeline import config, workers
    from pipeline.core import Context, load_preset
    from pipeline.run import media_from_filename
    song = select(plan, {"split": "train", "n": 1})[0]
    gt = usdx.read(song.txt)
    tmp = tempfile.mkdtemp(prefix="us_values_")
    os.environ["ULTRASINGER_STRICT"] = "1"
    try:
        clip = os.path.join(tmp, "clip.wav")      # an excerpt from the middle: singing, and quick to run
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "30", "-t", str(seconds), "-i", gt.audio_path(), clip],
                       check=True)
        lang = language_code(gt.language)
        base = list(plan["evaluation"]["overrides"])
        ids = {st.id for st in load_preset(plan["config"], base).stages}
        base = [f"{s}.language={lang}" for s in LANGUAGE_STEPS if s in ids] + base
        cases = config.space_values(plan["config"])
        failed, missing = [], set()
        from pipeline import bars
        for i, (key, value, overrides) in enumerate(cases, 1):
            bars.run("check · values", total=len(cases), done=i - 1, detail=f"{key}={value}")
            ctx = Context(cache_dir=os.path.join(tmp, "cache"), output_dir=os.path.join(tmp, f"out{i}"),
                          device=device, basename="clip", verbose=False)
            os.makedirs(ctx.output_dir, exist_ok=True)
            try:
                load_preset(plan["config"], base + overrides).run(
                    ctx, {"audio.mix": clip, "media": media_from_filename(clip, gt.artist, gt.title)})
            except Exception as e:  # noqa: BLE001
                text = traceback.format_exc()
                if "ModuleNotFoundError" in text or isinstance(e, ModuleNotFoundError):
                    missing.add(key)
                else:
                    failed.append(f"{key}={value}: {text.strip().splitlines()[-1]}")
        _line(f"values: {len(cases)} declared values on a {seconds:.0f} s excerpt of {song.name}", not failed,
              "\n  ".join([""] + failed) if failed else "")
        if missing:
            _line("values: optional extras not installed", None, ", ".join(sorted(missing)))
    finally:
        os.environ.pop("ULTRASINGER_STRICT", None)
        workers.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


def _soak(plan: dict, n: int, device: str) -> None:
    import psutil

    from evaluation.engine import Engine, Job
    from evaluation.songs import songs as select
    from pipeline import workers
    limits = plan["checks"]["soak"]
    tmp = tempfile.mkdtemp(prefix="us_soak_")
    try:
        soak_plan = {**plan, "evaluation": {**plan["evaluation"], "results": os.path.join(tmp, "results"),
                                            "work": os.path.join(tmp, "work")}}
        eng = Engine(soak_plan, device)
        ram, gpu = [], []
        from pipeline import bars
        for k, s in enumerate(select(plan, {"split": "train", "n": n})):
            bars.run("check · soak", total=n, done=k, detail=s.name)
            t = time.time()
            res = eng.evaluate([Job(s, "soak", [])])[0]
            me = psutil.Process()
            ram.append(sum(p.memory_info().rss for p in [me] + me.children(recursive=True)) / 2**20)
            used = workers._nvidia_smi(["--query-gpu=memory.used"]) if device == "cuda" else []
            gpu.append(float(used[0]) if used else 0.0)
            _line(f"soak: {s.name} ({time.time() - t:.0f} s)", res.status != "failed",
                  f"RAM {ram[-1]:.0f} MB, GPU {gpu[-1]:.0f} MB" + (f"; {res.error.strip().splitlines()[-1]}" if res.error else ""))
        if len(ram) > 1:
            g, r = gpu[-1] - gpu[0], ram[-1] - ram[0]
            _line("soak: GPU memory flat", g <= float(limits["max_gpu_growth_mb"]),
                  f"+{g:.0f} MB over {len(gpu) - 1} songs (limit {limits['max_gpu_growth_mb']})")
            _line("soak: RAM flat", r <= float(limits["max_ram_growth_mb"]),
                  f"+{r:.0f} MB over {len(ram) - 1} songs (limit {limits['max_ram_growth_mb']})")
    finally:
        workers.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
