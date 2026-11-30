"""Check everything a long tuning run needs before it starts, in one go.

    python eval/preflight.py config.yaml [--device auto] [--no-smoke]

Prints one line per check (OK / FAIL / INFO) and exits non-zero if anything fails. The smoke test
runs the base pipeline once on one training song (downloads models on first use).
"""

import argparse
import importlib
import os
import shutil
import time
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok is not False)
    tag = "OK  " if ok is True else ("INFO" if ok is None else "FAIL")
    print(f"[{tag}] {name}" + (f": {detail}" if detail else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--work", default="eval_work_ng")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--soak-songs", type=int, help="override the spec's preflight.soak_songs (e.g. 12 for an acceptance soak)")
    args = ap.parse_args()
    os.chdir(ROOT)

    # packages
    for mod in ("torch", "whisperx", "demucs", "onnxruntime", "onnx", "optuna", "mir_eval", "jiwer", "librosa",
                "pretty_midi", "transformers", "hyphen", "Levenshtein", "scipy", "pydub", "soundfile", "yaml"):
        try:
            importlib.import_module(mod)
            check(f"import {mod}", True)
        except Exception as e:  # noqa: BLE001
            check(f"import {mod}", False, f"{type(e).__name__}: {e}")
    check("ffmpeg on PATH", shutil.which("ffmpeg") is not None)

    # device
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda":
        ok = torch.cuda.is_available()
        check("CUDA", ok, torch.cuda.get_device_name(0) + f", {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB"
              if ok else "torch sees no GPU")
        try:   # a real session: "available" providers say nothing about the CUDA libraries loading
            import onnx
            import onnxruntime as ort
            from onnx import TensorProto, helper
            sys.path.insert(0, os.path.join(ROOT, "src"))
            from modules.onnx_session import session
            g = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "probe",
                                  [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
            m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
            m.ir_version = 8
            os.environ["ULTRASINGER_GPU_SUBPROCESS"] = "1"     # this one probe session, then back
            try:
                active = session(m.SerializeToString(), "cuda").get_providers()
            finally:
                os.environ.pop("ULTRASINGER_GPU_SUBPROCESS", None)
            check("onnxruntime runs on CUDA (GAME, RMVPE)", "CUDAExecutionProvider" in active,
                  f"onnxruntime {ort.__version__} active: {active}" if "CUDAExecutionProvider" in active else
                  f"onnxruntime {ort.__version__} fell back to CPU (GAME ~5x slower). onnxruntime-gpu <= 1.26 "
                  "matches PyTorch's CUDA 12: uv pip uninstall onnxruntime onnxruntime-gpu && "
                  "uv pip install 'onnxruntime-gpu==1.26.*'")
        except Exception as e:  # noqa: BLE001
            check("onnxruntime runs on CUDA (GAME, RMVPE)", False, f"{type(e).__name__}: {e}")
    else:
        check("device", None, "cpu (a full staged run takes ~8-9 h on a laptop CPU)")

    # spec + search space
    import yaml
    import tune
    from pipeline.core import load_preset, resolve_preset
    from pipeline.run import preset_path
    spec = tune.load_spec(args.spec)
    try:
        tune.validate_spec(spec)
        check("spec complete (incl. holdout)", True)
    except SystemExit as e:
        check("spec complete", False, str(e))
        return finish()
    bad = []
    groups = spec.get("stages") or [{"name": "all", "search": spec["search"]}]
    for g in groups:
        for d in tune.parse_search(g["search"]):
            for v in (d.choices if d.kind == "choice" else [d.low, d.high]):
                ov = list(spec.get("overrides") or []) + ([f"{d.parent[0]}={str(d.parent[1]).lower()}"]
                                                          if d.parent else []) + [d.override(v)]
                try:
                    load_preset(preset_path(spec["base"]), ov).validate({"audio.mix", "media"})
                except Exception as e:  # noqa: BLE001
                    bad.append(f"{d.key}={v}: {str(e)[:120]}")
    check(f"every search value builds a valid pipeline ({len(groups)} groups)", not bad, "; ".join(bad[:3]))

    # noise levels for this objective (the adoption threshold of every group rests on them)
    table = tune.load_noise(spec["data"]["train"])
    base_p = load_preset(preset_path(spec["base"]), list(spec.get("overrides") or []))
    missing = []
    for st in base_p.stages:
        entry = table.get(tune.engine_key(st))
        if entry is not None:
            entries = entry if isinstance(entry, list) else [entry]
            if not any(e.get("objective") in (None, spec["objective"]) for e in entries):
                missing.append(tune.engine_key(st))
    check("noise measured for this objective (tune/noise.yaml)", not missing,
          f"none for {missing}: .venv/bin/python eval/experiments/measure_noise.py {args.spec}" if missing else "")

    # data
    from run_eval import discover
    for role in ("train", "holdout"):
        path = spec["data"][role]
        songs = discover(path, None) if os.path.isdir(path) else []
        missing_audio, bad_lang, langs = [], [], {}
        from evaluation import usdx
        from run_song import language_code
        for name, txt in songs:
            song = usdx.read(txt)
            a = song.audio_path()
            if not a or not os.path.isfile(a):
                missing_audio.append(name)
            if spec["data"]["gt_language"]:
                try:
                    code = language_code(song.language)
                    langs[code] = langs.get(code, 0) + 1
                except ValueError as e:
                    bad_lang.append(f"{name}: {e}")
        check(f"data {role} ({path})", bool(songs) and not missing_audio and not bad_lang,
              f"{len(songs)} songs, languages {dict(sorted(langs.items()))}"
              + (f", audio missing: {missing_audio[:3]}" if missing_audio else "")
              + (f", language problems: {bad_lang[:3]}" if bad_lang else ""))

    # models and disk
    params = resolve_preset(preset_path("best"))["params"]
    game = os.path.expanduser(params["segment.game"]["model_dir"])
    check("GAME model", os.path.isfile(os.path.join(game, "config.json")),
          game + ("" if os.path.isfile(os.path.join(game, "config.json")) else
                  " missing: download GAME-1.0.3-small-onnx from github.com/openvpi/GAME releases and unpack there"))
    os.makedirs(args.work, exist_ok=True)
    free = shutil.disk_usage(args.work).free / 1e9
    check("disk space in work dir", free > 100, f"{free:.0f} GB free (full songs: ~100 GB peak, variants pruned per group)")
    check("models downloaded on first use", None, "Whisper large-v3-turbo, wav2vec2 aligners, demucs, RMVPE, "
          "punctuation model (~5 GB total, Hugging Face / torch hub)")

    # soak: a few songs computed fresh, one after another in this process, as the tuner does. GPU or
    # RAM that keeps growing from song to song means a leak that would stop a long run hours in.
    if not args.no_smoke and all(RESULTS):
        soak = spec.get("preflight")
        if not soak or not {"soak_songs", "max_gpu_growth_mb", "max_ram_growth_mb"} <= set(soak):
            check("spec preflight: {soak_songs, max_gpu_growth_mb, max_ram_growth_mb}", False, "missing")
            return finish()
        tune.DEVICE = device
        import tempfile
        work = tempfile.mkdtemp(prefix="preflight_soak_", dir=args.work)   # empty cache: real compute
        try:
            songs = discover(spec["data"]["train"], None)[: int(args.soak_songs or soak["soak_songs"])]
            ev = tune.Evaluator(spec, work, songs)
            ev.base_overrides = list(spec.get("overrides") or [])
            gpu, ram = [], []
            for name, _ in songs:
                t = time.time()
                res = ev.score(name, (), [], tune._write_index(ev, name))
                gpu.append(_gpu_used_mb(device))
                ram.append(_rss_mb())
                check(f"soak: '{name}' ({time.time() - t:.0f} s)", True,
                      f"GPU used {gpu[-1]:.0f} MB, RAM {ram[-1]:.0f} MB, objective terms " +
                      ", ".join(f"{k} {v:.3f}" for k, v in res.items() if isinstance(v, float)))
            if len(songs) > 1:   # growth after the first song (models loading once is fine)
                g, r = gpu[-1] - gpu[0], ram[-1] - ram[0]
                check("soak: GPU memory stable across songs", g <= float(soak["max_gpu_growth_mb"]),
                      f"+{g:.0f} MB over {len(songs) - 1} songs (limit {soak['max_gpu_growth_mb']})")
                check("soak: RAM stable across songs", r <= float(soak["max_ram_growth_mb"]),
                      f"+{r:.0f} MB over {len(songs) - 1} songs (limit {soak['max_ram_growth_mb']})")
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check("soak: base pipeline", False, f"{type(e).__name__}: {e}")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return finish()


def _gpu_used_mb(device: str) -> float:
    """GPU memory in use on the card (all processes, stage workers included), MB; 0 without CUDA.
    nvidia-smi, so this process opens no CUDA context of its own."""
    if device != "cuda":
        return 0.0
    from pipeline.workers import _nvidia_smi
    rows = _nvidia_smi(["--query-gpu=memory.used"])
    return float(rows[0]) if rows else 0.0


def _rss_mb() -> float:
    """RAM of this process and every child (the stage workers), MB."""
    import psutil
    me = psutil.Process()
    procs = [me] + me.children(recursive=True)
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / 2**20


def finish():
    ok = all(RESULTS)
    print("\nall checks passed: start the run" if ok else "\nfix the FAIL lines first")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
