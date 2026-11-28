"""Run a GPU step in a short-lived subprocess. GPU libraries keep memory they once used (onnxruntime's
pool only grows, CTranslate2/PyTorch caching allocators), so a long process that runs model after
model, song after song, runs the card out of memory hours in. A process that exits frees everything.
The pipeline runs every stage flagged gpu_model this way (pipeline.core); inside such a process,
call() runs the function directly (no nesting).

    call("modules.Pitcher.alt_pitchers", "rmvpe_local", audio, device, threshold)

The function must be importable at module level; arguments and result must pickle.
"""

import os
import pickle
import subprocess
import sys
import tempfile


def call(module: str, func: str, *args, verbose: bool = False):
    from modules.onnx_session import SUBPROCESS_ENV
    if os.environ.get(SUBPROCESS_ENV) == "1":      # already in a short-lived process
        import importlib
        return getattr(importlib.import_module(module), func)(*args)
    from modules import gpu_memory
    gpu_memory.release_all()          # models other modules keep loaded (Whisper) leave room for this one
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = os.path.join(tmp, "in.pkl"), os.path.join(tmp, "out.pkl")
        with open(inp, "wb") as f:
            pickle.dump((module, func, args), f)
        env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", ""),
               SUBPROCESS_ENV: "1", "ULTRASINGER_SUBPROCESS_VERBOSE": "1" if verbose else "0"}
        proc = subprocess.run([sys.executable, "-m", "modules.gpu_subprocess", inp, out], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode == 0 and proc.stderr:
            sys.stderr.write(proc.stderr)           # the child's log lines (warnings, fallbacks)
        if proc.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"{module}.{func} subprocess failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}")
        with open(out, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    import importlib
    try:
        from pipeline import log as _plog
        _plog.setup(verbose=os.environ.get("ULTRASINGER_SUBPROCESS_VERBOSE") == "1")
    except ImportError:
        pass
    with open(sys.argv[1], "rb") as f:
        _module, _func, _args = pickle.load(f)
    _res = getattr(importlib.import_module(_module), _func)(*_args)
    with open(sys.argv[2], "wb") as f:
        pickle.dump(_res, f)
