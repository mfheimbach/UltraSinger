"""Run a GPU step in a short-lived subprocess: onnxruntime's GPU memory pool only grows and memory of
earlier sessions is not fully returned, so creating sessions song after song in one long process
runs the card out of memory. A process that exits frees everything.

    call("modules.Pitcher.alt_pitchers", "rmvpe_local", audio, device, threshold)

The function must be importable at module level; arguments and result must pickle.
"""

import os
import pickle
import subprocess
import sys
import tempfile


def call(module: str, func: str, *args):
    from modules import gpu_memory
    gpu_memory.release_all()          # models other modules keep loaded (Whisper) leave room for this one
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = os.path.join(tmp, "in.pkl"), os.path.join(tmp, "out.pkl")
        with open(inp, "wb") as f:
            pickle.dump((module, func, args), f)
        from modules.onnx_session import SUBPROCESS_ENV
        env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", ""),
               SUBPROCESS_ENV: "1"}
        proc = subprocess.run([sys.executable, "-m", "modules.gpu_subprocess", inp, out], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"{module}.{func} subprocess failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}")
        with open(out, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    import importlib
    with open(sys.argv[1], "rb") as f:
        _module, _func, _args = pickle.load(f)
    _res = getattr(importlib.import_module(_module), _func)(*_args)
    with open(sys.argv[2], "wb") as f:
        pickle.dump(_res, f)
