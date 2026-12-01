"""`us setup <engine>`: install an engine that lives outside this environment.

  us setup rosvot    ROSVOT (MIT) into ~/.cache/ultrasinger/rosvot: its code (git clone), its
                     checkpoints (checkpoints.zip from the authors' Google Drive, via gdown) and its
                     own Python 3.9 environment (uv; torch 2.1.1 + CUDA 11.8 wheels, as its README).
                     segment.rosvot finds it there without any configuration.

Rerunning is safe: present parts are kept (--force reinstalls).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile

ROSVOT_DIR = os.path.join(os.path.expanduser("~"), ".cache", "ultrasinger", "rosvot")
ROSVOT_GIT = "https://github.com/RickyL-2000/ROSVOT.git"
ROSVOT_CHECKPOINTS = "1JNtNT37KiLq9uFQqHk7JFs-3trxd3bRh"       # checkpoints.zip (README)
ROSVOT_TORCH = ["torch==2.1.1", "torchaudio==2.1.1"]
ROSVOT_TORCH_INDEX = "https://download.pytorch.org/whl/cu118"
# its README pins pyworld 0.2.12, which no longer builds; 0.3.x has wheels and the same API (needs pkg_resources)
ROSVOT_PACKAGES = ["librosa", "tqdm", "matplotlib==3.5.*", "pyyaml", "pretty_midi", "pyworld>=0.3.4,<0.4",
                   "setuptools<70", "numpy<2"]


def venv_python(root: str) -> str:
    return os.path.join(root, ".venv", "Scripts" if os.name == "nt" else "bin", "python.exe" if os.name == "nt" else "python")


def _run(cmd: list[str], **kw) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def rosvot(force: bool = False, root: str = ROSVOT_DIR) -> int:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv is needed (https://docs.astral.sh/uv/)")
    if force and os.path.isdir(root):
        shutil.rmtree(root)
    if not os.path.isdir(os.path.join(root, ".git")):
        _run(["git", "clone", "--depth", "1", ROSVOT_GIT, root])
    py = venv_python(root)
    if not os.path.exists(py):
        _run([uv, "venv", "--python", "3.9", os.path.join(root, ".venv")], cwd=root)
    ready = subprocess.run([py, "-c", "import torch, torchaudio, librosa, pyworld, pretty_midi, gdown"],
                           capture_output=True).returncode == 0
    if not ready:          # also after an interrupted install
        _run([uv, "pip", "install", "--python", py, *ROSVOT_TORCH, "--index-url", ROSVOT_TORCH_INDEX], cwd=root)
        _run([uv, "pip", "install", "--python", py, *ROSVOT_PACKAGES, "gdown"], cwd=root)
    ckpt = os.path.join(root, "checkpoints", "rosvot", "model.pt")
    if not os.path.exists(ckpt):
        zpath = os.path.join(root, "checkpoints.zip")
        if not os.path.exists(zpath):
            _run([py, "-m", "gdown", ROSVOT_CHECKPOINTS, "-O", zpath], cwd=root)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(root)
        if not os.path.exists(ckpt):
            raise SystemExit(f"checkpoints.zip did not contain checkpoints/rosvot/model.pt (see {root})")
        os.remove(zpath)
    _run([py, "-c", "import torch, librosa, pyworld; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"])
    print(f"ROSVOT ready in {root}")
    return 0


ENGINES = {"rosvot": rosvot}


def main(name: str, force: bool) -> int:
    if name not in ENGINES:
        print(f"unknown engine {name!r} ({', '.join(ENGINES)})", file=sys.stderr)
        return 1
    return ENGINES[name](force)
