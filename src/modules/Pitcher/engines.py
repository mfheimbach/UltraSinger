"""Alternative pitch trackers, each -> PitchedData on a 10 ms grid (like RMVPE): times, frequency
(0 where unvoiced) and a 0..1 confidence.

  crepe  torchcrepe (MIT; weights in the package): CREPE, Viterbi decoding, periodicity as confidence
  fcpe   torchfcpe (MIT; weights in the package): FCPE, fast; voiced/unvoiced from its own decision

Install with `uv sync --extra pitch`.
"""

from __future__ import annotations

import logging

import numpy as np

from modules.Pitcher.pitched_data import PitchedData

log = logging.getLogger("ultrasinger.pitch")

SR = 16000
HOP_SECONDS = 0.01


def _load(audio_path: str) -> np.ndarray:
    import librosa
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    return y.astype(np.float32)


def _torch_device(device: str) -> str:
    return "cuda" if device == "cuda" else "cpu"


def crepe(audio_path: str, device: str, model: str, threshold: float, fmin: float, fmax: float,
          batch_size: int) -> PitchedData:
    """CREPE ('full' or 'tiny'); frames with periodicity below threshold are unvoiced."""
    import torch
    import torchcrepe
    y = _load(audio_path)
    hop = int(SR * HOP_SECONDS)
    with torch.inference_mode():
        f0, periodicity = torchcrepe.predict(torch.from_numpy(y)[None], SR, hop, fmin, fmax, model,
                                             return_periodicity=True, batch_size=batch_size,
                                             device=_torch_device(device), pad=True)
        periodicity = torchcrepe.filter.median(periodicity, 3)
    f0, conf = f0[0].cpu().numpy().astype(float), periodicity[0].cpu().numpy().astype(float)
    f0[conf < threshold] = 0.0
    times = np.arange(len(f0)) * HOP_SECONDS
    return PitchedData(times.tolist(), f0.tolist(), conf.tolist())


def fcpe(audio_path: str, device: str, threshold: float, fmin: float, fmax: float) -> PitchedData:
    """FCPE; its voiced/unvoiced decision at `threshold` (confidence 1 voiced, 0 unvoiced)."""
    import torch
    import torchfcpe
    y = _load(audio_path)
    n = int(np.ceil(len(y) / SR / HOP_SECONDS))
    dev = _torch_device(device)
    model = torchfcpe.spawn_bundled_infer_model(dev)
    with torch.inference_mode():
        f0 = model.infer(torch.from_numpy(y)[None, :, None].to(dev), SR, decoder_mode="local_argmax",
                         threshold=threshold, f0_min=fmin, f0_max=fmax, interp_uv=False,
                         output_interp_target_length=n)
    f0 = f0.squeeze().cpu().numpy().astype(float)
    f0[~np.isfinite(f0)] = 0.0
    conf = (f0 > 0).astype(float)
    times = np.arange(len(f0)) * HOP_SECONDS
    return PitchedData(times.tolist(), f0.tolist(), conf.tolist())
