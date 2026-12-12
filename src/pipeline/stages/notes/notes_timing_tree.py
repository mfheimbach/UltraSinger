"""Shim for stage `notes.timing_tree` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class TimingTree(Stage):
    """notes + pitch track -> note starts and ends moved by a learned correction (us train timing --tap STEP,
    STEP being the step this one runs after). Off until measured."""
    name = "notes.timing_tree"
    model_params = ("model",)           # trained files: part of the evaluation key (engine._files)
    inputs = {"notes": "notes", "pitch": "pitch"}
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        model: str
        shrink: float
        max_shift: float
        min_len: float
        min_gap: float
        starts: bool
        ends: bool

    def run(self, ctx, notes, pitch):
        import logging
        import os

        import numpy as np

        from evaluation.metrics.steps import VOICED_CONF
        from modules.Midi import timing_tree as tt
        p = self.params
        path = os.path.expanduser(p.model)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"notes.timing_tree: no model at {path} (us train timing --tap ...)")
        model = tt.load(path)
        t = np.asarray(pitch.times, float)
        f = np.asarray(pitch.frequencies, float)
        c = np.asarray(pitch.confidence, float)
        m = np.where((f > 0) & (c >= VOICED_CONF), 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440.0), np.nan)
        order = sorted(range(len(notes)), key=lambda i: notes[i].start)
        pitched = [notes[i] for i in order if getattr(notes[i], "kind", None) != "freestyle"]
        import librosa
        midi = np.array([float(librosa.note_to_midi(n.note)) for n in pitched])
        x = tt.features([n.start for n in pitched], [n.end for n in pitched], midi, t, m)
        ms, me = tt.apply(pitched, model.predict(x), p.shrink, p.max_shift, p.min_len, p.starts, p.ends, p.min_gap)
        logging.getLogger("ultrasinger.stages").info(
            f"notes.timing_tree ({model.info.get('tap')}): {ms} starts, {me} ends moved of {len(pitched)}")
        return {"notes": notes}
