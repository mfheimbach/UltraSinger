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
    inputs = {"notes": "notes", "pitch": "pitch", "beats": "beats", "syllables": "syllables", "mix": "audio.mix",
              "vocals": "audio.vocals"}
    optional_inputs = ("beats", "syllables", "mix", "vocals")    # the cues a model trained with --cues reads
    outputs = {"notes": "notes"}

    @dataclass
    class Params:
        model: str
        shrink: float               # share of the start correction
        end_shrink: float           # share of the end correction
        max_shift: float
        min_len: float
        min_gap: float
        starts: bool
        ends: bool
        line_gaps_before: bool      # line breaks measure pauses on the notes as they were before this step

    def run(self, ctx, notes, pitch, beats=None, syllables=None, mix=None, vocals=None):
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
        used = set(model.info.get("cue_features") or ([] if not model.info.get("beats") else tt.BEAT_FEATURES))
        groups = {g for g, cols in tt.CUE_GROUPS.items() if used & set(cols)}
        cues = {}
        if groups & {"beats", "grid"}:
            if beats and beats.get("times"):
                cues["beats"] = beats["times"]
            else:
                logging.getLogger("ultrasinger.stages").warning(
                    "FALLBACK notes.timing_tree: the model reads the beat grid, but no beats came (turn on the beats "
                    "step); its beat inputs stay empty")
        if "syllables" in groups and syllables:
            cues["syllables"] = [(s.start, s.end, bool(getattr(s, "is_word_end", False))) for s in syllables
                                 if s.start is not None and s.end is not None]
        if "mix_onsets" in groups and mix:
            cues["mix"] = tt.audio_cues_cached(mix)
        if "vocal" in groups and vocals:
            cues["vocal"] = tt.audio_cues_cached(vocals)
        x = tt.features([n.start for n in pitched], [n.end for n in pitched], midi, t, m, cues=cues)
        if p.line_gaps_before:          # the tree's new gaps are no pauses of the singing: line breaks use these
            for n in pitched:
                if not hasattr(n, "gap_start"):
                    n.gap_start, n.gap_end = float(n.start), float(n.end)
        ms, me = tt.apply(pitched, model.predict(x), p.shrink, p.max_shift, p.min_len, p.starts, p.ends, p.min_gap,
                          p.end_shrink)
        logging.getLogger("ultrasinger.stages").info(
            f"notes.timing_tree ({model.info.get('tap')}): {ms} starts, {me} ends moved of {len(pitched)}")
        return {"notes": notes}
