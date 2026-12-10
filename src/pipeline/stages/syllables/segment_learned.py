"""Shim for stage `segment.learned` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SegmentLearned(Stage):
    """syllables -> syllables split onto the notes a small trained network hears on the vocal (note /
    freestyle / nothing and note starts every 16 ms; modules.Segmentation, ported from MrDix's fork; model:
    `us train segmentation`), placed in order like segment.onto_notes; + the notes' pitches in aux.game,
    as segment.game gives them. A candidate in GAME's place (segment.game.use=segment.learned)."""
    name = "segment.learned"
    model_params = ("model",)           # trained files: part of the evaluation key (engine._files)
    inputs = {"syllables": "syllables|words", "audio": "audio.lead|audio.vocals", "pitch": "pitch"}
    outputs = {"syllables": "@syllables", "game": "aux.game"}

    @dataclass
    class Params:
        model: str
        max_shift: float
        skip_note: float
        no_note: float
        split: float
        max_notes: int

    def run(self, ctx, syllables, audio, pitch):
        from modules.Midi.note_ops import trim_overlaps
        from modules.Midi.place_on_notes import place
        from modules.Segmentation.decode import decode_notes
        from modules.Segmentation.features import analyse, model_input
        from modules.Segmentation.model import load_model, predict
        from modules.Speech_Recognition.TranscribedData import TranscribedData
        p = self.params
        path = os.path.expanduser(p.model)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"segment.learned: no model at {path}: us train segmentation --extract, then us train segmentation")
        device = "cuda" if ctx.device.startswith("cuda") else "cpu"
        model, decode = load_model(path, device)
        a = analyse(audio, pitch.times, pitch.frequencies, pitch.confidence)
        probs, on = predict(model, model_input(a), device)
        notes = decode_notes(probs, on, a, **decode)
        placed, c = place(trim_overlaps(syllables), [(n.start, n.end) for n in notes], p.max_shift, p.skip_note,
                          p.no_note, p.split, p.max_notes)
        out, pitches = [], []
        for s, block in zip(placed, c["blocks"]):
            if block is None:
                out.append(s)
                pitches.append(None)
                continue
            mine = notes[block[0]: block[1] + 1]
            space = str(s.word).endswith(" ")
            for k, n in enumerate(mine):
                seg = copy.deepcopy(s) if k == 0 else TranscribedData()
                seg.start, seg.end = n.start, n.end
                if len(mine) > 1:
                    seg.word = (s.word[:-1] if space else s.word) if k == 0 else "~"
                    seg.is_hyphen, seg.is_word_end = True, False
                out.append(seg)
                pitches.append(float(n.midi))
            if len(mine) > 1 and space:
                out[-1].word += " "
                out[-1].is_word_end = True
        for seg, pitch_ in zip(out, pitches):             # no overlaps, no zero-length pieces (their text joins
            seg.learned_pitch = pitch_                     # the next): the notes after this need a length
        out = trim_overlaps(sorted(out, key=lambda x: x.start))
        pitches = [getattr(seg, "learned_pitch", None) for seg in out]
        for seg in out:
            if hasattr(seg, "learned_pitch"):
                del seg.learned_pitch
        logging.getLogger("ultrasinger.stages").info(
            f"learned segmentation: {len(notes)} notes heard, {c['placed']} of {len(placed)} syllables placed on them, "
            f"{c['skipped_notes']} notes without a syllable")
        return {"syllables": out, "game": pitches}
