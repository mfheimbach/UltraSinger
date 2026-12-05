"""Shim for stage `segment.phoneme_starts` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class PhonemeStarts(Stage):
    """syllables -> syllables whose words start where their sounds begin: a phoneme recognizer hears a word
    sung on a vowel held from the word before, which the letter-based word timing starts too late
    (modules.Speech_Recognition.phoneme_starts; after MrDix's fork). Phonemes from gruut or eSpeak NG."""
    name = "segment.phoneme_starts"
    inputs = {"syllables": "syllables|words", "audio": "audio.lead|audio.vocals", "language": "language"}
    outputs = {"syllables": "@syllables"}

    @dataclass
    class Params:
        backend: str
        min_lead: float
        max_lead: float
        min_into: float
        min_margin: float
        min_part: float
        phrase_gap: float
        pad: float

    def run(self, ctx, syllables, audio, language):
        import librosa

        from modules.Speech_Recognition import phoneme_starts as ps
        p = self.params
        log = logging.getLogger("ultrasinger.stages")
        phon = None

        def phonemes_for(vocab):
            nonlocal phon
            phon = ps.Phonemes(p.backend, language, vocab)
            return phon
        aligner = ps.Aligner(ctx.device, phonemes_for)
        if not phon.lang:
            log.warning(f"FALLBACK segment.phoneme_starts: no {p.backend} phonemes for language {language!r}: words unchanged")
            return {"syllables": syllables}
        samples, _ = librosa.load(audio, sr=ps.SAMPLE_RATE, mono=True)
        params = ps.Params(**{k: getattr(p, k) for k in ps.Params.__dataclass_fields__})
        moves = ps.earlier_starts(aligner, syllables, samples, params)
        if ctx.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
        log.info(f"{len(moves)} words start earlier, where their sounds begin ({p.backend})")
        return {"syllables": ps.move_starts(syllables, moves)}
