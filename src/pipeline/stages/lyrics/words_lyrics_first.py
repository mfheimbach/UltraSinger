"""Shim for stage `words.lyrics_first` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.core import Stage, stage
from pipeline.log import get

log = get("stages")


@stage
class LyricsFirst(Stage):
    """words + lyrics -> words from the published lyrics where they fit this recording, else the
    transcription. Per song, the first that applies:
      1. synced lyrics (LRC) that fit: each line aligned with wav2vec2 inside its own time window (the LRC
         times moved by the offset that fits the transcription), so a line is never placed far away;
      2. plain lyrics that fit: aligned over the whole song (plain=align) or the transcription's misheard
         words replaced, timing kept (plain=correct);
      3. the transcription as it is (logged as a fallback).
    "Fit": at least min_match of the transcribed words are found, in order, in the lyrics (else the lyrics
    belong to another version or song). Needs lyrics.lrclib before it. An alternative to transcription
    alone, off by default."""
    name = "words.lyrics_first"
    inputs = {"audio": "audio.processed", "lyrics": "lyrics", "words": "words", "language": "language"}
    outputs = {"words": "words"}

    @dataclass
    class Params:
        min_match: float
        synced: bool
        plain: str
        lead: float
        max_offset: float
        last_line: float
        align_model: str | None

    def run(self, ctx, audio, lyrics, words, language):
        from modules.Speech_Recognition import lyrics_lookup as ll
        p = self.params
        scored = sorted(((ll.match_share(words, c.get("plain") or ""), i, c) for i, c in enumerate(lyrics or [])),
                        key=lambda x: (-x[0], x[1]))           # best fit; ties: the closer duration
        share, _, cand = scored[0] if scored else (0.0, 0, None)
        if cand is None or share < p.min_match:
            log.warning("FALLBACK words.lyrics_first: transcription kept ("
                        + (f"best lyrics match {share:.0%} < {p.min_match:.0%}" if cand else "no lyrics found") + ")")
            return {"words": words}
        if p.synced and cand.get("synced"):
            out = self._synced(ctx, audio, cand["synced"], words, language)
            if out is not None:
                log.info(f"words.lyrics_first: synced lyrics ({share:.0%} of the transcribed words match)")
                return {"words": out}
        if p.plain == "align":
            from modules.Speech_Recognition.Whisper import align_lyrics_with_whisperx
            res = align_lyrics_with_whisperx(audio, cand["plain"], language, ctx.device, p.align_model)
            res.rounded()
            log.info(f"words.lyrics_first: plain lyrics aligned ({share:.0%} match)")
            return {"words": res.transcribed_data}
        if p.plain == "correct":
            fixed, _ = ll.correct_words(words, cand["plain"], p.min_match, 2.0)
            if fixed is not None:
                log.info(f"words.lyrics_first: transcription corrected with plain lyrics ({share:.0%} match)")
                return {"words": fixed}
        log.warning(f"FALLBACK words.lyrics_first: transcription kept (no synced lyrics; plain={p.plain})")
        return {"words": words}

    def _synced(self, ctx, audio, lrc, words, language):
        import librosa

        from modules.Speech_Recognition import lyrics_lookup as ll
        from modules.Speech_Recognition.Whisper import align_segments
        p = self.params
        lines = ll.parse_lrc(lrc)
        if sum(1 for _, t in lines if t) < 3:
            return None
        offset, votes = ll.lrc_offset(words, lines, p.max_offset)
        segs = ll.line_windows(lines, offset, p.lead, p.last_line, librosa.get_duration(path=audio))
        if not segs:
            return None
        log.info(f"words.lyrics_first: {len(segs)} lines, LRC offset {offset:+.2f} s ({votes} lines agree)")
        res = align_segments(audio, segs, language, ctx.device, p.align_model)
        res.rounded()
        return sorted(res.transcribed_data, key=lambda w: (w.start is None, w.start or 0.0))
