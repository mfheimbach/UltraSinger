"""Step metrics: an intermediate artifact (after a pipeline step) against the reference chart.

The same engine as the final chart: notes are turned into a chart and scored with every family; words,
syllables, the pitch curve and found lyrics get the measures that fit what they are. The headline
metric of each kind (HEADLINE, higher is better) is what the workbench shows per step.

  words      word_acc (1 - word error rate), wer, cer, word_start_score (starts paired, tau as timing)
  lyrics     lyrics_acc of the best candidate (1 - word error rate)
  syllables  syllable_start_score, syllable_end_score, syllable_count_ratio, syllable_wer
  pitch      pitch_both: both directions, the mean of pitch_acc (share of the chart's sung frames where the
             curve is voiced and within half a semitone of the chart's pitch class) and pitch_precision
             (share of the curve's voiced frames that lie on a chart note at its pitch class: voicing
             where the chart sings nothing costs here); voicing_recall, pitch_acc_voiced; ref_fit and
             ref_offset_ms (how well the reference chart sits on the vocal: below 0.5 it is unreliable);
             oracle_pitch (pitch with the chart's own note boundaries)
  notes      note_score and every chart metric of the notes as a chart (the writer's pitch convention)
  file.txt   note_score and every chart metric of the written chart
"""

from __future__ import annotations

import numpy as np

from evaluation import usdx
from evaluation.metrics.common import _norm_words, use_text
from evaluation.metrics.notes import boundary_score
from evaluation.metrics.registry import resolve

HEADLINE = {"words": "word_acc", "lyrics": "lyrics_acc", "syllables": "syllable_start_score",
            "pitch": "pitch_both", "notes": "note_score", "file.txt": "note_score"}


def headline(params: dict | None = None) -> dict:
    """The main metric per checkpoint: the built-in, or a text metric metrics.yaml names (headline:)."""
    return {**HEADLINE, **((params or {}).get("headline") or {})}
# the chart metrics kept per notes step (all of them would be ~60 numbers per step and song)
NOTE_KEEP = ("note_score", "note_score_start", "note_score_end", "note_score_pitch", "note_score_text",
             "note_pairs", "note_missing", "note_extra", "start_bias_ms", "end_bias_ms", "pitch_err_semitones",
             "start_score", "end_score", "conp_f1", "con_f1", "wer", "time_pitch_iou", "line_f1", "voicing_recall")
ULTRASTAR_C4_MIDI = 48        # UltraStar pitch 0 = MIDI 48 (the writer's convention)
VOICED_CONF = 0.5             # a pitch frame counts as sung from this confidence on


def _words_with_starts(gt: usdx.Song) -> tuple[list[str], list[float]]:
    """The chart's words (as Song.words) and each word's start (its first syllable's)."""
    words, starts, cur, t0 = [], [], "", None
    for n in gt.notes:
        t = n.text.replace("~", "")
        if (t.startswith(" ") or n.line_start) and cur:
            words.append(cur), starts.append(t0)
            cur, t0 = "", None
        if t.strip() and t0 is None:
            t0 = n.start
        cur += t.strip()
        if t.endswith(" ") and cur:
            words.append(cur), starts.append(t0)
            cur, t0 = "", None
    if cur:
        words.append(cur), starts.append(t0)
    return words, starts


def _wer(ref: str, hyp: str) -> tuple[float, float]:
    import jiwer
    return jiwer.wer(ref, hyp or "<empty>"), jiwer.cer(ref, hyp or "<empty>")


def words_metrics(gt: usdx.Song, words: list, tau: float = 0.1) -> dict:
    out = {"word_count_ratio": len(words) / max(1, len(gt.words()))}
    gw, gs = _words_with_starts(gt)
    timed = [w.start for w in words if w.start is not None]
    if gs and timed:
        out["word_start_score"] = boundary_score(np.array([s for s in gs if s is not None]), np.array(timed), tau)
    if use_text(gt):
        ref = _norm_words(gw)
        if ref:
            wer, cer = _wer(ref, _norm_words([w.word for w in words]))
            out.update(wer=wer, cer=cer, word_acc=max(0.0, 1.0 - wer))
    return out


def lyrics_metrics(gt: usdx.Song, candidates: list) -> dict:
    plain = next((c.get("plain") for c in candidates or [] if (c.get("plain") or "").strip()), None)
    out = {"lyrics_found": 1.0 if plain else 0.0}
    if plain and use_text(gt):
        ref = _norm_words(gt.words())
        if ref:
            wer, cer = _wer(ref, _norm_words(plain.split()))
            out.update(wer=wer, cer=cer, lyrics_acc=max(0.0, 1.0 - wer))
    return out


def syllables_metrics(gt: usdx.Song, syllables: list, tau: float = 0.1) -> dict:
    g = [n for n in gt.notes if n.text.replace("~", "").strip() or n.pitched]
    out = {"syllable_count_ratio": len(syllables) / max(1, len(g))}
    if g and syllables:
        out["syllable_start_score"] = boundary_score(np.array([n.start for n in g]), np.array([s.start for s in syllables]), tau)
        out["syllable_end_score"] = boundary_score(np.array([n.end for n in g]), np.array([s.end for s in syllables]), tau)
    if use_text(gt):
        ref = _norm_words(gt.words())
        hyp = "".join(s.word + (" " if s.is_word_end else "") for s in syllables).split()
        if ref:
            out["syllable_wer"] = _wer(ref, _norm_words(hyp))[0]
    return out


def pitch_metrics(gt: usdx.Song, pitch) -> dict:
    t = np.asarray(pitch.times, float)
    f = np.asarray(pitch.frequencies, float)
    c = np.asarray(pitch.confidence, float)
    if not t.size:
        return {}
    want = np.full(t.size, np.nan)                  # the chart's pitch at every curve frame (MIDI, octave free)
    for n in gt.notes:
        if n.pitched:
            want[(t >= n.start) & (t < n.end)] = n.pitch + ULTRASTAR_C4_MIDI
    sung = ~np.isnan(want)
    if not sung.any():
        return {}
    voiced = (f > 0) & (c >= VOICED_CONF)
    midi = np.where(f > 0, 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440.0), np.nan)
    d = np.abs(midi - want) % 12
    ok = sung & voiced & (np.minimum(d, 12 - d) <= 0.5)
    both = sung & voiced
    fit, offset = reference_fit(gt, t, midi, voiced)
    acc = float(ok.sum() / sung.sum())
    prec = float(ok.sum() / voiced.sum()) if voiced.any() else 0.0
    return {"pitch_both": (acc + prec) / 2, "pitch_acc": acc, "pitch_precision": prec,
            "ref_fit": fit, "ref_offset_ms": offset, "oracle_pitch": oracle_pitch(gt, t - (offset / 1000 if offset == offset else 0.0), midi, voiced),
            "voicing_recall": float(both.sum() / sung.sum()),
            "pitch_acc_voiced": float(ok.sum() / both.sum()) if both.any() else float("nan"),
            "voicing_false_alarm": float((voiced & ~sung).sum() / max(1, (~sung).sum()))}


def reference_fit(gt: usdx.Song, t, midi, voiced, search: float = 1.2) -> tuple[float, float]:
    """How well the chart sits on the sung pitch, from the chart and the vocal alone (never our notes):
    the share of voiced frames inside the chart's pitched notes within one semitone (octaves folded), at
    the time shift within +-search s that fits best (weighted by how many frames it covers); and that
    shift in ms. A low fit: bad timing, another version of the song, or a voice the tracker cannot
    follow; such a reference misleads every metric (idea and rule from MrDix's chart benchmark)."""
    hop = 0.01
    end = max((n.end for n in gt.notes), default=0.0) + search + 1.0
    grid = np.full(int(end / hop) + 1, np.nan)
    for n in gt.notes:
        if n.pitched:
            grid[int(n.start / hop): int(n.end / hop)] = n.pitch + ULTRASTAR_C4_MIDI
    idx = np.round(t[voiced] / hop).astype(int)
    m = midi[voiced]
    best = (0.0, -1.0, float("nan"))
    k = int(round(search / hop))
    for s in range(-k, k + 1):
        j = idx - s
        ok = (j >= 0) & (j < grid.size)
        target = np.full(idx.size, np.nan)
        target[ok] = grid[j[ok]]
        inside = ~np.isnan(target)
        if inside.sum() < 50:
            continue
        d = np.abs(m[inside] - target[inside]) % 12
        f = float(np.mean(np.minimum(d, 12 - d) <= 1))
        if f * inside.sum() > best[1]:
            best = (s * hop * 1000, f * inside.sum(), f)
    return best[2], best[0]


def oracle_pitch(gt: usdx.Song, t, midi, voiced) -> float:
    """Pitch accuracy with the chart's own note boundaries: the median voiced pitch of each chart note
    within one semitone of it (octaves folded). High here and low in the notes' pitch: the loss is in
    the note segmentation, not in the pitch tracker (from MrDix's chart benchmark)."""
    hits = []
    for n in gt.notes:
        if not n.pitched:
            continue
        sel = voiced & (t >= n.start) & (t < n.end)
        if sel.sum() < 2:
            continue
        d = abs(float(np.round(np.median(midi[sel]))) - (n.pitch + ULTRASTAR_C4_MIDI)) % 12
        hits.append(min(d, 12 - d) <= 1)
    return float(np.mean(hits)) if hits else float("nan")


def notes_song(gt: usdx.Song, notes: list) -> usdx.Song:
    """Notes as the writer would chart them (seconds, the writer's pitch convention, its texts)."""
    import librosa
    s = usdx.Song(path="", headers={"LANGUAGE": gt.headers.get("LANGUAGE", "")})
    s.notes = [usdx.Note(getattr(n, "kind", None) or ":", float(n.start), float(n.end),
                         int(librosa.note_to_midi(n.note)) - ULTRASTAR_C4_MIDI, n.word, bool(getattr(n, "line_start", False)))
               for n in notes]
    return s


def chart_subset(values: dict) -> dict:
    return {k: v for k, v in values.items() if k in NOTE_KEEP}


def measure(artifact: str, value, gt: usdx.Song, params: dict | None = None) -> dict:
    """The step metrics of one artifact (empty for kinds that are not compared)."""
    from evaluation import metrics
    tau = resolve(params)["timing"]["tau"]
    kind = artifact.split(".", 1)[0] if artifact != "file.txt" else "file.txt"
    if kind in ("words", "lyrics", "syllables"):
        from evaluation import lines, textmetrics
        out = (words_metrics(gt, value, tau) if kind == "words" else lyrics_metrics(gt, value) if kind == "lyrics"
               else syllables_metrics(gt, value, tau))
        return {**out, **textmetrics.values((params or {}).get("text"), kind, gt, lines.view(artifact, value))}
    if kind == "pitch":
        return pitch_metrics(gt, value)
    if kind == "notes":
        return chart_subset(metrics.evaluate(gt, notes_song(gt, value), params))
    if kind == "file.txt":
        return chart_subset(metrics.evaluate(gt, usdx.read(value), params))
    return {}
