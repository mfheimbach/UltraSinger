"""Note-level operations on MidiSegment lists. All behaviour comes from explicit parameters."""

import librosa
import numpy as np

from modules.Midi.MidiSegment import MidiSegment
from modules.Midi.note_length_calculator import get_sixteenth_note_second
from modules.Pitcher.pitched_data import PitchedData
from modules.Speech_Recognition.TranscribedData import TranscribedData


MIN_ITEM_SECONDS = 0.01   # shorter items after trimming are merged into a neighbour


def trim_overlaps(items):
    """Shallow copies of time-sorted items (syllables or notes) with each end cut back to the next start.
    Onsets are the reliable edge (on the bench: median onset error 46 ms vs 115 ms for ends, ends biased
    late), so where two items overlap the earlier one gives way. An item left shorter than
    MIN_ITEM_SECONDS (two items with the same onset, or one without length) is merged into the next
    one (the last into the previous): its text stays, no zero-length note is made."""
    import copy
    out = [copy.copy(x) for x in items]
    for a, b in zip(out, out[1:]):
        if a.end > b.start:
            a.end = b.start
    merged = []
    for i, x in enumerate(out):
        if x.end - x.start >= MIN_ITEM_SECONDS:
            merged.append(x)
        elif i + 1 < len(out):
            nxt = out[i + 1]
            nxt.start = min(nxt.start, x.start)
            nxt.word = _join(x, nxt.word)
        elif merged:
            merged[-1].end = max(merged[-1].end, x.end)
            merged[-1].word = _join(merged[-1], x.word)
            if hasattr(x, "is_word_end"):
                merged[-1].is_word_end = x.is_word_end
        else:
            merged.append(x)
    return merged


def _join(first, second_text: str) -> str:
    """Text of `first` followed by `second_text`, with a space when `first` ends a word."""
    a = getattr(first, "word", "")
    word_like = any(ch.isalnum() for ch in second_text)
    if getattr(first, "is_word_end", False) and a.strip() and word_like:
        return a.rstrip() + " " + second_text.lstrip()
    return a + second_text


def apply_game_pitches(midi_segments, game_pitches) -> None:
    """GAME's pitch replaces the pitch-track note where GAME has one (unquantized; see quantize_notes)."""
    if len(midi_segments) != len(game_pitches):
        raise ValueError(f"GAME pitches ({len(game_pitches)}) and notes ({len(midi_segments)}) don't line up: "
                         "notes.game_pitch must follow notes.from_pitch on the same syllables")
    for seg, midi in zip(midi_segments, game_pitches):
        if midi is None:
            continue
        seg.note = librosa.midi_to_note(int(round(midi)), unicode=False)
        seg.pitch = float(midi)
        seg.pitch_from = "game"


def fill_pitch(notes, replace: tuple[str, ...], max_gap: float) -> int:
    """Notes whose pitch came from `replace` sources (none: no voiced frame, C4; voiced: no confident frame)
    take the pitch of their sure neighbours (pitch from GAME or confident frames): interpolated in time
    between the nearest sure note before and after, or the one there is, if within max_gap seconds.
    Returns how many notes changed."""
    sure = [i for i, n in enumerate(notes) if getattr(n, "pitch_from", "") in ("game", "confident") and n.pitch is not None]
    changed = 0
    for i, n in enumerate(notes):
        if getattr(n, "pitch_from", "") not in replace:
            continue
        k = np.searchsorted(sure, i)
        before = notes[sure[k - 1]] if k > 0 else None
        after = notes[sure[k]] if k < len(sure) else None
        if before is not None and n.start - before.end > max_gap:
            before = None
        if after is not None and after.start - n.end > max_gap:
            after = None
        if before is None and after is None:
            continue
        if before is not None and after is not None:
            a, b = (before.start + before.end) / 2, (after.start + after.end) / 2
            w = 0.5 if b <= a else min(1.0, max(0.0, ((n.start + n.end) / 2 - a) / (b - a)))
            midi = before.pitch + w * (after.pitch - before.pitch)
        else:
            midi = (before or after).pitch
        n.pitch, n.pitch_from = float(midi), "neighbours"
        n.note = librosa.midi_to_note(int(round(midi)), unicode=False)
        changed += 1
    return changed


def quantize_notes(midi_segments, allowed_notes: set[str], min_offset: float) -> int:
    """Out-of-key notes to the nearest note of the key (limited by min_offset, using each note's
    unrounded pitch). Returns how many notes changed."""
    from modules.Midi.key_quantize import quantize_note_to_key
    changed = 0
    for seg in midi_segments:
        note = quantize_note_to_key(seg.note, allowed_notes, seg.pitch, min_offset)
        changed += note != seg.note
        seg.note = note
    return changed


def snap_note_edges(midi_segments: list[MidiSegment], pitched_data: PitchedData, max_shift: float,
                    conf_threshold: float, min_gap: float, min_len: float) -> None:
    """Move note starts/ends that border a pause onto the voicing on/offset (within max_shift).
    Edges between touching notes are pitch changes and stay where they are."""
    times = np.asarray(pitched_data.times)
    voiced = (np.asarray(pitched_data.confidence) >= conf_threshold) & (np.asarray(pitched_data.frequencies) > 0)
    if len(times) < 2:
        return
    hop = float(np.median(np.diff(times)))

    def is_voiced(t):
        i = int(np.searchsorted(times, t))
        return 0 <= i < len(voiced) and voiced[i]

    for k, seg in enumerate(midi_segments):
        prev_end = midi_segments[k - 1].end if k > 0 else 0.0
        next_start = midi_segments[k + 1].start if k + 1 < len(midi_segments) else float("inf")
        if seg.start - prev_end > min_gap:
            t = seg.start
            if is_voiced(t):  # singing already started: move the start back to the onset
                while t - hop > max(prev_end + min_gap, seg.start - max_shift) and is_voiced(t - hop):
                    t -= hop
            else:  # nothing sung yet: move the start forward to the onset
                limit = min(seg.start + max_shift, seg.end - min_len)
                while t + hop < limit and not is_voiced(t):
                    t += hop
                if not is_voiced(t):
                    t = seg.start
            seg.start = t
        if next_start - seg.end > min_gap:
            t = seg.end
            if is_voiced(t):
                while t + hop < min(next_start - min_gap, seg.end + max_shift) and is_voiced(t + hop):
                    t += hop
            else:
                limit = max(seg.end - max_shift, seg.start + min_len)
                while t - hop > limit and not is_voiced(t):
                    t -= hop
                if not is_voiced(t):
                    t = seg.end
            seg.end = t


MIN_NOTE_S = 0.001           # the shortest note a timing step may leave (the contract wants length > 0)


def apply_timing_calibration(midi_segments: list[MidiSegment], offset: float, end_extension: float,
                             min_len: float) -> None:
    """Shift all notes by offset and lengthen them by end_extension, without overlaps (the next onset wins
    over the minimum length). Every note keeps a positive length: where the shift would squash it (notes
    pressed against 0 s by a negative offset, a shortening end_extension with min_len 0), it keeps
    MIN_NOTE_S and the next note starts after it."""
    prev_end = 0.0
    for i, seg in enumerate(midi_segments):
        start = max(prev_end, seg.start + offset)
        end = max(seg.end + offset + end_extension, start + min_len)
        if i + 1 < len(midi_segments):
            end = min(end, midi_segments[i + 1].start + offset)
        seg.start, seg.end = start, max(end, start + MIN_NOTE_S)
        prev_end = seg.end


def merge_syllable_segments(midi_segments: list[MidiSegment],
                            transcribed_data: list[TranscribedData],
                            real_bpm: float, slides: bool, same_pitch_syllables: bool,
                            slide_max_semitones: int, slide_max_sixteenths: float,
                            breath_pause_sixteenths: float) -> tuple[list[MidiSegment], list[TranscribedData]]:
    """Merge sub-segments of a syllable where the pitch is the same

    This function handles three cases:
    1. Merge consecutive ~ segments with the SAME pitch (same note held)
    2. Detect and merge SLIDES: short ~ segments with ±1-2 semitone jumps between syllables
    3. Merge ANY consecutive segments (including regular syllables) with the SAME pitch into one word
    """

    sixteenth_note = get_sixteenth_note_second(real_bpm)
    # Slides are typically very short (1-2 16th notes)
    max_slide_duration = sixteenth_note * slide_max_sixteenths

    new_data = []
    new_midi_notes = []

    previous_data = None

    for i, data in enumerate(transcribed_data):
        # Check if previous element exists
        is_same_note = i > 0 and midi_segments[i].note == midi_segments[i - 1].note
        has_breath_pause = False

        if previous_data is not None:
            has_breath_pause = (data.start - previous_data.end) > sixteenth_note * breath_pause_sixteenths

        # Check if current word is a ~ segment (continuation marker)
        current_word_stripped = str(data.word).strip()
        is_tilde_segment = current_word_stripped == "~"

        # Slide detection: Detect short ~ segments with small pitch jumps
        is_potential_slide = False
        if i > 0 and is_tilde_segment:
            duration = data.end - data.start

            # Calculate pitch jump in semitones
            try:
                prev_midi = librosa.note_to_midi(midi_segments[i - 1].note)
                curr_midi = librosa.note_to_midi(midi_segments[i].note)
                semitone_diff = abs(curr_midi - prev_midi)

                # Slide: Short duration AND small pitch jump (1-2 semitones)
                is_potential_slide = (slides and
                                     duration <= max_slide_duration and
                                     semitone_diff <= slide_max_semitones and
                                     semitone_diff > 0)
            except:
                # Ignore slide detection on error
                pass

        # Check if current segment should be merged with previous due to same pitch
        should_merge_same_pitch = False
        # upstream 0.0.13 (#326 follow-up): merge only into a note this one reaches past the start of, never shorter
        # the note's own times, not the syllable's: a step before (notes.timing_tree) may have moved the notes only
        note_end = midi_segments[i].end
        can_extend_previous = bool(new_midi_notes) and note_end > new_midi_notes[-1].start
        if (same_pitch_syllables and can_extend_previous and
            i > 0 and
            previous_data is not None and
            not is_tilde_segment and  # Not a ~ segment
            is_same_note and
            not has_breath_pause and
            not previous_data.is_word_end):  # Don't merge across word boundaries
            should_merge_same_pitch = True

        should_merge_tilde = (is_tilde_segment and
                             previous_data is not None and
                             (is_same_note or is_potential_slide) and
                             not has_breath_pause and
                             can_extend_previous)

        if should_merge_tilde:
            merged_end = max(new_midi_notes[-1].end, note_end)
            new_data[-1].end = merged_end
            new_midi_notes[-1].end = merged_end

            # For slides: Keep the original note (not the transition note)
            if is_potential_slide and not is_same_note:
                new_midi_notes[-1].note = midi_segments[i - 1].note

            # Take over space and word_end flag from current segment
            # "~ " means end of word - add space to previous segment
            if str(data.word).endswith(" "):
                if not new_data[-1].word.endswith(" "):
                    new_data[-1].word += " "
                if not new_midi_notes[-1].word.endswith(" "):
                    new_midi_notes[-1].word += " "
                new_data[-1].is_word_end = True

        elif should_merge_same_pitch:
            # Merge regular syllable with previous syllable (same pitch)
            merged_end = max(new_midi_notes[-1].end, note_end)
            new_data[-1].end = merged_end
            new_midi_notes[-1].end = merged_end

            # Check if current word has space at end before stripping
            has_space = str(data.word).endswith(" ")

            # Concatenate the words (remove trailing space from previous, add current word)
            prev_word = new_data[-1].word.rstrip()
            curr_word = data.word.rstrip()

            # Remove ~ from BOTH previous and current word if present
            if prev_word == "~":
                prev_word = ""
            if curr_word.startswith("~"):
                curr_word = curr_word[1:]

            # Concatenate
            new_data[-1].word = prev_word + curr_word
            new_midi_notes[-1].word = prev_word + curr_word

            # Preserve space at end if current segment had it
            if has_space:
                new_data[-1].word += " "
                new_midi_notes[-1].word += " "

            if data.is_word_end:
                new_data[-1].is_word_end = True
                new_data[-1].is_hyphen = False
            else:
                # Keep hyphen status if either segment was hyphenated
                new_data[-1].is_hyphen = new_data[-1].is_hyphen or data.is_hyphen

        else:
            # Add as new segment
            new_data.append(data)
            new_midi_notes.append(midi_segments[i])

        previous_data = data

    return new_midi_notes, new_data



def repair_octaves(notes, window: int, threshold: float) -> int:
    """A note more than `threshold` semitones from the median of its `window` neighbours on each side (on
    both sides, same direction: a lone jump, not the start of a higher phrase) moves by whole octaves towards
    them (an octave error of the pitch track: the games draw octaves, the score folds them). Notes are
    repaired in order, later ones compared to repaired ones. Freestyle/rap notes neither move nor count.
    Returns how many notes moved."""
    idx = [i for i, n in enumerate(notes) if n.pitch is not None and getattr(n, "kind", ":") in (":", "*")]
    p = np.array([float(notes[i].pitch) for i in idx])
    moved = 0
    for j, i in enumerate(idx):
        sides = [x for x in (p[max(0, j - window):j], p[j + 1:j + 1 + window]) if x.size]
        if not sides or sum(x.size for x in sides) < 2:
            continue
        ds = [p[j] - float(np.median(x)) for x in sides]
        if not all(abs(d) > threshold for d in ds) or len({d > 0 for d in ds}) > 1:
            continue
        d = float(np.mean(ds))
        k = int(np.round(d / 12))
        if k == 0 or abs(d - 12 * k) >= abs(d):
            continue
        p[j] -= 12 * k
        n = notes[i]
        n.pitch = float(n.pitch) - 12 * k
        n.note = librosa.midi_to_note(int(round(n.pitch)), unicode=False)
        moved += 1
    return moved


def mark_golden(notes, times, f0, share: float, min_seconds: float, max_wobble: float, min_spacing: float) -> int:
    """Golden notes ("*") by rule: held notes (>= min_seconds) on a steady pitch (the voiced frames' spread
    within max_wobble semitones), longest first, at most `share` of the notes, none within min_spacing seconds
    of another golden note. Returns how many notes became golden."""
    t, f = np.asarray(times, float), np.asarray(f0, float)
    cand = []
    for i, n in enumerate(notes):
        if getattr(n, "kind", ":") != ":" or n.end - n.start < min_seconds:
            continue
        a, b = np.searchsorted(t, [n.start, n.end])
        v = f[a:b][f[a:b] > 0]
        if v.size < 3:
            continue
        semis = 12 * np.log2(v / np.median(v))
        if float(np.percentile(semis, 90) - np.percentile(semis, 10)) <= max_wobble:
            cand.append((n.end - n.start, i))
    budget = int(share * len(notes))
    have = [i for i, n in enumerate(notes) if getattr(n, "kind", ":") == "*"]      # already golden: count and space
    chosen: list = list(have)
    for _, i in sorted(cand, reverse=True):
        if len(chosen) >= budget:
            break
        n = notes[i]
        if all(n.start - notes[c].end >= min_spacing or notes[c].start - n.end >= min_spacing for c in chosen):
            chosen.append(i)
    new = chosen[len(have):]
    for i in new:
        notes[i].kind = "*"
    return len(new)
