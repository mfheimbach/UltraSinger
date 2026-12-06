"""words.lyrics_first: synced lyrics line by line in their own windows (LRC times moved to fit), plain
lyrics aligned or as corrections, the transcription when no lyrics fit."""
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules.Speech_Recognition import lyrics_lookup as ll
from modules.Speech_Recognition.TranscribedData import TranscribedData

LRC = """[ar:Someone]
[00:10.00]hello darkness my old friend
[00:14.50]i have come to talk with you again
[00:19.00]
[00:21.00][00:40.00]because a vision softly creeping
[00:25.00]left its seeds while i was sleeping"""


def words(text, start=0.0, step=0.5):
    return [TranscribedData(word=w + " ", start=start + k * step, end=start + k * step + 0.4) for k, w in enumerate(text.split())]


def test_parse_lrc_repeats_tags_and_empty_lines():
    lines = ll.parse_lrc(LRC)
    assert [t for t, _ in lines] == [10.0, 14.5, 19.0, 21.0, 25.0, 40.0]
    assert lines[2] == (19.0, "") and lines[5][1] == lines[3][1] == "because a vision softly creeping"


def test_offset_from_the_transcription_and_windows_that_tile():
    lines = ll.parse_lrc(LRC)
    heard = words("hello darkness my old friend", 11.2) + words("i have come to talk with you again", 15.7) \
        + words("because a vision softly creeping", 22.2)
    off, votes = ll.lrc_offset(heard, lines, max_offset=20)
    assert off == pytest.approx(1.2) and votes == 3
    assert ll.lrc_offset(heard[:6], lines, 20) == (0.0, 2)                     # two lines: too few votes, no shift
    segs = ll.line_windows(lines, off, lead=0.3, last_line=8.0, duration=45.0)
    assert [s["text"] for s in segs][:2] == ["hello darkness my old friend", "i have come to talk with you again"]
    assert segs[0]["start"] == pytest.approx(10.9) and segs[0]["end"] == pytest.approx(15.4) == segs[1]["start"]
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(segs, segs[1:])) and segs[-1]["end"] == 45.0


def test_match_share_in_order():
    assert ll.match_share(words("hello darkness my old friend"), "Hello, darkness, my old friend!") == 1.0
    assert ll.match_share(words("completely other words here"), "hello darkness my old friend") == 0.0


@pytest.fixture()
def stage(tmp_path, monkeypatch):
    calls = {}
    fake = types.ModuleType("modules.Speech_Recognition.Whisper")

    def align_segments(audio, segs, language, device, model):
        calls["synced"] = segs
        out = [TranscribedData(word=w + " ", start=s["start"] + 0.1 * k, end=s["start"] + 0.1 * k + 0.05)
               for s in reversed(segs) for k, w in enumerate(s["text"].split())]
        return SimpleNamespace(transcribed_data=out, rounded=lambda: None)

    def align_lyrics_with_whisperx(audio, text, language, device, model):
        calls["plain"] = text
        return SimpleNamespace(transcribed_data=words(text), rounded=lambda: None)
    fake.align_segments, fake.align_lyrics_with_whisperx = align_segments, align_lyrics_with_whisperx
    monkeypatch.setitem(sys.modules, "modules.Speech_Recognition.Whisper", fake)
    audio = str(tmp_path / "a.wav")
    sf.write(audio, np.zeros(8000 * 45), 8000)
    from pipeline.stages.lyrics.words_lyrics_first import LyricsFirst

    def make(**kw):
        p = {"min_match": 0.5, "synced": True, "plain": "align", "lead": 0.3, "max_offset": 20.0, "last_line": 8.0,
             "align_model": None, **kw}
        st = LyricsFirst(p)
        return lambda lyrics, heard: st.run(SimpleNamespace(device="cpu"), audio, lyrics, heard, "en")["words"]
    return make, calls


def test_synced_first_then_plain_then_the_transcription(stage):
    make, calls = stage
    heard = words("hello darkness my old friend", 11.2) + words("i have come to talk with you agin", 15.7) \
        + words("because a vision softly creeping", 22.2)
    plain = ll.TIMESTAMP_RE.sub("", LRC.replace("[ar:Someone]", ""))
    other = {"plain": "nothing like this song at all", "synced": None}
    out = make()([other, {"plain": plain, "synced": LRC}], heard)               # the fitting candidate, not the first
    assert calls["synced"][0]["start"] == pytest.approx(10.9) and "plain" not in calls
    assert [w.start for w in out] == sorted(w.start for w in out) and out[0].word == "hello "
    calls.clear()
    out = make()([{"plain": plain, "synced": None}], heard)                     # plain only: aligned
    assert calls == {"plain": plain} and out[-1].word == "sleeping "
    out = make(plain="correct")([{"plain": plain, "synced": None}], heard)      # plain only: corrected, timing kept
    assert [w.word for w in out][12] == "again " and out[12].start == heard[12].start
    assert make()([other], heard) is heard                                      # nothing fits: the transcription
    assert make(plain="keep")([{"plain": plain, "synced": None}], heard) is heard


def test_lrclib_beyond_the_duration_tolerance_gives_plain_lyrics_only(monkeypatch):
    """Audio of another cut (a video with a long intro): the closest entries, without their timestamps."""
    entries = [{"id": 1, "duration": 269.0, "plainLyrics": "move yourself", "syncedLyrics": "[00:01.00] move yourself"},
               {"id": 2, "duration": 266.0, "plainLyrics": None, "syncedLyrics": "[00:02.00]move yourself now"}]
    monkeypatch.setattr(ll, "_query", lambda q: list(entries))
    assert ll.fetch_lyrics("Yes", "Owner", 401.0, 15.0, 3) == []                      # skip (the default)
    got = ll.fetch_lyrics("Yes", "Owner", 401.0, 15.0, 3, beyond_duration="plain")
    assert got == [{"plain": "move yourself", "synced": None}, {"plain": "move yourself now", "synced": None}]
    near = ll.fetch_lyrics("Yes", "Owner", 270.0, 15.0, 3, beyond_duration="plain")   # within: synced kept
    assert near[0]["synced"] == "[00:01.00] move yourself"
