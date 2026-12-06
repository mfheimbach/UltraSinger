"""UltraStar writer: header per format version, beat rounding without drift, line breaks, helpers."""

import os

from modules.Midi.MidiSegment import MidiSegment
from modules.Ultrastar.line_breaks import pause_threshold
from modules.Ultrastar.ultrastar_txt import UltrastarTxtValue
from modules.Ultrastar.writer import create_ultrastar_txt, extract_year, format_separated_string, get_multiplier


def _seg(note, start, end, word, line_start=False):
    s = MidiSegment(note, start, end, word)
    s.line_start = line_start
    return s


def _write(tmp_path, segs, txt, bpm=120.0):
    path = os.path.join(tmp_path, "c.txt")
    create_ultrastar_txt(segs, path, txt, bpm, 400.0)
    return open(path, encoding="utf-8").read().splitlines()


def test_header_follows_the_format_version(tmp_path):
    segs = [_seg("C4", 1.0, 1.5, "la ")]
    new = _write(tmp_path, segs, UltrastarTxtValue(version="1.2.0", artist="A", title="T", mp3="a.mp3", audio="a.mp3",
                                                   videoUrl="http://v", tags="key: C major"))
    old = _write(tmp_path, segs, UltrastarTxtValue(version="1.0.0", artist="A", title="T", mp3="a.mp3", audio="a.mp3",
                                                   videoUrl="http://v", tags="key: C major"))
    assert "#VERSION:1.2.0" in new and "#AUDIO:a.mp3" in new and "#VIDEOURL:http://v" in new and "#TAGS:key: C major" in new
    assert "#AUDIO:a.mp3" not in old and not any(x.startswith(("#VIDEOURL", "#TAGS")) for x in old)
    assert "#GAP:1000" in new and new[-1] == "E"


def test_many_touching_notes_do_not_drift(tmp_path):
    # 200 notes of 0.127 s back to back: rounding each duration would push the last one seconds late
    segs = [_seg("C4", i * 0.127, (i + 1) * 0.127, "la") for i in range(200)]
    lines = _write(tmp_path, segs, UltrastarTxtValue(artist="A", title="T"))
    notes = [x.split() for x in lines if x.startswith(": ")]
    bpm = float(next(x for x in lines if x.startswith("#BPM:"))[5:])
    last_start_s = int(notes[-1][1]) * 15 / bpm
    assert abs(last_start_s - 199 * 0.127) < 0.05
    assert all(int(n[2]) >= 1 for n in notes)


def test_line_break_only_after_a_word_end_before_a_line_start(tmp_path):
    segs = [_seg("C4", 0, 0.5, "a"), _seg("D4", 0.5, 1, "b ", False), _seg("E4", 2, 2.5, "c ", True)]
    lines = _write(tmp_path, segs, UltrastarTxtValue(artist="A", title="T"))
    body = [x for x in lines if not x.startswith("#")]
    assert body[2].startswith("- ") and body[3].startswith(": ") and body[3].endswith("c ")


def test_helpers():
    assert get_multiplier(500.0, 400.0) == 1 and get_multiplier(100.0, 400.0) == 3
    assert format_separated_string("rock,pop/rock-pop;80s,") == "Rock, Pop, Rock-Pop, 80s"
    assert extract_year("2004-05-11") == "2004" and extract_year("unknown") == "unknown"


def test_pause_threshold_is_the_mean_gap_without_the_longest():
    assert abs(pause_threshold([0.1, 0.2, 0.3, 5.0, 0.4], 5) - 0.25) < 1e-9
    assert pause_threshold([0.1, 5.0], 5) == 0.0


def test_charts_are_utf8_without_a_byte_order_mark(tmp_path):
    # the format specification: UTF-8, no BOM (readers of references accept one)
    _write(tmp_path, [_seg("C4", 1.0, 1.5, "Grüße ")], UltrastarTxtValue(version="1.2.0", artist="Ä", title="T", mp3="a.mp3"))
    raw = open(os.path.join(tmp_path, "c.txt"), "rb").read()
    assert not raw.startswith(b"\xef\xbb\xbf") and "Grüße".encode() in raw
