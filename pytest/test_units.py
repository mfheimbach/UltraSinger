"""Unit tests for the pipeline's own module logic (note operations, line breaks, writer grid, key
quantization, contracts, runtime estimates, log de-duplication). Synthetic inputs, no models."""

import logging
import os
import tempfile

import pytest

os.environ["ULTRASINGER_RUNTIME_LOG"] = os.path.join(tempfile.gettempdir(), "ultrasinger_test_runtimes.jsonl")

from modules.Midi.MidiSegment import MidiSegment  # noqa: E402
from modules.Midi import note_ops  # noqa: E402
from modules.Speech_Recognition.TranscribedData import TranscribedData  # noqa: E402
from modules.Ultrastar import line_breaks as lb  # noqa: E402
from pipeline import contracts  # noqa: E402


def seg(note, start, end, word):
    return MidiSegment(note, start, end, word)


def syl(word, start, end):
    t = TranscribedData()
    t.word, t.start, t.end = word, start, end
    return t


# ----------------------------------------------------------------------------- note operations

def test_trim_overlaps_cuts_ends_to_next_start_and_keeps_input():
    items = [syl("a", 0.0, 1.5), syl("b", 1.0, 2.0), syl("c", 2.5, 3.0)]
    out = note_ops.trim_overlaps(items)
    assert [(x.start, x.end) for x in out] == [(0.0, 1.0), (1.0, 2.0), (2.5, 3.0)]
    assert items[0].end == 1.5                      # copies, the input is untouched
    assert contracts.check_timed(out, "syllables", allow_overlap=False) == []


def test_calibration_shifts_extends_and_never_overlaps():
    notes = [seg("C4", 1.0, 1.5, "a "), seg("D4", 1.6, 2.0, "b "), seg("E4", 2.004, 2.5, "c ")]
    note_ops.apply_timing_calibration(notes, offset=-0.1, end_extension=0.2, min_len=0.01)
    assert notes[0].start == pytest.approx(0.9) and notes[0].end == pytest.approx(1.5)   # capped by next onset
    assert notes[1].end == pytest.approx(1.904)                                          # next onset wins over min_len
    assert notes[2].end == pytest.approx(2.6)
    assert contracts.check_timed(notes, "notes", allow_overlap=False) == []


def test_calibration_min_len():
    notes = [seg("C4", 1.0, 1.0, "a ")]
    note_ops.apply_timing_calibration(notes, offset=0.0, end_extension=0.0, min_len=0.05)
    assert notes[0].end == pytest.approx(1.05)


def test_calibration_never_leaves_a_note_without_length():
    # the search space allows a negative offset at the song's start and shortening ends with min_len 0
    import itertools
    starts = [0.05, 0.12, 0.2, 0.8, 0.81, 1.5]
    for offset, ext, ml in itertools.product([-0.35, -0.1, 0.0, 0.06], [-0.35, 0.0, 0.15], [0.0, 0.05]):
        notes = [seg("C4", a, a + 0.05, "x ") for a in starts]
        note_ops.apply_timing_calibration(notes, offset=offset, end_extension=ext, min_len=ml)
        assert contracts.check_timed(notes, "notes", allow_overlap=False) == [], (offset, ext, ml)
        assert all(n.end > n.start for n in notes) and notes[0].start >= 0.0


def test_merge_same_pitch_pieces_of_a_syllable():
    notes = [seg("C4", 0.0, 0.2, "la"), seg("C4", 0.2, 0.4, "~ "), seg("E4", 0.5, 0.7, "lo ")]
    syls = [syl("la", 0.0, 0.2), syl("~ ", 0.2, 0.4), syl("lo ", 0.5, 0.7)]
    out, _ = note_ops.merge_syllable_segments(notes, syls, 120.0, slides=False, same_pitch_syllables=True,
                                              slide_max_semitones=2, slide_max_sixteenths=2.0,
                                              breath_pause_sixteenths=1.0)
    assert [(n.note, n.start, n.end) for n in out] == [("C4", 0.0, 0.4), ("E4", 0.5, 0.7)]


def test_merge_never_shortens_the_note_it_merges_into():
    # a same-pitch "~" piece inside the note before (upstream 0.0.13 fix): the merged note keeps its end
    notes = [seg("C4", 0.0, 0.6, "la"), seg("C4", 0.2, 0.4, "~ "), seg("E4", 0.7, 0.9, "lo ")]
    syls = [syl("la", 0.0, 0.6), syl("~ ", 0.2, 0.4), syl("lo ", 0.7, 0.9)]
    out, _ = note_ops.merge_syllable_segments(notes, syls, 120.0, slides=False, same_pitch_syllables=True,
                                              slide_max_semitones=2, slide_max_sixteenths=2.0,
                                              breath_pause_sixteenths=1.0)
    assert [(n.note, n.start, n.end) for n in out] == [("C4", 0.0, 0.6), ("E4", 0.7, 0.9)]


def test_merge_uses_the_notes_own_times():
    # a step before merge (notes.timing_tree) moved the notes but not the syllables: the merged note must end
    # where its last piece ends, not where the old syllable did, or it overlaps the next note
    notes = [seg("C4", 0.0, 0.2, "la"), seg("C4", 0.2, 0.35, "~ "), seg("E4", 0.36, 0.6, "lo ")]
    syls = [syl("la", 0.0, 0.2), syl("~ ", 0.2, 0.4), syl("lo ", 0.5, 0.7)]
    out, _ = note_ops.merge_syllable_segments(notes, syls, 120.0, slides=False, same_pitch_syllables=True,
                                              slide_max_semitones=2, slide_max_sixteenths=2.0,
                                              breath_pause_sixteenths=1.0)
    assert [(n.note, n.start, n.end) for n in out] == [("C4", 0.0, 0.35), ("E4", 0.36, 0.6)]


# ----------------------------------------------------------------------------- line breaks

def test_pause_threshold():
    assert lb.pause_threshold([0.1, 0.2], min_gaps=5) == 0.0
    assert lb.pause_threshold([0.1, 0.1, 0.1, 0.1, 2.0], min_gaps=5) == pytest.approx(0.1)


def test_pause_breaks_only_after_word_ends():
    notes = [seg("C4", 0.0, 0.5, "one "), seg("C4", 0.6, 1.0, "two "), seg("C4", 3.0, 3.4, "three "),
             seg("C4", 3.5, 3.9, "fo"), seg("C4", 6.0, 6.3, "ur "), seg("C4", 6.4, 6.8, "five ")]
    lb.plan_pause_breaks(notes, min_gaps=5)
    starts = [n.word.strip() for n in notes if n.line_start]
    assert starts == ["three", "five"]   # gap inside "four" breaks after its word end


def test_planned_breaks_follow_pauses_and_punctuation(monkeypatch):
    words = ["hello ", "world ", "again ", "and ", "again "]
    notes = [seg("C4", i * 0.5, i * 0.5 + 0.4, w) for i, w in enumerate(words)]
    notes[3].start, notes[3].end, notes[4].start, notes[4].end = 4.0, 4.4, 4.5, 4.9   # long pause before "and"
    monkeypatch.setattr(lb, "punctuation_probabilities", lambda w, *a: __import__("numpy").array(
        [0.01, 0.01, 0.9, 0.01, 0.01]))
    m = lb.LineBreakModel(intercept=0.0, w_pause=1.0, w_punct=1.0, chars_mean=15.0, chars_sd=10.0, chars_max=45,
                          dur_median=1.5, dur_log_sd=1.0, prior_weight=0.1, max_words=16, pause_floor=0.02,
                          prob_floor=0.001, dur_floor=0.05, punct_chunk=150, punct_context=30)
    lb.plan_line_breaks(notes, "fake", "cpu", m)
    assert [n.word.strip() for n in notes if n.line_start] == ["and"]


# ----------------------------------------------------------------------------- writer grid, conventions, key

def test_bpm_multiplier_stays_below_max_and_is_at_least_one():
    from modules.Ultrastar.writer import get_multiplier
    assert get_multiplier(100.0, 400.0) == 3
    assert get_multiplier(150.0, 400.0) == 2
    assert get_multiplier(500.0, 400.0) == 1


def test_line_break_rules_come_from_parameters():
    from modules.Ultrastar.conventions import fix_line_break_timing
    rules = {"long_gap_s": 4.0, "long_offset_s": 2.0, "mid_gap_s": 2.0, "mid_offset_s": 1.0, "touch_beats": 1,
             "beat_rules": [[8, 2], [12, 3], [16, 4]], "far_offset_beats": 10}
    body = [["note", [":", 0, 4, 0, "a "]], ["break", 4], ["note", [":", 10, 4, 0, "b "]]]
    fix_line_break_timing(body, 300.0, rules)
    assert body[1][1] == 8                       # gap 6 beats -> 2 before the next line
    body[1][1] = 4
    fix_line_break_timing(body, 300.0, {**rules, "beat_rules": [[8, 5]]})
    assert body[1][1] == 5


def test_key_quantization_respects_min_offset():
    from modules.Midi.key_quantize import get_allowed_notes_for_key, quantize_note_to_key
    allowed = get_allowed_notes_for_key("C", "major")
    assert quantize_note_to_key("C#4", allowed, 61.0, 0.0) in ("C4", "D4")
    # a confidently sung C# (pitch hint right on it) stays when the offset rule demands more evidence
    assert quantize_note_to_key("C#4", allowed, 61.0, 0.4) == "C#4"


# ----------------------------------------------------------------------------- infrastructure

def test_contracts_flag_unsorted_and_overlapping_notes():
    notes = [seg("C4", 1.0, 2.0, "a"), seg("C4", 0.5, 0.8, "b"), seg("C4", 0.7, 0.9, "c")]
    problems = contracts.check_timed(notes, "notes", allow_overlap=False)
    assert any("not sorted" in p for p in problems) and any("overlaps" in p for p in problems)


def test_runtime_fit_is_fixed_plus_proportional():
    from pipeline import runtimes
    a, b = runtimes._fit([(30, 4.0), (60, 7.0), (120, 13.0)])
    assert a == pytest.approx(1.0) and b == pytest.approx(0.1)
    a, b = runtimes._fit([(60, 3.0)])                # one length only: proportional
    assert a == 0.0 and b == pytest.approx(0.05)
    a, b = runtimes._fit([(30, 1.0), (60, 4.0)])     # negative intercept: refit through the origin
    assert a == 0.0


def test_repeated_contract_warnings_show_once_then_count():
    from pipeline import log as plog
    f = plog._ConsoleFilter()
    lg = logging.getLogger("ultrasinger.stage.notes.merge")
    recs = [lg.makeRecord(lg.name, logging.WARNING, __file__, 1, f"notes.merge -> notes: notes[{i}]: overlaps "
                          f"previous ({i}.1 < {i}.2)", None, None, extra={"event": "contract"}) for i in range(4)]
    shown = [f.filter(r) for r in recs]
    assert shown == [True, False, False, False]
    assert plog.repeats_summary()[0].startswith("3x more")


def test_untimed_words_stay_none_until_the_fallback_step_places_them(caplog):
    from modules.Speech_Recognition.Whisper import convert_to_transcribed_data
    from pipeline.core import Context
    from pipeline.stages.lyrics.words_place_untimed import PlaceUntimedWords
    words = convert_to_transcribed_data({"segments": [{"words": [
        {"word": "1", "score": 0.0}, {"word": "a", "start": 1.0, "end": 1.4, "score": 0.9},
        {"word": "2", "score": 0.0}, {"word": "b", "start": 2.0, "end": 2.4, "score": 0.9}]}]})
    assert words[0].start is None and words[2].end is None
    assert contracts.check("words", words) == []          # untimed words are allowed in words
    step = PlaceUntimedWords({"gap": 0.1, "length": 0.1})
    with caplog.at_level(logging.WARNING):
        out = step.run(Context(cache_dir=tempfile.gettempdir(), output_dir=tempfile.gettempdir()), words)["words"]
    assert [x for w in out for x in (w.start, w.end)] == pytest.approx([0.0, 0.1, 1.0, 1.4, 1.5, 1.6, 2.0, 2.4])
    assert any(r.getMessage().startswith("FALLBACK") for r in caplog.records)
    assert words[0].start is None                           # input untouched
    quiet = step.run(Context(cache_dir=tempfile.gettempdir(), output_dir=tempfile.gettempdir()), out)["words"]
    assert [(w.start, w.end) for w in quiet] == [(w.start, w.end) for w in out]


# ----------------------------------------------------------------------------- eval metrics

def test_boundary_score_quadratic_and_one_to_one():
    import sys
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
    from evaluation.metrics import boundary_score
    g = np.array([1.0, 2.0, 3.0])
    assert boundary_score(g, g) == 1.0
    assert boundary_score(g, g + 0.05, tau=0.1) == pytest.approx(0.75)          # (0.5)^2 per pair
    assert boundary_score(g, g + 0.2, tau=0.1) == 0.0                           # beyond tau: unpaired
    assert boundary_score(g, np.array([1.0, 2.0]), tau=0.1) == pytest.approx(2 / 3)   # one missed
    assert boundary_score(g, np.array([1.0, 1.01, 2.0, 3.0]), tau=0.1) == pytest.approx(3 / 4)  # one extra


def test_hyphenate_pyphen_backend_offline():
    from types import SimpleNamespace
    from modules.Speech_Recognition.hyphenation import hyphenate_each_word
    words = [SimpleNamespace(word=w) for w in ["Cendrillon,", "la"]]
    out = hyphenate_each_word("fr", words, "pyphen")
    assert out[0][0] == "Cen" and out[0][-1].endswith(",") and out[1] is None
    import pytest
    with pytest.raises(ValueError):
        hyphenate_each_word("fr", words, "nope")


def test_gpu_onnx_session_refused_outside_a_gpu_worker(monkeypatch):
    """By design: onnxruntime GPU sessions leak in long processes, so they only open in a GPU stage
    worker (the runner sets the marker and replaces the worker on growth). A module used outside fails."""
    import pytest
    from modules import onnx_session
    monkeypatch.delenv(onnx_session.WORKER_ENV, raising=False)
    with pytest.raises(RuntimeError, match="GPU stage worker"):
        onnx_session.session(b"not a model", "cuda")


def test_gpu_model_stage_runs_in_a_worker_with_same_result(tmp_path):
    """Stages flagged gpu_model run on CUDA in an isolated worker (pipeline.workers, runner.isolate gpu);
    the result comes back intact and the worker may open CUDA sessions (env marker)."""
    import pipeline.stages  # noqa: F401  (registers stages)
    from pipeline import config, core, workers
    st = core.REGISTRY["words.strip_punctuation"]()
    st.gpu_model = True                                    # a CPU stage stands in for a GPU one
    ctx = core.Context(cache_dir=str(tmp_path), output_dir=str(tmp_path), device="cuda", verbose=False)
    runner = config.load(config.ROOT)["runner"]
    assert runner["isolate"] in ("gpu", "all") and workers.isolated(st, ctx, runner)
    from types import SimpleNamespace
    words = [SimpleNamespace(word="Hello,"), SimpleNamespace(word="world!")]
    try:
        out = workers.run(st, ctx, {"words": words}, runner)
    finally:
        workers.shutdown()
    assert [w.word for w in out["words"]] == [w.word for w in core.run_stage_here(st, ctx, {"words": words})["words"]]


def test_con_metrics_octave_folded_and_offset_strict():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
    from evaluation import metrics
    from types import SimpleNamespace as N

    def song(notes):
        return N(notes=[N(start=a, end=b, pitch=p, pitched=True, golden=False) for a, b, p in notes])
    gt = song([(0, 1, 60), (1.2, 2, 62), (2.5, 3, 64)])
    assert metrics.con_metrics(gt, song([(0, 1, 72), (1.2, 2, 62), (2.5, 3, 64)]))["conpoff_f1"] == 1.0  # octave
    m = metrics.con_metrics(gt, song([(0, 1.4, 60), (1.2, 2.5, 62), (2.5, 3.6, 64)]))                    # overstretched
    assert m["conp_f1"] == 1.0 and m["conpoff_f1"] == 0.0


def test_runtime_log_is_read_once_then_incrementally_and_compacted(tmp_path, monkeypatch):
    """Every stage call asks for an estimate: the log must not be re-read whole each time."""
    from dataclasses import dataclass
    from types import SimpleNamespace
    from pipeline import runtimes
    log = tmp_path / "rt.jsonl"
    monkeypatch.setenv("ULTRASINGER_RUNTIME_LOG", str(log))
    runtimes._MEM.update(path=None, offset=0, by={})

    @dataclass
    class P:
        a: int = 1
    st = SimpleNamespace(name="x", id="x", params=P())
    for _ in range(120):
        runtimes.record({"stage": "x", "params": {"a": 1}, "device": "cpu", "audio_seconds": 100, "seconds": 2.0})
    assert runtimes.estimate([st], 100, "cpu")[0][0][1:] == (2.0, 120)
    runtimes.record({"stage": "x", "params": {"a": 1}, "device": "cpu", "audio_seconds": 100, "seconds": 2.0})
    assert runtimes.estimate([st], 100, "cpu")[0][0][2] == 121          # appended line picked up
    runtimes.compact()
    assert sum(1 for _ in open(log)) == runtimes.KEEP                   # only what the fit uses
    assert runtimes.estimate([st], 100, "cpu")[0][0][1] == 2.0


def test_runtime_log_compaction_from_many_threads_never_fails(tmp_path, monkeypatch):
    """Regression (2026-12-02): songs run in threads; two threads compacting at once shared one
    temporary file name and a job failed on the rename."""
    from concurrent.futures import ThreadPoolExecutor
    from pipeline import runtimes
    log = tmp_path / "rt.jsonl"
    monkeypatch.setenv("ULTRASINGER_RUNTIME_LOG", str(log))
    monkeypatch.setattr(runtimes, "COMPACT_BYTES", 2000)
    for i in range(400):
        runtimes.record({"stage": f"s{i % 7}", "params": {"a": i % 3}, "device": "cpu", "audio_seconds": 100,
                         "seconds": 1.0})

    def hammer(_):
        for _ in range(30):
            runtimes._MEM.update(path=None, offset=0, by={})      # force a fresh read (and compaction)
            runtimes._refresh()
            runtimes.record({"stage": "s0", "params": {"a": 0}, "device": "cpu", "audio_seconds": 100, "seconds": 1.0})
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(hammer, range(8)))
    assert not list(tmp_path.glob("rt.jsonl.tmp*"))


def test_trim_overlaps_merges_items_left_without_length():
    from modules.Midi.note_ops import trim_overlaps
    from modules.Speech_Recognition.TranscribedData import TranscribedData as T
    out = trim_overlaps([T(word="I", start=1.0, end=1.5), T(word="love ", start=1.0, end=1.4),
                         T(word="you", start=1.4, end=1.8), T(word="!", start=1.8, end=1.8)])
    assert [(t.word, t.start, t.end) for t in out] == [("I love ", 1.0, 1.4), ("you!", 1.4, 1.8)]
    assert all(t.end - t.start >= 0.01 for t in out)


def test_snap_starts_moves_to_the_nearest_onset_within_reach_only():
    import numpy as np
    from modules.Midi.MidiSegment import MidiSegment as M
    from modules.Midi.onsets import snap_starts
    notes = [M("C4", 1.00, 1.50, "a"), M("D4", 1.50, 2.00, "b"), M("E4", 3.00, 3.50, "c")]
    moved = snap_starts(notes, np.array([0.97, 1.46, 3.40]), max_shift=0.06, min_len=0.05)
    assert moved == 2
    assert [(n.start, n.end) for n in notes] == [(0.97, 1.46), (1.46, 2.00), (3.00, 3.50)]   # 3.40: too far


def test_rosvot_word_durations_and_notes_in_syllables():
    from modules.Midi import rosvot
    assert rosvot.word_durations([(1.0, 1.5), (1.5, 2.0), (3.0, 3.2)], 4.0) == pytest.approx([1.0, 0.5, 0.5, 1.0, 0.2, 0.8])
    # contiguous notes from 0: rest 1.0, C4 0.7, D4 0.3, rest ...
    notes = rosvot.notes_in_syllables([(1.0, 1.5), (1.5, 2.0)], [0, 60, 62, 0], [1.0, 0.7, 0.3, 2.0])
    assert notes == [[(1.0, 1.5, 60.0)], [(1.5, 1.7, 60.0), (1.7, 2.0, 62.0)]]


def test_rosvot_pieces_cover_every_syllable_are_short_and_never_cut_one():
    from modules.Midi import rosvot
    timings = [(i * 2.0 + 70, i * 2.0 + 71.5) for i in range(60)]       # 70 s intro, 120 s of singing
    timings += [(400.0 + i * 2, 401.5 + i * 2) for i in range(10)]     # after a 210 s instrumental part
    parts = rosvot.pieces(timings, 500.0, 60.0)
    assert all(b - a <= 60.0 for a, b in parts)
    for a, b in timings:                                                 # each syllable inside one piece
        assert sum(1 for c0, c1 in parts if c0 <= a and b <= c1) == 1
    assert parts[0][0] == 69.0 and parts[-1][1] == 420.5                 # silence around the singing left out
    assert rosvot.pieces([(0.0, 90.0)], 95.0, 60.0) == [(0.0, 91.0)]     # one long syllable stays whole


def test_progress_reports_only_when_enabled_with_estimates(monkeypatch, caplog):
    import logging
    import time
    from pipeline import progress
    monkeypatch.delenv(progress.ENV, raising=False)
    caplog.set_level(logging.INFO, logger="ultrasinger.progress")
    with progress.heartbeat("x", expected=1.0, first=0.01, every=10):
        time.sleep(0.1)
    assert not caplog.records                                    # off for a single song
    monkeypatch.setenv(progress.ENV, "1")
    with progress.heartbeat("song | separate", expected=100.0, context="step 1 of 21", first=0.05, every=10):
        time.sleep(0.2)
    assert "song | separate: running, 0s of ~1m40s expected, ~1m40s left; step 1 of 21" in caplog.text
    assert progress.fmt(3725) == "1h02m" and progress.fmt(303) == "5m03s" and progress.fmt(None) == "?"


def test_bars_three_lines_and_no_ops_outside_a_session(tmp_path):
    import json

    from rich.console import Console

    from pipeline import bars
    bars.run("ignored")                                      # outside a session: nothing happens
    assert not bars.active()
    path = str(tmp_path / "x.status.json")
    with bars.session(path):
        bars.run("tune · ROSVOT settings", total=6, done=2, detail="trial 3/6")
        bars.songs(50)
        for i in range(3):
            bars.song_started(f"song {i}")
        bars.song_done(failed=True)
        bars.stage_started("a", "song 0 | segment.rosvot · step 12 of 21", expected=60.0)
        bars.stage_started("b", "song 1 | pitch.rmvpe · step 11 of 21", expected=None)
        snap = bars.snapshot()
        (f1, n1, t1), (f2, n2, t2), (f3, n3, t3) = bars.lines(snap)
        assert (f1, t1) == (2 / 6, "tune · ROSVOT settings · trial 3/6") and n1.startswith("2/6")
        assert f2 == 1 / 50 and "1 failed" in n2 and t2 == "songs · song 2 (+1)"
        assert t3 == "song 0 | segment.rosvot · step 12 of 21 (+1 running)" and 0 <= f3 < 0.1
        con = Console(record=True, width=140, file=open(os.devnull, "w"))
        con.print(bars.table(snap))
        assert "songs · song 2" in con.export_text()
        assert bars.lines({**snap, "stages": {"b": snap["stages"]["b"]}})[2][0] is None   # unknown: moving bar
    assert not bars.active()
    assert json.load(open(path, encoding="utf-8"))["finished"]


def test_warning_kinds_stay_once_when_their_folder_is_gone(tmp_path, monkeypatch):
    """Regression (2026-12-02): a background run inherited the launching process's warnings folder,
    which went away with it, and every FALLBACK line showed again."""
    from pipeline import log as plog
    folder = tmp_path / "seen"
    monkeypatch.setenv(plog.SEEN_ENV, str(folder))          # does not exist
    assert plog._first_time("console:kind", set()) is True
    assert plog._first_time("console:kind", set()) is False  # another process, same kind: not again


def test_the_whole_run_estimate_uses_recent_throughput(monkeypatch):
    from pipeline import bars
    now = 10_000.0
    snap = {"now": now, "t0": now - 1000, "run": {"title": "t", "detail": "", "total": 6, "done": 1, "jobs": 100,
                                                  "jobs_done": 20, "upper": True},
            "finished_at": [now - 200 + 10 * i for i in range(20)], "songs": {"total": 0}, "stages": {}}
    frac, text = bars.run_estimate(snap)
    assert frac == 0.2 and text.startswith("20/≤100 jobs · ~") and "ends ~" in text
    assert "13m" in text or "14m" in text                     # 80 jobs at ~0.1 per second
    assert bars.lines(snap)[0][2] == "t · step 2 of 6"
    snap["run"]["jobs"] = None
    assert bars.run_estimate(snap) == (None, "")               # no estimate without an expected count


def test_fill_pitch_takes_the_sure_neighbours_pitch():
    from modules.Midi.MidiSegment import MidiSegment
    from modules.Midi.note_ops import fill_pitch

    def n(t, pitch, src):
        return MidiSegment("C4", t, t + 0.4, "x", pitch=pitch, pitch_from=src)
    notes = [n(0.0, 60.0, "game"), n(0.5, None, "none"), n(1.0, 64.0, "confident"), n(1.5, 70.0, "voiced"),
             n(2.0, 62.0, "game"), n(9.0, None, "none")]
    assert fill_pitch(notes, ("none",), max_gap=2.0) == 1
    assert notes[1].pitch == 62.0 and notes[1].note == "D4" and notes[1].pitch_from == "neighbours"   # halfway 60 -> 64
    assert notes[3].pitch == 70.0                                    # voiced: only with replace=unsure
    assert notes[5].pitch is None and notes[5].pitch_from == "none"  # no sure neighbour within 2 s: kept
    assert fill_pitch(notes, ("voiced",), max_gap=2.0) == 1 and notes[3].pitch == 63.0


def test_octave_repair_moves_a_lone_octave_jump_back():
    from modules.Midi.MidiSegment import MidiSegment
    from modules.Midi.note_ops import repair_octaves
    pitches = [60, 62, 64, 76, 62, 60, 59, 71, 72, 71]          # 76: an octave error; 71-72-71: a real phrase up
    notes = [MidiSegment("C4", i, i + 0.5, "x", pitch=float(p)) for i, p in enumerate(pitches)]
    notes[5].kind = "F"
    assert repair_octaves(notes, window=2, threshold=7.0) == 1
    assert notes[3].pitch == 64.0 and notes[3].note == "E4" and [n.pitch for n in notes[7:]] == [71, 72, 71]


def test_golden_notes_are_held_steady_spread_and_capped():
    import numpy as np

    from modules.Midi.MidiSegment import MidiSegment
    from modules.Midi.note_ops import mark_golden
    t = np.arange(0, 20, 0.01)
    f0 = np.full(t.size, 261.6)
    f0[(t >= 6) & (t < 7.5)] *= 2 ** (np.sin(np.arange(((t >= 6) & (t < 7.5)).sum()) / 3) / 6)   # a wobbly held note
    notes = [MidiSegment("C4", a, b, "x") for a, b in [(0, 1.5), (1.6, 2.6), (3, 3.2), (6, 7.5), (10, 11.2), (12.5, 13.5)]
             + [(14 + 0.2 * k, 14.15 + 0.2 * k) for k in range(14)]]
    assert mark_golden(notes, t, f0, share=0.15, min_seconds=0.4, max_wobble=0.6, min_spacing=1.0) == 3
    assert [n.kind for n in notes[:6]] == ["*", ":", ":", ":", "*", "*"]   # 1.6-2.6 too close to the longest; 6-7.5 wobbles
    assert mark_golden(notes, t, f0, share=0.05, min_seconds=0.4, max_wobble=0.6, min_spacing=1.0) == 0   # golden already


def test_place_on_notes_moves_late_words_onto_the_notes_in_order():
    from modules.Midi.place_on_notes import place

    def s(a, b, w):
        return TranscribedData(word=w, start=a, end=b)
    syl = [s(0.9, 1.2, "one "), s(1.9, 2.2, "two "), s(2.9, 3.2, "three "), s(4.0, 4.6, "four "), s(6.0, 6.3, "five ")]
    notes = [(0.5, 0.8), (1.5, 1.8), (2.5, 2.8), (3.3, 3.5), (4.0, 4.3), (4.3, 4.6)]
    out, c = place(syl, notes, max_shift=1.5, skip_note=0.3, no_note=0.8, split=0.1, max_notes=4)
    assert [(x.start, x.end) for x in out[:4]] == [(0.5, 0.8), (1.5, 1.8), (2.5, 2.8), (4.0, 4.6)]
    assert (out[4].start, out[4].end) == pytest.approx((5.8, 6.1))  # no note: keeps its times, moved by the local lag
    assert [x.word for x in out] == [x.word for x in syl]
    assert c == {"own_slots": 0, "placed": 4, "kept": 1, "skipped_notes": 1, "moved_s": pytest.approx(0.4),
                 "blocks": [(0, 0), (1, 1), (2, 2), (4, 5), None], "status": ["note", "note", "note", "note", "kept"]}
    assert syl[0].start == 0.9                                     # the input is not changed


def test_game_notes_claimed_from_a_pause_grow_their_syllable():
    from modules.Midi.game_segmenter import split_syllables_by_game
    a, b = TranscribedData(word="hel", start=1.0, end=1.4, is_word_end=False), TranscribedData(word="lo ", start=1.4, end=1.8)
    out, pitches = split_syllables_by_game([a, b], {id(a): [(0.7, 1.0, 60.0), (1.0, 1.4, 62.0)], id(b): [(1.4, 1.8, 64.0)]})
    assert [(x.start, x.end, x.word) for x in out] == [(0.7, 1.0, "hel"), (1.0, 1.4, "~"), (1.4, 1.8, "lo ")]
    assert pitches == [60.0, 62.0, 64.0] and a.start == 1.0


def test_game_claims_gap_notes_for_the_nearest_syllable(monkeypatch):
    import numpy as np

    from modules.Midi import game_segmenter as gs

    class Fake:
        sr = 100

        def __init__(self, *a):
            pass

        def language_id(self, code):
            return 0

        def run(self, wave, regions, *a):
            # regions: gap 0-1, syllable 1-2, gap 2-3, syllable 3-4, gap 4-5: notes in both syllables, one
            # in the middle gap nearer the first, one far off
            return (np.array([0.5, 0.5, 1.0, 0.3, 0.7, 1.0, 1.0]), np.array([0, 1, 1, 1, 0, 1, 1]),
                    np.array([0, 50.0, 60.0, 61.0, 0, 62.0, 63.0]))
    monkeypatch.setattr(gs, "GameModel", Fake)
    monkeypatch.setattr(gs.librosa, "load", lambda *a, **k: (np.zeros(500), 100))
    args = ("x.wav", [(1.0, 2.0), (3.0, 4.0)], "en", "m", "cpu", 0.2, 8, 0, 0, 2, 0.2, 45.0)
    drop, _ = gs.notes_for_timings(*args, claim_gap=0.0)
    keep, _ = gs.notes_for_timings(*args, claim_gap=0.5)
    assert drop == [[(1.0, 2.0, 60.0)], [(3.0, 4.0, 62.0)]]
    assert keep == [[(0.5, 1.0, 50.0), (1.0, 2.0, 60.0), (2.0, 2.3, 61.0)], [(3.0, 4.0, 62.0), (4.0, 5.0, 63.0)]]


def test_phoneme_starts_words_alignment_and_moves():
    import numpy as np

    from modules.Speech_Recognition import phoneme_starts as ps

    def s(a, b, w, end=True):
        return TranscribedData(word=w, start=a, end=b, is_word_end=end)
    syl = [s(0.0, 0.5, "hel", False), s(0.5, 2.0, "lo "), s(2.0, 2.4, "eyes "), s(4.0, 4.3, "~ ")]
    assert ps.words_of(syl) == [(0, 1, "hello"), (2, 3, "eyes")]
    out = ps.move_starts(syl, {2: 1.2})
    assert (out[1].end, out[2].start) == (1.2, 1.2) and syl[2].start == 2.0
    # two labels over six frames: blank, a, a, blank, b, b
    sc = np.log(np.array([[.9, .05, .05], [.1, .8, .1], [.1, .8, .1], [.8, .1, .1], [.1, .1, .8], [.1, .1, .8]]))
    assert ps.ctc_path(sc) == [0, 1, 1, 0, 2, 2]


def test_place_on_notes_keeps_syllables_in_order_with_noteless_runs():
    """Syllables without a note sit between their settled neighbours, also several in a row (a noteless
    neighbour's unplaced times are no bound)."""
    import numpy as np

    from modules.Midi.place_on_notes import place_once
    rng = np.random.default_rng(0)
    for _ in range(300):
        starts = np.sort(rng.uniform(0, 10, rng.integers(2, 12)))
        syl = [TranscribedData(word="x ", start=float(a), end=float(a + rng.uniform(0.05, 0.6))) for a in starts]
        cuts = np.sort(rng.uniform(0, 11, 2 * rng.integers(1, 8)))
        notes = [(float(a), float(b)) for a, b in zip(cuts[::2], cuts[1::2]) if b > a]
        out, _ = place_once(syl, notes, max_shift=rng.uniform(0.3, 2.0), skip_note=0.3, no_note=rng.uniform(0.2, 1.5),
                            split=0.1, max_notes=3, join_gap=0.15)
        for a, b in zip(out, out[1:]):
            assert b.start >= a.start - 1e-9 and a.end >= a.start - 1e-9


def test_free_game_notes_stay_inside_their_chunk(monkeypatch):
    import numpy as np

    from modules.Midi import game_segmenter as gs
    from modules.Midi import place_on_notes as pn

    class Fake:
        sr = 100

        def __init__(self, *a):
            pass

        def language_id(self, code):
            return 0

        def run(self, wave, regions, *a):
            n = len(wave) / self.sr                       # durations overshoot the chunk by 50 ms
            return [n / 2, n / 2 + 0.05], [True, True], [60.0, 62.0]

    monkeypatch.setattr(gs, "GameModel", Fake)
    monkeypatch.setattr(pn.librosa, "load", lambda *a, **k: (np.zeros(2000), 100))
    syl = [TranscribedData(word="a ", start=k * 1.0, end=k * 1.0 + 0.5) for k in range(20)]
    notes = pn.free_notes("x.wav", syl, "en", "dir", "cpu", 0.2, 8, 5.0, 0, 2, 0.5, 35.0, 0.8)
    assert all(b > a for a, b, _ in notes)
    assert all(n[0] >= p[1] - 1e-9 for p, n in zip(notes, notes[1:]))   # in order, no overlap


def test_a_squeezed_syllable_without_a_note_gets_room_of_its_own():
    """Two syllables take the notes on both sides of a word that gets none; without room it merges into a
    neighbour (two words on one note). min_slot takes room from the syllable before, then the one after."""
    from types import SimpleNamespace as NS

    from modules.Midi.note_ops import trim_overlaps
    from modules.Midi.place_on_notes import place_once
    syl = [NS(start=0.0, end=0.5, word="up ", is_word_end=True), NS(start=0.48, end=0.62, word="that ", is_word_end=True),
           NS(start=0.6, end=1.0, word="way", is_word_end=True)]
    notes = [(0.0, 0.6), (0.6, 1.0)]                        # two notes for three words, touching
    args = dict(max_shift=0.5, skip_note=0.5, no_note=0.3, split=0.1, max_notes=2, join_gap=0.15)
    out, c = place_once(syl, notes, **args)
    assert [x.word for x in trim_overlaps(out)] == ["up ", "that way"]          # the defect
    out, c = place_once(syl, notes, min_slot=0.1, **args)
    words = trim_overlaps(out)
    assert [x.word for x in words] == ["up ", "that ", "way"] and c["own_slots"] == 1
    assert words[1].end - words[1].start == pytest.approx(0.1) and words[0].end == pytest.approx(0.5)
    assert words[2].start == pytest.approx(0.6)                                  # the onset after stays
    assert c["status"] == ["note", "room", "note"]                               # how each got its place
    _, c = place_once(syl, notes, **args)
    assert c["status"] == ["note", "kept", "note"]                               # no min_slot: no room, kept (merges)


def test_word_slots_script_judges_a_syllable_against_the_chart():
    import importlib.util
    from types import SimpleNamespace as NS
    spec = importlib.util.spec_from_file_location("word_slots", os.path.join(os.path.dirname(__file__), "..", "scripts", "word_slots.py"))
    ws = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ws)
    chart = [NS(start=1.0, end=1.5, text="hel"), NS(start=1.5, end=2.0, text="lo ")]
    ok = ws.judge([1.05, 1.45, "hel", False, "room"], chart)
    assert ok["word_ok"] and not ok["glaring"] and ok["in_chart"] == pytest.approx(1.0)
    off = ws.judge([3.0, 3.2, "world", True, "kept"], chart)
    assert off["silent"] and off["glaring"] and off["start_err"] == pytest.approx(1.5)
    wrong = ws.judge([1.0, 1.4, "world", True, "squeezed"], chart)
    assert not wrong["word_ok"] and wrong["glaring"]


def test_room_of_its_own_never_leaves_a_neighbour_shorter_than_the_slot():
    from types import SimpleNamespace as NS

    from modules.Midi.place_on_notes import own_slots
    syl = [NS(start=0.0, end=0.12), NS(start=0.12, end=0.12), NS(start=0.12, end=0.13), NS(start=0.13, end=0.5)]
    orig = [NS(start=0.0, end=0.1), NS(start=0.1, end=0.3), NS(start=0.3, end=0.4), NS(start=0.4, end=0.5)]
    own_slots(syl, orig, [(0, 0), None, None, (1, 1)], 0.1)
    assert syl[0].end - syl[0].start >= 0.1 - 1e-9 and syl[3].end - syl[3].start >= 0.1 - 1e-9
    assert syl[0].end == pytest.approx(syl[1].start) and syl[1].end == pytest.approx(syl[2].start)
    assert syl[2].end == pytest.approx(syl[3].start)
    assert syl[1].end - syl[1].start > syl[2].end - syl[2].start                # in proportion to their lengths


def test_room_of_its_own_does_not_fill_a_pause_next_to_the_syllable():
    """Only what the slot needs: the run grows from its own span (two_words_look 2026-12-10: laid over the whole
    gap between its neighbours it stretched into pauses, time_ratio +0.29 and usdx_medium_precision -0.04)."""
    from types import SimpleNamespace as NS

    from modules.Midi.place_on_notes import own_slots
    syl = [NS(start=0.0, end=0.5), NS(start=1.0, end=1.03), NS(start=2.0, end=2.5)]
    orig = [NS(start=0.0, end=0.5), NS(start=1.0, end=1.03), NS(start=2.0, end=2.5)]
    assert own_slots(syl, orig, [(0, 0), None, (1, 1)], 0.1) == 1
    assert syl[1].start == pytest.approx(0.93) and syl[1].end == pytest.approx(1.03)
    assert syl[0].end == 0.5 and syl[2].start == 2.0                            # neighbours untouched


def test_the_chart_grid_sits_on_the_songs_beats():
    """GAP on the beats' grid (an editor's beat lines fall on the music), never after the first note."""
    from modules.Ultrastar.writer import beat_gap
    beats = [0.37 + 0.5 * k + (0.004 if k % 3 else -0.003) for k in range(200)]    # 120 BPM, jittered
    g = beat_gap(10.2, beats, 0.5)
    assert g <= 10.2 and 10.2 - g < 0.5 and abs((g - 0.37) / 0.5 - round((g - 0.37) / 0.5)) < 0.01
    assert beat_gap(0.1, beats, 0.5) == 0.1                                        # no grid point before it


def test_beats_contract():
    from pipeline.contracts import check
    assert check("beats", {"tempo": 120.0, "times": [0.5, 1.0, 1.5]}) == []
    assert check("beats", {"tempo": 120.0, "times": [1.0, 0.5]}) and check("beats", [1, 2])


def test_beat_snap_reads_the_grid_from_the_starts_and_leaves_rubato_alone():
    from types import SimpleNamespace as NS

    import numpy as np

    from modules.Midi.beat_snap import choose_div, snap
    beats = [0.5 * k for k in range(41)]                       # 120 BPM
    rng = np.random.default_rng(0)
    eighths = sorted(rng.choice(np.arange(4, 76) * 0.25, 30, replace=False))
    items = [NS(start=t + rng.normal(0, 0.02), end=t + 0.2) for t in eighths]
    assert choose_div(np.array([x.start for x in items]), np.array(beats), [1, 2, 3, 4])[0] == 2
    moved, div, r = snap(items, beats, [1, 2, 3, 4], 0.5, 0.3, 0.05)
    assert div == 2 and r > 0.8 and moved >= 25
    assert all(abs(x.start - t) < 0.02 for x, t in zip(items, eighths))         # on the grid, at our phase
    assert all(a.end <= b.start + 1e-9 for a, b in zip(items, items[1:]))
    loose = [NS(start=t, end=t + 0.1) for t in sorted(rng.uniform(1, 19, 30))]
    before = [x.start for x in loose]
    assert snap(loose, beats, [1, 2, 3, 4], 0.5, 0.3, 0.05)[0] == 0 and [x.start for x in loose] == before


def test_trim_overlaps_carries_attributes_through_merges():
    """segment.learned keeps each piece's pitch on the piece through trim_overlaps (zero-length pieces merge
    into the next, which keeps its own pitch)."""
    from modules.Midi.note_ops import trim_overlaps
    from modules.Speech_Recognition.TranscribedData import TranscribedData
    out = []
    for w, a, b, p in [("a", 0.0, 0.5, 60.0), ("b", 0.5, 0.5, 61.0), ("c", 0.5, 1.0, 62.0)]:
        x = TranscribedData()
        x.word, x.start, x.end, x.learned_pitch = w, a, b, p
        out.append(x)
    t = trim_overlaps(out)
    assert [x.word for x in t] == ["a", "b c"] and [x.learned_pitch for x in t] == [60.0, 62.0]
    assert all(x.end - x.start > 0 for x in t)


def test_trim_ends_cuts_a_note_end_back_to_where_the_voice_falls_silent(tmp_path):
    import numpy as np
    import soundfile as sf

    from modules.Midi import trim_ends as te
    sr = 16000
    t = np.arange(int(sr * 2.0)) / sr
    y = np.where((t >= 0.5) & (t < 1.0), 0.5 * np.sin(2 * np.pi * 220 * t), 0.0)   # sung 0.5..1.0 s
    path = tmp_path / "v.wav"
    sf.write(path, y, sr)
    times, rms = te.envelope(str(path), sr)
    notes = [seg("A3", 0.4, 1.3, "la "), seg("A3", 1.35, 1.6, "lo ")]
    e, s = te.trim(notes, times, rms, share=0.1, release=0.0, max_trim=0.5, min_gap=0.0, min_len=0.05,
                   starts=True, attack=0.0)
    assert abs(notes[0].end - 1.0) < 0.03 and abs(notes[0].start - 0.5) < 0.03 and e >= 1 and s >= 1
    # the silent second note: nothing louder than its own peak share is missing, it keeps min_len at least
    assert notes[1].end - notes[1].start >= 0.05 - 1e-9
    # min_gap keeps an edge that touches the next note; max_trim caps the move
    n2 = [seg("A3", 0.4, 1.3, "la "), seg("A3", 1.3, 1.6, "lo ")]
    te.trim(n2, times, rms, share=0.1, release=0.0, max_trim=0.1, min_gap=0.2, min_len=0.05, starts=False, attack=0.0)
    assert n2[0].end == 1.3 and n2[1].end == 1.6               # touching edge kept; a silent note is left alone
    n3 = [seg("A3", 0.4, 1.3, "la ")]
    te.trim(n3, times, rms, share=0.1, release=0.0, max_trim=0.1, min_gap=0.2, min_len=0.05, starts=False, attack=0.0)
    assert abs(n3[0].end - 1.2) < 1e-9


def test_timing_tree_features_fit_export_save_and_apply(tmp_path):
    import numpy as np

    from evaluation import timing_train as ttr
    from modules.Midi import timing_tree as tt
    rng = np.random.default_rng(0)
    t = np.arange(0, 60, 0.01)
    m = np.where((t % 2) < 1.2, 60.0, np.nan)                      # sung 1.2 s of every 2 s
    starts = np.arange(0, 58, 2.0) + 0.05
    ends = starts + 1.4                                            # our ends run 0.25 s late
    x = tt.features(starts, ends, np.full(len(starts), 60.0), t, m)
    assert x.shape == (len(starts), len(tt.ALL_FEATURES)) and np.isnan(x[0, 1]) and np.isnan(x[-1, 2])
    nb = len(tt.FEATURES) + len(tt.BEAT_FEATURES)
    assert np.isnan(x[:, len(tt.FEATURES):nb]).all()               # no beats: the beat columns stay empty
    rows = []
    for k in range(40):                                            # synthetic songs: late ends, the voicing shows it
        late = rng.uniform(0.0, 0.3, len(starts))
        e = starts + 1.15 + late
        xs = tt.features(starts, e, np.full(len(starts), 60.0), t, m)
        rows.append(ttr.SongRows(f"s{k}", xs, np.column_stack([np.zeros(len(starts)), -late])))
    model = ttr._fit(rows, depth=3, leaf=20, trees=50, seed=0)
    check = ttr.evaluate(model, rows[:5])
    assert check["end"]["after_ms"] < check["end"]["before_ms"]
    path = str(tmp_path / "t.npz")
    model.save(path)
    again = tt.load(path)
    assert np.allclose(again.predict(rows[0].x), model.predict(rows[0].x))
    notes = [seg("C4", 0.0, 1.0, "a "), seg("C4", 1.0, 2.0, "b "), seg("C4", 2.5, 3.0, "c ")]
    tt.apply(notes, np.array([[0.0, 0.3], [-0.2, 0.0], [0.0, -0.49]]), shrink=1.0, max_shift=0.2, min_len=0.05,
             starts=True, ends=True)
    assert notes[0].end <= notes[1].start + 1e-9            # no overlap after moving
    assert notes[2].end == 2.8 and notes[1].start >= notes[0].end - 1e-9


def test_timing_tree_note_kept_too_short_cuts_the_note_before_it_again():
    import numpy as np

    from modules.Midi import timing_tree as tt
    # the second note's start is predicted 0.1 s later, so the first may end there; its end is also predicted
    # 0.15 s earlier, too short for min_len: it keeps its old edges and the first note must not overlap it
    notes = [seg("C4", 0.0, 1.0, "a "), seg("C4", 1.0, 1.2, "b ")]
    tt.apply(notes, np.array([[0.0, 0.2], [0.1, -0.15]]), shrink=1.0, max_shift=0.3, min_len=0.1,
             starts=True, ends=True, min_gap=0.004)
    assert (notes[1].start, notes[1].end) == (1.0, 1.2) and notes[0].end == 1.0
    notes = [seg("C4", 0.02, 0.5, "a ")]                         # never before the song's start
    tt.apply(notes, np.array([[-0.1, 0.0]]), shrink=1.0, max_shift=0.3, min_len=0.1, starts=True, ends=True)
    assert notes[0].start == 0.0
    rng = np.random.default_rng(1)
    for _ in range(300):                                     # random notes and shifts: never an overlap
        k = 12
        gaps = rng.choice([0.0, 0.002, 0.05, 0.3], k)
        lens = rng.uniform(0.05, 0.6, k)
        s = np.cumsum(gaps + np.r_[0, lens[:-1]])
        notes = [seg("C4", float(a), float(a + d), "x ") for a, d in zip(s, lens)]
        tt.apply(notes, rng.normal(0, 0.2, (k, 2)), shrink=rng.uniform(0, 2), max_shift=0.4,
                 min_len=rng.uniform(0.0, 0.2), starts=True, ends=True, min_gap=rng.uniform(0, 0.02))
        assert all(b.start >= a.end - 1e-9 for a, b in zip(notes, notes[1:]))
        assert all(n.end >= n.start for n in notes) and notes[0].start >= 0.0


def test_timing_curve_paired_steps_on_the_same_held_out_songs(monkeypatch):
    import numpy as np

    from evaluation import timing_train as ttr
    from modules.Midi import timing_tree as tt
    rng = np.random.default_rng(0)
    t = np.arange(0, 60, 0.01)
    m = np.where((t % 2) < 1.2, 60.0, np.nan)
    starts = np.arange(0, 58, 2.0) + 0.05
    rows = []
    for k in range(30):
        late = rng.uniform(0.0, 0.3, len(starts))
        xs = tt.features(starts, starts + 1.15 + late, np.full(len(starts), 60.0), t, m)
        rows.append(ttr.SongRows(f"s{k}", xs, np.column_stack([np.zeros(len(starts)), -late])))
    monkeypatch.setattr(ttr, "collect", lambda plan, tap, fit, clean=False, cues=False: rows)
    out = ttr.curve({}, "notes.merge", fractions=(0.25, 1.0), repeats=2, leaf=5, trees=30)
    assert [r["share"] for r in out] == [0.25, 1.0] and out[0]["songs"] < out[1]["songs"] == 21
    assert "end_step" not in out[0] and "end_step" in out[1] and out[1]["held"] == 9
    assert out[1]["end_ms"] < out[1]["end_before_ms"]


def test_timing_beat_features_and_a_model_without_them_still_loads(tmp_path):
    import numpy as np

    from modules.Midi import timing_tree as tt
    beats = np.arange(0.0, 10.0, 0.5)                                # 120 BPM, one beat a bit longer
    beats[10:] += 0.1
    x = tt.beat_features(np.array([1.1, 4.95]), np.array([1.6, 5.4]), beats)
    col = {n: k for k, n in enumerate(tt.BEAT_FEATURES)}
    assert abs(x[0, col["start_phase"]] - 0.2) < 1e-9 and abs(x[0, col["start_to_beat"]] - 0.1) < 1e-9
    assert abs(x[0, col["end_to_half"]] - (1.6 - 1.5)) < 1e-9 and abs(x[0, col["length_beats"]] - 1.0) < 1e-9
    assert abs(x[1, col["beat_0"]] - 1.2) < 1e-9 and abs(x[1, col["beat_-1"]] - 1.0) < 1e-9   # 4.5 -> 5.1: longer
    assert np.isnan(x[0, col["beat_-4"]])                           # before the first beat: nothing
    assert np.isnan(tt.beat_features(np.array([1.0]), np.array([2.0]), [0.0, 0.5])).all()
    rng = np.random.default_rng(0)                                   # a model from before the beat columns
    m = tt.TimingModel(feature=[0, -1, -1], threshold=[0.5, 0, 0], left=[1, 0, 0], right=[2, 0, 0],
                       missing_left=[True, False, False], value=[0, 0.1, -0.1], tree_root=[0], tree_output=[1],
                       baseline=[0.0, 0.0])
    path = str(tmp_path / "old.npz")
    np.savez_compressed(path, kind=np.array(tt.MODEL_KIND), features=np.array(tt.FEATURES), info=np.array("{}"),
                        **{k: getattr(m, k) for k in ("feature", "threshold", "left", "right", "missing_left",
                                                       "value", "tree_root", "tree_output", "baseline")})
    old = tt.load(path)
    x = np.full((2, len(tt.ALL_FEATURES)), np.nan)
    x[:, 0] = [0.3, 0.8]
    x[:, len(tt.FEATURES):] = rng.normal(size=(2, len(tt.EXTRA_FEATURES)))
    assert np.allclose(old.predict(x)[:, 1], [0.1, -0.1])


def test_timing_clean_pairs_drop_split_notes_and_views_moved_by_a_tree():
    import numpy as np

    from evaluation import timing_train as ttr
    from modules.Midi import timing_tree as tt
    ours = [(0.0, 1.0), (1.2, 2.0), (3.0, 4.0)]
    ref = [(0.1, 0.9), (1.1, 1.5), (1.5, 2.1), (3.1, 3.9)]          # our second note is split in the chart
    pr = ttr.pairs(ours, ref)
    assert (1, 1) in pr or (1, 2) in pr
    assert ttr.clean_pairs(ours, ref, pr) == [(0, 0), (2, 3)]
    views = [{"position": 3, "step": "notes.merge", "artifact": "notes"},
             {"position": 4, "step": "notes.timing_tree_merged", "artifact": "notes"},
             {"position": 6, "step": "notes.calibrate", "artifact": "notes"}]
    assert ttr.moved_by_tree(views, views[2]) and not ttr.moved_by_tree(views, views[0])
    notes = [seg("C4", 0.0, 1.0, "a "), seg("C4", 2.0, 3.0, "b ")]
    tt.apply(notes, np.array([[0.1, 0.1], [0.1, 0.1]]), shrink=1.0, max_shift=0.3, min_len=0.05, starts=True,
             ends=True, end_shrink=0.0)                             # separate shares: starts move, ends stay
    assert [(round(n.start, 3), n.end) for n in notes] == [(0.1, 1.0), (2.1, 3.0)]


def test_timing_screen_cues_pairs_every_set_against_none(monkeypatch):
    import numpy as np

    from evaluation import timing_train as ttr
    from modules.Midi import timing_tree as tt
    rng = np.random.default_rng(0)
    t = np.arange(0, 60, 0.01)
    m = np.where((t % 2) < 1.2, 60.0, np.nan)
    beats = np.arange(0.0, 60.0, 0.5)
    rows = []
    for k in range(30):                          # starts land 0..0.2 s off the beat; the chart starts on it
        starts = np.arange(0, 58, 2.0) + rng.uniform(0.0, 0.2, 29)
        xs = tt.features(starts, starts + 1.0, np.full(29, 60.0), t, m, cues={"beats": beats})
        rows.append(ttr.SongRows(f"s{k}", xs, np.column_stack([-(starts % 0.5), np.zeros(29)])))
    monkeypatch.setattr(ttr, "collect", lambda plan, tap, fit, clean=False, cues=False: rows)
    sets = {"none": (), "beats": tt.CUE_GROUPS["beats"], "all-beats": ttr.cue_sets()["all-beats"]}
    out = {r["set"]: r for r in ttr.screen({}, "notes.merge", sets=sets, repeats=2, leaf=5, trees=40)}
    assert out["none"]["start_diff"] == 0 and out["beats"]["start_ms"] < 0.5 * out["none"]["start_ms"]
    assert "grid" in ttr.cue_sets() and set(ttr.cue_sets()["all"]) == set(tt.EXTRA_FEATURES)


def test_timing_cue_groups_from_pitch_syllables_onsets_and_loudness():
    import numpy as np

    from modules.Midi import timing_tree as tt
    t = np.arange(0, 10, 0.01)
    m = np.where((t >= 1.02) & (t < 1.9), 60.0, np.nan)              # sung 1.02 .. 1.9 s
    m[(t >= 1.5) & (t < 1.9)] = 62.0                                  # a jump at 1.5 s
    cues = {"beats": list(np.arange(0.0, 10.0, 0.5)),
            "syllables": [(1.04, 1.45, False), (1.5, 1.88, True)],
            "mix": {"onsets": [1.0, 1.5], "strength": [2.0, 1.0]},
            "vocal": {"onsets": [1.03], "strength": [1.0], "rms_t": list(t), "rms": list(np.where(np.isnan(m), 1e-4, 0.1))}}
    x = tt.cue_features(np.array([1.0, 1.52]), np.array([1.5, 1.95]), t, m, cues)
    c = {f: k for k, f in enumerate(tt.EXTRA_FEATURES)}
    assert abs(x[0, c["start_to_voiced_on"]] - (1.0 - 1.02)) < 0.011 and abs(x[1, c["end_to_voiced_off"]] - 0.05) < 0.011
    assert abs(x[1, c["start_to_jump"]] - 0.02) < 0.04 and x[1, c["jump_at_start"]] > 1.5
    assert abs(x[0, c["start_to_syllable"]] + 0.04) < 1e-9 and abs(x[0, c["start_to_word"]] + 0.04) < 1e-9
    assert x[1, c["end_word_end"]] == 1.0 and abs(x[1, c["end_to_syllable_end"]] - 0.07) < 1e-9
    assert x[0, c["start_to_mix_onset"]] == 0.0 and abs(x[0, c["mix_onset_strength"]] - 2.0 / 1.5) < 1e-9
    assert x[0, c["rms_rise_start"]] > 3
    y = tt.cue_features(np.array([1.0]), np.array([1.88]), t, m, cues)
    assert y[0, c["rms_fall_end"]] < -3                               # the voice stops 0.02 s after the end
    assert x[0, c["phrase_index"]] == 0 and x[1, c["phrase_index"]] == 1 and x[0, c["phrase_left"]] == 1
    assert abs(x[0, c["start_to_quarter"]]) < 1e-9 and abs(x[0, c["bpm"]] - 120) < 1e-9
    assert np.isnan(tt.cue_features(np.array([1.0]), np.array([1.5]), t, m, {})[0, c["start_to_mix_onset"]])


def test_timing_vocal_stem_is_found_in_the_work_cache(tmp_path):
    from evaluation import timing_train as ttr
    d = tmp_path / "work" / "cache" / "A - B" / "separation_1234abcd_htdemucs_ft_seed0"
    d.mkdir(parents=True)
    (d / "vocals.wav").write_bytes(b"x")
    plan = {"config": {"stages": {"separate": {"params": {"model": {"value": "htdemucs_ft"},
                                                          "separator_model": {"value": None}, "seed": {"value": 0}}}}},
            "evaluation": {"work": str(tmp_path / "work")}}
    assert ttr.vocal_stem(plan, "A - B") == str(d / "vocals.wav") and ttr.vocal_stem(plan, "C - D") is None


def test_timing_pairs_are_mutual_best_overlaps():
    from evaluation import timing_train as ttr
    ours = [(0.0, 1.0), (1.0, 1.2), (2.0, 3.0)]
    ref = [(0.1, 1.1), (2.2, 2.9), (5.0, 6.0)]
    assert ttr.pairs(ours, ref) == [(0, 0), (2, 1)]


def test_unsung_syllables_without_a_note_go_or_give_their_text_to_the_nearest():
    import numpy as np
    from types import SimpleNamespace as NS

    from modules.Midi.unsung import remove_unsung
    t = np.arange(0, 4, 0.01)
    voiced = (t < 1.0) | ((t > 2.0) & (t < 2.5))          # voice at 0-1 s and 2-2.5 s
    syl = [NS(start=0.1, end=0.5, word="hel", is_word_end=False, placement="note"),
           NS(start=0.5, end=0.9, word="lo ", is_word_end=True, placement="note"),
           NS(start=1.4, end=1.6, word="la ", is_word_end=True, placement="kept"),        # silence: goes
           NS(start=2.1, end=2.4, word="yeah ", is_word_end=True, placement="room"),      # voiced: stays
           NS(start=3.0, end=3.2, word="oh ", is_word_end=True, placement="note")]        # silent but placed: stays
    out, n = remove_unsung(syl, t, voiced, 0.2, 0.0, "drop")
    assert n == 1 and [s.word for s in out] == ["hel", "lo ", "yeah ", "oh "]
    out, n = remove_unsung(syl, t, voiced, 0.2, 0.0, "merge")
    assert n == 1 and [s.word for s in out] == ["hel", "lo la ", "yeah ", "oh "]       # nearest in time: before
    assert syl[1].word == "lo "                                                          # the input is not changed
    out, n = remove_unsung(syl, t, voiced, 0.0, 0.0, "drop")
    assert n == 0


def test_game_free_notes_remembered_for_the_whole_song(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from modules.Midi import place_on_notes as pon
    calls = []

    def fake(audio, syllables, language, model_dir, device, *args):
        calls.append(args)
        return [(0.1, 0.4, 60.0), (0.5, 0.9, 62.5)]
    monkeypatch.setattr(pon, "free_notes", fake)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text('{"samplerate": 44100}')
    audio = tmp_path / "vocals.wav"
    audio.write_bytes(b"fake")
    syl = [NS(start=0.1, end=0.4), NS(start=0.5, end=0.9)]
    memo = str(tmp_path / "memo")
    args = (str(audio), syl, "en", str(tmp_path / "model"), "cpu", 0.2, 8, 30.0, 0, 2, 0.2, 60.0, 0.5)
    a, hit_a = pon.free_notes_remembered(memo, *args)
    b, hit_b = pon.free_notes_remembered(memo, *args)
    assert (hit_a, hit_b) == (False, True) and a == b == [(0.1, 0.4, 60.0), (0.5, 0.9, 62.5)] and len(calls) == 1
    _, hit = pon.free_notes_remembered(memo, *args[:-1], 0.8)              # another pause: GAME runs again
    assert not hit and len(calls) == 2
    _, hit = pon.free_notes_remembered(memo, args[0], [NS(start=0.2, end=0.4)], *args[2:])   # other syllables
    assert not hit and len(calls) == 3
    _, hit = pon.free_notes_remembered(None, *args)                       # no memo dir: always runs
    assert not hit and len(calls) == 4


def test_gaps_between_notes_end_notes_early_but_keep_starts_and_a_minimum_length():
    from types import SimpleNamespace as NS

    from modules.Midi.note_gaps import open_gaps
    notes = [NS(start=0.0, end=1.0), NS(start=1.0, end=1.5), NS(start=1.55, end=1.6), NS(start=1.62, end=2.0),
             NS(start=3.0, end=3.5)]
    out, moved = open_gaps(notes, 0.1, 0.08)
    assert [round(n.end, 3) for n in out] == [0.9, 1.45, 1.6, 2.0, 3.5]     # 1.55-1.6: min_len 0.08 > its length
    assert [n.start for n in out] == [0.0, 1.0, 1.55, 1.62, 3.0] and moved == 2
    assert notes[0].end == 1.0                                               # the input is not changed


def test_line_breaks_measure_pauses_before_the_timing_tree():
    from modules.Ultrastar import line_breaks as lb
    notes = [seg("C4", 0.0, 0.5, "la "), seg("C4", 0.5, 1.0, "lo ")]
    assert lb._words(notes)[1][2] - lb._words(notes)[0][3] == 0.0
    notes[0].gap_start, notes[0].gap_end = 0.0, 0.5             # the tree cut the first note's end to 0.3
    notes[0].end = 0.3
    w = lb._words(notes)
    assert w[1][2] - w[0][3] == 0.0                              # the pause the tree made is not seen


def test_timing_onsets_are_measured_once_per_audio_file(tmp_path, monkeypatch):
    from modules.Midi import timing_tree as tt
    calls = []
    monkeypatch.setattr(tt, "audio_cues", lambda p: calls.append(p) or {"onsets": [1.0], "strength": [2.0]})
    audio = tmp_path / "vocals.wav"
    audio.write_bytes(b"x")
    a = tt.audio_cues_cached(str(audio), cache=str(tmp_path / "cues"))
    b = tt.audio_cues_cached(str(audio), cache=str(tmp_path / "cues"))
    assert a == b == {"onsets": [1.0], "strength": [2.0]} and len(calls) == 1
    audio.write_bytes(b"xy")                      # a new file under the same name: measured again
    tt.audio_cues_cached(str(audio), cache=str(tmp_path / "cues"))
    assert len(calls) == 2


def test_a_train_command_tees_its_output_and_records_into_a_run_log(tmp_path, capsys):
    import logging
    import os

    from evaluation import jobs
    from pipeline import log as plog
    plog.setup()                                  # as the command line does first
    with jobs.tee_log(str(tmp_path), ["train", "timing", "--screen-cues"]) as path:
        print("cue columns table")
        logging.getLogger("ultrasinger.timing").info("timing screen: songs with each cue group")
        assert os.environ[jobs.TRAIN_LOG_ENV] == path
    text = open(path, encoding="utf-8").read()
    assert os.path.dirname(path) == str(tmp_path / "runs") and path.endswith("-train-timing.log")
    assert "cue columns table" in text and "songs with each cue group" in text
    assert "cue columns table" in capsys.readouterr().out and jobs.TRAIN_LOG_ENV not in os.environ
