"""Small examples that must hold, run on every edit (a failing check names its line)."""
import pandas as pd

from . import grade, pair, parse


def _tokens(chart, ours):
    rows = [{"side": "chart", "text": w, "t0": float(i), "t1": i + 0.5, "line": 0, "src": [i], "syl": False, "newline": i == 0}
            for i, w in enumerate(chart)]
    rows += [{"side": "ours", "text": w, "t0": float(i), "t1": i + 0.5, "line": -1, "src": [i], "syl": False, "newline": False}
             for i, w in enumerate(ours)]
    t = pd.DataFrame(rows)
    t.insert(1, "id", range(len(t)))
    return t


def check_same_text_is_right():
    t = _tokens(["hello", "world"], ["hello", "world"])
    p = grade.text(pair.in_order(t), t)
    assert list(p["category"]) == ["right", "right"]


def check_a_word_too_late_is_still_a_match_by_text():
    t = _tokens(["a", "b"], ["b"])
    p = grade.shift(grade.text(pair.in_order(t), t), t)
    assert list(p["category"]) == ["missing", "right"] and p["shift"].iloc[1] == -1.0


def check_holds_join_their_word():
    rows = [{"side": "chart", "text": x, "t0": 0.0, "t1": 1.0, "line": 0, "src": [0], "syl": True, "newline": i == 0}
            for i, x in enumerate(["Lie", "be ", " ~"])]
    t = pd.DataFrame(rows)
    t.insert(1, "id", range(len(t)))
    assert list(parse.words(t)["text"]) == ["Liebe"]


def check_two_words_on_one_note_are_two_words():
    rows = [{"side": "ours", "text": x, "t0": 0.0, "t1": 1.0, "line": 0, "src": [i], "syl": True, "newline": i == 0}
            for i, x in enumerate(["up that ", "hill ", "I real", "ized "])]
    t = pd.DataFrame(rows)
    t.insert(1, "id", range(len(t)))
    assert list(parse.words(t)["text"]) == ["up", "that", "hill", "I", "realized"]


def check_a_word_that_sounds_the_same_costs_little():
    t = parse.phonemes(_tokens(["colour", "night"], ["color", "nite"]), language="en")
    p = grade.text(pair.in_order(t, sounds=True), t, sounds=True)
    letters = grade.text(pair.in_order(t), t)
    assert p["cost"].sum() < letters["cost"].sum(), (list(p["cost"]), list(letters["cost"]))


def check_a_shorter_run_is_the_same_word_and_single_words_stay():
    t = parse.repeats(_tokens(["oh", "oh", "ooh", "la", "vie"], ["oh", "la", "la", "vie"]))
    assert list(t["text"]) == ["oh", "la", "vie", "oh", "la", "vie"] and list(t["repeat"]) == [3, 1, 1, 1, 2, 1]
    p = grade.repeats(grade.text(pair.in_order(t), t), t)
    assert list(p["category"]) == ["repeats", "repeats", "right"] and p["cost"].sum() == 0
