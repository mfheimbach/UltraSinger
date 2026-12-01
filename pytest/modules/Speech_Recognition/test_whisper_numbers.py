import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from modules.Speech_Recognition.Whisper import number_to_words  # noqa: E402


def test_only_digit_runs_become_words():
    assert number_to_words("in 2014 ...", "en") == "in two thousand and fourteen ..."
    assert number_to_words("Steht auf… True None 'x'", "de") == "Steht auf… True None 'x'"
    assert number_to_words("3 Tage", "de") == "drei Tage"
