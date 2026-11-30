"""Shim for stage `syllables.from_chart` (values, spaces and resources: config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipeline.core import Stage, stage


@stage
class SyllablesFromChart(Stage):
    """UltraStar txt -> its syllables with the chart's timing (+ tempo, language).
    Re-pitch runs: everything except the pitch comes from the chart."""
    name = "syllables.from_chart"
    inputs = {"chart": "chart"}
    outputs = {"syllables": "syllables", "tempo": "tempo", "language": "language"}

    @dataclass
    class Params:
        language: str | None   # default: from the chart's #LANGUAGE

    def run(self, ctx, chart):
        import re
        from modules.media_input import read_chart_headers
        from modules.Speech_Recognition.TranscribedData import TranscribedData
        from modules.Ultrastar.ultrastar_txt import FILE_ENCODING
        h = read_chart_headers(chart)
        bpm = float(h["BPM"].replace(",", "."))
        gap = float(h.get("GAP", "0").replace(",", ".")) / 1000.0
        beat = 60.0 / (bpm * 4)
        out = []
        with open(chart, encoding=FILE_ENCODING, errors="replace") as f:
            for line in f:
                if line.startswith(("P2", "P 2")):
                    break  # duets: first voice only
                m = re.match(r"([:*FRG]) +(-?\d+) +(\d+) +(-?\d+) ?(.*)$", line.rstrip("\r\n"))
                if not m:
                    continue
                start, dur, text = int(m.group(2)), int(m.group(3)), m.group(5)
                t = TranscribedData()
                t.word, t.start, t.end = text, round(gap + start * beat, 3), round(gap + (start + dur) * beat, 3)
                t.is_word_end, t.is_hyphen = text.endswith(" "), False
                out.append(t)
        language = self.params.language or (h.get("LANGUAGE") or "")[:2].lower()
        if not language:
            logging.getLogger("ultrasinger.stages").warning(
                "FALLBACK: chart has no #LANGUAGE and syllables.from_chart.language is not set; assuming 'en'")
            language = "en"
        # tempo only sets the writer's beat grid; the chart's own BPM keeps every note on a beat
        return {"syllables": out, "tempo": bpm, "language": language}
