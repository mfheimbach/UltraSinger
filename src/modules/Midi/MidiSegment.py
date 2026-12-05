from dataclasses import dataclass


@dataclass
class MidiSegment:
  note: str
  start: float
  end: float
  word: str
  line_start: bool = False  # first note of a planned line
  pitch: float | None = None  # unrounded MIDI pitch the note came from (key quantization uses it)
  kind: str = ":"  # UltraStar note type: ":" normal, "F" freestyle (sung without a pitch)
  pitch_from: str = ""  # where the pitch came from: confident | voiced (no confident frame) | none | game | neighbours
