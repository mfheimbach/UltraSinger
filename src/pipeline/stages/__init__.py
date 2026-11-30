"""Stage shims, one module per stage, wrapping UltraSinger's processing steps.

Artifact names used by the default presets:
  audio.mix, audio.vocals, audio.instrumental, audio.processed
  words, syllables, pitch, aux.game, notes, tempo, key, language, lyrics, media, file.txt

A new stage: one module here plus its entry in config.yaml (tests are generated from it).

Logging: stages log through logging.getLogger("ultrasinger.<area>"); see pipeline/log.py.
"""

from pipeline.stages.separate import SeparateVocals  # noqa: F401
from pipeline.stages.prepare import PrepareVocals  # noqa: F401
from pipeline.stages.tempo import Tempo  # noqa: F401
from pipeline.stages.key import Key  # noqa: F401
from pipeline.stages.transcribe_whisper import TranscribeWhisper  # noqa: F401
from pipeline.stages.words_place_untimed import PlaceUntimedWords  # noqa: F401
from pipeline.stages.lyrics_lrclib import LyricsLookupLRCLIB  # noqa: F401
from pipeline.stages.words_correct_lyrics import CorrectWithLyrics  # noqa: F401
from pipeline.stages.words_strip_punctuation import StripPunctuation  # noqa: F401
from pipeline.stages.words_align_text import AlignText  # noqa: F401
from pipeline.stages.transcribe_qwen3 import TranscribeQwen3  # noqa: F401
from pipeline.stages.syllables_hyphenate import Hyphenate  # noqa: F401
from pipeline.stages.syllables_silence_split import SilenceSplit  # noqa: F401
from pipeline.stages.syllables_trim_overlaps import TrimOverlaps  # noqa: F401
from pipeline.stages.syllables_from_chart import SyllablesFromChart  # noqa: F401
from pipeline.stages.pitch_rmvpe import PitchRMVPE  # noqa: F401
from pipeline.stages.segment_game import SegmentGAME  # noqa: F401
from pipeline.stages.segment_contour import SegmentContour  # noqa: F401
from pipeline.stages.notes_from_pitch import NotesFromPitch  # noqa: F401
from pipeline.stages.notes_game_pitch import NotesGamePitch  # noqa: F401
from pipeline.stages.notes_quantize_key import QuantizeKey  # noqa: F401
from pipeline.stages.notes_merge import MergeNotes  # noqa: F401
from pipeline.stages.notes_snap_edges import SnapEdges  # noqa: F401
from pipeline.stages.notes_calibrate import Calibrate  # noqa: F401
from pipeline.stages.notes_line_breaks import LineBreaks  # noqa: F401
from pipeline.stages.notes_pause_breaks import PauseBreaks  # noqa: F401
from pipeline.stages.write_ultrastar import WriteUltraStar  # noqa: F401
from pipeline.stages.write_midi import WriteMidi  # noqa: F401
from pipeline.stages.write_conventions import WriteConventions  # noqa: F401
from pipeline.stages.separate_lead import SeparateLead  # noqa: F401
from pipeline.stages.pitch_crepe import PitchCrepe  # noqa: F401
from pipeline.stages.pitch_fcpe import PitchFCPE  # noqa: F401
from pipeline.stages.segment_rosvot import SegmentROSVOT  # noqa: F401
from pipeline.stages.notes_freestyle import Freestyle  # noqa: F401
from pipeline.stages.notes_snap_onsets import SnapOnsets  # noqa: F401
