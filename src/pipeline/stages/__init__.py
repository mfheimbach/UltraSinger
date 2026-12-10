"""Stage shims, one module per stage, wrapping UltraSinger's processing steps, in one package per
domain (what the stages work on): audio, lyrics, syllables, pitch, notes, output. A stage's domain is
its package (Stage.domain); its family is the part of its name before the first dot (notes.merge:
notes), and neighbouring steps of one family stick together on the workbench.

Artifact names used by the default presets:
  audio.mix, audio.vocals, audio.instrumental, audio.lead, audio.processed
  words, syllables, pitch, aux.game, notes, tempo, beats, key, language, lyrics, media, file.txt, file.midi
  (chart: the reference chart, in oracle runs only)

A new stage: a module in its domain's package (stage notes.merge: notes/notes_merge.py) plus its entry
in config.yaml (tests are generated from it). Importing this package registers every stage.

Logging: stages log through logging.getLogger("ultrasinger.<area>"); see pipeline/log.py.
"""

import importlib
import pkgutil

DOMAINS = ("audio", "lyrics", "syllables", "pitch", "notes", "output")

for _domain in DOMAINS:
    _pkg = importlib.import_module(f"{__name__}.{_domain}")
    for _m in sorted(pkgutil.iter_modules(_pkg.__path__), key=lambda m: m.name):
        importlib.import_module(f"{_pkg.__name__}.{_m.name}")
