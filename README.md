# UltraSinger-ng

A test bench for making UltraStar karaoke charts automatically: a pipeline of swappable steps (separation,
transcription, syllables, pitch, notes), an experiment engine that measures every step against reference
charts and tunes it, and a local workbench (`us ui`) to rearrange the pipeline, run and tune it, and see
line by line where a chart loses points. A rework of [UltraSinger](https://github.com/rakuri255/UltraSinger)
by Vadim Rangnau (MIT).

**Status: a test bench, not yet a finished tool.** Most of the work so far went into measuring well: the
note score and its terms, staged runs, the workbench. Charts can be made (`us run`), but their quality is
what the bench is for: transcription, syllables and the metric itself are still being worked on, and
defaults change as results come in. Expect rough edges outside the bench.

## Install

```bash
uv sync                      # Python 3.12/3.13; installs the `us` command into .venv
source .venv/bin/activate    # then `us ...` works in this shell (or prefix every call: `uv run us ...`)
```

FFmpeg must be on the PATH. On Linux/Windows the GPU path uses PyTorch's CUDA 12 wheels and
onnxruntime-gpu 1.26 (CUDA 12); `us check` verifies that ONNX models really run on the GPU.
Optional extras: `uv sync --extra qwen` (Qwen3-ASR stage), `--extra separator` (audio-separator models,
lead-vocal separation), `--extra pitch` (CREPE and FCPE pitch trackers), `--extra espeak` (GPLv3, for
comparing only). `uv sync` installs exactly what it is given and removes the rest: name every extra you
use in one command (`uv sync --extra separator --extra pitch`). ROSVOT (`segment.rosvot`) runs
in its own environment: `us setup rosvot` installs code, checkpoints and environment once.

Candidate engines are in the configuration but off; `us exp engines` compares each with the current
configuration on train songs: Krumhansl-Schmuckler key detection, lead-vocal pitch (karaoke separation),
CREPE, FCPE, ROSVOT, freestyle notes, onset snapping (SuperFlux).

## Make a chart

```bash
us run "Artist - Title.mp3"                 # also video files and YouTube URLs
us run chart.txt                            # keep a chart's syllables and timing, re-detect pitches
us run song.mp3 --language de --midi --set notes.calibrate.offset=-0.05
us run song.mp3 --preset cpu_fullsong       # lighter models for CPU-only machines
```

The chart lands in `output/Artist - Title/` next to the input, with `lineage.json` (every value and
the code version that made it) and `run_log.jsonl`.

## How it is organised

- `config.yaml`: the effective configuration and its history. Per stage: every parameter (value,
  meaning, search space, preferred value), device, disk cache, seed; the step order; how stages run
  (`runner`: every stage in an isolated worker process; limits are measured on the machine).
- `src/pipeline/stages/<domain>/`: one shim per stage, code only, in one package per domain (audio,
  lyrics, syllables, pitch, notes, output; the workbench colours steps by it). A stage's family is the
  part of its name before the first dot (`notes.merge`): neighbouring steps of one family stick together.
  A new model is a shim plus its entry in `config.yaml`; tests are generated from the config.
- `src/ui/`: the workbench (`us ui`): `server.py` serves the CLI's functions on 127.0.0.1; the page's
  modules follow the code: `pipeline.js` (Pipeline.layout), `overrides.js` (load_preset's grammar),
  `measure.js` (us exp --steps: the Measure button, the scoreboard), `stage.js` (a step: measured, settings,
  tuning groups, notes), `configuration.js` (changes, lines, modules), `runs.js` (jobs), `sheet.js`
  (results, step report, the plan).
- `docs/modules/<stage>.md`: what we learned about each module (edited in the workbench, a step's Notes).
- `experiments.yaml`: how we measure. Songs are chosen automatically (seeded split by artist group,
  stratified by edition; songs tuned on before never go to test; the test split is protected), the
  objective (a third each: the game's Medium score both ways, our chart sung by the reference and the
  reference sung by ours, golden notes x2; and `words_sound` from metrics/text on the final chart), the
  guard (`note_score`: notes paired one-to-one, start/end/pitch/syllable costs linear up to a cap; tuning
  adopts nothing that makes it significantly worse), declared experiments and tuning groups.
- `data/catalog.yaml`: your song catalog (pool, exclusions, hard and burned songs). Local and
  git-ignored: the repository ships no song data (template: `data/catalog.example.yaml`). Charts that
  can't be references are excluded on their own (`us songs` lists them): made by UltraSinger, or notes
  running past the end of the audio (a duet's second voice appended after the song).
- `presets/`: small overlays of the configuration (`base: config`).
- Results: every chart and every metric in a Parquet store (`results/`, readable from R via arrow);
  nothing is computed twice, changed metrics re-score stored charts, a new objective is a query.

## Measure and tune

```bash
us check --soak 12               # tests, GPU, configuration; 12 songs fresh: memory must stay flat
us exp --list                    # declared experiments
us exp noise                     # noise of the random stages (seed replicates)
us tune --list                   # groups; * = stage code changed since the last tuning
us tune --groups "note timing"   # nothing is tuned by default
us adopt results/tuning/<time>/candidate.yaml --note "why"   # into config.yaml, with a history entry
us exp engines --songs 3         # any run on fewer songs first: small, then medium, then the full size
us exp engines --configs current --steps --songs 3   # also every step's result against the chart (checkpoints),
                                 # and what it wrote (results/steps/views): the lines of every step in the workbench
us exp lyrics_first --steps --songs 3   # published lyrics (LRCLIB; first run online) against transcription alone
us review                        # where the note score is lost, line by line (HTML, train songs)
us songs [--unburn] [--pool DIR] # song labels (train/holdout/test/hard/exclude; data/labels.yaml): kept, new songs get labels
us rescore engines               # stored charts under other metric parameters (metric_variants)
us ui --open                     # the workbench: the pipeline as the bench (move, switch, swap, set values; run, tune, review), results, plan
```

Text metrics live in `metrics/text/` as ordinary code you own: `parse.py` (tokens table in, tokens table
out: syllables into words, cleaning), `pair.py` (tokens in, pairs out: by text alone in order, or by time),
`grade.py` (pairs in, pairs out: your categories and costs, the time shift of text matches), `sounds.py`
(how words sound: IPA from gruut, a feature distance from panphon, both MIT), `metrics.py`
(which steps make a metric; `HEADLINE`) and `checks.py` (small examples that must hold). The runner in
`src/evaluation/textmetrics.py` only feeds the steps and records each one's table; nothing happens in
between. `words_wer` reproduces the built-in word accuracy; `words_text` grades text alone (times ignored) in both
directions (`Metric(per="both")`: the mean of the chart judged by ours and ours by the chart, so missing
words cost the chart's side and extra words ours; each pair's `weight` is in the score stage's table);
`words_sound` is `words_text` where a word costs by its sound instead when that is closer (colour/color,
nite/night: chart language from `#LANGUAGE`; en, de, es, fr, it, nl, pt); `words_timing` measures how far the
text matches are off in time. The workbench's Metrics edits the files on
one half of the screen with live results on the other: per song, per line, and the table after every stage.
When they change, measured steps are scored again from what they wrote (`results/steps/views`), no run.

Tuning searches each named group on one fixed subset of the train songs, keeps a change only if it
beats the noise (noise SD x sqrt(2 ln k) for k candidates), prefers faster settings on ties, and
scores the final combination once on holdout songs no decision has seen. A group can name its own
`objective:` for what the note score does not see (golden notes on `golden_f1`, octaves on
`octave_agree`); it is adopted only if the plan's objective holds too. In the workbench, changes show
with their noise (± the 95% interval over the songs both sides measured; grey inside it). Holdout and test are for
decisions only: experiments run on train; `us adopt` burns the holdout songs it was decided on.

## Models trained on your songs

Three candidate steps learn from the train songs (never holdout or test); their models are derived from
your song library and stay outside the repository (`~/.cache/ultrasinger/models/`). The ideas and much
of the code come from MrDix's UltraSinger fork (MIT).

```bash
us exp word_placement --steps            # stores pitch tracks and charts of train songs (any --steps run does)
us train pitch-context                   # notes.pitch_context: a note's pitch from its musical context
us train chart-confidence                # write.confidence: how far a chart can be trusted, per song and line
us train segmentation --extract          # segment.learned: note segmentation learned from the charts (GPU)
```

`us exp engines` then compares them with the current configuration (`pitch_context`,
`learned_segmentation`); `write.confidence` writes `<song> [Confidence].json` next to a chart.

## Other commands

```bash
us stages                        # every stage, what it reads and writes, its parameters
us show [--set ...] [--check] [--where STEP]
us estimate song.mp3             # expected runtime from earlier runs on this machine
us cache --older-than-hours 48 [--delete]
```

## Development

```bash
uv run pytest pytest/
```
