"""UltraSinger-ng: create UltraStar karaoke charts from songs, and measure and tune how well it does.

  us run "Artist - Title.mp3"            a chart (audio/video file, YouTube URL; a .txt chart: re-pitch)
  us run song.mp3 --preset cpu_fullsong --set transcribe.whisper.language=de
  us stages                              every stage, what it reads and writes, its parameters
  us show [--set ...] [--check] [--where STEP]   effective values and where they come from
  us estimate song.mp3                   expected runtime on this machine
  us exp --list | us exp noise           declared experiments (experiments.yaml)
  us tune --list | --groups "a,b" | --changed     tuning (nothing by default)
  us tune --with step.use=stage --groups "a,b"    tuning in a configuration with an engine swapped in
  us adopt results/tuning/<time>/candidate.yaml   write a tuning result into config.yaml
  us queue queues/smoke.yaml              several runs one after another, unattended (--dry-run: list them)
  us check [--values] [--soak 12]        tests, configuration, every search value once, a soak run
  us review [--songs "A - B,C - D"]      where the note score is lost, line by line (HTML; train songs)
  us diff results/reports/<exp>/<time>   an experiment's charts side by side, line by line (HTML + text)
  us songs [--unburn] [--pool DIR]       the song labels (train/holdout/test/hard/exclude): new songs get labels
  us songs --audit | --label hard "A - B" --note why   reference charts that do not cover their audio; relabel
  us songs --offsets [--apply]                         reference charts off their audio as a whole: move their #GAP
  us songs --refcheck [--pick-file FILE]               every chart against its own audio (pitch tracker, no pipeline)
  us songs --intake                      new/re-downloaded songs: what to measure (us exp intake --pick-file ...)
  us exp NAME --pick "A - B" --pick ...  an experiment on these train songs (picked in the workbench)
  us rescore engines [--variants a,b]    an experiment's stored charts under other metric parameters
  us ui [--open]                         the workbench in the browser: start and watch runs, results, metrics
  us exp|tune ... --songs 5              the same run on 5 songs: small, then medium, then the full size
  us exp|tune|check ... --detach         run in the background (one run at a time; rerun = resume)
  us follow                              watch the background run; returns when it has finished
  us cache --older-than-hours 48 [--delete]      clean the evaluation stage cache
  us setup rosvot                        install an engine that runs outside this environment
  us train pitch-context                 learn note pitches from their context (train songs measured with --steps)
  us train chart-confidence              learn to rate a chart without a reference (stored charts of train songs)
  us train segmentation [--extract]      learn note segmentation from the train songs (a candidate for GAME)

Values live in config.yaml (presets/ hold overlays); experiments in experiments.yaml.
--set: step.param=value | step.after=other | step.before=other | -step | +stage[#id][@after=step]
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

log = logging.getLogger("ultrasinger.cli")
PLAN = os.path.join(ROOT, "experiments.yaml")


def device(choice: str) -> str:
    if choice == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return "cpu"
    if choice == "cuda":
        return "cuda"
    from pipeline.workers import _gpu_total_mb
    return "cuda" if _gpu_total_mb() else "cpu"


def _pipeline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="config", help="preset name or path (default: config = config.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="OVERRIDE", help="override (repeatable, in order)")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="us", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from version import APP_VERSION
    ap.add_argument("--version", action="version", version=f"UltraSinger-ng {APP_VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="make a chart")
    r.add_argument("input", help="audio/video file, YouTube URL, or UltraStar txt (re-pitch)")
    r.add_argument("-o", "--output", help="output folder (default: 'output' next to the input)")
    _pipeline_args(r)
    r.add_argument("--language", help="language code (skips detection), e.g. en, de")
    r.add_argument("--midi", action="store_true", help="also write a MIDI file")
    r.add_argument("--no-stems", action="store_true", help="don't write vocal/instrumental audio")
    r.add_argument("--lookup", action="store_true", help="metadata and cover from MusicBrainz (network); default: the file name")
    r.add_argument("--progress", action="store_true", help="report long steps while they run (on in experiments)")
    r.add_argument("--lyrics", action="store_true", help="correct the transcription with LRCLIB lyrics")
    r.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    r.add_argument("--cache", help="persistent cache folder (default: inside the song folder, removed at the end)")
    r.add_argument("--keep-cache", action="store_true")
    r.add_argument("--fresh", action="append", default=[], metavar="STEP", help="recompute STEP, ignoring its cache")
    r.add_argument("--cookiefile", help="cookies.txt for YouTube")
    r.add_argument("--ffmpeg", default="", help="path to ffmpeg if it is not on PATH")
    r.add_argument("-q", "--quiet", action="store_true", help="console: warnings and errors only")
    r.add_argument("--debug", action="store_true", help="console: everything, live")

    sub.add_parser("stages", help="every stage, what it reads and writes, its parameters")
    s = sub.add_parser("show", help="effective values and where they come from")
    _pipeline_args(s)
    s.add_argument("--check", action="store_true", help="validate the step order and exit")
    s.add_argument("--where", metavar="STEP", help="every position where STEP could run")
    s.add_argument("--chart", action="store_true", help="the input is a chart (re-pitch)")
    e = sub.add_parser("estimate", help="expected runtime on this machine")
    e.add_argument("input")
    _pipeline_args(e)
    e.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    x = sub.add_parser("exp", help="run an experiment declared in experiments.yaml")
    x.add_argument("name", nargs="?")
    x.add_argument("--list", action="store_true")
    x.add_argument("--allow-protected", action="store_true", help="read a decision-only split (holdout, test): the final test only")
    x.add_argument("--configs", default="", help="comma-separated configurations to run (with the reference; default: all)")
    x.add_argument("--steps", action="store_true", help="measure every step's result against the chart too (checkpoints)")
    x.add_argument("--pick", action="append", default=[], metavar="SONG",
                   help="run on this train song (repeat for more; replaces the experiment's songs; never adoptable)")
    x.add_argument("--pick-file", metavar="FILE", help="--pick for every name in FILE (one per line; us songs --intake)")
    so = sub.add_parser("songs", help="the song labels: every song's set; new songs in the pool get labels")
    so.add_argument("--unburn", action="store_true", help="unburn every song (the objective changed: no decision holds)")
    so.add_argument("--pool", metavar="DIR", help="point the catalog at another song folder")
    so.add_argument("--audit", action="store_true", help="which reference charts cover their audio (from stored charts; "
                    "results/audit/); relabels nothing")
    so.add_argument("--label", nargs="+", metavar=("SET", "SONG"), help="SET \"Artist - Title\" ...: relabel by hand "
                    "(train, holdout, test, hard, exclude); a song may be given by a unique part of its name; do all "
                    "at once: subsets are drawn from what is left")
    so.add_argument("--refcheck", action="store_true", help="every chart (train, holdout, test, hard) against its own "
                    "audio: a pitch tracker on the mix, none of our pipeline, so protected songs can be checked; "
                    "results/refcheck/; changes nothing")
    so.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="--refcheck: where RMVPE runs")
    so.add_argument("--offsets", action="store_true", help="reference charts our notes sit far off as a whole in every "
                    "run: the #GAP shift that would align them (results/offsets/); changes nothing without --apply")
    so.add_argument("--apply", action="store_true", help="--offsets: move those #GAP lines (originals kept under "
                    "results/offsets/<time>/; their stored runs no longer count)")
    so.add_argument("--note", default=None, help="--label: why")
    so.add_argument("--intake", action="store_true", help="new and re-downloaded songs: labels, and the train songs to "
                    "measure before the audit (results/intake/latest.txt)")
    so.add_argument("--missing", action="store_true", help="song folders without audio (incomplete downloads): "
                    "their paths to results/intake/missing.txt; removes nothing")
    so.add_argument("--pick-file", metavar="FILE", help="--audit: only these songs (one per line), every row listed")
    so.add_argument("--plan", default=PLAN)
    t = sub.add_parser("tune", help="tune named groups of experiments.yaml (nothing by default)")
    t.add_argument("--groups", default="", help="comma-separated group names")
    t.add_argument("--trials", type=int, default=0, metavar="N",
                   help="at most N trials per group (a quick check that a group runs; never adoptable)")
    t.add_argument("--changed", action="store_true", help="groups whose stage code changed since the last tuning")
    t.add_argument("--with", dest="with_", nargs="+", default=[], metavar="OVERRIDE",
                   help="tune in the current configuration with these overrides (e.g. an engine swapped in)")
    t.add_argument("--list", action="store_true")
    for p in (x, t):
        p.add_argument("--no-promote", action="store_true",
                       help="build on the working best but write nothing to it (adoption decided by hand)")
        p.add_argument("--no-best", action="store_true",
                       help="build on the plain configuration, not the working best (results/best.yaml), and write nothing there")
        p.add_argument("--songs", type=int, default=0, metavar="N",
                       help="the same run on N songs (small, then medium, then the plan's size); below the plan's size never adoptable")
        p.add_argument("--plan", default=PLAN)
        p.add_argument("--config", help="another configuration than the plan's (e.g. a candidate)")
        p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    w = sub.add_parser("ui", help="the local workbench in the browser (runs, results, metrics)")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--open", action="store_true", help="open it in the browser")
    w.add_argument("--plan", default=PLAN)
    rs = sub.add_parser("rescore", help="an experiment's stored charts under other metric parameters")
    rs.add_argument("name")
    rs.add_argument("--variants", default="", help="comma-separated metric_variants (default: all)")
    rs.add_argument("--songs", type=int, default=0, metavar="N", help="the experiment's run on N songs (as us exp --songs N)")
    rs.add_argument("--plan", default=PLAN)
    rs.add_argument("--config", help="another configuration than the plan's (e.g. a candidate)")
    rs.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="the device the charts were made on (part of their key)")
    df = sub.add_parser("diff", help="an experiment's charts side by side, line by line, for reading (HTML and text)")
    df.add_argument("report", help="results/reports/<experiment>/<time>")
    df.add_argument("--labels", default="", help="comma-separated configurations (default: all, in the experiment's order)")
    df.add_argument("--changed", action="store_true", help="text: only the rows where the configurations differ")
    df.add_argument("--plan", default=PLAN)
    v = sub.add_parser("review", help="where the note score is lost, line by line, for a few train songs (HTML)")
    v.add_argument("--songs", default="", help="comma-separated train song names (default: 3 in different languages)")
    v.add_argument("--n", type=int, default=3, help="songs picked when --songs is not given")
    v.add_argument("--set", nargs="+", default=[], metavar="OVERRIDE", help="review another configuration")
    v.add_argument("--plan", default=PLAN)
    v.add_argument("--config", help="another configuration than the plan's (e.g. a candidate)")
    v.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    b = sub.add_parser("best", help="the working best (results/best.yaml): settings later runs build on")
    b.add_argument("action", nargs="?", default="list", choices=["list", "add", "drop"])
    b.add_argument("what", nargs="*", help="add: --exp NAME LABEL | --candidate PATH; drop: an entry's number or 'all'")
    b.add_argument("--exp", metavar="NAME", help="add: the configuration LABEL of this experiment")
    b.add_argument("--candidate", metavar="PATH", help="add: a tuning result's candidate.yaml (what it changed on the working best)")
    b.add_argument("--pick", metavar="GROUP", help="with --candidate: that group's pick (its best settings, also when the run "
                   "did not adopt them: --no-promote), as an experiment's {candidate: GROUP, pick: true} tested it")
    b.add_argument("--set", nargs="+", metavar="STEP.PARAM=VALUE", help="add: these overrides, a decision by hand (--note why)")
    b.add_argument("--note", default="")
    b.add_argument("--plan", default=PLAN)
    d = sub.add_parser("adopt", help="write a tuning candidate into config.yaml with a history entry")
    d.add_argument("candidate")
    d.add_argument("--note", default="")
    d.add_argument("--plan", default=PLAN)
    f = sub.add_parser("follow", help="show the running queue or background run until it ends (or the last run's end)")
    f.add_argument("--plan", default=PLAN)
    g = sub.add_parser("cache", help="clean the evaluation stage cache")
    g.add_argument("--older-than-hours", type=float, required=True)
    g.add_argument("--keep", nargs="*", default=["separation_"], help="folder name prefixes never touched")
    g.add_argument("--delete", action="store_true", help="actually delete (default: list only)")
    g.add_argument("--plan", default=PLAN)
    ar = sub.add_parser("archive", help="move report, tuning and run-log folders older than a day to results/archive")
    ar.add_argument("--before", required=True, metavar="YYYYMMDD", help="folders written before this day")
    ar.add_argument("--move", action="store_true", help="actually move (default: list only)")
    ar.add_argument("--plan", default=PLAN)
    tr = sub.add_parser("train", help="train a model from the measured train songs (stored with --steps)")
    tr.add_argument("model", choices=["pitch-context", "chart-confidence", "segmentation", "timing"])
    tr.add_argument("--tap", default="notes.game_pitch", help="timing: the step whose notes the tree corrects (the "
                    "step right before notes.timing_tree runs; default: right after GAME)")
    tr.add_argument("--depth", type=int, default=4, help="timing: tree depth")
    tr.add_argument("--leaf", type=int, default=200, help="timing: notes per leaf at least")
    tr.add_argument("--extract", action="store_true", help="segmentation: first run the audio steps on every train song "
                    "and keep its frames and labels (GPU; resumable)")
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--curve", action="store_true", help="segmentation: validation F1 on a quarter, half and all of the "
                    "train songs (same songs kept aside); timing: held-out start/end error on 1/8 .. all of the songs "
                    "(--repeats splits): does the model want more songs? Writes no model")
    tr.add_argument("--repeats", type=int, default=5, help="timing --curve: repeats with other songs kept aside")
    tr.add_argument("--cues", action="store_true", help="timing: also learn from cues around each note (beat grid, "
                    "pitch-track voicing and jumps, our syllables, mix and vocal onsets, phrase, song; needs the beats "
                    "step at run time)")
    tr.add_argument("--cue-set", default="all", help="timing --cues: which cue columns (a set of --screen-cues, "
                    "e.g. voicing or all-beats; default all)")
    tr.add_argument("--screen-cues", action="store_true", help="timing: held-out error with each cue group alone, "
                    "all, and all but each group, paired against none; writes no model")
    tr.add_argument("--clean", action="store_true", help="timing: learn only from note pairs without split or merged "
                    "notes (each overlaps no other note of the other side)")
    tr.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    tr.add_argument("--out", help="model file (default: ~/.cache/ultrasinger/models/<model>.npz; outside the repository)")
    tr.add_argument("--trees", type=int, default=300)
    tr.add_argument("--min-songs", type=int, default=30)
    tr.add_argument("--cross-fit", action="store_true", help="pitch-context, segmentation: also one model per fold "
                    "(evaluation.folds), each without that fold's songs: evaluation uses <model>.fold{fold}.<ext>")
    tr.add_argument("--plan", default=PLAN)
    u = sub.add_parser("setup", help="install an engine that runs outside this environment (rosvot)")
    u.add_argument("engine")
    u.add_argument("--force", action="store_true", help="reinstall from scratch")
    q = sub.add_parser("queue", help="several runs one after another, unattended (a YAML list; see queues/)")
    q.add_argument("file")
    q.add_argument("--dry-run", action="store_true", help="check and list the commands, run nothing")
    q.add_argument("--detach", action="store_true", help="in the background, safe from a closed terminal")
    q.add_argument("--plan", default=PLAN, help="the plan whose names the queue is checked against")
    c = sub.add_parser("check", help="tests, configuration, soak run")
    c.add_argument("--soak", type=int, default=0, metavar="N", help="also compute N songs fresh and watch memory")
    c.add_argument("--values", action="store_true", help="also run every declared search value once on an excerpt")
    c.add_argument("--plan", default=PLAN)
    c.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    for p in (x, t, c):
        p.add_argument("--detach", action="store_true",
                       help="run in the background, log to results/runs/; rerun the same command to resume")
    return ap


def _run_overrides(a, ids: set[str]) -> list[str]:
    extra = []
    if a.language:
        extra += [f"{s}.language={a.language}" for s in ("transcribe.whisper", "transcribe.qwen3", "words.align_text") if s in ids]
    if a.no_stems and "write.ultrastar" in ids:
        extra.append("write.ultrastar.stems=false")
    if a.lyrics and "lyrics.lrclib" not in ids:
        after = "words.place_untimed" if "words.place_untimed" in ids else "transcribe.whisper"
        extra += [f"+lyrics.lrclib@after={after}", "+words.correct_lyrics@after=lyrics.lrclib"]
    if a.midi and "write.midi" not in ids:
        extra.append("+write.midi")
    return extra + list(a.set)


def cmd_run(a) -> int:
    from modules import media_input
    from modules.ffmpeg_helper import is_ffmpeg_available
    from pipeline.core import load_preset
    from pipeline.run import preset_path, run_pipeline
    from version import APP_VERSION
    chart = a.input.lower().endswith(".txt")
    preset = "repitch" if chart and a.preset == "config" else a.preset
    ids = {st.id for st in load_preset(preset_path(preset)).stages}
    overrides = _run_overrides(a, ids)
    pipeline = load_preset(preset_path(preset), overrides)
    if a.progress:
        from pipeline import progress
        progress.enable()
    if not is_ffmpeg_available(a.ffmpeg):
        log.error("FFmpeg is not available: install it or pass --ffmpeg PATH")
        return 1
    dev = device(a.device)
    log.info(f"UltraSinger-ng {APP_VERSION} - {pipeline.name} on {dev}")
    root = a.output or os.path.join(os.getcwd() if a.input.startswith(("http://", "https://"))
                                    else os.path.dirname(os.path.abspath(a.input)), "output")
    song = media_input.prepare(a.input, root, lookup=a.lookup, cookiefile=a.cookiefile)
    problems = pipeline.validate({"audio.mix", "media"} | ({"chart"} if song.chart else set()))
    if problems:
        log.error("the configuration needs inputs this song does not provide:\n  " + "\n  ".join(problems))
        return 1
    cache = a.cache or os.path.join(song.song_dir, "cache")
    store = run_pipeline(song, preset, overrides, cache, dev, verbose=not a.quiet, debug=a.debug, fresh=tuple(a.fresh))
    if not a.cache and not a.keep_cache:
        shutil.rmtree(cache, ignore_errors=True)
    log.info(f"done: {store.get('file.txt')}")
    return 0


def _folds(plan: dict, out: str, cross_fit: bool) -> list[tuple[str, set | None]]:
    """(model file, songs left out): the full model, and with cross_fit one per fold without that fold's train
    songs (evaluation reads <model>.fold{fold}.<ext>: no evaluated song was seen in training)."""
    jobs = [(out, None)]
    if cross_fit:
        from evaluation.songs import fold_of, fold_path
        from evaluation.songs import songs as select
        k = int(plan["evaluation"].get("folds", 2))
        names = [s.name for s in select(plan, {"split": "train"})]
        jobs += [(fold_path(out, f), {n for n in names if fold_of(n, k) == f}) for f in range(k)]
    return jobs


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    a = parser().parse_args(argv)
    from pipeline import log as plog
    plog.setup(verbose=not getattr(a, "quiet", False), debug=getattr(a, "debug", False))
    import pipeline.stages  # noqa: F401
    from pipeline.core import describe, load_preset, resolve_preset
    from pipeline.run import preset_path

    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "setup":
        from evaluation import setup
        return setup.main(a.engine, a.force)
    if a.cmd == "stages":
        import yaml
        with open(preset_path("config"), encoding="utf-8") as f:
            titles = {k: (v or {}).get("title") for k, v in (yaml.safe_load(f).get("stages") or {}).items()}
        print(describe(resolve_preset(preset_path("config"))["params"], titles))
        return 0
    if a.cmd == "show":
        p = load_preset(preset_path(a.preset), a.set)
        initial = {"audio.mix", "media"} | ({"chart"} if a.chart else set())
        if a.where:
            print(p.describe_positions(a.where, initial))
            return 0
        if a.check:
            problems = p.validate(initial)
            print("\n".join([" -> ".join(st.id for st in p.stages)] + (problems or ["ok"])
                            + [f"note: {n}" for n in p.unused_outputs(initial)]))
            return 1 if problems else 0
        print(p.show_config())
        return 0
    if a.cmd == "estimate":
        from pipeline import runtimes
        secs = runtimes.audio_seconds(a.input)
        if not secs:
            log.error("can't read the input's duration (estimates need a local audio/video file)")
            return 1
        rows, total = runtimes.estimate(load_preset(preset_path(a.preset), a.set).stages, secs, device(a.device))
        for sid, est, n in rows:
            print(f"{sid:28s} {'?' if est is None else f'{est:7.1f}s'}  ({n} earlier runs)")
        print(f"{'total':28s} {total:7.1f}s  for {secs:.0f} s of audio")
        return 0

    from evaluation import jobs, plan as plan_mod
    plan = plan_mod.load(a.plan, getattr(a, "config", None))
    if a.cmd == "train" and not os.environ.get(jobs.TRAIN_LOG_ENV):     # a log in results/runs, as exp has
        with jobs.tee_log(plan["evaluation"]["results"], argv):
            return main(argv)
    if getattr(a, "trials", 0) and a.cmd == "tune":
        plan["tuning"]["max_trials"] = a.trials
    if getattr(a, "songs", 0) and a.cmd in ("exp", "tune", "rescore"):
        plan_mod.fewer_songs(plan, a.songs, getattr(a, "name", None))
    if a.cmd == "exp" and getattr(a, "pick_file", None):
        from evaluation.intake import read_names
        a.pick = list(a.pick or []) + read_names(a.pick_file)
        if not a.pick:
            raise SystemExit(f"{a.pick_file}: no songs (nothing to measure)")
    if getattr(a, "pick", None) and a.cmd == "exp":
        plan_mod.pick_songs(plan, a.pick, a.name)
    if a.cmd == "songs":
        from evaluation import labels
        if a.pool:
            print(f"pool: {labels.set_pool(plan, a.pool)}")
        if a.unburn:
            print(f"unburned {labels.unburn(plan)} songs")
        if a.label:
            if len(a.label) < 2:
                raise SystemExit('us songs --label SET "Artist - Title" ...')
            names = list(a.label[1:])
            try:
                labels.set_label(plan, names, a.label[0], a.note)
            except ValueError as e:
                raise SystemExit(f"us songs --label: {e}")
            print(f"labelled {a.label[0]}: {', '.join(names)}")
        if a.missing:
            from evaluation import intake
            path, folders = intake.missing(plan)
            print(f"{len(folders)} song folders without audio: {path}")
            return 0
        if a.intake:
            from evaluation import intake
            path, x = intake.run(plan)
            print(f"intake: {x['new_labels']} new labels; {len(x['measure'])} train songs to measure: {path}")
            for n in x["measure"]:
                print(f"  {n}")
            if x["protected"]:
                print(f"holdout/test, not measured (decisions only): {', '.join(x['protected'])}")
            check = os.path.join(os.path.dirname(path), "check.txt")
            print(f"next: us songs --refcheck --pick-file {check}   (every new chart against its audio, first)")
            if x["measure"]:
                print(f"      us exp intake --pick-file {path} --steps\n      us songs --audit --pick-file {path}")
            return 0
        if a.refcheck:
            from collections import Counter

            from evaluation import refcheck
            only = None
            if a.pick_file:
                from evaluation.intake import read_names
                only = read_names(a.pick_file)
            path, rows = refcheck.run(plan, device(a.device), only)
            n = Counter(r["verdict"].split(":")[0] for r in rows)
            print(f"refcheck: {len(rows)} songs ({', '.join(f'{k} {v}' for k, v in n.most_common())}); written: {path}")
            for r in rows:
                if r["verdict"] != "ok":
                    off = "" if r.get("offset_s") is None else f" offset {r['offset_s']:+.2f} s"
                    print(f"  {r['song'][:50]:50s} {r['split']:8s} {r['verdict'][:40]:40s} fit here "
                          f"{r.get('fit_here') if r.get('fit_here') is not None else '–'}, best {r.get('fit')}{off}")
            return 0
        if a.offsets:
            from evaluation import offsets
            path, rows = offsets.run(plan, apply=a.apply)
            moved = [r for r in rows if r["move"]]
            print(f"offsets: {len(rows)} songs, {len(moved)} {'moved' if a.apply else 'to move'}; written: {path}")
            for r in rows:
                if r["why"] != "small":
                    print(f"{'>' if r['move'] else ' '} {r['song'][:50]:50s} {r['split']:8s} {r['offset_ms']:+6.0f} ms "
                          f"(from {r['source']}, spread {r['spread_ms']:.0f}, {r['runs']} runs)"
                          + ("" if r["move"] else f"  not moved: {r['why']}"))
            if moved and not a.apply:
                print("move them: us songs --offsets --apply")
            return 0
        if a.apply:
            raise SystemExit("--apply goes with --offsets")
        if a.audit:
            from evaluation import audit
            only = None
            if a.pick_file:
                from evaluation.intake import read_names
                only = read_names(a.pick_file)
            path, rows = audit.run(plan, only)
            flagged = [r for r in rows if r["flag"]]
            print(f"audit: {len(rows)} songs, {len(flagged)} flagged; written: {path}")
            for r in (rows if only is not None else flagged)[:60]:
                fit = f"{r['ref_fit']:.2f}" if r["ref_fit"] is not None else " –  "
                mark = "!" if r["flag"] else " "
                print(f"{mark} {r['song'][:50]:50s} {r['split']:8s} fit {fit}  outside {r['ours_outside']:.2f}  "
                      f"missed {r['chart_missed']:.2f} (longest {r['longest_missed']:.0f} s)")
                if r["diagnosis"]:
                    print(f"      -> {r['diagnosis']}")
            return 0
        t = labels.table(plan)
        print(f"pool {t['pool']}\nlabels {t['labels']}")
        for k, n in t["counts"].items():
            print(f"  {k:8s} {n:4d}")
        gone = sum(1 for r in t["songs"] if not r["present"])
        print(f"  burned {t['burned']}" + (f", {gone} labelled songs not in the pool" if gone else "")
              + (f", {len(t['missing_audio'])} song folders without audio" if t["missing_audio"] else ""))
        for name, why in t["unfit"]:
            print(f"  not a reference: {name} ({why})")
        return 0
    if a.cmd == "follow":
        return jobs.follow(plan["evaluation"]["results"])
    if a.cmd == "train" and a.model == "segmentation":
        from evaluation import segmentation_train as st
        if a.extract:
            print(f"extracted {st.extract(plan, device=device(a.device))} train songs")
        from evaluation.songs import songs as select
        only = {x.name for x in select(plan, {"split": "train"})}       # relabelled songs teach nothing
        if a.curve:
            print("| train songs | kept aside | validation F1 |\n|---|---|---|")
            for r in st.curve(only, epochs=a.epochs):
                print(f"| {r['train_songs']} | {r['val_songs']} | {r['val_f1']:.3f} |")
            return 0
        out = a.out or st.DEFAULT_MODEL
        for path, ex in _folds(plan, out, a.cross_fit):
            r = st.train(out=path, epochs=a.epochs, min_songs=a.min_songs, exclude=ex, only=only)
            print(f"segmentation model: {r['model']} ({r['train_songs']} train songs, {r['val_songs']} kept aside)")
            print(f"validation F1 of the decoded notes against the charts: {r['val_f1']:.3f} (decoding {r['decode']})")
        return 0
    if a.cmd == "queue":
        from evaluation import queue
        if a.detach and not a.dry_run:
            queue.run(a.file, plan["evaluation"]["results"], dry=True, plan=plan)     # check before leaving
            return queue.detach(a.file, plan["evaluation"]["results"])
        return queue.run(a.file, plan["evaluation"]["results"], dry=a.dry_run, plan=plan)
    if a.cmd == "train" and a.model == "chart-confidence":
        from evaluation import confidence_train as ctr
        r = ctr.train(plan, a.out or ctr.DEFAULT_MODEL, min_songs=a.min_songs)
        print(f"chart confidence: {r['model']} ({r['charts']} charts of {r['songs']} train songs, {r['lines']} lines)")
        print(f"cross validation by song: note score off by {r['song_mae']:.3f} on average; worst fifth found with "
              f"AUC {r['song_auc_worst_fifth']:.2f}; bad lines (F1 < 0.5, {100 * r['bad_line_share']:.0f} %) found with "
              f"AUC {r['line_auc_bad']:.2f}; {100 * r['doubtful_share']:.0f} % of lines doubtful, "
              f"{100 * r['doubtful_precision']:.0f} % of them bad, {100 * r['doubtful_recall']:.0f} % of bad lines caught")
        print(f"lights: red up to {r['red_at_most']:.3f}, yellow up to {r['yellow_at_most']:.3f}")
        return 0
    if a.cmd == "train" and a.model == "timing":
        from evaluation import timing_train as ttr
        from evaluation.songs import songs as select
        only = {x.name for x in select(plan, {"split": "train"})}
        if a.screen_cues:
            print(f"cue columns for the timing tree after {a.tap}: held-out median |error| in ms, mean over "
                  f"{a.repeats} repeats (sd); diff: paired change to the tree without cue columns (negative = better)")
            print("| cue columns | n | start | start diff | end | end diff |\n|---|---|---|---|---|---|")
            for r in ttr.screen(plan, a.tap, repeats=a.repeats, depth=a.depth, leaf=a.leaf, trees=a.trees, only=only,
                                clean=a.clean):
                print(f"| {r['set']} | {r['columns']} | {r['start_ms']:.1f} ({r['start_sd']:.1f}) | "
                      f"{r.get('start_diff', 0):+.2f} ({r.get('start_diff_sd', 0):.2f}) | {r['end_ms']:.1f} "
                      f"({r['end_sd']:.1f}) | {r.get('end_diff', 0):+.2f} ({r.get('end_diff_sd', 0):.2f}) |")
            return 0
        if a.curve:
            print(f"learning curve of the timing tree after {a.tap}: held-out median |error| in ms, mean over "
                  f"{a.repeats} repeats (sd); step: paired change to the next smaller share")
            print("| share | train songs | notes | start | start step | end | end step |\n|---|---|---|---|---|---|---|")
            rows = ttr.curve(plan, a.tap, repeats=a.repeats, depth=a.depth, leaf=a.leaf, trees=a.trees, only=only,
                             clean=a.clean, cues=a.cues)
            for r in rows:
                st_ = f"{r['start_step']:+.1f} ({r['start_step_sd']:.1f})" if "start_step" in r else ""
                en_ = f"{r['end_step']:+.1f} ({r['end_step_sd']:.1f})" if "end_step" in r else ""
                print(f"| {r['share']:g} | {r['songs']} | {r['notes']} | {r['start_ms']:.1f} ({r['start_sd']:.1f}) | "
                      f"{st_} | {r['end_ms']:.1f} ({r['end_sd']:.1f}) | {en_} |")
            r = rows[-1]
            print(f"uncorrected on the held-out songs: start {r['start_before_ms']:.1f} ms, end {r['end_before_ms']:.1f} ms "
                  f"({r['held']} songs kept aside per repeat)")
            return 0
        default = ttr.DEFAULT_MODEL.replace(".npz", f".{a.tap.split('.')[-1]}.npz")
        for path, ex in _folds(plan, os.path.expanduser(a.out) if a.out else default, a.cross_fit):
            r = ttr.train(plan, a.tap, path, depth=a.depth, leaf=a.leaf, trees=a.trees, min_songs=a.min_songs,
                          exclude=ex, only=only, clean=a.clean, cues=a.cues, cue_set=a.cue_set)
            print(f"timing tree after {r['tap']}: {r['model']} ({r['songs']} train songs, {r['notes']} notes)")
            for k, v in r["validation"].items():
                print(f"  {k:5s} on {r['validation_songs']} held-out songs: median |error| {v['before_ms']:.0f} -> "
                      f"{v['after_ms']:.0f} ms, median bias {v['bias_before_ms']:+.0f} -> {v['bias_after_ms']:+.0f} ms")
        return 0
    if a.cmd == "train":
        from evaluation import pitch_context_train as pct
        for path, ex in _folds(plan, a.out or pct.DEFAULT_MODEL, a.cross_fit):
            r = pct.train(plan, path, trees=a.trees, min_songs=a.min_songs, exclude=ex)
            print(f"pitch context model: {r['model']} ({r['songs']} train songs)")
            print(f"checked on {r['validation_songs']} of them, fitted on the rest (share of note time):")
            for strength, v in r["validation"].items():
                print(f"  {'unchanged' if strength == 'off' else strength:10s} exact {100 * v['exact']:5.1f} %   "
                      f"within one semitone {100 * v['within_one']:5.1f} %   notes moved {100 * v['moved']:4.1f} %")
        return 0
    listing = getattr(a, "list", False) or (a.cmd == "exp" and not a.name)
    long_run = a.cmd in ("exp", "tune") and not listing or (a.cmd == "check" and (a.soak or a.values))
    if getattr(a, "detach", False) and not listing:
        return jobs.detach(plan["evaluation"]["results"], argv)
    if long_run:
        return _long_run(a, plan, argv)
    return _evaluation(a, plan)


def _long_run(a, plan, argv) -> int:
    """One run at a time; a log file in results/runs/; progress bars in a terminal (or, in the
    background, a status file that `us follow` draws)."""
    import logging

    from evaluation import jobs
    from pipeline import bars
    from pipeline import log as plog
    results = plan["evaluation"]["results"]
    detached = bool(os.environ.get(jobs.RUN_LOG_ENV))       # started by --detach: the output is the log
    log_path = os.environ.get(jobs.RUN_LOG_ENV) or jobs.new_log(results, argv)
    os.environ[jobs.RUN_LOG_ENV] = log_path
    live = not detached and not getattr(a, "debug", False) and plog._state["console"].isatty()
    import signal

    def stopped(*_):                  # us ui "stop": end like Ctrl-C (running songs finish, the store is saved)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stopped)
    if live:
        plog.console(f"log: {log_path}")
    try:
        with jobs.lock(results, argv), plog.long_run(log_path, live, own_file=not detached), \
                bars.session(bars.status_path(log_path), plog._state["console"] if live else None):
            try:
                rc = _evaluation(a, plan)
            except KeyboardInterrupt:
                logging.getLogger("ultrasinger").warning(f"us {' '.join(argv)} stopped: rerun the same command to resume")
                rc = 130
            except Exception:  # noqa: BLE001  (into the log, with its traceback; the screen gets one line)
                logging.getLogger("ultrasinger").exception(f"us {' '.join(argv)} failed")
                rc = 1
    finally:
        from pipeline import workers
        workers.shutdown()                       # every worker of this run stops with it
        if not detached:
            os.environ.pop(jobs.RUN_LOG_ENV, None)
    if live:
        plog.console(f"log: {log_path}")
    return rc


def _evaluation(a, plan) -> int:
    if a.cmd == "exp":
        if a.list or not a.name:
            for n, spec in plan["experiments"].items():
                print(f"{n:16s} songs {spec['songs']}, reports {spec['report']}")
            return 0
        from evaluation import experiments
        only = [x.strip() for x in a.configs.split(",") if x.strip()] or None
        experiments.run(plan, a.name, device(a.device), a.allow_protected, only=only, steps=a.steps,
                        use_best=not a.no_best, promote=not a.no_promote)
    elif a.cmd == "tune":
        from evaluation import tuning
        if a.list:
            changed = set(tuning.changed_groups(plan))
            for g in plan["tuning"]["groups"]:
                need = f"  (with {' '.join(g['with'])})" if g.get("with") else ""
                print(f"{'*' if g['name'] in changed else ' '} {g['name']:28s} {g['params']}{need}")
            print("(* code changed since the last tuning in config history)")
            return 0
        names = [n.strip() for n in a.groups.split(",") if n.strip()]
        if a.changed:
            groups = {g["name"]: g for g in plan["tuning"]["groups"]}
            names += [n for n in tuning.changed_groups(plan) if n not in names
                      and set(groups[n].get("with") or []) <= set(a.with_)]
        tuning.Tuner(plan, device(a.device), with_=a.with_, use_best=not a.no_best,
                     promote=not a.no_promote).run(names)
    elif a.cmd == "best":
        from evaluation import best
        if a.action == "add" and a.set:
            from pipeline.core import load_preset
            load_preset(plan["config"], best.overrides(plan) + a.set)      # a typo fails here, not in the night run
            e = best.add(plan, "by hand", list(a.set), {"note": a.note})
            print(f"added {e['overrides']}")
        elif a.action == "add" and a.candidate:
            e = best.add_candidate(plan, a.candidate, a.note, pick=a.pick)
            print(f"added {e['overrides']}" if e else "nothing new: the candidate is the working best already"
                  + ("" if a.pick else " (a --no-promote run adopts nothing: add its pick with --pick GROUP)"))
        elif a.action == "add":
            from evaluation import experiments
            if not a.exp or len(a.what) != 1:
                raise SystemExit("us best add --exp NAME LABEL | --candidate PATH | --set STEP.PARAM=VALUE ...")
            spec = plan["experiments"].get(a.exp) or {}
            labels = experiments.configs(plan, spec) if spec else {}
            if a.what[0] not in labels:
                raise SystemExit(f"experiment {a.exp!r}: no configuration {a.what[0]!r} (has {sorted(labels)})")
            e = best.add(plan, f"exp {a.exp} {a.what[0]} (by hand)", labels[a.what[0]], {"note": a.note})
            print(f"added {e['overrides']}")
        elif a.action == "drop":
            if len(a.what) != 1:
                raise SystemExit("us best drop N | all")
            for e in best.drop(plan, a.what[0]):
                print(f"dropped {e['source']}: {e['overrides']}")
        print(best.table(plan))
    elif a.cmd == "adopt":
        from evaluation import tuning
        for ov in tuning.adopt(plan, a.candidate, a.note):
            print(f"adopted {ov}")
        print(f"history entry added to {plan['config_path']}")
    elif a.cmd == "cache":
        from pipeline.cache_gc import clean
        n, gb = clean(os.path.join(plan["evaluation"]["work"], "cache"), a.older_than_hours, tuple(a.keep), a.delete)
        print(f"{n} files, {gb:.2f} GB older than {a.older_than_hours:g} h" + ("" if a.delete else " (dry run: --delete)"))
    elif a.cmd == "archive":
        from evaluation import archive
        paths = archive.run(plan["evaluation"]["results"], a.before, a.move)
        for p in paths:
            print(f"  {os.path.relpath(p, plan['evaluation']['results'])}")
        print(f"{len(paths)} folders/files before {a.before}" + (" moved to results/archive" if a.move else " (list only: --move)"))
    elif a.cmd == "check":
        from evaluation import checks
        return checks.run(plan, a.soak, device(a.device), a.values)
    elif a.cmd == "ui":
        from ui.server import serve
        httpd = serve(plan, a.port, a.open)
        print(f"workbench: http://127.0.0.1:{httpd.server_port}/  (Ctrl-C ends it; runs it started keep going)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
    elif a.cmd == "rescore":
        from evaluation import rescore
        names = [x.strip() for x in a.variants.split(",") if x.strip()] or None
        rescore.run(plan, a.name, device(a.device), names)
    elif a.cmd == "diff":
        from evaluation import chart_diff
        h, t = chart_diff.run(plan, a.report, [x.strip() for x in a.labels.split(",") if x.strip()] or None, a.changed)
        print(f"written: {h}\n         {t}")
    elif a.cmd == "review":
        from evaluation import review
        from pipeline import workers
        names = [x.strip() for x in a.songs.split(",") if x.strip()]
        try:
            review.run(plan, device(a.device), names, a.n, a.set)
        finally:
            workers.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
