"""Training the learned note segmentation (`us train segmentation`; modules.Segmentation, segment.learned).

Ported from MrDix's training tool (tools/train_segmentation.py, MIT), on our pipeline: for every train song
(never holdout or test) the audio steps of the current configuration run (separation, preparation, pitch;
cached like any experiment), the vocal's frames are analysed and the hand-made chart, laid onto the vocal
at its best offset, gives the labels (per 16 ms: none / pitched / freestyle, and note starts). A chart
that fits its vocal worse than min_ref_fit teaches nothing and is left out. The network then trains on
10 s windows; a seeded share of the songs is kept aside to pick the best epoch and the decoding
thresholds (by the F1 of the decoded notes against the chart: pitch within one semitone on a 10 ms grid,
both directions). Examples and model stay outside the repository.
"""

from __future__ import annotations

import itertools
import logging
import os
import random
import statistics
import time

import numpy as np

log = logging.getLogger("ultrasinger.segmentation_train")
DEFAULT_DATA = os.path.join(os.path.expanduser("~"), ".cache", "ultrasinger", "segmentation")
DEFAULT_MODEL = os.path.join(os.path.expanduser("~"), ".cache", "ultrasinger", "models", "segmentation.pt")
CHUNK_FRAMES = 625      # 10 s training windows
DECODE_GRID = {"onset_thr": [0.3, 0.4, 0.5, 0.6], "act_thr": [0.4, 0.5, 0.6], "min_note_frames": [3, 4, 6],
               "min_gap_frames": [0, 1, 2]}
AUDIO_FAMILIES = ("separate", "prepare", "pitch")


def _audio_pipeline(engine, song):
    """The configuration's pipeline with only its audio steps (separation, preparation, pitch)."""
    from pipeline.core import load_preset
    full = engine.pipeline(song, [])
    drop = [f"-{st.id}" for st in full.stages if st.name.split(".", 1)[0] not in AUDIO_FAMILIES]
    ov = list(engine.plan["evaluation"]["overrides"]) + drop
    return load_preset(engine.cfg, ov)


def _song_mtime(s) -> float:
    from evaluation.intake import _mtime
    return _mtime(s)


def extract(plan: dict, data_dir: str = DEFAULT_DATA, device: str = "cuda", limit: int = 0) -> int:
    """One example per train song (resumable: songs already extracted for this chart are skipped)."""
    from evaluation.engine import Engine
    from evaluation.metrics.steps import ULTRASTAR_C4_MIDI, reference_fit
    from evaluation.songs import slug, songs as select
    from modules.Segmentation.features import analyse
    from pipeline.core import Context
    from pipeline.run import media_from_filename
    os.makedirs(data_dir, exist_ok=True)
    engine = Engine(plan, device)
    done = 0
    for s in select(plan, {"split": "train"})[: limit or None]:
        path = os.path.join(data_dir, f"{slug(s.name)}-{s.gt_sha()}.npz")
        if os.path.isfile(path) and os.path.getmtime(path) >= _song_mtime(s):
            continue                    # extracted after the song's files last changed (a re-download extracts again)
        gt = engine.gt(s)
        if not gt.audio_path():
            continue
        p = _audio_pipeline(engine, s)
        ctx = Context(cache_dir=os.path.join(engine.work, "cache", slug(s.name)), output_dir=os.path.join(data_dir, "tmp"),
                      device=device, basename=f"{gt.artist} - {gt.title}", verbose=False, extra={"strict": True})
        store = {"audio.mix": os.path.abspath(gt.audio_path()), "media": media_from_filename(gt.audio_path(), gt.artist, gt.title)}
        try:
            res = p.run(ctx, store)
        except Exception as e:  # noqa: BLE001  (one song never stops the others)
            log.warning(f"{s.name}: audio steps failed: {e!r}")
            continue
        vocals = res.get("audio.lead") or res.get("audio.vocals")
        pitch = res["pitch"]
        a = analyse(vocals, pitch.times, pitch.frequencies, pitch.confidence)
        f, c = np.asarray(pitch.frequencies, float), np.asarray(pitch.confidence, float)
        t = np.asarray(pitch.times, float)
        voiced = (f > 0) & (c >= 0.5)
        midi = np.where(f > 0, 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440.0), np.nan)
        fit, offset = reference_fit(gt, t, midi, voiced)
        notes = np.array([[n.start * 1000 + offset, n.end * 1000 + offset, n.pitch + ULTRASTAR_C4_MIDI, 0 if n.pitched else 2]
                          for n in gt.notes], float).reshape(-1, 4)
        np.savez_compressed(path, f0_t=a.f0_t, f0_hz=a.f0_hz, f0_conf=a.f0_conf, logmel=a.logmel, rms=a.rms,
                            duration=a.duration, notes=notes, ref_fit=fit if fit == fit else 0.0, song=s.name)
        done += 1
        log.info(f"{s.name}: extracted (chart fit {fit:.2f} at {offset:+.0f} ms)")
    return done


def _load(path):
    from modules.Segmentation.features import VocalAnalysis
    with np.load(path, allow_pickle=False) as d:
        a = VocalAnalysis(d["f0_t"], d["f0_hz"], d["f0_conf"], d["logmel"], d["rms"], float(d["duration"]))
        return str(d["song"]), a, d["notes"], float(d["ref_fit"])


def frame_labels(notes: np.ndarray, n_frames: int):
    """Per frame: class (0 none / 1 pitched / 2 freestyle-rap) and onset target (+-1 frame soft)."""
    from modules.Segmentation.features import FRAME_S
    cls = np.zeros(n_frames, np.int64)
    onset = np.zeros(n_frames, np.float32)
    for s, e, _m, kind in notes:
        a, b = max(int(round(s / 1000 / FRAME_S)), 0), min(int(round(e / 1000 / FRAME_S)), n_frames)
        if b <= a:
            continue
        if int(kind) == 2:
            cls[a:b] = 2
        else:
            cls[a:b] = 1
            onset[a] = 1.0
    soft = onset.copy()
    soft[1:] = np.maximum(soft[1:], 0.5 * onset[:-1])
    soft[:-1] = np.maximum(soft[:-1], 0.5 * onset[1:])
    return cls, soft


def notes_f1(notes, ref: np.ndarray) -> float:
    """F1 of decoded notes against the chart's pitched notes: 10 ms grid, pitch within one semitone."""
    end = max([float(ref[:, 1].max()) / 1000 if len(ref) else 0.0] + [n.end for n in notes]) + 1
    t = np.arange(0, end, 0.01)
    g, r = np.full(t.size, np.nan), np.full(t.size, np.nan)
    for n in notes:
        if not n.freestyle:
            g[int(n.start / 0.01): int(n.end / 0.01)] = n.midi
    for s, e, m, kind in ref:
        if int(kind) != 2:
            r[int(s / 10): int(e / 10)] = m
    gp, rp = ~np.isnan(g), ~np.isnan(r)
    hit = gp & rp
    agree = np.zeros(t.size, bool)
    agree[hit] = np.abs((g[hit] - r[hit] + 6) % 12 - 6) <= 1
    rec, prec = agree.sum() / max(rp.sum(), 1), agree.sum() / max(gp.sum(), 1)
    return float(2 * rec * prec / (rec + prec)) if rec + prec else 0.0


def train(data_dir: str = DEFAULT_DATA, out: str = DEFAULT_MODEL, epochs: int = 30, steps: int = 200, batch: int = 16,
          seed: int = 0, val_fraction: float = 0.15, min_ref_fit: float = 0.5, min_songs: int = 20, exclude=None,
          only=None, fraction: float = 1.0) -> dict:
    """only: the songs that may teach (the current train songs; extracted songs relabelled since are left out).
    fraction: a seeded share of the training songs (the validation songs stay the same): a learning curve."""
    import torch
    import torch.nn.functional as F

    from modules.Segmentation.decode import decode_notes
    from modules.Segmentation.features import model_input
    from modules.Segmentation.model import DEFAULT_DECODE, SegNet, predict, save_model
    items = []
    for name in sorted(os.listdir(data_dir)) if os.path.isdir(data_dir) else []:
        if name.endswith(".npz"):
            song, a, notes, fit = _load(os.path.join(data_dir, name))
            if fit >= min_ref_fit and len(notes) and song not in (exclude or ()) and (only is None or song in only):
                x = model_input(a)
                cls, onset = frame_labels(notes, len(x))
                items.append((song, x, cls, onset, a, notes))
    if len(items) < min_songs:
        raise SystemExit(f"segmentation: {len(items)} usable train songs in {data_dir}, {min_songs} needed "
                         "(us train segmentation --extract first)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = sorted(i[0] for i in items)
    val_ids = set(random.Random(seed).sample(ids, max(1, round(len(ids) * val_fraction))))
    tr, val = [i for i in items if i[0] not in val_ids], [i for i in items if i[0] in val_ids]
    if fraction < 1.0:
        tr = random.Random(seed + 1).sample(tr, max(1, round(len(tr) * fraction)))
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = SegNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=epochs * steps)
    cw, pw = torch.tensor([1.0, 1.0, 2.0], device=device), torch.tensor(8.0, device=device)

    def batch_of():
        xs, cs, os_ = [], [], []
        for _ in range(batch):
            _, x, c, o, _, _ = tr[rng.randrange(len(tr))]
            a = rng.randrange(0, len(x) - CHUNK_FRAMES) if len(x) > CHUNK_FRAMES else 0
            x, c, o = x[a:a + CHUNK_FRAMES], c[a:a + CHUNK_FRAMES], o[a:a + CHUNK_FRAMES]
            pad = CHUNK_FRAMES - len(x)
            xs.append(np.pad(x, ((0, pad), (0, 0))))
            cs.append(np.pad(c, (0, pad)))
            os_.append(np.pad(o, (0, pad)))
        return (torch.from_numpy(np.stack(v)).to(device) for v in (xs, cs, os_))

    def score(decode, cache=None):
        out = []
        for k, (_, x, _, _, a, notes) in enumerate(val):
            probs, on = cache[k] if cache else predict(model, x, device)
            out.append(notes_f1(decode_notes(probs, on, a, **decode), notes))
        return statistics.median(out) if out else 0.0

    best, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        model.train()
        t0, total = time.time(), 0.0
        for _ in range(steps):
            x, c, o = batch_of()
            logits, onset_logits = model(x)
            loss = (F.cross_entropy(logits.reshape(-1, 3), c.reshape(-1), weight=cw)
                    + 3.0 * F.binary_cross_entropy_with_logits(onset_logits, o, pos_weight=pw))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        f1 = score(DEFAULT_DECODE)
        history.append((epoch + 1, total / steps, f1))
        log.info(f"epoch {epoch + 1}/{epochs}: loss {total / steps:.3f}, validation F1 {f1:.3f} ({time.time() - t0:.0f} s)")
        if f1 > best:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    cache = [predict(model, x, device) for _, x, _, _, _, _ in val]
    tuned, tuned_f1 = DEFAULT_DECODE, best
    for vals in itertools.product(*DECODE_GRID.values()):
        cfg = dict(zip(DECODE_GRID, vals))
        f1 = score(cfg, cache)
        if f1 > tuned_f1:
            tuned, tuned_f1 = cfg, f1
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save_model(out, model.cpu(), tuned, {"train_songs": len(tr), "val_songs": len(val), "val_f1": tuned_f1})
    return {"model": out, "train_songs": len(tr), "val_songs": len(val), "val_f1": tuned_f1, "decode": tuned,
            "history": history}


def curve(only: set, fractions=(0.25, 0.5, 1.0), epochs: int = 30, out_dir: str | None = None) -> list[dict]:
    """Validation F1 of models trained on growing shares of the train songs, the same songs kept aside:
    still rising at the full share -> more songs would help."""
    import tempfile
    rows = []
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        for f in fractions:
            r = train(out=os.path.join(tmp, f"curve-{f}.pt"), epochs=epochs, only=only, fraction=f)
            rows.append({"fraction": f, "train_songs": r["train_songs"], "val_songs": r["val_songs"], "val_f1": r["val_f1"]})
            log.info(f"learning curve: {r['train_songs']} songs -> validation F1 {r['val_f1']:.3f}")
    return rows
