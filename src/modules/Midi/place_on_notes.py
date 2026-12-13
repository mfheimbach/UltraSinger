"""Words onto the notes GAME hears (segment.onto_notes).

The word timing (whisperX's wav2vec2 alignment) is shaky on singing, and segment.game only looks for
notes inside each syllable's own window: a word placed 0.5 s late drags its notes along or finds none.
Here GAME runs first without the syllable windows ("free": known boundaries only at long pauses), and
the syllables are then placed onto its notes in order, by dynamic programming: each syllable takes one
or more neighbouring notes (or none), notes nobody takes are left out, and moving a syllable away from
where the word timing put it costs. The syllables keep their text; only their times change.
"""

import copy
import logging

import librosa
import numpy as np

log = logging.getLogger("ultrasinger.place_on_notes")


def _regions(c0: float, c1: float, gaps: list[tuple[float, float]]) -> list[float]:
    """Known region durations for a chunk: cut at the middle of each long pause (at least one cut: the
    middle of the longest pause, or of the chunk, since GAME needs a known boundary)."""
    cuts = sorted((a + b) / 2 for a, b in gaps if c0 < (a + b) / 2 < c1)
    if not cuts:
        cuts = [(c0 + c1) / 2]
    edges = [c0, *cuts, c1]
    return [b - a for a, b in zip(edges, edges[1:]) if b - a > 0]


def free_notes(audio_path: str, syllables, language: str, model_dir: str, device: str, boundary_threshold: float,
               steps: int, chunk_seconds: float, seed: int, radius: int, presence_threshold: float,
               gpu_max_chunk_seconds: float, pause: float) -> list[tuple[float, float, float]]:
    """GAME's notes (start, end, midi) over the whole audio, known boundaries only in the pauses of at
    least `pause` seconds between the syllables (chunks cut there too)."""
    from modules.Midi.game_segmenter import GameModel, _chunks
    model, cpu_model = GameModel(model_dir, device, seed), None
    y, _ = librosa.load(audio_path, sr=model.sr, mono=True)
    total = len(y) / model.sr
    lang = model.language_id(language)
    syl = sorted((s for s in syllables if s.end > s.start), key=lambda s: s.start)
    gaps = [(a.end, b.start) for a, b in zip(syl, syl[1:]) if b.start - a.end >= pause]
    out = []
    for c0, c1, _chunk in _chunks(syl, total, chunk_seconds):
        wave = y[int(c0 * model.sr): int(c1 * model.sr)]
        if len(wave) < model.sr * 0.2:
            continue
        on_cpu = device == "cuda" and c1 - c0 > gpu_max_chunk_seconds
        if on_cpu and cpu_model is None:
            cpu_model = GameModel(model_dir, "cpu", seed)
        durs, presence, scores = (cpu_model if on_cpu else model).run(
            wave, _regions(c0, c1, gaps), lang, boundary_threshold, radius, steps, presence_threshold)
        t = c0
        for d, p, sc in zip(durs, presence, scores):
            # GAME's frames can run a few ms past the chunk: notes stay inside it (no overlap, in order)
            a, b = t, min(t + float(d), c1)
            if p and b > a:
                out.append((a, b, float(sc)))
            t += float(d)
    return out


def free_notes_remembered(memo_dir: str | None, audio_path: str, syllables, language: str, model_dir: str,
                          device: str, *args) -> tuple[list[tuple[float, float, float]], bool]:
    """free_notes, remembered on disk for the whole song: a tuning that changes only the placement
    (max_shift, skip_note, no_note, split, min_slot) then reuses GAME's notes instead of running GAME again.
    Only whole calls are remembered, never single chunks: GAME's seeded noise keeps its state in the
    session across a song's chunks, so a chunk's notes depend on the chunks before it.
    The key: the audio file (path, size, modification time), the syllable times, every GAME setting, the
    device and the code and model config that make the notes. Returns (notes, from the memo?)."""
    import hashlib
    import inspect
    import json
    import os

    from modules.Midi import game_segmenter
    if not memo_dir:
        return free_notes(audio_path, syllables, language, model_dir, device, *args), False
    st = os.stat(audio_path)
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        config = f.read()
    syl = sorted(((float(x.start), float(x.end)) for x in syllables if x.end > x.start))
    code = "".join(inspect.getsource(o) for o in (free_notes, _regions, game_segmenter._chunks, game_segmenter.GameModel))
    key = hashlib.sha256(json.dumps([os.path.abspath(audio_path), st.st_size, st.st_mtime_ns, syl, language,
                                     os.path.abspath(model_dir), config, device, list(args), code]).encode()).hexdigest()[:32]
    path = os.path.join(memo_dir, f"{key}.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return [tuple(n) for n in json.load(f)], True
    notes = free_notes(audio_path, syllables, language, model_dir, device, *args)
    os.makedirs(memo_dir, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(notes, f)
    os.replace(tmp, path)
    return notes, False


def place(syllables, notes, max_shift: float, skip_note: float, no_note: float, split: float,
          max_notes: int, join_gap: float = 0.15, passes: int = 2, lag_window: int = 9,
          min_slot: float = 0.0) -> tuple[list, dict]:
    """place_once, then again with every syllable first moved by the local lag the previous pass found
    (the median move of the lag_window syllables around it): the word timing tends to be off by the same
    amount for a stretch, which one syllable alone cannot tell. A syllable without a note keeps its
    times moved by that lag. Counts as place_once, moved_s against the original times."""
    syl = list(syllables)
    out, c = place_once(syl, notes, max_shift, skip_note, no_note, split, max_notes, join_gap, min_slot)
    for _ in range(passes - 1):
        moved = [(k, o.start - s.start) for k, (o, s) in enumerate(zip(out, syl)) if c["took"][k]]
        if not moved:
            break
        ks, d = np.array([k for k, _ in moved]), np.array([x for _, x in moved])
        half = lag_window // 2
        lag = [float(np.median(d[(ks >= k - half) & (ks <= k + half)])) if ((ks >= k - half) & (ks <= k + half)).any()
               else float(np.interp(k, ks, d)) for k in range(len(syl))]
        guess = []
        for s, x in zip(syl, lag):
            g = copy.deepcopy(s)
            g.start, g.end = max(0.0, s.start + x), max(0.0, s.end + x)
            guess.append(g)
        out, c = place_once(guess, notes, max_shift, skip_note, no_note, split, max_notes, join_gap, min_slot)
        c["moved_s"] = float(np.median([abs(o.start - s.start) for o, s, t in zip(out, syl, c["took"]) if t])) \
            if any(c["took"]) else 0.0
    c.pop("took")
    return out, c                       # c["blocks"]: per syllable (first, last) note it took, or None;
                                        # c["status"]: note | room (given its own) | squeezed | kept (no note)


def place_once(syllables, notes, max_shift: float, skip_note: float, no_note: float, split: float,
               max_notes: int, join_gap: float, min_slot: float = 0.0) -> tuple[list, dict]:
    """The syllables (copies, in order) placed onto `notes` [(start, end, ...)]: the order-keeping
    assignment with the least total cost. A syllable taking notes a..b costs
    min(1, |start_a - its start| / max_shift) + min(1, |end_b - its end| / max_shift) + split per extra
    note (a start further than max_shift away, or a pause longer than join_gap between its notes, is not
    allowed); a syllable without a note costs no_note
    (it keeps its times, squeezed between its neighbours); a note nobody takes costs skip_note.
    min_slot > 0: syllables without a note left shorter than min_slot s get room of their own (own_slots),
    else they end up merged into a neighbour (two words on one note).
    Returns the syllables and counts {placed, kept, skipped_notes, moved_s (median |start change|), took,
    blocks: per syllable (first, last) note index or None}."""
    syl = [copy.deepcopy(s) for s in syllables]
    n, m = len(syl), len(notes)
    if n == 0 or m == 0:
        return syl, {"placed": 0, "kept": n, "skipped_notes": m, "moved_s": 0.0, "took": [False] * n, "blocks": [None] * n,
                     "status": ["kept"] * n}
    ns = np.array([x[0] for x in notes], float)
    ne = np.array([x[1] for x in notes], float)
    gap = np.append(ns[1:] - ne[:-1], np.inf)          # pause after each note
    inf = np.inf
    D = np.full((n + 1, m + 1), inf)
    src = np.zeros((n + 1, m + 1), dtype=np.int32)    # j' < = j: notes j'..j-1 skipped
    how = np.zeros((n + 1, m + 1), dtype=np.int8)     # at (i, j'): -1 syllable i-1 without a note, k: took k notes
    jj = np.arange(m + 1)

    def settle(i, V, kind):
        """D[i, j] = min over j' <= j of V[j'] + (j - j') * skip_note, remembering j' and how V[j'] came."""
        W = V - jj * skip_note
        best = np.minimum.accumulate(W)
        arg = np.zeros(m + 1, dtype=np.int32)
        cur = 0
        for j in range(m + 1):                         # running argmin (ties: the latest)
            if W[j] <= W[cur]:
                cur = j
            arg[j] = cur
        D[i] = best + jj * skip_note
        src[i] = arg
        how[i] = kind

    settle(0, np.where(jj == 0, 0.0, inf), np.zeros(m + 1, dtype=np.int8))
    for i in range(1, n + 1):
        s = syl[i - 1]
        V = D[i - 1] + no_note                          # syllable i-1 gets no note
        kind = np.full(m + 1, -1, dtype=np.int8)
        d0 = np.abs(ns - s.start)
        c0 = np.where(d0 <= max_shift, np.minimum(1.0, d0 / max_shift), inf)
        inner = np.zeros(m)                              # longest pause inside notes a .. a+k-1
        for k in range(1, max_notes + 1):
            if k > m:
                break
            a = np.arange(m - k + 1)                    # notes a .. a+k-1, landing at j = a + k
            if k > 1:
                inner = np.maximum(inner[: m - k + 1], gap[a + k - 2])
            cost = c0[a] + np.minimum(1.0, np.abs(ne[a + k - 1] - s.end) / max_shift) + (k - 1) * split
            cost = np.where(inner[: m - k + 1] <= join_gap, cost, inf)
            cand = D[i - 1][a] + cost
            better = cand < V[a + k]
            V[a + k] = np.where(better, cand, V[a + k])
            kind[a + k] = np.where(better, k, kind[a + k])
        settle(i, V, kind)
    # back from (n, m): which notes each syllable took
    take = [None] * n
    i, j = n, m
    while i > 0:
        j = int(src[i, j])
        k = int(how[i, j])
        if k > 0:
            take[i - 1] = (j - k, j - 1)
            j -= k
        i -= 1
    moved = []
    for s, t in zip(syl, take):
        if t is not None:
            moved.append(abs(ns[t[0]] - s.start))
            s.start, s.end = float(ns[t[0]]), float(ne[t[1]])
    # syllables without a note: between the syllable before (already settled) and the next one that took
    # notes (a noteless neighbour still has its unplaced times, which can lie anywhere)
    nxt, hi = [float("inf")] * n, float("inf")
    for k in range(n - 1, -1, -1):
        nxt[k] = hi
        if take[k] is not None:
            hi = syl[k].start
    for k, (s, t) in enumerate(zip(syl, take)):
        if t is None:
            lo = syl[k - 1].end if k > 0 else 0.0
            hi = max(nxt[k], lo)
            s.start = min(max(s.start, lo), hi)
            s.end = max(min(s.end, hi), s.start)
    short = [t is None and s.end - s.start < min_slot for s, t in zip(syl, take)]
    slots = own_slots(syl, syllables, take, min_slot) if min_slot > 0 else 0
    used = sum(t[1] - t[0] + 1 for t in take if t is not None)
    status = ["note" if t is not None else "room" if sh and s.end - s.start >= min_slot - 1e-9 else
              "squeezed" if sh else "kept" for s, t, sh in zip(syl, take, short)]
    return syl, {"own_slots": slots, "placed": sum(t is not None for t in take), "kept": sum(t is None for t in take),
                 "skipped_notes": m - used, "moved_s": float(np.median(moved)) if moved else 0.0,
                 "took": [t is not None for t in take], "blocks": take, "status": status}


def own_slots(syl: list, original: list, take: list, min_slot: float) -> int:
    """Runs of syllables without a note in which one is shorter than min_slot (squeezed between neighbours
    that took notes): room of min_slot s per syllable, taken from the end of the syllable before (ends are the
    less reliable edge) and then from the start of the one after, neither left shorter than min_slot; the
    run laid out over its own span grown by what it needs (free time next to it, then the neighbours), in
    proportion to its original lengths: a pause next to it is not filled. In place; returns the syllables
    given room. Without room enough (short neighbours) a syllable stays short and merges later as before."""
    n, given, k = len(syl), 0, 0
    while k < n:
        if take[k] is not None:
            k += 1
            continue
        j = k
        while j < n and take[j] is None:
            j += 1
        run = range(k, j)
        if any(syl[i].end - syl[i].start < min_slot for i in run):
            prev = syl[k - 1] if k > 0 else None
            nxt = syl[j] if j < n else None
            lo = max(syl[k].start, prev.end) if prev is not None else syl[k].start       # the run's own span,
            hi = min(syl[j - 1].end, nxt.start) if nxt is not None else syl[j - 1].end   # never the whole gap
            hi = max(hi, lo)                                                              # (a pause stays one)
            need = len(run) * min_slot - (hi - lo)
            for side in ("prev", "next", "free"):
                if need <= 0:
                    break
                if side == "prev" and prev is not None:
                    gap = min(need, max(0.0, lo - prev.end))                  # free time next to it first, then
                    lo, need = lo - gap, need - gap                           # the neighbour's end
                    give = min(need, max(0.0, prev.end - prev.start - min_slot))
                    prev.end -= give
                    lo -= give
                elif side == "next" and nxt is not None:
                    gap = min(need, max(0.0, nxt.start - hi))
                    hi, need = hi + gap, need - gap
                    give = min(need, max(0.0, nxt.end - nxt.start - min_slot))
                    nxt.start += give
                    hi += give
                elif side == "free" and (nxt is None or prev is None):
                    give = need if nxt is None else min(need, lo)
                    if nxt is None:
                        hi += give
                    else:
                        lo -= give
                else:
                    continue
                need -= give
            w = [max(original[i].end - original[i].start, 1e-3) for i in run]
            t, total = lo, sum(w)
            for i, wi in zip(run, w):
                syl[i].start = t
                t += (hi - lo) * wi / total
                syl[i].end = t
            given += sum(syl[i].end - syl[i].start >= min_slot - 1e-9 for i in run)
        k = j
    return given
