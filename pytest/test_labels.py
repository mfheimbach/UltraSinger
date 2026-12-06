"""Song labels: the first labelling is the seeded split, labels stick, new songs get labels (an artist's
set first, else the set furthest below its share), hand labels win, burned songs can be unburned."""
import os

import pytest

from evaluation import labels
from evaluation import songs as S
from evaluation.songs import Catalog, Song, split, voices

FR = {"train": 0.6, "holdout": 0.2, "test": 0.2}


def _cat(n_artists=40, extra=(), hard=(), excluded=(), burned=()):
    songs_ = [(Song(f"Artist{i} - Song{k}", f"/x/{i}/{k}.txt", "E" + str(i % 3), "English"), "E" + str(i % 3))
              for i in range(n_artists) for k in range(1 + i % 3)]
    songs_ += list(extra)
    return Catalog(tuple(songs_), tuple(hard), frozenset(burned), tuple(excluded), "/pool", (("H - Live", "live"),))


@pytest.fixture()
def plan(tmp_path, monkeypatch):
    p = {"songs": {"catalog": str(tmp_path / "catalog.yaml"), "seed": 3, "split": FR, "protected": ["holdout", "test"]}}
    state = {"cat": _cat()}
    monkeypatch.setattr(S, "catalog", lambda path: state["cat"])
    return p, state


def test_the_first_labelling_is_the_seeded_split_and_labels_stick(plan, tmp_path):
    p, state = plan
    hard = (Song("H - Live", "/h.txt", "E0"), "E0")
    state["cat"] = _cat(hard=(hard,), excluded=((Song("X - Dup", "/d.txt", "E1"), "E1"),), burned={"Artist2 - Song0"})
    _, doc = labels.current(p)
    want = {s.name: k for k, v in split(state["cat"], FR, 3).items() for s, _ in v}
    assert {n: x["split"] for n, x in doc["songs"].items() if x["split"] in FR} == want
    assert doc["songs"]["H - Live"] == {**doc["songs"]["H - Live"], "split": "hard", "note": "live"}
    assert doc["songs"]["X - Dup"]["split"] == "exclude" and set(doc["burned"]) == {"Artist2 - Song0"}
    assert os.path.exists(tmp_path / "labels.yaml") and labels.load(str(tmp_path / "labels.yaml")) == doc
    # a new collection: nobody already labelled moves (the split alone would reshuffle)
    new = [(Song(f"New{i} - Song", f"/n/{i}.txt", "E9"), "E9") for i in range(10)]
    state["cat"] = _cat(extra=new + [(Song("Artist5 feat. Someone - Duet", "/d2.txt", "E9"), "E9")], hard=(hard,))
    _, doc2 = labels.current(p)
    assert all(doc2["songs"][n]["split"] == x["split"] for n, x in doc["songs"].items())
    got = [doc2["songs"][s.name]["split"] for s, _ in new] + [doc2["songs"]["Artist5 feat. Someone - Duet"]["split"]]
    assert sorted(got.count(k) for k in FR) == [2, 2, 7]                       # 11 songs in the new edition: its shares
    assert doc2["songs"]["Artist5 feat. Someone - Duet"]["split"] == doc["songs"]["Artist5 - Song0"]["split"]   # a voice: one set
    # a song that leaves the pool keeps its label
    state["cat"] = _cat(n_artists=30)
    _, doc3 = labels.current(p)
    assert doc3["songs"]["Artist35 - Song0"] == doc2["songs"]["Artist35 - Song0"]
    assert "Artist35 - Song0" not in {s.name for s in S.songs(p, {"split": doc3["songs"]["Artist35 - Song0"]["split"]}, True)}


def test_hand_labels_burned_and_picked_songs(plan):
    p, state = plan
    _, doc = labels.current(p)
    train = sorted(n for n, x in doc["songs"].items() if x["split"] == "train")
    labels.set_label(p, train[:2], "hard", note="rap")
    _, doc = labels.current(p)
    assert all(doc["songs"][n]["split"] == "hard" and doc["songs"][n]["by"] == "hand" and doc["songs"][n]["note"] == "rap" for n in train[:2])
    with pytest.raises(ValueError):
        labels.set_label(p, ["Nobody - Nothing"], "train")
    with pytest.raises(ValueError):
        labels.set_label(p, train[2:3], "favourite")
    assert [s.name for s in S.songs(p, {"split": "train", "names": train[3:5]})] == train[3:5]
    with pytest.raises(ValueError, match="not train songs"):
        S.songs(p, {"split": "train", "names": train[:1]})                     # hard now
    hold = sorted(n for n, x in doc["songs"].items() if x["split"] == "holdout")
    labels.burn(p, hold[:3], "adopted")
    assert len(S.songs(p, {"split": "holdout", "burned": "exclude"}, True)) == len(hold) - 3
    assert labels.unburn(p) == 3 and labels.current(p)[1]["burned"] == {}
    t = labels.table(p)
    assert t["counts"]["hard"] == 2 and t["counts"]["train"] == len(train) - 2 and t["burned"] == 0
    row = next(r for r in t["songs"] if r["name"] == train[3])
    assert row["present"] and row["language"] == "English" and row["by"] == "auto"


def test_voice_conflicts_show_in_the_table(plan):
    p, _ = plan
    _, doc = labels.current(p)
    a = next(n for n in doc["songs"] if voices(n) == {"artist2"})
    other = next(k for k in FR if k != doc["songs"][a]["split"])
    labels.set_label(p, [a], other)
    rows = {r["name"]: r for r in labels.table(p)["songs"]}
    assert rows[a]["voice_in"]                                                 # Artist2's other songs sit elsewhere


def test_set_pool_writes_the_catalog(tmp_path):
    song = tmp_path / "pool" / "Ed" / "A - B"
    song.mkdir(parents=True)
    (song / "A - B.txt").write_text("#TITLE:B\n#ARTIST:A\n#MP3:a.mp3\n#BPM:100\n: 0 1 0 la\nE\n", encoding="utf-8")
    p = {"songs": {"catalog": str(tmp_path / "data" / "catalog.yaml")}}
    assert labels.set_pool(p, str(tmp_path / "pool")) == str(tmp_path / "pool")
    import yaml
    assert yaml.safe_load(open(tmp_path / "data" / "catalog.yaml"))["pool"] == str(tmp_path / "pool")
    with pytest.raises(ValueError, match="no UltraStar songs"):
        labels.set_pool(p, str(tmp_path / "data"))
    with pytest.raises(ValueError, match="not a folder"):
        labels.set_pool(p, str(tmp_path / "nope"))


def test_a_song_folder_right_in_the_pool_has_no_collection(tmp_path):
    for rel in ("Ed/A - B", "C - D"):
        d = tmp_path / "pool" / rel
        d.mkdir(parents=True)
        (d / "song.txt").write_text("#TITLE:x\n#ARTIST:y\n#MP3:a.mp3\n#BPM:100\n: 0 1 0 la\nE\n", encoding="utf-8")
        (d / "a.mp3").write_bytes(b"")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "catalog.yaml").write_text(f"pool: {tmp_path / 'pool'}\n", encoding="utf-8")
    cat = S.catalog(str(tmp_path / "data" / "catalog.yaml"))
    assert {s.name: e for s, e in cat.songs} == {"A - B": "Ed", "C - D": S.NO_EDITION}


def test_a_library_warning_is_one_line_in_the_log():
    import logging
    from pipeline import log
    r = logging.LogRecord("py.warnings", logging.WARNING, "", 0, "/v/lib/python3.13/site-packages/pyannote/audio/core/io.py:47: "
                          "UserWarning: \ntorchcodec is not installed correctly.\nTraceback ...\n  File x\n", None, None)
    assert log._library_warning(r) == "pyannote: UserWarning: torchcodec is not installed correctly."
    assert "\n" not in log.PlainFormatter().format(r)


def test_charts_unfit_as_references_are_excluded_also_after_labelling(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    pool = tmp_path / "pool" / "Ed"
    for name, extra, notes in (("A - Ours", "#CREATOR:UltraSinger-ng 0.1\n", ": 0 4 0 la\n"),
                               ("B - Duet", "", ": 0 4 0 la\n: 400 4 0 la\n"),   # 120 s of chart, 10 s of audio
                               ("C - Fine", "", ": 0 4 0 la\n")):
        d = pool / name
        d.mkdir(parents=True)
        (d / "song.txt").write_text(f"﻿#TITLE:x\n#ARTIST:y\n{extra}#MP3:a.wav\n#BPM:50\n{notes}E\n", encoding="utf-8")
        sf.write(str(d / "a.wav"), np.zeros(8000 * 10), 8000)
    (tmp_path / "data").mkdir()
    cpath = tmp_path / "data" / "catalog.yaml"
    cpath.write_text(f"pool: {tmp_path / 'pool'}\n", encoding="utf-8")
    cat = S.catalog(str(cpath))
    why = dict(cat.problems)
    assert why["A - Ours"] == "made by UltraSinger" and "after the audio" in why["B - Duet"] and "C - Fine" not in why
    assert [s.name for s, _ in cat.songs] == ["C - Fine"] and len(cat.excluded) == 2
    # a label given before the check knew better moves to exclude; a hand label stays
    doc = {"songs": {"A - Ours": {"split": "train", "edition": "Ed", "by": "auto", "since": "x"},
                     "B - Duet": {"split": "holdout", "edition": "Ed", "by": "hand", "since": "x"},
                     "C - Fine": {"split": "train", "edition": "Ed", "by": "auto", "since": "x"}}, "burned": {}}
    assert labels.sync(cat, FR, 3, doc) == ["A - Ours"]
    assert doc["songs"]["A - Ours"]["split"] == "exclude" and doc["songs"]["A - Ours"]["note"] == "made by UltraSinger"
    assert doc["songs"]["B - Duet"]["split"] == "holdout" and doc["songs"]["C - Fine"]["split"] == "train"
