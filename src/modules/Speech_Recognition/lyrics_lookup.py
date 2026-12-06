"""Lyrics correction via LRCLIB (https://lrclib.net).

The transcription keeps the timing; LRCLIB provides the correct words. The reference lyrics
are matched to the transcribed words (sequence alignment on normalized words); matched and
substituted words take the reference spelling, keeping the transcribed timing. If too few
words match, the lyrics are assumed to belong to another song/version and are not used.
"""


import logging
import copy
import difflib
import json
import re
import unicodedata
import urllib.parse
import urllib.request

from modules.console_colors import red_highlighted

log = logging.getLogger("ultrasinger.lyrics_lookup")

TIMEOUT_S = 20   # network timeout per request
API = "https://lrclib.net/api"
TIMESTAMP_RE = re.compile(r"\[\d+:\d+(?:\.\d+)?\]")


def _query(params: dict) -> list:
    url = f"{API}/search?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "UltraSinger (https://github.com/rakuri255/UltraSinger)"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.load(resp)


def _clean(text: str) -> str:
    """Drop parenthesised/bracketed additions like '(Studio Footage)' or '(feat. X)'."""
    return re.sub(r"\s*[\(\[].*?[\)\]]", "", text or "").strip()


def fetch_lyrics(artist: str, title: str, duration: float, max_duration_diff: float,
                 max_candidates: int, on_error: str = "empty") -> list[dict]:
    """Candidate lyrics (closest duration first) as {"plain": text, "synced": LRC text or None}.
    on_error: network problems behave like "not found" (empty) or raise (raise: a failed lookup must not be
    cached as "no lyrics")."""
    for a, t in ((artist, title), (_clean(artist), _clean(title))):
        if not t:
            continue
        try:
            results = _query({"track_name": t, "artist_name": a})
        except Exception as e:
            if on_error == "raise":
                raise RuntimeError(f"LRCLIB lookup failed ({e}): run once online, or turn lyrics.lrclib off") from e
            log.warning(f"{red_highlighted('LRCLIB lookup failed')}: {e}")
            return []
        results = [r for r in results if (r.get("plainLyrics") or r.get("syncedLyrics"))
                   and abs((r.get("duration") or 0) - duration) <= max_duration_diff]
        if results:
            results.sort(key=lambda r: abs((r.get("duration") or 0) - duration))
            return [{"plain": r.get("plainLyrics") or TIMESTAMP_RE.sub("", r.get("syncedLyrics") or ""),
                     "synced": r.get("syncedLyrics")} for r in results[:max_candidates]]
    return []


def _norm(word: str) -> str:
    w = unicodedata.normalize("NFC", word.lower())
    return re.sub(r"[^\w']", "", w).strip("'")


def correct_words(transcribed, lyrics_text: str, min_match: float, max_length_ratio: float):
    """Replace mis-heard words with the reference lyrics, keeping the transcribed timing.
    Returns (corrected list, match share) or (None, share) if the lyrics don't fit."""
    ref = [w for w in re.split(r"\s+", lyrics_text) if _norm(w)]
    hyp = [t for t in transcribed if _norm(str(t.word))]
    if not ref or not hyp:
        return None, 0.0
    a = [_norm(str(t.word)) for t in hyp]
    b = [_norm(w) for w in ref]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    blocks = sm.get_opcodes()
    matched = sum(i2 - i1 for tag, i1, i2, j1, j2 in blocks if tag == "equal")
    share = matched / len(hyp)
    if share < min_match:
        return None, share
    out = []
    for tag, i1, i2, j1, j2 in blocks:
        if tag == "equal":
            for k in range(i2 - i1):
                t = copy.deepcopy(hyp[i1 + k])
                t.word = ref[j1 + k] + " "
                out.append(t)
        elif tag == "replace" and (j2 - j1 > max_length_ratio * (i2 - i1) + 1 or i2 - i1 > max_length_ratio * (j2 - j1) + 1):
            # very different lengths: usually backing vocals/repeats this version doesn't have
            out.extend(copy.deepcopy(hyp[i1:i2]))
        elif tag == "replace":
            # reference words take over the time span of the mis-heard words
            start, end = hyp[i1].start, hyp[i2 - 1].end
            words = ref[j1:j2]
            weights = [max(1, len(_norm(w))) for w in words]
            total = sum(weights)
            cursor = start
            for w, wt in zip(words, weights):
                t = copy.deepcopy(hyp[i1])
                t.start = cursor
                t.end = cursor + (end - start) * wt / total
                t.word = w + " "
                cursor = t.end
                out.append(t)
        elif tag == "delete":
            out.extend(copy.deepcopy(hyp[i1:i2]))  # sung but not in the lyrics (ad-libs): keep
        # "insert": in the lyrics but not heard (e.g. a repeat this version skips): drop
    return out, share


LRC_LINE = re.compile(r"^((?:\[\d+:\d+(?:[.:]\d+)?\])+)(.*)$")
LRC_TIME = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]")


def parse_lrc(lrc: str) -> list[tuple[float, str]]:
    """Synced lyrics -> (seconds, line text) sorted by time; a line with several time tags (a repeat)
    appears once per tag; tags without time ([ar:...]) are skipped; empty lines stay (they end a line)."""
    out = []
    for raw in (lrc or "").splitlines():
        m = LRC_LINE.match(raw.strip())
        if not m:
            continue
        text = m.group(2).strip()
        for mm, ss in LRC_TIME.findall(m.group(1)):
            out.append((int(mm) * 60 + float(ss.replace(":", ".")), text))
    return sorted(out, key=lambda x: x[0])


def match_share(words, text: str) -> float:
    """Share of the transcribed words found, in order, in the lyrics text (normalized words)."""
    a = [_norm(str(t.word)) for t in words if _norm(str(t.word))]
    b = [_norm(w) for w in re.split(r"\s+", text or "") if _norm(w)]
    if not a or not b:
        return 0.0
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return sum(blk.size for blk in sm.get_matching_blocks()) / len(a)


def lrc_offset(words, lines: list[tuple[float, str]], max_offset: float) -> tuple[float, int]:
    """Seconds to add to the LRC times so they fit this audio: the median gap between a line's time and
    the transcribed word matched to the line's first word; (offset, lines that voted). 0 below 3 votes;
    clipped to +-max_offset."""
    hyp = [t for t in words if _norm(str(t.word)) and t.start is not None]
    ref, first = [], {}
    for i, (_, text) in enumerate(lines):
        ws = [_norm(w) for w in text.split() if _norm(w)]
        if ws:
            first[len(ref)] = i
        ref += ws
    if not hyp or not ref:
        return 0.0, 0
    sm = difflib.SequenceMatcher(a=[_norm(str(t.word)) for t in hyp], b=ref, autojunk=False)
    votes = []
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            j = blk.b + k
            if j in first:
                votes.append(hyp[blk.a + k].start - lines[first[j]][0])
    if len(votes) < 3:
        return 0.0, len(votes)
    import statistics
    return max(-max_offset, min(max_offset, statistics.median(votes))), len(votes)


def line_windows(lines: list[tuple[float, str]], offset: float, lead: float, last_line: float,
                 duration: float) -> list[dict]:
    """Segments for the aligner: each line with text from its time (+ offset - lead) to the next line's;
    windows tile without overlapping; the last line gets at most last_line seconds."""
    out = []
    for i, (t, text) in enumerate(lines):
        if not text:
            continue
        start = max(0.0, t + offset - lead)
        end = lines[i + 1][0] + offset - lead if i + 1 < len(lines) else start + last_line
        end = min(end, duration)
        if end - start > 0.2:
            out.append({"text": text, "start": start, "end": end})
    return out
