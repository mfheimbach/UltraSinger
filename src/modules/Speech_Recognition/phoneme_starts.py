"""Word starts from the sounds of the words (segment.phoneme_starts).

Adapted from MrDix's UltraSinger fork (src/modules/Speech_Recognition/phoneme_word_starts.py, MIT,
github.com/MrDix/UltraSinger, #205): the word timing listens for letters, so a word sung on a vowel held
from the word before ("your" for a moment, then "eyes" held for seconds) starts only where the held
note ends. A phoneme recognizer (wav2vec2 over IPA phonemes) hears the change of sound: the words of
each phrase are aligned to its phonemes, with vowels a singer colours accepted at a lower weight, and a
word whose sounds clearly start inside the word before starts there. Here it works on the syllables
before segment.game, so GAME then cuts the notes on the moved times: the previous word's last syllable
ends where the word now starts.

The words' phonemes come from gruut (MIT, the default) or from eSpeak NG via phonemizer (GPLv3; an
optional extra `espeak`, for comparing only).
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass

import numpy as np

PHONEME_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"     # Apache-2.0
SAMPLE_RATE = 16000

# vowels a singer colours: heard as one of its group at GROUP_WEIGHT, as any other vowel at VOWEL_WEIGHT
_VOWEL_GROUPS = [
    "a aː ɑ ɑː ʌ æ ɐ ɒ ä",
    "ɔ ɔː o oː oʊ ɒ əʊ",
    "e eː ɛ ɛː eɪ æ",
    "i iː ɪ ᵻ",
    "u uː ʊ ʉ",
    "ə ɚ ɜ ɜː ʌ ɐ",
]
_R_GROUP = "ɹ r ɻ ɚ ɾ"
_DIPHTHONGS = ("aɪ", "aʊ", "eɪ", "oʊ", "ɔɪ", "aɪə", "aɪɚ", "ɛɹ", "ɪɹ", "ʊɹ", "ɔːɹ", "ɑːɹ", "iə", "eə", "ʊə")
GROUP_WEIGHT = float(np.log(0.5))
VOWEL_WEIGHT = float(np.log(0.05))

GRUUT = {"en": "en-us", "de": "de-de", "es": "es-es", "fr": "fr-fr", "it": "it-it", "nl": "nl", "pt": "pt",
         "ru": "ru-ru", "cs": "cs-cz", "sv": "sv-se"}
ESPEAK = {"en": "en-us", "fr": "fr-fr", "pt": "pt-br", "zh": "cmn", "nb": "nb", "no": "nb"}


@dataclass
class Params:
    backend: str          # gruut | espeak
    min_lead: float       # a word moves only this much earlier at least ...
    max_lead: float       # ... and at most
    min_into: float       # its new start lies this far after the previous word's start at least
    min_margin: float     # mean log probability per frame by which its sounds beat the previous word's
    min_part: float       # the previous word keeps at least this much of its last syllable
    phrase_gap: float     # a pause this long ends a phrase (the audio aligned at once)
    pad: float            # audio around a phrase its words may be heard in


def words_of(syllables) -> list[tuple[int, int, str]]:
    """(first syllable, last syllable, text) per word: a syllable ending in a space (or is_word_end) ends
    a word, a syllable starting with "~" continues the word before."""
    out, start, text = [], None, ""
    for i, s in enumerate(syllables):
        w = str(s.word)
        if start is None and w.strip().startswith("~") and out:     # a hold after the word ended
            a, _b, t = out[-1]
            out[-1] = (a, i, t)
            continue
        if start is None:
            start, text = i, ""
        text += w.replace("~", "").strip()
        if w.endswith(" ") or (getattr(s, "is_word_end", False) and not w.endswith("-")):
            if text:
                out.append((start, i, text))
            start = None
    if start is not None and text:
        out.append((start, len(syllables) - 1, text))
    return out


class Phonemes:
    """The phonemes of a word, as tokens of the recognizer, from gruut or eSpeak NG."""

    def __init__(self, backend: str, language: str, vocab: dict):
        self.backend, self.vocab, self.cache = backend, vocab, {}
        code = (language or "").lower()
        if backend == "gruut":
            self.lang = GRUUT.get(code)
        elif backend == "espeak":
            try:
                import espeakng_loader
                from phonemizer.backend import EspeakBackend
                from phonemizer.backend.espeak.wrapper import EspeakWrapper
            except ImportError:
                raise ImportError("backend espeak needs the optional extra: uv sync --extra espeak (GPLv3)") from None
            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
            voice = next((v for v in (ESPEAK.get(code), code) if v and v in EspeakBackend.supported_languages()), None)
            self.lang = voice
            self.espeak = EspeakBackend(voice, preserve_punctuation=False, with_stress=False,
                                        language_switch="remove-flags") if voice else None
        else:
            raise ValueError(f"phoneme backend {backend!r}: gruut | espeak")

    def ipa(self, word: str) -> list[str]:
        if self.backend == "gruut":
            from gruut import sentences
            return [p for s in sentences(word, lang=self.lang) for w in s for p in (w.phonemes or [])]
        from phonemizer.separator import Separator
        out = self.espeak.phonemize([word], separator=Separator(phone=" ", word=" | "), strip=True)[0]
        return re.sub(r"\([a-z-]+\)", " ", out).replace("|", " ").split()

    def __call__(self, word: str) -> list[str]:
        if word not in self.cache:
            text = word.strip("~ -").strip()
            tokens = []
            if self.lang and re.search(r"\w", text):
                for p in self.ipa(text):
                    p = p.replace("ˈ", "").replace("ˌ", "").replace("‿", "")
                    if not p:
                        continue
                    tokens.extend([p] if p in self.vocab else [c for c in p if c in self.vocab])
            self.cache[word] = tokens
        return self.cache[word]


class Aligner:
    """The phoneme recognizer and the forced alignment of words to its frames."""

    def __init__(self, device: str, phonemes_for):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC
        with open(hf_hub_download(PHONEME_MODEL, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.phonemes = phonemes_for(self.vocab)
        self.device, self.half = device, device.startswith("cuda")
        # safetensors (the repository converted its weights; the .bin is never needed)
        model = Wav2Vec2ForCTC.from_pretrained(PHONEME_MODEL, use_safetensors=True).eval().to(device)
        self.model = model.half() if self.half else model
        self.torch = torch
        self.alternatives: dict = {}
        self.vowels = {v for v in set(" ".join(_VOWEL_GROUPS).split()) | set(_DIPHTHONGS) if v in self.vocab}

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(((samples - samples.mean()) / (samples.std() + 1e-7)).astype(np.float32))[None].to(self.device)
        if self.half:
            x = x.half()
        with torch.inference_mode():
            logits = self.model(x).logits[0].float()
        return torch.log_softmax(logits, -1).cpu().numpy()

    def heard_as(self, token: str):
        if token not in self.alternatives:
            weights = {token: 0.0}
            parts = {token} | ({token[0], token[1:]} if token in self.vowels and len(token) > 1 else set())
            for group in [*_VOWEL_GROUPS, _R_GROUP]:
                members = group.split()
                if parts & set(members):
                    for m in members:
                        weights.setdefault(m, GROUP_WEIGHT)
            if token in self.vowels:
                for v in self.vowels:
                    weights.setdefault(v, VOWEL_WEIGHT)
            items = [(self.vocab[t], w) for t, w in weights.items() if t in self.vocab]
            self.alternatives[token] = ([i for i, _ in items], np.array([w for _, w in items]))
        return self.alternatives[token]

    def word_starts(self, log_probs: np.ndarray, words: list[str]):
        """First frame of each word (None: no phonemes), per-frame scores of each phoneme, the word of each."""
        tokens, owner = [], []
        for i, w in enumerate(words):
            for p in self.phonemes(w):
                tokens.append(p)
                owner.append(i)
        if not tokens or len(tokens) > len(log_probs):
            return [None] * len(words), np.empty((len(log_probs), 0)), owner
        scores = np.empty((len(log_probs), len(tokens) + 1), np.float32)
        scores[:, 0] = log_probs[:, self.vocab["<pad>"]]
        for j, t in enumerate(tokens):
            idx, weights = self.heard_as(t)
            scores[:, j + 1] = np.logaddexp.reduce(log_probs[:, idx] + weights, axis=1)
        first: list = [None] * len(words)
        for frame, label in enumerate(ctc_path(scores)):
            if label and first[owner[label - 1]] is None:
                first[owner[label - 1]] = frame
        return first, scores[:, 1:], owner


def ctc_path(scores: np.ndarray) -> list[int]:
    """Best CTC path through labels 1..L in order (column 0: blank); every label is its own phoneme, so two
    equal ones in a row need no blank between them (a vowel held from one word into the next)."""
    n_frames, n_labels = scores.shape[0], scores.shape[1] - 1
    n_states = 2 * n_labels + 1
    label_of = np.where(np.arange(n_states) % 2 == 1, (np.arange(n_states) + 1) // 2, 0)
    emit = scores[:, label_of]
    can_skip = np.arange(n_states) % 2 == 1
    can_skip[:2] = False
    dp = np.full(n_states, -np.inf)
    dp[:2] = emit[0, :2]
    back = np.zeros((n_frames, n_states), dtype=np.int8)
    for t in range(1, n_frames):
        step = np.concatenate([[-np.inf], dp[:-1]])
        skip = np.where(can_skip, np.concatenate([[-np.inf, -np.inf], dp[:-2]]), -np.inf)
        moves = np.stack([dp, step, skip])
        back[t] = moves.argmax(0)
        dp = moves.max(0) + emit[t]
    state = n_states - 1 if n_states == 1 or dp[-1] >= dp[-2] else n_states - 2
    path = [0] * n_frames
    for t in range(n_frames - 1, -1, -1):
        path[t] = int(label_of[state])
        state -= int(back[t, state])
    return path


def phrases(syllables, words, gap: float) -> list[list[int]]:
    """Word indices grouped into phrases: a pause of at least gap seconds between words ends one."""
    out: list[list[int]] = []
    for k, (a, _b, _t) in enumerate(words):
        if not out or syllables[a].start - syllables[words[k - 1][1]].end >= gap:
            out.append([])
        out[-1].append(k)
    return out


def earlier_starts(aligner: Aligner, syllables, samples: np.ndarray, p: Params) -> dict[int, float]:
    """{index of a word's first syllable: its new, earlier start}."""
    words = words_of(syllables)
    groups = phrases(syllables, words, p.phrase_gap)
    end = len(samples) / SAMPLE_RATE
    moves: dict[int, float] = {}
    for g, ks in enumerate(groups):
        if len(ks) < 2:
            continue
        first_syl, last_syl = words[ks[0]][0], words[ks[-1]][1]
        lo = max(syllables[first_syl].start - p.pad, syllables[words[groups[g - 1][-1]][1]].end if g else 0.0, 0.0)
        hi = min(syllables[last_syl].end + p.pad,
                 syllables[words[groups[g + 1][0]][0]].start if g + 1 < len(groups) else end)
        chunk = samples[int(lo * SAMPLE_RATE): int(hi * SAMPLE_RATE)]
        if len(chunk) < SAMPLE_RATE // 10:
            continue
        lp = aligner.log_probs(chunk)
        frame_s = len(chunk) / SAMPLE_RATE / len(lp)
        first, scores, owner = aligner.word_starts(lp, [words[k][2] for k in ks])
        owner = np.array(owner)
        for j in range(1, len(ks)):
            if first[j] is None or first[j - 1] is None:
                continue
            prev, word = words[ks[j - 1]], words[ks[j]]
            heard = lo + first[j] * frame_s
            current = syllables[word[0]].start
            last_prev = syllables[prev[1]]
            heard = max(heard, last_prev.start + p.min_part)        # the previous word keeps its syllables
            if not (max(syllables[prev[0]].start + p.min_into, current - p.max_lead) <= heard <= current - p.min_lead):
                continue
            f0, f1 = int((heard - lo) / frame_s), int(round((current - lo) / frame_s))
            if f1 <= f0:
                continue
            own = scores[f0:f1, owner == j].max(1)
            before = scores[f0:f1, owner == j - 1].max(1)
            if float(np.mean(own - before)) >= p.min_margin:
                moves[word[0]] = heard
    return moves


def move_starts(syllables, moves: dict[int, float]) -> list:
    """Copies of the syllables with each moved word starting earlier; the syllable before it (the previous
    word's last) ends there."""
    out = [copy.deepcopy(s) for s in syllables]
    for i, t in moves.items():
        out[i].start = t
        if i > 0 and out[i - 1].end > t:
            out[i - 1].end = t
    return out
