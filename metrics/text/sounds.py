"""How words sound: IPA from gruut (rules + lexicons, MIT) and a distance between two IPA strings over
articulatory features from panphon (MIT): 'colour' and 'color' sound the same, 'b' and 'p' differ in one
feature (voicing), 'b' and 'a' in most. Used by parse.phonemes and the sounds= options of pair and grade.

ipa, features and similarity are @memo: their answers are kept while this file stays unchanged (pairing a
song compares tens of thousands of word pairs)."""
import unicodedata

import numpy as np

from evaluation.textmetrics import memo

# chart #LANGUAGE (as language_code gives it) -> gruut's language; others get no IPA (letters only)
GRUUT = {"en": "en-us", "de": "de-de", "es": "es-es", "fr": "fr-fr", "it": "it-it", "nl": "nl", "pt": "pt"}

# what gruut writes that panphon does not read (panphon drops unknown symbols without a word)
SPELL = {"ɚ": "əɹ", "ɝ": "ɜɹ", "g": "ɡ", "ʧ": "tʃ", "ʤ": "dʒ", "ʦ": "ts", "ˈ": "", "ˌ": "", ".": "", "‿": ""}


def _need():
    try:
        import gruut  # noqa: F401
        import panphon  # noqa: F401
    except ImportError:
        raise ImportError("sound-alike grading needs gruut and panphon: uv sync") from None


def gruut_language(language):
    """The gruut language for a chart's #LANGUAGE ('English', 'Deutsch', 'en'), or None."""
    if not language:
        return None
    if str(language).lower() in GRUUT:
        return GRUUT[str(language).lower()]
    try:
        from evaluation.songs import language_code
        code = language_code(str(language))
    except ValueError:
        return None
    return GRUUT.get(code)


@memo(disk=True, depends=("gruut",))      # slow on a first rescore: kept on disk across runs
def ipa(word, lang):
    """The IPA of one word ('' if gruut has none), e.g. ipa('colour', 'en-us') -> 'kʌləɹ'."""
    _need()
    from gruut import sentences
    out = []
    for s in sentences(word, lang=lang):
        for w in s:
            out += w.phonemes or []
    s = unicodedata.normalize("NFD", "".join(out))
    for a, b in SPELL.items():
        s = s.replace(a, b)
    return s


_FT = None


@memo
def features(a):
    """The IPA string's sounds as panphon reads them: one row of features (+1, 0, -1) per sound
    (unknown symbols drop out)."""
    global _FT
    if _FT is None:
        _need()
        import panphon
        _FT = panphon.FeatureTable()
    v = _FT.word_to_vector_list(a, numeric=True)
    return np.array(v, dtype=float).reshape(len(v), -1)


@memo
def similarity(a, b):
    """0..1: 1 - feature edit distance / sounds in the longer one (as panphon's feature_edit_distance:
    substituting a sound costs the share of its features that differ, a feature counting half if one side
    leaves it unspecified; leaving a sound out costs 1, less for unspecified features). None if either
    side has no IPA."""
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
        return None     # no IPA: None, or NaN where a table join filled the gap (languages gruut lacks)
    if a == b:
        return 1.0
    A, B = features(a), features(b)
    n, m = len(A), len(B)
    if n == 0 or m == 0:
        return None
    sub = (np.abs(A[:, None, :] - B[None, :, :]) / 2).mean(axis=2)
    da = np.where(A == 0, 0.5, 1.0).mean(axis=1)            # leaving out a sound of a
    db = np.where(B == 0, 0.5, 1.0).mean(axis=1)            # of b
    D = np.zeros((n + 1, m + 1))
    D[1:, 0] = np.cumsum(da)
    D[0, 1:] = np.cumsum(db)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + da[i - 1], D[i, j - 1] + db[j - 1], D[i - 1, j - 1] + sub[i - 1, j - 1])
    return max(0.0, 1.0 - float(D[n, m]) / max(n, m))
