"""How words sound: IPA from gruut (rules + lexicons, MIT) and a distance between two IPA strings from
panphon (articulatory features, MIT): 'colour' and 'color' sound the same, 'b' and 'p' differ in one
feature (voicing), 'b' and 'a' in most. Used by parse.phonemes and the sounds= options of pair and grade."""
import unicodedata
from functools import lru_cache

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


@lru_cache(maxsize=200_000)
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


def segments(a):
    """The IPA string's sounds as panphon reads them (unknown symbols drop out)."""
    global _FT
    if _FT is None:
        _need()
        import panphon.distance
        _FT = panphon.distance.Distance()
    return _FT.fm.ipa_segs(a)


def similarity(a, b):
    """0..1: 1 - feature edit distance / sounds in the longer one. Substituting a sound costs the share of
    its features that differ (0..1), leaving one out costs 1. None if either side has no IPA."""
    if not a or not b:
        return None
    if a == b:
        return 1.0
    sa, sb = segments(a), segments(b)
    n = max(len(sa), len(sb))
    if n == 0:
        return None
    d = _FT.feature_edit_distance("".join(sa), "".join(sb))
    return max(0.0, 1.0 - d / n)
