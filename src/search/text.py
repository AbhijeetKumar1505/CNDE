"""Text normalisation for lexical search over English translations and Sanskrit (IAST / Devanagari).

One spelling-independent form for both documents and queries, so that Kṛṣṇa / Krishna / Krsna,
Vṛtra / Vritra and Aśoka / Ashoka meet:
  fold      - Unicode decomposition, combining marks removed, lower case (ṛ->r, ś->s, ā->a, ḻ->l)
  skeleton  - romanisation variants collapsed: sh->s, w->v, aspirate h dropped (bh->b, dh->d...),
              'ri' between consonants -> r (Krishna->krsna), doubled letters -> single
Both sides go through the same mapping, so a collision only merges words that differ in these sounds.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

try:  # optional at import time so the module loads without it; required for Devanagari
    from indic_transliteration import sanscript
except ImportError:  # pragma: no cover
    sanscript = None

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset("""a an the of and or to in on at by for from with without into upon over under about as is are
was were be been being am do does did doth hath has have had shall will would should can could may might must
this that these those it its he him his she her they them their we us our you your thou thee thy ye i me my
what which who whom whose when where why how not no nor but if then than so such all any some each every there
here also only very more most say says said tell text verse verses passage according""".split())


def to_iast(text: str) -> str:
    """Devanagari -> IAST; other text unchanged."""
    if not _DEVANAGARI.search(text):
        return text
    if sanscript is None:
        raise ImportError("indic-transliteration is required for Devanagari text (pip install indic-transliteration)")
    return sanscript.transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", to_iast(text))
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


@lru_cache(maxsize=200_000)
def skeleton(word: str) -> str:
    w = word.replace("sh", "s").replace("w", "v")
    w = re.sub(r"(?<=[bcdgjkpt])h", "", w)                  # aspirates
    w = re.sub(r"(?:(?<=[^aeiou])|^)ri(?=[^aeiou])", "r", w)  # vocalic r written 'ri'
    return re.sub(r"(.)\1+", r"\1", w)                       # doubled letters


def tokens(text: str, keep_stopwords: bool = False) -> list[str]:
    words = _WORD.findall(fold(text))
    return [skeleton(w) for w in words if keep_stopwords or (w not in STOPWORDS and len(w) > 1)]


def sanskrit_ngrams(text: str, n: int = 4) -> list[str]:
    """Character n-grams over the folded Sanskrit with spaces and marks removed, so that sandhi-joined
    forms ('karmaṇyevādhikāraste') still match a query typed as separate words ('karmanye vadhikaraste')."""
    s = re.sub(r"[^a-z]", "", fold(text))
    return [s[i:i + n] for i in range(len(s) - n + 1)]
