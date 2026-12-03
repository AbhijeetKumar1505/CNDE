"""Registry of corpus sources with provenance and licence. Texts themselves never go into the repo.

Excluded on purpose (see docs/PILOT_PLAN.md §5):
- Sujato's Dhammapada (SuttaCentral): CC0, but the translator asks that it not be used in AI systems.
- Telang's Bhagavad Gita (SBE 8): public domain, but the translation has no verse numbers.
- Pali root text of the Dhammapada (Mahasangiti edition): licence not stated in bilara-data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

WIKISOURCE_API = "https://en.wikisource.org/w/api.php"


@dataclass(frozen=True)
class Source:
    id: str
    work: str
    tradition: str
    forms: tuple[str, ...]          # text forms this source provides: "en", "sa_iast", "sa_deva"
    translator: str | None
    edition: str
    year: int
    url: str
    licence: str
    licence_url: str | None
    tier: str                       # "primary_text" | "primary_inscription"
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


SOURCES = {s.id: s for s in [
    Source("rv_griffith", "Rigveda", "Vedic", ("en",), "Ralph T. H. Griffith",
           "The Hymns of the Rigveda, 2nd ed. (Wikisource transcription)", 1896,
           "https://en.wikisource.org/wiki/The_Hymns_of_the_Rigveda",
           "Public domain (published 1896; translator died 1906)", None, "primary_text"),
    Source("rv_gretil", "Rigveda", "Vedic", ("sa_iast",), None,
           "Aufrecht (ed.), Die Hymnen des Rigveda, 1877; data entry B. A. van Nooten & G. B. Holland, "
           "rev. D. Eichler (GRETIL, version 2019-10-03)", 1877,
           "https://gretil.sub.uni-goettingen.de/gretil/corpustei/transformations/plaintext/sa_Rgveda-edAufrecht.txt",
           "CC BY-NC-SA 4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/", "primary_text",
           "Non-commercial use only."),
    Source("bg_besant", "Bhagavad Gita", "Hindu (Mahabharata)", ("en", "sa_deva"), "Annie Besant",
           "The Bhagavad-Gita, 4th ed. with Devanagari text (Wikisource transcription)", 1922,
           "https://en.wikisource.org/wiki/Bhagavad-Gita_(Besant_4th)",
           "Public domain (published 1922; translator died 1933)", None, "primary_text"),
    Source("dhp_muller", "Dhammapada", "Buddhist", ("en",), "F. Max Müller",
           "Sacred Books of the East, vol. X (Wikisource transcription)", 1881,
           "https://en.wikisource.org/wiki/Dhammapada_(Muller)",
           "Public domain (published 1881; translator died 1900)", None, "primary_text"),
    Source("asoka_hultzsch", "Edicts of Ashoka", "Mauryan inscriptions", ("en",), "E. Hultzsch",
           "Corpus Inscriptionum Indicarum, vol. I: Inscriptions of Asoka, new ed. (1925); archive.org OCR text",
           1925,
           "https://archive.org/details/InscriptionsOfAsoka.NewEditionByE.Hultzsch",
           "Public domain (published 1925; author died 1927)", None, "primary_inscription",
           "Translations only; the text is old OCR with errors. Pilot scope: Girnar rock edicts I-XIV and "
           "Delhi-Topra pillar edicts I-VII."),
]}
