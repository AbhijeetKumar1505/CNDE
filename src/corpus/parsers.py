"""Parsers: raw source files -> verse-level units. Pure functions over strings (unit-tested in tests/).

Each parser returns plain dicts; build.py merges them into corpus records and checks counts.
"""
from __future__ import annotations

import html as html_lib
import re
import unicodedata

# ---------------------------------------------------------------- shared helpers

_WS = re.compile(r"[ \t ​]+")


def norm(text: str) -> str:
    """NFC, collapse spaces, drop zero-width spaces, strip."""
    text = unicodedata.normalize("NFC", text).replace("​", "")
    return _WS.sub(" ", text).strip()


def html_to_lines(html: str) -> list[str]:
    """Rendered MediaWiki HTML -> text lines (footnote markers, footnote lists and page numbers removed)."""
    h = re.sub(r"(?is)<(script|style)\b.*?</\1>", "", html)
    h = re.sub(r"(?is)<sup[^>]*class=\"[^\"]*reference[^\"]*\"[^>]*>.*?</sup>", "", h)
    h = re.sub(r"(?is)<(ol|div)[^>]*class=\"[^\"]*(references|reflist)[^\"]*\"[^>]*>.*?</\1>", "", h)
    h = re.sub(r"(?is)<span[^>]*class=\"[^\"]*pagenum[^\"]*\"[^>]*>.*?</span>", "", h)
    h = re.sub(r"(?i)<br\s*/?>", "\n", h)
    h = re.sub(r"(?i)</(p|div|dd|dt|li|h\d|pre|tr|table)>", "\n\n", h)
    h = html_lib.unescape(re.sub(r"<[^>]+>", "", h))
    h = re.sub(r"\[\d+\]", "", h)  # any leftover footnote markers
    return [norm(line) if line.strip() else "" for line in h.split("\n")]


def clean_wikitext(text: str) -> str:
    """Strip the wiki markup that occurs in these sources; {{SIC|wrong|right}} keeps the correction."""
    text = re.sub(r"(?is)<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", text)
    text = re.sub(r"(?i)\{\{\s*sic\s*\|[^|}]*\|([^}]*)\}\}", r"\1", text)
    text = re.sub(r"\{\{[^{}]*\}\}", "", text)                     # remaining templates ({{gap}} etc.)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)  # [[link|label]] -> label
    text = re.sub(r"'{2,}", "", text)                               # ''italic'' / '''bold'''
    return html_lib.unescape(re.sub(r"<[^>]+>", "", text))


# ---------------------------------------------------------------- Rigveda: GRETIL (Sanskrit, IAST)

_RV_REF = re.compile(r"\|\|\s*RV_(\d+),(\d+)\.(\d+)\s*$")
_RV_SKIP = re.compile(r"^(maṇḍala \d+|ṛgveda-saṁhitā)$")


def parse_gretil_rv(text: str) -> dict[tuple[int, int, int], str]:
    """{(mandala, sukta, verse): IAST text with its pada marks}."""
    body = text.split("# Text", 1)[1]
    verses, buf = {}, []
    for line in body.splitlines():
        s = norm(line)
        if not s or _RV_SKIP.match(s):
            continue
        m = _RV_REF.search(s)
        buf.append(_RV_REF.sub("||", s) if m else s)
        if m:
            key = tuple(int(g) for g in m.groups())
            if key in verses:
                raise ValueError(f"duplicate GRETIL reference {key}")
            verses[key] = " ".join(buf)
            buf = []
    if buf:
        raise ValueError(f"GRETIL text ends with an unterminated verse: {buf[:2]}")
    return verses


# ---------------------------------------------------------------- Rigveda: Griffith (English)

_LEAD_NUM = re.compile(r"^(\d{1,3})\s*[.,:;]?\s+")
_OCR_ONE = re.compile(r"^[Il]\s+(?=[A-Z]{2,}\b)")  # 'I'/'l' misread for '1' before the all-caps first word


def _strip_verse_number(text: str, position: int) -> tuple[str, int | None]:
    m = _LEAD_NUM.match(text)
    if m:
        return text[m.end():], int(m.group(1))
    if position == 1:
        m = _OCR_ONE.match(text)
        if m:
            return text[m.end():], 1
    return text, None


def _griffith_blocks_from_pre(wikitext: str) -> list[str]:
    """Verse blocks by layout: a verse starts at column 0 (or is the block's first line); continuation
    lines are indented. Printed numbers are unreliable in this transcription (OCR), layout is not."""
    lines = []
    pres = re.findall(r"(?is)<pre>(.*?)</pre>", wikitext)
    if not pres:   # a few pages use <br /> lines with {{gap}} indenting the continuation line
        body = re.sub(r"(?s)^\s*\{\{header.*?\n\}\}", "", wikitext)
        body = re.sub(r"(?i)\{\{\s*gap\s*\}\}", "     ", body)
        pres = [re.sub(r"(?i)<br\s*/?>", "", body)]
    for pre in pres:
        lines += clean_wikitext(pre).splitlines()
    blocks: list[list[str]] = []
    for raw in lines:
        if not raw.strip():
            continue
        if not raw[:1].isspace() or not blocks:
            blocks.append([raw.strip()])
        else:
            blocks[-1].append(raw.strip())
    return [" ".join(b) for b in blocks]


def _griffith_blocks_from_html(html: str) -> list[str]:
    """Rendered (proofread-scan) hymns: blank-line separated verses after the 'HYMN N.' heading and the
    deity line."""
    lines = html_to_lines(html)
    start = next((i for i, l in enumerate(lines) if re.match(r"^HYMN [IVXLC]+\.?$", l)), None)
    if start is None:
        return []
    lines = lines[start + 1:]
    while lines and not lines[0]:
        lines.pop(0)
    if lines and len(lines[0]) <= 40:   # deity line, e.g. "Indra."
        lines.pop(0)
    blocks, cur = [], []
    for line in lines:
        if line:
            cur.append(line)
        elif cur:
            blocks.append(" ".join(cur))
            cur = []
    if cur:
        blocks.append(" ".join(cur))
    return [b for b in blocks if not b.startswith(("←", "→"))]


def parse_griffith_hymn(wikitext: str, rendered_html: str | None = None) -> dict:
    """{"verses": [(printed_number or None, text)], "placeholder": bool}."""
    blocks = (_griffith_blocks_from_html(rendered_html) if rendered_html
              else _griffith_blocks_from_pre(wikitext))
    blocks = [b for b in (norm(b) for b in blocks) if b]
    if len(blocks) == 1 and blocks[0].startswith("("):
        return {"verses": [], "placeholder": True, "note": blocks[0]}
    verses, last = [], 0
    for i, block in enumerate(blocks, start=1):
        text, printed = _strip_verse_number(block, i)
        if rendered_html and printed is not None and printed <= last:
            break      # rendered scan pages only: numbering restarts where the footnotes begin
        last = printed if printed is not None else last + 1
        verses.append((printed, norm(text)))
    return {"verses": verses, "placeholder": False}


def align_griffith(verses: list[tuple[int | None, str]], n_sanskrit: int) -> tuple[list, str]:
    """Map Griffith's stanzas onto standard verse numbers. Returns ([(verse_numbers | None, text)], method):
    index   - same count as the Sanskrit; stanza i is verse i
    paired  - exactly half as many stanzas, numbered 1..n: stanza k covers verses 2k-1 and 2k
    printed - fewer stanzas, every one numbered, the last number equal to the Sanskrit count, so the gaps
              are verses missing from Griffith's text
    unaligned - none of the above; English kept at hymn level only
    """
    printed = [p for p, _ in verses]
    if len(verses) == n_sanskrit:
        return [((i,), t) for i, (_, t) in enumerate(verses, start=1)], "index"
    if verses and n_sanskrit == 2 * len(verses) and printed == list(range(1, len(verses) + 1)):
        return [((2 * k - 1, 2 * k), t) for k, (_, t) in enumerate(verses, start=1)], "paired"
    if verses and None not in printed and printed == sorted(set(printed)) and printed[-1] == n_sanskrit:
        return [((p,), t) for p, t in verses], "printed"
    return [(None, t) for _, t in verses], "unaligned"


# ---------------------------------------------------------------- Bhagavad Gita: Besant 4th ed.

_DEVA = re.compile(r"[ऀ-ॿ]")
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_SA_VERSE_END = re.compile(r"॥\s*([०-९]+)\s*॥\s*$")
_EN_NUMBER = re.compile(r"\s*\(?\s*(\d+)\s*\)?\s*\.?\s*$")
_EN_SPEAKER = re.compile(r"^[A-Z][A-Za-zâîûêôñ .-]{1,40} said:$")
# 'सञ्जय उवाच ।' but also sandhi forms such as 'श्रीभगवानुवाच ।' (vowel sign ु, not the letter उ)
_SA_SPEAKER = re.compile(r"[उु]वाच\s*।$")


def parse_besant_chapter(html: str) -> dict:
    """{"sa": {n: text}, "en": {n: text}, "speaker_sa"/"speaker_en": {n: name}, "number_mismatch": [...]}.

    Layout: [speaker 'सञ्जय उवाच ।'] Devanagari lines ending '॥ n ॥', then [speaker 'Sanjaya said:'] the
    English rendering, normally ending '(n)'. The transcription's English numbers are sometimes missing or
    wrong ('(42', '(20)' for 19), so the English paragraph is assigned to the Sanskrit verse just before it
    and ends at the next Devanagari line; its printed number is only checked. Headings before the first
    verse and the closing colophon are dropped.
    """
    out = {"sa": {}, "en": {}, "speaker_sa": {}, "speaker_en": {}, "number_mismatch": []}
    sa_buf, en_buf = [], []
    current = None             # last completed Sanskrit verse
    pending_sa_speaker = None

    def flush_english():
        nonlocal en_buf
        if current is not None and en_buf and current not in out["en"]:
            text = " ".join(en_buf)
            m = _EN_NUMBER.search(text)
            if m:
                if int(m.group(1)) != current:
                    out["number_mismatch"].append((current, int(m.group(1))))
                text = text[:m.start()]
            out["en"][current] = norm(text)
        en_buf = []

    for line in html_to_lines(html):
        if not line:
            continue
        if _DEVA.search(line):
            flush_english()
            if _SA_SPEAKER.search(line) and len(line) < 40:
                pending_sa_speaker = line.rstrip(" ।")
                continue
            sa_buf.append(line)
            m = _SA_VERSE_END.search(line)
            if m:
                current = int(m.group(1).translate(_DEVA_DIGITS))
                out["sa"][current] = norm(_SA_VERSE_END.sub("॥", " ".join(sa_buf)))
                if pending_sa_speaker:
                    out["speaker_sa"][current] = pending_sa_speaker
                    pending_sa_speaker = None
                sa_buf = []
            continue
        if current is None or current in out["en"]:
            continue               # heading before the first verse, or colophon / notes after it
        if _EN_SPEAKER.match(line):
            out["speaker_en"][current] = line[:-len(" said:")]
            continue
        en_buf.append(line)
    flush_english()
    return out


# ---------------------------------------------------------------- Dhammapada: Müller

_DHP_CHAPTER = re.compile(r"^==\s*(Chapter [IVXLC]+[.:]?\s*[^=]*?)\s*==\s*$", re.M)
_DHP_VERSE = re.compile(r"\{\{\s*verse\s*\|\s*chapter\s*=\s*([IVXLC]+)\s*\|\s*verse\s*=\s*(\d+)\s*\}\}")
_DHP_PAIR = re.compile(r"(?m)^(\d{1,3}),\s*(\d{1,3})\.\s")   # verses Müller translates together: "58, 59. ..."


def parse_muller_dhammapada(wikitext: str) -> list[dict]:
    """[{"verse": n, "verse_end": n or m, "chapter": ..., "text": ...}] in source order."""
    marks = [(m.start(), "chapter", m.group(1)) for m in _DHP_CHAPTER.finditer(wikitext)]
    marks += [(m.start(), "verse", (m.end(), int(m.group(2)), int(m.group(2))))
              for m in _DHP_VERSE.finditer(wikitext)]
    marks += [(m.start(), "verse", (m.end(), int(m.group(1)), int(m.group(2))))
              for m in _DHP_PAIR.finditer(wikitext)]
    marks.sort()
    verses, chapter = [], None
    for i, (_, kind, value) in enumerate(marks):
        if kind == "chapter":
            chapter = norm(value)
            continue
        start, first, last = value
        end = marks[i + 1][0] if i + 1 < len(marks) else len(wikitext)
        text = clean_wikitext(wikitext[start:end])
        text = re.sub(r"(?m)^\s*(=+.*=+|\[\[Category:.*\]\])\s*$", "", text)
        verses.append({"verse": first, "verse_end": last, "chapter": chapter,
                       "text": norm(text.replace("\n", " "))})
    return verses


# ---------------------------------------------------------------- Edicts of Ashoka: Hultzsch (OCR)

ORDINALS = ["FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH", "SIXTH", "SEVENTH", "EIGHTH", "NINTH", "TENTH",
            "ELEVENTH", "TWELFTH", "THIRTEENTH", "FOURTEENTH"]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV"]
_EDICT_HEAD = re.compile(
    r"^[\s.;,'\"•-]*(?P<ord>" + "|".join(ORDINALS) + r")\s+(?P<kind>ROCK|PILLAR)\s*[-^~]?\s*EDICT\s*[:;.,]?\s*"
    r"(?P<site>[A-Z][A-Za-z \-]{2,40}?)[\s\d*'.,:;■-]*$")
_TRANSLATION = re.compile(r"^\W*TRANSLATION\W*$")
_SECTION = re.compile(r"^\((?P<s>[A-Za-z0])\)\s*")
_RUNNING_HEAD = re.compile(r"^(\d+\s+)?THE INSCRIPTIONS OF ASOKA(\s+\d+)?$")
_PAGE_NO = re.compile(r"^(\d{1,3}|[a-z]{0,3}\s*\d{1,3}|[A-Z]\s?\d{1,3}|\d{3,4}\s?[A-Z])$")

# Frequent OCR misreadings in this scan (name forms are normalised to Hultzsch's own spelling).
OCR_FIXES = [
    (re.compile(r"\b[FPB]riyada[rn](?:fi|&|[fSsś1l])[il1]?n\b"), "Priyadarśin"),
    (re.compile(r"\b[BDP]evanampriya\b"), "Devanampriya"),
    (re.compile(r"\b(?:Tona|Ydna)(s?)\b"), r"Yona\1"),
]
# Section letters the OCR confuses: used only when the look-alike is the letter expected next.
_SECTION_LOOKALIKE = {"0": "CDO", "O": "CD", "P": "F", "B": "E", "G": "C", "Q": "O", "a": "A", "c": "C"}


def _is_page_break(line: str) -> bool:
    """Running heads, page numbers and scan debris (lines with fewer than three letters)."""
    return bool(_EDICT_HEAD.match(line) or _RUNNING_HEAD.match(line) or _PAGE_NO.match(line)
                or len(re.findall(r"[A-Za-z]", line)) < 3)


_NOTE_START = re.compile(r"^(\d{1,2}|[A-Za-z*§†]{1,2})[.,]?\s+\S")
_APPARATUS = re.compile(r"(?i)\b(B[uüi]+hler|B[uüi]+hter|Senart|Kern|L[uüi]+ders|Fleet|Thomas|Bhandarkar|Franke|"
                        r"Michelson|Johansson|Pischel|Lassen|Neumann|Mulvany|Venis|reads?|versions?|Skt|Pali|"
                        r"ZDMG|JRAS|JBBRAS|SPAW|GGA|EI|IA|Ind\*?|cf|ibid|p\.|n\.)\b")
_INLINE_SECTION = re.compile(r"\s\(([A-Z0])\)\s+(?=[A-Z\"'(])")


def _is_note_block(text: str) -> bool:
    """A footnote starts with its number (or an OCR'd version of it) and cites scholars, readings or
    journals; translation prose almost never does both."""
    return bool(re.match(r"^\d{1,2}\s+\S", text) or (_NOTE_START.match(text) and _APPARATUS.search(text)))


def _section_letter(raw: str, previous: str | None) -> str:
    """Sections run A, B, C... and may skip letters where a version lacks a passage, but never go back:
    a look-alike of the expected letter, or a letter that would go backwards, is an OCR error."""
    expected = chr(ord(previous) + 1) if previous else "A"
    letter = raw.upper()
    if letter == expected or expected in _SECTION_LOOKALIKE.get(raw, "") or (previous and letter <= previous):
        return expected
    return letter


def _site_key(site: str) -> str:
    s = re.sub(r"[^A-Z]", "", site.upper().replace("2", "Z"))     # OCR: SHAHBA2GARHI
    return s.replace("DELHL", "DELHI").replace("TQPRA", "TOPRA")    # OCR: DELHl, TQPRA


def parse_hultzsch_edicts(text: str, wanted: dict[str, tuple[str, set[int] | None]],
                          debug: list | None = None) -> dict:
    """Translations of the edicts in `wanted` ({site_key: (kind, edict numbers or None for all)},
    e.g. {"GIRNAR": ("ROCK", None), "KALSI": ("ROCK", {13})}).

    Returns {"edicts": [{"kind", "number", "site", "page", "sections": [(letter, text)],
             "out_of_sequence": [...]}], "ocr_fixes": n}.

    Layout rules (the scan's text layer has no markup): a translation section starts with '(A)', '(B)', ...;
    footnotes sit at the bottom of each page, so a block that is neither a section nor the continuation
    of a sentence right after a page break opens the footnote area, which lasts until the next page break.
    """
    lines = text.splitlines()
    heads = []            # (line_index, kind, number, site_key) for the first occurrence of each edict
    seen = set()
    page = None
    page_at = {}
    for i, line in enumerate(lines):
        s = line.strip()
        m = re.match(r"^(\d{1,3}) THE INSCRIPTIONS OF ASOKA$", s)
        if m:
            page = int(m.group(1))
        h = _EDICT_HEAD.match(s)
        if h:
            key = (h["kind"], ORDINALS.index(h["ord"]) + 1, _site_key(h["site"]))
            tail = re.search(r"(\d{1,3})\D*$", s)
            if tail and key in seen:          # running head of an odd page: "<EDICT>: <SITE> <page>"
                page = int(tail.group(1))
            if key not in seen and "SEPARATE" not in s:
                seen.add(key)
                heads.append((i, *key))
        page_at[i] = page

    edicts, fixes = [], 0
    for j, (start, kind, number, site) in enumerate(heads):
        want_kind, want_numbers = wanted.get(site, (None, None))
        if kind != want_kind or (want_numbers is not None and number not in want_numbers):
            continue
        end = heads[j + 1][0] if j + 1 < len(heads) else len(lines)
        body = lines[start:end]
        t = next((k for k, l in enumerate(body) if _TRANSLATION.match(l.strip())), None)
        if t is None:
            edicts.append({"kind": kind, "number": number, "site": site, "page": None, "sections": [],
                           "out_of_sequence": []})
            continue
        blocks, cur, after_break = [], None, False     # blocks: (lines, starts_right_after_page_break)
        for l in body[t + 1:]:
            s = l.strip()
            if not s or _is_page_break(s):
                if cur:
                    blocks.append(cur)
                    cur = None
                after_break = after_break or bool(s)
                continue
            if cur is None:
                cur = ([], after_break)
                after_break = False
            cur[0].append(s)
        if cur:
            blocks.append(cur)
        sections: list[list] = []
        out_of_sequence = []
        in_notes = False

        def add_section(raw_letter: str, text: str) -> None:
            previous = sections[-1][0] if sections else None
            letter = _section_letter(raw_letter, previous)
            if previous and letter != chr(ord(previous) + 1):
                out_of_sequence.append(f"{previous}->{letter}")          # skipped letters
            elif raw_letter.upper() != letter:
                out_of_sequence.append(f"read {raw_letter} as {letter}")  # OCR letter corrected
            sections.append([letter, text])

        for block_lines, after_page_break in blocks:
            if after_page_break:
                in_notes = False          # footnotes end with their page
            text = " ".join(block_lines)
            m = _SECTION.match(text)
            if m and in_notes and sections and _section_letter(m["s"], sections[-1][0]) > sections[-1][0]:
                in_notes = False          # a later section mark: the page break was not detectable
            if in_notes or (not m and _is_note_block(text)):
                in_notes = bool(sections)
                if debug is not None:
                    debug.append(text)
                continue
            if m:
                add_section(m["s"], text[m.end():])
            elif sections:
                sections[-1][1] += " " + text                     # paragraph or page continuation
            else:
                continue                                          # apparatus before section (A)
            # the OCR sometimes runs the next section mark into the same paragraph
            parts = _INLINE_SECTION.split(sections[-1][1])
            if len(parts) > 1:
                sections[-1][1] = parts[0]
                for k in range(1, len(parts), 2):
                    add_section(parts[k], parts[k + 1])
        clean = []
        for letter, s in sections:
            s = re.sub(r"(?<=[A-Za-z,;:.)'])\s+\d{1,2}(?=[\s,.;:)]|$)", "", s)   # footnote reference numbers
            s = re.sub(r"(\w)- (\w)", r"\1\2", s)                               # line-break hyphenation
            for pattern, repl in OCR_FIXES:
                s, n = pattern.subn(repl, s)
                fixes += n
            clean.append((letter, norm(s)))
        edicts.append({"kind": kind, "number": number, "site": site,
                       "page": page_at.get(start + t), "sections": clean, "out_of_sequence": out_of_sequence})
    return {"edicts": edicts, "ocr_fixes": fixes}
