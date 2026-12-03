"""Build the verse-level corpus from the raw files and check it against known counts.

Outputs in <root>/corpus/: verses.jsonl (one citable unit per line), manifest.json (sources, files, hashes,
Wikisource revisions) and build_report.json (counts vs expected, alignment methods, flags).

Record shape:
  {"id": "RV 10.90.1", "work", "tradition", "division", "unit", "ref": {...},
   "text": {"en": ..., "sa_iast" | "sa_deva": ...}, "source": {form: source_id}, "flags": [...], ...}
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from . import parsers as P
from .sources import SOURCES

# Known counts the parse is checked against.
EXPECTED = {
    "rv_hymns": 1028,          # incl. the 11 Valakhilya hymns (8.49-59)
    "rv_verses": 10552,
    "bg_chapters": 18,
    "dhp_verses": 423,
    "dhp_chapters": 26,
    "edicts": 22,              # Girnar rock edicts I-XIV + Delhi-Topra pillar edicts I-VII + Kalsi XIII
}
EDICTS_WANTED = {"GIRNAR": ("ROCK", None), "DELHITOPRA": ("PILLAR", None), "KALSI": ("ROCK", {13})}
SITE_NAMES = {"GIRNAR": "Girnar", "DELHITOPRA": "Delhi-Topra", "KALSI": "Kalsi"}


def griffith_to_standard(book: int, hymn: int) -> int:
    """Griffith numbers Book 8 without the Valakhilya, which he places at the end (his 8.93-103); the
    standard (Aufrecht) numbering has them as 8.49-59. Verified by verse counts against GRETIL."""
    if book == 8 and 49 <= hymn <= 92:
        return hymn + 11
    if book == 8 and 93 <= hymn <= 103:
        return hymn - 44
    return hymn


def _record(rid, work_source, division, unit, ref, text, source, flags=(), **extra):
    s = SOURCES[work_source]
    return {"id": rid, "work": s.work, "tradition": s.tradition, "division": division, "unit": unit,
            "ref": ref, "text": text, "source": source, "flags": sorted(set(flags)), **extra}


def _verse_span(verses: tuple[int, ...]) -> str:
    return f"{verses[0]}-{verses[-1]}" if len(verses) > 1 else str(verses[0])


def build_rigveda(raw: Path, report: dict) -> list[dict]:
    sanskrit = P.parse_gretil_rv((raw / "rv_gretil" / "sa_Rgveda-edAufrecht.txt").read_text(encoding="utf-8"))
    per_hymn = Counter((b, h) for b, h, _ in sanskrit)
    hymns = json.loads((raw / "rv_griffith" / "hymns.json").read_text(encoding="utf-8"))
    rendered = json.loads((raw / "rv_griffith" / "hymns_rendered.json").read_text(encoding="utf-8"))

    records, methods, covered = [], Counter(), set()
    unaligned, number_disagreements = [], 0
    for title, page in hymns.items():
        g_book, g_hymn = map(int, re.search(r"Book (\d+)/Hymn (\d+)$", title).groups())
        book, hymn = g_book, griffith_to_standard(g_book, g_hymn)
        parsed = P.parse_griffith_hymn(page["wikitext"], rendered.get(title, {}).get("html"))
        if parsed["placeholder"]:
            methods["placeholder"] += 1
            continue
        aligned, method = P.align_griffith(parsed["verses"], per_hymn[(book, hymn)])
        methods[method] += 1
        extra = {"translator_numbering": f"{g_book}.{g_hymn}"} if hymn != g_hymn else {}
        division = f"Book {book}, Hymn {hymn}"
        if method == "unaligned":
            unaligned.append(f"{book}.{hymn}")
            for k, (_, text) in enumerate(aligned, start=1):
                records.append(_record(f"RV {book}.{hymn} (Griffith stanza {k})", "rv_griffith", division,
                                       "stanza", {"book": book, "hymn": hymn, "stanza": k}, {"en": text},
                                       {"en": "rv_griffith"}, ["alignment:unaligned"], **extra))
            continue
        for k, (verses, text) in enumerate(aligned, start=1):
            flags = [] if method == "index" else [f"alignment:{method}"]
            printed = parsed["verses"][k - 1][0]
            if method == "index" and printed is not None and printed != k:
                flags.append("griffith_number_mismatch")
                number_disagreements += 1
            sa = " ".join(sanskrit[(book, hymn, v)] for v in verses)
            covered.update((book, hymn, v) for v in verses)
            records.append(_record(f"RV {book}.{hymn}.{_verse_span(verses)}", "rv_griffith", division,
                                   "verse" if len(verses) == 1 else "verses",
                                   {"book": book, "hymn": hymn, "verse": verses[0], "verse_end": verses[-1]},
                                   {"en": text, "sa_iast": sa}, {"en": "rv_griffith", "sa_iast": "rv_gretil"},
                                   flags, **extra))
    sanskrit_only = sorted(set(sanskrit) - covered)
    for book, hymn, verse in sanskrit_only:
        records.append(_record(f"RV {book}.{hymn}.{verse}", "rv_gretil", f"Book {book}, Hymn {hymn}", "verse",
                               {"book": book, "hymn": hymn, "verse": verse, "verse_end": verse},
                               {"sa_iast": sanskrit[(book, hymn, verse)]}, {"sa_iast": "rv_gretil"},
                               ["no_english"]))
    report["rigveda"] = {
        "hymns_griffith": len(hymns), "hymns_gretil": len(per_hymn), "expected_hymns": EXPECTED["rv_hymns"],
        "verses_gretil": len(sanskrit), "expected_verses": EXPECTED["rv_verses"],
        "alignment_methods": dict(methods), "unaligned_hymns": unaligned,
        "verses_with_english": len(covered), "sanskrit_only_verses": len(sanskrit_only),
        "griffith_number_disagreements": number_disagreements,
    }
    return records


def build_gita(raw: Path, report: dict) -> list[dict]:
    pages = json.loads((raw / "bg_besant" / "discourses.json").read_text(encoding="utf-8"))
    records, per_chapter, mismatches, problems = [], {}, [], []
    for ch in range(1, 19):
        parsed = P.parse_besant_chapter(pages[f"Bhagavad-Gita (Besant 4th)/Discourse {ch}"]["html"])
        numbers = sorted(parsed["sa"])
        if numbers != list(range(1, len(numbers) + 1)) or sorted(parsed["en"]) != numbers:
            problems.append(ch)
        per_chapter[ch] = len(numbers)
        mismatches += [f"{ch}.{a} printed as {b}" for a, b in parsed["number_mismatch"]]
        bad = {a for a, _ in parsed["number_mismatch"]}
        for n in numbers:
            flags = ["printed_number_mismatch"] if n in bad else []
            if ch == 13:
                flags.append("numbering:besant_ch13")   # Besant counts 35 verses here; most editions 34
            speaker = {k: v for k, v in (("en", parsed["speaker_en"].get(n)), ("sa", parsed["speaker_sa"].get(n)))
                       if v}
            records.append(_record(f"BG {ch}.{n}", "bg_besant", f"Discourse {ch}", "verse",
                                   {"chapter": ch, "verse": n},
                                   {"en": parsed["en"].get(n, ""), "sa_deva": parsed["sa"][n]},
                                   {"en": "bg_besant", "sa_deva": "bg_besant"}, flags,
                                   **({"speaker": speaker} if speaker else {})))
    report["gita"] = {"chapters": len(per_chapter), "expected_chapters": EXPECTED["bg_chapters"],
                      "verses": sum(per_chapter.values()), "verses_per_chapter": per_chapter,
                      "chapters_with_problems": problems, "printed_number_mismatches": mismatches,
                      "note": "Besant's numbering gives 701 verses (chapter 13 has 35); most editions count 700."}
    return records


def build_dhammapada(raw: Path, report: dict) -> list[dict]:
    page = json.loads((raw / "dhp_muller" / "dhammapada.json").read_text(encoding="utf-8"))["Dhammapada (Muller)"]
    units = P.parse_muller_dhammapada(page["wikitext"])
    covered = sorted(n for u in units for n in range(u["verse"], u["verse_end"] + 1))
    records = []
    for u in units:
        span = _verse_span(tuple(range(u["verse"], u["verse_end"] + 1)))
        records.append(_record(f"Dhp {span}", "dhp_muller", u["chapter"],
                               "verse" if u["verse"] == u["verse_end"] else "verses",
                               {"verse": u["verse"], "verse_end": u["verse_end"]}, {"en": u["text"]},
                               {"en": "dhp_muller"}))
    report["dhammapada"] = {"units": len(units), "verses_covered": len(covered),
                            "expected_verses": EXPECTED["dhp_verses"],
                            "complete": covered == list(range(1, EXPECTED["dhp_verses"] + 1)),
                            "chapters": len({u["chapter"] for u in units}),
                            "expected_chapters": EXPECTED["dhp_chapters"],
                            "paired_units": sum(u["verse"] != u["verse_end"] for u in units)}
    return records


def build_edicts(raw: Path, report: dict) -> list[dict]:
    text = (raw / "asoka_hultzsch" / "HultzschCorpusAsokaSearchable_djvu.txt").read_text(encoding="utf-8",
                                                                                      errors="replace")
    dropped: list[str] = []
    parsed = P.parse_hultzsch_edicts(text, EDICTS_WANTED, debug=dropped)
    records, summary = [], []
    for e in parsed["edicts"]:
        kind = "Rock Edict" if e["kind"] == "ROCK" else "Pillar Edict"
        roman = P.ROMAN[e["number"] - 1]
        site = SITE_NAMES[e["site"]]
        division = f"{kind} {roman}, {site} version"
        skipped = [x for x in e["out_of_sequence"] if "->" in x]   # look-alike corrections are reliable
        flags = ["ocr_text"] + (["section_letters_skipped"] if skipped else [])
        if (e["site"], e["number"]) == ("GIRNAR", 13):
            flags.append("fragmentary_version")      # the Girnar rock is damaged here; Kalsi XIII is fuller
        summary.append({"edict": division, "sections": "".join(s for s, _ in e["sections"]),
                        "chars": sum(len(t) for _, t in e["sections"]), "page": e["page"],
                        "out_of_sequence": e["out_of_sequence"]})
        abbrev = "RE" if e["kind"] == "ROCK" else "PE"
        for letter, section_text in e["sections"]:
            records.append(_record(f"Ashoka {abbrev} {roman} ({site}) {letter}", "asoka_hultzsch", division,
                                   "section", {"edict": f"{kind} {roman}", "site": site, "section": letter},
                                   {"en": section_text}, {"en": "asoka_hultzsch"}, flags,
                                   **({"page": e["page"]} if e["page"] else {})))
    report["edicts"] = {"edicts": len(parsed["edicts"]), "expected_edicts": EXPECTED["edicts"],
                        "sections": len(records), "ocr_name_fixes": parsed["ocr_fixes"],
                        "dropped_blocks_footnotes_or_apparatus": len(dropped), "per_edict": summary}
    return records


def build_corpus(raw: Path, out_dir: Path, manifest: dict) -> dict:
    report: dict = {}
    records = (build_rigveda(raw, report) + build_gita(raw, report) + build_dhammapada(raw, report)
               + build_edicts(raw, report))
    ids = Counter(r["id"] for r in records)
    empty = [r["id"] for r in records if not any(t.strip() for t in r["text"].values())]
    missing_en = [r["id"] for r in records if "en" in r["source"] and not r["text"].get("en")]
    report["totals"] = {"records": len(records), "by_work": dict(Counter(r["work"] for r in records)),
                        "duplicate_ids": [i for i, c in ids.items() if c > 1], "empty_texts": empty,
                        "missing_english": missing_en,
                        "flag_counts": dict(Counter(f for r in records for f in r["flags"]))}
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "verses.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report
