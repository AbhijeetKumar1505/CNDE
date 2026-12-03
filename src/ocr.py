"""OCR for the pilot: engines (Tesseract, the answer VLM), ground truth from proofread Wikisource pages, and
character error rate (CER) overall and per script.

CER = edit_distance(reference, hypothesis) / len(reference), on normalised text (NFC, zero-width removed,
whitespace collapsed). Per-script CER projects both texts onto one script's letters first (Devanagari block vs
other letters and digits; punctuation in neither), so a page that mixes Sanskrit verses and English prose shows
which part an engine reads badly.
Edit distance is order-sensitive, so the ground truth keeps the printed order: running head first, body,
then footnotes (Wikisource stores them inline as <ref>, the book prints them at the foot of the page).
"""
from __future__ import annotations

import re
import time
import unicodedata

_DEVA = re.compile(r"[ऀ-ॿ]")
_ZW = re.compile(r"[​‌‍﻿]")
# Wikisource formatting templates that print nothing.
_DROP = {"dhr", "-", "nop", "clear", "gap", "dotted tc line", "rule", "block center/s", "block center/e",
         "larger block/s", "larger block/e", "smaller block/s", "smaller block/e", "nowrap/s", "nowrap/e"}


# ---------------------------------------------------------------- ground truth from Page: wikitext

def _expand_templates(text: str) -> str:
    """Innermost-first: formatting templates keep their last argument; RunningHeader keeps all its parts."""
    inner = re.compile(r"\{\{([^{}]*)\}\}")
    while True:
        m = inner.search(text)
        if not m:
            return text
        parts = [p.strip() for p in m.group(1).split("|")]
        name, args = parts[0].lower(), [a for a in parts[1:] if "=" not in a or a.startswith("(")]
        if name in _DROP or name.endswith(("/s", "/e")):
            repl = ""
        elif name == "runningheader":
            repl = " ".join(a for a in args if a)
        else:
            repl = args[-1] if args else ""
        text = text[:m.start()] + repl + text[m.end():]


def wikitext_to_page_text(wikitext: str) -> str:
    """Printed text of a proofread Page: running head, body, footnotes (in that order)."""
    header = " ".join(re.findall(r"(?s)\{\{\s*RunningHeader\s*\|([^{}]*)\}\}", wikitext))
    header = " ".join(p.strip() for p in header.split("|") if p.strip())
    body = re.sub(r"(?s)<noinclude>.*?</noinclude>", "", wikitext)
    notes = re.findall(r"(?s)<ref[^>/]*>(.*?)</ref>", body)
    body = re.sub(r"(?s)<ref[^>/]*>.*?</ref>|<ref[^>]*/>", "", body)
    parts = [header, body] + notes
    text = "\n".join(_expand_templates(p) for p in parts if p)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"'{2,}", "", text)
    return normalise(text)


# ---------------------------------------------------------------- metrics

def normalise(text: str) -> str:
    text = _ZW.sub("", unicodedata.normalize("NFC", text))
    return re.sub(r"\s+", " ", text).strip()


def project(text: str, script: str) -> str:
    """Keep one script's characters: 'deva' = the Devanagari block (letters, vowel signs, dandas, digits);
    'latin' = other letters and digits. Punctuation belongs to neither, so a typical cross-script misreading
    (visarga ः read as ':', danda । as '|') counts once, against Devanagari, not against both scripts.
    The overall CER still counts punctuation."""
    if script == "deva":
        keep = lambda c: bool(_DEVA.match(c))                                    # noqa: E731
    else:
        keep = lambda c: not _DEVA.match(c) and (c.isalpha() or c.isdigit())     # noqa: E731
    return re.sub(r"\s+", " ", "".join(c if keep(c) else " " for c in text)).strip()


def edit_distance(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:                       # pure-Python fallback (tests, small inputs)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def cer(reference: str, hypothesis: str) -> float | None:
    ref, hyp = normalise(reference), normalise(hypothesis)
    return round(edit_distance(ref, hyp) / len(ref), 4) if ref else None


def cer_report(reference: str, hypothesis: str) -> dict:
    """Edits and reference lengths overall and per script, so a benchmark can pool pages (total edits /
    total characters) instead of averaging per-page rates."""
    out = {}
    for key, script in (("all", None), ("deva", "deva"), ("latin", "latin")):
        ref = normalise(reference if script is None else project(reference, script))
        hyp = normalise(hypothesis if script is None else project(hypothesis, script))
        out[f"edits_{key}"] = edit_distance(ref, hyp)
        out[f"ref_{key}"] = len(ref)
        out[f"cer_{key}"] = round(out[f"edits_{key}"] / len(ref), 4) if ref else None
    out["hyp_chars"] = len(normalise(hypothesis))
    return out


# ---------------------------------------------------------------- engines

def tesseract_page(image, lang: str = "eng+san", tessdata_dir: str | None = None) -> dict:
    import pytesseract
    config = f'--tessdata-dir "{tessdata_dir}"' if tessdata_dir else ""
    t0 = time.perf_counter()
    text = pytesseract.image_to_string(image, lang=lang, config=config)
    return {"text": text, "seconds": round(time.perf_counter() - t0, 2)}


OCR_PROMPT = ("Transcribe all the text printed on this page exactly as it appears, line by line, in the original "
              "scripts (Devanagari and Latin, with diacritics). Include the running head, verse numbers and "
              "footnotes. Do not translate, correct, summarise or add anything. Output only the text.")


def vlm_page(llm, image, max_new_tokens: int = 2000) -> dict:
    out = llm.generate(llm.image_messages("You are a precise OCR engine.", OCR_PROMPT, image),
                       max_new_tokens=max_new_tokens)
    return {"text": out["text"], "seconds": out["seconds"], "new_tokens": out["new_tokens"],
            "prompt_tokens": out["prompt_tokens"], "hit_max_tokens": out["hit_max_tokens"]}
