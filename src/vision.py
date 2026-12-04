"""Questions about a user's image (a manuscript or book page, an inscription, a sculpture).

1. observe: the answer model reads the image once: the text it can see (original script) and a short
   description of what is visible. Both are perception, not fact: cited as [I] and treated as unverified.
2. match: the text read from the image is cut into verse-sized pieces (a piece ends at a verse number such as
   "(46)" or "॥ ४६ ॥", at a change of script, or after a few lines) and each piece is searched on its own. A
   piece whose best passage clears the match threshold identifies that passage as being in the image. Searching
   the whole page as one query does not work: on the M4 T4 run a page of four Gita verses scored 0.02 against
   every passage (gated), and the question's own words decided the rest.
3. question: the question is searched separately and its passages follow the matched ones.
4. answer: the usual labelled prompt with an "Image observations" block and the list of matches. The image is
   not sent again: the second call is text-only (less memory, and the model cannot quietly re-read the image).
"""
from __future__ import annotations

import re
import time

from .answer import SYSTEM_PROMPT, check, format_evidence

OBSERVE_SYSTEM = "You read images of manuscripts, printed books, inscriptions and artefacts carefully."
OBSERVE_PROMPT = """Look at this image and reply in exactly two parts.
TEXT: transcribe all the text visible in the image exactly as written, in its original script(s), line by line.
Write "none" if there is no readable text.
DESCRIPTION: one to three sentences on what the image shows (kind of object or document, material, script,
layout). Describe only what is visible; do not identify, translate or interpret the text."""

IMAGE_RULES = """
9. An "Image observations" block reports what an automatic reader saw in the user's image. It can contain
   reading errors. Cite it as [I]; it is not a source passage. In this task a sentence may end with [I].
10. "Image text matched to passages" lists which pieces of the image text a search matched to which passage.
   Identify the text in the image only through these matches, citing the passage, and say which pieces
   matched nothing. Do not translate or explain image text yourself: its meaning comes only from a passage."""

NO_PASSAGES = ("Source passages: none. No passage in the corpus matched the image or the question, so there is "
               "nothing to cite as [S#]: use only [I] and [R], and under \"What the texts say\" write "
               "\"No passage in the corpus matched.\"")

_DEVA = re.compile(r"[ऀ-ॿ]")
# A line that closes a verse: "(46)" in the English, "॥ ४६ ॥" / "|| 46 ||" / "। ४६ ।" in the Sanskrit.
_VERSE_END = re.compile(r"(?:\(\s*[0-9०-९]{1,3}\s*\)|[।॥|]+\s*[0-9०-९]{1,3}\s*[।॥|]*)[\s.,;:]*$")


def parse_observation(raw: str) -> dict:
    m_text = re.search(r"(?is)TEXT\s*:\s*(.*?)(?:\n\s*\**DESCRIPTION\s*\**\s*:|$)", raw)
    m_desc = re.search(r"(?is)DESCRIPTION\s*:\s*(.*)$", raw)
    text = (m_text.group(1) if m_text else raw).strip().strip("*").strip()
    if re.fullmatch(r"(?i)\W*none\W*", text):
        text = ""
    return {"text": text, "description": (m_desc.group(1).strip().strip("*").strip() if m_desc else "")}


def observe(llm, image, max_new_tokens: int = 1500) -> dict:
    out = llm.generate(llm.image_messages(OBSERVE_SYSTEM, OBSERVE_PROMPT, image), max_new_tokens=max_new_tokens)
    return {**parse_observation(out["text"]), "raw": out["text"], "seconds": out["seconds"],
            "prompt_tokens": out["prompt_tokens"], "new_tokens": out["new_tokens"],
            "hit_max_tokens": out["hit_max_tokens"]}


def _script(line: str) -> str:
    deva = len(_DEVA.findall(line))
    return "deva" if deva > sum(c.isalpha() for c in line) - deva else "latin"


def _letters(text: str) -> int:
    return sum(c.isalpha() or bool(_DEVA.match(c)) for c in text)


def segments(text: str, max_lines: int = 4, min_letters: int = 25) -> list[str]:
    """Verse-sized pieces of text read from an image, in reading order. Pieces with fewer than `min_letters`
    letters (running heads, page numbers, a lone footnote mark) are dropped; words hyphenated across a line
    break are rejoined."""
    pieces, cur, cur_script = [], [], None

    def flush():
        if cur:
            pieces.append(re.sub(r"(\w)- (\w)", r"\1\2", " ".join(cur)))
            cur.clear()

    for line in (l.strip() for l in text.splitlines()):
        if not line:
            flush()
            continue
        script = _script(line) if _letters(line) else cur_script
        if cur and (script != cur_script or len(cur) >= max_lines):
            flush()
        cur.append(line)
        cur_script = script
        if _VERSE_END.search(line):
            flush()
    flush()
    return [p for p in pieces if _letters(p) >= min_letters]


def match_image_text(text: str, searcher, min_score: float) -> list[dict]:
    """Search each piece on its own; keep its best passage when the reranker score reaches `min_score`.
    References in the image text ("BG 2.47") are not resolved: a printed reference is not a match."""
    matches = []
    for piece in segments(text):
        res = searcher.search(piece, top_k=1, use_references=False)
        cand = (res["hits"] or res.get("candidates") or [None])[0]
        score = res["top_rerank_score"]
        matches.append({"piece": piece, "id": cand["id"] if cand else None, "score": score,
                        "matched": bool(cand) and score is not None and score >= min_score, "hit": cand})
    return matches


def gather_evidence(question: str, observation: dict, searcher, top_k: int = 5, max_passages: int = 8,
                    min_match: float = 0.5) -> dict:
    """Matched passages first (in the order they appear in the image), then the question's own passages."""
    matches = match_image_text(observation["text"], searcher, min_match)
    hits, seen = [], set()
    for m in matches:
        if m["matched"] and m["id"] not in seen and len(hits) < max_passages:
            hits.append(m["hit"])
            seen.add(m["id"])
    q = searcher.search(question, top_k=top_k)
    for h in q["hits"]:
        if h["id"] not in seen and len(hits) < max_passages:
            hits.append(h)
            seen.add(h["id"])
    scores = [s for s in [q["top_rerank_score"]] + [m["score"] for m in matches] if s is not None]
    return {"hits": hits, "matches": matches, "question_gated": q["gated"],
            "top_rerank_score": max(scores) if scores else None}


def build_image_messages(question: str, observation: dict, hits: list[dict],
                         matches: list[dict] | None = None) -> tuple[str, str]:
    seen = observation["text"] or "(no readable text)"
    number = {h["id"]: k for k, h in enumerate(hits, start=1)}
    lines = []
    for m in matches or []:
        piece = m["piece"] if len(m["piece"]) <= 70 else m["piece"][:67] + "..."
        target = (f"[S{number[m['id']]}] {m['id']} (match score {m['score']:.2f})"
                  if m["matched"] and m["id"] in number else "no passage")
        lines.append(f'- "{piece}" -> {target}')
    matched = "\n".join(lines) or "- (no text was read from the image)"
    passages = f"Source passages:\n\n{format_evidence(hits)}" if hits else NO_PASSAGES
    user = (f"Image observations [I]:\nText read from the image:\n{seen}\nDescription: {observation['description']}"
            f"\n\nImage text matched to passages (by search):\n{matched}\n\n{passages}\n\nQuestion: {question}")
    return SYSTEM_PROMPT + IMAGE_RULES, user


def answer_image_question(image, question: str, searcher, llm, top_k: int = 5, max_new_tokens: int = 700,
                          max_passages: int = 8, min_match: float = 0.5) -> dict:
    t0 = time.perf_counter()
    obs = observe(llm, image)
    ev = gather_evidence(question, obs, searcher, top_k=top_k, max_passages=max_passages, min_match=min_match)
    hits = ev["hits"]           # may be empty: the answer can still describe the image, cited [I]
    system, user = build_image_messages(question, obs, hits, ev["matches"])
    out = llm.generate(llm.messages(system, user), max_new_tokens=max_new_tokens)
    return {"question": question, "observation": {k: obs[k] for k in ("text", "description", "seconds",
                                                                     "new_tokens", "hit_max_tokens")},
            "matches": [{k: m[k] for k in ("piece", "id", "score", "matched")} for m in ev["matches"]],
            "gated": not hits, "top_rerank_score": ev["top_rerank_score"],
            "evidence": [h["id"] for h in hits], "text": out["text"],
            "llm": {k: v for k, v in out.items() if k not in ("text", "thinking")},
            "check": check(out["text"], len(hits)), "total_s": round(time.perf_counter() - t0, 1)}
