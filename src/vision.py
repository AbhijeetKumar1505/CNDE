"""Questions about a user's image (a manuscript or book page, an inscription, a sculpture).

1. observe: the answer model reads the image once: the text it can see (original script) and a short
   description of what is visible. Both are perception, not fact: cited as [I] and treated as unverified.
2. retrieve: the question plus the text read from the image is the search query, so Devanagari read off a
   page reaches the Sanskrit n-gram ranker and the English reaches dense/BM25.
3. answer: the usual labelled prompt with an "Image observations" block before the passages. The image is not
   sent again: the second call is text-only (less memory, and the model cannot quietly re-read the image).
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
   reading errors. Cite it as [I]; it is not a source passage. Identify the text in the image only by matching
   it against the passages, and say so when no passage matches. In this task a sentence may end with [I]."""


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


def retrieval_query(question: str, observation: dict, max_chars: int = 800) -> str:
    return f"{question}\n{observation['text'][:max_chars]}".strip()


def build_image_messages(question: str, observation: dict, hits: list[dict]) -> tuple[str, str]:
    seen = observation["text"] or "(no readable text)"
    passages = format_evidence(hits) if hits else "(no passage in the corpus matched)"
    user = (f"Image observations [I]:\nText read from the image:\n{seen}\nDescription: {observation['description']}"
            f"\n\nSource passages:\n\n{passages}\n\nQuestion: {question}")
    return SYSTEM_PROMPT + IMAGE_RULES, user


def answer_image_question(image, question: str, searcher, llm, top_k: int = 5, max_new_tokens: int = 700) -> dict:
    t0 = time.perf_counter()
    obs = observe(llm, image)
    res = searcher.search(retrieval_query(question, obs), top_k=top_k)
    hits = res["hits"]          # empty when gated: the answer can still describe the image, cited [I]
    system, user = build_image_messages(question, obs, hits)
    out = llm.generate(llm.messages(system, user), max_new_tokens=max_new_tokens)
    return {"question": question, "observation": {k: obs[k] for k in ("text", "description", "seconds",
                                                                     "new_tokens", "hit_max_tokens")},
            "gated": res["gated"], "top_rerank_score": res["top_rerank_score"],
            "evidence": [h["id"] for h in hits], "text": out["text"],
            "llm": {k: v for k, v in out.items() if k not in ("text", "thinking")},
            "check": check(out["text"], len(hits)), "total_s": round(time.perf_counter() - t0, 1)}
