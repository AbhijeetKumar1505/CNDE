"""Retrieval benchmark: gold checks, Recall@k / MRR per search mode, and gate calibration.

A retrieved record matches a gold entry when its id equals it or extends it as a prefix: 'RV 10.90' matches
'RV 10.90.12', 'BG 11' matches 'BG 11.9', 'Ashoka RE XII (Girnar)' matches its sections.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from .text import fold

KS = (1, 3, 5, 10)


def load_benchmark(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def matches(record_id: str, gold: list[str]) -> bool:
    return any(record_id == g or record_id.startswith(g + ".") or record_id.startswith(g + " ") for g in gold)


def check_benchmark(questions: list[dict], records: list[dict]) -> list[str]:
    """Every gold entry must exist, and each expected phrase must occur in some gold record."""
    problems = []
    for q in questions:
        gold_records = [r for r in records if matches(r["id"], q["gold"])]
        for g in q["gold"]:
            if not any(matches(r["id"], [g]) for r in gold_records):
                problems.append(f"{q['id']}: gold '{g}' matches no record")
        for phrase in q["expect"]:
            if not any(fold(phrase) in fold(" ".join(r["text"].values())) for r in gold_records):
                problems.append(f"{q['id']}: '{phrase}' not found in its gold records")
    return problems


def first_gold_rank(hit_ids: list[str], gold: list[str]) -> int | None:
    return next((rank for rank, rid in enumerate(hit_ids, start=1) if matches(rid, gold)), None)


def run(searcher, questions: list[dict], modes: list[str], depth: int = 10) -> dict:
    """Ranker comparison without the reference resolver (it would answer the 'reference' questions by
    construction); the resolver is measured separately on those questions."""
    out = {"per_mode": {}, "per_question": {}}
    answerable = [q for q in questions if q["gold"] and q["category"] != "reference"]
    for mode in modes:
        rows = []
        for q in questions:
            res = searcher.search(q["question"], mode=mode, top_k=depth, use_references=False)
            ids = [h["id"] for h in (res["hits"] or res["candidates"] or [])]
            rows.append({"id": q["id"], "category": q["category"], "rank": first_gold_rank(ids, q["gold"]) if q["gold"] else None,
                         "top_rerank_score": res["top_rerank_score"], "ms": res["total_ms"], "top3": ids[:3]})
        ranks = [r["rank"] for r, q in zip(rows, questions) if q in answerable]
        metrics = {f"recall@{k}": round(sum(r is not None and r <= k for r in ranks) / len(ranks), 3) for k in KS}
        metrics["mrr@10"] = round(sum(1 / r for r in ranks if r) / len(ranks), 3)
        metrics["median_ms"] = round(statistics.median(r["ms"] for r in rows), 1)
        by_cat = {}
        for cat in sorted({q["category"] for q in answerable}):
            cr = [r["rank"] for r, q in zip(rows, questions) if q in answerable and q["category"] == cat]
            by_cat[cat] = {"n": len(cr), "recall@5": round(sum(r is not None and r <= 5 for r in cr) / len(cr), 3)}
        metrics["by_category"] = by_cat
        out["per_mode"][mode] = metrics
        out["per_question"][mode] = rows
    refs = [q for q in questions if q["category"] == "reference"]
    if refs:
        ok = 0
        for q in refs:
            res = searcher.search(q["question"], mode=modes[0], top_k=1, use_references=True)
            ok += bool(res["hits"]) and matches(res["hits"][0]["id"], q["gold"])
        out["reference_resolver"] = {"n": len(refs), "top1_correct": ok}
    return out


def gate_calibration(rows: list[dict], questions: list[dict]) -> dict:
    """Top reranker probability for answerable vs out-of-corpus questions, and the threshold that best
    separates them (ties broken towards fewer false abstentions)."""
    cat = {q["id"]: q["category"] for q in questions}
    pos = sorted(r["top_rerank_score"] for r in rows if cat[r["id"]] not in ("unanswerable", "false_premise", "reference"))
    neg = sorted(r["top_rerank_score"] for r in rows if cat[r["id"]] == "unanswerable")
    fp = sorted(r["top_rerank_score"] for r in rows if cat[r["id"]] == "false_premise")
    best = None
    for t in sorted(set(pos + neg)):
        false_abstain = sum(s < t for s in pos)
        caught = sum(s < t for s in neg)
        score = (caught / len(neg)) - (false_abstain / len(pos))
        if best is None or score > best[0] or (score == best[0] and false_abstain < best[2]):
            best = (score, t, false_abstain, caught)
    return {"answerable_min": pos[0], "answerable_median": statistics.median(pos),
            "unanswerable_max": neg[-1], "unanswerable_scores": neg, "false_premise_scores": fp,
            "best_threshold": best[1], "false_abstentions_at_best": best[2], "unanswerable_caught_at_best": best[3],
            "n_answerable": len(pos), "n_unanswerable": len(neg)}
