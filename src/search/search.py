"""Query time: explicit references first, then dense + BM25 rankings fused by Reciprocal Rank Fusion,
reranked by a cross-encoder whose score drives the "no relevant evidence" gate.

RRF(d) = sum over rankers r of 1 / (k + rank_r(d)), k = 60. It uses ranks only, so it combines rankers whose
scores are on different scales (cosine vs BM25), but its value says nothing about relevance; the gate
therefore uses the reranker's probability, never the RRF score.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict

from .index import SearchIndex, rerank_text, resolve_references
from .text import fold, tokens

# *_rerank: the reranker's order replaces the fused order. hybrid_rerank_rrf: the reranker's order is fused
# (RRF) with the hybrid order, so an exact lexical match the reranker underrates is not pushed out.
MODES = ("dense", "lexical", "hybrid", "dense_rerank", "hybrid_rerank", "hybrid_rerank_rrf")


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            scores[i] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class Searcher:
    def __init__(self, index: SearchIndex, embedder, reranker=None, *, query_prompt: str = "",
                 candidates: int = 50, rerank_top: int = 30, rrf_k: int = 60, gate_min_rerank: float | None = None):
        self.index, self.embedder, self.reranker = index, embedder, reranker
        self.query_prompt = query_prompt
        self.candidates, self.rerank_top, self.rrf_k = candidates, rerank_top, rrf_k
        self.gate_min_rerank = gate_min_rerank

    # ---- individual rankers: each returns indices, best first
    def dense(self, question: str, n: int) -> list[int]:
        q = self.embedder.encode([question], prompt=self.query_prompt or None, normalize_embeddings=True,
                                 convert_to_numpy=True).astype("float32")
        _, idx = self.index.faiss.search(q, n)
        return [int(i) for i in idx[0] if i >= 0]

    def words(self, question: str, n: int) -> list[int]:
        return [i for i, _ in self.index.bm25_words.search(tokens(question), n)]

    def sanskrit_terms(self, question: str) -> list[str]:
        """Query words that are not English-translation vocabulary (or are Devanagari): treated as Sanskrit."""
        words = [w for w in fold(question).replace("-", " ").split() if w.isalpha()]
        return [w for w in words if len(w) >= 4 and not set(tokens(w)) & self.index.english_vocab]

    def sanskrit(self, question: str, n: int) -> list[int]:
        from .text import sanskrit_ngrams
        terms = self.sanskrit_terms(question)
        if not terms:
            return []
        return [i for i, _ in self.index.bm25_sanskrit.search(sanskrit_ngrams("".join(terms)), n)]

    def rerank(self, question: str, candidates: list[int]) -> list[tuple[int, float]]:
        import torch
        pairs = [(question, rerank_text(self.index.records[i])) for i in candidates]
        logits = self.reranker.predict(pairs, batch_size=16, activation_fn=torch.nn.Identity(),
                                       convert_to_numpy=True)
        scored = [(i, _sigmoid(float(s))) for i, s in zip(candidates, logits)]
        return sorted(scored, key=lambda kv: -kv[1])

    # ---- full pipeline
    def search(self, question: str, mode: str = "hybrid_rerank", top_k: int = 5, use_references: bool = True) -> dict:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        t0 = time.perf_counter()
        n = self.candidates
        rankings, used = [], []
        if mode.startswith(("dense", "hybrid")):
            rankings.append(self.dense(question, n)); used.append("dense")
        if mode.startswith(("lexical", "hybrid")):
            rankings.append(self.words(question, n)); used.append("bm25_words")
            sa = self.sanskrit(question, n)
            if sa:
                rankings.append(sa); used.append("bm25_sanskrit")
        fused = rankings[0] if len(rankings) == 1 else [i for i, _ in rrf(rankings, self.rrf_k)]
        t_retrieve = time.perf_counter() - t0
        rerank_scores: dict[int, float] = {}
        if "rerank" in mode:
            pool = fused[:self.rerank_top]
            reranked = self.rerank(question, pool)
            rerank_scores = dict(reranked)
            order = [i for i, _ in reranked]
            if mode == "hybrid_rerank_rrf":
                order = [i for i, _ in rrf([pool, order], self.rrf_k)]
        else:
            order = fused
        references = resolve_references(question, self.index) if use_references else []
        final = references + [i for i in order if i not in references]
        top_score = max(rerank_scores.values()) if rerank_scores else None
        gated = (not references and self.gate_min_rerank is not None and top_score is not None
                 and top_score < self.gate_min_rerank)
        hits = []
        for rank, i in enumerate(final[:top_k], start=1):
            r = self.index.records[i]
            hits.append({"rank": rank, "id": r["id"], "work": r["work"], "division": r["division"],
                         "via": "reference" if i in references else mode,
                         "rerank_score": round(rerank_scores[i], 4) if i in rerank_scores else None,
                         "text": r["text"], "flags": r["flags"], "source": r["source"],
                         "speaker": r.get("speaker"), "index": i})
        return {"question": question, "mode": mode, "rankers": used, "references": len(references),
                "top_rerank_score": round(top_score, 4) if top_score is not None else None,
                "gated": gated, "hits": [] if gated else hits, "candidates": hits if gated else None,
                "retrieve_ms": round(1000 * t_retrieve, 1),
                "total_ms": round(1000 * (time.perf_counter() - t0), 1)}
