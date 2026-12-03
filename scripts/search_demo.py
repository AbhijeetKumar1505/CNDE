"""Search the corpus with the default pipeline and print the top passages for each question.

Usage:  python -I scripts/search_demo.py "question one" "question two" [--mode hybrid_rerank] [--k 5]
Runs in its own process so the notebook never imports the ML libraries (see pilot.ipynb, section 3).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works under python -I

from src.config import Config                                            # noqa: E402
from src.search.index import SearchIndex, load_embedder, load_reranker   # noqa: E402
from src.search.search import MODES, Searcher                            # noqa: E402

DEFAULT_QUESTIONS = ["What did Ashoka say about his conquest of Kalinga?",
                     "What does Krishna say about action and its fruits?",
                     "Which god slew Vritra?",
                     "Who founded the Mughal empire?"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("questions", nargs="*", default=DEFAULT_QUESTIONS)
    ap.add_argument("--mode", default="hybrid_rerank", choices=MODES)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    cfg = Config()
    embedder = load_embedder(cfg.search_embed_id)
    reranker = load_reranker(cfg.search_rerank_id) if "rerank" in args.mode else None
    index = SearchIndex.load(cfg.search_dir, cfg.corpus_dir / "verses.jsonl", cfg.search_embed_id)
    searcher = Searcher(index, embedder, reranker, query_prompt=cfg.search_query_prompt,
                        candidates=cfg.search_candidates, rerank_top=cfg.search_rerank_top, rrf_k=cfg.rrf_k,
                        gate_min_rerank=cfg.gate_min_rerank)
    searcher.search("warm-up", mode=args.mode)
    for q in args.questions:
        res = searcher.search(q, mode=args.mode, top_k=args.k)
        print(f"\nQ: {q}\n   top reranker score {res['top_rerank_score']} | gated: {res['gated']} "
              f"(threshold {cfg.gate_min_rerank}) | {res['total_ms']} ms")
        for h in res["hits"] or res["candidates"] or []:
            text = h["text"].get("en") or next(iter(h["text"].values()))
            print(f"  {h['rank']}. [{h['id']}] ({h['via']}, {h['rerank_score']}) {text[:160]}")


if __name__ == "__main__":
    main()
