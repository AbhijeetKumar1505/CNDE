"""Build (or load) the search index and run the retrieval benchmark across search modes.

Usage:  python -I scripts/retrieval_benchmark.py [--embed-id ID] [--rerank-id ID | --no-rerank] [--rebuild]
Defaults come from src/config.py (BGE-M3 + bge-reranker-v2-m3). Results are saved as JSON under
<storage root>/results/.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works under python -I

from src.config import Config                                                   # noqa: E402
from src.search.evaluate import check_benchmark, gate_calibration, load_benchmark, run  # noqa: E402
from src.search.index import SearchIndex, load_embedder, load_records, load_reranker   # noqa: E402
from src.search.search import Searcher                                          # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embed-id")
    ap.add_argument("--query-prompt", help="query instruction for embedders that need one")
    ap.add_argument("--rerank-id")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    if args.embed_id:
        cfg.search_embed_id = args.embed_id
    if args.query_prompt is not None:
        cfg.search_query_prompt = args.query_prompt
    corpus = cfg.corpus_dir / "verses.jsonl"
    questions = load_benchmark(cfg.retrieval_benchmark_file)
    problems = check_benchmark(questions, load_records(corpus))
    print(f"benchmark: {len(questions)} questions, {len(problems)} gold problems")
    if problems:
        raise SystemExit("\n".join(problems))

    t0 = time.perf_counter()
    embedder = load_embedder(cfg.search_embed_id)
    print(f"embedder {cfg.search_embed_id} loaded in {time.perf_counter() - t0:.1f} s on {embedder.device}")
    if (cfg.search_dir / "meta.json").exists() and not args.rebuild:
        index = SearchIndex.load(cfg.search_dir, corpus, cfg.search_embed_id)
    else:
        index = SearchIndex.build(corpus, embedder, cfg.search_embed_id)
        index.save(cfg.search_dir)
    print("index:", index.meta)

    reranker = None
    modes = ["dense", "lexical", "hybrid"]
    if not args.no_rerank:
        rerank_id = args.rerank_id or cfg.search_rerank_id
        t1 = time.perf_counter()
        reranker = load_reranker(rerank_id)
        print(f"reranker {rerank_id} loaded in {time.perf_counter() - t1:.1f} s")
        modes += ["dense_rerank", "hybrid_rerank", "hybrid_rerank_rrf"]
    searcher = Searcher(index, embedder, reranker, query_prompt=cfg.search_query_prompt,
                        candidates=cfg.search_candidates, rerank_top=cfg.search_rerank_top, rrf_k=cfg.rrf_k)

    searcher.search("warm-up query", mode=modes[-1])          # first call pays CUDA/kernel start-up
    result = run(searcher, questions, modes)
    if reranker is not None:   # the gate score is the same in both modes (top reranker probability)
        result["gate"] = gate_calibration(result["per_question"]["hybrid_rerank"], questions)

    print(f"\n{'mode':<15}" + "".join(f"{k:>11}" for k in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "median_ms")))
    for mode, m in result["per_mode"].items():
        print(f"{mode:<15}" + "".join(f"{m[k]:>11}" for k in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "median_ms")))
    print("\nrecall@5 by category:")
    for mode, m in result["per_mode"].items():
        print(f"  {mode:<15}", {c: v["recall@5"] for c, v in m["by_category"].items()})
    print("reference resolver:", result.get("reference_resolver"))
    if "gate" in result:
        print("gate:", json.dumps(result["gate"]))
    for mode in modes[2:]:
        rows = result["per_question"][mode]
        misses = [(r["id"], r["top10"][:3]) for r in rows
                  if r["category"] not in ("unanswerable", "false_premise", "reference") and (r["rank"] or 99) > 5]
        print(f"\nnot in top 5 with {mode}:", misses)

    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.results_dir / f"retrieval_benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"embed_id": cfg.search_embed_id, "rerank_id": None if reranker is None else rerank_id,
                               "index": index.meta, **result}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
