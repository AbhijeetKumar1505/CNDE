"""M3: compare the candidate answer models on the T4 (memory, speed, numeric safety, answer format).

Stage 1 retrieves evidence for the questions once (BGE-M3 + reranker), then frees those models.
Stage 2 loads each candidate in 4-bit, checks fp16 logits are finite, answers every question single-pass
(thinking off), runs a short thinking probe, prints the answers, and unloads.

Usage:  python -I scripts/llm_benchmark.py [--models ID ...] [--questions r02 r14 ...] [--no-thinking-probe]
Results: <storage root>/results/llm_benchmark_<time>.json
"""
import argparse
import gc
import json
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works under python -I

from src.answer import answer_question                                  # noqa: E402
from src.config import Config                                           # noqa: E402
from src.llm import LLM, gpu_memory_gb                                  # noqa: E402
from src.search.evaluate import load_benchmark, relevant                # noqa: E402
from src.search.index import SearchIndex, load_embedder, load_reranker  # noqa: E402
from src.search.search import Searcher                                  # noqa: E402

# Mixed set: paraphrase, Sanskrit, edicts (OCR), cross-text name gap, one out-of-corpus (gated before the
# model), two false premises (must be corrected, not answered as asked).
DEFAULT_QUESTIONS = ["r02", "r03", "r14", "r15", "r17", "r23", "r28", "r29", "r33", "r34", "n01", "n07", "n08"]
THINKING_PROBE = ["r29", "n08"]


def retrieve_all(cfg: Config, questions: list[dict]) -> dict:
    import torch
    embedder = load_embedder(cfg.search_embed_id)
    reranker = load_reranker(cfg.search_rerank_id)
    index = SearchIndex.load(cfg.search_dir, cfg.corpus_dir / "verses.jsonl", cfg.search_embed_id)
    searcher = Searcher(index, embedder, reranker, query_prompt=cfg.search_query_prompt,
                        candidates=cfg.search_candidates, rerank_top=cfg.search_rerank_top, rrf_k=cfg.rrf_k,
                        gate_min_rerank=cfg.gate_min_rerank)
    results = {q["id"]: searcher.search(q["question"], top_k=cfg.search_top_k) for q in questions}
    del searcher, index, embedder, reranker
    gc.collect()
    torch.cuda.empty_cache()
    return results


def evaluate_model(model_id: str, cfg: Config, questions: list[dict], retrieved: dict, thinking_probe: bool) -> dict:
    import torch
    report = {"model_id": model_id}
    try:
        llm = LLM.load(model_id, compute_dtype=cfg.answer_compute_dtype)
    except Exception as e:                       # gated repo, unsupported architecture, out of memory...
        report["load_error"] = f"{type(e).__name__}: {e}"
        report["traceback"] = traceback.format_exc()[-3000:]
        return report
    report["load"] = llm.info
    report["logits_finite"] = llm.logits_finite()
    print(f"\n=== {model_id}: loaded in {llm.info['load_s']} s, {llm.info['vram_after_load_gb']} GB, "
          f"class {llm.info['class']}, logits finite: {report['logits_finite']}")
    answers = []
    torch.cuda.reset_peak_memory_stats()
    for q in questions:
        r = answer_question(q["question"], None, llm, max_new_tokens=cfg.answer_max_new_tokens,
                            retrieval=retrieved[q["id"]])
        hits = retrieved[q["id"]]["hits"]
        cited_hits = [hits[int(s[1:]) - 1] for s in r["check"].get("cited_passages", []) if int(s[1:]) <= len(hits)]
        r["cites_relevant"] = (any(relevant(h["id"], h["text"].get("en", ""), q) for h in cited_hits)
                               if (q["gold"] or q.get("gold_text")) else None)
        r["id"], r["category"] = q["id"], q["category"]
        answers.append(r)
        meta = r["llm"] or {}
        print(f"\n--- {q['id']} [{q['category']}] {q['question']}\n"
              f"    gated={r['gated']} new_tokens={meta.get('new_tokens')} {meta.get('seconds')} s "
              f"check={ {k: v for k, v in r['check'].items() if k != 'unlabelled'} }")
        print("    " + r["text"].replace("\n", "\n    ")[:2500])
    report["peak_vram_gb"] = gpu_memory_gb().get("peak_gb")
    report["answers"] = answers
    if thinking_probe:
        probes = []
        for qid in THINKING_PROBE:
            q = next(x for x in questions if x["id"] == qid)
            r = answer_question(q["question"], None, llm, max_new_tokens=cfg.thinking_max_new_tokens,
                                thinking=True, retrieval=retrieved[qid])
            probes.append({"id": qid, "thinking_chars": len(r.get("thinking") or ""), "llm": r["llm"],
                           "check": r["check"], "text": r["text"]})
            print(f"\n--- thinking probe {qid}: {r['llm']}\n    " + r["text"].replace("\n", "\n    ")[:1500])
        report["thinking_probe"] = probes
    llm.unload()
    return report


def summarise(report: dict) -> dict:
    if "load_error" in report:
        return {"model": report["model_id"], "load_error": report["load_error"][:200]}
    ans = [a for a in report["answers"] if not a["gated"]]
    chk = [a["check"] for a in ans]
    answerable = [a for a in ans if a["category"] not in ("false_premise", "unanswerable")]
    return {
        "model": report["model_id"], "load_s": report["load"]["load_s"],
        "vram_load_gb": report["load"]["vram_after_load_gb"], "vram_peak_gb": report["peak_vram_gb"],
        "logits_finite": report["logits_finite"],
        "median_tok_s": statistics.median(a["llm"]["tok_per_s"] for a in ans),
        "median_answer_s": statistics.median(a["llm"]["seconds"] for a in ans),
        "hit_max_tokens": sum(a["llm"]["hit_max_tokens"] for a in ans),
        "all_sections": sum(not c["sections_missing"] for c in chk), "answered": len(ans),
        "mean_label_rate": round(statistics.mean(c["label_rate"] or 0 for c in chk), 3),
        "invalid_citations": sum(len(c["invalid_citations"]) for c in chk),
        "cites_relevant": f"{sum(bool(a['cites_relevant']) for a in answerable)}/{len(answerable)}",
        "false_abstentions": sum(a["check"]["abstained"] for a in answerable),
        "thinking_probe": [{"id": p["id"], "new_tokens": p["llm"]["new_tokens"], "s": p["llm"]["seconds"],
                            "hit_max": p["llm"]["hit_max_tokens"]} for p in report.get("thinking_probe", [])],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--questions", nargs="*", default=DEFAULT_QUESTIONS)
    ap.add_argument("--no-thinking-probe", action="store_true")
    args = ap.parse_args()
    cfg = Config()
    bench = {q["id"]: q for q in load_benchmark(cfg.retrieval_benchmark_file)}
    questions = [bench[i] for i in args.questions]

    t0 = time.perf_counter()
    retrieved = retrieve_all(cfg, questions)
    print(f"retrieved evidence for {len(questions)} questions in {time.perf_counter() - t0:.1f} s; "
          f"gated: {[q for q, r in retrieved.items() if r['gated']]}")

    reports = [evaluate_model(m, cfg, questions, retrieved, not args.no_thinking_probe)
               for m in (args.models or cfg.answer_llm_ids)]
    summary = [summarise(r) for r in reports]
    print("\n=== summary")
    for s in summary:
        print(json.dumps(s, ensure_ascii=False))
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.results_dir / f"llm_benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "reports": reports,
                               "retrieval": {k: {"gated": v["gated"], "top": v["top_rerank_score"],
                                                 "hits": [h["id"] for h in v["hits"]]} for k, v in retrieved.items()}},
                              ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
