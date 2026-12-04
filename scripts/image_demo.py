"""Ask questions about images: read the image, search the corpus with what was read, answer with labels.

Usage:
  python -I scripts/image_demo.py                          # two pages from the OCR test set (needs it built)
  python -I scripts/image_demo.py --image PATH --question "What does this inscription say?"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works under python -I

from src.config import Config                                            # noqa: E402
from src.llm import LLM, gpu_memory_gb                                   # noqa: E402
from src.search.index import SearchIndex, load_embedder, load_reranker   # noqa: E402
from src.search.search import Searcher                                   # noqa: E402
from src.vision import answer_image_question                             # noqa: E402


def default_cases(cfg: Config) -> list[tuple[Path, str]]:
    testset = cfg.root / "ocr" / "testset"
    manifest = json.loads((testset / "manifest.json").read_text(encoding="utf-8"))
    demo = next(p["page"] for p in manifest["pages"] if p["demo"])
    other = next(p["page"] for p in manifest["pages"] if not p["demo"] and p["page"] > 100)
    return [(testset / f"page_{demo:03d}.jpg",
             "Which verses are on this page, and what does the verse about action and its fruits teach?"),
            (testset / f"page_{other:03d}.jpg", "What is this page about? Identify the text and the verses.")]


def main() -> None:
    from PIL import Image
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--question", action="append", default=[])
    args = ap.parse_args()
    cfg = Config()
    cases = list(zip(map(Path, args.image), args.question)) if args.image else default_cases(cfg)

    embedder = load_embedder(cfg.search_embed_id)
    reranker = load_reranker(cfg.search_rerank_id)
    index = SearchIndex.load(cfg.search_dir, cfg.corpus_dir / "verses.jsonl", cfg.search_embed_id)
    searcher = Searcher(index, embedder, reranker, query_prompt=cfg.search_query_prompt,
                        candidates=cfg.search_candidates, rerank_top=cfg.search_rerank_top, rrf_k=cfg.rrf_k,
                        gate_min_rerank=cfg.gate_min_rerank)
    llm = LLM.load(cfg.answer_llm_id, compute_dtype=cfg.answer_compute_dtype)
    print(f"answer model {llm.info['model_id']} loaded in {llm.info['load_s']} s; GPU {gpu_memory_gb()}")

    results = []
    for path, question in cases:
        r = answer_image_question(Image.open(path).convert("RGB"), question, searcher, llm,
                                  top_k=cfg.search_top_k, max_new_tokens=cfg.answer_max_new_tokens + 100,
                                  max_passages=cfg.image_max_passages, min_match=cfg.image_match_min_rerank)
        results.append({"image": str(path), **r})
        o = r["observation"]
        matches = "\n".join(f"  {'MATCH' if m['matched'] else 'none '} {m['score'] if m['score'] is not None else '-':<7}"
                            f"{m['id'] or '-':<12} {m['piece'][:70]}" for m in r["matches"])
        print(f"\n=== {path.name}: {question}\n--- read from the image ({o['new_tokens']} tokens, {o['seconds']} s):\n"
              f"{o['text'][:1500]}\n--- description: {o['description']}\n"
              f"--- pieces of the image text searched (match needs reranker >= {cfg.image_match_min_rerank}):\n"
              f"{matches or '  (no text)'}\n--- evidence: {r['evidence']}\n--- answer ({r['llm']['seconds']} s):\n"
              f"{r['text']}\n--- check: { {k: v for k, v in r['check'].items() if k != 'unlabelled'} }  total {r['total_s']} s")
    print("\nGPU:", gpu_memory_gb())
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.results_dir / "image_demo_latest.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
