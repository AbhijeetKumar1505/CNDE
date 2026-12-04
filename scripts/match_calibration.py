"""Calibrate the image-text match threshold (cfg.image_match_min_rerank) on the OCR test pages.

For each of the 20 test pages it takes three versions of the page text: the proofread ground truth, and the
Qwen and Tesseract readings saved by ocr_benchmark.py (latest results/ocr_benchmark_*.json). Each text is cut
into verse-sized pieces (src/vision.segments) and every piece is searched on its own. A piece's best passage is
"right" when that verse is printed on the page: a Gita verse whose English or Sanskrit (start or end) is found
in the page's proofread text. Pieces that are not verses (footnotes, running heads) have no right answer, so any
match they make is wrong.

Prints the reranker scores of right and wrong matches, a threshold table (verses on the pages found vs wrong
passages let in), and the old approach (question + first 800 characters as one query) for comparison.

Usage: python -I scripts/match_calibration.py      (needs the search index from section 6, the test set and
                                                   the OCR results from section 9; no answer model)
"""
import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works under python -I

from src.config import Config                                            # noqa: E402
from src.search.index import SearchIndex, load_embedder, load_reranker   # noqa: E402
from src.search.search import Searcher                                   # noqa: E402
from src.vision import segments                                          # noqa: E402

THRESHOLDS = (0.05, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
OLD_QUESTION = "What is this page about? Identify the text and the verses."


def lines_from_ground_truth(text: str) -> str:
    """The ground truth is one line per page: break it where a reader's lines would end a verse."""
    text = re.sub(r"(\(\d{1,3}\))\s*", r"\1\n", text)
    text = re.sub(r"(॥\s*[०-९]{1,3}\s*॥)\s*", r"\1\n", text)
    return re.sub(r"(?<=[A-Za-z0-9.,;:!?\"')])\s+(?=[ऀ-ॿ])", "\n", text)


def verses_on_page(page_text: str, gita: list[dict]) -> set[str]:
    """Verses printed (wholly or partly) on the page. The English may run over from the previous page, so its
    last 60 characters count; the Sanskrit is matched on its start only, because some half-lines recur in the
    Gita (BG 3.23 and 4.11 end alike)."""
    from rapidfuzz import fuzz
    low = page_text.lower()
    found = set()
    for r in gita:
        en = (r["text"].get("en") or "").lower()
        sa = r["text"].get("sa_deva") or ""
        hit_en = len(en) >= 40 and (fuzz.partial_ratio(en[:120], low) >= 90 or fuzz.partial_ratio(en[-60:], low) >= 90)
        hit_sa = len(sa) >= 30 and fuzz.partial_ratio(sa[:50], page_text) >= 90
        if hit_en or hit_sa:
            found.add(r["id"])
    return found


def pct(values: list[float], q: float):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * len(values)))], 3)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    cfg = Config()
    testset = cfg.root / "ocr" / "testset"
    manifest = json.loads((testset / "manifest.json").read_text(encoding="utf-8"))
    gt = {p["page"]: (testset / f"page_{p['page']:03d}.txt").read_text(encoding="utf-8") for p in manifest["pages"]}
    texts = {"ground_truth": {p: lines_from_ground_truth(t) for p, t in gt.items()}}
    runs = sorted(cfg.results_dir.glob("ocr_benchmark_*.json"))
    if runs:
        saved = json.loads(runs[-1].read_text(encoding="utf-8"))["pages"]
        for engine in ("qwen", "tesseract"):
            if engine in saved:
                texts[engine] = {r["page"]: r["text"] for r in saved[engine]}
        print(f"readings from {runs[-1].name}: {[e for e in texts if e != 'ground_truth']}")
    else:
        print("no OCR results found (run section 9 first): ground truth only")

    embedder = load_embedder(cfg.search_embed_id)
    reranker = load_reranker(cfg.search_rerank_id)
    index = SearchIndex.load(cfg.search_dir, cfg.corpus_dir / "verses.jsonl", cfg.search_embed_id)
    searcher = Searcher(index, embedder, reranker, query_prompt=cfg.search_query_prompt,
                        candidates=cfg.search_candidates, rerank_top=cfg.search_rerank_top, rrf_k=cfg.rrf_k,
                        gate_min_rerank=cfg.gate_min_rerank)
    gita = [r for r in index.records if r["work"] == "Bhagavad Gita"]
    gold = {p: verses_on_page(t, gita) for p, t in gt.items()}
    print(f"{len(gt)} pages, {sum(map(len, gold.values()))} verses printed on them "
          f"({min(map(len, gold.values()))}-{max(map(len, gold.values()))} per page)")

    rows, old = [], []
    t0 = time.perf_counter()
    for source, pages in texts.items():
        for page, text in pages.items():
            for piece in segments(text):
                res = searcher.search(piece, top_k=1, use_references=False)
                best = (res["hits"] or res.get("candidates") or [None])[0]
                deva = len(re.findall(r"[ऀ-ॿ]", piece)) > len(piece) / 3
                rows.append({"source": source, "page": page, "script": "deva" if deva else "latin",
                             "piece": piece[:80], "id": best and best["id"], "score": res["top_rerank_score"],
                             "right": bool(best) and best["id"] in gold[page]})
            if source != "ground_truth":
                res = searcher.search(f"{OLD_QUESTION}\n{text[:800]}", top_k=5)
                ids = [h["id"] for h in (res["hits"] or res["candidates"] or [])]
                old.append({"source": source, "page": page, "gated": res["gated"], "score": res["top_rerank_score"],
                            "found": len(set(ids[:5]) & gold[page]) if not res["gated"] else 0})
    print(f"{len(rows)} pieces searched in {time.perf_counter() - t0:.0f} s")

    print("\nreranker score of each piece's best passage (right = that verse is on the page)")
    print(f"{'source':<13}{'script':<7}{'pieces':>7}{'right':>7}   right: min  p10  median    wrong: median  p90  max")
    for source in texts:
        for script in ("latin", "deva"):
            sel = [r for r in rows if r["source"] == source and r["script"] == script and r["score"] is not None]
            good = [r["score"] for r in sel if r["right"]]
            bad = [r["score"] for r in sel if not r["right"]]
            print(f"{source:<13}{script:<7}{len(sel):>7}{len(good):>7}   {pct(good, 0)!s:>10} {pct(good, .1)!s:>5} "
                  f"{pct(good, .5)!s:>6}    {pct(bad, .5)!s:>13} {pct(bad, .9)!s:>5} {pct(bad, .999)!s:>5}")

    total_gold = sum(map(len, gold.values()))
    print(f"\nthreshold table: verses on the pages found (of {total_gold}) / wrong passages let in")
    print(f"{'threshold':>9}  " + "  ".join(f"{s:>16}" for s in texts))
    for t in THRESHOLDS:
        cells = []
        for source in texts:
            found = wrong = 0
            for page in gt:
                ev = {r["id"] for r in rows if r["source"] == source and r["page"] == page
                      and r["score"] is not None and r["score"] >= t}
                found += len(ev & gold[page])
                wrong += len(ev - gold[page])
            cells.append(f"{found:>4} / {wrong:<4}")
        print(f"{t:>9}  " + "  ".join(f"{c:>16}" for c in cells))

    if old:
        print(f"\nold approach (question + first 800 characters as one query, top 5, gate {cfg.gate_min_rerank}):")
        for source in sorted({o["source"] for o in old}):
            sel = [o for o in old if o["source"] == source]
            print(f"  {source:<10} gated {sum(o['gated'] for o in sel)}/{len(sel)} pages; verses found "
                  f"{sum(o['found'] for o in sel)}/{total_gold}; top score median "
                  f"{statistics.median(o['score'] for o in sel if o['score'] is not None):.3f}")

    wrong_examples = sorted((r for r in rows if r["source"] == "qwen" and not r["right"]), key=lambda r: -(r["score"] or 0))
    if wrong_examples:
        print("\nhighest-scoring wrong matches (qwen readings):")
        for r in wrong_examples[:8]:
            print(f"  {r['score']:.3f} p{r['page']:<4}{r['id'] or '-':<12}{r['piece'][:70]}")

    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.results_dir / f"match_calibration_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"gold": {p: sorted(g) for p, g in gold.items()}, "pieces": rows, "old": old},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
