"""M4: OCR bake-off on the proofread Besant pages (build them first with scripts/build_ocr_testset.py).

Engines:
  tesseract       Tesseract with the system models (apt packages tesseract-ocr-san / -eng): "eng+san"
  tesseract_best  the same with the official tessdata_best models (downloaded once to <root>/ocr/tessdata_best)
  qwen            the answer model (Qwen3.5-4B, 4-bit) reading the page image
  gemma           Gemma 4 E4B (optional: slower, 9 GB)

CER is pooled over pages (total edits / total reference characters), overall and for the Devanagari and the
Latin parts separately. Usage:  python -I scripts/ocr_benchmark.py [--engines tesseract tesseract_best qwen]
"""
import argparse
import gc
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works under python -I

from src.config import Config                                # noqa: E402
from src.corpus.http import http_get                         # noqa: E402
from src.ocr import cer_report, tesseract_page, vlm_page     # noqa: E402

TESSDATA_BEST = "https://github.com/tesseract-ocr/tessdata_best/raw/main/{lang}.traineddata"
VLM_IDS = {"qwen": "Qwen/Qwen3.5-4B", "gemma": "google/gemma-4-E4B-it"}


def ensure_tessdata_best(target: Path, langs=("eng", "san")) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        f = target / f"{lang}.traineddata"
        if not f.exists():
            f.write_bytes(http_get(TESSDATA_BEST.format(lang=lang), timeout=300))
    return target


def run_engine(engine: str, pages: list[dict], cfg: Config) -> list[dict]:
    from PIL import Image
    rows = []
    llm = None
    if engine in VLM_IDS:
        from src.llm import LLM
        llm = LLM.load(VLM_IDS[engine], compute_dtype=cfg.answer_compute_dtype)
        print(f"  {engine}: loaded {llm.info['model_id']} in {llm.info['load_s']} s, {llm.info['vram_after_load_gb']} GB")
    tessdata = ensure_tessdata_best(cfg.root / "ocr" / "tessdata_best") if engine == "tesseract_best" else None
    for p in pages:
        image = Image.open(p["image"]).convert("RGB")
        if llm is not None:
            out = vlm_page(llm, image)
        else:
            out = tesseract_page(image, lang="eng+san", tessdata_dir=str(tessdata) if tessdata else None)
        rep = cer_report(p["gt"], out["text"])
        rows.append({"page": p["page"], **rep, "seconds": out["seconds"], "text": out["text"],
                     **({"new_tokens": out["new_tokens"], "hit_max_tokens": out["hit_max_tokens"]} if llm else {})})
        print(f"  {engine} page {p['page']:>3}: CER {rep['cer_all']:.3f} (deva {rep['cer_deva']}, latin "
              f"{rep['cer_latin']}) {out['seconds']} s")
    if llm is not None:
        llm.unload()
        del llm
        gc.collect()
    return rows


def pooled(rows: list[dict]) -> dict:
    def rate(key):
        refs = sum(r[f"ref_{key}"] for r in rows)
        return round(sum(r[f"edits_{key}"] for r in rows) / refs, 4) if refs else None
    return {"cer": rate("all"), "cer_deva": rate("deva"), "cer_latin": rate("latin"),
            "median_page_cer": round(statistics.median(r["cer_all"] for r in rows), 4),
            "worst_page": max(rows, key=lambda r: r["cer_all"])["page"],
            "sec_per_page": round(statistics.median(r["seconds"] for r in rows), 1),
            "pages": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engines", nargs="*", default=["tesseract", "tesseract_best", "qwen"])
    args = ap.parse_args()
    cfg = Config()
    testset = cfg.root / "ocr" / "testset"
    manifest = json.loads((testset / "manifest.json").read_text(encoding="utf-8"))
    pages = [{"page": p["page"], "image": testset / f"page_{p['page']:03d}.jpg",
              "gt": (testset / f"page_{p['page']:03d}.txt").read_text(encoding="utf-8")} for p in manifest["pages"]]
    print(f"{len(pages)} pages, {sum(len(p['gt']) for p in pages)} reference characters")

    results, summary = {}, {}
    for engine in args.engines:
        t0 = time.perf_counter()
        try:
            results[engine] = run_engine(engine, pages, cfg)
            summary[engine] = {**pooled(results[engine]), "total_s": round(time.perf_counter() - t0, 1)}
        except Exception as e:                 # missing binary, failed download, out of memory...
            summary[engine] = {"error": f"{type(e).__name__}: {e}"}
            print(f"  {engine} failed: {summary[engine]['error']}")

    print(f"\n{'engine':<16}{'CER':>8}{'CER deva':>10}{'CER latin':>11}{'median pg':>11}{'s/page':>8}  worst page")
    for engine, s in summary.items():
        if "error" in s:
            print(f"{engine:<16}  {s['error'][:90]}")
        else:
            print(f"{engine:<16}{s['cer']:>8}{s['cer_deva']:>10}{s['cer_latin']:>11}{s['median_page_cer']:>11}"
                  f"{s['sec_per_page']:>8}  {s['worst_page']}")
    demo = next((p["page"] for p in manifest["pages"] if p["demo"]), None)
    for engine, rows in results.items():
        r = next((x for x in rows if x["page"] == demo), None)
        if r:
            print(f"\n--- {engine} on the demo page {demo} (CER {r['cer_all']}):\n{r['text'][:1200]}")
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.results_dir / f"ocr_benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "pages": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
