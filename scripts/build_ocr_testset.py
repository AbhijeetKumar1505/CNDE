"""Build the OCR test set: proofread pages of Besant's Bhagavad-Gita (1922, public domain) from Wikisource,
each a scan image (Wikimedia Commons) plus its proofread text as ground truth. Pages mix Devanagari verses
and English prose, so one set measures both scripts.

Usage:  python -I scripts/build_ocr_testset.py [--pages 20]
Writes <storage root>/ocr/testset/: page_NNN.jpg, page_NNN.txt (ground truth), manifest.json.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works under python -I

from src.config import Config                                # noqa: E402
from src.corpus.fetch import wikisource_query                # noqa: E402
from src.corpus.http import http_get                         # noqa: E402
from src.ocr import project, wikitext_to_page_text           # noqa: E402

INDEX = "Index:Bhagavad Gita - Annie Besant 4th edition.djvu"
FILE = "File:Bhagavad Gita - Annie Besant 4th edition.djvu"
DEMO_MARK = "Thy business is with the action only"   # BG 2.47 (Besant), always included for the image demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages", type=int, default=20)
    args = ap.parse_args()
    cfg = Config()
    out_dir = cfg.root / "ocr" / "testset"
    out_dir.mkdir(parents=True, exist_ok=True)

    titles = [p["title"] for p in wikisource_query({"action": "query", "list": "proofreadpagesinindex",
                                                     "prppiititle": INDEX})["query"]["proofreadpagesinindex"]]
    pages = {}
    for i in range(0, len(titles), 50):
        data = wikisource_query({"action": "query", "titles": "|".join(titles[i:i + 50]),
                                 "prop": "proofread|revisions", "rvprop": "ids|content", "rvslots": "main"})
        for p in data["query"]["pages"]:
            quality = p.get("proofread", {}).get("quality", 0)
            if quality < 3 or "revisions" not in p:
                continue                       # only proofread (3) or validated (4) pages are ground truth
            rev = p["revisions"][0]
            wikitext = rev["slots"]["main"]["content"]
            gt = wikitext_to_page_text(wikitext)
            n = int(p["title"].rsplit("/", 1)[1])
            if len(project(gt, "deva")) >= 40 and len(project(gt, "latin")) >= 200:
                pages[n] = {"title": p["title"], "revid": rev["revid"], "quality": quality, "gt": gt,
                            "demo": DEMO_MARK in gt}
    eligible = sorted(pages)
    demo = [n for n in eligible if pages[n]["demo"]][:1]
    step = max(1, len(eligible) // args.pages)
    chosen = sorted(set(eligible[::step][:args.pages - len(demo)]) | set(demo))
    print(f"{len(titles)} pages in the index, {len(eligible)} proofread pages with both scripts; "
          f"chose {len(chosen)} (demo page {demo})")

    info = wikisource_query({"action": "query", "titles": FILE, "prop": "imageinfo",
                             "iiprop": "url|extmetadata", "iiurlwidth": 1600, "iiurlparam": "page1-1600px"})
    ii = info["query"]["pages"][0]["imageinfo"][0]
    template = ii["thumburl"].split("?")[0]
    licence = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value")
    manifest = {"source": INDEX, "file": FILE, "licence": licence, "pages": []}
    for n in chosen:
        url = re.sub(r"/page\d+-", f"/page{n}-", template)
        img = out_dir / f"page_{n:03d}.jpg"
        if not img.exists():
            img.write_bytes(http_get(url))
        (out_dir / f"page_{n:03d}.txt").write_text(pages[n]["gt"], encoding="utf-8")
        manifest["pages"].append({"page": n, "title": pages[n]["title"], "revid": pages[n]["revid"],
                                  "quality": pages[n]["quality"], "image_url": url, "demo": pages[n]["demo"],
                                  "ref_chars": len(pages[n]["gt"])})
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {len(chosen)} pages ({licence}) to {out_dir}")


if __name__ == "__main__":
    main()
