"""Fetch the pilot sources (cached) and build the verse-level corpus with its checks.

Usage:  python -I scripts/build_corpus.py [--refresh] [--fetch-only]
Writes to <storage root>/corpus/ (Drive folder CNDE_Pilot on Colab, <repo>/workspace locally).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works under python -I

from src.config import Config                     # noqa: E402
from src.corpus.build import build_corpus         # noqa: E402
from src.corpus.fetch import fetch_all            # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="re-download every source")
    ap.add_argument("--fetch-only", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    t0 = time.perf_counter()
    manifest = fetch_all(cfg.corpus_raw_dir, refresh=args.refresh)
    print(f"fetched/cached {len(manifest)} sources in {time.perf_counter() - t0:.1f} s -> {cfg.corpus_raw_dir}")
    if args.fetch_only:
        return
    t1 = time.perf_counter()
    report = build_corpus(cfg.corpus_raw_dir, cfg.corpus_dir, manifest)
    print(f"built corpus in {time.perf_counter() - t1:.1f} s -> {cfg.corpus_dir / 'verses.jsonl'}")
    print(json.dumps({k: v for k, v in report.items() if k != "edicts"}, ensure_ascii=False, indent=1))
    e = report["edicts"]
    print(json.dumps({k: v for k, v in e.items() if k != "per_edict"}, ensure_ascii=False))
    for row in e["per_edict"]:
        print(f"  {row['edict']:<38} {row['sections']:<26} {row['chars']:>5} chars  p.{row['page']}"
              + (f"  out of sequence: {row['out_of_sequence']}" if row["out_of_sequence"] else ""))


if __name__ == "__main__":
    main()
