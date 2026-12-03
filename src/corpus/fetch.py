"""Download raw source files into <root>/corpus/raw/<source_id>/ (cached; re-fetched only with refresh=True).

Each fetcher returns a manifest entry: files with URL, size, SHA-256, and Wikisource revision ids, so a build can
be traced to exact page versions.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .http import http_get
from .sources import SOURCES, WIKISOURCE_API

WIKISOURCE_BATCH = 50  # API limit for page contents per query (non-bot)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_entry(path: Path, url: str, **extra) -> dict:
    return {"name": path.name, "url": url, "bytes": path.stat().st_size, "sha256": _sha256(path), **extra}


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def wikisource_query(params: dict) -> dict:
    return json.loads(http_get(WIKISOURCE_API, {**params, "format": "json", "formatversion": 2}))


def wikisource_allpages(prefix: str) -> list[str]:
    titles, cont = [], {}
    while True:
        data = wikisource_query({"action": "query", "list": "allpages", "apprefix": prefix, "aplimit": 500, **cont})
        titles += [p["title"] for p in data["query"]["allpages"]]
        if "continue" not in data:
            return titles
        cont = data["continue"]


def wikisource_wikitext(titles: list[str]) -> dict[str, dict]:
    """{title: {"revid", "wikitext"}} for each title, fetched in batches."""
    out = {}
    for i in range(0, len(titles), WIKISOURCE_BATCH):
        data = wikisource_query({"action": "query", "prop": "revisions", "rvprop": "ids|content",
                                 "rvslots": "main", "titles": "|".join(titles[i:i + WIKISOURCE_BATCH])})
        for page in data["query"]["pages"]:
            if page.get("missing"):
                raise RuntimeError(f"Wikisource page missing: {page['title']}")
            rev = page["revisions"][0]
            out[page["title"]] = {"revid": rev["revid"], "wikitext": rev["slots"]["main"]["content"]}
    return out


def wikisource_html(title: str) -> dict:
    """Rendered HTML (transclusions expanded) and revision id of one page."""
    data = wikisource_query({"action": "parse", "page": title, "prop": "text|revid"})["parse"]
    return {"revid": data["revid"], "html": data["text"]}


def _fetch_rv_griffith(raw: Path) -> list[dict]:
    path = raw / "hymns.json"
    if not path.exists():
        titles = [t for t in wikisource_allpages("The Hymns of the Rigveda/")
                  if re.search(r"/Book \d+/Hymn \d+$", t)]
        _write_json(path, wikisource_wikitext(titles))
    hymns = json.loads(path.read_text(encoding="utf-8"))
    # A few hymns transclude proofread scan pages instead of holding the text; fetch those rendered.
    rendered = raw / "hymns_rendered.json"
    if not rendered.exists():
        _write_json(rendered, {t: wikisource_html(t) for t, p in hymns.items() if "<pages " in p["wikitext"]})
    return [_file_entry(path, WIKISOURCE_API, pages=len(hymns)),
            _file_entry(rendered, WIKISOURCE_API, pages=len(json.loads(rendered.read_text(encoding="utf-8"))))]


def _fetch_bg_besant(raw: Path) -> list[dict]:
    path = raw / "discourses.json"
    if not path.exists():
        pages = {}
        for n in range(1, 19):
            title = f"Bhagavad-Gita (Besant 4th)/Discourse {n}"
            pages[title] = wikisource_html(title)
        _write_json(path, pages)
    return [_file_entry(path, WIKISOURCE_API, pages=len(json.loads(path.read_text(encoding="utf-8"))))]


def _fetch_dhp_muller(raw: Path) -> list[dict]:
    path = raw / "dhammapada.json"
    if not path.exists():
        _write_json(path, wikisource_wikitext(["Dhammapada (Muller)"]))
    return [_file_entry(path, WIKISOURCE_API, pages=1)]


def _fetch_url(raw: Path, name: str, url: str) -> list[dict]:
    path = raw / name
    if not path.exists():
        path.write_bytes(http_get(url, timeout=180))
    return [_file_entry(path, url)]


FETCHERS = {
    "rv_griffith": _fetch_rv_griffith,
    "rv_gretil": lambda raw: _fetch_url(raw, "sa_Rgveda-edAufrecht.txt", SOURCES["rv_gretil"].url),
    "bg_besant": _fetch_bg_besant,
    "dhp_muller": _fetch_dhp_muller,
    "asoka_hultzsch": lambda raw: _fetch_url(
        raw, "HultzschCorpusAsokaSearchable_djvu.txt",
        "https://archive.org/download/InscriptionsOfAsoka.NewEditionByE.Hultzsch/HultzschCorpusAsokaSearchable_djvu.txt"),
}


def fetch_all(raw_root: Path, refresh: bool = False, only: list[str] | None = None) -> dict:
    """Fetch every registered source; returns {source_id: manifest entry}."""
    manifest = {}
    for source_id, fetcher in FETCHERS.items():
        if only and source_id not in only:
            continue
        raw = raw_root / source_id
        raw.mkdir(parents=True, exist_ok=True)
        if refresh:
            for f in raw.iterdir():
                f.unlink()
        files = fetcher(raw)
        manifest[source_id] = {**SOURCES[source_id].to_dict(), "files": files,
                               "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return manifest
