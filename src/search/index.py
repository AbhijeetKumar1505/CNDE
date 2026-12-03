"""Hybrid index over the verse corpus: dense embeddings (FAISS, exact inner product on L2-normalised
vectors = cosine), BM25 over normalised words, and BM25 over Sanskrit character 4-grams.

Only the embeddings are stored (<storage>/corpus/search/); the BM25 indexes rebuild from the records in
about a second. meta.json ties the embeddings to the exact corpus file (SHA-256) and embedding model.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .text import sanskrit_ngrams, tokens


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sanskrit_of(r: dict) -> str:
    return r["text"].get("sa_iast") or r["text"].get("sa_deva") or ""


def passage_text(r: dict) -> str:
    """What the embedder and the reranker read: work, reference, division, speaker, English (or the
    Sanskrit for the few verses Griffith did not translate)."""
    speaker = r.get("speaker", {}).get("en")
    body = r["text"].get("en") or sanskrit_of(r)
    head = f"{r['work']} {r['id']} ({r['division']})"
    return f"{head}: {speaker + ' said: ' if speaker else ''}{body}"


def _both_scripts(sanskrit: str) -> tuple[str, str]:
    """(Devanagari, IAST) for a Sanskrit text given in either script."""
    from .text import sanscript, to_iast
    if re.search(r"[ऀ-ॿ]", sanskrit):
        return sanskrit, to_iast(sanskrit)
    if sanscript is None:
        return "", sanskrit
    # GRETIL writes anusvara as ṁ (ISO 15919); IAST input to the transliterator expects ṃ.
    return sanscript.transliterate(sanskrit.replace("ṁ", "ṃ"), sanscript.IAST, sanscript.DEVANAGARI), sanskrit


def rerank_text(r: dict) -> str:
    """What the cross-encoder reads: the passage text plus the Sanskrit in Devanagari and Roman script, so a
    question quoting the Sanskrit (in either script) can be matched. The dense embedding stays English-only."""
    sanskrit = sanskrit_of(r)
    if not sanskrit or not r["text"].get("en"):
        return passage_text(r)            # no Sanskrit, or the passage already is the Sanskrit
    deva, iast = _both_scripts(sanskrit)
    return f"{passage_text(r)}\nSanskrit: {deva}\n{iast}"


def lexical_text(r: dict) -> str:
    return " ".join([r["work"], r["division"], r.get("speaker", {}).get("en", ""),
                     r["text"].get("en", ""), sanskrit_of(r)])


def _fp16_kwargs(device: str) -> dict:
    """FP16 weights on GPU. transformers >= 4.56 calls the argument `dtype`, older versions `torch_dtype`."""
    if device != "cuda":
        return {}
    import torch
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": torch.float16}


def load_embedder(model_id: str, device: str | None = None, max_seq_length: int = 512):
    import torch
    from sentence_transformers import SentenceTransformer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(model_id, device=device, model_kwargs=_fp16_kwargs(device))
    model.max_seq_length = max_seq_length   # verses are ~60-100 tokens; caps the few long edict sections
    return model


def load_reranker(model_id: str, device: str | None = None, max_length: int = 512):
    import torch
    from sentence_transformers import CrossEncoder
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return CrossEncoder(model_id, device=device, max_length=max_length, model_kwargs=_fp16_kwargs(device))


class SearchIndex:
    def __init__(self, records: list[dict], embeddings: np.ndarray, meta: dict):
        import faiss
        if len(records) != embeddings.shape[0]:
            raise ValueError(f"{len(records)} records but {embeddings.shape[0]} embeddings")
        self.records, self.embeddings, self.meta = records, embeddings, meta
        self.faiss = faiss.IndexFlatIP(embeddings.shape[1])
        self.faiss.add(embeddings)
        t0 = time.perf_counter()
        self.bm25_words = BM25([tokens(lexical_text(r)) for r in records])
        sa_docs = [sanskrit_ngrams(sanskrit_of(r)) for r in records]
        self.bm25_sanskrit = BM25(sa_docs)
        self.has_sanskrit = [bool(d) for d in sa_docs]
        # Words of the English translations: a query word outside this vocabulary is treated as Sanskrit.
        self.english_vocab = {t for r in records for t in tokens(r["text"].get("en", "") + " " + r["work"])}
        self.by_id = {r["id"]: i for i, r in enumerate(records)}
        self._ref_index()
        self.meta["lexical_build_s"] = round(time.perf_counter() - t0, 2)

    def _ref_index(self) -> None:
        """Lookup tables for explicit references ('RV 10.90.12', 'Gita 2.47', 'Dhammapada 5', 'Rock Edict XIII')."""
        self.rv, self.bg, self.dhp, self.edict = {}, {}, {}, {}
        for i, r in enumerate(self.records):
            ref = r["ref"]
            if r["work"] == "Rigveda" and "verse" in ref:
                for v in range(ref["verse"], ref["verse_end"] + 1):
                    self.rv.setdefault((ref["book"], ref["hymn"], v), i)
            elif r["work"] == "Rigveda":
                self.rv.setdefault((ref["book"], ref["hymn"], None), i)
            elif r["work"] == "Bhagavad Gita":
                self.bg[(ref["chapter"], ref["verse"])] = i
            elif r["work"] == "Dhammapada":
                for v in range(ref["verse"], ref["verse_end"] + 1):
                    self.dhp[v] = i
            else:
                self.edict.setdefault(ref["edict"], []).append(i)

    @classmethod
    def build(cls, corpus_file: Path, embedder, embed_id: str, batch_size: int = 64) -> "SearchIndex":
        records = load_records(corpus_file)
        t0 = time.perf_counter()
        emb = embedder.encode([passage_text(r) for r in records], batch_size=batch_size,
                              normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        meta = {"embed_id": embed_id, "n": len(records), "dim": int(emb.shape[1]),
                "corpus_sha256": file_sha256(corpus_file), "embed_s": round(time.perf_counter() - t0, 1)}
        return cls(records, emb.astype(np.float32), meta)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "embeddings.npy", self.embeddings)
        (out_dir / "meta.json").write_text(json.dumps(self.meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, out_dir: Path, corpus_file: Path, embed_id: str) -> "SearchIndex":
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        if meta["embed_id"] != embed_id:
            raise ValueError(f"index built with {meta['embed_id']}, config asks for {embed_id}; rebuild it")
        if meta["corpus_sha256"] != file_sha256(corpus_file):
            raise ValueError("corpus changed since the index was built; rebuild it")
        return cls(load_records(corpus_file), np.load(out_dir / "embeddings.npy"), meta)


# Explicit references in a question. Hymn-level Rigveda references ('RV 10.90') return the whole hymn.
_REF_RV = re.compile(r"\b(?:RV|R[ṛr]?i?g\s*-?\s*veda|Ṛgveda)\s*(\d{1,2})\s*[.,:]\s*(\d{1,3})(?:\s*[.,:]\s*(\d{1,3}))?",
                     re.I)
_REF_BG = re.compile(r"\b(?:BG|Bhagavad\s*-?\s*G[iī]t[aā]|G[iī]t[aā])\s*(?:chapter\s*)?(\d{1,2})"
                     r"\s*(?:[.,:]|,?\s*verse)\s*(?:verse\s*)?(\d{1,2})", re.I)
_REF_DHP = re.compile(r"\b(?:Dhp|Dhammapada)\s*(?:verse\s*)?(\d{1,3})\b", re.I)
_REF_EDICT = re.compile(r"\b(Rock|Pillar)\s+Edict\s+([IVX]{1,4}|\d{1,2})\b", re.I)
_ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV"]


def resolve_references(question: str, index: SearchIndex, max_results: int = 30) -> list[int]:
    found: list[int] = []

    def add(i):
        if i is not None and i not in found:
            found.append(i)

    for m in _REF_RV.finditer(question):
        book, hymn = int(m.group(1)), int(m.group(2))
        if m.group(3):
            add(index.rv.get((book, hymn, int(m.group(3)))))
        else:
            verses = sorted(v for (b, h, v) in index.rv if (b, h) == (book, hymn) and v is not None)
            for v in verses:
                add(index.rv[(book, hymn, v)])
            add(index.rv.get((book, hymn, None)))
    for m in _REF_BG.finditer(question):
        add(index.bg.get((int(m.group(1)), int(m.group(2)))))
    for m in _REF_DHP.finditer(question):
        add(index.dhp.get(int(m.group(1))))
    for m in _REF_EDICT.finditer(question):
        number = m.group(2).upper()
        roman = _ROMAN[int(number) - 1] if number.isdigit() and 1 <= int(number) <= 14 else number
        for i in index.edict.get(f"{m.group(1).capitalize()} Edict {roman}", []):
            add(i)
    return found[:max_results]
