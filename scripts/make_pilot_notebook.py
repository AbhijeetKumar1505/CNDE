"""Generate pilot.ipynb, the Colab notebook for the pilot. Usage: python -I scripts/make_pilot_notebook.py [out.ipynb]
Regenerating drops saved outputs: record results in docs/PILOT_PLAN.md first."""
import json
import sys


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# CNDE pilot: grounded Q&A on Indian history

Branch `main` (the NDT hackathon build is at tag `v1-ndt-hackathon`). Plan and status: `docs/PILOT_PLAN.md`.

| Section | Milestone | What it does |
|---|---|---|
| 1-4 | setup | GPU check, code, packages, Drive |
| 5 | M1 | Download the four pilot texts (cached on Drive) and build the verse corpus with its checks |
| 6 | M2 | Embed the corpus with BGE-M3, run the retrieval benchmark (dense / BM25 / hybrid / reranked) |
| 7 | M2 | Try your own questions (search only) |
| 8 | M3 | Compare the answer models (Qwen3.5-4B, Gemma 4 E4B): memory, speed, answer format, citations |

Sections 5-6 only need re-running when the corpus or retrieval code changes; their results are cached.

Runtime: **T4 GPU** (Runtime → Change runtime type). Re-running is safe: downloads and embeddings are cached in
`MyDrive/CNDE_Pilot`.
"""),
    md("## 1. Runtime check"),
    code("""
import subprocess, torch
print("CUDA:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"],
                         capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("nvidia-smi not found: this is a CPU runtime. Switch to a T4 GPU runtime for section 6.")
"""),
    md("## 2. Get the code (branch `main`)"),
    code("""
import os
REPO_URL = "https://github.com/AbhijeetKumar1505/CNDE.git"
BRANCH = "main"
REPO = "/content/CNDE"
if os.path.isdir(f"{REPO}/.git"):
    !git -C {REPO} fetch -q origin {BRANCH}
    !git -C {REPO} checkout -q -B {BRANCH} origin/{BRANCH}
else:
    !git clone -q -b {BRANCH} {REPO_URL} {REPO}
%cd {REPO}
!git log --oneline -1
"""),
    md("## 3. Packages\nColab already has torch. The answer models (Qwen3.5, Gemma 4) need a recent transformers, "
       "and 4-bit loading needs bitsandbytes."),
    code("""
!pip install -q "sentence-transformers>=5.0" "indic-transliteration>=2.3" "faiss-cpu>=1.8"
!pip install -q -U transformers accelerate bitsandbytes
!pip list 2>/dev/null | grep -i -E "^(transformers|accelerate|bitsandbytes|sentence-transformers|torch) "
"""),
    md("## 4. Storage on Google Drive\nThe corpus, embeddings and results go to `MyDrive/CNDE_Pilot` (never into the repo)."),
    code("""
import sys
from google.colab import drive
try:
    drive.mount("/content/drive")
except Exception as e:
    print("Drive not mounted, files will be lost with the runtime:", e)
sys.path.insert(0, REPO)
from src.config import Config
cfg = Config()
print("storage root:", cfg.root)
"""),
    md("""
## 5. M1: build the verse corpus
First run downloads about 6 MB (Wikisource, GRETIL, archive.org) at one request per second per site, roughly
4 minutes; later runs reuse the cached files. The report checks counts against the standard totals
(1,028 hymns / 10,552 verses of the Rigveda, 423 Dhammapada verses, 22 edicts).
"""),
    code("""
!python -I scripts/build_corpus.py
"""),
    md("""
## 6. M2: retrieval benchmark
Downloads BGE-M3 and bge-reranker-v2-m3 (about 2.3 GB each, first run only), embeds the 11,881 records
(saved to Drive), then runs 44 questions through each search mode:

- `dense`: BGE-M3 embeddings only
- `lexical`: BM25 over spelling-normalised words + Sanskrit character 4-grams
- `hybrid`: both, fused by Reciprocal Rank Fusion
- `dense_rerank` / `hybrid_rerank`: the top 30 re-scored by the cross-encoder

It prints Recall@k / MRR per mode, recall by question type, and the reranker scores of answerable vs
out-of-corpus questions (used to set the "no relevant evidence" threshold). The JSON goes to
`CNDE_Pilot/results/`.
"""),
    code("""
!python -I scripts/retrieval_benchmark.py 2>&1 | grep -v -E "Batches|Loading weights|it/s\\]$"
"""),
    md("## 7. Try your own questions\nLoads the models once per runtime. Edit the questions and re-run."),
    code("""
import importlib
import src.search.index as I, src.search.search as S, src.search.text as T
for m in (T, I, S):
    importlib.reload(m)
cfg = Config()
if "embedder" not in globals():
    embedder = I.load_embedder(cfg.search_embed_id)
    reranker = I.load_reranker(cfg.search_rerank_id)
index = I.SearchIndex.load(cfg.search_dir, cfg.corpus_dir / "verses.jsonl", cfg.search_embed_id)
searcher = S.Searcher(index, embedder, reranker, query_prompt=cfg.search_query_prompt,
                      candidates=cfg.search_candidates, rerank_top=cfg.search_rerank_top,
                      rrf_k=cfg.rrf_k, gate_min_rerank=cfg.gate_min_rerank)

def show(question, mode="hybrid_rerank", k=5):
    res = searcher.search(question, mode=mode, top_k=k)
    print(f"\\nQ: {question}\\n   top reranker score {res['top_rerank_score']} | gated: {res['gated']} | {res['total_ms']} ms")
    for h in res["hits"] or res["candidates"]:
        text = h["text"].get("en") or next(iter(h["text"].values()))
        print(f"  {h['rank']}. [{h['id']}] ({h['via']}, {h['rerank_score']}) {text[:150]}")

for q in ["What did Ashoka say about his conquest of Kalinga?",
          "What does Krishna say about action and its fruits?",
          "Which god slew Vritra?",
          "Who founded the Mughal empire?"]:
    show(q)
"""),
    md("""
## 8. M3: compare the answer models
Frees the search models from section 7 (if loaded), then runs `scripts/llm_benchmark.py`: it retrieves
evidence for 13 questions, then loads **Qwen3.5-4B** and **Gemma 4 E4B** one after the other in 4-bit
(first run downloads about 10 GB and 16 GB) and for each model reports:

- load time, GPU memory after loading and at peak, and whether fp16 logits are finite
- answer speed (tokens/s) and time per answer, thinking off
- format: all five sections present, share of sentences labelled `[S#]` or `[R]`, invalid citations
- whether a cited passage is a correct one, false abstentions, and the two false-premise questions
- a capped thinking-mode probe on two questions

Every answer is printed for reading. Expect roughly 30-45 minutes on a first run. The JSON goes to
`CNDE_Pilot/results/`.
"""),
    code("""
import gc, torch
for name in ("searcher", "index", "embedder", "reranker"):
    globals().pop(name, None)
gc.collect(); torch.cuda.empty_cache()
print("GPU memory in this notebook process:", round(torch.cuda.memory_allocated() / 1e9, 2), "GB")
"""),
    code("""
!python -I scripts/llm_benchmark.py 2>&1 | grep -v -E "Batches|Loading weights|it/s\\]$|Fetching|HF_TOKEN"
"""),
    md("""
## Send the results back
**File → Save a copy in GitHub** (repo CNDE, branch `main`, file `pilot.ipynb`, keep "Include outputs"),
or paste the output of the section you ran.
"""),
]

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = sys.argv[1] if len(sys.argv) > 1 else "pilot.ipynb"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
print("wrote", out, len(cells), "cells")
