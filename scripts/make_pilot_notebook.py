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
| 9 | M4 | OCR bake-off on 20 proofread scan pages: Tesseract (two model sets) vs the answer model reading the page |
| 10 | M4 | Ask questions about an image (a test page, or upload your own) |

Sections 5-6 only need re-running when the corpus or retrieval code changes; their results are cached.

Every section runs its work in a separate Python process (`!python -I scripts/...`). The notebook itself never
imports transformers or sentence-transformers, so the package upgrade in section 3 cannot clash with modules
already loaded in a reused session, and each section releases its GPU memory when it finishes.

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
    md("## 7. Try your own questions (optional)\nEdit the questions in quotes and re-run. Loads the search models "
       "each time (about a minute)."),
    code("""
import shlex
questions = [
    "What did Ashoka say about his conquest of Kalinga?",
    "What does Krishna say about action and its fruits?",
    "Which god slew Vritra?",
    "Who founded the Mughal empire?",
]
args = " ".join(shlex.quote(q) for q in questions)
!python -I scripts/search_demo.py {args} 2>&1 | grep -v -E "Loading weights|HF_TOKEN|it/s\\]$"
"""),
    md("""
## 8. M3: compare the answer models
Runs `scripts/llm_benchmark.py`: it retrieves evidence for 13 questions, frees the search models, then loads
**Qwen3.5-4B** and **Gemma 4 E4B** one after the other in 4-bit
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
!python -I scripts/llm_benchmark.py 2>&1 | grep -v -E "Batches|Loading weights|it/s\\]$|Fetching|HF_TOKEN"
"""),
    md("""
## 9. M4: OCR bake-off
Installs Tesseract with its Sanskrit and Hindi models, builds a test set of 20 proofread pages of Besant's
Bhagavad-Gita (1922 scans from Wikimedia Commons, public domain; the proofread Wikisource text is the ground
truth), then reads every page with each engine:

- `tesseract`: Ubuntu's Tesseract models, languages eng+san
- `tesseract_best`: the official tessdata_best models (about 40 MB, downloaded once to Drive)
- `qwen`: the answer model reading the page image (no second model needed on the T4 if it wins)

It prints the character error rate (CER, lower is better) pooled over all pages, separately for the Devanagari
and the English, seconds per page, and each engine's reading of the page with BG 2.47. Expect about 30 minutes,
mostly the model reading 20 pages. Add `gemma` to `--engines` to include Gemma 4 E4B (adds about 45 minutes).
"""),
    code("""
!apt-get -qq install -y tesseract-ocr tesseract-ocr-san tesseract-ocr-hin > /dev/null
!pip install -q pytesseract rapidfuzz
!tesseract --version 2>&1 | head -1
!python -I scripts/build_ocr_testset.py
!python -I scripts/ocr_benchmark.py --engines tesseract tesseract_best qwen 2>&1 | grep -v -E "Loading weights|HF_TOKEN|it/s\\]$|Fetching"
"""),
    md("""
## 10. M4: ask questions about an image
The answer model reads the image once (the text in its original script plus a short description). That text is
cut into verse-sized pieces and each piece is searched on its own; a piece whose best passage scores high enough
identifies that passage as being in the image. The question is searched too. The answer cites the passages
`[S#]` and the image reading `[I]` (unverified: the reading can be wrong). The output lists every piece with
its best match and score. The first cell uses two test pages; the second takes your own image.

**First, calibrate the match threshold** (search models only, a few minutes; needs the test set and OCR results
from section 9, already on Drive). It searches every verse-sized piece of the 20 test pages (proofread text,
Qwen's reading and Tesseract's reading) and prints how high right and wrong matches score, a threshold table,
and the old whole-page query for comparison.
"""),
    code("""
!pip install -q rapidfuzz
!python -I scripts/match_calibration.py 2>&1 | grep -v -E "Batches|Loading weights|HF_TOKEN|it/s\\]$|Fetching"
"""),
    code("""
!python -I scripts/image_demo.py 2>&1 | grep -v -E "Loading weights|HF_TOKEN|it/s\\]$|Fetching"
"""),
    code("""
# Optional: upload your own image (a manuscript or book page, an inscription, a sculpture) and ask about it.
# Edit QUESTION before running the cell (text typed while the upload runs is not used).
QUESTION = "What does this say, and which text is it from?"
import shlex
from google.colab import files
uploaded = files.upload()
if not uploaded:
    print("No file chosen: run this cell again and pick an image.")
else:
    image_arg = shlex.quote(next(iter(uploaded)))
    question_arg = shlex.quote(QUESTION)
    !python -I scripts/image_demo.py --image {image_arg} --question {question_arg} 2>&1 | grep -v -E "Loading weights|HF_TOKEN|it/s\\]$|Fetching"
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
