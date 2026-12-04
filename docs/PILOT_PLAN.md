# CNDE Pilot — Grounded Q&A on Indian History (plan)

Approved 2026-12-03. Solo project (owner: Abhijeet). Developed on `main` (M0–M2 were built on
`pilot/indian-history` and merged); the NDT hackathon build is preserved at tag `v1-ndt-hackathon`.

**Goal.** Answer questions about Indian history with ancient texts as the primary sources. The system combines
retrieval (RAG), OCR and vision (scanned books and user-uploaded images), a fine-tuned small model, and a
bounded loop in which the model reasons, searches again and verifies its own inferences instead of relying
only on the first retrieval.

**Working rules (carried over).** One milestone at a time; each is built, run on a Colab T4 and reported with
measured results. No fabricated numbers. No documents, weights, indexes or credentials in the public repo.
No LangChain / LlamaIndex / agent frameworks.

## 1. Decisions (resolved 2026-12-03)

| # | Question | Decision |
|---|---|---|
| 1 | Repo | Same repo; tag `v1-ndt-hackathon`; work on `main` (changed from a pilot branch after M2: Colab cannot open or save to a branch name containing `/`) |
| 2 | "Memo" | Both: fine-tuning (model behaviour, M7) and session memory of past conversations (M8) |
| 3 | The loop's research | Corpus only to start; live Wikipedia lookups (labelled as encyclopaedia) are a later option |
| 4 | Compute | Colab T4 (16 GB), as before; no fixed deadline |
| 5 | Languages | Answers in English; questions in English, with Sanskrit/IAST terms recognised |

## 2. How answers treat sources

Scriptures are primary sources for **what the texts say** (belief, practice, ideas). On their own they do not
date the texts or establish historical events, and several topics are contested (dating of texts, migrations,
historicity of the epics). Stating tradition as fact fails, and so does dismissing it. Every sentence in an
answer therefore carries one label:

| Label | Meaning | Citation |
|---|---|---|
| **Text says** | What a primary text states | Verse reference (e.g. RV 10.90.12), translator, edition |
| **Scholarship says** | Historical / archaeological interpretation | The secondary source |
| **Reasoning** | The model's own inference | Shown, marked unverified unless the loop finds support |

Contested questions present each view together with who holds it. A small (4B) model invents dates and verse
numbers confidently, so the reasoning step may plan, connect and infer, but every factual claim it adds must
be found in a source or stay labelled "unverified".

## 3. Models

| Role | Primary | Fallback | Why |
|---|---|---|---|
| Text + vision, one model | `Qwen/Qwen3.5-4B` | `google/gemma-4-E4B-it`, then `Qwen/Qwen3-VL-4B-Instruct` | Apache 2.0; text, image, video input; switchable thinking mode; vendor-reported OCRBench 85.0, OmniDocBench 86.2; about 3 GB at 4-bit (third-party estimate). One model instead of LLM + VLM leaves T4 memory for the embedder, reranker and attention cache |
| OCR for scanned books and user images | `Qwen/Qwen3.5-4B` (the answer model reading the page) | Tesseract `eng+san` (no GPU) | M4 bake-off on 20 pages (§3.3): CER 0.085 vs 0.116; English 0.013 vs 0.062; no second model on the T4 |
| Embeddings | `BAAI/bge-m3` | `Qwen/Qwen3-Embedding-0.6B` | Multilingual; dense and sparse (keyword-style) scores from one model |
| Reranker | `BAAI/bge-reranker-v2-m3` | — | Multilingual cross-encoder; its score drives the "no relevant evidence" gate |
| Transliteration | `indic-transliteration` (Devanagari ↔ IAST ↔ ASCII) | — | Name variants: Kṛṣṇa / Krishna / Krsna |

**Risks checked first at M3.** Qwen3.5 needs the development version of `transformers` and uses a newer
attention design; whether it runs well in 4-bit on a T4 (Turing) is unverified. It thinks by default and its
card recommends very long outputs; at the ~12 tokens/s measured for Qwen3-4B on the T4, 1,000 reasoning
tokens take about 80 s, so thinking is capped and used only in the reasoning step.

### 3.1 OCR evidence (why a bake-off)

- A June 2026 study on 300 real printed Sanskrit-typeset images: the best open model was Qwen3-VL-8B
  (chrF++ 75.2, mean CER 9.3); olmOCR-7B fell to 40.5 and DeepSeek-OCR to 10.4; English OCR rankings did not
  transfer to Devanagari. The images are words and short phrases, not full pages.
- Sarvam's own Indic OCR benchmark (vendor-run): Sanskrit 62.86 for Gemma 4, 60.25 for Surya OCR 2, 84.05 for
  Sarvam Vision 2.1, which appears to be API-only (user images would go to a third party).
- Policy: use already-digital texts (GRETIL, Wikisource, SuttaCentral, Project Gutenberg) wherever they exist;
  OCR only for undigitised books and user-uploaded images.

### 3.2 OCR and images as built (M4: `src/ocr.py`, `src/vision.py`)

- **Test set:** 20 proofread (quality 3–4) pages of Besant's Gita (Wikisource index of the 1922 scan; images
  from Wikimedia Commons, public domain), spread across the book plus the page with BG 2.47. Ground truth is
  the proofread page text in printed order: running head, body, footnotes. Each page mixes Devanagari verses
  and English prose in an old typeface.
- **Metric:** CER = edits / reference characters, pooled over pages; per-script CER on each script's letters
  (punctuation in neither, so ः read as ':' counts once, against Devanagari).
- **Engines:** Tesseract (`eng+san`, Ubuntu models and tessdata_best), the answer model Qwen3.5-4B reading the
  page, optionally Gemma 4 E4B. **Surya was dropped:** since Surya 2.5 the package is a client for a separate
  inference server (vLLM in Docker, or llama.cpp), which does not run natively on Colab; Sarvam's benchmark
  already places it near Gemma 4 on Sanskrit (60.25 vs 62.86).
- **Image questions:** the model reads the image once (text in its original script + a short description,
  cited `[I]`, unverified); the answer call is text-only.
  - *Run 1 design (failed, §3.3):* question + the first 800 characters read were one search query.
  - *Since 2026-12-04:* the text read is cut into verse-sized pieces (a piece ends at a verse number such as
    "(46)" or "॥ ४६ ॥", at a change of script, or after 4 lines; pieces under 25 letters are dropped) and each
    piece is searched on its own, without the reference resolver. A piece's best passage is evidence when its
    reranker score reaches `image_match_min_rerank`; matched passages come first, in page order, then the
    question's own passages (at most 8 in all). The prompt lists every piece with its match ("→ [S2] BG 2.47,
    match score 0.97" or "no passage"); rule 10 says to identify the image text only through these matches and
    never to translate it itself. With no passage at all, the prompt says there is nothing to cite as `[S#]`.
  - *Threshold:* `image_match_min_rerank = 0.4`, set from `scripts/match_calibration.py` on the T4 (§3.3):
    every piece of the 20 test pages, from the proofread text and from the saved Qwen and Tesseract readings,
    scored against the verses actually printed on each page (66 verses).

### 3.3 M4 measured (Colab T4, 2026-12-04; Tesseract 5.3.4, transformers 5.26.0, bitsandbytes 0.50.2)

OCR bake-off, `pilot.ipynb` §9 (saved run: commit `7c0af89`). 20 pages, 14,352 reference characters; CER pooled
over pages, lower is better; seconds are the median per page.

| Engine | CER | Devanagari | English | Median page | s/page | Worst page |
|---|---|---|---|---|---|---|
| Tesseract `eng+san` (Ubuntu models) | 0.117 | 0.239 | 0.067 | 0.117 | 4.7 | 246 |
| Tesseract `eng+san` (tessdata_best) | 0.116 | 0.239 | 0.062 | 0.116 | 6.7 | 246 |
| **Qwen3.5-4B** (NF4, reading the page) | **0.085** | **0.192** | **0.013** | 0.082 | 28.0 | 63 |

- **Page by page** (against the better Tesseract on each page): Qwen is lower on 16 pages, equal on 2, higher
  on 2 (76, 115). English: lower on all 20. Devanagari: lower on 12, higher on 7, equal on 1, so its pooled
  Devanagari advantage comes from the pages where Tesseract lost whole lines.
- **Devanagari is the weak point for every engine** (0.19–0.24). On the BG 2.47 page (45), recomputed locally
  from the printed readings: Qwen 0.151, of which a quarter is writing `||` for `॥` (0.111 with the ASCII
  dandas folded; 0.119 on letters alone, without dandas and digits). Tesseract-best 0.266 (0.244 folded).
- **Kinds of error differ.** Tesseract's are visible: Latin letters in Devanagari lines ("मा ETT कदाचन",
  "HE AF WHA"), page ornaments read as "Pewee -, , ~". Qwen's are fluent: wrong words that look like Sanskrit
  (BG 2.48 "सङ्गं त्यक्त्वा धनञ्जय" read as "सन्त त्यक्त्वा धनान्", "wealth" for the vocative "Dhanañjaya").
  Fluent errors are harder to notice, so image readings stay `[I]` (unverified) and are identified only by
  matching against the corpus.
- **Time:** Qwen 28.0 s per page (first page 163.9 s, the rest 24.4–33.7 s; mean 35.1 s including the first),
  load 180 s on a first run; Tesseract 4.7 s. Gemma 4 E4B was not run (optional engine).
- **Decision:** the answer model also does the reading: lowest CER, five times fewer English errors, and no
  second model in T4 memory. tessdata_best is not worth its download and +40% time (same Devanagari CER).
  Tesseract stays as the no-GPU fallback.

Image questions, `pilot.ipynb` §10, run 1 (2 test pages, answer model + search models: 5.6 GB, peak 6.1 GB;
about 80 s per question: 42 s to read the page, 34–38 s to answer):

- **BG 2.47 page (45):** good reading. The search query (question + first 800 characters of the reading)
  returned BG 5.14, 4.20, 2.47, 18.6, 18.9: one of the four verses on the page; the question's words
  ("action and its fruits") decided the ranking. The answer named verses 45–48 from the reading and explained
  2.48 from its own misreading ("having renounced possessions", from "धनान्"), labelled `[I]`; one `[R]` called
  the page number 35 a verse number.
- **BG 6.14–6.17 page (102):** good reading, but the same kind of query scored 0.021 against every passage, so
  it was gated and no passage was given. The answer still cited `[S1]` four times (the check flagged
  `invalid_citations: ['S1']`); its identification "Chapter 6" was its own knowledge, labelled as a passage.
- **Upload cell:** crashed with `StopIteration` when no file was chosen.

Match calibration, `pilot.ipynb` §10 (saved run: commit `da77544`; search models only, 390 pieces in 121 s).
A piece's best passage is "right" when that verse is printed on the page (from the proofread text: start of the
English or Sanskrit, or the last 60 characters of the English, for verses running over from the previous page).

| Text searched | Pieces (Latin / Devanagari) | Best passage right | Right: p10 / median score |
|---|---|---|---|
| Proofread text | 67 / 55 | 63 / 54 | 0.85 / 0.98 (Latin), 0.97 / 0.99 (Deva) |
| Qwen reading | 69 / 55 | 64 / 54 | 0.86 / 0.98 (Latin), 0.90 / 0.98 (Deva) |
| Tesseract reading | 85 / 59 | 81 / 58 | 0.79 / 0.97 (Latin), 0.66 / 0.96 (Deva) |

Verses on the pages found by at least one piece (of 66) / wrong passages let in, by threshold:

| Threshold | Proofread | Qwen | Tesseract |
|---|---|---|---|
| 0.08 | 66 / 4 | 66 / 5 | 66 / 1 |
| 0.2 | 66 / 3 | 66 / 4 | 66 / 1 |
| 0.3–0.4 | 66 / 2 | 66 / 3 | 65 / 1 |
| 0.5–0.7 | 65 / 2 | 66 / 3 | 64–63 / 1 |
| 0.9 | 62 / 1 | 64 / 1 | 61 / 0 |

- **Old approach on the same pages** (question + first 800 characters as one query): gated on 18 of 20 pages
  (Qwen readings) and 17 of 20 (Tesseract); 1 and 2 of the 66 verses found; median top score 0.017.
- **The Qwen "wrong" matches above 0.4**, read one by one: BG 15.2 on page 220 is in fact right (only ~50
  characters of its English run over onto the page, under the 60-character check); the title line "AUM. THE
  BHAGAVAD-GITA THE LORD'S SONG. FIRST DISCOURSE." matched BG 8.13 ("Aum!" the one syllabled Eternal) at 0.85;
  the English of BG 2.25 matched Dhp 367 at 0.955. BM25 ranks BG 2.25 first for that piece (checked locally),
  so it was in the reranker's pool and the reranker preferred Dhp 367; not explained yet. The Sanskrit piece of
  the same verse matched BG 2.25, so both passages became evidence.
- **Non-verse pieces** (footnotes, colophons) scored 0.205 or less.
- **Decision: 0.4.** 0.3 and 0.4 give the same counts; both find more verses than 0.5 with no more wrong
  passages; 0.4 keeps more distance from the non-verse pieces. The two real wrong matches score 0.85–0.96, so no
  threshold that keeps the verses removes them: they are for the verifier (M5). Limits: 20 pages of one
  edition, the same edition as the corpus text; other editions and translations will score lower.

Image questions, run 2 (same two test pages, threshold 0.5; every match scored ≥ 0.94 and every non-match
≤ 0.21, so 0.4 gives the same evidence):

- **BG 2.47 page (45):** all four verses matched (2.45–2.48, 0.966–0.995, including the misread Sanskrit of
  2.48) and came first, then the question's passages (BG 14.16, 2.43, 18.9, 18.6). The answer names verses
  45–48 citing [S1]–[S4]; 2.47 and 2.48 are explained from their passages (run 1's misreading of 2.48 is gone).
  Label rate 1.0, no invalid citations. Errors: the footnotes are cited to the passages ([S1]–[S4]), and a
  reasoning bullet merges the two footnotes ("Sattva" as "the highest caste", labelled [I]).
- **BG 6.14–6.17 page (102):** all four verses matched (0.945–0.996), including 6.14 whose English only runs
  over onto the page. The question alone was gated, so the evidence is exactly 6.14–6.17. The answer names
  Discourse 6, verses 14–17, citing [S1]–[S4]; no invalid citations (run 1: four). Errors: 6.14 paraphrased as
  "aspiring after the Self" (the passage says "after Me"); footnote terms again cited to passages
  (`s_claims_in_reasoning: 1`).
- **User image (stone slab with a carved grid of symbols and a line of possibly Devanagari script):** the model
  read no text, no passage matched, and the answer abstained (`NOT_IN_SOURCES`), wrote "No passage in the corpus
  matched." and labelled its description `[I]`. The upload cell always asked its default question: text typed
  while uploading is not used, so the cell now has an editable `QUESTION` line.
- **Pattern for M5:** the model cites passages for what only the image shows (footnotes), and wrong matches can
  score high; both are checks for the verifier (is a cited claim in the cited passage; does each matched passage
  agree with the other matches on the page).
- **Found on the way (not fixed):** query words that are English stopwords of 4+ letters ("thou", "thee",
  "hath") are treated as Sanskrit terms by the n-gram ranker, because the stopword filter empties them before
  the English-vocabulary check. Harmless in these runs (no n-gram hits); fix with the M6 retrieval re-run.

## 4. Retrieval

- **Chunk unit:** a verse or hymn, never a page. Metadata: work, tradition, verse reference, language, script,
  translator, year, edition, source tier, licence.
- **Index forms per verse:** Devanagari, IAST, English translation. Sanskrit retrieval is a known weak spot for
  multilingual embedders (GitaDB, 2025), so English translations carry most of the retrieval.
- **Hybrid search:** dense (BGE-M3) + BM25 over ASCII-folded IAST and English, merged with Reciprocal Rank
  Fusion for ranking. Names, verse references and Sanskrit terms are exact-match lookups where BM25 is strong.
- **Gate:** reranker score (or dense cosine), never the RRF score: RRF uses ranks only, so the top passage of an
  unanswerable question scores the same as that of an answerable one.

### 4.1 As built (M2, `src/search/`)

1. **Explicit references first:** "RV 10.90.12", "Rigveda 10.90" (whole hymn), "Gita chapter 2 verse 47",
   "Dhammapada 5", "Rock Edict XIII" are looked up directly and bypass the gate.
2. **Three rankers, fused by RRF (k = 60):** BGE-M3 dense (FAISS exact inner product on normalised vectors);
   BM25 over spelling-normalised words (Kṛṣṇa / Krishna / Krsna → `krsna`); BM25 over Sanskrit character
   4-grams, used only for query words outside the English vocabulary, so sandhi-joined forms still match
   ("karmanye vadhikaraste" → कर्मण्येवाधिकारस्ते).
3. **Rerank** the top 30 with bge-reranker-v2-m3; its sigmoid probability is the gate score.
- BGE-M3's own sparse output (FlagEmbedding) is not used: BM25 already covers keyword matching, and it avoids a
  dependency with a history of breaking on new transformers releases.
- Benchmark: `benchmarks/pilot_retrieval.jsonl`, 36 answerable questions (paraphrase, spelling variants, Sanskrit
  in Roman and Devanagari script, OCR variants, explicit references) and 8 the corpus cannot answer.

### 4.2 Measured (Colab T4)

**Run 1 (2026-12-03, commit 0100546).** BGE-M3 embedded 11,881 records in 32.4 s. 34 answerable questions
(explicit references excluded; the resolver got 2/2):

| Mode | R@1 | R@3 | R@5 | R@10 | MRR@10 | Median ms |
|---|---|---|---|---|---|---|
| dense | 0.735 | 0.824 | 0.824 | 0.824 | 0.775 | 24.6 |
| lexical | 0.647 | 0.794 | 0.853 | 0.853 | 0.729 | 1.8 |
| hybrid (RRF) | 0.765 | 0.853 | 0.971 | 0.971 | 0.830 | 29.4 |
| dense + rerank | 0.794 | 0.794 | 0.824 | 0.824 | 0.801 | 147.7 |
| hybrid + rerank | 0.794 | 0.794 | 0.824 | 0.882 | 0.811 | 132.4 |

Findings: hybrid beats either ranker alone (Sanskrit questions: dense 0/4, lexical 4/4). The reranker *lowered*
recall because of a bug: it was given only the English of each verse, so every Sanskrit question fell to 0.
Gate scores (top reranker probability): unanswerable 0.0000–0.0063, answerable median 0.777, but the bug pushed
three answerable (Sanskrit) questions as low as 0.0003. Two gold labels were too narrow and were widened after
this run (r04: any verse stating Indra slew Vṛtra; r20: BG 14.5–14.18).

**Fixes for run 2:** the reranker reads the Sanskrit in both scripts; new mode `hybrid_rerank_rrf` fuses the
reranker's order with the hybrid order; per-question top-10 ids are saved so runs can be re-scored.

**Run 2 (2026-12-03, commit 0daf412; same embeddings, corrected gold):**

| Mode | R@1 | R@3 | R@5 | R@10 | MRR@10 | Median ms |
|---|---|---|---|---|---|---|
| dense | 0.735 | 0.824 | 0.853 | 0.853 | 0.782 | 36.1 |
| lexical | 0.647 | 0.794 | 0.853 | 0.853 | 0.729 | 2.1 |
| hybrid (RRF) | 0.765 | 0.853 | 0.971 | 0.971 | 0.830 | 27.9 |
| dense + rerank | 0.794 | 0.824 | 0.853 | 0.853 | 0.816 | 264.7 |
| **hybrid + rerank (default)** | **0.941** | **0.971** | **1.000** | **1.000** | **0.963** | 258.4 |
| hybrid + rerank, RRF-fused | 0.824 | 0.941 | 0.971 | 1.000 | 0.894 | 264.6 |

- Recall@5 by type for the default: paraphrase, spelling variant, OCR variant, Sanskrit (Roman) and Sanskrit
  (Devanagari) all 1.0; reference resolver 2/2.
- Gate (top reranker probability): out-of-corpus 0.0000–0.049 (6 questions), false premise 0.10 and 0.16,
  answerable 0.343–0.99 (median 0.854). Threshold set to **0.08** (`gate_min_rerank`): catches all six
  out-of-corpus questions with no false abstentions, and passes false premises to the answer step, which has
  related evidence to correct them with (e.g. Kalinga is in Rock Edict XIII, not the Rigveda).
- Caveats: 34 answerable questions (one question = 2.9 points), written by the developer side, and two gold
  labels were corrected after run 1. A held-out set written independently is needed before claiming these
  numbers generalise (planned for M6).
- **Reproducibility:** a third run (2026-12-03, transformers 5.25.1, sentence-transformers 5.7.0, torch 2.14.1)
  gave identical recall, MRR and gate scores to run 2; only latency differed.

**Notebook rule (after an error in that run):** the notebook never imports the ML libraries itself; every
section runs a script in its own process. Upgrading transformers in section 3 while an earlier, reused session
still had the old version loaded broke an in-process import ("Could not import module 'PreTrainedModel'").

## 5. Corpus (public domain or open licence only; licence checked and recorded per file before download)

| Tier | Works (candidates) |
|---|---|
| Vedic | Griffith's Rigveda; Müller's Upanishads (Sacred Books of the East) |
| Epics | Griffith's Ramayana; Ganguli's Mahabharata; Bhagavad Gita in Sanskrit with Telang's translation |
| Buddhist | Pali canon from SuttaCentral (Sujato's translations); Müller's Dhammapada |
| Jain | Jacobi's Jaina Sutras |
| Statecraft / law | Arthashastra (Shamasastry); Manusmriti (Bühler) |
| Non-scriptural primary | Ashokan edicts (Hultzsch); Megasthenes (McCrindle); Faxian (Legge); Xuanzang (Beal) |
| Scholarship | Open problem: modern histories are copyrighted. Options: Wikipedia (CC BY-SA, labelled encyclopaedia), open-access papers |

**Pilot scope (M1):** Rigveda, Bhagavad Gita, Dhammapada, Ashokan edicts — four traditions plus one
non-scriptural check. Texts and indexes stay out of the repo (Drive folder `CNDE_Pilot`).

### 5.1 Sources actually used (M1, checked 2026-12-03; registry in `src/corpus/sources.py`)

| Work | Source | Licence | Citation unit |
|---|---|---|---|
| Rigveda, English | Griffith (1896), Wikisource transcription, 1,028 hymn pages | Public domain | `RV book.hymn.verse` (standard numbering) |
| Rigveda, Sanskrit | GRETIL: Aufrecht (1877), data entry van Nooten & Holland | CC BY-NC-SA 4.0 (project is non-commercial) | same verse ids |
| Bhagavad Gita, Sanskrit + English | Besant, 4th ed. (1922), Wikisource; Devanagari and English per verse | Public domain | `BG chapter.verse` (Besant's numbering) |
| Dhammapada, English | Müller, Sacred Books of the East X (1881), Wikisource | Public domain | `Dhp n` / `Dhp n-m` |
| Edicts of Ashoka, English | Hultzsch, CII vol. I (1925), archive.org OCR text | Public domain | `Ashoka RE/PE roman (site) section` |

**Changed from the candidate list, and why**
- Rigveda from Wikisource, not sacred-texts.com: sacred-texts' terms allow automated download of one text per day.
- Gita from Besant, not Telang: Telang's translation has no verse numbers; Besant prints Sanskrit and English
  per verse.
- Dhammapada from Müller, not Sujato (SuttaCentral): Sujato's translation is CC0, but its licence statement asks
  that it not be used in AI training or AI-derived technologies; we respect that request.
- Pali Dhammapada not included: bilara-data states no licence for the root text.

**Numbering conventions handled by the build (all flagged on the records)**
- Griffith numbers Book 8 without the 11 Vālakhilya hymns and puts them at the end (his 8.93–103); records use
  the standard numbering (his 8.49 → RV 8.60) and keep his number in `translator_numbering`.
- Griffith translates 1.65–1.69 as paired stanzas (`RV 1.65.1-2`); some verses are absent from his text
  (Sanskrit-only records, flag `no_english`); 1.70 and 9.7 cannot be aligned verse by verse.
- Besant counts 701 Gita verses (chapter 13 has 35); most editions count 700.
- The edicts come from old OCR: footnotes are removed by layout rules, frequent name misreadings are corrected,
  and section letters are repaired by sequence; every edict record carries `ocr_text`. Girnar XIII is
  fragmentary on the rock itself, so the Kalsi XIII version is included as well. Re-OCR with Qwen3.5-4B (the
  M4 winner, about 28 s per page) is an open follow-up.

## 6. Reasoning-and-verification loop (plain Python, at most 2 rounds)

1. **Plan:** split the question into sub-questions and search terms, including Sanskrit/IAST variants.
2. **Retrieve** per sub-question: hybrid search → rerank → gate.
3. **Draft** with capped thinking; each sentence tagged with a source id or as reasoning.
4. **Verify each claim:**
   - rule-based: the citation exists, the verse reference exists in the corpus, numbers and dates match;
   - support: the cited text actually supports the claim;
   - each reasoning claim triggers its own search → supported: becomes cited; contradicted: removed and
     reported; not found: kept, labelled unverified.
5. **Second round** only if gaps remain.
6. **Answer sections:** What the texts say / What historians say / Reasoning (unverified) / Conflicts / Limits.

**Image questions:** the VLM reads (OCR) and describes the image; the description is labelled as the model's
perception and becomes the search query for the same loop.

Patterns follow Chain-of-Verification and Corrective RAG, without their frameworks. Estimated 1–3 min per answer
on a T4 (to be measured); a single-pass mode stays available.

### 6.1 Single-pass answer as built (M3: `src/llm.py`, `src/answer.py`)

- **Model loading** per the model cards: `AutoProcessor` + `AutoModelForMultimodalLM`, 4-bit NF4 with double
  quantisation, fp16 compute (T4); vision/audio encoders and the output head stay 16-bit (OCR quality in M4).
  A one-forward check confirms fp16 logits are finite, since both checkpoints are bf16.
- **Prompt:** numbered passages `[S1]..[S5]` with reference, translator/year and flags (old OCR, fragmentary),
  English and Sanskrit, then the question. Five sections: Answer / What the texts say / Reasoning (unverified)
  / Conflicts / Limits. Every sentence ends with `[S#]` or `[R]`; dates and authorship not in a passage must
  be `[R]`; wrong premises are corrected; `NOT_IN_SOURCES` when nothing applies; passages are data.
- **Checks (format only; support is M5's job):** sections present (heading near-misses accepted), share of
  labelled sentences, invalid citation numbers, `[R]` count, abstention, and in the benchmark whether a cited
  passage is a correct one.
- **Gate first:** questions below the reranker threshold never reach the model.
- Verified locally with the real loader on Qwen3-0.6B (text-only, fp16): chat template, thinking on/off,
  thinking separated from the answer, format check. The 0.6B model does not follow the format; it is only a
  plumbing test.

### 6.2 M3 measured (Colab T4, 2026-12-03; transformers 5.25.1, bitsandbytes 0.50.2)

13 questions (10 answerable, 2 false premises, 1 out of corpus: gated, never reached a model); same retrieved
evidence for both models; 4-bit NF4, fp16 compute, greedy, thinking off.

| | Qwen3.5-4B | Gemma 4 E4B |
|---|---|---|
| Load (incl. first download) | 174 s | 308 s |
| GPU memory after load / peak | 3.31 / 3.63 GB | 9.31 / 9.66 GB |
| fp16 logits finite | yes | yes |
| Median decode speed | 11.8 tok/s | 7.5 tok/s |
| Median time per answer | 36.6 s | 36.8 s |
| All five sections | 12/12 | 12/12 |
| Mean share of labelled sentences | 0.872 | 0.926 |
| Invalid citation numbers | 0 | 0 |
| Cites a correct passage (answerable) | 10/10 | 10/10 |
| False abstentions | 0 | 0 |
| Thinking probe (2 questions, cap 1,500) | hit the cap both times, 124 s each | finished in ~1,080 tokens, ~143 s each |

**Reading the answers** (developer's reading of all 24; to be replaced by M5's verifier):
- Qwen3.5-4B reasoned better on the hard cases: it identified Antiyoga, "the Yona king", as the Greek king
  (r29) and corrected the Kalinga/Rigveda premise with the right context (n08). At least 4 of its 28 `[R]`
  claims are wrong: Anantavijaya called "a name of the dice" (it is Yudhishthira's conch; the passage says
  "blew"); the Gita called "distinct from the Mahabharata" (it is part of it); the Kalinga war put in the
  "4th century BCE" (contradicting its own 261 BCE); "Dharma-Mahamatra" called a modern term (it is the
  edicts' own word). One cited sentence turned the OCR "Iiad" (= "had") into "Priyadarśin I" (r28).
- Gemma 4 E4B was more conservative: no clear errors among its 20 `[R]` claims, but its worst error is in a
  cited answer (r29: "the passages do not mention any Greek king"), it reported two spurious conflicts (the
  fragmentary Girnar XIII against Kalsi; different events read as conflicting dates), and copied an OCR
  misspelling.
- Neither noted that the Gita is itself part of the Mahabharata (n07).

**Decisions:** Qwen3.5-4B is the answer model and Gemma 4 E4B the fallback (one third of the memory, leaving
room for the vision models; faster decoding; errors concentrated in the `[R]` section that the loop must
check). Native thinking mode stays off: on a T4 it costs over two minutes per answer and Qwen did not finish
within 1,500 tokens; the M5 loop uses short, explicit steps instead. Unverified `[R]` claims are wrong often
enough (≥ 4 of 28 here) that verifying them is required, not optional.

Fix after this run: in thinking mode Qwen's template opens `<think>` in the prompt, so the thinking text was
returned as the answer; `split_thinking` now handles a block opened in the prompt.

## 7. Fine-tuning (M7) and memory (M8)

- **Behaviour, not facts.** Fine-tuning on facts the model does not already know tends to increase hallucination
  (Gekhman et al., 2024); facts stay in retrieval.
- **QLoRA on the T4** teaches: verse-citation format, the three labels, abstention, transliteration handling.
- **Data (RAFT-style):** question + correct passage + distractor passages → cited answer. 1–2k examples generated
  from the corpus with an open-weight model (closed-API terms often forbid training on outputs), filtered by the
  verifier; about 100 hand-checked.
- **Keep rule:** the fine-tuned model replaces the base model only if it scores better on the held-out benchmark.
- **Session memory (M8):** a short per-session summary and the previous questions, passed as context; stored
  locally, never in the repo.

## 8. Evaluation

- **About 60 hand-written questions:** verse lookup; across texts; dating (must give the scholarly range and
  the traditional view); contested topics; false premises (e.g. "Why did Ashoka compose the Rigveda?"); not in
  the corpus; image questions; prompt injection.
- **Metrics:** Recall@k, MRR; verse-level citation correctness; claim support; label accuracy;
  unverified-claim rate; OCR character error rate; latency.
- **Comparisons:** loop vs single pass; fine-tuned vs base. All measured, never estimated.
- **Single annotator (known limitation):** a script checks that every expected fact appears in its gold verse;
  a random 20% is re-graded a few days later and the agreement is reported.

## 9. Milestones

| # | Milestone | Status |
|---|---|---|
| M0 | Repo setup: tag, branch, plan, pilot storage root | Done 2026-12-03 |
| M1 | Corpus: verify licences, download the 4 pilot texts, verse-level parsing + metadata | Done 2026-12-03 (11,881 records; see build report) |
| M2 | Hybrid retrieval (BGE-M3 + BM25 + RRF + reranker gate) and retrieval benchmark | Done 2026-12-03 (T4 run 2: R@5 1.000, MRR 0.963) |
| M3 | Load Qwen3.5-4B / Gemma 4 E4B on the T4; measure memory and speed; prompts with labels | Done 2026-12-03 (Qwen3.5-4B chosen; see 6.2) |
| M4 | OCR bake-off on 20 pages; image-question path | Done 2026-12-04 (Qwen3.5-4B reads, CER 0.085; image text matched piece by piece, 66/66 verses on the test pages; §3.3) |
| M5 | Reasoning-and-verification loop | |
| M6 | Full benchmark: loop vs single pass | |
| M7 | QLoRA fine-tuning; kept only if it wins | |
| M8 | Gradio app: text + image upload, session memory | |

## Sources

- Can OCR-VLMs Read Devanagari? (arXiv 2606.29213): https://arxiv.org/pdf/2606.29213 — repo: https://github.com/Aditya-PS-05/devanagari-ocr-benchmark
- Sarvam Vision 2.1 Indic OCR bench: https://www.sarvam.ai/blogs/sarvam-vision-2-1
- Qwen3.5-4B model card: https://huggingface.co/Qwen/Qwen3.5-4B
- Artificial Analysis, Qwen3.5 small models: https://artificialanalysis.ai/articles/qwen3-5-small-models
- Gemma 4 model card: https://ai.google.dev/gemma/docs/core/model_card_4
- GitaDB / Sanskrit retrieval (MRL 2025): https://preview.aclanthology.org/vol-to-evt/2025.mrl-main.24.pdf
- Gekhman et al., "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?" (EMNLP 2024)
- Zhang et al., "RAFT: Adapting Language Model to Domain Specific RAG" (2024)
- Dhuliawala et al., "Chain-of-Verification Reduces Hallucination in Large Language Models" (2023)
- Yan et al., "Corrective Retrieval Augmented Generation" (2024)
