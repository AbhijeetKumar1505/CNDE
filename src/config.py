"""Single source of truth for paths and tunable settings (shared by main.ipynb and app.py).

Storage root resolution order:
  1. CNDE_ROOT environment variable, if set.
  2. /content/drive/MyDrive/CNDE_Pilot when Google Drive is mounted (persistent).
  3. <repo>/workspace locally (git-ignored).
The pilot uses its own Drive folder so its corpus and indexes never mix with the NDT hackathon data
(still in CNDE_Hackathon; that build is preserved at git tag v1-ndt-hackathon).
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
DRIVE_ROOT = Path("/content/drive/MyDrive/CNDE_Pilot")


def _default_root() -> Path:
    if os.environ.get("CNDE_ROOT"):
        return Path(os.environ["CNDE_ROOT"])
    if DRIVE_ROOT.parent.exists():
        return DRIVE_ROOT
    return REPO_DIR / "workspace"


@dataclass
class Config:
    root: Path = field(default_factory=_default_root)

    # Models
    llm_id: str = "Qwen/Qwen3-4B-Instruct-2507"
    llm_fallback_id: str = "Qwen/Qwen2.5-1.5B-Instruct"  # only if the 4B model fails on the T4
    embed_id: str = "BAAI/bge-small-en-v1.5"
    embed_device: str = "auto"  # CUDA if available: bge-small is tiny, and CPU embedding measured ~6 chunks/s locally

    # Chunking (counted in BGE tokens; BGE silently truncates anything above 512)
    chunk_tokens: int = 350
    chunk_overlap: int = 50

    # Retrieval
    top_k: int = 5
    min_retrieval_score: float = 0.65  # abstention gate. Provisional: probes scored 0.78-0.83 in-domain vs 0.55 out-of-scope; tune on benchmark

    # Generation
    max_input_tokens: int = 4096
    max_new_tokens: int = 512

    # Pilot retrieval (src/search): dense + BM25 fused by RRF, then a cross-encoder reranker and gate
    search_embed_id: str = "BAAI/bge-m3"
    search_query_prompt: str = ""          # BGE-M3 needs no query instruction
    search_rerank_id: str = "BAAI/bge-reranker-v2-m3"
    search_candidates: int = 50            # per ranker, before fusion
    search_rerank_top: int = 30            # fused candidates the reranker scores
    search_top_k: int = 5
    rrf_k: int = 60
    # "No relevant evidence" gate on the top reranker probability. Run 2 (T4, 2026-12-03): out-of-corpus
    # questions <= 0.049, false-premise questions 0.10-0.16, answerable >= 0.343. 0.08 rejects the first group
    # and lets false premises through to the answer step, which must correct them. Provisional: 6 negatives.
    gate_min_rerank: float | None = 0.08
    # Image questions (src/vision.py): each verse-sized piece of the text read from an image is searched on its
    # own; its best passage counts as "in the image" when the reranker score reaches this. Calibrated on the T4
    # (scripts/match_calibration.py, 2026-12-04, 20 Gita pages, 66 printed verses): 0.3-0.4 find all 66 from
    # Qwen's readings (65 from Tesseract's); non-verse pieces scored <= 0.205; the wrong matches left score
    # 0.85-0.96 and no threshold below that removes them (docs/PILOT_PLAN.md 3.3).
    image_match_min_rerank: float = 0.4
    image_max_passages: int = 8            # matched passages first, then the question's own

    # Pilot answer model (src/llm.py, src/answer.py). M3 on the T4 (docs/PILOT_PLAN.md 6.2): Qwen3.5-4B uses
    # 3.3 GB vs 9.3 GB and decodes 11.8 vs 7.5 tok/s; Gemma 4 E4B is the fallback.
    answer_llm_id: str = "Qwen/Qwen3.5-4B"
    answer_llm_fallback_id: str = "google/gemma-4-E4B-it"
    answer_llm_ids: tuple[str, ...] = ("Qwen/Qwen3.5-4B", "google/gemma-4-E4B-it")   # compared by llm_benchmark
    answer_compute_dtype: str = "float16"  # T4 has no fast bf16; logits are checked for inf/NaN at load
    answer_max_new_tokens: int = 600
    thinking_max_new_tokens: int = 1500    # cap for the thinking probe (and the M5 reasoning step)

    @property
    def docs_dir(self) -> Path:
        return self.root / "documents" / "raw"

    @property
    def index_dir(self) -> Path:
        return self.root / "indexes"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def corpus_dir(self) -> Path:
        return self.root / "corpus"

    @property
    def corpus_raw_dir(self) -> Path:
        return self.corpus_dir / "raw"

    @property
    def search_dir(self) -> Path:
        """Embeddings for one embedding model (folder name derived from the model id)."""
        return self.corpus_dir / "search" / self.search_embed_id.replace("/", "__")

    @property
    def retrieval_benchmark_file(self) -> Path:
        return REPO_DIR / "benchmarks" / "pilot_retrieval.jsonl"

    @property
    def benchmark_file(self) -> Path:
        return REPO_DIR / "benchmarks" / "questions.jsonl"

    def make_dirs(self) -> None:
        for d in (self.docs_dir, self.index_dir, self.results_dir):
            d.mkdir(parents=True, exist_ok=True)
