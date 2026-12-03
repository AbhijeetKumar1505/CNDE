"""Unit tests for src/search with fake models (no downloads). Run: python -I tests/test_search.py -v
Needs numpy, faiss-cpu, torch and indic-transliteration."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.search.bm25 import BM25                                   # noqa: E402
from src.search.evaluate import first_gold_rank, gate_calibration, matches, relevant  # noqa: E402
from src.search.index import SearchIndex, passage_text, rerank_text, resolve_references  # noqa: E402
from src.search.search import Searcher, rrf                        # noqa: E402
from src.search.text import sanskrit_ngrams, tokens               # noqa: E402


def rec(rid, work, division, ref, text, **extra):
    return {"id": rid, "work": work, "tradition": "", "division": division, "unit": "verse", "ref": ref,
            "text": text, "source": {}, "flags": [], **extra}


RECORDS = [
    rec("RV 1.1.1", "Rigveda", "Book 1, Hymn 1", {"book": 1, "hymn": 1, "verse": 1, "verse_end": 1},
        {"en": "I Laud Agni, the chosen Priest, God, minister of sacrifice.",
         "sa_iast": "agnim īḻe purohitaṁ yajñasya devam ṛtvijam | hotāraṁ ratnadhātamam ||"}),
    rec("RV 1.32.1", "Rigveda", "Book 1, Hymn 32", {"book": 1, "hymn": 32, "verse": 1, "verse_end": 1},
        {"en": "He slew the Dragon, then disclosed the waters; Indra smote Vṛitra.",
         "sa_iast": "indrasya nu vīryāṇi pra vocaṁ yāni cakāra prathamāni vajrī ||"}),
    rec("RV 1.65.1-2", "Rigveda", "Book 1, Hymn 65", {"book": 1, "hymn": 65, "verse": 1, "verse_end": 2},
        {"en": "One-minded, wise, they tracked thee like a thief.", "sa_iast": "paśvā na tāyuṁ guhā catantam ||"}),
    rec("BG 2.47", "Bhagavad Gita", "Discourse 2", {"chapter": 2, "verse": 47},
        {"en": "Thy business is with the action only, never with its fruits.",
         "sa_deva": "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन ।"}, speaker={"en": "The Blessed Lord"}),
    rec("Dhp 58-59", "Dhammapada", "Chapter IV: Flowers", {"verse": 58, "verse_end": 59},
        {"en": "As on a heap of rubbish the lily will grow full of sweet perfume."}),
    rec("Ashoka RE XIII (Kalsi) B", "Edicts of Ashoka", "Rock Edict XIII, Kalsi version",
        {"edict": "Rock Edict XIII", "site": "Kalsi", "section": "B"},
        {"en": "One hundred and fifty thousand were deported from Kalinga."}),
]


class FakeEmbedder:
    """Bag-of-words vectors over a fixed vocabulary: deterministic 'semantic' search for tests."""
    VOCAB = ["agni", "priest", "dragon", "indra", "action", "fruits", "lily", "kalinga", "deported", "thief"]
    device = "cpu"

    def encode(self, texts, prompt=None, normalize_embeddings=True, convert_to_numpy=True, **_):
        out = np.array([[t.lower().count(w) for w in self.VOCAB] for t in texts], dtype=np.float32) + 1e-3
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class FakeReranker:
    """Logit = +4 if the passage shares a content word with the question, else -4."""
    def predict(self, pairs, **_):
        return np.array([4.0 if set(tokens(q)) & set(tokens(p)) - {"rigveda", "book", "hymn"} else -4.0
                         for q, p in pairs])


def make_index():
    emb = FakeEmbedder().encode([passage_text(r) for r in RECORDS])
    return SearchIndex(RECORDS, emb, {"embed_id": "fake"})


class TestText(unittest.TestCase):
    def test_spelling_variants_meet(self):
        for a, b in [("Krishna", "Kṛṣṇa"), ("Vritra", "Vṛtra"), ("Ashoka", "Aśoka"), ("Rigveda", "Ṛgveda"),
                     ("Saraswati", "Sarasvatī"), ("Dhritarashtra", "Dhṛtarāṣṭra")]:
            self.assertEqual(tokens(a), tokens(b), (a, b))

    def test_devanagari_and_sandhi_ngrams(self):
        doc = set(sanskrit_ngrams("कर्मण्येवाधिकारस्ते"))
        query = set(sanskrit_ngrams("karmanye vadhikaraste"))
        self.assertGreater(len(doc & query) / len(query), 0.8)


class TestRanking(unittest.TestCase):
    def test_bm25_term_frequency_and_length(self):
        bm = BM25([["agni", "agni", "priest"], ["agni", "soma", "priest"], ["soma", "priest", "hymn"]])
        ranked = [i for i, _ in bm.search(["agni"], 3)]
        self.assertEqual(ranked, [0, 1])                     # same length: higher tf wins; no 'agni' -> absent
        short = BM25([["agni", "agni", "priest"], ["agni"], ["soma", "priest"]])
        self.assertEqual(short.search(["agni"], 1)[0][0], 1)  # length normalisation favours the short doc

    def test_rrf_rewards_agreement(self):
        fused = rrf([[1, 2, 3], [2, 1, 4]], k=60)
        self.assertEqual({fused[0][0], fused[1][0]}, {1, 2})
        self.assertAlmostEqual(fused[0][1], 1 / 61 + 1 / 62)
        self.assertLess(dict(fused)[4], dict(fused)[3] + 1e-9 + 1)   # present, low

    def test_hybrid_finds_name_variant_and_sanskrit(self):
        s = Searcher(make_index(), FakeEmbedder())
        self.assertEqual(s.search("Who killed Vritra?", "hybrid", 1)["hits"][0]["id"], "RV 1.32.1")
        self.assertEqual(s.search("karmanye vadhikaraste", "lexical", 1)["hits"][0]["id"], "BG 2.47")
        self.assertEqual(s.search("agnim ile purohitam", "lexical", 1)["hits"][0]["id"], "RV 1.1.1")

    def test_rerank_and_gate(self):
        s = Searcher(make_index(), FakeEmbedder(), FakeReranker(), gate_min_rerank=0.5)
        res = s.search("How many were deported from Kalinga?", "hybrid_rerank", 3)
        self.assertFalse(res["gated"])
        self.assertEqual(res["hits"][0]["id"], "Ashoka RE XIII (Kalsi) B")
        self.assertGreater(res["hits"][0]["rerank_score"], 0.9)                 # sigmoid(4)
        gated = s.search("Who founded the Mughal empire?", "hybrid_rerank", 3)
        self.assertTrue(gated["gated"])
        self.assertEqual(gated["hits"], [])
        self.assertTrue(gated["candidates"])                                     # kept for inspection

    def test_reranker_sees_sanskrit_in_both_scripts(self):
        rv, bg, dhp = rerank_text(RECORDS[0]), rerank_text(RECORDS[3]), rerank_text(RECORDS[4])
        self.assertIn("agnim īḻe purohitaṁ", rv)
        self.assertIn("अग्निम्", rv)                      # IAST -> Devanagari added
        self.assertIn("कर्मण्येवाधिकारस्ते", bg)
        self.assertIn("karmaṇyevādhikāraste", bg)          # Devanagari -> IAST added
        self.assertEqual(dhp, passage_text(RECORDS[4]))     # no Sanskrit: unchanged

    def test_rerank_rrf_keeps_lexical_match(self):
        class EnglishOnlyReranker:   # scores Sanskrit-only overlap as irrelevant, like an English-centric model
            def predict(self, pairs, **_):
                return np.array([4.0 if "Kalinga" in p else -4.0 for _, p in pairs])
        s = Searcher(make_index(), FakeEmbedder(), EnglishOnlyReranker())
        q = "karmanye vadhikaraste"
        self.assertNotEqual(s.search(q, "hybrid_rerank", 1)["hits"][0]["id"], "BG 2.47")
        self.assertIn("BG 2.47", [h["id"] for h in s.search(q, "hybrid_rerank_rrf", 2)["hits"]])

    def test_references_bypass_the_gate(self):
        s = Searcher(make_index(), FakeEmbedder(), FakeReranker(), gate_min_rerank=0.99)
        res = s.search("Explain Gita chapter 2 verse 47", "hybrid_rerank", 2)
        self.assertFalse(res["gated"])
        self.assertEqual((res["hits"][0]["id"], res["hits"][0]["via"]), ("BG 2.47", "reference"))


class TestReferences(unittest.TestCase):
    def setUp(self):
        self.index = make_index()

    def ids(self, q):
        return [RECORDS[i]["id"] for i in resolve_references(q, self.index)]

    def test_forms(self):
        self.assertEqual(self.ids("What does RV 1.32.1 mean?"), ["RV 1.32.1"])
        self.assertEqual(self.ids("Rigveda 1.65.2"), ["RV 1.65.1-2"])          # verse inside a paired stanza
        self.assertEqual(self.ids("Bhagavad Gita 2.47"), ["BG 2.47"])
        self.assertEqual(self.ids("Dhammapada verse 59"), ["Dhp 58-59"])
        self.assertEqual(self.ids("rock edict 13"), ["Ashoka RE XIII (Kalsi) B"])
        self.assertEqual(self.ids("Rigveda hymns about Agni"), [])


class TestEvaluation(unittest.TestCase):
    def test_gold_prefix_matching(self):
        self.assertTrue(matches("RV 10.90.12", ["RV 10.90"]))
        self.assertFalse(matches("RV 10.90.12", ["RV 10.9"]))
        self.assertTrue(matches("Ashoka RE XII (Girnar) C", ["Ashoka RE XII (Girnar)"]))
        self.assertEqual(first_gold_rank(["BG 2.46", "BG 2.47"], ["BG 2.47"]), 2)

    def test_gold_text_accepts_any_verse_stating_the_fact(self):
        q = {"gold": ["RV 1.32"], "gold_text": [["Indra"], ["Vrtra", "Dragon"], ["slew", "smote"]]}
        self.assertTrue(relevant("RV 1.80.10", "Indra hath smitten down Vrtra... he slew Vrtra", q))
        self.assertTrue(relevant("RV 1.32.4", "", q))                      # gold id still counts
        self.assertFalse(relevant("RV 1.80.11", "Indra drank the Soma", q))

    def test_gate_threshold_separates(self):
        qs = [{"id": "a", "category": "paraphrase"}, {"id": "b", "category": "paraphrase"},
              {"id": "n", "category": "unanswerable"}]
        rows = [{"id": "a", "top_rerank_score": 0.9}, {"id": "b", "top_rerank_score": 0.6},
                {"id": "n", "top_rerank_score": 0.2}]
        g = gate_calibration(rows, qs)
        self.assertEqual((g["best_threshold"], g["false_abstentions_at_best"], g["unanswerable_caught_at_best"]),
                         (0.6, 0, 1))


if __name__ == "__main__":
    unittest.main()
