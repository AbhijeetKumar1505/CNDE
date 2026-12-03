"""Unit tests for src/answer.py and the text handling in src/llm.py (no model needed).
Run: python -I tests/test_answer.py -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer import (ABSTAIN, SECTIONS, answer_question, build_messages, check, citations, claims,  # noqa: E402
                        format_evidence, parse_sections)
from src.llm import split_thinking                                                                 # noqa: E402

HITS = [
    {"id": "RV 10.90.12", "work": "Rigveda", "division": "Book 10, Hymn 90", "flags": [],
     "source": {"en": "rv_griffith", "sa_iast": "rv_gretil"},
     "text": {"en": "The Brahman was his mouth, of both his arms was the Rajanya made.",
              "sa_iast": "brāhmaṇo 'sya mukham āsīd bāhū rājanyaḥ kṛtaḥ |"}},
    {"id": "Ashoka RE XIII (Kalsi) B", "work": "Edicts of Ashoka", "division": "Rock Edict XIII, Kalsi version",
     "flags": ["ocr_text"], "source": {"en": "asoka_hultzsch"},
     "text": {"en": "One hundred and fifty thousand in number were the men who were deported thence."}},
    {"id": "BG 2.47", "work": "Bhagavad Gita", "division": "Discourse 2", "flags": [],
     "source": {"en": "bg_besant", "sa_deva": "bg_besant"}, "speaker": {"en": "The Blessed Lord"},
     "text": {"en": "Thy business is with the action only, never with its fruits.", "sa_deva": "कर्मण्येवाधिकारस्ते"}},
]

GOOD = """**Answer:** The Rigveda says the Brahman was the mouth of Purusa [S1]. This hymn is usually dated late in the Rigveda [R].
**What the texts say:**
- "The Brahman was his mouth" [S1]
- Arms became the Rajanya [S1]
**Reasoning (unverified):**
- Book 10 is generally considered one of the latest books [R]
**Conflicts:** None.
**Limits:** The passages do not say when the hymn was composed."""


class TestEvidence(unittest.TestCase):
    def test_format_has_ids_translators_flags_and_scripts(self):
        ev = format_evidence(HITS)
        self.assertIn("[S1] RV 10.90.12 | Rigveda, Book 10, Hymn 90 | tr. Ralph T. H. Griffith, 1896", ev)
        self.assertIn("Sanskrit: brāhmaṇo", ev)
        self.assertIn("old OCR, may contain errors", ev)
        self.assertIn("English: The Blessed Lord said: Thy business", ev)
        self.assertIn("Sanskrit: कर्मण्येवाधिकारस्ते", ev)

    def test_question_comes_after_the_passages(self):
        system, user = build_messages("Who was born from the mouth?", HITS)
        self.assertIn(ABSTAIN, system)
        self.assertTrue(user.rstrip().endswith("Question: Who was born from the mouth?"))
        self.assertLess(user.index("[S3]"), user.index("Question:"))


class TestParsing(unittest.TestCase):
    def test_sections_in_markdown_bold_and_plain(self):
        for text in (GOOD, GOOD.replace("**", ""), GOOD.replace("**Answer:** ", "## Answer\n"),
                     GOOD.replace("**Answer:**", "**Answer**")):
            self.assertEqual(list(parse_sections(text)), SECTIONS, text[:30])

    def test_heading_near_misses_and_order(self):
        text = "What the text says: x [S1]\nReasoning: y [R]\nLimitations: z\nConflicts: None.\nAnswer: w [S1]"
        self.assertEqual(sorted(parse_sections(text)), sorted(SECTIONS))
        self.assertEqual(parse_sections(text)["Reasoning (unverified)"], "y [R]")
        self.assertNotIn("Answer", parse_sections("The answer to this is unclear [R]."))   # needs a colon/heading

    def test_citation_forms(self):
        self.assertEqual(citations("a [S1] b [S2][S3] c [S1, S4] d [S2; 5] e [R]"),
                         ["S1", "S2", "S3", "S1", "S4", "S2", "S5", "R"])

    def test_claims_bullets_prose_and_none(self):
        self.assertEqual(claims("- one [S1]\n- two [R]"), ["one [S1]", "two [R]"])
        self.assertEqual(claims("First [S1]. Second [R]."), ["First [S1].", "Second [R]."])
        self.assertEqual(claims("None."), [])

    def test_check_good_answer(self):
        c = check(GOOD, n_evidence=3)
        self.assertEqual(c["sections_missing"], [])
        self.assertEqual(c["label_rate"], 1.0)
        self.assertEqual(c["cited_passages"], ["S1"])
        self.assertEqual(c["invalid_citations"], [])
        self.assertEqual(c["r_claims"], 2)
        self.assertFalse(c["abstained"])

    def test_check_flags_problems(self):
        bad = "Answer: Ashoka deported many people [S7]. He was sad.\nWhat the texts say:\n- deported [S2]"
        c = check(bad, n_evidence=3)
        self.assertEqual(c["invalid_citations"], ["S7"])
        self.assertEqual(c["unlabelled"], ["He was sad."])
        self.assertIn("Limits", c["sections_missing"])

    def test_abstention(self):
        self.assertTrue(check(f"Answer: {ABSTAIN}. The passages cover the Rigveda only.", 3)["abstained"])


class TestThinking(unittest.TestCase):
    def test_qwen_and_gemma_formats(self):
        self.assertEqual(split_thinking("<think>\nplan\n</think>\n\nAnswer: x"), ("Answer: x", "plan"))
        self.assertEqual(split_thinking("<|channel>thought\nplan<channel|>Answer: x"), ("Answer: x", "plan"))
        self.assertEqual(split_thinking("<think>\nrunning out of tokens"), ("", "running out of tokens"))
        self.assertEqual(split_thinking("Answer: x"), ("Answer: x", ""))

    def test_qwen_thinking_opened_by_the_template(self):
        # seen on the T4: the prompt ends with "<think>\n", so the output has only the closing tag, or none
        self.assertEqual(split_thinking("Thinking Process: plan\n</think>\n\nAnswer: x", opened_in_prompt=True),
                         ("Answer: x", "Thinking Process: plan"))
        self.assertEqual(split_thinking("Thinking Process: cut off at the cap", opened_in_prompt=True),
                         ("", "Thinking Process: cut off at the cap"))


class FakeLLM:
    def __init__(self, text):
        self.text, self.calls = text, 0

    @staticmethod
    def messages(system, user):
        return [system, user]

    def generate(self, messages, max_new_tokens=600, thinking=False):
        self.calls += 1
        return {"text": self.text, "thinking": "", "prompt_tokens": 900, "new_tokens": 120, "seconds": 9.0,
                "tok_per_s": 13.3, "hit_max_tokens": False}


class TestPipeline(unittest.TestCase):
    def test_gated_question_never_reaches_the_model(self):
        llm = FakeLLM(GOOD)
        r = answer_question("Who founded the Mughal empire?", None, llm,
                            retrieval={"gated": True, "top_rerank_score": 0.002, "hits": []})
        self.assertEqual(llm.calls, 0)
        self.assertTrue(r["check"]["abstained"])

    def test_answer_carries_evidence_and_checks(self):
        llm = FakeLLM(GOOD)
        r = answer_question("Who was born from the mouth?", None, llm,
                            retrieval={"gated": False, "top_rerank_score": 0.9, "hits": HITS})
        self.assertEqual(r["evidence"], ["RV 10.90.12", "Ashoka RE XIII (Kalsi) B", "BG 2.47"])
        self.assertEqual(r["check"]["label_rate"], 1.0)
        self.assertEqual(r["llm"]["new_tokens"], 120)


if __name__ == "__main__":
    unittest.main()
